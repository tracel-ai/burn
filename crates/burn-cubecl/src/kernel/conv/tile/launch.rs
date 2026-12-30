use crate::tensor::CubeTensor;
use burn_backend::DType;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::ConvOptions;
use cubecl::{
    client::Client,
    features::Features,
    ir::{ElemType, FloatKind},
    tile::launch::Decline,
};
use cubek::{
    convolution::{
        SpatialWindow,
        components::ConvSetupError,
        kernels::tiled::{ConvTensors, CubeStagedConvCandidate},
    },
    matmul::{
        definition::{MatmulElems, MatmulGlobalElems},
        kernels::MatmulReading,
    },
};

/// The window of each spatial dim.
pub(crate) fn windows(
    stride: &[usize],
    padding: &[(usize, usize)],
    dilation: &[usize],
) -> Vec<SpatialWindow> {
    (0..stride.len())
        .map(|dim| {
            let (start, end) = padding[dim];
            SpatialWindow {
                stride: stride[dim],
                padding_start: start,
                dilation: dilation[dim],
                padding_end: end as isize,
            }
        })
        .collect()
}

pub(crate) fn elems(lhs: DType, rhs: DType, out: DType) -> MatmulElems {
    MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(lhs),
        rhs: dtype_to_storage_type(rhs),
        out: dtype_to_storage_type(out),
    })
}

/// How a staged convolution of `dtypes` in `groups` groups reads its inputs. Two `f32` ones may be
/// rounded to tf32 where there is one group, as the implicit gemm rounds them; a grouped
/// convolution has only exact kernels beside this one, so it stays exact.
pub(crate) fn reading(dtypes: &MatmulElems, groups: usize) -> MatmulReading {
    let f32 = ElemType::Float(FloatKind::F32);
    match groups == 1 && [dtypes.lhs_global, dtypes.rhs_global] == [f32; 2] {
        true => MatmulReading::RoundedTf32,
        false => MatmulReading::AsStored,
    }
}

/// Whether the channel counts describe a depthwise convolution (one input and one output channel
/// per group across more than one group), which staged convolutions decline.
pub(crate) fn is_depthwise_channels(
    groups: usize,
    input_channels: usize,
    output_channels: usize,
    per_group_channels: usize,
) -> bool {
    groups > 1 && per_group_channels == 1 && output_channels == groups && input_channels == groups
}

/// The channels-last forward convolution on the tile path at `candidate`'s setting, written into
/// `out`.
///
/// # Errors
///
/// Whatever the tile path declines, in which case nothing was launched.
pub(crate) fn conv_tile<const N: usize>(
    candidate: &CubeStagedConvCandidate,
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: Option<&CubeTensor>,
    options: &ConvOptions<N>,
    out: &CubeTensor,
) -> Result<(), ConvSetupError> {
    let weight_shape = weight.meta.shape();
    launch_staged(
        candidate,
        input,
        &windows(&options.stride, &options.padding, &options.dilation),
        options.groups,
        (weight_shape[0], weight_shape[N + 1]),
        elems(input.dtype, weight.dtype, input.dtype),
        |client, windows, dtypes| {
            ConvTensors::forward(
                client,
                input.clone().input_binding(),
                weight.clone().input_binding(),
                bias.cloned().map(CubeTensor::input_binding),
                out.clone().binding(),
                windows,
                dtypes,
            )
        },
    )
}

/// The channels-last weight gradient on the tile path at `candidate`'s setting, written into
/// `weight_grad`.
///
/// # Errors
///
/// Whatever the tile path declines, in which case nothing was launched.
pub(crate) fn wgrad_tile<const N: usize>(
    candidate: &CubeStagedConvCandidate,
    input: &CubeTensor,
    out_grad: &CubeTensor,
    weight_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let weight_grad_shape = weight_grad.meta.shape();
    launch_staged(
        candidate,
        input,
        &windows(&options.stride, &options.padding, &options.dilation),
        options.groups,
        (weight_grad_shape[0], weight_grad_shape[N + 1]),
        elems(input.dtype, out_grad.dtype, out_grad.dtype),
        |client, windows, dtypes| {
            ConvTensors::backward_weight(
                client,
                input.clone().input_binding(),
                out_grad.clone().input_binding(),
                weight_grad.clone().binding(),
                windows,
                dtypes,
            )
        },
    )
}

/// Launches `candidate` on the tensors `tensors` builds, after the declines every staged
/// convolution shares. `output_channels` and `per_group_channels` tell a depthwise
/// convolution.
fn launch_staged(
    candidate: &CubeStagedConvCandidate,
    input: &CubeTensor,
    windows: &[SpatialWindow],
    groups: usize,
    (output_channels, per_group_channels): (usize, usize),
    dtypes: MatmulElems,
    tensors: impl FnOnce(&Client, &[SpatialWindow], MatmulElems) -> Result<ConvTensors, Decline>,
) -> Result<(), ConvSetupError> {
    if is_depthwise_channels(
        groups,
        input.meta.shape()[windows.len() + 1],
        output_channels,
        per_group_channels,
    ) {
        return Err(Decline::Unserved {
            why: "depthwise convolution is unserved by staged convolution",
        }
        .into());
    }
    let reading = reading(&dtypes, groups);
    if !features_support_elements(&input.client.properties().features, &dtypes, reading) {
        return Err(Decline::Unserved {
            why: "the device offers no matrix instruction for these convolution elements",
        }
        .into());
    }
    let tensors = tensors(&input.client, windows, dtypes)?;
    candidate.launch(tensors.with_reading(reading))?;
    Ok(())
}

/// The channels-last data gradient over `windows` on the tile path at `candidate`'s setting, written
/// into `in_grad`.
///
/// # Errors
///
/// Whatever the tile path declines, in which case nothing was launched.
///
/// # Assumptions
///
/// `windows` holds one entry a spatial dim of the operands.
pub(crate) fn dgrad_tile(
    candidate: &CubeStagedConvCandidate,
    out_grad: &CubeTensor,
    weights: &CubeTensor,
    in_grad: &CubeTensor,
    windows: &[SpatialWindow],
    groups: usize,
) -> Result<(), ConvSetupError> {
    let weight_shape = weights.meta.shape();
    launch_staged(
        candidate,
        in_grad,
        windows,
        groups,
        (weight_shape[0], weight_shape[windows.len() + 1]),
        elems(out_grad.dtype, weights.dtype, out_grad.dtype),
        |client, windows, dtypes| {
            ConvTensors::backward_data(
                client,
                out_grad.clone().input_binding(),
                weights.clone().input_binding(),
                in_grad.clone().binding(),
                windows,
                dtypes,
            )
        },
    )
}

/// Whether `features` advertise a plane matrix instruction multiplying `dtypes`'s global inputs,
/// as stored or as `reading` rounds them, into its register accumulator, which every staged
/// convolution setting requires.
pub(crate) fn features_support_elements(
    features: &Features,
    dtypes: &MatmulElems,
    reading: MatmulReading,
) -> bool {
    let e2m1 = ElemType::Float(FloatKind::E2M1);
    let (lhs, rhs, sum) = (dtypes.lhs_global, dtypes.rhs_global, dtypes.acc_register);
    if lhs == e2m1 || rhs == e2m1 {
        return false;
    }
    let matmul = &features.matmul;
    let offers = |lhs, rhs| {
        (matmul.cmma.iter().chain(matmul.mma.iter()))
            .any(|config| config.a_type == lhs && config.b_type == rhs && config.cd_type == sum)
    };
    let tf32 = ElemType::Float(FloatKind::TF32);
    offers(lhs, rhs) || (reading == MatmulReading::RoundedTf32 && offers(tf32, tf32))
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubek::std::devices;

    #[test]
    fn depthwise_channels_matches_only_one_channel_per_group_across_multiple_groups() {
        assert!(!is_depthwise_channels(1, 32, 64, 32));
        assert!(!is_depthwise_channels(1, 1, 1, 1));
        assert!(!is_depthwise_channels(4, 32, 64, 8));
        assert!(!is_depthwise_channels(4, 4, 8, 1));
        assert!(is_depthwise_channels(32, 32, 32, 1));
    }

    /// An NVIDIA GPU offering cmma `16x16x16` over `f16`, accumulating in `f32`.
    fn nvidia() -> cubek::std::Hardware {
        let f16 = ElemType::Float(FloatKind::F16);
        let shape = MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k: 16,
        };
        devices::offering_cmma(devices::h100(), [shape])
    }

    #[test]
    fn hardware_supports_elements_matches_device_matrix_instructions() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let f16_elems = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: f16,
            rhs: f16,
            out: f16,
        });
        let f32_elems = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: f32,
            rhs: f32,
            out: f32,
        });

        let nvidia_hw = nvidia();
        assert!(features_support_elements(
            &nvidia_hw.properties.features,
            &f16_elems,
            MatmulReading::AsStored
        ));
        assert!(!features_support_elements(
            &nvidia_hw.properties.features,
            &f32_elems,
            MatmulReading::AsStored
        ));

        let tf32 = ElemType::Float(FloatKind::TF32);
        let tf32_hw = devices::offering_cmma(
            devices::h100(),
            [MmaConfig {
                a_type: tf32,
                b_type: tf32,
                cd_type: f32,
                m: 16,
                n: 16,
                k: 8,
            }],
        );
        let tf32_features = &tf32_hw.properties.features;
        let serves = |groups| {
            features_support_elements(tf32_features, &f32_elems, reading(&f32_elems, groups))
        };
        assert!(serves(1));
        assert!(!serves(2), "a grouped convolution is not rounded");

        let no_mma_hw = devices::without_matrix_instructions(devices::m2_pro());
        assert!(!features_support_elements(
            &no_mma_hw.properties.features,
            &f32_elems,
            MatmulReading::AsStored
        ));

        let f32_cmma_hw = devices::offering_cmma(
            devices::m2_pro(),
            [MmaConfig {
                a_type: f32,
                b_type: f32,
                cd_type: f32,
                m: 8,
                n: 8,
                k: 8,
            }],
        );
        assert!(features_support_elements(
            &f32_cmma_hw.properties.features,
            &f32_elems,
            MatmulReading::AsStored
        ));

        let bf16 = ElemType::Float(FloatKind::BF16);
        let bf16_elems = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: bf16,
            rhs: bf16,
            out: bf16,
        });
        let manual_mma_hw = devices::offering_mma(
            devices::h100(),
            [MmaConfig {
                a_type: bf16,
                b_type: bf16,
                cd_type: f32,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        assert!(features_support_elements(
            &manual_mma_hw.properties.features,
            &bf16_elems,
            MatmulReading::AsStored
        ));
    }
}

#[cfg(all(
    test,
    any(
        feature = "cuda",
        feature = "hip",
        feature = "vulkan",
        feature = "metal"
    )
))]
mod tests {
    use super::*;
    use crate::{CubeDevice, ops::from_data};
    use burn_backend::TensorData;
    use cubek::std::Hardware;

    #[test]
    fn an_unserved_weight_gradient_is_declined_before_launching() {
        let device = CubeDevice::default();
        let input = from_data(TensorData::new(vec![1.0_f32; 100], [1, 5, 5, 4]), &device);
        let weight_grad = from_data(TensorData::new(vec![1.0_f32; 36], [2, 3, 3, 2]), &device);
        let grad = from_data(TensorData::new(vec![1.0_f32; 18], [1, 3, 3, 2]), &device);
        let options = ConvOptions::new([1; 2], [0; 2], [1; 2], 2);
        let f32_elems = elems(DType::F32, DType::F32, DType::F32);
        let features = &input.client.properties().features;
        if features_support_elements(features, &f32_elems, reading(&f32_elems, options.groups)) {
            eprintln!("skipped: the device serves f32 staged convolutions");
            return;
        }
        let Some(candidate) = CubeStagedConvCandidate::list(&Hardware::from_client(&input.client))
            .into_iter()
            .next()
        else {
            eprintln!("skipped: the device lists no tile setting to decline");
            return;
        };

        assert!(wgrad_tile(&candidate, &input, &grad, &weight_grad, &options).is_err());
    }
}
