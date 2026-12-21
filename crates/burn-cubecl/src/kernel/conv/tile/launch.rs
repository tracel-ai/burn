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
        EndPadding, SpatialWindow,
        components::ConvSetupError,
        kernels::tiled::{ConvTensors, CubeStagedConvCandidate},
    },
    matmul::definition::{MatmulElems, MatmulGlobalElems},
    std::InputBinding,
};

fn binding(tensor: CubeTensor) -> InputBinding {
    let dtype = dtype_to_storage_type(tensor.dtype);
    InputBinding::new(tensor.binding(), dtype)
}

/// The window of each spatial dim, or `None` where the end padding is neither the beginning's nor
/// none, which the tile path does not express.
pub(crate) fn windows(
    stride: &[usize],
    padding: &[(usize, usize)],
    dilation: &[usize],
) -> Option<Vec<SpatialWindow>> {
    (0..stride.len())
        .map(|dim| {
            let (begin, end) = padding[dim];
            let end = match (end == begin, end == 0) {
                (true, _) => EndPadding::AsBeginning,
                (false, true) => EndPadding::Omitted,
                (false, false) => return None,
            };
            Some(SpatialWindow {
                stride: stride[dim],
                padding: begin,
                dilation: dilation[dim],
                end,
            })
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

/// Whether the channel counts describe a depthwise convolution (one input and one output channel
/// per group across more than one group), which staged convolutions decline.
pub(crate) fn is_depthwise_channels(
    groups: usize,
    input_channels: usize,
    output_channels: usize,
    filter_count: usize,
    per_group_channels: usize,
) -> bool {
    groups > 1
        && per_group_channels == 1
        && filter_count == groups
        && output_channels == groups
        && input_channels == groups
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
        options,
        (weight_shape[0], weight_shape[0], weight_shape[N + 1]),
        elems(input.dtype, weight.dtype, input.dtype),
        |client, windows, dtypes| {
            ConvTensors::forward(
                client,
                binding(input.clone()),
                binding(weight.clone()),
                bias.cloned().map(binding),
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
        options,
        (
            out_grad.meta.shape()[N + 1],
            weight_grad_shape[0],
            weight_grad_shape[N + 1],
        ),
        elems(input.dtype, out_grad.dtype, out_grad.dtype),
        |client, windows, dtypes| {
            ConvTensors::backward_weight(
                client,
                binding(input.clone()),
                binding(out_grad.clone()),
                weight_grad.clone().binding(),
                windows,
                dtypes,
            )
        },
    )
}

/// Launches `candidate` on the tensors `tensors` builds, after the declines every staged
/// convolution shares. `channels` is the output channel count, the filter count and the channels
/// per group, which tell a depthwise convolution.
fn launch_staged<const N: usize>(
    candidate: &CubeStagedConvCandidate,
    input: &CubeTensor,
    options: &ConvOptions<N>,
    (output_channels, filter_count, per_group_channels): (usize, usize, usize),
    dtypes: MatmulElems,
    tensors: impl FnOnce(&Client, &[SpatialWindow], MatmulElems) -> Result<ConvTensors, Decline>,
) -> Result<(), ConvSetupError> {
    let windows = windows(&options.stride, &options.padding, &options.dilation)
        .ok_or(ConvSetupError::Unknown)?;
    if is_depthwise_channels(
        options.groups,
        input.meta.shape()[N + 1],
        output_channels,
        filter_count,
        per_group_channels,
    ) {
        return Err(Decline::Unserved {
            why: "depthwise convolution is unserved by staged convolution",
        }
        .into());
    }
    if !features_support_elements(&input.client.properties().features, &dtypes) {
        return Err(Decline::Unserved {
            why: "the device offers no matrix instruction for these convolution elements",
        }
        .into());
    }
    let tensors = tensors(&input.client, &windows, dtypes)?;
    candidate.launch(tensors)?;
    Ok(())
}

/// The channels-last data gradient on the tile path at `candidate`'s setting, written into
/// `in_grad`.
///
/// # Errors
///
/// Whatever the tile path declines, in which case nothing was launched.
pub(crate) fn dgrad_tile<const N: usize>(
    candidate: &CubeStagedConvCandidate,
    out_grad: &CubeTensor,
    weights: &CubeTensor,
    in_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let windows = windows(&options.stride, &options.padding, &options.dilation)
        .ok_or(ConvSetupError::Unknown)?;
    if is_depthwise_channels(
        options.groups,
        in_grad.meta.shape()[N + 1],
        out_grad.meta.shape()[N + 1],
        weights.meta.shape()[0],
        weights.meta.shape()[N + 1],
    ) {
        return Err(Decline::Unserved {
            why: "depthwise convolution is unserved by staged convolution",
        }
        .into());
    }
    let dtypes = elems(out_grad.dtype, weights.dtype, out_grad.dtype);
    if !features_support_elements(&out_grad.client.properties().features, &dtypes) {
        return Err(Decline::Unserved {
            why: "the device offers no matrix instruction for these convolution elements",
        }
        .into());
    }
    let client = out_grad.client.clone();
    let tensors = ConvTensors::backward_data(
        &client,
        binding(out_grad.clone()),
        binding(weights.clone()),
        in_grad.clone().binding(),
        &windows,
        dtypes,
    )?;
    candidate.launch(tensors)?;
    Ok(())
}

/// Whether `features` advertise a plane matrix instruction multiplying `dtypes`'s global inputs
/// into its register accumulator, which every staged convolution setting requires.
pub(crate) fn features_support_elements(features: &Features, dtypes: &MatmulElems) -> bool {
    let e2m1 = ElemType::Float(FloatKind::E2M1);
    let (lhs, rhs, sum) = (dtypes.lhs_global, dtypes.rhs_global, dtypes.acc_register);
    if lhs == e2m1 || rhs == e2m1 {
        return false;
    }
    let matmul = &features.matmul;
    matmul
        .cmma
        .iter()
        .chain(matmul.mma.iter())
        .any(|config| config.a_type == lhs && config.b_type == rhs && config.cd_type == sum)
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubek::std::devices;

    #[test]
    fn depthwise_channels_matches_only_one_channel_per_group_across_multiple_groups() {
        assert!(!is_depthwise_channels(1, 32, 64, 64, 32));
        assert!(!is_depthwise_channels(1, 1, 1, 1, 1));
        assert!(!is_depthwise_channels(4, 32, 64, 64, 8));
        assert!(!is_depthwise_channels(4, 4, 8, 8, 1));
        assert!(is_depthwise_channels(32, 32, 32, 32, 1));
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
            &f16_elems
        ));
        assert!(!features_support_elements(
            &nvidia_hw.properties.features,
            &f32_elems
        ));

        let no_mma_hw = devices::m2_pro();
        assert!(!features_support_elements(
            &no_mma_hw.properties.features,
            &f32_elems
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
            &f32_elems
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
            &bf16_elems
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
        let input = from_data(TensorData::new(vec![1.0_f32; 25], [1, 5, 5, 1]), &device);
        let weight_grad = from_data(TensorData::new(vec![1.0_f32; 18], [2, 3, 3, 1]), &device);
        let grad = from_data(TensorData::new(vec![1.0_f32; 18], [1, 3, 3, 2]), &device);
        let options = ConvOptions::new([1; 2], [0; 2], [1; 2], 1);
        let f32_elems = elems(DType::F32, DType::F32, DType::F32);
        if features_support_elements(&input.client.properties().features, &f32_elems) {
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
