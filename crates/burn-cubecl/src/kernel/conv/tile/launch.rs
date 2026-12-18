use super::{conv_tile_autotune, staged_supports_elements};
use crate::{ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn_backend::DType;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::{ConvOptions, conv::calculate_conv_output_sizes};
use burn_std::Shape;
use cubecl::tile::launch::Decline;
use cubek::{
    convolution::{
        EndPadding, SpatialWindow, components::ConvSetupError, kernels::tiled::ConvTensors,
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
fn windows<const N: usize>(options: &ConvOptions<N>) -> Option<[SpatialWindow; N]> {
    let mut windows = [SpatialWindow {
        stride: 1,
        padding: 0,
        dilation: 1,
        end: EndPadding::AsBeginning,
    }; N];
    for (dim, window) in windows.iter_mut().enumerate() {
        let (begin, end) = options.padding[dim];
        let end = match (end == begin, end == 0) {
            (true, _) => EndPadding::AsBeginning,
            (false, true) => EndPadding::Omitted,
            (false, false) => return None,
        };
        *window = SpatialWindow {
            stride: options.stride[dim],
            padding: begin,
            dilation: options.dilation[dim],
            end,
        };
    }
    Some(windows)
}

fn elems(lhs: DType, rhs: DType, out: DType) -> MatmulElems {
    MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(lhs),
        rhs: dtype_to_storage_type(rhs),
        out: dtype_to_storage_type(out),
    })
}

/// Whether the channel counts describe a depthwise convolution (one input and one output channel
/// per group across more than one group), which staged convolutions decline.
fn is_depthwise_channels(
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

/// The channels-last forward convolution on the tile path.
///
/// # Errors
///
/// Whatever the tile path declines, in which case nothing was launched.
pub(crate) fn conv_tile<const N: usize>(
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: Option<&CubeTensor>,
    options: &ConvOptions<N>,
) -> Result<CubeTensor, ConvSetupError> {
    let windows = windows(options).ok_or(ConvSetupError::Unknown)?;
    let input_shape = input.meta.shape();
    let weight_shape = weight.meta.shape();
    if is_depthwise_channels(
        options.groups,
        input_shape[N + 1],
        weight_shape[0],
        weight_shape[0],
        weight_shape[N + 1],
    ) {
        return Err(Decline::Unserved {
            why: "depthwise convolution is unserved by staged convolution",
        }
        .into());
    }
    let dtypes = elems(input.dtype, weight.dtype, input.dtype);
    if !staged_supports_elements(&input.client, &dtypes) {
        return Err(Decline::Unserved {
            why: "the device offers no matrix instruction for these convolution elements",
        }
        .into());
    }
    let kernel = &weight_shape[1..N + 1];
    let mut shape = calculate_conv_output_sizes(
        kernel,
        &options.stride,
        &options.padding,
        &options.dilation,
        &input_shape[1..N + 1],
    );
    shape.insert(0, input_shape[0]);
    shape.push(weight_shape[0]);
    let out = empty_device_dtype(
        input.client.clone(),
        input.device.clone(),
        shape.into(),
        input.dtype,
    );
    let client = input.client.clone();
    let tensors = ConvTensors::forward(
        &client,
        binding(input.clone()),
        binding(weight.clone()),
        bias.cloned().map(binding),
        out.clone().binding(),
        &windows,
        dtypes,
    )?;
    conv_tile_autotune(tensors)?;
    Ok(out)
}

/// The channels-last weight gradient on the tile path.
///
/// # Errors
///
/// Whatever the tile path declines, in which case nothing was launched.
pub(crate) fn wgrad_tile<const N: usize>(
    input: &CubeTensor,
    out_grad: &CubeTensor,
    weight_shape: &Shape,
    options: &ConvOptions<N>,
) -> Result<CubeTensor, ConvSetupError> {
    let windows = windows(options).ok_or(ConvSetupError::Unknown)?;
    if is_depthwise_channels(
        options.groups,
        input.meta.shape()[N + 1],
        out_grad.meta.shape()[N + 1],
        weight_shape[0],
        weight_shape[N + 1],
    ) {
        return Err(Decline::Unserved {
            why: "depthwise convolution is unserved by staged convolution",
        }
        .into());
    }
    let dtypes = elems(input.dtype, out_grad.dtype, out_grad.dtype);
    if !staged_supports_elements(&input.client, &dtypes) {
        return Err(Decline::Unserved {
            why: "the device offers no matrix instruction for these convolution elements",
        }
        .into());
    }
    let weight_grad = empty_device_dtype(
        input.client.clone(),
        input.device.clone(),
        weight_shape.clone(),
        out_grad.dtype,
    );
    let client = input.client.clone();
    let tensors = ConvTensors::backward_weight(
        &client,
        binding(input.clone()),
        binding(out_grad.clone()),
        weight_grad.clone().binding(),
        &windows,
        dtypes,
    )?;
    conv_tile_autotune(tensors)?;
    Ok(weight_grad)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn depthwise_channels_matches_only_one_channel_per_group_across_multiple_groups() {
        assert!(!is_depthwise_channels(1, 32, 64, 64, 32));
        assert!(!is_depthwise_channels(1, 1, 1, 1, 1));
        assert!(!is_depthwise_channels(4, 32, 64, 64, 8));
        assert!(!is_depthwise_channels(4, 4, 8, 8, 1));
        assert!(is_depthwise_channels(32, 32, 32, 32, 1));
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::{CubeDevice, ops::from_data};
    use burn_backend::TensorData;
    use cubek::matmul::definition::MatmulSetupError;

    #[test]
    fn unserved_convolutions_return_to_the_forward_and_weight_gradient_tuners() {
        // CUDA offers TF32 matrix instructions, but these staged convolutions read F32 as stored.
        let device = CubeDevice::cuda(0).unwrap();
        let input = from_data(TensorData::new(vec![1.0_f32; 25], [1, 5, 5, 1]), &device);
        let weight = from_data(TensorData::new(vec![1.0_f32; 18], [2, 3, 3, 1]), &device);
        let grad = from_data(TensorData::new(vec![1.0_f32; 18], [1, 3, 3, 2]), &device);
        let options = ConvOptions::new([1; 2], [0; 2], [1; 2], 1);
        let shape = weight.meta.shape().clone();

        for result in [
            conv_tile(&input, &weight, None, &options),
            wgrad_tile(&input, &grad, &shape, &options),
        ] {
            assert!(matches!(
                result,
                Err(ConvSetupError::Matmul(MatmulSetupError::InvalidConfig(_)))
            ));
        }
    }
}
