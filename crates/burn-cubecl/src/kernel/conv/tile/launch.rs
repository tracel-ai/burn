use super::conv_tile_autotune;
use crate::{ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::{ConvOptions, conv::calculate_conv_output_sizes};
use burn_std::Shape;
use cubek::{
    convolution::{
        ConvolutionInputs, EndPadding, SpatialWindow, components::ConvSetupError,
        kernels::tiled::ConvTensors,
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

fn elems(lhs: &CubeTensor, rhs: &CubeTensor, out: &CubeTensor) -> MatmulElems {
    MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(lhs.dtype),
        rhs: dtype_to_storage_type(rhs.dtype),
        out: dtype_to_storage_type(out.dtype),
    })
}

/// The channels-last forward convolution on the tile path.
///
/// # Errors
///
/// Whatever the tile path declines, in which case nothing was launched.
pub(crate) fn conv_tile<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
) -> Result<CubeTensor, ConvSetupError> {
    let kernel = &weight.meta.shape()[1..N + 1];
    let mut shape = calculate_conv_output_sizes(
        kernel,
        &options.stride,
        &options.padding,
        &options.dilation,
        &input.meta.shape()[1..N + 1],
    );
    shape.insert(0, input.meta.shape()[0]);
    shape.push(weight.meta.shape()[0]);
    let out = empty_device_dtype(
        input.client.clone(),
        input.device.clone(),
        shape.into(),
        input.dtype,
    );
    let client = input.client.clone();
    let dtypes = elems(&input, &weight, &out);
    let tensors = ConvTensors::of(
        &client,
        ConvolutionInputs::Forward {
            input: binding(input),
            weight: binding(weight),
            bias: bias.map(binding),
            out: out.clone().binding(),
        },
        &windows(&options).ok_or(ConvSetupError::Unknown)?,
        dtypes,
    )?;
    if out.meta.num_elements() > 0 {
        conv_tile_autotune(&client, tensors)?;
    }
    Ok(out)
}

/// The channels-last weight gradient on the tile path.
///
/// # Errors
///
/// Whatever the tile path declines, in which case nothing was launched.
pub(crate) fn wgrad_tile<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_shape: Shape,
    options: ConvOptions<N>,
) -> Result<CubeTensor, ConvSetupError> {
    let weight_grad = empty_device_dtype(
        input.client.clone(),
        input.device.clone(),
        weight_shape,
        out_grad.dtype,
    );
    let client = input.client.clone();
    let dtypes = elems(&input, &out_grad, &weight_grad);
    let tensors = ConvTensors::of(
        &client,
        ConvolutionInputs::BackwardWeight {
            input: binding(input),
            out_grad: binding(out_grad),
            weight_grad: weight_grad.clone().binding(),
        },
        &windows(&options).ok_or(ConvSetupError::Unknown)?,
        dtypes,
    )?;
    if weight_grad.meta.num_elements() > 0 {
        conv_tile_autotune(&client, tensors)?;
    }
    Ok(weight_grad)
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
            conv_tile(input.clone(), weight, None, options.clone()),
            wgrad_tile(input, grad, shape, options),
        ] {
            assert!(matches!(
                result,
                Err(ConvSetupError::Matmul(MatmulSetupError::InvalidConfig(_)))
            ));
        }
    }
}
