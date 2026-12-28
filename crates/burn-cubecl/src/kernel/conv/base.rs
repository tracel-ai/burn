use burn_backend::ops::{ConvOptions, conv::calculate_conv_output_sizes};
use burn_std::Shape;
use cubek::convolution::{AcceleratedTileKind, components::ConvSetupError};

use crate::{
    kernel::conv::{
        backward_data::{dgrad_direct, dgrad_gemm_simple_sync},
        backward_weight::{wgrad_direct, wgrad_gemm_simple_sync},
        forward::implicit_gemm::conv_gemm_simple_sync,
    },
    kernel::{into_contiguous, into_contiguous_aligned},
    ops::{
        numeric::{empty_device_contiguous_dtype, empty_device_dtype, zeros_client},
        permute, permute_nchw_to_nhwc, permute_nchw_to_nhwc_shape, permute_nhwc_to_nchw,
    },
    tensor::CubeTensor,
};

#[cfg(feature = "autotune")]
use super::{
    backward_data::{ConvDataCall, conv_data_race},
    backward_weight::{ConvWeightCall, conv_weight_race},
    forward::{ConvForwardCall, conv_forward_race},
};
use super::{conv_direct, im2col::are_rows_contiguous};

/// The strategy to be used when launching a convolution kernel.
pub enum ConvStrategy {
    /// A simple direct convolution.
    Direct,
    #[cfg(feature = "autotune")]
    /// Using autotune to choose the best kernel based on runtime information.
    Autotune,
    /// Implicit GEMM implementation of convolution. Lower memory usage but requires CMMA and
    /// has constraints on tensor shape.
    ImplicitGemm,
}

impl Default for ConvStrategy {
    fn default() -> Self {
        // if autotune is enabled, default to autotune
        #[cfg(feature = "autotune")]
        return ConvStrategy::Autotune;

        // if autotune is disabled, default to the more memory-conservative algorithm
        #[cfg(not(feature = "autotune"))]
        ConvStrategy::Direct
    }
}

/// Performs an N-dimensional convolution with the given strategy
///
/// * `input` - The input feature map
/// * `weight` - The weights (filter) applied to each kernel
/// * `bias` - The bias added to each channel
/// * `options` - The options to use for the convolution
/// * `strategy` - The convolution algorithm to use. Autotune will pick the fastest available option.
pub fn conv_forward<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    strategy: ConvStrategy,
) -> Result<CubeTensor, ConvSetupError> {
    let input = permute_nchw_to_nhwc(input);
    let weight = permute_nchw_to_nhwc(weight);

    let out = conv_forward_nhwc(input, weight, bias, options, strategy)?;

    Ok(permute_nhwc_to_nchw(out))
}

/// Performs an N-dimensional convolution with the given strategy on NHWC inputs/outputs
///
/// * `input` - The input feature map
/// * `weight` - The weights (filter) applied to each kernel
/// * `bias` - The bias added to each channel
/// * `options` - The options to use for the convolution
/// * `strategy` - The convolution algorithm to use. Autotune will pick the fastest available option.
pub fn conv_forward_nhwc<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    strategy: ConvStrategy,
) -> Result<CubeTensor, ConvSetupError> {
    let in_channels = input.meta.shape()[N + 1];
    let (input, weight) = (channels_contiguous(input), channels_contiguous(weight));
    let bias = bias.map(channels_contiguous);
    let weight = depthwise_channels_innermost::<N>(weight, options.groups, in_channels);
    let mut shape = calculate_conv_output_sizes(
        &weight.meta.shape()[1..N + 1],
        &options.stride,
        &options.padding,
        &options.dilation,
        &input.meta.shape()[1..N + 1],
    );
    shape.insert(0, input.meta.shape()[0]);
    shape.push(weight.meta.shape()[0]);
    let shape = Shape::from(shape);
    if shape.num_elements() == 0 {
        return Ok(empty_device_dtype(
            input.client.clone(),
            input.device.clone(),
            shape,
            input.dtype,
        ));
    }
    let out = empty_device_contiguous_dtype(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.dtype,
    );
    conv_forward_into::<N>(input, weight, bias, options, strategy, out.clone())?;
    Ok(out)
}

/// Writes the convolution into `out`, a dense tensor of its output shape that no candidate of the
/// strategy needs zeroed.
fn conv_forward_into<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    strategy: ConvStrategy,
    out: CubeTensor,
) -> Result<(), ConvSetupError> {
    match strategy {
        #[cfg(feature = "autotune")]
        ConvStrategy::Autotune => {
            conv_forward_race::<N>(ConvForwardCall {
                input,
                weight,
                bias,
                options,
                out,
            });
            Ok(())
        }
        ConvStrategy::ImplicitGemm if options.groups == 1 => {
            conv_gemm_simple_sync::<N>(input, weight, bias, options, out, AcceleratedTileKind::Cmma)
        }
        ConvStrategy::Direct | ConvStrategy::ImplicitGemm => {
            conv_direct::<N>(input, weight, bias, options, out)
        }
    }
}

/// `tensor` with its channels contiguous, copied once at the op's entry so no kernel copies it.
fn channels_contiguous(tensor: CubeTensor) -> CubeTensor {
    let dim_c = tensor.meta.num_dims() - 1;
    match tensor.meta.strides()[dim_c] != 1 {
        true => into_contiguous_aligned(tensor),
        false => tensor,
    }
}

/// `tensor` with its channels, its positions and its batch contiguous, so the pointwise lowerings
/// read it as a `[positions, channels]` matrix without a copy of their own. A dimension of size one
/// may keep any stride.
fn positions_contiguous(tensor: CubeTensor) -> CubeTensor {
    match are_rows_contiguous(tensor.meta.shape(), tensor.meta.strides()) {
        true => tensor,
        false => into_contiguous(tensor),
    }
}

/// A depthwise `[channels, taps.., 1]` weight laid out with its channels contiguous, so the
/// depthwise kernels read it wide; any other weight as it is.
fn depthwise_channels_innermost<const N: usize>(
    weight: CubeTensor,
    groups: usize,
    in_channels: usize,
) -> CubeTensor {
    let shape = weight.meta.shape();
    let depthwise =
        N == 2 && groups > 1 && groups == in_channels && shape[0] == groups && shape[N + 1] == 1;
    match depthwise && weight.meta.strides()[0] != 1 {
        true => {
            let laid = into_contiguous_aligned(permute(weight, &[1, 2, 0, 3]));
            permute(laid, &[2, 0, 1, 3])
        }
        false => weight,
    }
}

/// Performs an N-dimensional convolution backwards pass with regard to weight, with the given strategy
///
/// * `input` - The input feature map
/// * `out_grad` - The output gradients
/// * `weight_shape` - The shape of the weights/weight gradients
/// * `options` - The options used for the convolution
/// * `strategy` - The convolution algorithm to use. Autotune will pick the fastest available option.
pub fn conv_weight_backward<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_shape: Shape,
    options: ConvOptions<N>,
    strategy: ConvStrategy,
) -> Result<CubeTensor, ConvSetupError> {
    let input = permute_nchw_to_nhwc(input);
    let out_grad = permute_nchw_to_nhwc(out_grad);
    let weight_shape = permute_nchw_to_nhwc_shape(weight_shape);
    let dtype = out_grad.dtype;
    if weight_shape.num_elements() == 0 {
        return Ok(permute_nhwc_to_nchw(empty_device_dtype(
            input.client.clone(),
            input.device.clone(),
            weight_shape,
            dtype,
        )));
    }
    if input.meta.num_elements() == 0 || out_grad.meta.num_elements() == 0 {
        return Ok(permute_nhwc_to_nchw(zeros_client(
            input.client.clone(),
            input.device.clone(),
            weight_shape,
            dtype,
        )));
    }

    let (input, out_grad) = (positions_contiguous(input), positions_contiguous(out_grad));
    let weight_grad = empty_device_contiguous_dtype(
        input.client.clone(),
        input.device.clone(),
        weight_shape,
        dtype,
    );
    conv_weight_backward_into::<N>(input, out_grad, weight_grad.clone(), options, strategy)?;

    Ok(permute_nhwc_to_nchw(weight_grad))
}

/// Writes the weight gradient into `weight_grad`, a dense tensor of the weight's shape that no
/// candidate of the strategy needs zeroed.
fn conv_weight_backward_into<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
    strategy: ConvStrategy,
) -> Result<(), ConvSetupError> {
    match strategy {
        #[cfg(feature = "autotune")]
        ConvStrategy::Autotune => {
            conv_weight_race::<N>(ConvWeightCall {
                input,
                out_grad,
                weight_grad,
                options,
            });
            Ok(())
        }
        ConvStrategy::ImplicitGemm if options.groups == 1 => wgrad_gemm_simple_sync::<N>(
            input,
            out_grad,
            weight_grad,
            options,
            AcceleratedTileKind::Cmma,
        ),
        ConvStrategy::Direct | ConvStrategy::ImplicitGemm => {
            wgrad_direct::<N>(input, out_grad, weight_grad, options)
        }
    }
}

/// Performs an N-dimensional convolution backwards data pass with the given strategy
///
/// * `out_grad` - The output gradients
/// * `weights` - The weights (filter) applied to each kernel
/// * `in_shape` - The shape of the input to the layer
/// * `options` - The options to use for the convolution
/// * `strategy` - The convolution algorithm to use. Autotune will pick the fastest available option.
pub fn conv_data_backward<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    in_shape: Shape,
    options: ConvOptions<N>,
    strategy: ConvStrategy,
) -> Result<CubeTensor, ConvSetupError> {
    let out_grad = permute_nchw_to_nhwc(out_grad);
    let weights = permute_nchw_to_nhwc(weights);
    let in_shape = permute_nchw_to_nhwc_shape(in_shape);
    let dtype = out_grad.dtype;
    if in_shape.num_elements() == 0 {
        return Ok(permute_nhwc_to_nchw(empty_device_dtype(
            out_grad.client.clone(),
            out_grad.device.clone(),
            in_shape,
            dtype,
        )));
    }
    if out_grad.meta.num_elements() == 0 || weights.meta.num_elements() == 0 {
        return Ok(permute_nhwc_to_nchw(zeros_client(
            out_grad.client.clone(),
            out_grad.device.clone(),
            in_shape,
            dtype,
        )));
    }

    let (out_grad, weights) = (positions_contiguous(out_grad), channels_contiguous(weights));
    let in_grad = empty_device_contiguous_dtype(
        out_grad.client.clone(),
        out_grad.device.clone(),
        in_shape,
        dtype,
    );
    conv_data_backward_into::<N>(out_grad, weights, in_grad.clone(), options, strategy)?;

    Ok(permute_nhwc_to_nchw(in_grad))
}

/// Writes the data gradient into `in_grad`, a dense tensor of the input's shape that no candidate
/// of the strategy needs zeroed.
fn conv_data_backward_into<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    in_grad: CubeTensor,
    options: ConvOptions<N>,
    strategy: ConvStrategy,
) -> Result<(), ConvSetupError> {
    match strategy {
        #[cfg(feature = "autotune")]
        ConvStrategy::Autotune => {
            conv_data_race::<N>(ConvDataCall {
                out_grad,
                weights,
                in_grad,
                options,
            });
            Ok(())
        }
        ConvStrategy::ImplicitGemm
            if options.groups == 1 && options.stride.iter().all(|&stride| stride == 1) =>
        {
            dgrad_gemm_simple_sync::<N>(
                out_grad,
                weights,
                in_grad,
                options,
                AcceleratedTileKind::Cmma,
            )
        }
        ConvStrategy::Direct | ConvStrategy::ImplicitGemm => {
            dgrad_direct::<N>(out_grad, weights, in_grad, options)
        }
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
    use crate::{
        CubeDevice,
        ops::{expand, from_data, into_data_sync},
    };
    use burn_backend::TensorData;

    fn tensor(shape: [usize; 4], value: f32) -> CubeTensor {
        let len = shape.iter().product();
        from_data(
            TensorData::new(vec![value; len], shape),
            &CubeDevice::default(),
        )
    }

    #[test]
    fn an_empty_weight_has_an_empty_gradient() {
        let options = ConvOptions::new([1; 2], [0; 2], [1; 2], 1);
        let grad = conv_weight_backward::<2>(
            tensor([1, 2, 5, 5], 1.0),
            tensor([1, 3, 3, 3], 1.0),
            Shape::new([3, 2, 0, 3]),
            options,
            ConvStrategy::Direct,
        )
        .unwrap();
        assert_eq!(grad.meta.shape().to_vec(), vec![3, 2, 0, 3]);
    }

    #[test]
    fn an_empty_input_gives_a_zero_gradient() {
        let options = ConvOptions::new([1; 2], [0; 2], [1; 2], 1);
        let grad = conv_weight_backward::<2>(
            tensor([0, 2, 5, 5], 1.0),
            tensor([0, 3, 3, 3], 1.0),
            Shape::new([3, 2, 3, 3]),
            options,
            ConvStrategy::Direct,
        )
        .unwrap();
        let values = into_data_sync(grad).try_to_vec::<f32>().unwrap();
        assert_eq!(values.len(), 54);
        assert!(values.iter().all(|&value| value == 0.0));
    }

    #[test]
    fn empty_operands_give_a_zero_data_gradient_and_an_empty_input_an_empty_one() {
        let gradient = |batch: usize| {
            conv_data_backward::<2>(
                tensor([batch, 3, 3, 3], 1.0),
                tensor([3, 2, 0, 3], 1.0),
                Shape::new([batch, 2, 5, 5]),
                ConvOptions::new([1; 2], [0; 2], [1; 2], 1),
                ConvStrategy::Direct,
            )
            .unwrap()
        };
        let values = into_data_sync(gradient(1)).try_to_vec::<f32>().unwrap();
        assert_eq!(values, vec![0.0; 50]);
        assert_eq!(gradient(0).meta.shape().to_vec(), vec![0, 2, 5, 5]);
    }

    #[test]
    fn a_strided_data_gradient_takes_the_direct_kernel_under_implicit_gemm() {
        let gradient = |strategy| {
            let grad = conv_data_backward::<2>(
                tensor([1, 3, 2, 2], 1.0),
                tensor([3, 2, 3, 3], 0.5),
                Shape::new([1, 2, 5, 5]),
                ConvOptions::new([2; 2], [0; 2], [1; 2], 1),
                strategy,
            )
            .unwrap();
            into_data_sync(grad).try_to_vec::<f32>().unwrap()
        };
        let direct = gradient(ConvStrategy::Direct);
        assert_eq!(direct[0], 1.5);
        assert_eq!(direct, gradient(ConvStrategy::ImplicitGemm));
    }

    #[test]
    fn a_batch_stride_that_is_not_the_positions_stride_is_laid_out_again() {
        // Expanding changes only the metadata: the batch stride is zero, the positions dense.
        let repeated = expand(tensor([1, 2, 2, 4], 1.0), Shape::new([4, 2, 2, 4]));
        assert_eq!(repeated.meta.strides()[0], 0);
        let laid = positions_contiguous(repeated);
        let (shape, strides) = (laid.meta.shape(), laid.meta.strides());
        assert_eq!(strides[0], strides[1] * shape[1]);
        assert!(are_rows_contiguous(shape, strides));

        let dense = tensor([2, 2, 2, 4], 1.0);
        let kept = positions_contiguous(dense.clone());
        assert_eq!(kept.meta.strides(), dense.meta.strides());
    }
}
