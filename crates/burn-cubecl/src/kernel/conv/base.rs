use burn_backend::ops::{ConvOptions, conv::calculate_conv_output_sizes};
use burn_std::Shape;
use cubek::convolution::{AcceleratedTileKind, components::ConvSetupError};

#[cfg(feature = "autotune")]
use crate::kernel::conv::{backward_weight::wgrad_autotune, dgrad_autotune};
use crate::{
    kernel::conv::{
        backward_data::{fallback::conv_data_backward_fallback, implicit_gemm::*},
        backward_weight::{fallback::conv_weight_backward_fallback, implicit_gemm::*},
        forward::implicit_gemm::conv_gemm_simple_sync,
    },
    kernel::into_contiguous_aligned,
    ops::{
        numeric::{empty_device_contiguous_dtype, empty_device_dtype},
        permute, permute_nchw_to_nhwc, permute_nchw_to_nhwc_shape, permute_nhwc_to_nchw,
    },
    tensor::CubeTensor,
};

#[cfg(feature = "autotune")]
use super::check_pointwise;
use super::conv_direct;
#[cfg(feature = "autotune")]
use super::forward::{ConvForwardCall, conv_race};
#[cfg(feature = "autotune")]
use super::wgrad_tile;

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

/// Whether the weight gradient tries the tile path before `strategy`'s own candidates. A pointwise
/// convolution under autotune is one matmul, so it leaves the tile path to be raced against it.
#[cfg(feature = "autotune")]
fn wgrad_tile_goes_first<const N: usize>(
    strategy: &ConvStrategy,
    kernel_shape: &[usize],
    options: &ConvOptions<N>,
) -> bool {
    match strategy {
        ConvStrategy::Direct => false,
        ConvStrategy::Autotune => check_pointwise(kernel_shape, options).is_err(),
        ConvStrategy::ImplicitGemm => true,
    }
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
        ConvStrategy::Direct => conv_direct::<N>(input, weight, bias, options, out),
        #[cfg(feature = "autotune")]
        ConvStrategy::Autotune => {
            conv_race::<N>(ConvForwardCall {
                input,
                weight,
                bias,
                options,
                out,
            });
            Ok(())
        }
        ConvStrategy::ImplicitGemm => {
            if options.groups != 1 {
                conv_direct::<N>(input, weight, bias, options, out)
            } else {
                conv_gemm_simple_sync::<N>(
                    input,
                    weight,
                    bias,
                    options,
                    out,
                    AcceleratedTileKind::Cmma,
                )
            }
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

    #[cfg(feature = "autotune")]
    if wgrad_tile_goes_first(&strategy, &weight_shape[1..N + 1], &options) {
        let tiled = wgrad_tile::<N>(&input, &out_grad, &weight_shape, &options);
        if let Ok(weight_grad) = tiled {
            return Ok(permute_nhwc_to_nchw(weight_grad));
        }
    }
    let weight_grad = match strategy {
        ConvStrategy::Direct => {
            conv_weight_backward_fallback::<N>(input, out_grad, weight_shape, options)
        }
        #[cfg(feature = "autotune")]
        ConvStrategy::Autotune => Ok(wgrad_autotune::<N>(input, out_grad, weight_shape, options)),
        ConvStrategy::ImplicitGemm => {
            if options.groups != 1 {
                conv_weight_backward_fallback::<N>(input, out_grad, weight_shape, options)
            } else {
                wgrad_gemm_simple_sync::<N>(
                    input,
                    out_grad,
                    weight_shape,
                    options,
                    AcceleratedTileKind::Cmma,
                )
            }
        }
    }?;

    Ok(permute_nhwc_to_nchw(weight_grad))
}

/// Performs an N-dimensional convolution backwards data pass with the given strategy
///
/// * `input` - The input feature map
/// * `weight` - The weights (filter) applied to each kernel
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

    let weight_grad = match strategy {
        ConvStrategy::Direct => {
            conv_data_backward_fallback::<N>(out_grad, weights, in_shape, options)?
        }
        #[cfg(feature = "autotune")]
        ConvStrategy::Autotune => dgrad_autotune::<N>(out_grad, weights, in_shape, options),
        ConvStrategy::ImplicitGemm => {
            if options.groups != 1 || options.stride.iter().any(|&s| s != 1) {
                conv_data_backward_fallback::<N>(out_grad, weights, in_shape, options)?
            } else {
                dgrad_gemm_simple_sync::<N>(
                    out_grad,
                    weights,
                    in_shape,
                    options,
                    AcceleratedTileKind::Cmma,
                )?
            }
        }
    };

    Ok(permute_nhwc_to_nchw(weight_grad))
}

#[cfg(all(test, feature = "autotune"))]
mod tests {
    use super::*;

    #[test]
    fn only_a_pointwise_autotuned_convolution_leaves_the_tile_path_to_the_race() {
        let unit = ConvOptions::new([1; 2], [0; 2], [1; 2], 1);
        let strided = ConvOptions::new([2; 2], [0; 2], [1; 2], 1);

        assert!(!wgrad_tile_goes_first(
            &ConvStrategy::Autotune,
            &[1, 1],
            &unit
        ));
        assert!(wgrad_tile_goes_first(
            &ConvStrategy::Autotune,
            &[3, 3],
            &unit
        ));
        assert!(wgrad_tile_goes_first(
            &ConvStrategy::Autotune,
            &[1, 1],
            &strided
        ));
        assert!(wgrad_tile_goes_first(
            &ConvStrategy::ImplicitGemm,
            &[1, 1],
            &unit
        ));
        assert!(!wgrad_tile_goes_first(
            &ConvStrategy::Direct,
            &[3, 3],
            &unit
        ));
    }
}
