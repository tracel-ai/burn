use burn_backend::{DType, cubecl::dtype_to_storage_type, ops::ConvOptions};
use cubek::convolution::{
    ConvolutionArgs, DepthwiseWeightBackwardTensors, components::ConvSetupError,
    launch_depthwise_weight_backward,
};

use crate::{
    kernel::{conv::conv_direct, into_contiguous_aligned},
    ops::{permute, reshape, swap_dims},
    tensor::CubeTensor,
};

/// Spatially split F32 depthwise weight gradients, written into `weight_grad`.
pub fn wgrad_depthwise<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    if N != 2
        || input.dtype != DType::F32
        || options.groups != input.meta.shape()[N + 1]
        || weight_grad.meta.shape()[N + 1] != 1
    {
        return Err(ConvSetupError::Unknown);
    }
    let padding = options.padding_begin();
    let client = input.client.clone();
    let dtype = input.dtype;
    launch_depthwise_weight_backward(
        &client,
        DepthwiseWeightBackwardTensors {
            input: input.binding(),
            out_grad: out_grad.binding(),
            weight_grad: weight_grad.binding(),
        },
        ConvolutionArgs {
            stride: [options.stride[0], options.stride[1]],
            padding: [padding[0], padding[1]],
            dilation: [options.dilation[0], options.dilation[1]],
        },
        options.groups,
        dtype_to_storage_type(dtype),
    )
}

/// The weight gradient of a depthwise convolution as one grouped direct convolution, written
/// into `weight_grad`.
///
/// A per-group floor launches a kernel per channel, and a depthwise convolution has one group per
/// channel. Folding the batch into the channels turns it into one launch: the input becomes one
/// image of `channels * batch` channels ordered so a channel's batch elements are adjacent, the
/// gradient `channels * multiplier` filters of `batch` channels each, and `groups = channels` cuts
/// the image so filter `o` sees the batch of input channel `o / multiplier` and nothing else.
///
/// The folded image and the gradient laid batch-last, one pass over each activation, are
/// workspaces of this call alone, since the direct kernel reads channels at unit stride.
pub(crate) fn wgrad_depthwise_folded<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let rank = input.meta.num_dims();
    let dim_c = rank - 1;
    let batch_size = input.meta.shape()[0];
    let channels = input.meta.shape()[dim_c];
    if options.groups == 1 || options.groups != channels {
        return Err(ConvSetupError::Unknown);
    }

    // `[N, ..spatial, C]` -> `[1, ..spatial, C * N]`.
    let mut rolled_axes = (1..rank).collect::<Vec<_>>();
    rolled_axes.push(0);
    let mut image_shape = vec![1];
    image_shape.extend(input.meta.shape()[1..dim_c].iter().copied());
    image_shape.push(channels * batch_size);
    let image = reshape(permute(input, &rolled_axes), image_shape.into());

    // `[N, ..out spatial, C_out]` -> `[C_out, ..out spatial, N]`, the gradient read as `C_out`
    // filters of `N` channels, written into the gradient `[1, ..kernel, C_out]`.
    let filter = into_contiguous_aligned(swap_dims(out_grad, 0, dim_c));
    let swapped =
        ConvOptions::new_with_padding(options.dilation, options.padding, options.stride, channels);
    conv_direct::<N>(
        image,
        filter,
        None,
        swapped,
        swap_dims(weight_grad, 0, dim_c),
    )
}
