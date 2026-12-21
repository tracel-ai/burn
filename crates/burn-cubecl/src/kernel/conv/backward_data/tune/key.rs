use super::base::ConvDataCall;
use crate::{
    kernel::conv::{ConvRaceKey, channel_alignment, read_width},
    tensor::CubeTensor,
};
use burn_backend::ops::ConvOptions;

/// The key of the data gradient `call` states.
pub(super) fn create_key<const N: usize>(call: &ConvDataCall<N>) -> ConvRaceKey {
    let ConvDataCall {
        out_grad,
        weights,
        in_grad,
        options,
    } = call;
    data_key(out_grad, weights, in_grad, options)
}

/// The key of the data gradient of `out_grad` and `weights` into `in_grad`: the lhs is the output
/// gradient and the rhs the weight, and the extents are the convolution's own, those of `in_grad`.
pub(super) fn data_key<const N: usize>(
    out_grad: &CubeTensor,
    weights: &CubeTensor,
    in_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> ConvRaceKey {
    let dim_c = in_grad.meta.shape().num_dims() - 1;
    let out_channels = out_grad.meta.shape()[dim_c];
    let (lhs_shape_align, lhs_stride_align) = channel_alignment(out_grad, out_channels);
    let (rhs_shape_align, rhs_stride_align) =
        channel_alignment(weights, weights.meta.shape()[dim_c]);

    ConvRaceKey::new(
        weights.meta.shape()[1..dim_c].to_vec(),
        options.stride.to_vec(),
        options.padding.to_vec(),
        options.dilation.to_vec(),
        options.groups,
        in_grad.meta.shape()[dim_c],
        weights.meta.shape()[0],
        in_grad.meta.shape()[1..dim_c].to_vec(),
        out_grad.meta.shape()[0],
        false,
        out_grad.dtype,
        lhs_shape_align,
        lhs_stride_align,
        rhs_shape_align,
        rhs_stride_align,
        read_width(out_grad, options.groups),
        read_width(weights, 1),
    )
}
