use super::base::ConvForwardCall;
use crate::{
    kernel::conv::{ConvForwardKey, channel_alignment},
    tensor::CubeTensor,
};
use cubecl::tile::layout::ElemAlignment;

/// The key of the convolution `call` states.
pub(super) fn create_key<const N: usize>(call: &ConvForwardCall<N>) -> ConvForwardKey {
    let ConvForwardCall {
        input,
        weight,
        bias,
        options,
        ..
    } = call;
    let dim_c = input.meta.shape().num_dims() - 1;
    let in_channels = input.meta.shape()[dim_c];
    let (lhs_shape_align, lhs_stride_align) = channel_alignment(input, in_channels);
    let (rhs_shape_align, rhs_stride_align) = channel_alignment(weight, in_channels);

    ConvForwardKey::new(
        weight.meta.shape()[1..dim_c].to_vec(),
        options.stride.to_vec(),
        options.padding.to_vec(),
        options.dilation.to_vec(),
        options.groups,
        in_channels,
        weight.meta.shape()[0],
        input.meta.shape()[1..dim_c].to_vec(),
        input.meta.shape()[0],
        bias.is_some(),
        input.dtype,
        lhs_shape_align,
        lhs_stride_align,
        rhs_shape_align,
        rhs_stride_align,
        read_width(input, options.groups),
        read_width(weight, 1),
    )
}

/// The widest width, as a power of two, a key tells apart.
const MOST_WIDTH_POWER: u32 = 5;

/// How wide the tile path can read `tensor` along its channels, which it splits into `groups`,
/// from the strides and start it has.
fn read_width(tensor: &CubeTensor, groups: usize) -> usize {
    let (dims, steps) = grouped_channels(tensor, groups);
    let alignment = ElemAlignment::new(&dims, &steps);
    let start =
        ElemAlignment::at_start(tensor.handle.offset_start.unwrap_or(0), tensor.dtype.size());
    (0..=MOST_WIDTH_POWER)
        .map(|power| 1usize << power)
        .take_while(|&width| alignment.admits(width) && start.admits(width))
        .last()
        .unwrap_or(1)
}

/// The shape and strides of `tensor` with its channel axis split into `groups` groups of channels.
fn grouped_channels(tensor: &CubeTensor, groups: usize) -> (Vec<usize>, Vec<usize>) {
    let shape = tensor.meta.shape();
    let strides = tensor.meta.strides();
    let dim_c = shape.num_dims() - 1;
    let mut dims = shape.iter().copied().collect::<Vec<_>>();
    let mut steps = strides.iter().copied().collect::<Vec<_>>();
    match groups {
        1 => {}
        _ => {
            let per_group = shape[dim_c] / groups;
            dims[dim_c] = per_group;
            dims.insert(dim_c, groups);
            steps.insert(dim_c, per_group * strides[dim_c]);
        }
    }
    (dims, steps)
}
