//! The key the forward and weight gradient races share, and the tile path's reading of it.

use super::{elems, is_depthwise_channels, windows};
use crate::{
    kernel::conv::{ConvRaceKey, channel_alignment},
    tensor::CubeTensor,
};
use burn_backend::ops::{ConvOptions, conv::calculate_conv_output_sizes};
use cubecl::tile::layout::ElemAlignment;
use cubek::convolution::{
    components::ConvolutionOperation,
    kernels::tiled::{ConvBias, CubeStagedConvTuneKey, SpatialDim},
};

/// The widest width a key tells apart is two to this power, as the tile path's key does.
const MOST_WIDTH_POWER: u32 = 5;

/// The convolution `key` states as the tile path keys `operation`, or `None` where the tile path
/// does not serve it: a depthwise convolution, or an end padding neither the beginning's nor
/// none.
pub(crate) fn staged_key(
    key: &ConvRaceKey,
    operation: ConvolutionOperation,
) -> Option<CubeStagedConvTuneKey> {
    let channels = key.in_channels_per_group();
    if is_depthwise_channels(
        key.groups,
        key.in_channels,
        key.out_channels,
        key.out_channels,
        channels,
    ) {
        return None;
    }
    let windows = windows(&key.stride, &key.padding, &key.dilation)?;
    let out = calculate_conv_output_sizes(
        &key.kernel_size,
        &key.stride,
        &key.padding,
        &key.dilation,
        &key.shape,
    );
    let dtypes = elems(key.dtype, key.dtype, key.dtype);
    Some(CubeStagedConvTuneKey {
        operation,
        lhs: dtypes.lhs_global,
        rhs: dtypes.rhs_global,
        out: dtypes.acc_global,
        sum: dtypes.acc_register,
        batch_count: key.batch_size,
        group_count: key.groups,
        in_channel_count: channels,
        out_channel_count: key.out_channels / key.groups,
        spatial: (0..windows.len())
            .map(|dim| SpatialDim {
                gathered_cells: key.shape[dim],
                tap_count: key.kernel_size[dim],
                out_cells: out[dim],
                window: windows[dim],
            })
            .collect(),
        bias: match key.has_bias {
            true => ConvBias::PerChannel,
            false => ConvBias::Absent,
        },
        lhs_width_elems: key.lhs_width,
        rhs_width_elems: key.rhs_width,
    })
}

/// The key of a convolution over `input` and `rhs`, whose output channels and taps are `weight`'s
/// (the weight itself, or the weight gradient), and without a bias.
///
/// `rhs_channels` is the channel count `rhs`'s alignment is judged by and `rhs_groups` the groups
/// its channels split into when it is read.
pub(crate) fn conv_key<const N: usize>(
    input: &CubeTensor,
    weight: &CubeTensor,
    rhs: &CubeTensor,
    rhs_channels: usize,
    rhs_groups: usize,
    options: &ConvOptions<N>,
) -> ConvRaceKey {
    let dtype = input.dtype;
    let dim_c = input.meta.shape().num_dims() - 1;
    let in_channels = input.meta.shape()[dim_c];

    let (lhs_shape_align, lhs_stride_align) = channel_alignment(input, in_channels);
    let (rhs_shape_align, rhs_stride_align) = channel_alignment(rhs, rhs_channels);

    ConvRaceKey {
        kernel_size: weight.meta.shape()[1..dim_c].to_vec(),
        stride: options.stride.to_vec(),
        padding: options.padding.to_vec(),
        dilation: options.dilation.to_vec(),
        groups: options.groups,
        in_channels,
        out_channels: weight.meta.shape()[0],
        shape: input.meta.shape()[1..dim_c].to_vec(),
        batch_size: input.meta.shape()[0],
        has_bias: false,
        dtype,
        lhs_shape_align,
        lhs_stride_align,
        rhs_shape_align,
        rhs_stride_align,
        lhs_width: read_width(input, options.groups),
        rhs_width: read_width(rhs, rhs_groups),
    }
}

/// How wide the tile path can read `tensor` along its channels, which it splits into `groups`,
/// from the strides and start it has.
fn read_width(tensor: &CubeTensor, groups: usize) -> usize {
    let shape = tensor.meta.shape();
    let strides = tensor.meta.strides();
    let dim_c = shape.num_dims() - 1;
    let (channels, channel_stride) = (shape[dim_c], strides[dim_c]);
    let mut dims = shape.iter().copied().collect::<Vec<_>>();
    let mut steps = strides.iter().copied().collect::<Vec<_>>();
    if groups > 1 {
        let per_group = channels / groups;
        dims[dim_c] = per_group;
        dims.insert(dim_c, groups);
        steps.insert(dim_c, per_group * channel_stride);
    }
    let alignment = ElemAlignment::new(&dims, &steps);
    let start =
        ElemAlignment::at_start(tensor.handle.offset_start.unwrap_or(0), tensor.dtype.size());
    (0..=MOST_WIDTH_POWER)
        .map(|power| 1usize << power)
        .take_while(|&width| alignment.admits(width) && start.admits(width))
        .last()
        .unwrap_or(1)
}

#[cfg(all(test, any(feature = "cuda", feature = "vulkan", feature = "metal")))]
mod tests {
    use super::*;
    use crate::{CubeDevice, ops::from_data};
    use burn_backend::TensorData;

    fn key_at_batch(batch: usize) -> ConvRaceKey {
        let device = CubeDevice::default();
        let tensor = |shape: [usize; 4]| {
            let len = shape.iter().product();
            from_data(TensorData::new(vec![0.0_f32; len], shape), &device)
        };
        conv_key::<2>(
            &tensor([batch, 4, 4, 8]),
            &tensor([8, 3, 3, 8]),
            &tensor([8, 3, 3, 8]),
            8,
            1,
            &ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        )
    }

    #[test]
    fn two_batch_sizes_in_one_bucket_share_a_key() {
        assert_eq!(key_at_batch(33), key_at_batch(40));
        assert_ne!(key_at_batch(33), key_at_batch(100));
    }
}
