use crate::kernel::conv::ConvRaceKey;
use burn_backend::DType;

/// The key of a 2D f32 convolution of `channels` channels, `groups` groups and a `kernel` square
/// filter at stride one, padded to keep its extent.
pub(crate) fn dense_key(groups: usize, channels: usize, kernel: usize) -> ConvRaceKey {
    ConvRaceKey {
        kernel_size: vec![kernel; 2],
        stride: vec![1; 2],
        padding: vec![(kernel / 2, kernel / 2); 2],
        dilation: vec![1; 2],
        groups,
        in_channels: channels,
        out_channels: channels,
        shape: vec![17, 17],
        batch_size: 4,
        has_bias: false,
        dtype: DType::F32,
        im2col_workspace_too_large: false,
        lhs_shape_align: 4,
        lhs_stride_align: 4,
        rhs_shape_align: 4,
        rhs_stride_align: 4,
        lhs_width: 4,
        rhs_width: 4,
    }
}
