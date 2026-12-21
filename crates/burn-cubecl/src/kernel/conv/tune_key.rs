use burn_backend::{DType, cubecl::dtype_to_storage_type};
use cubecl::AutotuneKey;
use serde::{Deserialize, Serialize};

use crate::tensor::CubeTensor;

/// The widest stride factor a key tells apart: 2^10, the repeat of a 128-byte swizzle, the
/// largest alignment that changes performance.
const MAX_STRIDE_FACTOR: u32 = 10;

/// The largest power of two of vectorization a key tells apart.
const MAX_SHAPE_FACTOR: u32 = 4;

/// How aligned the strides of `tensor` leave its rows, and how wide its `channels` can be read
/// through them, both as powers of two: `(shape_align, stride_align)`. Zero when its channels are
/// not contiguous.
pub(crate) fn channel_alignment(tensor: &CubeTensor, channels: usize) -> (u8, u8) {
    let strides = tensor.meta.strides();
    let dim_c = strides.len() - 1;
    if strides[dim_c] != 1 {
        return (0, 0);
    }
    let elem = dtype_to_storage_type(tensor.dtype);
    let stride_align = strides[..dim_c]
        .iter()
        .map(|stride| (stride * elem.size_bits() / 8).trailing_zeros())
        .min()
        .unwrap_or(MAX_STRIDE_FACTOR)
        .min(MAX_STRIDE_FACTOR) as u8;
    let shape_align = (channels.trailing_zeros().min(MAX_SHAPE_FACTOR) as u8).min(stride_align);
    (shape_align, stride_align)
}

/// The most taps of an F32 filter the unit and im2col lowerings take.
const MOST_LOWERED_TAPS: usize = 49;

#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
/// Autotune key representative of matmul versions
pub struct ConvAutotuneKey {
    pub kernel_size: Vec<usize>,
    pub stride: Vec<usize>,
    pub padding: Vec<(usize, usize)>,
    pub dilation: Vec<usize>,
    pub groups: usize,
    #[autotune(anchor)]
    pub in_channels: usize,
    #[autotune(anchor)]
    pub out_channels: usize,
    pub shape: Vec<usize>,
    #[autotune(anchor)]
    pub batch_size: usize,
    pub has_bias: bool,
    pub dtype: DType,

    pub lhs_shape_align: u8,
    pub lhs_stride_align: u8,
    pub rhs_shape_align: u8,
    pub rhs_stride_align: u8,
}

#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
/// Autotune key of the forward and weight gradient convolution races. The lhs is the gathered
/// input and the rhs the weight, or the output gradient for the weight gradient.
///
/// Every channel count and spatial extent is exact, since the tile candidates prepare their launch
/// from the key and a bucketed extent would prepare another problem; only the batch is anchored.
/// The widths are how wide each operand can be read along its channels, as the tile path keys them.
pub struct ConvRaceKey {
    pub kernel_size: Vec<usize>,
    pub stride: Vec<usize>,
    pub padding: Vec<(usize, usize)>,
    pub dilation: Vec<usize>,
    pub groups: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub shape: Vec<usize>,
    #[autotune(anchor)]
    pub batch_size: usize,
    pub has_bias: bool,
    pub dtype: DType,

    pub lhs_shape_align: u8,
    pub lhs_stride_align: u8,
    pub rhs_shape_align: u8,
    pub rhs_stride_align: u8,
    pub lhs_width: usize,
    pub rhs_width: usize,
}

impl ConvRaceKey {
    /// The input channels of one group.
    pub fn in_channels_per_group(&self) -> usize {
        self.in_channels / self.groups
    }

    /// Whether every channel is its own group and has one filter.
    pub fn is_depthwise(&self) -> bool {
        self.groups == self.in_channels && self.groups == self.out_channels
    }

    /// The taps of one filter.
    pub fn taps(&self) -> usize {
        self.kernel_size.iter().product()
    }

    /// Whether the convolution has a single group.
    pub fn is_ungrouped(&self) -> bool {
        self.groups == 1
    }

    /// Whether the elements are one of the floats the matrix kernels read.
    pub fn is_half_or_f32(&self) -> bool {
        matches!(self.dtype, DType::F16 | DType::BF16 | DType::F32)
    }

    /// Whether the filter is an F32 one the unit and im2col lowerings take.
    pub fn lowers_f32(&self) -> bool {
        self.dtype == DType::F32 && self.taps() <= MOST_LOWERED_TAPS
    }

    /// Whether every output position reads the one input position under it: a 1x1 filter with no
    /// padding and no dilation, at any stride.
    pub fn is_pointwise(&self) -> bool {
        self.kernel_size.iter().all(|&size| size == 1)
            && self.padding.iter().all(|&pad| pad == (0, 0))
            && self.dilation.iter().all(|&dilation| dilation == 1)
    }
}

#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
/// Autotune key representative of matmul versions
pub struct ConvTranspose2dAutotuneKey {
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub padding_out: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
    #[autotune(anchor)]
    pub in_channels: usize,
    #[autotune(anchor)]
    pub out_channels: usize,
    #[autotune(anchor)]
    pub height: usize,
    #[autotune(anchor)]
    pub width: usize,
    #[autotune(anchor)]
    pub batch_size: usize,
    pub has_bias: bool,
    pub dtype: DType,
}

#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
/// Autotune key representative of 3D transposed convolution versions
pub struct ConvTranspose3dAutotuneKey {
    pub kernel_size: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub padding_out: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
    #[autotune(anchor)]
    pub in_channels: usize,
    #[autotune(anchor)]
    pub out_channels: usize,
    #[autotune(anchor)]
    pub depth: usize,
    #[autotune(anchor)]
    pub height: usize,
    #[autotune(anchor)]
    pub width: usize,
    #[autotune(anchor)]
    pub batch_size: usize,
    pub has_bias: bool,
    pub dtype: DType,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(padding: Vec<(usize, usize)>) -> ConvAutotuneKey {
        ConvAutotuneKey {
            kernel_size: vec![3, 3],
            stride: vec![1, 1],
            padding,
            dilation: vec![1, 1],
            groups: 1,
            in_channels: 4,
            out_channels: 8,
            shape: vec![16, 16],
            batch_size: 2,
            has_bias: false,
            dtype: DType::F32,
            lhs_shape_align: 1,
            lhs_stride_align: 1,
            rhs_shape_align: 1,
            rhs_stride_align: 1,
        }
    }

    #[test]
    fn convolution_key_distinguishes_end_padding() {
        assert_ne!(key(vec![(0, 1), (0, 0)]), key(vec![(0, 2), (0, 0)]));
    }
}
