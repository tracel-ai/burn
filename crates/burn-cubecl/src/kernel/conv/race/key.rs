use super::GemmKind;
use crate::{
    kernel::conv::{MOST_LOWERED_TAPS, channel_alignment},
    tensor::CubeTensor,
};
use burn_backend::{DType, ops::ConvOptions};
use cubecl::{AutotuneKey, features::Tma, tile::layout::ElemAlignment};
use cubek::convolution::AcceleratedTileKind;
use cubek::std::Hardware;
use serde::{Deserialize, Serialize};

/// The widest width a key tells apart is two to this power.
const MOST_WIDTH_POWER: u32 = 5;

#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
/// The key of the convolution races. The lhs is the gathered operand: the input, or the output
/// gradient for the data gradient. The rhs is the weight, or the output gradient for the weight
/// gradient. `shape` is the convolution's input extents, which the data gradient writes.
///
/// Channel counts and spatial extents are exact, since the tile candidates prepare their launch
/// from the key; only the batch is anchored. The widths are how wide each operand can be read
/// along its channels.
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
    /// Separates forward shapes that cannot use the im2col workspace from smaller shapes.
    #[serde(default)]
    pub im2col_workspace_too_large: bool,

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

    /// Whether the convolution is pointwise and strides over nothing.
    pub fn is_unit_stride_pointwise(&self) -> bool {
        self.is_pointwise() && self.stride.iter().all(|&stride| stride == 1)
    }

    /// Whether every output position reads the one input position under it: a 1x1 filter with no
    /// padding and no dilation, at any stride.
    pub fn is_pointwise(&self) -> bool {
        self.kernel_size.iter().all(|&size| size == 1)
            && self.padding.iter().all(|&pad| pad == (0, 0))
            && self.dilation.iter().all(|&dilation| dilation == 1)
    }

    /// Whether the unit-register lowering serves this convolution on `hw`.
    pub(crate) fn served_by_unit(&self, hw: &Hardware) -> bool {
        self.is_ungrouped()
            && self.lowers_f32()
            && (1..=3).contains(&self.kernel_size.len())
            && hw.properties.hardware.num_cpu_cores.is_none()
    }

    /// Whether the implicit gemm read `kind` at matrix tile `tile` serves this convolution on
    /// `hw`.
    pub(crate) fn served_by_gemm(
        &self,
        hw: &Hardware,
        kind: GemmKind,
        tile: AcceleratedTileKind,
    ) -> bool {
        let tma = !matches!(kind, GemmKind::Tma) || hw.properties.features.tma.contains(Tma::Base);
        self.is_ungrouped() && self.is_half_or_f32() && tma && GemmKind::offers_tile(hw, tile)
    }
}

/// The key of a convolution over `input` and `rhs`, whose output channels and taps are `weight`'s
/// (the weight itself, or the weight gradient).
///
/// `rhs_channels` is the channel count `rhs`'s alignment is judged by and `rhs_groups` the groups
/// its channels split into when it is read.
pub(crate) fn conv_key<const N: usize>(
    input: &CubeTensor,
    weight: &CubeTensor,
    rhs: &CubeTensor,
    rhs_channels: usize,
    rhs_groups: usize,
    has_bias: bool,
    options: &ConvOptions<N>,
) -> ConvRaceKey {
    let dtype = input.dtype;
    let dim_c = input.meta.shape().num_dims() - 1;
    let in_channels = input.meta.shape()[dim_c];

    let (lhs_shape_align, lhs_stride_align) = channel_alignment(input, in_channels);
    let (rhs_shape_align, rhs_stride_align) = channel_alignment(rhs, rhs_channels);

    ConvRaceKey::new(
        weight.meta.shape()[1..dim_c].to_vec(),
        options.stride.to_vec(),
        options.padding.to_vec(),
        options.dilation.to_vec(),
        options.groups,
        in_channels,
        weight.meta.shape()[0],
        input.meta.shape()[1..dim_c].to_vec(),
        input.meta.shape()[0],
        has_bias,
        dtype,
        false,
        lhs_shape_align,
        lhs_stride_align,
        rhs_shape_align,
        rhs_stride_align,
        read_width(input, options.groups),
        read_width(rhs, rhs_groups),
    )
}

/// How wide the tile path can read `tensor` along its channels, which it splits into `groups`,
/// from the strides and start it has.
pub(crate) fn read_width(tensor: &CubeTensor, groups: usize) -> usize {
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
            false,
            &ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        )
    }

    #[test]
    fn two_batch_sizes_in_one_bucket_share_a_key() {
        assert_eq!(key_at_batch(33), key_at_batch(40));
        assert_ne!(key_at_batch(33), key_at_batch(100));
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::kernel::conv::dense_key;
    use cubek::std::devices;

    #[test]
    fn a_device_without_tma_refuses_the_tma_kernels_from_the_key() {
        let mut hw = devices::h100();
        let dense = dense_key(1, 64, 3);
        let serves =
            |hw: &Hardware, kind| dense.served_by_gemm(hw, kind, AcceleratedTileKind::Cmma);
        devices::features(&mut hw).tma.insert(Tma::Base);
        assert_eq!(serves(&hw, GemmKind::Tma), serves(&hw, GemmKind::Sync));
        devices::features(&mut hw).tma.clear();
        assert!(!serves(&hw, GemmKind::Tma));
    }

    #[test]
    fn a_filter_of_many_taps_is_refused_by_the_unit_lowerings() {
        let hw = devices::h100();
        assert!(dense_key(1, 64, 3).served_by_unit(&hw));
        assert!(!dense_key(1, 64, 8).served_by_unit(&hw));
    }
}
