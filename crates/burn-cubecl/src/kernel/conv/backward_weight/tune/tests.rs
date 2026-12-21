use super::candidate::Kernel;
use crate::kernel::conv::ConvKey;
use burn_backend::DType;
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling, backward_weight::split::PartialColumnOrder,
};
use cubek::std::devices;

use crate::kernel::conv::forward::GemmKind;

fn key(groups: usize, channels: usize, kernel: usize) -> ConvKey {
    ConvKey {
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
        lhs_shape_align: 4,
        lhs_stride_align: 4,
        rhs_shape_align: 4,
        rhs_stride_align: 4,
        lhs_width: 4,
        rhs_width: 4,
    }
}

#[test]
fn a_pointwise_key_is_served_by_the_pointwise_matmuls_and_not_the_gather() {
    let hw = devices::h100();
    let mut pointwise = key(1, 64, 1);
    pointwise.padding = vec![(0, 0); 2];
    assert!(Kernel::Im2col1x1.serves(&pointwise, &hw));
    assert!(Kernel::Im2col1x1Split.serves(&pointwise, &hw));
    assert!(!Kernel::Im2col.serves(&pointwise, &hw));
    assert!(Kernel::Im2col.serves(&key(1, 64, 3), &hw));
    assert!(!Kernel::Im2col1x1.serves(&key(1, 64, 3), &hw));
}

#[test]
fn a_strided_pointwise_key_is_left_to_the_gather() {
    let hw = devices::h100();
    let mut strided = key(1, 64, 1);
    strided.padding = vec![(0, 0); 2];
    strided.stride = vec![2; 2];
    assert!(!Kernel::Im2col1x1.serves(&strided, &hw));
    assert!(Kernel::Im2col.serves(&strided, &hw));
}

#[test]
fn only_a_depthwise_key_is_served_by_the_depthwise_kernels() {
    let hw = devices::h100();
    let depthwise = key(64, 64, 3);
    assert!(Kernel::Depthwise.serves(&depthwise, &hw));
    assert!(Kernel::DepthwiseFolded.serves(&depthwise, &hw));
    let grouped = key(2, 64, 3);
    assert!(!Kernel::Depthwise.serves(&grouped, &hw));
    assert!(!Kernel::DepthwiseFolded.serves(&grouped, &hw));
    assert!(!Kernel::Depthwise.serves(&key(1, 64, 3), &hw));
}

#[test]
fn a_grouped_key_is_served_by_no_dense_kernel() {
    let hw = devices::h100();
    let grouped = key(2, 64, 3);
    let unit = Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW));
    assert!(!unit.serves(&grouped, &hw));
    assert!(!Kernel::Im2col.serves(&grouped, &hw));
    assert!(!Kernel::Split(PartialColumnOrder::ChannelsLast).serves(&grouped, &hw));
    assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma).serves(&grouped, &hw));
}

#[test]
fn an_integer_key_is_served_by_no_matrix_kernel() {
    let hw = devices::h100();
    let mut integer = key(1, 64, 3);
    integer.dtype = DType::I32;
    assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma).serves(&integer, &hw));
    assert!(!Kernel::Split(PartialColumnOrder::ChannelsLast).serves(&integer, &hw));
}
