use super::candidate::Kernel;
use crate::kernel::conv::{ConvKernel, GemmKind, KernelCandidate, dense_key};
use crate::tune::{CandidatePriority, TuneCandidate};
use burn_backend::DType;
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling, backward_weight::split::PartialColumnOrder,
};
use cubek::std::devices;
use std::sync::Arc;

#[test]
fn a_pointwise_key_is_served_by_the_pointwise_matmuls_and_not_the_gather() {
    let hw = devices::h100();
    let mut pointwise = dense_key(1, 64, 1);
    pointwise.padding = vec![(0, 0); 2];
    assert!(Kernel::Im2col1x1.serves(&pointwise, &hw));
    assert!(Kernel::Im2col1x1Split.serves(&pointwise, &hw));
    assert!(!Kernel::Im2col.serves(&pointwise, &hw));
    assert!(Kernel::Im2col.serves(&dense_key(1, 64, 3), &hw));
    assert!(!Kernel::Im2col1x1.serves(&dense_key(1, 64, 3), &hw));
}

#[test]
fn a_strided_pointwise_key_is_left_to_the_gather() {
    let hw = devices::h100();
    let mut strided = dense_key(1, 64, 1);
    strided.padding = vec![(0, 0); 2];
    strided.stride = vec![2; 2];
    assert!(!Kernel::Im2col1x1.serves(&strided, &hw));
    assert!(Kernel::Im2col.serves(&strided, &hw));
}

#[test]
fn only_a_depthwise_key_is_served_by_the_depthwise_kernels() {
    let hw = devices::h100();
    let depthwise = dense_key(64, 64, 3);
    assert!(Kernel::Depthwise.serves(&depthwise, &hw));
    assert!(Kernel::DepthwiseFolded.serves(&depthwise, &hw));
    let grouped = dense_key(2, 64, 3);
    assert!(!Kernel::Depthwise.serves(&grouped, &hw));
    assert!(!Kernel::DepthwiseFolded.serves(&grouped, &hw));
    assert!(!Kernel::Depthwise.serves(&dense_key(1, 64, 3), &hw));
}

#[test]
fn a_grouped_key_is_served_by_no_dense_kernel() {
    let hw = devices::h100();
    let grouped = dense_key(2, 64, 3);
    let unit = Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW));
    assert!(!unit.serves(&grouped, &hw));
    assert!(!Kernel::Im2col.serves(&grouped, &hw));
    assert!(!Kernel::Split(PartialColumnOrder::ChannelsLast).serves(&grouped, &hw));
    assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma).serves(&grouped, &hw));
}

#[test]
fn an_integer_key_is_served_by_no_matrix_kernel() {
    let hw = devices::h100();
    let mut integer = dense_key(1, 64, 3);
    integer.dtype = DType::I32;
    assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma).serves(&integer, &hw));
    assert!(!Kernel::Split(PartialColumnOrder::ChannelsLast).serves(&integer, &hw));
}

#[test]
fn a_device_without_matrix_instructions_refuses_the_matrix_kernels_from_the_key() {
    let mut hw = devices::h100();
    devices::features(&mut hw).matmul.mma.clear();
    devices::features(&mut hw).matmul.cmma.clear();
    let dense = dense_key(1, 64, 3);
    assert!(!Kernel::Split(PartialColumnOrder::ChannelsLast).serves(&dense, &hw));
    assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Mma).serves(&dense, &hw));
    assert!(Kernel::Im2col.serves(&dense, &hw));
}

#[test]
fn a_filter_of_many_taps_is_refused_by_the_unit_lowerings() {
    let hw = devices::h100();
    let unit = Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW));
    assert!(unit.serves(&dense_key(1, 64, 3), &hw));
    assert!(!unit.serves(&dense_key(1, 64, 8), &hw));
}

#[test]
fn a_serving_kernel_is_placed_below_every_predicted_tile_and_above_a_refusal() {
    let hw = Arc::new(devices::h100());
    let kernel = KernelCandidate::new("wgrad_im2col_gather", Kernel::Im2col, &hw);
    assert_eq!(
        kernel.priority(&dense_key(1, 64, 3)),
        CandidatePriority::UNPREDICTED
    );
    assert_eq!(
        kernel.priority(&dense_key(64, 64, 3)),
        CandidatePriority::LAST
    );
}
