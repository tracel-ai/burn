use super::candidate::Kernel;
use crate::kernel::conv::{ConvKernel, ConvRaceKey, GemmKind, dense_key, staged_key};
use burn_backend::DType;
use cubek::convolution::components::ConvolutionOperation;
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling, backward_weight::split::PartialColumnOrder,
};
use cubek::std::devices;

fn key(groups: usize, channels: usize, kernel: usize) -> ConvRaceKey {
    dense_key(groups, channels, kernel)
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

#[test]
fn a_dense_key_states_the_weight_gradient_tile_problem() {
    let staged = staged_key(&key(1, 64, 3), ConvolutionOperation::BackwardWeight)
        .expect("a dense convolution is staged");
    assert_eq!(staged.operation, ConvolutionOperation::BackwardWeight);
    assert_eq!(staged.in_channel_count, 64);
    assert_eq!(staged.spatial[0].gathered_cells, 17);
    assert!(staged_key(&key(64, 64, 3), ConvolutionOperation::BackwardWeight).is_none());
}

#[test]
fn a_device_without_matrix_instructions_refuses_the_matrix_kernels_from_the_key() {
    let mut hw = devices::h100();
    devices::features(&mut hw).matmul.mma.clear();
    devices::features(&mut hw).matmul.cmma.clear();
    let dense = key(1, 64, 3);
    assert!(!Kernel::Split(PartialColumnOrder::ChannelsLast).serves(&dense, &hw));
    assert!(!Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Mma).serves(&dense, &hw));
    assert!(Kernel::Im2col.serves(&dense, &hw));
}

#[test]
fn a_filter_of_many_taps_is_refused_by_the_unit_lowerings() {
    let hw = devices::h100();
    let unit = Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW));
    assert!(unit.serves(&key(1, 64, 3), &hw));
    assert!(!unit.serves(&key(1, 64, 8), &hw));
}
