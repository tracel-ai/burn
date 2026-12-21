use super::candidate::{GemmKind, Kernel, KernelCandidate};
use crate::kernel::conv::{ConvKey, staged_key};
use crate::tune::{CandidatePriority, TuneCandidate};
use burn_backend::DType;
use cubecl::features::Tma;
use cubek::convolution::components::ConvolutionOperation;
use cubek::convolution::{AcceleratedTileKind, DepthwiseStrategy, UnitStrategy, UnitTiling};
use cubek::std::devices;

fn key(groups: usize, channels: usize, kernel: usize) -> ConvKey {
    ConvKey {
        kernel_size: vec![kernel; 2],
        stride: vec![1; 2],
        padding: vec![(1, 1); 2],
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
fn a_dense_key_states_the_tile_problem_with_its_exact_extents() {
    let staged = staged_key(&key(1, 64, 3), ConvolutionOperation::Forward)
        .expect("a dense convolution is staged");
    assert_eq!(staged.in_channel_count, 64);
    assert_eq!(staged.spatial[0].gathered_cells, 17);
    assert_eq!(staged.spatial[0].out_cells, 17);
}

#[test]
fn a_depthwise_key_is_not_staged() {
    assert!(staged_key(&key(64, 64, 3), ConvolutionOperation::Forward).is_none());
}

#[test]
fn only_a_pointwise_ungrouped_key_is_served_by_the_pointwise_matmul() {
    let hw = devices::h100();
    let mut pointwise = key(1, 64, 1);
    pointwise.padding = vec![(0, 0); 2];
    pointwise.stride = vec![2; 2];
    assert!(Kernel::Im2col1x1.serves(&pointwise, &hw));
    assert!(!Kernel::Im2col1x1.serves(&key(1, 64, 3), &hw));
    pointwise.groups = 2;
    assert!(!Kernel::Im2col1x1.serves(&pointwise, &hw));
}

#[test]
fn a_biased_key_is_refused_by_the_depthwise_kernels() {
    let hw = devices::h100();
    let mut depthwise = key(64, 64, 3);
    let kernel = Kernel::Depthwise(DepthwiseStrategy::Routine);
    assert!(kernel.serves(&depthwise, &hw));
    depthwise.has_bias = true;
    assert!(!kernel.serves(&depthwise, &hw));
}

#[test]
fn a_device_without_tma_refuses_the_tma_kernels_from_the_key() {
    let mut hw = devices::h100();
    let dense = key(1, 64, 3);
    let sync = Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma);
    let tma = Kernel::Gemm(GemmKind::Tma, AcceleratedTileKind::Cmma);
    devices::features(&mut hw).tma.insert(Tma::Base);
    assert_eq!(tma.serves(&dense, &hw), sync.serves(&dense, &hw));
    devices::features(&mut hw).tma.clear();
    assert!(!tma.serves(&dense, &hw));
}

#[test]
fn a_serving_kernel_is_placed_below_every_predicted_tile_and_above_a_refusal() {
    let hw = devices::h100();
    let kernel = KernelCandidate {
        name: "conv_unit_narrow",
        kernel: Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW)),
        hardware: hw,
    };
    assert_eq!(
        kernel.priority(&key(1, 64, 3)),
        CandidatePriority::UNPREDICTED
    );
    assert_eq!(kernel.priority(&key(64, 64, 3)), CandidatePriority::LAST);
}
