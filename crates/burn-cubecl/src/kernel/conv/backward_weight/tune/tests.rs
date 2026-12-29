use super::candidate::Kernel;
use crate::kernel::conv::{ConvKernel, dense_key};
use burn_backend::DType;
use cubek::convolution::kernels::tiled::{ConvRoutineKind, SplitWeightGrad};
use cubek::std::{Hardware, devices};

/// The splits listed on `hw` in the units' registers, or on its matrix instruction.
fn splits(hw: &Hardware, in_units: bool) -> Vec<Kernel> {
    SplitWeightGrad::list(hw)
        .into_iter()
        .filter(|split| matches!(split.routine, ConvRoutineKind::CubeUnits(_)) == in_units)
        .map(Kernel::Split)
        .collect()
}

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
    assert!(!Kernel::Im2col.serves(&grouped, &hw));
    for split in [splits(&hw, true), splits(&hw, false)].concat() {
        assert!(!split.serves(&grouped, &hw));
    }
}

#[test]
fn an_integer_key_is_served_by_no_matrix_kernel() {
    let hw = devices::h100();
    let mut integer = dense_key(1, 64, 3);
    integer.dtype = DType::I32;
    for split in [splits(&hw, true), splits(&hw, false)].concat() {
        assert!(!split.serves(&integer, &hw));
    }
}

#[test]
fn a_device_without_matrix_instructions_refuses_the_matrix_kernels_from_the_key() {
    let mut hw = devices::h100();
    let on_instructions = splits(&hw, false);
    assert!(!on_instructions.is_empty());
    devices::features(&mut hw).matmul.mma.clear();
    devices::features(&mut hw).matmul.cmma.clear();
    let dense = dense_key(1, 64, 3);
    for split in on_instructions {
        assert!(!split.serves(&dense, &hw));
    }
    assert!(Kernel::Im2col.serves(&dense, &hw));
}

#[test]
fn a_half_precision_key_is_served_by_the_units() {
    let hw = devices::h100();
    let mut half = dense_key(1, 64, 3);
    half.dtype = DType::F16;
    assert!(splits(&hw, true)[0].serves(&half, &hw));
}
