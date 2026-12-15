use super::*;
use burn_tensor::{
    Element, FloatDType, TensorData, Tolerance,
    ops::{GridSampleMode, GridSampleOptions, GridSamplePaddingMode},
};

#[test]
fn should_diff_grid_sample_2d_border() {
    assert_boundary_grads(
        GridSamplePaddingMode::Border,
        [[1.0, 1.0], [0.5, 1.5]],
        [[0.0, 4.0], [2.0, 0.0], [0.0, 0.0], [0.0, 4.0]],
    );
}

#[test]
fn should_diff_grid_sample_2d_reflection() {
    assert_boundary_grads(
        GridSamplePaddingMode::Reflection,
        [[1.25, 0.75], [0.75, 1.25]],
        [[0.0, 4.0], [2.0, 0.0], [0.0, 0.0], [-2.0, 4.0]],
    );
}

#[test]
fn should_diff_grid_sample_2d_zeros() {
    assert_boundary_grads(
        GridSamplePaddingMode::Zeros,
        [[1.0, 0.5], [0.5, 1.0]],
        [[2.0, 4.0], [2.0, 4.0], [-6.0, -6.0], [0.0, 0.0]],
    );
}

#[test]
fn should_diff_grid_sample_2d_border_with_aligned_corners() {
    let device = AutodiffDevice::new();
    let input = TestTensor::<4>::from_data([[[[0.0, 2.0], [4.0, 6.0], [8.0, 10.0]]]], &device);
    let grid = TestTensor::<4>::from_data([[[[-1.0, 0.0]]]], &device).require_grad();
    let options = GridSampleOptions::new(GridSampleMode::Bilinear)
        .with_padding_mode(GridSamplePaddingMode::Border)
        .with_align_corners(true);
    let grads = input.grid_sample_2d(grid.clone(), options).sum().backward();

    grid.grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[[[0.0, 4.0]]]]), Tolerance::default());
}

#[test]
fn should_diff_grid_sample_2d_just_inside_reflection_border() {
    let device = AutodiffDevice::new();
    let input =
        TestTensor::<4>::from_data([[[[0.0, 2.0, 4.0, 6.0], [4.0, 6.0, 8.0, 10.0]]]], &device);
    // Adjacent representable coordinates on either side of the first pixel center.
    let step = FloatDType::from(FloatElem::dtype()).finfo().epsilon as f32 / 2.0;
    let grid = TestTensor::<4>::from_data(
        [[[[-0.75 - step, 0.0], [-0.75, 0.0], [-0.75 + step, 0.0]]]],
        &device,
    )
    .require_grad();
    let options = GridSampleOptions::new(GridSampleMode::Bilinear)
        .with_padding_mode(GridSamplePaddingMode::Reflection);
    let grads = input.grid_sample_2d(grid.clone(), options).sum().backward();

    grid.grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(
            &TensorData::from([[[[0.0, 4.0], [0.0, 4.0], [4.0, 4.0]]]]),
            Tolerance::default(),
        );
}

#[test]
fn should_only_sample_first_column_in_reflected_half_pixel() {
    let device = AutodiffDevice::new();
    let input = TestTensor::<4>::from_data([[[[1.0, f32::NAN], [3.0, f32::NAN]]]], &device);
    let grid = TestTensor::<4>::from_data([[[[-0.75, 0.0]]]], &device).require_grad();
    let options = GridSampleOptions::new(GridSampleMode::Bilinear)
        .with_padding_mode(GridSamplePaddingMode::Reflection);
    let output = input.grid_sample_2d(grid.clone(), options);
    let grads = output.clone().sum().backward();

    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[[[2.0]]]]), Tolerance::default());
    grid.grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[[[0.0, 2.0]]]]), Tolerance::default());
}

#[track_caller]
fn assert_boundary_grads(
    padding_mode: GridSamplePaddingMode,
    expected_input: [[f32; 2]; 2],
    expected_grid: [[f32; 2]; 4],
) {
    let device = AutodiffDevice::new();
    let input = TestTensor::<4>::from_data([[[[0.0, 2.0], [4.0, 6.0]]]], &device).require_grad();
    // With align_corners=false, ±0.5 are the outer pixel centers. The last point
    // reflects into the interior, where the x gradient changes sign.
    let grid = TestTensor::<4>::from_data(
        [[[[-0.5, 0.0], [0.0, -0.5], [0.5, 0.5], [2.0, 0.0]]]],
        &device,
    )
    .require_grad();
    let options = GridSampleOptions::new(GridSampleMode::Bilinear).with_padding_mode(padding_mode);
    let output = input.clone().grid_sample_2d(grid.clone(), options);
    let grads = output.sum().backward();

    // Reference gradients from PyTorch F.grid_sample(..., align_corners=False).sum().
    input
        .grad(&grads)
        .unwrap()
        .to_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[expected_input]]), Tolerance::default());
    grid.grad(&grads)
        .unwrap()
        .to_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[expected_grid]]), Tolerance::default());
}
