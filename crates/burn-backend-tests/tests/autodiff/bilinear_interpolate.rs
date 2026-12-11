use super::*;
use burn_tensor::module::interpolate;
use burn_tensor::ops::{CoordinateTransformMode, InterpolateMode, InterpolateOptions};
use burn_tensor::{TensorData, Tolerance};

#[test]
fn should_diff_bilinear_mixed_resize_align_corners() {
    let upstream = TensorData::from([
        [
            [
                [2.0, -4.0, 1.0],
                [0.0, 4.0, -2.0],
                [-2.0, 0.0, 4.0],
                [4.0, -2.0, 0.0],
                [1.0, 2.0, -4.0],
            ],
            [
                [1.0, 0.0, -2.0],
                [-2.0, 2.0, 4.0],
                [3.0, -4.0, 0.0],
                [0.0, 2.0, -2.0],
                [-3.0, 0.0, 2.0],
            ],
        ],
        [
            [
                [-1.0, 2.0, 0.0],
                [4.0, -2.0, 4.0],
                [0.0, 2.0, -2.0],
                [3.0, 0.0, -4.0],
                [2.0, -3.0, 1.0],
            ],
            [
                [3.0, -2.0, 4.0],
                [-4.0, 0.0, 2.0],
                [1.0, 4.0, -4.0],
                [2.0, -4.0, 3.0],
                [0.0, 2.0, -1.0],
            ],
        ],
    ]);

    // Interior output rows contribute to both input rows. The middle output
    // column splits its gradient evenly between input columns 1 and 2.
    let expected = TensorData::from([
        [
            [[2.0, -0.75, -0.75, 1.5], [3.0, 0.75, 0.75, -2.5]],
            [[1.0, 0.0, 0.0, 0.5], [-2.0, 0.0, 0.0, 1.5]],
        ],
        [
            [[2.75, 0.75, 0.75, 1.0], [5.25, -1.25, -1.25, -2.0]],
            [[1.0, -0.5, -0.5, 4.25], [1.0, 0.5, 0.5, -0.25]],
        ],
    ]);

    assert_bilinear_grad(
        CoordinateTransformMode::AlignCorners,
        [2, 2, 2, 4],
        [5, 3],
        upstream,
        expected,
    );
}

#[test]
fn should_diff_bilinear_mixed_resize_half_pixel() {
    let upstream = TensorData::from([[
        [[4.0, -8.0], [8.0, 4.0], [-4.0, 4.0], [-4.0, 8.0]],
        [[-8.0, 4.0], [4.0, -8.0], [4.0, 12.0], [8.0, -4.0]],
    ]]);

    // The first and last output rows clamp to the input edges. Width samples
    // at 0.75 and 3.25 leave the middle input column with zero gradient.
    let expected = TensorData::from([[
        [[2.25, 6.75, 0.0, -3.0, -1.0], [-1.25, -3.75, 0.0, 9.0, 3.0]],
        [[-1.0, -3.0, 0.0, 0.75, 0.25], [3.0, 9.0, 0.0, 2.25, 0.75]],
    ]]);

    assert_bilinear_grad(
        CoordinateTransformMode::HalfPixel,
        [1, 2, 2, 5],
        [4, 2],
        upstream,
        expected,
    );
}

#[track_caller]
fn assert_bilinear_grad(
    coordinate_transform: CoordinateTransformMode,
    input_shape: [usize; 4],
    output_size: [usize; 2],
    upstream: TensorData,
    expected: TensorData,
) {
    let device = AutodiffDevice::new();
    // The input gradient depends on the interpolation weights and upstream gradient.
    let input = TestTensor::<4>::full(input_shape, 2.0, &device).require_grad();
    let upstream = TestTensor::<4>::from_data(upstream, &device);
    let options = InterpolateOptions::new(InterpolateMode::Bilinear {
        coordinate_transform,
    })
    .with_output_size(output_size);
    let output = interpolate(input.clone(), options);
    let grads = (output * upstream).sum().backward();

    input
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}
