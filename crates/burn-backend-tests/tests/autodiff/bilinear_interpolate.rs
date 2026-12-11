use super::*;
use burn_tensor::module::interpolate;
use burn_tensor::ops::{CoordinateTransformMode, InterpolateMode, InterpolateOptions};
use burn_tensor::{TensorData, Tolerance};

fn make_input(shape: [usize; 4], device: &burn_tensor::Device) -> TestTensor<4> {
    let numel: usize = shape.iter().product();
    let data: Vec<f32> = (0..numel)
        .map(|i| ((i * 7 + 3) % 11) as f32 * 0.5 - 2.5)
        .collect();
    TestTensor::<4>::from_data(TensorData::new(data, shape), device).require_grad()
}

#[test]
fn should_diff_bilinear_upsample_align_corners() {
    let device = AutodiffDevice::new();
    let x = make_input([2, 2, 2, 4], &device);
    let upstream = TestTensor::<4>::from_data(
        TensorData::from([
            [
                [
                    [2.0, -4.0, 2.0, 0.0, -2.0],
                    [0.0, 4.0, -2.0, 4.0, 2.0],
                    [-2.0, 0.0, 4.0, -4.0, 1.0],
                ],
                [
                    [1.0, 0.0, -2.0, 4.0, 1.0],
                    [-2.0, 2.0, 2.0, -2.0, 0.0],
                    [3.0, -4.0, 0.0, 2.0, -3.0],
                ],
            ],
            [
                [
                    [-1.0, 2.0, 0.0, -2.0, 3.0],
                    [4.0, -2.0, 4.0, 0.0, -2.0],
                    [0.0, 2.0, -2.0, 4.0, 0.0],
                ],
                [
                    [3.0, -2.0, 4.0, 2.0, -1.0],
                    [-4.0, 0.0, 2.0, -4.0, 4.0],
                    [1.0, 4.0, -4.0, 0.0, 2.0],
                ],
            ],
        ]),
        &device,
    );

    let output = interpolate(
        x.clone(),
        InterpolateOptions::new(InterpolateMode::Bilinear {
            coordinate_transform: CoordinateTransformMode::AlignCorners,
        })
        .with_output_size([3, 5]),
    );
    let grads = (output * upstream).sum().backward();
    let grad_x = x.grad(&grads).unwrap();

    let expected = TensorData::from([
        [
            [[1.5, -1.0, 2.0, -0.5], [-1.5, 3.0, 0.0, 1.5]],
            [[0.25, 0.25, 1.75, 1.75], [1.25, -1.75, 1.25, -2.75]],
        ],
        [
            [[1.25, 1.75, -0.5, 1.5], [2.25, 0.75, 3.0, 0.0]],
            [[0.5, 1.0, 2.5, 1.0], [0.0, 1.5, -3.0, 3.5]],
        ],
    ]);

    grad_x
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_diff_bilinear_upsample_half_pixel() {
    let device = AutodiffDevice::new();
    let x = make_input([1, 2, 2, 3], &device);
    let upstream = TestTensor::<4>::from_data(
        TensorData::from([[
            [
                [2.0, -4.0, 0.0, 4.0, -2.0, 1.0],
                [4.0, 0.0, -4.0, 4.0, 0.0, -4.0],
                [-4.0, 4.0, 4.0, 0.0, 4.0, 0.0],
                [1.0, 2.0, -2.0, -4.0, 2.0, 3.0],
            ],
            [
                [-2.0, 4.0, 2.0, -2.0, 0.0, 2.0],
                [0.0, -4.0, 4.0, 0.0, 4.0, -4.0],
                [4.0, 0.0, -4.0, 4.0, -4.0, 4.0],
                [-1.0, 2.0, 0.0, 2.0, -2.0, 0.0],
            ],
        ]]),
        &device,
    );

    let output = interpolate(
        x.clone(),
        InterpolateOptions::new(InterpolateMode::Bilinear {
            coordinate_transform: CoordinateTransformMode::HalfPixel,
        })
        .with_output_size([4, 6]),
    );
    let grads = (output * upstream).sum().backward();
    let grad_x = x.grad(&grads).unwrap();

    let expected = TensorData::from([[
        [[1.25, 2.75, -1.0], [2.75, 0.25, 5.0]],
        [[0.75, 3.0, 1.25], [2.25, 1.5, 0.25]],
    ]]);

    grad_x
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_diff_bilinear_downsample_align_corners() {
    let device = AutodiffDevice::new();
    let x = make_input([2, 1, 6, 4], &device);
    let upstream = TestTensor::<4>::from_data(
        TensorData::from([
            [[
                [2.0, -4.0, 1.0],
                [4.0, 4.0, -4.0],
                [-4.0, 6.0, 4.0],
                [4.0, -4.0, 4.0],
                [-1.0, 2.0, 3.0],
            ]],
            [[
                [-3.0, 2.0, 0.0],
                [-4.0, 8.0, 4.0],
                [2.0, -2.0, 6.0],
                [8.0, 4.0, -8.0],
                [1.0, -6.0, 2.0],
            ]],
        ]),
        &device,
    );

    let output = interpolate(
        x.clone(),
        InterpolateOptions::new(InterpolateMode::Bilinear {
            coordinate_transform: CoordinateTransformMode::AlignCorners,
        })
        .with_output_size([5, 3]),
    );
    let grads = (output * upstream).sum().backward();
    let grad_x = x.grad(&grads).unwrap();

    let expected = TensorData::from([
        [[
            [2.0, -2.0, -2.0, 1.0],
            [3.0, 1.5, 1.5, -3.0],
            [-1.0, 2.0, 2.0, 1.0],
            [-1.0, 1.0, 1.0, 3.0],
            [3.0, -1.5, -1.5, 3.0],
            [-1.0, 1.0, 1.0, 3.0],
        ]],
        [[
            [-3.0, 1.0, 1.0, 0.0],
            [-3.0, 3.0, 3.0, 3.0],
            [0.0, 0.5, 0.5, 4.0],
            [3.0, 0.0, 0.0, 1.0],
            [6.0, 1.5, 1.5, -6.0],
            [1.0, -3.0, -3.0, 2.0],
        ]],
    ]);

    grad_x
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_diff_bilinear_downsample_half_pixel() {
    let device = AutodiffDevice::new();
    let x = make_input([1, 2, 6, 5], &device);
    let upstream = TestTensor::<4>::from_data(
        TensorData::from([[
            [[4.0, -8.0], [8.0, 4.0], [-4.0, 4.0], [-4.0, 8.0]],
            [[-8.0, 4.0], [4.0, -8.0], [4.0, 12.0], [8.0, -4.0]],
        ]]),
        &device,
    );

    let output = interpolate(
        x.clone(),
        InterpolateOptions::new(InterpolateMode::Bilinear {
            coordinate_transform: CoordinateTransformMode::HalfPixel,
        })
        .with_output_size([4, 2]),
    );
    let grads = (output * upstream).sum().backward();
    let grad_x = x.grad(&grads).unwrap();

    let expected = TensorData::from([[
        [
            [0.75, 2.25, 0.0, -4.5, -1.5],
            [0.75, 2.25, 0.0, -0.75, -0.25],
            [1.5, 4.5, 0.0, 2.25, 0.75],
            [-0.75, -2.25, 0.0, 2.25, 0.75],
            [-0.5, -1.5, 0.0, 2.25, 0.75],
            [-0.75, -2.25, 0.0, 4.5, 1.5],
        ],
        [
            [-1.5, -4.5, 0.0, 2.25, 0.75],
            [-0.25, -0.75, 0.0, -0.75, -0.25],
            [0.75, 2.25, 0.0, -4.5, -1.5],
            [0.75, 2.25, 0.0, 6.75, 2.25],
            [0.75, 2.25, 0.0, 1.5, 0.5],
            [1.5, 4.5, 0.0, -2.25, -0.75],
        ],
    ]]);

    grad_x
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}
