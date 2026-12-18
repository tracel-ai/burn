use super::*;
use burn_tensor::TensorData;
use burn_tensor::Tolerance;

#[test]
fn should_diff_median() {
    let device = AutodiffDevice::new();
    let tensor =
        TestTensor::<2>::from_data([[3.0, 5.0, 1.0], [4.0, 2.0, 6.0]], &device).require_grad();

    let grads = tensor.clone().median(1).backward();
    let grad = tensor.grad(&grads).unwrap();

    let expected = TensorData::from([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
    grad.to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_diff_median_to_the_first_nan() {
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<2>::from_data(
        [[3.0, f32::NAN, 1.0, f32::NAN], [4.0, 2.0, 6.0, 5.0]],
        &device,
    )
    .require_grad();

    let grads = tensor.clone().median(1).backward();
    let grad = tensor.grad(&grads).unwrap();

    let expected = TensorData::from([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]);
    grad.to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_diff_median_with_indices_to_the_first_nan() {
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<2>::from_data(
        [[3.0, f32::NAN, 1.0, f32::NAN], [4.0, 2.0, 6.0, 5.0]],
        &device,
    )
    .require_grad();

    let (values, _indices) = tensor.clone().median_with_indices(1);
    let grads = values.backward();
    let grad = tensor.grad(&grads).unwrap();

    let expected = TensorData::from([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]);
    grad.to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}
