use super::*;
use burn_tensor::{TensorData, Tolerance, activation};

#[test]
fn should_diff_celu() {
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<1>::from_data([-2.0, 0.0, 2.0], &device).require_grad();

    let output = activation::celu(tensor.clone(), 2.0).sum();
    let grads = output.backward();

    // Derivative of CELU: 1 for x > 0, exp(x / alpha) for x <= 0.
    let expected = TensorData::from([0.367879, 1.0, 1.0]);
    tensor
        .grad(&grads)
        .unwrap()
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_diff_celu_large_positive() {
    let device = AutodiffDevice::new();
    // Evaluating `exp(x / alpha)` on positive elements before masking overflows to `inf`,
    // which yields `inf * 0 = NaN` in the backward pass.
    let tensor = TestTensor::<1>::from_data([-1500.0, 0.0, 1500.0], &device).require_grad();

    let output = activation::celu(tensor.clone(), 2.0).sum();
    let grads = output.backward();

    let expected = TensorData::from([0.0, 1.0, 1.0]);
    tensor
        .grad(&grads)
        .unwrap()
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}
