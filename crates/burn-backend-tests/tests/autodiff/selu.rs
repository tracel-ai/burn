use super::*;
use burn_tensor::{TensorData, Tolerance, activation};

#[test]
fn should_diff_selu() {
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<1>::from_data([-1.0, 0.0, 2.0], &device).require_grad();

    let output = activation::selu(tensor.clone()).sum();
    let grads = output.backward();

    // Derivative of SELU: gamma for x > 0, gamma * alpha * exp(x) for x <= 0.
    let expected = TensorData::from([0.646769, 1.758099, 1.050701]);
    tensor
        .grad(&grads)
        .unwrap()
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_diff_selu_large_positive() {
    let device = AutodiffDevice::new();
    // Evaluating `exp(x)` on positive elements before masking overflows to `inf`,
    // which yields `inf * 0 = NaN` in the backward pass.
    let tensor = TestTensor::<1>::from_data([-1000.0, 0.0, 1000.0], &device).require_grad();

    let output = activation::selu(tensor.clone()).sum();
    let grads = output.backward();

    let expected = TensorData::from([0.0, 1.758099, 1.050701]);
    tensor
        .grad(&grads)
        .unwrap()
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}
