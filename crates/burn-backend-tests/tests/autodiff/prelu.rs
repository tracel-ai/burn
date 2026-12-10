use super::*;
use burn_tensor::{TensorData, Tolerance, activation};

#[test]
fn should_diff_prelu_per_channel() {
    let device = AutodiffDevice::new();

    // Shape [2, 3, 2]: 2 batches, 3 channels, 2 spatial positions.
    let x = TestTensor::<3>::from_data(
        TensorData::from([
            [[-2.0, 1.5], [0.5, -3.0], [-1.0, -4.0]],
            [[3.5, -0.5], [-2.5, 2.0], [1.25, -1.5]],
        ]),
        &device,
    )
    .require_grad();
    let alpha =
        TestTensor::<1>::from_data(TensorData::from([0.25, -0.5, 0.75]), &device).require_grad();
    let upstream = TestTensor::<3>::from_data(
        TensorData::from([
            [[1.5, -2.0], [0.5, 2.0], [-1.0, 0.5]],
            [[1.0, -3.0], [2.5, -1.5], [2.0, -0.5]],
        ]),
        &device,
    );

    let output = activation::prelu(x.clone(), alpha.clone());
    let grads = (output * upstream).sum().backward();

    let grad_x = x.grad(&grads).unwrap();
    let grad_alpha = alpha.grad(&grads).unwrap();

    let expected_x = TensorData::from([
        [[0.375, -2.0], [0.5, -1.0], [-0.75, 0.375]],
        [[1.0, -0.75], [-1.25, -1.5], [2.0, -0.375]],
    ]);
    let expected_alpha = TensorData::from([-1.5, -12.25, -0.25]);

    grad_x
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected_x, Tolerance::default());
    grad_alpha
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected_alpha, Tolerance::default());
}

#[test]
fn should_diff_prelu_scalar_weight() {
    let device = AutodiffDevice::new();

    let x = TestTensor::<2>::from_data(
        TensorData::from([[-2.0, 1.0, -0.5], [3.0, -1.5, 2.5]]),
        &device,
    )
    .require_grad();
    let alpha = TestTensor::<1>::from_data(TensorData::from([0.5]), &device).require_grad();
    let upstream = TestTensor::<2>::from_data(
        TensorData::from([[1.5, -1.0, 2.0], [0.5, -2.0, 1.0]]),
        &device,
    );

    let output = activation::prelu(x.clone(), alpha.clone());
    let grads = (output * upstream).sum().backward();

    let grad_x = x.grad(&grads).unwrap();
    let grad_alpha = alpha.grad(&grads).unwrap();

    let expected_x = TensorData::from([[0.75, -1.0, 1.0], [0.5, -1.0, 1.0]]);
    let expected_alpha = TensorData::from([-1.0]);

    grad_x
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected_x, Tolerance::default());
    grad_alpha
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected_alpha, Tolerance::default());
}

#[test]
fn should_diff_prelu_input_only() {
    let device = AutodiffDevice::new();

    let x = TestTensor::<2>::from_data(TensorData::from([[-2.0, 1.5], [0.5, -3.0]]), &device)
        .require_grad();
    let alpha = TestTensor::<1>::from_data(TensorData::from([0.25, -0.5]), &device);
    let upstream = TestTensor::<2>::from_data(TensorData::from([[2.0, -1.0], [1.5, 2.0]]), &device);

    let output = activation::prelu(x.clone(), alpha.clone());
    let grads = (output * upstream).sum().backward();

    let grad_x = x.grad(&grads).unwrap();
    let expected_x = TensorData::from([[0.5, -1.0], [1.5, -1.0]]);

    grad_x
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected_x, Tolerance::default());
    assert!(alpha.grad(&grads).is_none());
}

#[test]
fn should_diff_prelu_weight_only() {
    let device = AutodiffDevice::new();

    let x = TestTensor::<2>::from_data(TensorData::from([[-2.0, 1.5], [0.5, -3.0]]), &device);
    let alpha = TestTensor::<1>::from_data(TensorData::from([0.25, -0.5]), &device).require_grad();
    let upstream = TestTensor::<2>::from_data(TensorData::from([[2.0, -1.0], [1.5, 2.0]]), &device);

    let output = activation::prelu(x.clone(), alpha.clone());
    let grads = (output * upstream).sum().backward();

    let grad_alpha = alpha.grad(&grads).unwrap();
    let expected_alpha = TensorData::from([-4.0, -6.0]);

    grad_alpha
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected_alpha, Tolerance::default());
    assert!(x.grad(&grads).is_none());
}
