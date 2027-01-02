use super::*;
use burn_tensor::TensorData;

/// Example using the sign function with PyTorch:
// >>> import torch
// >>> # Create a tensor with requires_grad=True
// >>> x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
// >>> # Forward pass: Apply the sign function
// >>> y = torch.sign(x)
// >>> print("Forward pass:")
// Forward pass:
// >>> print("x:", x)
// x: tensor([-2., -1.,  0.,  1.,  2.], requires_grad=True)
// >>> print("y:", y)
// y: tensor([-1., -1.,  0.,  1.,  1.], grad_fn=<SignBackward0>)
// >>> # Compute the loss (just an example)
// >>> loss = y.sum()
// >>> # Backward pass: Compute the gradients
// >>> loss.backward()
// >>> print("\nBackward pass:")
// Backward pass:
// >>> print("x.grad:", x.grad)
// x.grad: tensor([0., 0., 0., 0., 0.])

#[test]
fn should_diff_sign() {
    let data = TensorData::from([-2.0, -1.0, 0.0, 1.0, 2.0]);

    let device = AutodiffDevice::new();
    let x = TestTensor::<1>::from_data(data, &device).require_grad();

    let y = x.clone().sign();

    let loss = y.clone().sum();
    let grads = loss.backward();
    let grad = x.grad(&grads).unwrap();

    y.to_data()
        .assert_eq(&TensorData::from([-1., -1., 0., 1., 1.]), false);
    grad.to_data()
        .assert_eq(&TensorData::from([0., 0., 0., 0., 0.]), false);
}

#[test]
fn should_diff_sign_with_non_finite_grad() {
    let device = AutodiffDevice::new();
    let x = TestTensor::<1>::from_data([-2.0, -1.0, 0.0, 1.0, 2.0], &device).require_grad();
    // Multiplying upstream inf/-inf/NaN by 0 produces NaN instead of 0.
    let weights = TestTensor::<1>::from_data(
        [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0, -2.0],
        &device,
    );

    let loss = (x.clone().sign() * weights).sum();
    let grads = loss.backward();

    x.grad(&grads)
        .unwrap()
        .to_data()
        .assert_eq(&TensorData::from([0., 0., 0., 0., 0.]), false);
}
