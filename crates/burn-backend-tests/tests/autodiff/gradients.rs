use super::*;
use burn_tensor::{Distribution, activation};

#[test]
fn should_update_tensor_when_grad_replace() {
    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::random([32, 32], Distribution::Default, &device).require_grad();
    let tensor_2 = TestTensor::random([32, 32], Distribution::Default, &device);

    let x = tensor_1.clone().matmul(activation::gelu(tensor_2));
    let mut grads = x.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();

    let grad_1_updated =
        TestTensor::random([32, 32], Distribution::Default, &device).require_grad();
    tensor_1.grad_replace(&mut grads, grad_1_updated.clone().inner());

    let grad_1_new = tensor_1.grad(&grads).unwrap();

    assert_ne!(grad_1_new.to_data(), grad_1.into_data());
    assert_eq!(grad_1_new.into_data(), grad_1_updated.into_data());
}

#[test]
#[should_panic(expected = "Gradient must use the tensor's inner backend")]
fn grad_replace_rejects_tracked_replacement() {
    let tensor = TestTensor::<1>::from_data([2.0f32], &AutodiffDevice::new()).require_grad();
    let mut grads = tensor.clone().mul(tensor.clone()).backward();
    tensor.grad_replace(&mut grads, tensor.clone());
}
