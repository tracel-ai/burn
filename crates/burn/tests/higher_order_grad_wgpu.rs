//! Public higher-order autodiff coverage on the WGPU backend.
//!
//! Run with:
//! `cargo test -p burn --no-default-features --features std,autodiff,wgpu --test higher_order_grad_wgpu`
//!
//! This target is not part of CI yet: the macOS/GPU jobs don't build this `burn` test target, and a
//! separate release build would materially lengthen those jobs.
#![cfg(all(feature = "autodiff", feature = "wgpu"))]

use burn::tensor::{Device, Tensor, grad, value_and_grad};

fn device() -> Device {
    Device::wgpu(Default::default()).autodiff()
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_into_vec::<f32>().unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1.0e-5,
            "expected {expected}, got {actual} (actual: {actual:?}, expected: {expected:?})"
        );
    }
}

#[test]
fn public_grad_transforms_run_on_wgpu() {
    let device = device();
    let input = Tensor::<1>::from_data([1.0f32, 2.0, 3.0], &device);

    let derivative = grad(|x: Tensor<1>| (x.clone() * x).sum())(input.clone());
    assert_close(&values(derivative), &[2.0, 4.0, 6.0]);

    let (value, derivative) = value_and_grad(|x: Tensor<1>| (x.clone() * x).sum())(input);
    assert_close(&values(value), &[14.0]);
    assert_close(&values(derivative), &[2.0, 4.0, 6.0]);
}

#[test]
fn nested_grad_and_captured_parameter_graph_run_on_wgpu() {
    let device = device();
    let input = Tensor::<1>::from_data([2.0f32], &device);

    let second = grad(grad(|x: Tensor<1>| (x.clone() * x.clone() * x).sum()))(input);
    assert_close(&values(second), &[12.0]);

    let weight = Tensor::<1>::from_data([2.0f32], &device).require_grad();
    let input = Tensor::<1>::from_data([3.0f32], &device);
    let derivative = {
        let weight = weight.clone();
        grad(move |x: Tensor<1>| (x.clone() * x * weight.clone()).sum())(input)
    };
    let grads = derivative.sum().backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");
    assert_close(&values(weight_grad), &[6.0]);
}
