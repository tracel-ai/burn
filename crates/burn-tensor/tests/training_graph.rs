#![cfg(all(feature = "capture", feature = "autodiff", feature = "std"))]

use burn_dispatch::devices::FlexDevice;
use burn_tensor::{Device, Tensor, capture_train_fn};

#[test]
fn losses_and_weights_follow_each_batch_exactly_once() {
    let device = Device::new(FlexDevice).autodiff();
    let input = |value: f32| Tensor::<1>::from_floats([value], &device);
    let mut calls = 0;
    let mut graph = capture_train_fn(&device, input(2.), input(1.), |w, x| {
        calls += 1;
        let w = w.autodiff().require_grad();
        let loss = (w.clone() * x).square().sum();
        let gradient = w.grad(&loss.backward()).unwrap();
        (w.inner() - gradient * 0.125, loss)
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert!(!graph.is_hardware());
    let first = graph.output().unwrap();
    assert!(!first.is_autodiff());
    assert_eq!(graph.state().unwrap().into_scalar::<f32>(), 1.5);
    assert!(graph.replay(Tensor::zeros([2], &device)).is_err());
    assert_eq!(graph.replay(input(2.)).unwrap().into_scalar::<f32>(), 9.);
    assert_eq!(graph.replay(input(3.)).unwrap().into_scalar::<f32>(), 0.);
    assert_eq!(first.into_scalar::<f32>(), 4.);
}

#[test]
fn rejects_a_step_that_changes_state_shape() {
    let device = Device::new(FlexDevice);
    let w = Tensor::<1>::ones([2], &device);
    assert!(capture_train_fn(&device, w.clone(), w, |w, x| (w.sum(), x)).is_err());
}

#[test]
fn same_device_transfer_preserves_the_gradient_path() {
    let device = Device::new(FlexDevice);
    let input = Tensor::<1>::ones([1], &device);
    let graph = capture_train_fn(&device, input.clone(), input, |w, x| {
        let w = w.autodiff().require_grad();
        let aligned = w.clone().to_device(&x.device());
        let grads = (aligned.clone() * x).sum().backward();
        assert!(aligned.grad(&grads).is_none());
        let grad = w.grad(&grads).unwrap();
        (w.inner() - grad.clone(), grad)
    })
    .unwrap();
    assert_eq!(graph.state().unwrap().into_scalar::<f32>(), 0.);
}
