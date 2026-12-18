//! Gradients and tensor context across compute-backend transfers.
//!
//! This integration test uses two fixed CPU backends and covers both transfer
//! directions and checkpointing strategies. Unlike the shared autodiff suite, it
//! does not select a single backend through `BURN_DEVICE`.
//!
//! Run with `cargo test -p burn-backend-tests --features flex,cpu --test autodiff_transfer`.
//! The Flex pass in `xtask test` and the default `cargo run-checks` invocation
//! also run this target, separately from the single-backend suites.

use burn_tensor::{Device, GradientCheckpointingStrategy, Tensor, TensorData};

fn devices() -> [(Device, Device); 2] {
    [
        (Device::flex(), Device::cpu()),
        (Device::cpu(), Device::flex()),
    ]
}

fn strategies() -> [GradientCheckpointingStrategy; 2] {
    [
        GradientCheckpointingStrategy::Disabled,
        GradientCheckpointingStrategy::Balanced,
    ]
}

fn enabled(tensor: Tensor<1>, strategy: GradientCheckpointingStrategy) -> Tensor<1> {
    tensor
        .autodiff()
        .with_gradient_checkpointing_strategy(strategy)
}

#[test]
fn transfers_preserve_values_and_source_context() {
    for (source, destination) in devices() {
        for strategy in strategies() {
            let plain = Tensor::<1>::from_floats([2.0, 3.0], &source);
            let opposite = match strategy {
                GradientCheckpointingStrategy::Disabled => {
                    destination.clone().autodiff().gradient_checkpointing()
                }
                GradientCheckpointingStrategy::Balanced => destination.clone().autodiff(),
            };
            for target in [&destination, &opposite] {
                let moved_plain = plain.clone().to_device(target);
                assert!(!moved_plain.is_autodiff());
                assert!(!moved_plain.is_tracked());
                assert_eq!(moved_plain.device(), destination);
                moved_plain
                    .into_data()
                    .assert_eq(&TensorData::from([2.0f32, 3.0]), true);

                for tracked in [false, true] {
                    let input = enabled(plain.clone(), strategy).set_require_grad(tracked);
                    let dtype = input.dtype();
                    let output = input.to_device(target);
                    assert_eq!(output.device(), destination);
                    assert_eq!(output.shape().dims(), [2]);
                    assert_eq!(output.dtype(), dtype);
                    assert!(output.is_autodiff());
                    assert_eq!(output.gradient_checkpointing_strategy(), Some(strategy));
                    assert_eq!(output.is_tracked(), tracked);
                    assert!(!output.is_require_grad());
                    output
                        .into_data()
                        .assert_eq(&TensorData::from([2.0f32, 3.0]), true);
                }
            }
        }
    }
}

#[test]
fn backward_crosses_transfer_and_accumulates_local_and_remote_branches() {
    for (source, destination) in devices() {
        for strategy in strategies() {
            let x = enabled(Tensor::<1>::from_floats([2.0, 3.0], &source), strategy).require_grad();
            let before = x.clone() * x.clone();
            let moved = before.to_device(&destination);
            // A local x^2 branch and a transferred x^4 branch join on the destination.
            let local = (x.clone() * x.clone()).to_device(&destination);
            let output = (moved.clone() * moved.clone() + local).sum();
            let grads = output.backward();
            let grad = x
                .grad(&grads)
                .expect("source gradient must survive the transfer");
            assert_eq!(grad.device(), source);
            assert!(!grad.is_autodiff());
            grad.into_data()
                .assert_eq(&TensorData::from([36.0f32, 114.0]), true);
            assert!(moved.grad(&grads).is_none());
        }
    }
}

#[test]
fn round_trip_and_untracked_transferred_constants_support_checkpointing() {
    for (source, destination) in devices() {
        for strategy in strategies() {
            let x = enabled(Tensor::<1>::from_floats([2.0, 3.0], &source), strategy).require_grad();
            // This untracked transfer must remain available as a saved value in backward.
            let constant = enabled(Tensor::<1>::from_floats([4.0, 5.0], &source), strategy)
                .to_device(&destination);
            let moved = x.clone().to_device(&destination);
            let squared = moved.clone() * moved;
            let remote = squared * constant.clone();
            let returned = remote.to_device(&source);
            let output = (returned + x.clone()).sum();
            let grads = output.backward();
            x.grad(&grads)
                .unwrap()
                .into_data()
                .assert_eq(&TensorData::from([17.0f32, 31.0]), true);
            assert!(!constant.is_tracked());
            assert!(constant.grad(&grads).is_none());
        }
    }
}

#[test]
#[should_panic(expected = "Tensor::backward requires a tracked autodiff tensor")]
fn backward_rejects_an_untracked_transfer() {
    let constant = Tensor::<1>::ones([2], &Device::flex().autodiff());
    let moved = constant.to_device(&Device::cpu());
    assert!(!moved.is_tracked());
    let _ = moved.backward();
}

#[test]
#[should_panic(expected = "Gradient must use the tensor's inner backend")]
fn grad_replace_rejects_a_different_concrete_backend() {
    let x = Tensor::<1>::from_floats([2.0], &Device::cpu().autodiff()).require_grad();
    let mut grads = (x.clone() * x.clone()).backward();
    x.grad_replace(&mut grads, Tensor::from_floats([1.0], &Device::flex()));
}

#[test]
fn distributed_parameter_must_use_the_loss_backend() {
    let x = Tensor::<1>::from_floats([2.0], &Device::cpu().autodiff())
        .require_grad()
        .set_distributed(burn_backend::distributed::DistributedParamId::new());
    let square = x.clone() * x.clone();
    let moved = square.clone().to_device(&Device::flex().autodiff());
    let invalid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (moved.clone() * moved).backward()
    }));
    assert!(invalid.is_err());
    let grads = (square * x.clone()).backward();
    x.grad(&grads)
        .unwrap()
        .into_data()
        .assert_eq(&TensorData::from([12.0f32]), false);
}
