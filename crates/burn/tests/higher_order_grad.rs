//! Function-transform higher-order autodiff through the public tensor API.
#![cfg(all(feature = "autodiff", feature = "flex"))]

use core::cell::Cell;

use burn::tensor::{
    Device, GradientCheckpointingStrategy, Shape, Tensor, TensorData, grad,
    module::layer_norm,
    quantization::{QuantScheme, QuantizationParameters, coarser_shape, params_shape},
    value_and_grad,
};

fn device() -> Device {
    Device::flex().autodiff()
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
fn first_derivative_is_correct_and_reusable() {
    let device = device();
    let first = Tensor::<1>::from_data([1.0f32, 2.0, 3.0], &device);
    let second = Tensor::<1>::from_data([-1.0f32, 0.5], &device);
    let df = grad(|x: Tensor<1>| (x.clone() * x).sum());

    let first = df(first);
    let second = df(second);

    assert_close(&values(first), &[2.0, 4.0, 6.0]);
    assert_close(&values(second), &[-2.0, 1.0]);
}

#[test]
fn inline_closure_argument_type_is_inferred() {
    let device = device();
    let x = Tensor::<1>::from_data([1.0f32, 2.0, 3.0], &device);
    let derivative = grad(|x| (x.clone() * x).sum())(x);

    assert_close(&values(derivative), &[2.0, 4.0, 6.0]);
}

#[test]
fn value_and_grad_uses_one_forward_pass() {
    let device = device();
    let x = Tensor::<1>::from_data([1.0f32, 2.0, 3.0], &device);
    let calls = Cell::new(0);
    let (value, derivative) = value_and_grad(|x: Tensor<1>| {
        calls.set(calls.get() + 1);
        (x.clone() * x).sum()
    })(x);

    assert_eq!(calls.get(), 1);
    assert_close(&values(value), &[14.0]);
    assert_close(&values(derivative), &[2.0, 4.0, 6.0]);
}

#[test]
fn nested_transform_computes_second_derivative() {
    let device = device();
    let x = Tensor::<1>::from_data([2.0f32], &device);
    let df = grad(|x: Tensor<1>| (x.clone() * x.clone() * x).sum());
    let ddf = grad(df);
    let second = ddf(x);

    assert_close(&values(second), &[12.0]);
}

#[test]
fn nested_transform_computes_third_derivative() {
    fn cubic(x: Tensor<1>) -> Tensor<1> {
        (x.clone() * x.clone() * x).sum()
    }

    let device = device();
    let x = Tensor::<1>::from_data([2.0f32], &device);
    let third = grad(grad(grad(cubic)))(x);

    assert_close(&values(third), &[6.0]);
}

#[test]
fn second_derivative_loss_trains_captured_parameters() {
    let device = device();
    let weight = Tensor::<1>::from_data([2.0f32], &device).require_grad();
    let x = Tensor::<1>::from_data([3.0f32], &device);
    let function = {
        let weight = weight.clone();
        move |x: Tensor<1>| (x.clone() * x * weight.clone()).sum()
    };

    let second = grad(grad(function))(x);
    let second_data = values(second.clone());
    let loss = second.sum();
    let grads = loss.backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&second_data, &[4.0]);
    assert_close(&values(weight_grad), &[2.0]);
}

#[test]
fn captured_variable_mixed_partials_match_both_orders() {
    let device = device();

    let x = Tensor::<1>::from_data([2.0f32], &device);
    let y = Tensor::<1>::from_data([3.0f32], &device).require_grad();
    let df_dx = {
        let y = y.clone();
        grad(move |x: Tensor<1>| (x.clone() * x.clone() * y.clone() * y.clone()).sum())
    }(x);
    let df_dx_data = values(df_dx.clone());
    let grads = df_dx.sum().backward();
    let df_dxdy = y.grad(&grads).expect("mixed partial through captured y");

    assert_close(&df_dx_data, &[36.0]);
    assert_close(&values(df_dxdy), &[24.0]);

    let x = Tensor::<1>::from_data([2.0f32], &device).require_grad();
    let y = Tensor::<1>::from_data([3.0f32], &device);
    let df_dy = {
        let x = x.clone();
        grad(move |y: Tensor<1>| (x.clone() * x.clone() * y.clone() * y.clone()).sum())
    }(y);
    let df_dy_data = values(df_dy.clone());
    let grads = df_dy.sum().backward();
    let df_dydx = x.grad(&grads).expect("mixed partial through captured x");

    assert_close(&df_dy_data, &[24.0]);
    assert_close(&values(df_dydx), &[24.0]);
}

#[test]
fn loss_mixing_first_and_second_derivatives_backprops_once() {
    let device = device();
    let weight = Tensor::<1>::from_data([2.0f32], &device).require_grad();
    let x = Tensor::<1>::from_data([3.0f32], &device);
    let first = {
        let weight = weight.clone();
        grad(move |x: Tensor<1>| (x.clone() * x * weight.clone()).sum())(x.clone())
    };
    let second = {
        let weight = weight.clone();
        grad(grad(move |x: Tensor<1>| {
            (x.clone() * x * weight.clone()).sum()
        }))(x)
    };
    let loss = first.sum() + second.sum();
    let grads = loss.backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&values(weight_grad), &[8.0]);
}

#[test]
fn inner_transform_preserves_outer_scoped_captures() {
    let device = device();
    let x = Tensor::<1>::from_data([2.0f32], &device);
    let outer = |x: Tensor<1>| {
        let scale = x.clone() * 2.0;
        let inner = {
            let scale = scale.clone();
            grad(move |y: Tensor<1>| (y.clone() * y.clone() * scale.clone()).sum())
        };
        inner(x.clone()).sum()
    };

    let second = grad(outer)(x);

    assert_close(&values(second), &[16.0]);
}

#[test]
fn inner_transform_promotes_outer_scoped_vector_capture() {
    let device = device();
    let x = Tensor::<1>::from_data([2.0f32], &device);
    let outer = |x: Tensor<1>| {
        let scale = x.clone() * 2.0;
        let inner = {
            let scale = scale.clone();
            grad(move |y: Tensor<1>| {
                let joined = Tensor::cat(vec![y.clone(), scale.clone()], 0);
                let total = joined.clone().sum();
                (joined * total).sum()
            })
        };
        inner(x.clone()).sum()
    };

    let second = grad(outer)(x);

    assert_close(&values(second), &[6.0]);
}

#[test]
fn inner_transform_promotes_outer_scoped_optional_capture() {
    let device = device();
    let x = Tensor::<1>::from_data([1.0f32, 3.0], &device);
    let outer = |x: Tensor<1>| {
        let beta = x.clone() * 2.0;
        let inner = {
            let beta = beta.clone();
            grad(move |y: Tensor<1>| {
                let gamma = Tensor::<1>::ones([2], &y.device());
                layer_norm(y, gamma, Some(beta.clone()), 1.0e-5).sum()
            })
        };
        let derivative = inner(x.clone()).sum();
        derivative + beta.sum()
    };

    let second = grad(outer)(x);

    assert_close(&values(second), &[2.0, 2.0]);
}

// The input defines the caller's autodiff level. A transform over a tensor below an enclosing
// scope is rejected rather than guessing how to lift the inner scope above the captured tensors.
#[test]
#[should_panic(expected = "different scope")]
fn inner_gradient_over_lower_level_argument_is_rejected() {
    let device = device();
    let base = Tensor::<1>::from_data([2.0f32], &device);
    let outer = |x: Tensor<1>| {
        let scale = x.clone() * 2.0;
        let inner = {
            let scale = scale.clone();
            grad(move |y: Tensor<1>| (y * scale.clone()).sum())
        };
        inner(base.clone()).sum()
    };

    let _ = grad(outer)(Tensor::<1>::from_data([3.0f32], &device));
}

#[test]
fn independent_scopes_combine_at_the_caller_level() {
    let device = device();
    let weight = Tensor::<1>::from_data([2.0f32], &device).require_grad();
    let transform = {
        let weight = weight.clone();
        grad(move |x: Tensor<1>| (x * weight.clone()).sum())
    };
    let first = transform(Tensor::<1>::from_data([1.0f32], &device));
    let second = transform(Tensor::<1>::from_data([3.0f32], &device));
    let loss = first.sum() + second.sum();

    let grads = loss.backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&values(weight_grad), &[2.0]);
}

#[test]
fn scoped_gradients_work_with_gradient_checkpointing() {
    let device = Device::flex().autodiff().gradient_checkpointing();
    let weight = Tensor::<1>::from_data([2.0f32], &device).require_grad();
    let input = Tensor::<1>::from_data([3.0f32], &device);
    assert_eq!(
        input.gradient_checkpointing_strategy(),
        Some(GradientCheckpointingStrategy::Balanced)
    );
    let transform = {
        let weight = weight.clone();
        grad(move |x: Tensor<1>| (x.clone() * x * weight.clone()).sum())
    };
    let derivative = transform(input);
    assert_eq!(
        derivative.gradient_checkpointing_strategy(),
        Some(GradientCheckpointingStrategy::Balanced)
    );
    let loss = derivative.clone().sum();
    let grads = loss.backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&values(derivative), &[12.0]);
    assert_close(&values(weight_grad), &[6.0]);
}

#[test]
fn scoped_input_aligns_with_captured_quantization_parameters() {
    let device = device();
    let scheme = QuantScheme::mxfp4_row_factored();
    let shape = Shape::new([2, 64]);
    let scales_shape = params_shape(&shape, &scheme);
    let coarser_shape = coarser_shape(&shape, &scheme).expect("two-level scheme");
    let qparams = QuantizationParameters {
        scales: Tensor::<1>::from_data(
            TensorData::new(
                vec![0.5f32; scales_shape.num_elements()],
                [scales_shape.num_elements()],
            ),
            &device,
        ),
        coarser: Some(Tensor::<1>::from_data(
            TensorData::new(
                vec![0.5f32; coarser_shape.num_elements()],
                [coarser_shape.num_elements()],
            ),
            &device,
        )),
    };
    let input = Tensor::<2>::from_data(
        TensorData::new((0..128).map(|i| i as f32 / 128.0).collect(), shape),
        &device,
    );

    let derivative = grad(|x: Tensor<2>| {
        // Quantization itself detaches, but its forward still aligns the scoped input with the
        // captured parameters at the caller's level.
        let _quantized = x.clone().quantize(&scheme, qparams.clone());
        x.sum()
    })(input);

    assert_close(&values(derivative), &[1.0; 128]);
}

#[test]
fn nested_scopes_can_change_gradient_checkpointing_strategy() {
    let device = Device::flex().autodiff();
    let input = Tensor::<1>::from_data([2.0f32], &device);

    let second = grad(|x: Tensor<1>| {
        let balanced =
            x.with_gradient_checkpointing_strategy(GradientCheckpointingStrategy::Balanced);
        assert_eq!(
            balanced.gradient_checkpointing_strategy(),
            Some(GradientCheckpointingStrategy::Balanced)
        );
        let first = grad(|y: Tensor<1>| (y.clone() * y.clone() * y).sum())(balanced);
        assert_eq!(
            first.gradient_checkpointing_strategy(),
            Some(GradientCheckpointingStrategy::Balanced)
        );
        first.sum()
    })(input);

    assert_close(&values(second), &[12.0]);
}

#[test]
fn matmul_gradient_preserves_weight_graph() {
    let device = device();
    let weight = Tensor::<2>::from_data([[2.0f32]], &device).require_grad();
    let input = Tensor::<2>::from_data([[1.0f32], [3.0]], &device);
    let transform = {
        let weight = weight.clone();
        grad(move |x: Tensor<2>| x.matmul(weight.clone()).sum())
    };

    let derivative = transform(input);
    let derivative_data = values(derivative.clone());
    let loss = (derivative.clone() * derivative).sum();
    let grads = loss.backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&derivative_data, &[2.0, 2.0]);
    assert_close(&values(weight_grad), &[8.0]);
}

#[test]
fn optional_container_alignment_preserves_parameter_graph() {
    let device = device();
    let beta = Tensor::<1>::from_data([0.2f32, -0.1], &device).require_grad();
    let gamma = Tensor::<1>::ones([2], &device);
    let input = Tensor::<2>::from_data([[1.0f32, 3.0]], &device);
    let transform = {
        let beta = beta.clone();
        let gamma = gamma.clone();
        value_and_grad(move |x: Tensor<2>| {
            layer_norm(x, gamma.clone(), Some(beta.clone()), 1.0e-5).sum()
        })
    };

    let (value, _derivative) = transform(input);
    let loss = value.sum();
    let grads = loss.backward();
    let beta_grad = beta.grad(&grads).expect("beta gradient");

    assert_close(&values(beta_grad), &[1.0, 1.0]);
}

#[test]
fn vector_container_alignment_preserves_parameter_graph() {
    let device = device();
    let weight = Tensor::<2>::from_data([[3.0f32, 4.0]], &device).require_grad();
    let input = Tensor::<2>::from_data([[1.0f32, 2.0]], &device);
    let transform = {
        let weight = weight.clone();
        grad(move |x: Tensor<2>| {
            let joined = Tensor::cat(vec![x, weight.clone()], 1);
            let sum = joined.sum();
            sum.clone() * sum
        })
    };

    let derivative = transform(input);
    let derivative_data = values(derivative.clone());
    let loss = derivative.sum();
    let grads = loss.backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&derivative_data, &[20.0, 20.0]);
    assert_close(&values(weight_grad), &[4.0, 4.0]);
}

#[test]
fn captured_parameters_keep_their_gradient_history() {
    let device = device();
    let weight = Tensor::<1>::from_data([2.0f32, 3.0], &device).require_grad();
    let input = Tensor::<1>::from_data([4.0f32, 5.0], &device);

    let transform = {
        let weight = weight.clone();
        grad(move |x: Tensor<1>| (x * weight.clone()).sum())
    };
    let derivative = transform(input);
    let derivative_data = values(derivative.clone());
    let loss = derivative.sum();
    let grads = loss.backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&derivative_data, &[2.0, 3.0]);
    assert_close(&values(weight_grad), &[1.0, 1.0]);
}

#[test]
fn value_and_grad_value_keeps_the_outer_graph() {
    let device = device();
    let weight = Tensor::<1>::from_data([2.0f32, 3.0], &device).require_grad();
    let input = Tensor::<1>::from_data([4.0f32, 5.0], &device);

    let (value, derivative) = {
        let weight = weight.clone();
        value_and_grad(move |x: Tensor<1>| (x * weight.clone()).sum())(input)
    };
    let value_data = values(value.clone());
    let derivative_data = values(derivative.clone());
    let loss = value.sum() + derivative.sum();
    let grads = loss.backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&value_data, &[23.0]);
    assert_close(&derivative_data, &[2.0, 3.0]);
    assert_close(&values(weight_grad), &[5.0, 6.0]);
}

#[test]
fn grad_does_not_track_the_caller_input() {
    let device = device();
    let input = Tensor::<1>::from_data([1.0f32, 2.0], &device);
    let caller_input = input.clone();

    let _ = grad(|x: Tensor<1>| (x.clone() * x).sum())(input);

    assert!(!caller_input.is_require_grad());
}

#[test]
#[should_panic(expected = "scalar output")]
fn non_scalar_output_panics_with_a_clear_message() {
    let device = device();
    let input = Tensor::<1>::from_data([1.0f32, 2.0], &device);
    let _ = grad(|x: Tensor<1>| x * 2.0)(input);
}

#[test]
fn plain_input_uses_default_caller_level() {
    let input = Tensor::<1>::from_data([2.0f32], &Device::flex());
    assert!(!input.is_autodiff());

    let derivative = grad(|x: Tensor<1>| (x.clone() * x.clone() * x).sum())(input);

    assert!(derivative.is_autodiff());
    assert_eq!(
        derivative.gradient_checkpointing_strategy(),
        Some(GradientCheckpointingStrategy::Disabled)
    );
    assert_close(&values(derivative), &[12.0]);
}

#[test]
fn inner_removes_one_level_while_without_autodiff_removes_all() {
    let device = device();
    let input = Tensor::<1>::from_data([2.0f32], &device);
    let observed = Cell::new((false, false));

    let derivative = grad(|x: Tensor<1>| {
        observed.set((
            x.clone().inner().is_autodiff(),
            x.clone().without_autodiff().is_autodiff(),
        ));
        x.sum()
    })(input);

    // Inside the transform the input is at the scope level. `inner()` leaves the caller's
    // autodiff level, while `without_autodiff()` removes every level.
    assert_eq!(observed.get(), (true, false));
    assert_close(&values(derivative), &[1.0]);
}

#[test]
fn detach_keeps_lower_level_graph_history() {
    let device = device();
    let parameter = Tensor::<1>::from_data([2.0f32], &device).require_grad();
    let input = parameter.clone() * parameter.clone();

    let derivative = grad(|x: Tensor<1>| {
        let detached = x.clone().detach();
        (x * detached).sum()
    })(input);
    let derivative_data = values(derivative.clone());
    let grads = derivative.sum().backward();
    let parameter_grad = parameter.grad(&grads).expect("lower-level graph retained");

    assert_close(&derivative_data, &[4.0]);
    assert_close(&values(parameter_grad), &[4.0]);
}

#[test]
fn plain_input_supports_nested_transforms() {
    let input = Tensor::<1>::from_data([2.0f32], &Device::flex());

    let second = grad(grad(|x: Tensor<1>| (x.clone() * x.clone() * x).sum()))(input);

    assert!(second.is_autodiff());
    assert_close(&values(second), &[12.0]);
}

#[test]
fn plain_input_preserves_captured_parameter_history() {
    let device = device();
    let weight = Tensor::<1>::from_data([2.0f32], &device).require_grad();
    let input = Tensor::<1>::from_data([3.0f32], &Device::flex());

    let derivative = {
        let weight = weight.clone();
        grad(move |x: Tensor<1>| (x.clone() * x * weight.clone()).sum())(input)
    };
    let grads = derivative.sum().backward();
    let weight_grad = weight.grad(&grads).expect("weight gradient");

    assert_close(&values(weight_grad), &[6.0]);
}

#[test]
fn plain_input_supports_value_and_grad() {
    let input = Tensor::<1>::from_data([1.0f32, 2.0, 3.0], &Device::flex());

    let (value, derivative) = value_and_grad(|x: Tensor<1>| (x.clone() * x).sum())(input);

    assert!(value.is_autodiff());
    assert!(derivative.is_autodiff());
    assert_close(&values(value), &[14.0]);
    assert_close(&values(derivative), &[2.0, 4.0, 6.0]);
}
