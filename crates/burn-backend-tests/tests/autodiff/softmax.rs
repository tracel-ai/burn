use super::*;
use burn_tensor::{DType, Element, TensorData, Tolerance, activation};

#[test]
fn test_softmax_grad() {
    let data_1 = TensorData::from([[0.0, 1.0], [3.0, 4.0]]);
    let data_2 = TensorData::from([[6.0, 7.0], [9.0, 10.0]]);
    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::<2>::from_data(data_2, &device).require_grad();

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone());
    let tensor_4 = activation::softmax(tensor_3, 1).matmul(tensor_2.clone());

    let grads = tensor_4.backward();
    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    let expected = TensorData::from([[1.179665, 1.179661], [0.005462, 0.005463]]);

    grad_1
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::rel_abs(0.05, 0.5));

    let expected = TensorData::from([[0.253469, 0.286237], [0.528630, 2.931664]]);
    grad_2
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::rel_abs(0.05, 0.05));
}

#[test]
fn test_log_softmax_grad() {
    let data_1 = TensorData::from([[0.0, 1.0], [3.0, 4.0]]);
    let data_2 = TensorData::from([[6.0, 7.0], [9.0, 10.0]]);
    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::<2>::from_data(data_2, &device).require_grad();

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone());
    let tensor_4 = activation::log_softmax(tensor_3, 1).matmul(tensor_2.clone());

    let grads = tensor_4.backward();
    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    let expected = TensorData::from([[-4.3939, -4.3939], [-12.9709, -12.9709]]);
    // f16 gradients from log-softmax + matmul amplify error, so we increase the tolerance
    // to account for limited precision and large representable step sizes in this range.
    let tolerance = Tolerance::permissive().set_half_precision_relative(6e-2);

    grad_1
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);

    let expected = TensorData::from([[30.5984, -47.2267], [55.9631, -56.5914]]);
    grad_2
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}

#[test]
fn test_quiet_softmax_grad() {
    let data = TensorData::from([
        [f32::NEG_INFINITY, f32::NEG_INFINITY],
        [f32::NEG_INFINITY, 0.0],
    ]);
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<2>::from_data(data, &device).require_grad();

    let output = activation::quiet_softmax(tensor.clone(), 1);
    let grads = output.sum().backward();
    let grad = tensor.grad(&grads).unwrap();

    assert!(!grad.clone().contains_nan().into_scalar::<bool>());
    let expected = TensorData::from([[0.0, 0.0], [0.0, 0.25]]);
    grad.to_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

/// Gradient of `-(log_softmax(logits, dim) * weights).sum()`.
fn weighted_nll_grad(logits: TensorData, weights: TensorData, dim: usize) -> TensorData {
    let device = AutodiffDevice::new();
    let logits = TestTensor::<2>::from_data(logits, &device).require_grad();
    let weights = TestTensor::<2>::from_data(weights, &device);

    let log_probs = activation::log_softmax(logits.clone(), dim);
    let loss = (log_probs * weights).sum().neg();

    logits.grad(&loss.backward()).unwrap().into_data()
}

#[test]
fn test_log_softmax_grad_high_confidence() {
    // Half precision needs a smaller margin to stay clear of underflow.
    let (logit, prob) = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => (5.0, 4.539581e-5),
        _ => (9.0, 1.5229979e-8),
    };
    let tolerance = Tolerance::relative(1e-4).set_half_precision_relative(1e-2);

    // The `-inf` logit is a masked class: it must get a zero gradient, not a NaN.
    let logits = [logit, -logit, f32::NEG_INFINITY, -logit];
    let weights = [1.0, 0.0, 0.0, 0.0];
    let expected = [-2.0 * prob, prob, 0.0, prob];

    weighted_nll_grad(TensorData::from([logits]), TensorData::from([weights]), 1)
        .assert_approx_eq::<FloatElem>(&TensorData::from([expected]), tolerance);

    weighted_nll_grad(
        TensorData::from(logits.map(|x| [x])),
        TensorData::from(weights.map(|x| [x])),
        0,
    )
    .assert_approx_eq::<FloatElem>(&TensorData::from(expected.map(|x| [x])), tolerance);
}

#[test]
fn test_log_softmax_grad_high_confidence_soft_target() {
    // The probabilities and weights of the other classes are too small for half precision.
    if !matches!(FloatElem::dtype(), DType::F32 | DType::F64) {
        return;
    }
    // The maximum's gradient combines the small weights of the other classes with `1 - p`, both
    // of which are lost next to its own weight of 1.
    let weight = 2f32.powi(-16);
    let grad = weighted_nll_grad(
        TensorData::from([[9.0, -9.0, -9.0]]),
        TensorData::from([[1.0, weight, weight]]),
        1,
    );
    let expected = TensorData::from([[3.0487117e-5, -1.5243559e-5, -1.5243559e-5]]);
    grad.assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(1e-4));
}

#[test]
fn test_log_softmax_grad_tied_max() {
    // Protects against handling only one of several tied maxima.
    let logits = TensorData::from([[5.0, 5.0, -3.0]]);
    let tolerance = Tolerance::relative(1e-4).set_half_precision_relative(1e-2);

    let grad = weighted_nll_grad(logits.clone(), TensorData::from([[1.0, 0.0, 0.0]]), 1);
    let expected = TensorData::from([[-0.50008385, 0.49991615, 1.6770318e-4]]);
    grad.assert_approx_eq::<FloatElem>(&expected, tolerance);

    let grad = weighted_nll_grad(logits, TensorData::from([[0.0, 0.0, 1.0]]), 1);
    let expected = TensorData::from([[0.49991615, 0.49991615, -0.9998323]]);
    grad.assert_approx_eq::<FloatElem>(&expected, tolerance);
}

#[test]
fn test_log_softmax_grad_wide_near_uniform() {
    // The sum of the exponentials overflows f16.
    if !matches!(FloatElem::dtype(), DType::F32) {
        return;
    }
    // Protects against recovering the maximum's gradient, which is its probability here, by
    // cancelling the gradients of the other classes. That can flip its sign.
    let mut logits = alloc::vec![0.0f32; 100_000];
    logits[0] = 0.01;
    let mut weights = alloc::vec![0.0f32; 100_000];
    weights[1] = 1.0;

    let grad = weighted_nll_grad(
        TensorData::new(logits, [1, 100_000]),
        TensorData::new(weights, [1, 100_000]),
        1,
    );
    let grad = grad.iter::<f32>().take(2).collect::<alloc::vec::Vec<_>>();

    TensorData::new(grad, [2]).assert_approx_eq::<FloatElem>(
        &TensorData::from([1.0100501e-5, -0.99999]),
        Tolerance::relative(1e-3),
    );
}

#[test]
fn test_log_softmax_grad_large_weight_on_wide_row() {
    // Protects against multiplying the gradient by the sum of the other exponentials, about 1507
    // here, before normalizing it. The product overflows f16.
    let device = AutodiffDevice::new();
    let mut logits = alloc::vec![0.0f32; 4097];
    logits[0] = 1.0;
    let mut weights = alloc::vec![0.0f32; 4097];
    weights[0] = 64.0;
    let mut expected = alloc::vec![0.015614637f32; 4097];
    expected[0] = -63.957555;
    let expected = TensorData::new(expected, [1, 4097]);

    for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
        if !device.supports_dtype(dtype) {
            continue;
        }
        let data = TensorData::new(logits.clone(), [1, 4097]);
        let logits = TestTensor::<2>::from_data(data, (&device, dtype)).require_grad();
        let data = TensorData::new(weights.clone(), [1, 4097]);
        let weights = TestTensor::<2>::from_data(data, (&device, dtype));

        let loss = (activation::log_softmax(logits.clone(), 1) * weights)
            .sum()
            .neg();
        let grad = logits.grad(&loss.backward()).unwrap();

        let tolerance = match dtype {
            DType::F16 | DType::BF16 => 1e-2,
            _ => 1e-4,
        };
        grad.into_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::relative(tolerance));
    }
}
