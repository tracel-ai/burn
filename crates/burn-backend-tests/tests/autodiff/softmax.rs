use super::*;
use burn_tensor::Tolerance;
use burn_tensor::{TensorData, activation};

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

#[test]
fn test_log_softmax_high_confidence_grad_no_collapse() {
    use burn_tensor::{DType, Element};

    let device = AutodiffDevice::new();
    let (hi, lo) = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => (4.0f32, -4.0f32),
        _ => (9.0f32, -9.0f32),
    };
    let margin = (hi - lo) as f64;
    let p_other = (-margin).exp() / (1.0 + 2.0 * (-margin).exp());
    let expected = [-(2.0 * p_other), p_other, p_other];

    let z = TestTensor::<2>::from_data(TensorData::from([[hi, lo, lo]]), &device).require_grad();
    let loss = activation::log_softmax(z.clone(), 1)
        .slice([0..1, 0..1])
        .neg();
    let grads = loss.backward();
    let grad = z
        .grad(&grads)
        .unwrap()
        .to_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();

    let rel_tol = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => 2e-2,
        _ => 1e-4,
    };
    for (i, (&actual, &exp)) in grad.iter().zip(&expected).enumerate() {
        assert!(
            ((actual as f64 - exp) / exp).abs() < rel_tol,
            "grad[{i}] mismatch: got {actual:e} (full {grad:?}), expected {exp:e}"
        );
    }
    let sum: f64 = grad.iter().map(|&v| v as f64).sum();
    assert!(
        sum.abs() < expected[1] * rel_tol,
        "gradient sum must vanish: got {sum:e} for {grad:?}"
    );
}

#[test]
fn test_softmax_high_confidence_grad_no_collapse() {
    use burn_tensor::{DType, Element};

    let device = AutodiffDevice::new();
    let (hi, lo) = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => (4.0f32, -4.0f32),
        _ => (9.0f32, -9.0f32),
    };
    let margin = (hi - lo) as f64;
    let p_max = 1.0 / (1.0 + 2.0 * (-margin).exp());
    let p_other = (-margin).exp() / (1.0 + 2.0 * (-margin).exp());
    // d(softmax(z)[0]) / dz = [p_max * (1 - p_max), -p_max * p_other, -p_max * p_other]
    let expected = [p_max * (2.0 * p_other), -p_max * p_other, -p_max * p_other];

    let z = TestTensor::<2>::from_data(TensorData::from([[hi, lo, lo]]), &device).require_grad();
    let loss = activation::softmax(z.clone(), 1).slice([0..1, 0..1]);
    let grads = loss.backward();
    let grad = z
        .grad(&grads)
        .unwrap()
        .to_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();

    let rel_tol = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => 2e-2,
        _ => 1e-4,
    };
    for (i, (&actual, &exp)) in grad.iter().zip(&expected).enumerate() {
        assert!(
            ((actual as f64 - exp) / exp).abs() < rel_tol,
            "softmax grad[{i}] mismatch: got {actual:e} (full {grad:?}), expected {exp:e}"
        );
    }
    let sum: f64 = grad.iter().map(|&v| v as f64).sum();
    assert!(
        sum.abs() < expected[0] * rel_tol,
        "softmax gradient sum must vanish: got {sum:e} for {grad:?}"
    );
}

#[test]
fn test_softmax_and_log_softmax_masked_and_tied_grad() {
    let device = AutodiffDevice::new();

    // All non-max masked to -inf: must produce exact zero gradients with no NaN.
    let z_masked = TestTensor::<2>::from_data(
        TensorData::from([[5.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY]]),
        &device,
    )
    .require_grad();
    let loss_log = activation::log_softmax(z_masked.clone(), 1)
        .slice([0..1, 0..1])
        .neg();
    let grads_log = loss_log.backward();
    let grad_log = z_masked
        .grad(&grads_log)
        .unwrap()
        .to_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();
    assert!(
        grad_log.iter().all(|&v| v == 0.0),
        "expected exact zero grad for all-masked log_softmax, got {grad_log:?}"
    );

    let z_masked_sm = TestTensor::<2>::from_data(
        TensorData::from([[5.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY]]),
        &device,
    )
    .require_grad();
    let loss_sm = activation::softmax(z_masked_sm.clone(), 1).slice([0..1, 0..1]);
    let grads_sm = loss_sm.backward();
    let grad_sm = z_masked_sm
        .grad(&grads_sm)
        .unwrap()
        .to_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();
    assert!(
        grad_sm.iter().all(|&v| v == 0.0),
        "expected exact zero grad for all-masked softmax, got {grad_sm:?}"
    );

    // Partial masking: [4.0, -4.0, -inf].
    let z_partial = TestTensor::<2>::from_data(
        TensorData::from([[4.0f32, -4.0, f32::NEG_INFINITY]]),
        &device,
    )
    .require_grad();
    let loss_partial = activation::log_softmax(z_partial.clone(), 1)
        .slice([0..1, 0..1])
        .neg();
    let grads_partial = loss_partial.backward();
    let grad_partial = z_partial
        .grad(&grads_partial)
        .unwrap()
        .to_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();
    let p1 = (-8.0f64).exp() / (1.0 + (-8.0f64).exp());
    assert!(!grad_partial.iter().any(|v| v.is_nan()));
    assert!(((grad_partial[0] as f64 - (-p1)) / (-p1)).abs() < 2e-2);
    assert!(((grad_partial[1] as f64 - p1) / p1).abs() < 2e-2);
    assert_eq!(grad_partial[2], 0.0);

    // Tied maxima: [5.0, 5.0, -5.0].
    let z_tied =
        TestTensor::<2>::from_data(TensorData::from([[5.0f32, 5.0, -5.0]]), &device).require_grad();
    let loss_tied = activation::log_softmax(z_tied.clone(), 1)
        .slice([0..1, 0..1])
        .neg();
    let grads_tied = loss_tied.backward();
    let grad_tied = z_tied
        .grad(&grads_tied)
        .unwrap()
        .to_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();
    let denom = 2.0 + (-10.0f64).exp();
    assert!((grad_tied[0] as f64 - (1.0 / denom - 1.0)).abs() < 2e-3);
    assert!((grad_tied[1] as f64 - (1.0 / denom)).abs() < 2e-3);

    // Single-element axis: gradient is 0.0.
    let z_single = TestTensor::<2>::from_data(TensorData::from([[5.0f32]]), &device).require_grad();
    let loss_single = activation::log_softmax(z_single.clone(), 1).neg();
    let grads_single = loss_single.backward();
    let grad_single = z_single
        .grad(&grads_single)
        .unwrap()
        .to_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(grad_single, alloc::vec![0.0]);
}

#[test]
fn test_log_softmax_non_last_axis_high_confidence_grad() {
    use burn_tensor::{DType, Element};

    let device = AutodiffDevice::new();
    let (hi, lo) = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => (4.0f32, -4.0f32),
        _ => (9.0f32, -9.0f32),
    };
    let margin = (hi - lo) as f64;
    let p_other = (-margin).exp() / (1.0 + 2.0 * (-margin).exp());

    // Shape [2, 3, 2], reduce along dim 1.
    let z = TestTensor::<3>::from_data(
        TensorData::from([
            [[hi, lo], [lo, hi], [lo, lo]],
            [[lo, lo], [lo, lo], [hi, hi]],
        ]),
        &device,
    )
    .require_grad();
    let loss = activation::log_softmax(z.clone(), 1)
        .slice([0..1, 0..1, 0..1])
        .neg();
    let grads = loss.backward();
    let grad = z
        .grad(&grads)
        .unwrap()
        .to_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();

    // Slice (0, :, 0) sits at indices 0, 2, 4 in flattened [2, 3, 2].
    let rel_tol = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => 2e-2,
        _ => 1e-4,
    };
    assert!(((grad[0] as f64 - (-2.0 * p_other)) / (-2.0 * p_other)).abs() < rel_tol);
    assert!(((grad[2] as f64 - p_other) / p_other).abs() < rel_tol);
    assert!(((grad[4] as f64 - p_other) / p_other).abs() < rel_tol);
    assert!((grad[0] as f64 + grad[2] as f64 + grad[4] as f64).abs() < p_other * rel_tol);
}
