use super::*;
use burn_tensor::{DType, Element, TensorData, Tolerance, activation};

#[test]
fn test_log_softmax_d2() {
    let tensor = TestTensor::<2>::from([[1.0, 0.0], [0.0, 1.0]]);

    let output = activation::log_softmax(tensor, 1);
    let expected = TensorData::from([[-0.3132617, -1.3132617], [-1.3132617, -0.3132617]]);

    let tolerance = Tolerance::rel_abs(0.01, 0.0001);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}

#[test]
fn test_log_softmax_negative_dim() {
    let tensor = TestTensor::<2>::from([[1.0, 0.0], [0.0, 1.0]]);

    let output = activation::log_softmax(tensor, -1);
    let expected = TensorData::from([[-0.3132617, -1.3132617], [-1.3132617, -0.3132617]]);

    let tolerance = Tolerance::rel_abs(0.01, 0.0001);
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}

#[test]
fn test_log_softmax_high_confidence() {
    // The other entries sum to less than half an epsilon, but the maximum's log-probability is
    // still representable. Half precision needs a smaller margin to stay clear of underflow.
    let (logit, at_max, at_others) = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => (5.0, -9.079574e-5, -10.00009),
        _ => (9.0, -3.0459959e-8, -18.0),
    };
    let tensor = TestTensor::<2>::from([[logit, -logit, -logit], [-logit, logit, -logit]]);

    let expected = TensorData::from([
        [at_max, at_others, at_others],
        [at_others, at_max, at_others],
    ]);

    let tolerance = Tolerance::relative(1e-4).set_half_precision_relative(1e-2);
    activation::log_softmax(tensor.clone(), 1)
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);

    // The same rows along a dimension that is not the last one.
    activation::log_softmax(tensor.transpose(), 0)
        .transpose()
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}
