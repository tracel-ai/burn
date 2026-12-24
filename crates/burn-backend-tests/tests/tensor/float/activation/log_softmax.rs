use super::*;
use burn_tensor::Tolerance;
use burn_tensor::{TensorData, activation};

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
fn test_log_softmax_high_confidence_no_collapse() {
    use burn_tensor::{DType, Element};

    let (hi, lo) = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => (4.0f32, -4.0f32),
        _ => (9.0f32, -9.0f32),
    };
    let margin = (hi - lo) as f64;
    let expected_top = -(2.0 * (-margin).exp()).ln_1p();
    let expected_other = -margin + expected_top;

    let tensor = TestTensor::<2>::from([[hi, lo, lo]]);
    let output = activation::log_softmax(tensor, 1)
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();

    let rel_tol = match FloatElem::dtype() {
        DType::F16 | DType::BF16 => 2e-2,
        _ => 1e-4,
    };
    assert!(
        output[0] < 0.0 && ((output[0] as f64 - expected_top) / expected_top).abs() < rel_tol,
        "log_softmax[0] collapsed: got {:?}, expected {:.6e}",
        output,
        expected_top
    );
    assert!((output[1] as f64 - expected_other).abs() < 1e-2);
    assert!((output[2] as f64 - expected_other).abs() < 1e-2);
}

#[test]
fn test_log_softmax_ties_masked_and_axes() {
    // Tied maxima: exclude exactly one argmax.
    let tied = activation::log_softmax(TestTensor::<2>::from([[5.0, 5.0, -5.0]]), 1);
    let expected_tie = -(2.0 + (-10.0f64).exp()).ln() as f32;
    let expected_tail = -10.0 + expected_tie;
    tied.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([[expected_tie, expected_tie, expected_tail]]),
        Tolerance::default().set_half_precision_absolute(2e-2),
    );

    // All-equal logits.
    let equal = activation::log_softmax(TestTensor::<2>::from([[5.0, 5.0, 5.0]]), 1);
    let neg_ln3 = -(3.0f32.ln());
    equal.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([[neg_ln3, neg_ln3, neg_ln3]]),
        Tolerance::default().set_half_precision_absolute(2e-2),
    );

    // Masked logits: all non-max entries -inf.
    let masked = activation::log_softmax(
        TestTensor::<2>::from([[5.0, f32::NEG_INFINITY, f32::NEG_INFINITY]]),
        1,
    )
    .into_data()
    .convert::<f32>()
    .try_to_vec::<f32>()
    .unwrap();
    assert_eq!(masked[0], 0.0);
    assert!(masked[1].is_infinite() && masked[1].is_sign_negative());
    assert!(masked[2].is_infinite() && masked[2].is_sign_negative());

    // All -inf -> NaN.
    let all_masked = activation::log_softmax(
        TestTensor::<2>::from([[f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]]),
        1,
    )
    .into_data()
    .convert::<f32>()
    .try_to_vec::<f32>()
    .unwrap();
    assert!(all_masked.iter().all(|v| v.is_nan()));

    // +inf anywhere in a row -> NaN (matches +inf - +inf = NaN).
    for row in [
        [f32::INFINITY, 1.0],
        [1.0, f32::INFINITY],
        [f32::INFINITY, f32::INFINITY],
    ] {
        let out = activation::log_softmax(TestTensor::<2>::from([row]), 1)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            out.iter().all(|v| v.is_nan()),
            "log_softmax({row:?}) = {out:?}"
        );
    }

    // Single-element axis.
    let single = activation::log_softmax(TestTensor::<2>::from([[5.0], [-3.0]]), 1);
    single
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[0.0], [0.0]]), Tolerance::default());

    // Non-last axis (3D, dim = 0 and dim = 1).
    let tensor_3d = TestTensor::<3>::from([[[4.0, -4.0], [-4.0, 4.0]], [[-4.0, 4.0], [4.0, -4.0]]]);
    let out_d0 = activation::log_softmax(tensor_3d.clone(), 0);
    let expected_top = -((-8.0f64).exp()).ln_1p() as f32;
    let expected_lo = -8.0 + expected_top;
    out_d0.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([
            [[expected_top, expected_lo], [expected_lo, expected_top]],
            [[expected_lo, expected_top], [expected_top, expected_lo]],
        ]),
        Tolerance::default().set_half_precision_absolute(2e-2),
    );
}
