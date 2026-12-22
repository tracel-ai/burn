use super::*;
use burn_tensor::Tolerance;
use burn_tensor::{TensorData, activation};

#[test]
fn test_softmax_d2() {
    let tensor = TestTensor::<2>::from([[1.0, 7.0], [13.0, -3.0]]);

    let output = activation::softmax(tensor, 1);
    let expected = TensorData::from([[2.472623e-03, 9.975274e-01], [1.0, 1.125352e-07]]);

    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn test_softmax_negative_dim() {
    let tensor = TestTensor::<2>::from([[1.0, 7.0], [13.0, -3.0]]);

    let output = activation::softmax(tensor, -1);
    let expected = TensorData::from([[2.472623e-03, 9.975274e-01], [1.0, 1.125352e-07]]);

    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn test_softmax_d1() {
    let tensor = TestTensor::<1>::from([1.0, 2.0, 3.0]);

    let output = activation::softmax(tensor, 0);

    output.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([0.09003, 0.24473, 0.66524]),
        Tolerance::default().set_half_precision_absolute(2e-3),
    );
}

#[test]
fn test_softmax_d2_varied() {
    let tensor = TestTensor::<2>::from([[-1.0, 0.0, 1.0, 2.0], [0.5, 0.5, 0.5, 0.5]]);

    let output = activation::softmax(tensor, 1);

    output.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([
            [0.03205860, 0.08714432, 0.23688284, 0.64391422],
            [0.25, 0.25, 0.25, 0.25],
        ]),
        Tolerance::default().set_half_precision_absolute(2e-3),
    );
}

#[test]
fn test_softmax_d3_last_axis() {
    let tensor = TestTensor::<3>::from([
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
    ]);

    let output = activation::softmax(tensor, 2);

    output.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([
            [
                [0.09003057, 0.24472848, 0.66524094],
                [0.09003057, 0.24472848, 0.66524094],
            ],
            [
                [0.21194156, 0.21194156, 0.57611688],
                [0.33333334, 0.33333334, 0.33333334],
            ],
        ]),
        Tolerance::default().set_half_precision_absolute(2e-3),
    );
}

#[test]
fn test_softmax_non_contiguous_input() {
    // Softmax on a transposed (non-contiguous) input. The [3, 4] tensor is
    // transposed to [4, 3] before softmax over the last axis, exercising
    // stride-aware handling of the op in every backend.
    //
    // Every transposed row has the pattern [a, a+4, a+8] (columns of the
    // original tensor); softmax is shift-invariant, so every row shares
    // the same result.
    let t = TestTensor::<2>::from([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
    ]);
    let t_transposed = t.transpose();

    let output = activation::softmax(t_transposed, 1);

    let row = [3.2932044e-4, 1.7980287e-2, 0.98169035];
    let expected = TensorData::from([row, row, row, row]);
    output.into_data().assert_approx_eq::<FloatElem>(
        &expected,
        Tolerance::default().set_half_precision_absolute(2e-3),
    );
}

#[test]
fn test_softmax_non_last_axis_d3() {
    let tensor = TestTensor::<3>::from([
        [[1.0, -2.0, 0.5], [3.0, 0.0, -1.0]],
        [[0.1, 2.5, -0.3], [1.2, -0.7, 2.1]],
    ]);

    let output = activation::softmax(tensor.clone(), 1);

    // Reference: softmax along middle axis computed via exp / sum pattern.
    let exp = tensor.exp();
    let sum = exp.clone().sum_dim(1);
    let expected = exp / sum;

    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected.into_data(), Tolerance::default());
}

#[test]
fn test_softmax_non_last_axis_d4_dim0() {
    let tensor = TestTensor::<4>::from([
        [[[1.0, -0.5], [0.3, 2.1]], [[-1.2, 0.0], [0.8, 1.5]]],
        [[[0.4, -1.1], [2.0, 0.2]], [[-0.3, 0.9], [1.1, -0.7]]],
    ]);

    let output = activation::softmax(tensor.clone(), 0);

    let exp = tensor.exp();
    let sum = exp.clone().sum_dim(0);
    let expected = exp / sum;

    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected.into_data(), Tolerance::default());
}

#[test]
fn test_softmax_ties_masked_and_single_element() {
    // Tied maxima: both equal maxima receive equal mass.
    let tied = activation::softmax(TestTensor::<2>::from([[5.0, 5.0, -5.0]]), 1);
    let denom = 2.0 + (-10.0f64).exp();
    let p_max = (1.0 / denom) as f32;
    let p_lo = ((-10.0f64).exp() / denom) as f32;
    tied.into_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([[p_max, p_max, p_lo]]),
        Tolerance::default().set_half_precision_absolute(2e-3),
    );

    // Masked non-max entries (-inf).
    let masked = activation::softmax(
        TestTensor::<2>::from([[5.0, f32::NEG_INFINITY, f32::NEG_INFINITY]]),
        1,
    );
    masked
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[1.0, 0.0, 0.0]]), Tolerance::default());

    // All -inf -> NaN.
    let all_masked = activation::softmax(
        TestTensor::<2>::from([[f32::NEG_INFINITY, f32::NEG_INFINITY]]),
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
        let out = activation::softmax(TestTensor::<2>::from([row]), 1)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(out.iter().all(|v| v.is_nan()), "softmax({row:?}) = {out:?}");
    }

    // Single-element axis -> 1.0.
    let single = activation::softmax(TestTensor::<2>::from([[7.0], [-2.0]]), 1);
    single
        .into_data()
        .assert_approx_eq::<FloatElem>(&TensorData::from([[1.0], [1.0]]), Tolerance::default());
}

#[test]
fn test_softmax_accumulated_small_probabilities() {
    use burn_tensor::{DType, Element};

    if matches!(FloatElem::dtype(), DType::F16 | DType::BF16) {
        return;
    }

    let n_others = 100_000usize;
    let mut data = alloc::vec![-9.0f32; n_others + 1];
    data[0] = 9.0;
    let tensor = TestTensor::<2>::from_data(
        TensorData::new(data, [1, n_others + 1]),
        &Default::default(),
    );
    let out = activation::softmax(tensor, 1)
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();
    let exact_p0 = (1.0f64 / (1.0 + (n_others as f64) * (-18.0f64).exp())) as f32;
    assert!(
        (out[0] - exact_p0).abs() < 1e-5,
        "softmax[0] absorbed tail mass: got {}, expected {}",
        out[0],
        exact_p0
    );
}
