use super::*;
use burn_tensor::{TensorData, Tolerance};

#[test]
#[should_panic(expected = "The provided tensors have incompatible shapes.")]
fn should_panic_hypot_incompatible_shapes() {
    let device = Default::default();
    // Same rank, but [2, 2] vs [2, 3]: dimension 1 cannot broadcast.
    let lhs = TestTensor::<2>::from_data(TensorData::from([[3.0, 4.0], [5.0, 12.0]]), &device);
    let rhs = TestTensor::<2>::from_data(
        TensorData::from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        &device,
    );

    let output = lhs.hypot(rhs);
    output.into_data();
}

#[test]
fn should_support_hypot_basic() {
    let data_a = TensorData::from([[3.0, 4.0], [5.0, 12.0]]);
    let data_b = TensorData::from([[4.0, 3.0], [12.0, 5.0]]);
    let tensor_a = TestTensor::<2>::from_data(data_a, &Default::default());
    let tensor_b = TestTensor::<2>::from_data(data_b, &Default::default());

    let result = tensor_a.hypot(tensor_b);
    let expected = TensorData::from([[5.0, 5.0], [13.0, 13.0]]);

    result
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_support_hypot_infinite() {
    let device = Default::default();
    let inf = f64::INFINITY;
    let neg_inf = f64::NEG_INFINITY;

    let lhs = TestTensor::<2>::from_data(TensorData::from([[inf, 3.0], [neg_inf, 3.0]]), &device);
    let rhs = TestTensor::<2>::from_data(TensorData::from([[inf, inf], [3.0, neg_inf]]), &device);

    let result = lhs.hypot(rhs);
    let expected = TensorData::from([[inf, inf], [inf, inf]]);

    result
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_support_hypot_broadcast() {
    let data_a = TensorData::from([[3.0, 4.0, 5.0]]);
    let data_b = TensorData::from([[4.0], [3.0]]);
    let tensor_a = TestTensor::<2>::from_data(data_a, &Default::default());
    let tensor_b = TestTensor::<2>::from_data(data_b, &Default::default());

    let result = tensor_a.hypot(tensor_b);
    let expected = TensorData::from([[5.0, 5.656854, 6.404], [4.2426405, 5.0, 5.831]]);

    result
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_support_hypot_zero() {
    let data_a = TensorData::from([[0.0, 3.0], [0.0, 0.0]]);
    let data_b = TensorData::from([[4.0, 0.0], [0.0, 5.0]]);
    let tensor_a = TestTensor::<2>::from_data(data_a, &Default::default());
    let tensor_b = TestTensor::<2>::from_data(data_b, &Default::default());

    let result = tensor_a.hypot(tensor_b);
    let expected = TensorData::from([[4.0, 3.0], [0.0, 5.0]]);

    result
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}
