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
fn should_support_hypot_infinite_inputs() {
    // hypot(±inf, y) is +inf for every y, including NaN, as in C99 and Rust.
    let data_a = TensorData::from([
        3.0,
        f32::INFINITY,
        f32::INFINITY,
        3.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]);
    let data_b = TensorData::from([
        f32::INFINITY,
        3.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::NEG_INFINITY,
    ]);
    let tensor_a = TestTensor::<1>::from_data(data_a, &Default::default());
    let tensor_b = TestTensor::<1>::from_data(data_b, &Default::default());

    let result = tensor_a.hypot(tensor_b);
    // A NaN operand only wins over the infinities when no operand is infinite.
    let expected = TensorData::from([f32::INFINITY; 6]);

    result
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_propagate_nan_in_hypot() {
    // NaN stays NaN when the other operand is finite.
    let tensor_a =
        TestTensor::<1>::from_data(TensorData::from([f32::NAN, 3.0]), &Default::default());
    let tensor_b =
        TestTensor::<1>::from_data(TensorData::from([3.0, f32::NAN]), &Default::default());

    let result = tensor_a.hypot(tensor_b);
    let expected = TensorData::from([f32::NAN, f32::NAN]);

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
