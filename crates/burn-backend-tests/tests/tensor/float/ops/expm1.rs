use super::*;
use burn_tensor::{DType, TensorData, Tolerance};
use core::f32::consts::E;

#[test]
fn should_support_expm1_ops() {
    let data = TensorData::from([[-1.0, 0.0, 0.5], [1.0, 2.0, -10.0]]);
    let tensor = TestTensor::<2>::from_data(data, &Default::default());

    let output = tensor.expm1();
    let expected = TensorData::from([
        [-0.63212055, 0.0, 0.6487213],
        [E - 1.0, E * E - 1.0, -0.9999546],
    ]);

    output.into_data().assert_approx_eq::<FloatElem>(
        &expected,
        Tolerance::default().set_half_precision_relative(1e-3),
    );
}

#[test]
fn should_preserve_expm1_precision_near_zero() {
    // At ±1e-8 in f32, naive `exp(x) - 1.0` rounds `exp(x)` to 1.0 and returns 0.0.
    let device = Default::default();
    let input = TensorData::from([1e-8_f32, -1e-8, 1e-6, -1e-6]);
    let tensor = TestTensor::<1>::from_data(input, (&device, DType::F32));

    let output = tensor.expm1();
    let expected = TensorData::from([1e-8_f32, -1e-8, 1.0000005e-6, -9.999995e-7]);

    output
        .into_data()
        .assert_approx_eq::<f32>(&expected, Tolerance::relative(1e-5));
}

#[test]
fn should_support_expm1_transposed_and_sliced() {
    let tensor = TestTensor::<2>::from([[0.0, 1.0], [2.0, 3.0]]);

    let transposed = tensor.clone().transpose().expm1();
    let expected_t = TensorData::from([[0.0, E * E - 1.0], [E - 1.0, E * E * E - 1.0]]);
    transposed
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected_t, Tolerance::default());

    let sliced = tensor.slice([1..2, 0..2]).expm1();
    let expected_s = TensorData::from([[E * E - 1.0, E * E * E - 1.0]]);
    sliced
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected_s, Tolerance::default());
}
