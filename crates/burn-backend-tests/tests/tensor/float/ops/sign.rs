use super::*;
use burn_tensor::TensorData;

#[test]
fn should_support_sign_ops_float() {
    // Both float widths, since an implementation may build +-1 from each
    // width's own sign and exponent bits.
    let device = burn_tensor::Device::default();
    for dtype in [burn_tensor::DType::F32, burn_tensor::DType::F64] {
        if !device.supports_dtype(dtype) {
            continue;
        }

        let tensor = TestTensor::<2>::from([
            [-0.2, -1.0, 2.0, f32::INFINITY],
            [3.0, 0.0, -5.0, f32::NEG_INFINITY],
        ])
        .cast(dtype);

        let output = tensor.sign().into_data().convert::<f32>();
        let expected = TensorData::from([[-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, -1.0, -1.0]]);

        output.assert_eq(&expected, false);
    }
}

#[test]
fn should_preserve_sign_of_f32_subnormals() {
    let device = burn_tensor::Device::default();
    let input = TestTensor::<1>::from_data(
        [1.0e-38_f32, -1.0e-38, f32::from_bits(1), -f32::from_bits(1)],
        (&device, burn_tensor::DType::F32),
    );

    // A following operation also exercises sign inside an elementwise fusion.
    let output = input.sign().mul_scalar(2.0);
    output
        .into_data()
        .assert_eq(&TensorData::from([2.0_f32, -2.0, 2.0, -2.0]), true);
}

#[test]
fn should_support_sign_ops_float_negative_zero() {
    // Both signed zeros must map to zero. This guards against implementations
    // that use `copysign(1.0, x)` without handling zero, returning -1.0 for -0.0.
    let tensor = TestTensor::<2>::from([[-0.0, 0.0]]);

    let output = tensor.sign().into_data().convert::<f32>();
    let output = output.as_slice::<f32>().unwrap();

    // The contract does not specify the output zero's sign bit, so ordinary
    // float equality accepts either signed zero while still rejecting +/-1.0.
    assert_eq!(output[0], 0.0);
    assert_eq!(output[1], 0.0);
}

#[test]
fn should_support_sign_ops_float_nan() {
    // `sign(NaN)` must be `0` on every backend. Covers both NaN sign bits, since a
    // sign-bit-keyed implementation can pass on one and fail on the other.
    let tensor = TestTensor::<1>::from([f32::NAN, -f32::NAN]);

    let output = tensor.sign().into_data().convert::<f32>();
    let output = output.as_slice::<f32>().unwrap();

    assert_eq!(output[0], 0.0);
    assert_eq!(output[1], 0.0);
}
