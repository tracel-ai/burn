use super::*;
use burn_tensor::Tolerance;
use burn_tensor::{DType, FloatDType, IntDType, TensorData};

#[test]
fn cast_float_to_bool() {
    let tensor1 = TestTensor::<2>::from([[0.0, 43.0, 0.0], [2.0, -4.2, 31.33]]);
    let data_actual = tensor1.bool().into_data();
    let data_expected = TensorData::from([[false, true, false], [true, true, true]]);
    data_actual.assert_eq(&data_expected, false);
}

#[test]
fn cast_float_to_int() {
    let tensor = TestTensor::<2>::from([[1.0, 2.0, 3.0], [4.4, 5.5, 6.6]]).int();
    let expected = TensorData::from([[1, 2, 3], [4, 5, 6]]);

    tensor.into_data().assert_eq(&expected, false);
}

#[test]
fn cast_float_to_int_saturates_finite_out_of_range() {
    // `i32::MAX as f32` rounds up to 2^31. Rust's float->int `as` saturates, so
    // the documented `.int()` policy must return i32::MAX for every input >= 2^31.
    let above_max = i32::MAX as f32;
    let just_below_max = above_max - 128.0; // largest f32 strictly below 2^31
    let below_min = (i32::MIN as f32) * 2.0;
    let tensor = TestTensor::<1>::from([
        above_max,
        just_below_max,
        below_min,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ]);
    let expected = TensorData::from([
        i32::MAX,
        just_below_max as i32,
        i32::MIN,
        i32::MAX,
        i32::MIN,
        0,
    ]);

    tensor.int().into_data().assert_eq(&expected, false);
}

#[test]
fn cast_f16_to_int_saturates_infinities() {
    // Narrow float input with a bound its type cannot reach: the bound becomes
    // infinity, so `±inf` must still be caught by the explicit saturation path.
    // `from_data` follows the creation options' dtype, so pass F16 explicitly
    // (without it, the tensor is the device's default float dtype, usually F32).
    let device = burn_tensor::Device::default();
    if !device.supports_dtype(DType::F16) {
        return;
    }
    let tensor = TestTensor::<1>::from_data(
        [f32::NEG_INFINITY, f32::INFINITY, f32::NAN],
        (&device, DType::F16),
    );
    assert_eq!(tensor.dtype(), DType::F16);
    let expected = TensorData::from([i32::MIN, i32::MAX, 0]);

    tensor.int().into_data().assert_eq(&expected, false);
}

#[test]
fn cast_float_to_int_saturates_signed_and_unsigned_dtypes() {
    let tensor = TestTensor::<1>::from([-300.0, -1.0, 200.0, 65_000.0]);

    let signed = tensor.clone().cast(IntDType::I8);
    let expected_signed = TensorData::from([i8::MIN, -1, i8::MAX, i8::MAX]);
    signed.into_data().assert_eq(&expected_signed, false);

    let unsigned = tensor.cast(IntDType::U8);
    let expected_unsigned = TensorData::from([0u8, 0, 200, u8::MAX]);
    unsigned.into_data().assert_eq(&expected_unsigned, false);
}

#[test]
fn cast_int_to_float_tensor() {
    let tensor = TestTensorInt::<2>::from([[1, 2, 3], [4, 5, 6]]).float();

    let expected = TensorData::from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);

    tensor.into_data().assert_eq(&expected, false);
}

#[test]
fn cast_bool_to_float_tensor() {
    let tensor = TestTensorBool::<2>::from([[true, false, true], [false, false, true]]).float();

    let expected = TensorData::from([[1., 0., 1.], [0., 0., 1.]]);

    tensor.into_data().assert_eq(&expected, false);
}

#[test]
fn cast_float_precision() {
    let data = TensorData::from([[1.0, 2.0, 3.0], [4.4, 5.5, 6.6]]);
    let tensor = TestTensor::<2>::from(data.clone());

    let output = tensor.cast(DType::F32);

    assert_eq!(output.dtype(), DType::F32);
    // Use precision 2 for parameterized tests in f16 and bf16
    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&data, Tolerance::default());
}

#[test]
fn cast_between_f32_and_flex32() {
    let device = burn_tensor::Device::default();
    if !device.supports_dtype(DType::Flex32) {
        return;
    }

    for (source, target) in [(DType::F32, DType::Flex32), (DType::Flex32, DType::F32)] {
        let input = TestTensor::<2>::from_data([[1.0001f32, -2.], [3., 4.]], (&device, source));
        let output = input.transpose().cast(target);

        assert_eq!(output.dtype(), target);
        let expected = TensorData::from([[1.0001f32, 3.], [-2., 4.]]).convert_dtype(target);
        output.into_data().assert_eq(&expected, true);
    }
}

#[test]
fn cast_float_to_int_with_dtype() {
    let tensor = TestTensor::<2>::from([[1.0, 2.0, 3.0], [4.4, 5.5, 6.6]]);

    let output = tensor.cast(IntDType::I32);

    assert_eq!(output.dtype(), DType::I32);
    let expected = TensorData::from([[1i32, 2, 3], [4, 5, 6]]);
    output.into_data().assert_eq(&expected, false);
}

#[test]
fn cast_float_within_kind_with_float_dtype() {
    let tensor = TestTensor::<1>::from([1.0, 2.5, 3.7]);

    let output = tensor.cast(FloatDType::F32);

    assert_eq!(output.dtype(), DType::F32);
}

#[test]
fn cast_float_same_dtype_is_noop() {
    let data = TensorData::from([1.0, 2.0, 3.0]);
    let tensor = TestTensor::<1>::from(data.clone());
    let original_dtype = tensor.dtype();
    let float_dtype: FloatDType = original_dtype.into();

    let output = tensor.cast(float_dtype);

    assert_eq!(output.dtype(), original_dtype);
    output.into_data().assert_eq(&data, false);
}

#[test]
#[should_panic]
fn cast_float_with_int_dtype_panics() {
    let tensor = TestTensor::<1>::from([1.0, 2.0]);
    let _ = tensor.cast(DType::I32);
}

#[cfg(feature = "quantization")]
#[test]
fn cast_quantized_to_explicit_float_dtype() {
    use burn_tensor::quantization::{BlockScale, QuantScheme, QuantValue, ScaleDtype};
    let device = Default::default();
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
    let input = TestTensor::<1>::from_data(
        TensorData::from([1e-10_f32, -1e-10, 0.0, 1e-10]),
        (&device, DType::F32),
    );
    let output = input.quantize_dynamic(&scheme).cast(FloatDType::F32);
    assert_eq!(output.dtype(), DType::F32);
    output.into_data().assert_approx_eq::<f32>(
        &TensorData::from([1e-10_f32, -1e-10, 0.0, 1e-10]),
        Tolerance::absolute(1e-12),
    );
}
