use super::*;
use burn_tensor::{DType, TensorData};

#[test]
fn should_support_neg_ops_int() {
    let tensor = TestTensorInt::<2>::from([[0, -1, 2], [3, -4, 5]]);

    let output = tensor.neg();

    output
        .into_data()
        .assert_eq(&TensorData::from([[0, 1, -2], [-3, 4, -5]]), false);
}

#[test]
fn should_wrap_neg_ops_unsigned_int() {
    let device = burn_tensor::Device::default();
    let cases = [
        (DType::U8, TensorData::from([0u8, u8::MAX, u8::MAX - 1])),
        (DType::U16, TensorData::from([0u16, u16::MAX, u16::MAX - 1])),
        (DType::U32, TensorData::from([0u32, u32::MAX, u32::MAX - 1])),
        (DType::U64, TensorData::from([0u64, u64::MAX, u64::MAX - 1])),
    ];

    for (dtype, expected) in cases {
        if !device.supports_dtype(dtype) {
            continue;
        }
        let tensor = TestTensorInt::<1>::from_data([0, 1, 2], (&device, dtype));

        tensor.neg().into_data().assert_eq(&expected, true);
    }
}
