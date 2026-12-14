use super::*;
use burn_tensor::{DType, TensorData};

#[test]
fn test_arange() {
    let device = Default::default();

    let tensor = TestTensorInt::<1>::arange(2..5usize, &device);
    tensor
        .into_data()
        .assert_eq(&TensorData::from([2, 3, 4]), false);

    // Test arange with negative numbers
    let tensor = TestTensorInt::<1>::arange(-10..-5, &device);
    tensor
        .into_data()
        .assert_eq(&TensorData::from([-10, -9, -8, -7, -6]), false);

    let tensor = TestTensorInt::<1>::arange(-3..0, &device);
    tensor
        .into_data()
        .assert_eq(&TensorData::from([-3, -2, -1]), false);

    // Test arange with a mix of positive and negative numbers
    let tensor = TestTensorInt::<1>::arange(-2..3, &device);
    tensor
        .clone()
        .into_data()
        .assert_eq(&TensorData::from([-2, -1, 0, 1, 2]), false);
    assert_eq!(tensor.device(), device);
}

#[test]
#[should_panic(expected = "U32 cannot represent emitted values -1..=0.")]
fn arange_rejects_negative_values_for_unsigned_dtype() {
    let device = burn_tensor::Device::default();
    TestTensorInt::<1>::arange(-1..1, (&device, DType::U32));
}

#[test]
fn should_support_arange_from_zero_unsigned() {
    let device = burn_tensor::Device::default();
    if !device.supports_dtype(DType::U32) {
        return;
    }
    TestTensorInt::<1>::arange(0..4, (&device, DType::U32))
        .into_data()
        .assert_eq(&TensorData::from([0u32, 1, 2, 3]), false);
}

#[test]
fn arange_inclusive_negative_end() {
    TestTensorInt::<1>::arange(-3..=-1, &Default::default())
        .into_data()
        .assert_eq(&TensorData::from([-3, -2, -1]), false);
}

#[test]
fn arange_inclusive_i64_max() {
    let device = burn_tensor::Device::default();
    if !device.supports_dtype(DType::I64) {
        return;
    }
    TestTensorInt::<1>::arange(i64::MAX..=i64::MAX, (&device, DType::I64))
        .into_data()
        .assert_eq(&TensorData::from([i64::MAX]), true);
}

#[test]
fn arange_exhausted_inclusive_range() {
    let mut range = 4..=4;
    range.next();
    let tensor = TestTensorInt::<1>::arange(range, &Default::default());
    assert_eq!(tensor.dims(), [0]);
}

#[test]
fn arange_uses_the_step_from_an_int_range() {
    let range = burn_tensor::IntRange::new(2..9, 3);
    TestTensorInt::<1>::arange(range, &Default::default())
        .into_data()
        .assert_eq(&TensorData::from([2, 5, 8]), false);
}

#[test]
#[should_panic(expected = "Range endpoint 18446744073709551615 does not fit in i64")]
fn arange_rejects_unrepresentable_endpoint() {
    let _ = TestTensorInt::<1>::arange(0..=u64::MAX, &Default::default());
}
