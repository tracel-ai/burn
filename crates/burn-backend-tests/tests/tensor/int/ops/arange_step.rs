use super::*;
use burn_tensor::{DType, Device, TensorData};

#[test]
fn test_arange_step() {
    let device = Default::default();

    // Test correct sequence of numbers when the range is 0..9 and the step is 1
    let tensor = TestTensorInt::<1>::arange_step(0..9, 1, &device);
    tensor
        .into_data()
        .assert_eq(&TensorData::from([0, 1, 2, 3, 4, 5, 6, 7, 8]), false);

    // Test correct sequence of numbers when the range is 0..3 and the step is 2
    let tensor = TestTensorInt::<1>::arange_step(0..3, 2, &device);
    tensor
        .into_data()
        .assert_eq(&TensorData::from([0, 2]), false);

    // Test correct sequence of numbers when the range is 0..2 and the step is 5
    let tensor = TestTensorInt::<1>::arange_step(0..2, 5, &device);
    tensor.into_data().assert_eq(&TensorData::from([0]), false);

    // Test correct sequence of numbers when the range includes negative numbers
    let tensor = TestTensorInt::<1>::arange_step(-3..3, 2, &device);
    tensor
        .into_data()
        .assert_eq(&TensorData::from([-3, -1, 1]), false);

    let tensor = TestTensorInt::<1>::arange_step(-5..1, 5, &device);
    tensor
        .clone()
        .into_data()
        .assert_eq(&TensorData::from([-5, 0]), false);
    assert_eq!(tensor.device(), device);
}

#[test]
fn unsigned_range_start_smaller_than_step() {
    let device = Device::default();
    if !device.supports_dtype(DType::U32) {
        return;
    }
    TestTensorInt::<1>::arange_step(1..8, 3, (&device, DType::U32))
        .into_data()
        .assert_eq(&TensorData::from([1u32, 4, 7]), true);
}

#[test]
fn signed_range_at_dtype_minimum() {
    let device = Device::default();
    let start = i64::from(i32::MIN);
    TestTensorInt::<1>::arange_step(start..start + 3, 2, (&device, DType::I32))
        .into_data()
        .assert_eq(&TensorData::from([i32::MIN, i32::MIN + 2]), true);
}

#[test]
fn arange_step_larger_than_signed_dtype_maximum() {
    let device = Device::default();
    TestTensorInt::<1>::arange_step(i64::from(i32::MIN)..2, 1usize << 31, (&device, DType::I32))
        .into_data()
        .assert_eq(&TensorData::from([i32::MIN, 0]), true);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn arange_spanning_the_i64_domain() {
    let device = Device::default();
    if !device.supports_dtype(DType::I64) {
        return;
    }
    let step = (1usize << 63) + 1;
    TestTensorInt::<1>::arange_step(i64::MIN..i64::MAX, step, (&device, DType::I64))
        .into_data()
        .assert_eq(&TensorData::from([i64::MIN, 1]), true);
}

#[test]
#[should_panic(expected = "I8 cannot represent emitted values 125..=128.")]
fn arange_step_rejects_last_emitted_value_outside_dtype() {
    let device = Device::default();
    TestTensorInt::<1>::arange_step(125..130, 3, (&device, DType::I8));
}

#[test]
#[should_panic(expected = "arange step must be non-zero")]
fn should_panic_when_step_is_zero() {
    let device = Default::default();
    // Test that arange_step panics when the step is 0
    let _tensor = TestTensorInt::<1>::arange_step(0..3, 0, &device);
}

#[test]
fn should_support_arange_step_from_zero_unsigned() {
    let device = burn_tensor::Device::default();
    if !device.supports_dtype(DType::U32) {
        return;
    }
    TestTensorInt::<1>::arange_step(0..7, 3, (&device, DType::U32))
        .into_data()
        .assert_eq(&TensorData::from([0u32, 3, 6]), false);
}

#[test]
fn arange_step_inclusive() {
    let device = Default::default();
    for end in [5usize, 6] {
        TestTensorInt::<1>::arange_step(1..=end, 2, &device)
            .into_data()
            .assert_eq(&TensorData::from([1, 3, 5]), false);
    }
}

#[test]
fn arange_step_inclusive_i64_max() {
    let device = Device::default();
    if !device.supports_dtype(DType::I64) {
        return;
    }
    let max = i64::MAX;
    TestTensorInt::<1>::arange_step(max - 2..=max, 2, (&device, DType::I64))
        .into_data()
        .assert_eq(&TensorData::from([max - 2, max]), true);
    TestTensorInt::<1>::arange_step(max - 1..=max, 2, (&device, DType::I64))
        .into_data()
        .assert_eq(&TensorData::from([max - 1]), true);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn arange_step_span_larger_than_i64_max() {
    let device = Device::default();
    if !device.supports_dtype(DType::I64) {
        return;
    }
    TestTensorInt::<1>::arange_step(i64::MIN..=-1, i64::MAX as usize, (&device, DType::I64))
        .into_data()
        .assert_eq(&TensorData::from([i64::MIN, -1]), true);
}
