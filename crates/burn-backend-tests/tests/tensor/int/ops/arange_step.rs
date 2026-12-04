use super::*;
use burn_tensor::TensorData;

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
#[should_panic]
fn should_panic_when_step_is_zero() {
    let device = Default::default();
    // Test that arange_step panics when the step is 0
    let _tensor = TestTensorInt::<1>::arange_step(0..3, 0, &device);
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
    let device = burn_tensor::Device::default();
    let dtype = burn_tensor::DType::I64;
    if !device.supports_dtype(dtype) {
        return;
    }
    let max = i64::MAX;
    TestTensorInt::<1>::arange_step(max - 2..=max, 2, (&device, dtype))
        .into_data()
        .assert_eq(&TensorData::from([max - 2, max]), true);
    TestTensorInt::<1>::arange_step(max - 1..=max, 2, (&device, dtype))
        .into_data()
        .assert_eq(&TensorData::from([max - 1]), true);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn arange_step_span_larger_than_i64_max() {
    let device = burn_tensor::Device::default();
    let dtype = burn_tensor::DType::I64;
    if !device.supports_dtype(dtype) {
        return;
    }
    TestTensorInt::<1>::arange_step(i64::MIN..=-1, i64::MAX as usize, (&device, dtype))
        .into_data()
        .assert_eq(&TensorData::from([i64::MIN, -1]), true);
}
