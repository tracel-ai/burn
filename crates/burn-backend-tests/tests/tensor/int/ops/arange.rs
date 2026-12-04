use super::*;
use burn_tensor::TensorData;

#[test]
fn test_arange() {
    let device = Default::default();

    let tensor = TestTensorInt::<1>::arange(2..5usize, &device);
    tensor
        .into_data()
        .assert_eq(&TensorData::from([2, 3, 4]), false);

    // Test arange with negative numbers
    let tensor = TestTensorInt::<1>::arange(-10i64..-5, &device);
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
fn arange_inclusive_negative_end() {
    TestTensorInt::<1>::arange(-3..=-1, &Default::default())
        .into_data()
        .assert_eq(&TensorData::from([-3, -2, -1]), false);
}

#[test]
fn arange_exhausted_inclusive_range() {
    let mut range = 4..=4;
    range.next();
    let tensor = TestTensorInt::<1>::arange(range, &Default::default());
    assert_eq!(tensor.dims(), [0]);
}

#[test]
#[should_panic(expected = "Range endpoint 18446744073709551615 does not fit in i64")]
fn arange_rejects_unrepresentable_endpoint() {
    let _ = TestTensorInt::<1>::arange(0..=u64::MAX, &Default::default());
}
