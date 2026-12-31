use super::*;
use burn_tensor::TensorData;

#[test]
fn test_should_mean_int() {
    let tensor = TestTensorInt::<2>::from([[2, 2, 2], [3, 4, 5]]);

    let output = tensor.mean();

    output.into_data().assert_eq(&TensorData::from([3]), false);
}

#[test]
fn test_should_mean_unsigned_int() {
    let device = burn_tensor::Device::default();

    if device.supports_dtype(burn_tensor::DType::U8) {
        let tensor =
            TestTensorInt::<1>::from_data([10u8, 20, 30], (&device, burn_tensor::DType::U8));
        tensor
            .mean()
            .into_data()
            .assert_eq(&TensorData::from([20u8]), false);
    }
    if device.supports_dtype(burn_tensor::DType::U16) {
        let tensor =
            TestTensorInt::<1>::from_data([100u16, 200, 300], (&device, burn_tensor::DType::U16));
        tensor
            .mean()
            .into_data()
            .assert_eq(&TensorData::from([200u16]), false);
    }
    if device.supports_dtype(burn_tensor::DType::U32) {
        let tensor =
            TestTensorInt::<1>::from_data([2u32, 4, 6], (&device, burn_tensor::DType::U32));
        tensor
            .mean()
            .into_data()
            .assert_eq(&TensorData::from([4u32]), false);
    }
    if device.supports_dtype(burn_tensor::DType::U64) {
        // Sum exceeds i64::MAX, covering unsigned division in u64.
        let tensor =
            TestTensorInt::<1>::from_data([1u64 << 63, 2], (&device, burn_tensor::DType::U64));
        tensor
            .mean()
            .into_data()
            .assert_eq(&TensorData::from([(1u64 << 62) + 1]), false);
    }
}

#[test]
fn test_should_mean_last_dim_int() {
    let tensor = TestTensorInt::<2>::from([[0, 1, 2], [3, 4, 5]]);

    let output = tensor.mean_dim(1);

    output
        .into_data()
        .assert_eq(&TensorData::from([[1], [4]]), false);
}

#[test]
fn test_should_sum_last_dim_int() {
    let tensor = TestTensorInt::<2>::from([[0, 1, 2], [3, 4, 5]]);

    let output = tensor.sum_dim(1);

    output
        .into_data()
        .assert_eq(&TensorData::from([[3], [12]]), false);
}

#[test]
fn test_should_sum_int() {
    let tensor = TestTensorInt::<2>::from([[0, 1, 2], [3, 4, 5]]);

    let output = tensor.sum();

    output.into_data().assert_eq(&TensorData::from([15]), false);
}

#[test]
#[ignore = "Not implemented for all backends yet"]
fn test_prod_int() {
    let tensor = TestTensorInt::<2>::from([[2, 1, 2], [3, 4, 5]]);
    let output = tensor.prod();

    output
        .into_data()
        .assert_eq(&TensorData::from([240]), false);

    let tensor_with_zero = TestTensorInt::<2>::from([[2, 0, 2], [3, 4, 5]]);
    let output = tensor_with_zero.prod();

    output.into_data().assert_eq(&TensorData::from([0]), false);
}

#[test]
#[ignore = "Not implemented for all backends yet"]
fn test_prod_dim_int() {
    let tensor = TestTensorInt::<2>::from([[2, 1, 2], [3, 4, 5]]);
    let output = tensor.prod_dim(1);
    output
        .into_data()
        .assert_eq(&TensorData::from([[4], [60]]), false);

    let tensor_with_zero = TestTensorInt::<2>::from([[2, 0, 2], [3, 4, 5]]);
    let output = tensor_with_zero.prod_dim(1);
    output
        .into_data()
        .assert_eq(&TensorData::from([[0], [60]]), false);

    // Negative Indexing.
    let tensor_with_zero = TestTensorInt::<2>::from([[2, 0, 2], [3, 4, 5]]);
    let output = tensor_with_zero.prod_dim(-1);
    output
        .into_data()
        .assert_eq(&TensorData::from([[0], [60]]), false);
}

#[test]
fn test_should_sum_empty_int() {
    let tensor = TestTensorInt::<1>::empty([0], &Default::default());

    let output = tensor.sum();

    output.into_data().assert_eq(&TensorData::from([0]), false);
}

#[test]
fn test_should_prod_empty_int() {
    let tensor = TestTensorInt::<1>::empty([0], &Default::default());

    let output = tensor.prod();

    output.into_data().assert_eq(&TensorData::from([1]), false);
}

// A float mean of nothing is `NaN`, but an integer has no such value, so this is rejected rather
// than reporting whatever a division by a zero count produces.
#[test]
#[should_panic]
fn test_mean_empty_int_should_panic() {
    let tensor = TestTensorInt::<1>::empty([0], &Default::default());

    let _ = tensor.mean().into_data();
}

#[test]
#[should_panic]
fn test_mean_dim_empty_axis_int_should_panic() {
    let tensor = TestTensorInt::<2>::empty([3, 0], &Default::default());

    let _ = tensor.mean_dim(1).into_data();
}
