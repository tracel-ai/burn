use super::*;
use burn_tensor::TensorData;

#[test]
fn test_argmax_2d_dim0_int() {
    let tensor = TestTensorInt::<2>::from([[10, 11, 2], [3, 4, 5]]);

    let output = tensor.argmax(0);

    output
        .into_data()
        .assert_eq(&TensorData::from([[0, 0, 1]]), false);
}

#[test]
fn test_argmin_2d_dim0_int() {
    let tensor = TestTensorInt::<2>::from([[10, 11, 2], [30, 4, 5]]);

    let output = tensor.argmin(0);

    output
        .into_data()
        .assert_eq(&TensorData::from([[0, 1, 0]]), false);
}

#[test]
fn integer_reductions_use_the_configured_index_dtype() {
    let device = burn_tensor::Device::default();
    let index_dtype = device.settings().int_dtype;
    if !device.supports_dtype(burn_tensor::DType::I8) || !index_dtype.can_index_axis(130) {
        return;
    }

    let mut data = [0i8; 130];
    data[128] = 4;
    data[129] = -3;
    let input = TestTensorInt::<1>::from_data(data, (&device, burn_tensor::DType::I8));
    let max_index = TensorData::from([128i32]).convert_dtype(index_dtype.into());
    let min_index = TensorData::from([129i32]).convert_dtype(index_dtype.into());

    // Negation can fuse with the reduction and makes the minimum the winning index.
    input
        .clone()
        .neg()
        .argmax(0)
        .into_data()
        .assert_eq(&min_index, true);
    input
        .clone()
        .argmin(0)
        .into_data()
        .assert_eq(&min_index, true);
    input
        .clone()
        .argtopk(1, 0)
        .into_data()
        .assert_eq(&max_index, true);

    let (max, index) = input.clone().max_dim_with_indices(0);
    max.into_data().assert_eq(&TensorData::from([4i8]), true);
    index.into_data().assert_eq(&max_index, true);

    let (min, index) = input.clone().min_dim_with_indices(0);
    min.into_data().assert_eq(&TensorData::from([-3i8]), true);
    index.into_data().assert_eq(&min_index, true);

    let (top, index) = input.topk_with_indices(1, 0);
    top.into_data().assert_eq(&TensorData::from([4i8]), true);
    index.into_data().assert_eq(&max_index, true);
}
