use super::*;
use burn_tensor::TensorData;

#[test]
fn test_sort_1d_int() {
    // Skip with u8
    if (IntElem::MAX as u32) < 1000u32 {
        return;
    }

    let tensor = TestTensorInt::<1>::from([1, 4, 7, 2, 5, 6, 3, 0, 9, 8, 2, 8, -10, 42, 1000]);

    // Sort along dim=0
    let values = tensor.sort(0);
    let values_expected = TensorData::from([-10, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 8, 9, 42, 1000]);

    values.into_data().assert_eq(&values_expected, false);
}

#[test]
fn test_argsort_1d_int() {
    // Skip with u8
    if (IntElem::MAX as u32) < 1000u32 {
        return;
    }

    let tensor = TestTensorInt::<1>::from([1, 4, 7, 2, 5, 6, 3, 0, 9, 8, -10, 42, 1000]);

    // Sort along dim=0
    let indices = tensor.argsort(0);
    let indices_expected = TensorData::from([10, 7, 0, 3, 6, 1, 4, 5, 2, 9, 8, 11, 12]);

    indices.into_data().assert_eq(&indices_expected, false);
}

#[test]
fn narrow_input_can_use_indices_beyond_its_range() {
    let device = burn_tensor::Device::default();
    let dtype = burn_tensor::DType::I8;
    if !device.supports_dtype(dtype) {
        return;
    }

    let values: Vec<i8> = (i8::MIN..=0).rev().collect();
    let tensor = TestTensorInt::<1>::from_data(TensorData::new(values, [129]), (&device, dtype));
    let expected_indices = TensorData::new((0..129_i64).rev().collect::<Vec<_>>(), [129]);
    tensor
        .clone()
        .argsort(0)
        .into_data()
        .assert_eq(&expected_indices, false);

    let (sorted, indices) = tensor.sort_with_indices(0);
    assert_eq!(sorted.dtype(), dtype);
    let expected_values = TensorData::new((i8::MIN..=0).collect::<Vec<_>>(), [129]);
    sorted.into_data().assert_eq(&expected_values, true);
    indices.into_data().assert_eq(&expected_indices, false);
}

#[test]
fn test_sort_with_indices_descending_int() {
    // Skip with u8
    if (IntElem::MAX as u32) >= 1000u32 {
        // 1D
        let tensor = TestTensorInt::<1>::from([1, 4, 7, 2, 5, 6, 3, 0, 9, 8, -10, 42, 1000]);

        // Sort along dim=0
        let (values, indices) = tensor.sort_descending_with_indices(0);

        let values_expected = TensorData::from([1000, 42, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, -10]);
        values.into_data().assert_eq(&values_expected, false);

        let indices_expected = TensorData::from([12, 11, 8, 9, 2, 5, 4, 1, 6, 3, 0, 7, 10]);
        indices.into_data().assert_eq(&indices_expected, false);
    }

    // 2D
    let tensor = TestTensorInt::<3>::from([[[1, 4, 7], [2, 5, 6]], [[3, 0, 9], [8, 2, 8]]]);

    // Sort along dim=1
    let (values, indices) = tensor.sort_descending_with_indices(1);

    let values_expected = TensorData::from([[[2, 5, 7], [1, 4, 6]], [[8, 2, 9], [3, 0, 8]]]);
    values.into_data().assert_eq(&values_expected, false);

    let indices_expected = TensorData::from([[[1, 1, 0], [0, 0, 1]], [[1, 1, 0], [0, 0, 1]]]);
    indices.into_data().assert_eq(&indices_expected, false);
}

#[test]
fn test_sort_int() {
    let tensor = TestTensorInt::<3>::from([[[1, 4, 7], [2, 5, 6]], [[3, 0, 9], [8, 2, 8]]]);

    // Sort along dim=0
    let values = tensor.clone().sort(0);

    let values_expected = TensorData::from([[[1, 0, 7], [2, 2, 6]], [[3, 4, 9], [8, 5, 8]]]);
    values.into_data().assert_eq(&values_expected, false);

    // Sort along dim=1
    let values = tensor.clone().sort(1);

    let values_expected = TensorData::from([[[1, 4, 6], [2, 5, 7]], [[3, 0, 8], [8, 2, 9]]]);
    values.into_data().assert_eq(&values_expected, false);

    // Sort along dim=2
    let values = tensor.sort(2);

    let values_expected = TensorData::from([[[1, 4, 7], [2, 5, 6]], [[0, 3, 9], [2, 8, 8]]]);
    values.into_data().assert_eq(&values_expected, false);
}

#[test]
fn test_sort_with_indices_int() {
    let tensor = TestTensorInt::<3>::from([[[1, 4, 7], [2, 5, 6]], [[3, 0, 9], [7, 2, 8]]]);

    // Sort along dim=0
    let (values, indices) = tensor.clone().sort_with_indices(0);

    let values_expected = TensorData::from([[[1, 0, 7], [2, 2, 6]], [[3, 4, 9], [7, 5, 8]]]);
    values.into_data().assert_eq(&values_expected, false);

    let indices_expected = TensorData::from([[[0, 1, 0], [0, 1, 0]], [[1, 0, 1], [1, 0, 1]]]);
    indices.into_data().assert_eq(&indices_expected, false);

    // Sort along dim=1
    let (values, indices) = tensor.clone().sort_with_indices(1);

    let values_expected = TensorData::from([[[1, 4, 6], [2, 5, 7]], [[3, 0, 8], [7, 2, 9]]]);
    values.into_data().assert_eq(&values_expected, false);

    let indices_expected = TensorData::from([[[0, 0, 1], [1, 1, 0]], [[0, 0, 1], [1, 1, 0]]]);
    indices.into_data().assert_eq(&indices_expected, false);

    // Sort along dim=2
    let (values, indices) = tensor.sort_with_indices(2);

    let values_expected = TensorData::from([[[1, 4, 7], [2, 5, 6]], [[0, 3, 9], [2, 7, 8]]]);
    values.into_data().assert_eq(&values_expected, false);

    let indices_expected = TensorData::from([[[0, 1, 2], [0, 1, 2]], [[1, 0, 2], [1, 0, 2]]]);
    indices.into_data().assert_eq(&indices_expected, false);
}

#[test]
fn test_argsort_int() {
    let tensor = TestTensorInt::<3>::from([[[1, 4, 7], [2, 5, 6]], [[3, 0, 9], [7, 2, 8]]]);

    // Sort along dim=0
    let indices = tensor.clone().argsort(0);

    let indices_expected = TensorData::from([[[0, 1, 0], [0, 1, 0]], [[1, 0, 1], [1, 0, 1]]]);
    indices.into_data().assert_eq(&indices_expected, false);

    // Sort along dim=1
    let indices = tensor.clone().argsort(1);

    let indices_expected = TensorData::from([[[0, 0, 1], [1, 1, 0]], [[0, 0, 1], [1, 1, 0]]]);
    indices.into_data().assert_eq(&indices_expected, false);

    // Sort along dim=2
    let indices = tensor.argsort(2);

    let indices_expected = TensorData::from([[[0, 1, 2], [0, 1, 2]], [[1, 0, 2], [1, 0, 2]]]);
    indices.into_data().assert_eq(&indices_expected, false);
}

#[test]
fn test_sort_descending_1d() {
    let tensor = TestTensorInt::<1>::from([1, 2, 3, 4, 5]);

    // Sort along dim=0
    let values = tensor.sort_descending(0);

    let values_expected = TensorData::from([5, 4, 3, 2, 1]);
    values.into_data().assert_eq(&values_expected, false);
}

#[test]
fn test_sort_apis_support_negative_dims_int() {
    let tensor = TestTensorInt::<2>::from([[3, 1, 5], [2, 6, 4]]);

    let values = tensor.clone().sort_descending(-1);
    let values_expected = TensorData::from([[5, 3, 1], [6, 4, 2]]);
    values.into_data().assert_eq(&values_expected, false);

    let (values, indices) = tensor.clone().sort_descending_with_indices(-2);
    let values_expected = TensorData::from([[3, 6, 5], [2, 1, 4]]);
    values.into_data().assert_eq(&values_expected, false);
    let indices_expected = TensorData::from([[0, 1, 0], [1, 0, 1]]);
    indices.into_data().assert_eq(&indices_expected, false);

    let indices = tensor.argsort_descending(-1);
    let indices_expected = TensorData::from([[2, 0, 1], [1, 2, 0]]);
    indices.into_data().assert_eq(&indices_expected, false);
}
