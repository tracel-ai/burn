use super::*;
use burn_tensor::TensorData;

#[test]
fn float_should_support_one_hot() {
    let tensor = TestTensor::<1>::from([0.0, 1.0, 4.0]);
    let one_hot_tensor: TestTensor<2> = tensor.one_hot(5);
    let expected = TensorData::from([
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ]);
    one_hot_tensor.into_data().assert_eq(&expected, false);
}

#[test]
fn float_should_support_one_hot_index() {
    let tensor = TestTensor::<1>::from([2.0]);
    let one_hot_tensor: TestTensor<2> = tensor.one_hot::<2>(10);
    let expected = TensorData::from([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]);
    one_hot_tensor.into_data().assert_eq(&expected, false);
}

#[test]
#[should_panic(expected = "containing indexes outside [-5, 5)")]
fn float_one_hot_should_panic_when_index_exceeds_number_of_classes() {
    let tensor = TestTensor::<1>::from([5.0]);
    let _result: TestTensor<2> = tensor.one_hot(5);
}

#[test]
#[should_panic(expected = "less than 2 classes")]
fn float_one_hot_should_panic_when_number_of_classes_is_zero() {
    let tensor = TestTensor::<1>::from([0.0]);
    let _result: TestTensor<2> = tensor.one_hot(0);
}

#[test]
fn one_hot_fill_with_negative_axis_and_indices() {
    let tensor = TestTensor::<2>::from([[0, 2], [1, -1]]);
    let expected = TensorData::from([
        [[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
        [[0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
    ]);

    let one_hot_tensor: TestTensor<3> = tensor.one_hot_fill(3, 5.0, 0.0, -1_isize);

    one_hot_tensor.into_data().assert_eq(&expected, false);
}

#[test]
fn one_hot_fill_with_negative_axis_at_start() {
    let tensor = TestTensor::<2>::from([[0, 1], [1, 0]]);

    let expected: TestTensor<3> = tensor.clone().one_hot_fill(2, 1.0, 0.0, 0);
    let actual: TestTensor<3> = tensor.one_hot_fill(2, 1.0, 0.0, -3_i8);

    actual.into_data().assert_eq(&expected.into_data(), false);
}

#[test]
fn one_hot_fill_with_negative_indices() {
    let tensor = TestTensor::<1>::from([0.0, -7.0, -8.0]);
    let expected = TensorData::from([
        [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ]);

    let one_hot_tensor: TestTensor<2> = tensor.one_hot_fill(10, 3.0, 1.0, 1);

    one_hot_tensor.into_data().assert_eq(&expected, false);
}

#[should_panic(expected = "out of bounds")]
#[test]
fn one_hot_fill_should_panic_when_axis_out_range_of_rank() {
    let tensor = TestTensor::<2>::from([[0.0, 2.0], [1.0, -1.0]]);

    let _one_hot_tensor: TestTensor<3> = tensor.one_hot_fill(2, 5.0, 0.0, 3);
}

#[should_panic(expected = "out of bounds")]
#[test]
fn one_hot_fill_should_panic_when_negative_axis_out_range_of_rank() {
    let tensor = TestTensor::<2>::from([[0.0, 2.0], [1.0, -1.0]]);

    let _one_hot_tensor: TestTensor<3> = tensor.one_hot_fill(2, 5.0, 0.0, -4_i64);
}

// Skip on metal - F64 not supported
#[cfg(not(any(feature = "wgpu-msl", feature = "metal")))]
#[test]
fn one_hot_fill_should_keep_dtype() {
    let tensor = TestTensor::<1>::from([0.0, 2.0]).cast(burn_tensor::DType::F64);

    let one_hot_tensor: TestTensor<2> = tensor.one_hot_fill(3, 5.0, 1.0, -1);

    assert_eq!(one_hot_tensor.dtype(), burn_tensor::DType::F64);
    one_hot_tensor
        .into_data()
        .assert_eq(&TensorData::from([[5.0, 1.0, 1.0], [1.0, 1.0, 5.0]]), false);
}

#[test]
fn one_hot_fill_out_of_range_float_indices_give_off_value_rows() {
    let tensor = TestTensor::<2>::from([[0.0, 3.0], [-5.0, 1.0]]);

    let one_hot_tensor: TestTensor<3> = tensor.one_hot_fill(3, 5.0, 0.0, -1);

    let expected = TensorData::from([
        [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]],
    ]);
    one_hot_tensor.into_data().assert_eq(&expected, false);
}

#[test]
fn one_hot_fill_non_finite_and_huge_float_indices_give_off_value_rows() {
    let tensor = TestTensor::<1>::from([1.0, f32::INFINITY, f32::NEG_INFINITY, 1e30, f32::NAN]);

    let one_hot_tensor: TestTensor<2> = tensor.one_hot_fill(3, 5.0, 0.0, -1);

    let expected = TensorData::from([
        [0.0, 5.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]);
    one_hot_tensor.into_data().assert_eq(&expected, false);
}

#[test]
fn one_hot_fill_truncates_fractional_indices_before_range_check() {
    // Like ONNX's int64 cast: -3.5 -> -3 (class 0), 2.9 -> 2, -0.5 -> 0, 3.2 -> 3 (out of range).
    let tensor = TestTensor::<1>::from([-3.5, 2.9, -0.5, 3.2, -4.0]);

    let one_hot_tensor: TestTensor<2> = tensor.one_hot_fill(3, 5.0, 0.0, -1);

    let expected = TensorData::from([
        [5.0, 0.0, 0.0],
        [0.0, 0.0, 5.0],
        [5.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]);
    one_hot_tensor.into_data().assert_eq(&expected, false);
}

#[test]
fn one_hot_fill_class_bound_is_not_rounded_to_the_index_dtype() {
    let device = burn_tensor::Device::default();
    if !device.supports_dtype(burn_tensor::DType::F16) {
        return;
    }
    // 2049 rounds to 2048 in f16, which must stay a valid index
    let tensor = TestTensor::<1>::from_data([2048.0], (&device, burn_tensor::DType::F16));

    let one_hot_tensor: TestTensor<2> = tensor.one_hot_fill(2049, 1.0, 0.0, -1);

    let expected = TensorData::from([[1.0]]);
    one_hot_tensor
        .slice([0..1, 2048..2049])
        .into_data()
        .assert_eq(&expected, false);
}
