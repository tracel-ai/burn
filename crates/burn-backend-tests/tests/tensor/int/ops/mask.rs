use super::*;
use burn_tensor::TensorData;

#[test]
fn should_support_mask_where_broadcast_int() {
    let device = Default::default();
    // When broadcasted, the input [[2, 3], [4, 5]] is repeated 4 times
    let tensor = TestTensorInt::<1>::arange(2..6, &device).reshape([1, 2, 2]);
    let mask = TestTensorBool::<3>::from_bool(
        TensorData::from([
            [[true, false], [false, true]],
            [[false, true], [true, false]],
            [[false, false], [false, false]],
            [[true, true], [true, true]],
        ]),
        &device,
    );
    let value = TestTensorInt::<3>::ones([4, 2, 2], &device);

    let output = tensor.mask_where(mask, value);
    let expected = TensorData::from([
        [[1, 3], [4, 1]],
        [[2, 1], [1, 5]],
        [[2, 3], [4, 5]],
        [[1, 1], [1, 1]],
    ]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_int_mask_where_ops() {
    let device = Default::default();
    let tensor = TestTensorInt::<2>::from_data([[1, 7], [2, 3]], &device);
    let mask =
        TestTensorBool::<2>::from_bool(TensorData::from([[true, false], [false, true]]), &device);
    let value = TestTensorInt::<2>::from_data(TensorData::from([[8, 9], [10, 11]]), &device);

    let output = tensor.mask_where(mask, value);
    let expected = TensorData::from([[8, 7], [2, 11]]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_int_mask_fill_ops() {
    let device = Default::default();
    let tensor = TestTensorInt::<2>::from_data([[1, 7], [2, 3]], &device);
    let mask =
        TestTensorBool::<2>::from_bool(TensorData::from([[true, false], [false, true]]), &device);

    let output = tensor.mask_fill(mask, 9);
    let expected = TensorData::from([[9, 7], [2, 9]]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_int_mask_fill_broadcast_input_smaller_than_mask() {
    let device = Default::default();
    let tensor = TestTensorInt::<2>::from_data([[2]], &device);
    let mask = TestTensorBool::<2>::from_data([[true, false], [false, true]], &device);

    let output = tensor.mask_fill(mask, 7);

    output
        .into_data()
        .assert_eq(&TensorData::from([[7, 2], [2, 7]]), false);
}

#[test]
fn should_support_int_mask_fill_flipped() {
    // [10, 20, 30, 40] flipped -> [40, 30, 20, 10]; mask [T, F, T, F] -> [-1, 30, -1, 10]
    let tensor = TestTensorInt::<1>::from([10, 20, 30, 40]).flip([0]);
    let mask = TestTensorBool::<1>::from([true, false, true, false]);

    let output = tensor.mask_fill(mask, -1);

    output
        .into_data()
        .assert_eq(&TensorData::from([-1, 30, -1, 10]), false);
}

#[test]
fn mask_scatter_with_no_matches_preserves_input() {
    let tensor = TestTensorInt::<1>::from([1, 2, 3]);
    let mask = TestTensorBool::<1>::from([false, false, false]);
    let source = TestTensorInt::<1>::zeros([0], &Default::default());

    tensor
        .mask_scatter(mask, source)
        .into_data()
        .assert_eq(&TensorData::from([1, 2, 3]), false);
}

#[test]
fn mask_scatter_all_true_consumes_the_source_in_logical_order() {
    let input = TestTensorInt::<2>::from([[1, 2], [3, 4]]);
    let mask = TestTensorBool::<2>::from([[true, true], [true, true]]);
    let source = TestTensorInt::<1>::from([7, 9, 5, 8]).flip([0]);

    input
        .mask_scatter(mask, source)
        .into_data()
        .assert_eq(&TensorData::from([[8, 5], [9, 7]]), false);
}
