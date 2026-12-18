use super::*;
use burn_tensor::TensorData;
use burn_tensor::Tolerance;

#[test]
#[should_panic(expected = "Incompatible size at dimension '1'")]
fn mask_fill_rejects_incompatible_mask() {
    let device = Default::default();
    let input = TestTensor::<2>::zeros([1, 2], &device);
    let mask = TestTensorBool::<2>::zeros([1, 3], &device);

    let _ = input.mask_fill(mask, 1.0);
}

#[test]
#[should_panic(expected = "Incompatible sizes at dimension 1 (input=1, mask=3, replacement=2)")]
fn mask_where_rejects_incompatible_mask_and_replacement() {
    let device = Default::default();
    let input = TestTensor::<2>::zeros([1, 1], &device);
    let mask = TestTensorBool::<2>::zeros([1, 3], &device);
    let replacement = TestTensor::<2>::zeros([1, 2], &device);

    let _ = input.mask_where(mask, replacement);
}

#[test]
#[should_panic(expected = "Incompatible sizes at dimension 0 (input=2, mask=3, replacement=1)")]
fn mask_where_rejects_incompatible_input_and_mask() {
    let device = Default::default();
    let input = TestTensor::<1>::zeros([2], &device);
    let mask = TestTensorBool::<1>::zeros([3], &device);
    let replacement = TestTensor::<1>::zeros([1], &device);

    let _ = input.mask_where(mask, replacement);
}

#[test]
fn should_support_mask_fill_swap_dims() {
    let device = Default::default();
    let tensor_1 = TestTensorInt::arange(0..16, &device).float();
    let tensor_1 = tensor_1.reshape([2, 2, 4]);
    let tensor_1 = tensor_1.swap_dims(0, 2);

    let mask = tensor_1.clone().lower_equal_elem(5.0);
    let output = tensor_1.clone().mask_fill(mask, -5.0);

    let expected = TensorData::from([
        [[-5.0, 8.0], [-5.0, 12.0]],
        [[-5.0, 9.0], [-5.0, 13.0]],
        [[-5.0, 10.0], [6.0, 14.0]],
        [[-5.0, 11.0], [7.0, 15.0]],
    ]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_mask_where_ops() {
    let device = Default::default();
    let tensor = TestTensor::from_data([[1.0, 7.0], [2.0, 3.0]], &device);
    let mask =
        TestTensorBool::<2>::from_bool(TensorData::from([[true, false], [false, true]]), &device);
    let value = TestTensor::<2>::from_data(TensorData::from([[1.8, 2.8], [3.8, 4.8]]), &device);

    let output = tensor.mask_where(mask, value);
    let expected = TensorData::from([[1.8, 7.0], [2.0, 4.8]]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_mask_where_broadcast() {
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
    let value = TestTensor::<3>::ones([4, 2, 2], &device);

    let output = tensor.float().mask_where(mask, value);
    let expected = TensorData::from([
        [[1., 3.], [4., 1.]],
        [[2., 1.], [1., 5.]],
        [[2., 3.], [4., 5.]],
        [[1., 1.], [1., 1.]],
    ]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_mask_where_broadcast_value_small() {
    let device = Default::default();
    let tensor = TestTensorInt::<1>::arange(2..4, &device).float();
    let mask = TestTensorBool::<1>::from_bool(TensorData::from([true, false]), &device);
    let value = TestTensor::<1>::ones([1], &device);

    let output = tensor.mask_where(mask, value);
    let expected = TensorData::from([1., 3.]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_mask_where_broadcast_inputs_smaller_than_mask() {
    let device = Default::default();
    // Concrete, uniquely owned inputs expose the standalone kernel's in-place path.
    let tensor = TestTensor::<2>::from_data([[2.0]], &device);
    let value = TestTensor::<2>::from_data([[7.0]], &device);
    let mask = TestTensorBool::<2>::from_data([[true, false], [false, true]], &device);

    let output = tensor.mask_where(mask, value);

    assert_eq!(output.dims(), [2, 2]);
    output
        .into_data()
        .assert_eq(&TensorData::from([[7.0, 2.0], [2.0, 7.0]]), false);
}

#[test]
fn should_support_mask_fill_broadcast_input_smaller_than_mask() {
    let device = Default::default();
    let tensor = TestTensor::<2>::from_data([[2.0]], &device);
    let mask = TestTensorBool::<2>::from_data([[true, false], [false, true]], &device);

    let output = tensor.mask_fill(mask, 7.0);

    assert_eq!(output.dims(), [2, 2]);
    output
        .into_data()
        .assert_eq(&TensorData::from([[7.0, 2.0], [2.0, 7.0]]), false);
}

#[test]
fn should_support_mask_fill_broadcast_shared_input_smaller_than_mask() {
    let device = Default::default();
    let tensor = TestTensor::<2>::from_data([[2.0]], &device);
    let mask = TestTensorBool::<2>::from_data([[true, false], [false, true]], &device);

    let output = tensor.clone().mask_fill(mask, 7.0);

    output
        .into_data()
        .assert_eq(&TensorData::from([[7.0, 2.0], [2.0, 7.0]]), false);
    tensor
        .into_data()
        .assert_eq(&TensorData::from([[2.0]]), false);
}

#[test]
fn should_support_mask_fill_broadcast_row_input_and_column_mask() {
    let device = Default::default();
    let tensor = TestTensor::<2>::from_data([[1.0, 2.0, 3.0]], &device);
    let mask = TestTensorBool::<2>::from_data([[true], [false]], &device);

    let output = tensor.mask_fill(mask, 7.0);

    output
        .into_data()
        .assert_eq(&TensorData::from([[7.0, 7.0, 7.0], [1.0, 2.0, 3.0]]), false);
}

#[test]
fn should_support_mask_fill_broadcast_to_empty_output() {
    let device = Default::default();
    let tensor = TestTensor::<1>::from_data([2.0], &device);
    let mask = TestTensorBool::<1>::from_data(TensorData::new(Vec::<bool>::new(), [0]), &device);

    let output = tensor.mask_fill(mask, 7.0);

    output
        .into_data()
        .assert_eq(&TensorData::new(Vec::<f32>::new(), [0]), false);
}

#[test]
fn should_handle_mask_where_nans() {
    let device = Default::default();
    let tensor = TestTensor::from_data(
        [
            [f32::NAN, f32::NAN, f32::NAN],
            [f32::NAN, f32::NAN, f32::NAN],
            [f32::NAN, f32::NAN, f32::NAN],
        ],
        &device,
    );
    let mask = TestTensorBool::<2>::from_bool(
        TensorData::from([
            [true, true, true],
            [true, true, false],
            [false, false, false],
        ]),
        &device,
    );
    let value = TestTensor::<2>::from_data(
        TensorData::from([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4], [0.3, 0.2, 0.1]]),
        &device,
    );

    let output = tensor.mask_where(mask, value);
    let expected = TensorData::from([
        [0.9, 0.8, 0.7],
        [0.6, 0.5, f32::NAN],
        [f32::NAN, f32::NAN, f32::NAN],
    ]);

    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
}

#[test]
fn should_support_mask_fill_ops() {
    let device = Default::default();
    let tensor = TestTensor::from_data([[1.0, 7.0], [2.0, 3.0]], &device);
    let mask =
        TestTensorBool::<2>::from_bool(TensorData::from([[true, false], [false, true]]), &device);

    let output = tensor.mask_fill(mask, 2.0);
    let expected = TensorData::from([[2.0, 7.0], [2.0, 2.0]]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_mask_fill_broadcasted() {
    let device = Default::default();
    let tensor = TestTensor::zeros([1, 4, 2, 2], &device);
    let mask = TestTensorBool::<4>::from_bool(
        TensorData::from([[[[true, false], [false, true]]]]),
        &device,
    );

    let output = tensor.mask_fill(mask, 2.0);
    let expected = TensorData::from([[
        [[2., 0.], [0., 2.]],
        [[2., 0.], [0., 2.]],
        [[2., 0.], [0., 2.]],
        [[2., 0.], [0., 2.]],
    ]]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn float_mask_fill_infinite() {
    let device = Default::default();
    let tensor = TestTensor::<2>::from_data(
        [
            [f32::NEG_INFINITY, f32::NEG_INFINITY],
            [f32::NEG_INFINITY, f32::NEG_INFINITY],
        ],
        &device,
    );
    let mask =
        TestTensorBool::<2>::from_bool(TensorData::from([[true, false], [false, true]]), &device);

    let output = tensor.mask_fill(mask, 10.0f32);
    let expected = TensorData::from([[10f32, f32::NEG_INFINITY], [f32::NEG_INFINITY, 10f32]]);

    output.into_data().assert_eq(&expected, false);
}

#[test]
fn should_support_mask_fill_transposed_tensor() {
    // [[1, 2], [3, 4]] transposed -> [[1, 3], [2, 4]]; mask [[T, F], [F, T]] -> [[0, 3], [2, 0]]
    let tensor = TestTensor::<2>::from([[1.0, 2.0], [3.0, 4.0]]).transpose();
    let mask = TestTensorBool::<2>::from([[true, false], [false, true]]);

    let output = tensor.mask_fill(mask, 0.0);

    output
        .into_data()
        .assert_eq(&TensorData::from([[0.0, 3.0], [2.0, 0.0]]), false);
}

#[test]
fn should_support_mask_fill_flipped_tensor() {
    // [1,2,3,4] flipped -> [4,3,2,1]; mask [T,T,F,F] -> [0,0,2,1]
    let tensor = TestTensor::<1>::from([1.0, 2.0, 3.0, 4.0]).flip([0]);
    let mask = TestTensorBool::<1>::from([true, true, false, false]);

    let output = tensor.mask_fill(mask, 0.0);

    output
        .into_data()
        .assert_eq(&TensorData::from([0.0, 0.0, 2.0, 1.0]), false);
}

#[test]
fn should_support_mask_fill_flipped_mask() {
    // tensor [1,2,3,4]; mask [F,F,T,T] flipped -> [T,T,F,F] -> [0,0,3,4]
    let tensor = TestTensor::<1>::from([1.0, 2.0, 3.0, 4.0]);
    let mask = TestTensorBool::<1>::from([false, false, true, true]).flip([0]);

    let output = tensor.mask_fill(mask, 0.0);

    output
        .into_data()
        .assert_eq(&TensorData::from([0.0, 0.0, 3.0, 4.0]), false);
}

#[test]
fn should_support_mask_where_flipped_2d() {
    // [[1,2],[3,4]] axis-0 flipped -> [[3,4],[1,2]]; mask [[T,F],[F,T]];
    // value [[10,20],[30,40]] -> [[10,4],[1,40]]
    let tensor = TestTensor::<2>::from([[1.0, 2.0], [3.0, 4.0]]).flip([0]);
    let mask = TestTensorBool::<2>::from([[true, false], [false, true]]);
    let value = TestTensor::<2>::from([[10.0, 20.0], [30.0, 40.0]]);

    let output = tensor.mask_where(mask, value);

    output
        .into_data()
        .assert_eq(&TensorData::from([[10.0, 4.0], [1.0, 40.0]]), false);
}

#[test]
fn should_support_mask_fill_both_flipped() {
    // tensor [1,2,3,4] flipped -> [4,3,2,1]; mask [T,F,T,F] flipped -> [F,T,F,T]
    // result: [4, 0, 2, 0]
    let tensor = TestTensor::<1>::from([1.0, 2.0, 3.0, 4.0]).flip([0]);
    let mask = TestTensorBool::<1>::from([true, false, true, false]).flip([0]);

    let output = tensor.mask_fill(mask, 0.0);

    output
        .into_data()
        .assert_eq(&TensorData::from([4.0, 0.0, 2.0, 0.0]), false);
}

#[test]
fn should_support_mask_fill_narrowed_tensor() {
    // [1,2,3,4,5,6] narrowed to [2,3,4,5]; mask [T,F,F,T] -> [0,3,4,0]
    let tensor = TestTensor::<1>::from([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).narrow(0, 1, 4);
    let mask = TestTensorBool::<1>::from([true, false, false, true]);

    let output = tensor.mask_fill(mask, 0.0);

    output
        .into_data()
        .assert_eq(&TensorData::from([0.0, 3.0, 4.0, 0.0]), false);
}

#[test]
fn mask_scatter_uses_logical_order_of_transposed_mask() {
    let tensor = TestTensor::<2>::from([[1., 2., 3.], [4., 5., 6.]]);
    let mask = TestTensorBool::<2>::from([[false, true], [true, false], [true, false]]).transpose();
    let source = TestTensor::<1>::from([10., 20., 30.]);

    let output = tensor.mask_scatter(mask, source);

    output
        .into_data()
        .assert_eq(&TensorData::from([[1., 10., 20.], [30., 5., 6.]]), false);
}
