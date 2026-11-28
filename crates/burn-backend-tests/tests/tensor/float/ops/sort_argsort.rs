use super::*;
use burn_tensor::{DType, Device, TensorData, Tolerance};

#[test]
fn test_sort_descending_flex32() {
    let device = Device::default();
    if !device.supports_dtype(DType::Flex32) {
        return;
    }

    let tensor = TestTensor::<1>::from_data([1.0, -2.0, 3.0], (&device, DType::Flex32));
    let expected = TensorData::from([3.0, 1.0, -2.0]).convert_dtype(DType::Flex32);
    assert_eq!(tensor.sort_descending(0).into_data(), expected);
}

#[test]
fn test_sort_descending_with_indices_flex32() {
    let device = Device::default();
    if !device.supports_dtype(DType::Flex32) {
        return;
    }

    let tensor = TestTensor::<2>::from_data([[1.0, 3.0], [2.0, -1.0]], (&device, DType::Flex32));
    let expected = TensorData::from([[3.0, 1.0], [2.0, -1.0]]).convert_dtype(DType::Flex32);

    let (values, indices) = tensor.sort_descending_with_indices(1);
    assert_eq!(values.into_data(), expected);
    indices
        .into_data()
        .assert_eq(&TensorData::from([[1, 0], [0, 1]]), false);
}

#[test]
fn test_sort_1d_float() {
    let tensor = TestTensor::<1>::from([
        0.5, 1.2, -0.21, 0., 2.1, 0.94, -0.3, 2.3, 199.412, 4., 0.99, 3., -8.1,
    ]);

    // Sort along dim=0
    let values = tensor.sort(0);

    let values_expected = TensorData::from([
        -8.1, -0.3, -0.21, 0., 0.5, 0.94, 0.99, 1.2, 2.1, 2.3, 3., 4., 199.412,
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());
}

#[test]
fn test_argsort_1d_float() {
    let tensor = TestTensor::<1>::from([
        0.5, 1.2, -0.21, 0., 2.1, 0.94, -0.3, 2.3, 199.412, 4., 0.99, 3., -8.1,
    ]);

    // Sort along dim=0
    let indices = tensor.argsort(0);

    let indices_expected = TensorData::from([12, 6, 2, 3, 0, 5, 10, 1, 4, 7, 11, 9, 8]);
    indices.into_data().assert_eq(&indices_expected, false);
}

#[test]
fn test_sort_with_indices_descending_float() {
    // 1D
    let tensor = TestTensor::<1>::from([
        0.5, 1.2, -0.21, 0., 2.1, 0.94, -0.3, 2.3, 199.412, 4., 0.99, 3., -8.1,
    ]);

    // Sort along dim=0
    let (values, indices) = tensor.sort_descending_with_indices(0);

    let values_expected = TensorData::from([
        199.412, 4., 3., 2.3, 2.1, 1.2, 0.99, 0.94, 0.5, 0., -0.21, -0.3, -8.1,
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());

    let indices_expected = TensorData::from([8, 9, 11, 7, 4, 1, 10, 5, 0, 3, 2, 6, 12]);
    indices.into_data().assert_eq(&indices_expected, false);

    // 2D
    let tensor = TestTensor::<3>::from([
        [[-0.5, 1.2, -0.21], [0., 2.1, 0.94]],
        [[-0.3, 2.3, 4.], [0.99, 3., -8.1]],
    ]);

    // Sort along dim=1
    let (values, indices) = tensor.sort_descending_with_indices(1);

    let values_expected = TensorData::from([
        [[0., 2.1, 0.94], [-0.5, 1.2, -0.21]],
        [[0.99, 3., 4.], [-0.3, 2.3, -8.1]],
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());

    let indices_expected = TensorData::from([[[1, 1, 1], [0, 0, 0]], [[1, 1, 0], [0, 0, 1]]]);
    indices.into_data().assert_eq(&indices_expected, false);
}

#[test]
fn test_sort_float() {
    let tensor = TestTensor::<3>::from([
        [[-0.5, 1.2, -0.21], [0., 2.1, 0.94]],
        [[-0.3, 2.3, 4.], [0.99, 3., -8.1]],
    ]);

    // Sort along dim=0
    let values = tensor.clone().sort(0);

    let values_expected = TensorData::from([
        [[-0.5, 1.2, -0.21], [0., 2.1, -8.1]],
        [[-0.3, 2.3, 4.], [0.99, 3., 0.94]],
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());

    // Sort along dim=1
    let values = tensor.clone().sort(1);

    let values_expected = TensorData::from([
        [[-0.5, 1.2, -0.21], [0., 2.1, 0.94]],
        [[-0.3, 2.3, -8.1], [0.99, 3., 4.]],
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());

    // Sort along dim=2
    let values = tensor.sort(2);

    let values_expected = TensorData::from([
        [[-0.5, -0.21, 1.2], [0., 0.94, 2.1]],
        [[-0.3, 2.3, 4.], [-8.1, 0.99, 3.]],
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());
}

#[test]
fn test_sort_with_indices_float() {
    let tensor = TestTensor::<3>::from([
        [[-0.5, 1.2, -0.21], [0., 2.1, 0.94]],
        [[-0.3, 2.3, 4.], [0.99, 3., -8.1]],
    ]);

    // Sort along dim=0
    let (values, indices) = tensor.clone().sort_with_indices(0);
    let values_expected = TensorData::from([
        [[-0.5, 1.2, -0.21], [0., 2.1, -8.1]],
        [[-0.3, 2.3, 4.], [0.99, 3., 0.94]],
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());

    let indices_expected = TensorData::from([[[0, 0, 0], [0, 0, 1]], [[1, 1, 1], [1, 1, 0]]]);
    indices.into_data().assert_eq(&indices_expected, false);

    // Sort along dim=1
    let (values, indices) = tensor.clone().sort_with_indices(1);

    let values_expected = TensorData::from([
        [[-0.5, 1.2, -0.21], [0., 2.1, 0.94]],
        [[-0.3, 2.3, -8.1], [0.99, 3., 4.]],
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());

    let indices_expected = TensorData::from([[[0, 0, 0], [1, 1, 1]], [[0, 0, 1], [1, 1, 0]]]);
    indices.into_data().assert_eq(&indices_expected, false);

    // Sort along dim=2
    let (values, indices) = tensor.sort_with_indices(2);

    let values_expected = TensorData::from([
        [[-0.5, -0.21, 1.2], [0., 0.94, 2.1]],
        [[-0.3, 2.3, 4.], [-8.1, 0.99, 3.]],
    ]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());

    let indices_expected = TensorData::from([[[0, 2, 1], [0, 2, 1]], [[0, 1, 2], [2, 0, 1]]]);
    indices.into_data().assert_eq(&indices_expected, false);
}

#[test]
fn test_argsort_float() {
    let tensor = TestTensor::<3>::from([
        [[-0.5, 1.2, -0.21], [0., 2.1, 0.94]],
        [[-0.3, 2.3, 4.], [0.99, 3., -8.1]],
    ]);

    // Sort along dim=0
    let indices = tensor.clone().argsort(0);

    let indices_expected = TensorData::from([[[0, 0, 0], [0, 0, 1]], [[1, 1, 1], [1, 1, 0]]]);
    indices.into_data().assert_eq(&indices_expected, false);

    // Sort along dim=1
    let indices = tensor.clone().argsort(1);

    let indices_expected = TensorData::from([[[0, 0, 0], [1, 1, 1]], [[0, 0, 1], [1, 1, 0]]]);
    indices.into_data().assert_eq(&indices_expected, false);

    // Sort along dim=2
    let indices = tensor.argsort(2);

    let indices_expected = TensorData::from([[[0, 2, 1], [0, 2, 1]], [[0, 1, 2], [2, 0, 1]]]);
    indices.into_data().assert_eq(&indices_expected, false);
}

#[test]
fn test_sort_float_nan() {
    let tensor = TestTensor::<2>::from([[-0.5, f32::NAN], [0., 0.94], [-0.3, f32::NAN]]);

    // Sort along dim=0
    let values = tensor.sort(0);

    let values_expected = TensorData::from([[-0.5, 0.94], [-0.3, f32::NAN], [0., f32::NAN]]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());
}

#[test]
fn test_sort_descending_1d() {
    let tensor = TestTensor::<1>::from([1., 2., 3., 4., 5.]);

    // Sort along dim=0
    let values = tensor.sort_descending(0);

    let values_expected = TensorData::from([5., 4., 3., 2., 1.]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());
}

#[test]
fn test_sort_apis_support_negative_dims_float() {
    let tensor = TestTensor::<2>::from([[3., 1., 5.], [2., 6., 4.]]);

    let values = tensor.clone().sort(-1);
    let values_expected = TensorData::from([[1., 3., 5.], [2., 4., 6.]]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());

    let (values, indices) = tensor.clone().sort_with_indices(-2);
    let values_expected = TensorData::from([[2., 1., 4.], [3., 6., 5.]]);
    values
        .into_data()
        .assert_approx_eq::<FloatElem>(&values_expected, Tolerance::default());
    let indices_expected = TensorData::from([[1, 0, 1], [0, 1, 0]]);
    indices.into_data().assert_eq(&indices_expected, false);

    let indices = tensor.argsort(-1);
    let indices_expected = TensorData::from([[1, 0, 2], [0, 2, 1]]);
    indices.into_data().assert_eq(&indices_expected, false);
}

/// Values in 8 tied classes, enough of them that an unstable sort reorders the ties.
fn tied_values(len: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 37) % 8) as f32).collect()
}

/// The order the standard library's stable sort gives `values`.
fn stable_order(values: &[f32], descending: bool) -> Vec<i64> {
    let mut indices: Vec<usize> = (0..values.len()).collect();
    if descending {
        indices.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    } else {
        indices.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    }
    indices.into_iter().map(|i| i as i64).collect()
}

fn sort_indices<const D: usize>(
    tensor: TestTensor<D>,
    dim: usize,
    descending: bool,
) -> [TensorData; 2] {
    let (argsort, (_, indices)) = if descending {
        (
            tensor.clone().argsort_descending(dim),
            tensor.sort_descending_with_indices(dim),
        )
    } else {
        (tensor.clone().argsort(dim), tensor.sort_with_indices(dim))
    };
    [argsort.into_data(), indices.into_data()]
}

#[test]
fn test_sort_indices_keep_input_order_of_ties_1d() {
    let values = tied_values(256);
    let tensor =
        TestTensor::<1>::from_data(TensorData::new(values.clone(), [256]), &Default::default());

    for descending in [false, true] {
        let expected = TensorData::new(stable_order(&values, descending), [256]);
        for indices in sort_indices(tensor.clone(), 0, descending) {
            indices.assert_eq(&expected, false);
        }
    }
}

#[test]
fn test_sort_indices_keep_input_order_of_ties_along_rows_and_columns() {
    let row0 = tied_values(256);
    let row1: Vec<f32> = row0.iter().rev().copied().collect();
    let rows = TestTensor::<2>::from_data(
        TensorData::new([row0.clone(), row1.clone()].concat(), [2, 256]),
        &Default::default(),
    );

    for descending in [false, true] {
        let (order0, order1) = (
            stable_order(&row0, descending),
            stable_order(&row1, descending),
        );

        let expected_rows = TensorData::new([order0.clone(), order1.clone()].concat(), [2, 256]);
        for indices in sort_indices(rows.clone(), 1, descending) {
            indices.assert_eq(&expected_rows, false);
        }

        // Sorting along dim 0 of the transpose walks the same values with a stride.
        let interleaved: Vec<i64> = order0
            .iter()
            .zip(&order1)
            .flat_map(|(&a, &b)| [a, b])
            .collect();
        let expected_columns = TensorData::new(interleaved, [256, 2]);
        for indices in sort_indices(rows.clone().transpose(), 0, descending) {
            indices.assert_eq(&expected_columns, false);
        }
    }
}
