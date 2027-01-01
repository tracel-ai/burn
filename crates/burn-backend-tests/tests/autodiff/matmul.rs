use super::*;
use burn_tensor::{DType, FloatDType, TensorData, Tolerance};

#[test]
fn should_diff_matmul() {
    let data_1 = TensorData::from([[1.0, 7.0], [2.0, 3.0]]);
    let data_2 = TensorData::from([[4.0, 7.0], [2.0, 3.0]]);

    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::from_data(data_2, &device).require_grad();

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone());
    let grads = tensor_3.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    grad_1
        .to_data()
        .assert_eq(&TensorData::from([[11.0, 5.0], [11.0, 5.0]]), false);
    grad_2
        .to_data()
        .assert_eq(&TensorData::from([[3.0, 3.0], [10.0, 10.0]]), false);
    tensor_3
        .to_data()
        .assert_eq(&TensorData::from([[18.0, 28.0], [14.0, 23.0]]), false);
}

#[test]
fn test_matmul_complex_1() {
    let data_1 = TensorData::from([[1.0, 7.0], [13.0, -3.0]]);
    let data_2 = TensorData::from([[4.0, 7.0], [2.0, 3.0]]);
    let data_3 = TensorData::from([[2.0, 2.0], [2.0, 2.0]]);

    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::from_data(data_2, &device).require_grad();
    let tensor_3 = TestTensor::from_data(data_3, &device).require_grad();

    let tensor_4 = tensor_1.clone().matmul(tensor_2.clone());
    let tensor_5 = tensor_4.matmul(tensor_3);

    let grads = tensor_5.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    grad_1
        .to_data()
        .assert_eq(&TensorData::from([[44.0, 20.0], [44.0, 20.0]]), false);
    grad_2
        .to_data()
        .assert_eq(&TensorData::from([[56.0, 56.0], [16.0, 16.0]]), false);
}

#[test]
fn test_matmul_complex_2() {
    let data_1 = TensorData::from([[1.0, 7.0], [13.0, -3.0]]);
    let data_2 = TensorData::from([[4.0, 7.0], [2.0, 3.0]]);
    let data_3 = TensorData::from([[2.0, 2.0], [2.0, 2.0]]);

    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::from_data(data_2, &device).require_grad();
    let tensor_3 = TestTensor::from_data(data_3, &device).require_grad();

    let tensor_4 = tensor_1.clone().matmul(tensor_2.clone());
    let tensor_5 = tensor_4.matmul(tensor_3.clone());
    let tensor_6 = tensor_1.clone().matmul(tensor_5);

    let grads = tensor_6.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    grad_1
        .to_data()
        .assert_eq(&TensorData::from([[800.0, 792.0], [360.0, 592.0]]), false);
    grad_2
        .to_data()
        .assert_eq(&TensorData::from([[264., 264.0], [344.0, 344.0]]), false);
}

#[test]
fn should_diff_matmul_broadcast_lhs_single_column() {
    // [1, 2, 3] @ [3, 3, 1]: the rhs gradient, lhsᵀ @ grad, is itself such a product.
    let device = AutodiffDevice::new();
    let lhs =
        TestTensor::<3>::from_data([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], &device).require_grad();
    let rhs = TestTensor::<3>::from_data(
        TensorData::new((0..9).map(|i| i as f32).collect(), [3, 3, 1]),
        &device,
    )
    .require_grad();
    let weights = TestTensor::<3>::from_data(
        TensorData::new((0..6).map(|i| i as f32).collect(), [3, 2, 1]),
        &device,
    );

    let output = lhs.clone().matmul(rhs.clone()).mul(weights).sum();
    let grads = output.backward();

    let grad_lhs = lhs.grad(&grads).unwrap();
    let grad_rhs = rhs.grad(&grads).unwrap();

    grad_lhs.to_data().assert_eq(
        &TensorData::from([[[30.0, 36.0, 42.0], [39.0, 48.0, 57.0]]]),
        false,
    );
    grad_rhs.to_data().assert_eq(
        &TensorData::from([
            [[4.0], [5.0], [6.0]],
            [[14.0], [19.0], [24.0]],
            [[24.0], [33.0], [42.0]],
        ]),
        false,
    );
}

#[test]
fn should_diff_matmul_followed_by_flex32_cast() {
    // Regression for #6742: an F32 matmul backward epilogue fused with an unrelated
    // F32 -> Flex32 cast previously assigned both values to block local 0 in `locals.l_f32`,
    // overwriting the rhs gradient.
    let device = AutodiffDevice::new();
    if !device.supports_dtype(DType::Flex32) {
        return;
    }
    let options = (&device, DType::F32);

    let lhs_data = TensorData::new(
        (0..60).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect(),
        [2, 5, 6],
    );
    let rhs_data = TensorData::new(
        (0..36).map(|i| ((i % 7) as f32 - 3.0) * 0.3).collect(),
        [2, 6, 3],
    );

    let grads = || {
        let lhs = TestTensor::<3>::from_data(lhs_data.clone(), options).require_grad();
        let rhs = TestTensor::<3>::from_data(rhs_data.clone(), options).require_grad();
        let grads = lhs.clone().matmul(rhs.clone()).sum().backward();
        [lhs.grad(&grads).unwrap(), rhs.grad(&grads).unwrap()]
    };

    let reference = grads().map(|t| t.into_data());

    let lazy = grads();
    // Queue an unrelated F32 -> Flex32 cast chain with the same shape as `grad_rhs` before
    // reading the gradients back so fusion folds it into the matmul backward epilogue.
    let cast = TestTensor::<3>::from_data(rhs_data.clone(), options)
        .cast(FloatDType::Flex32)
        .add_scalar(1.0);

    let got = lazy.map(|t| t.into_data());
    assert_eq!(cast.dtype(), DType::Flex32);

    got[0].assert_approx_eq::<f32>(&reference[0], Tolerance::default());
    got[1].assert_approx_eq::<f32>(&reference[1], Tolerance::default());
}
