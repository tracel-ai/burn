use super::*;
use burn_tensor::TensorData;
use burn_tensor::Tolerance;

#[test]
fn should_diff_mask_fill() {
    let data_1 = TensorData::from([[1.0, 7.0], [2.0, 3.0]]);
    let data_2 = TensorData::from([[4.0, 7.0], [2.0, 3.0]]);
    let mask = TensorData::from([[true, false], [false, true]]);

    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::from_data(data_2, &device).require_grad();
    let mask = TestTensorBool::<2>::from_bool(mask, &device);

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone());
    let tensor_4 = tensor_3.mask_fill(mask, 2.0);
    let grads = tensor_4.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    grad_1
        .to_data()
        .assert_eq(&TensorData::from([[7.0, 3.0], [4.0, 2.0]]), false);
    grad_2
        .to_data()
        .assert_eq(&TensorData::from([[2.0, 1.0], [3.0, 7.0]]), false);
}

#[test]
fn should_diff_mask_fill_broadcast_input_smaller_than_mask() {
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<2>::from_data([[1.0, 2.0, 3.0]], &device).require_grad();
    let mask =
        TestTensorBool::<2>::from_data([[false, false, true], [false, true, false]], &device);
    let weights = TestTensor::<2>::from_data([[2.0, 3.0, 5.0], [7.0, 11.0, 13.0]], &device);

    let output = tensor.clone().mask_fill(mask, 0.0);
    let grads = output.mul(weights).sum().backward();
    let grad = tensor.grad(&grads).unwrap();

    assert_eq!(grad.dims(), [1, 3]);
    grad.into_data()
        .assert_eq(&TensorData::from([[9.0, 3.0, 13.0]]), false);
}

#[test]
fn should_diff_mask_where() {
    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::from_data([[1.0, 7.0], [2.0, 3.0]], &device).require_grad();
    let tensor_2 = TestTensor::from_data([[4.0, 7.0], [2.0, 3.0]], &device).require_grad();
    let tensor_3 = TestTensor::from_data([[8.8, 9.8], [10.8, 11.8]], &device).require_grad();
    let mask = TestTensorBool::<2>::from_data([[true, false], [false, true]], &device);

    let tensor_4 = tensor_1.clone().matmul(tensor_2.clone());
    let tensor_5 = tensor_4.clone().matmul(tensor_3.clone());
    let tensor_6 = tensor_5.mask_where(mask, tensor_3.clone());
    let grads = tensor_6.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();
    let grad_3 = tensor_3.grad(&grads).unwrap();

    let tolerance = Tolerance::default().set_half_precision_relative(1e-3);
    let expected = TensorData::from([[121.8, 55.0], [110.8, 50.0]]);
    grad_1
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);

    let expected = TensorData::from([[27.4, 33.4], [95.0, 115.0]]);
    grad_2
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);

    let expected = TensorData::from([[15., 18.], [23., 29.]]);
    grad_3
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}

#[test]
fn mask_scatter_routes_gradients_to_input_and_source() {
    let device = AutodiffDevice::new();
    let input = TestTensor::<2>::from_data([[1., 2.], [3., 4.]], &device).require_grad();
    let mask = TestTensorBool::<2>::from_data([[false, true], [true, false]], &device);
    let source = TestTensor::<1>::from_data([5., 6.], &device).require_grad();

    let output = input.clone().mask_scatter(mask, source.clone());
    let grads = (output.clone() * output).sum().backward();

    input
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_eq(&TensorData::from([[2., 0.], [0., 8.]]), false);
    source
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_eq(&TensorData::from([10., 12.]), false);
}

#[test]
fn mask_scatter_keeps_empty_source_gradient() {
    let device = AutodiffDevice::new();
    let input = TestTensor::<1>::from_data([1., 2.], &device);
    let mask = TestTensorBool::<1>::from_data([false, false], &device);
    let source = TestTensor::<1>::zeros([0], &device).require_grad();

    let grads = input.mask_scatter(mask, source.clone()).sum().backward();

    assert_eq!(source.grad(&grads).unwrap().dims(), [0]);
}
