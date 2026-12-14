use super::*;
use burn_tensor::{TensorData, Tolerance};

#[test]
fn should_diff_expm1() {
    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data([[1.0, 7.0], [-2.0, -3.0]], &device).require_grad();
    let tensor_2 = TestTensor::<2>::from_data([[0.0, -1.0], [2.0, 0.5]], &device).require_grad();

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone().expm1());
    let grads = tensor_3.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    let tolerance = Tolerance::default().set_half_precision_relative(1e-3);
    let expected_1 = TensorData::from([[-0.63212055, 7.0377774], [-0.63212055, 7.0377774]]);
    grad_1
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected_1, tolerance);

    let expected_2 = TensorData::from([[-1.0, -0.36787945], [29.556225, 6.594885]]);
    grad_2
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected_2, tolerance);
}
