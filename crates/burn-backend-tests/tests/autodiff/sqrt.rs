use super::*;
#[cfg(feature = "wgpu")]
use burn_dispatch::{DispatchDevice, devices::CubeDevice};
use burn_tensor::{DType, TensorData, Tolerance};

#[test]
fn should_diff_sqrt() {
    let data_1 = TensorData::from([[0.0, 1.0], [3.0, 4.0]]);
    let data_2 = TensorData::from([[6.0, 7.0], [9.0, 10.0]]);

    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::from_data(data_2, &device).require_grad();

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone().sqrt());
    let tensor_4 = tensor_3.matmul(tensor_2.clone());
    let grads = tensor_4.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    let tolerance = Tolerance::default().set_half_precision_relative(1e-3);
    let expected = TensorData::from([[82.112640, 99.083275], [82.112640, 99.083275]]);
    grad_1
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);

    let expected = TensorData::from([[30.309311, 33.120457], [34.581974, 38.769463]]);
    grad_2
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}

#[test]
fn should_diff_sqrt_signed_zero() {
    let device = AutodiffDevice::new();
    for dtype in [DType::F32, DType::F16, DType::F64] {
        if !device.supports_dtype(dtype) {
            continue;
        }
        let input =
            TestTensor::<1>::from_data([0.0f32, -0.0, 4.0], (&device, dtype)).require_grad();
        let output = input.clone().sqrt();
        let mut grads = output.backward();
        let grad = input.grad_remove(&mut grads).unwrap().into_data();
        let values = grad.try_into_vec_as::<f64>().unwrap();

        assert_eq!(values[0], f64::INFINITY, "{dtype:?}");
        assert!((values[2] - 0.25).abs() < 1e-6, "{dtype:?}");

        // Without signed-zero preservation, a Vulkan shader may return +0 for f64 sqrt(-0).
        #[cfg(feature = "wgpu")]
        if dtype == DType::F64
            && values[1] == f64::INFINITY
            && let DispatchDevice::Cube(CubeDevice::Wgpu(_)) = device.as_dispatch().clone().inner()
        {
            let root = output.into_data().as_slice::<f64>().unwrap()[1];
            assert_eq!(root.to_bits(), 0.0f64.to_bits(), "sqrt(-0) = {root}");
            continue;
        }
        assert_eq!(values[1], f64::NEG_INFINITY, "{dtype:?}");
    }
}
