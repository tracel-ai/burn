use super::*;
use burn_tensor::Tolerance;
use burn_tensor::{DType, TensorData};

#[test]
fn should_diff_recip() {
    let data = TensorData::from([2.0, 5.0, 0.4]);

    let tensor = TestTensor::<1>::from_data(data, &AutodiffDevice::new()).require_grad();
    let tensor_out = tensor.clone().recip();

    let grads = tensor_out.backward();
    let grad = tensor.grad(&grads).unwrap();

    tensor_out
        .into_data()
        .assert_eq(&TensorData::from([0.5, 0.2, 2.5]), false);
    grad.to_data().assert_approx_eq::<FloatElem>(
        &TensorData::from([-0.25, -0.04, -6.25]),
        Tolerance::default(),
    );
}

#[test]
#[cfg_attr(
    all(target_os = "macos", feature = "wgpu-msl", feature = "fusion"),
    ignore = "Fused MSL can reassociate divisions and overflow the squared f16 denominator"
)]
fn should_diff_recip_f16_where_the_square_overflows() {
    let device = AutodiffDevice::new();
    if !device.supports_dtype(DType::F16) {
        return;
    }
    let options = (&device, DType::F16);
    // In f16, x² overflows for every input. Squaring 1/x first also loses
    // precision at 4000 and rounds to zero at 8192, despite a normal gradient.
    let tensor =
        TestTensor::<1>::from_data([-8192.0, -4000.0, 300.0, 4000.0], options).require_grad();
    let upstream = TestTensor::<1>::from_data([8192.0, 1000.0, 1000.0, 1000.0], options);
    let grads = (tensor.clone().recip() * upstream).sum().backward();

    let grad = tensor.grad(&grads).unwrap();
    assert_eq!(grad.dtype(), DType::F16);
    grad.into_data().assert_approx_eq::<f32>(
        &TensorData::from([-1.0 / 8192.0, -6.25e-5, -1.1111111e-2, -6.25e-5]),
        Tolerance::relative(1e-2),
    );
}
