//! Device dtype settings are initialized once, so the narrow-index configuration runs
//! in its own process, independently of the default integer tensor suite.

use burn_tensor::{DType, Device, DeviceConfig, Int, IntDType, Tensor, TensorData};
use std::sync::OnceLock;

fn narrow_index_device() -> Option<Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            let mut device = Device::default();
            if !device.supports_dtype(DType::I8) {
                return None;
            }
            device
                .configure(DeviceConfig::default().int_dtype(IntDType::I8))
                .unwrap();
            Some(device)
        })
        .clone()
}

#[test]
fn int_topk_works_with_a_narrow_index_dtype() {
    let Some(device) = narrow_index_device() else {
        return;
    };
    let data: [i32; 129] = core::array::from_fn(|index| index as i32);
    let input = Tensor::<1, Int>::from_data(data, (&device, DType::I32));
    let top = input.topk(129, 0);
    let expected: [i32; 129] = core::array::from_fn(|index| 128 - index as i32);
    top.into_data().assert_eq(&TensorData::from(expected), true);
}

#[test]
fn max_dim_backward_works_with_a_narrow_index_dtype() {
    let Some(device) = narrow_index_device() else {
        return;
    };
    let data: [f32; 129] = core::array::from_fn(|index| index as f32);
    let tracked = Tensor::<1>::from_data(data, &device.autodiff()).require_grad();
    let maximum = tracked.clone().max_dim(0);
    let grads = maximum.backward();
    let mut expected_grad = [0f32; 129];
    expected_grad[128] = 1.0;
    tracked
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_eq(&TensorData::from(expected_grad), true);
}

#[test]
fn topk_backward_works_with_a_narrow_index_dtype() {
    let Some(device) = narrow_index_device() else {
        return;
    };
    let device = device.autodiff();
    let mut data = [0.0f32; 129];
    data[128] = 9.0;
    data[7] = 5.0;
    let tracked = Tensor::<1>::from_data(data, &device).require_grad();
    let weights = Tensor::<1>::from_data([2.0, 3.0], &device);
    let grads = tracked.clone().topk(2, 0).mul(weights).backward();

    let mut expected_grad = [0.0f32; 129];
    expected_grad[128] = 2.0;
    expected_grad[7] = 3.0;
    tracked
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_eq(&TensorData::from(expected_grad), true);
}
