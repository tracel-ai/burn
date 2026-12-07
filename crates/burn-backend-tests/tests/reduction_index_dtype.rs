//! Device dtype settings are initialized once, so the narrow-index configuration runs
//! in its own process, independently of the default integer tensor suite.

use burn_tensor::{DType, Device, DeviceConfig, Int, IntDType, Tensor, TensorData};

#[test]
fn value_only_reductions_work_with_a_narrow_index_dtype() {
    let mut device = Device::default();
    if !device.supports_dtype(DType::I8) {
        return;
    }
    device
        .configure(DeviceConfig::default().int_dtype(IntDType::I8))
        .unwrap();

    let data: [i32; 129] = core::array::from_fn(|index| index as i32);
    let input = Tensor::<1, Int>::from_data(data, (&device, DType::I32));
    let top = input.topk(129, 0);
    let expected: [i32; 129] = core::array::from_fn(|index| 128 - index as i32);
    top.into_data().assert_eq(&TensorData::from(expected), true);

    let tracked = Tensor::<1>::from_data(data.map(|x| x as f32), &device.autodiff()).require_grad();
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
