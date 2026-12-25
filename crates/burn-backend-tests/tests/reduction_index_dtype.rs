//! Device dtype settings are initialized once, so the narrow-index configuration runs
//! in its own process, independently of the default integer tensor suite.

use burn_tensor::{DType, Device, Int, IntDType, Tensor, TensorData};

#[ctor::ctor(unsafe)]
fn init_narrow_index_device() {
    if let Some(mut device) = narrow_index_device() {
        device.configure(IntDType::I8).unwrap();
    }
}

fn narrow_index_device() -> Option<Device> {
    let device = Device::default();
    device.supports_dtype(DType::I8).then_some(device)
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
fn one_hot_fill_works_with_more_classes_than_the_index_dtype_holds() {
    let Some(device) = narrow_index_device() else {
        return;
    };
    let indices = Tensor::<1, Int>::from_data([199, -1, 200], (&device, DType::I32));
    let last_class = indices
        .one_hot_fill::<2>(200, 5.0, 1.0, 1)
        .slice([0..3, 199..200]);
    last_class
        .into_data()
        .assert_eq(&TensorData::from([[5i32], [5], [1]]), true);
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

#[test]
fn mask_scatter_widens_flat_indices_beyond_the_default_dtype() {
    let Some(device) = narrow_index_device() else {
        return;
    };
    let input = Tensor::<1>::zeros([129], &device);
    let mut mask = [false; 129];
    mask[128] = true;
    let mask = Tensor::<1, burn_tensor::Bool>::from_data(mask, &device);
    let source = Tensor::<1>::from_data([7.], &device);

    let mut expected = [0f32; 129];
    expected[128] = 7.;
    input
        .mask_scatter(mask, source)
        .into_data()
        .assert_eq(&TensorData::from(expected), true);
}
