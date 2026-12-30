//! Device dtype settings are initialized once, so the narrow-index configuration runs
//! in its own process, independently of the default integer tensor suite.

use burn_tensor::{
    DType, Device, Int, IntDType, Tensor, TensorData, Tolerance, activation::log_softmax,
};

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
fn log_softmax_works_with_a_narrow_index_dtype() {
    // Protects against storing the maximum's position, 128, in the configured I8.
    let Some(device) = narrow_index_device() else {
        return;
    };
    let mut data = [0.0f32; 129];
    data[128] = 3.0;
    let tolerance = Tolerance::<f32>::relative(1e-4);

    let output = log_softmax(Tensor::<1>::from_data(data, &device), 0);
    let mut expected = [-4.99779f32; 129];
    expected[128] = -1.99779;
    output
        .into_data()
        .assert_approx_eq(&TensorData::from(expected), tolerance);

    let tracked = Tensor::<1>::from_data(data, &device.autodiff()).require_grad();
    let grads = log_softmax(tracked.clone(), 0)
        .narrow(0, 128, 1)
        .sum()
        .backward();
    let mut expected_grad = [-0.006752854f32; 129];
    expected_grad[128] = 0.8643653;
    tracked
        .grad(&grads)
        .unwrap()
        .into_data()
        .assert_approx_eq(&TensorData::from(expected_grad), tolerance);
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
