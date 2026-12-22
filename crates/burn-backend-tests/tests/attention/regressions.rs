#[cfg(feature = "cube")]
use burn_backend::ops::ModuleOps;
#[cfg(feature = "cube")]
use burn_dispatch::Dispatch;
#[cfg(feature = "cube")]
use burn_tensor::Tolerance;
#[cfg(feature = "flex")]
use burn_tensor::module::attention;
use burn_tensor::{Tensor, TensorData};

#[cfg(feature = "flex")]
#[test]
fn flex_attention_value_gradient_for_large_equal_scores() {
    let device = burn_tensor::Device::flex().autodiff();
    let q = Tensor::<4>::from_data([[[[1.0f32]]]], (&device, burn_tensor::DType::F32));
    let k = Tensor::<4>::from_data([[[[1e8f32], [1e8]]]], (&device, burn_tensor::DType::F32));
    let v = Tensor::<4>::from_data([[[[0.0f32], [1.0]]]], (&device, burn_tensor::DType::F32))
        .require_grad();
    let grads = attention(q, k, v.clone(), None, None, None, Default::default()).backward();
    v.grad(&grads)
        .unwrap()
        .into_data()
        .assert_eq(&TensorData::from([[[[0.5f32], [0.5]]]]), false);
}

#[cfg(feature = "cube")]
#[test]
fn native_attention_differentiates_a_value_gradient_through_tracked_keys() {
    use burn_backend::{AutodiffBackend, ops::FloatTensorOps};
    use burn_dispatch::backends::Autodiff;
    type Outer = Autodiff<Dispatch>;

    let device = burn_tensor::Device::default();
    let query =
        Tensor::<4>::from_data([[[[1.0f32]]]], (&device, burn_tensor::DType::F32)).into_dispatch();
    if !Dispatch::has_attention_backward_for(&query) {
        return;
    }
    let keys = Tensor::<4>::from_data(
        [[[[1e8f32], [1e8]]]],
        (&device.clone().autodiff(), burn_tensor::DType::F32),
    )
    .require_grad()
    .into_dispatch();
    let values = Tensor::<4>::from_data([[[[0.0f32], [1.0]]]], (&device, burn_tensor::DType::F32))
        .into_dispatch();
    let values = Outer::from_inner(values).require_grad();
    let output = Outer::attention(
        Outer::from_inner(query),
        Outer::from_inner(keys.clone()),
        values.clone(),
        None,
        None,
        None,
        Default::default(),
    );
    let first = Outer::grad(&values, &Outer::backward(output)).unwrap();
    let weight = Tensor::<4>::from_data([[[[1.0f32], [0.0]]]], (&device, burn_tensor::DType::F32))
        .into_dispatch();
    let grad = Dispatch::backward(Dispatch::float_mul(first, weight));
    let mixed = Dispatch::grad(&keys, &grad).unwrap();
    Tensor::<4>::from_dispatch(mixed)
        .into_data()
        .assert_approx_eq::<f32>(
            &TensorData::from([[[[0.25f32], [-0.25]]]]),
            Tolerance::default(),
        );
}
