#![cfg(feature = "std")]

use burn_core as burn;

use burn::tensor::{
    Device, DeviceConfig, Int, IntDType, Tensor, TensorData,
    activation::{log_softmax, softmax},
};
use burn_nn::loss::CrossEntropyLossConfig;

#[test]
fn softmax_and_log_softmax_wide_axis_with_narrow_i8_int_dtype() {
    let mut device = Device::default().autodiff();
    device
        .configure(DeviceConfig::default().int_dtype(IntDType::I8))
        .unwrap();

    // Axis length 129 with maximum at index 128 (> i8::MAX = 127): internal
    // argmax indices must widen past I8 so gather/masking never overflow or panic.
    let mut logits_data = vec![-9.0f32; 129];
    logits_data[128] = 9.0;

    let z = Tensor::<2>::from_data(TensorData::new(logits_data.clone(), [1, 129]), &device)
        .require_grad();
    let log_probs = log_softmax(z.clone(), 1);
    let expected_top = -(128.0 * (-18.0f64).exp()).ln_1p() as f32;
    let got_top = log_probs
        .clone()
        .slice([0..1, 128..129])
        .into_scalar::<f32>();
    assert!(
        (got_top - expected_top).abs() < 1e-9,
        "log_softmax[128] mismatch: got {got_top:e}, expected {expected_top:e}"
    );

    let grads = log_probs.slice([0..1, 128..129]).neg().backward();
    let grad = z
        .grad(&grads)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let p_other = ((-18.0f64).exp() / (1.0 + 128.0 * (-18.0f64).exp())) as f32;
    assert!((grad[128] - (-128.0 * p_other)).abs() < 1e-9);
    assert!((grad[0] - p_other).abs() < 1e-11);

    // Softmax forward + backward on the same wide axis with narrow int_dtype.
    let z_sm = Tensor::<2>::from_data(TensorData::new(logits_data.clone(), [1, 129]), &device)
        .require_grad();
    let probs = softmax(z_sm.clone(), 1);
    let grads_sm = probs.slice([0..1, 128..129]).backward();
    let grad_sm = z_sm
        .grad(&grads_sm)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert!((grad_sm[128] - (128.0 * p_other)).abs() < 1e-9);

    // CrossEntropyLoss forward + backward with explicit I32 target 128.
    let z_ce =
        Tensor::<2>::from_data(TensorData::new(logits_data, [1, 129]), &device).require_grad();
    let targets =
        Tensor::<1, Int>::from_data(TensorData::from([128i32]), (&device, IntDType::I32.into()));
    let loss = CrossEntropyLossConfig::new()
        .init(&device)
        .forward(z_ce.clone(), targets);
    assert!((loss.clone().into_scalar::<f32>() - (-expected_top)).abs() < 1e-9);
    let grads_ce = loss.backward();
    let grad_ce = z_ce
        .grad(&grads_ce)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert!((grad_ce[128] - (-128.0 * p_other)).abs() < 1e-9);
}
