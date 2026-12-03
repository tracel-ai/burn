use burn::tensor::{DType, Device, FloatDType, Tensor};
use burn_flex::{Flex, FlexDevice};

#[test]
fn backward_runs_on_the_external_device() {
    let device = Device::external::<Flex>(FlexDevice).unwrap().autodiff();
    let x = Tensor::<1>::from_floats([-2.0, 3.0], &device).require_grad();
    let y = x.clone() * x.clone();
    let grad = x.grad(&y.sum().backward()).unwrap();
    assert_eq!(grad.device(), device);
    assert_eq!(grad.try_into_vec_as::<f32>().unwrap(), [-4.0, 6.0]);
}

#[test]
fn separate_clients_can_transfer_tensors() {
    let first = Device::external::<Flex>(FlexDevice).unwrap();
    let second = Device::external::<Flex>(FlexDevice).unwrap();
    assert_ne!(first, second);
    let x = Tensor::<1>::from_floats([2.0, 7.0], &first);
    let y = Tensor::<1>::from_floats([3.0, -1.0], &second);
    let output = x.clone().to_device(&second) + y;
    assert_eq!(output.device(), second);
    assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [5.0, 6.0]);
    assert_eq!(x.try_into_vec_as::<f32>().unwrap(), [2.0, 7.0]);
}

#[test]
fn quantized_matmul_uses_the_configured_float_dtype() {
    let mut device = Device::external::<Flex>(FlexDevice).unwrap();
    device.configure(FloatDType::F64).unwrap();
    let scheme = device.settings().quantization.scheme;
    // Its square is not exactly representable in the provider's default f32.
    let x = Tensor::<2>::from_floats([[4097.]], &device).quantize_dynamic(&scheme);
    let value = x.clone().dequantize().into_scalar::<f64>();
    let output = x.clone().matmul(x);
    assert_eq!(output.dtype(), DType::F64);
    assert_eq!(output.into_scalar::<f64>(), value * value);
}
