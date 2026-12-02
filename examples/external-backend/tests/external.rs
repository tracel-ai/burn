use burn::tensor::{Device, Tensor};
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
