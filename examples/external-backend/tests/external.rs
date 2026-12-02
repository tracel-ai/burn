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

#[cfg(feature = "custom-ops")]
mod extensions {
    use super::*;
    use burn::{
        backend::{Backend, Dispatch, backend_extension, ops::FloatTensorOps, tensor::FloatTensor},
        tensor::CustomOpRegistry,
    };

    #[backend_extension(Fusion, External)]
    pub trait Square: Backend {
        #[fusion(dtype = x, shape = x)]
        fn square(x: FloatTensor<Self>) -> FloatTensor<Self>;
    }

    impl Square for Flex {
        fn square(x: FloatTensor<Self>) -> FloatTensor<Self> {
            Self::float_mul(x.clone(), x)
        }
    }

    fn square(device: &Device) -> Tensor<1> {
        let x = Tensor::<1>::from_floats([-2.0, 3.0], device);
        Tensor::from_dispatch(Dispatch::square(x.into_dispatch()))
    }

    #[test]
    fn custom_handlers_are_scoped_to_their_device() {
        let mut handlers = CustomOpRegistry::<Flex>::new();
        SquareHandlers::register(&mut handlers);
        let device = Device::external_with_ops::<Flex>(FlexDevice, handlers).unwrap();
        let other = Device::external::<Flex>(FlexDevice).unwrap();

        assert_eq!(
            square(&device).try_into_vec_as::<f32>().unwrap(),
            [4.0, 9.0]
        );
        let error = square(&other).try_into_data().unwrap_err();
        assert!(error.to_string().contains("square"), "{error}");
    }
}
