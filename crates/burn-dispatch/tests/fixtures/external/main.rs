use burn::{
    backend::{
        Backend, Dispatch, External, backend_extension, ops::FloatTensorOps, tensor::FloatTensor,
    },
    tensor::{Device, Tensor},
};

#[backend_extension(External)]
trait Square: Backend {
    fn square(input: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl Square for External {
    fn square(input: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::float_mul(input.clone(), input)
    }
}

fn main() {
    let device = Device::external(Default::default());
    let input = Tensor::<1>::from_floats([1.0, 2.0], &device) + 1.0;
    let output = Tensor::<1>::from_dispatch(Dispatch::square(input.into_dispatch()));
    assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [4.0, 9.0]);
}
