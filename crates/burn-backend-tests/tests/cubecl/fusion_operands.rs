use burn_backend::tensor::{FloatTensor, IntTensor};
use burn_dispatch::backends::Cube;
use burn_fusion::{Fusion, FusionBackend};
use burn_tensor::{Bool, DType, Device, Int, Tensor, TensorData};

// Dispatch exposes the fused backend. The registration methods take a primitive of its inner backend.
trait InnerBackend {
    type Inner;
}

impl<B: FusionBackend> InnerBackend for Fusion<B> {
    type Inner = B;
}

type Inner = <Cube as InnerBackend>::Inner;

fn int_operand() -> IntTensor<Inner> {
    let tensor =
        Tensor::<2, Int>::from_data([[1u32, 7], [42, 9]], (&Device::default(), DType::U32))
            .try_into_primitive::<Cube>()
            .unwrap();
    tensor
        .client
        .clone()
        .resolve_tensor_int::<Inner>(tensor)
        .unwrap()
}

fn float_operand() -> FloatTensor<Inner> {
    let tensor = Tensor::<1>::from_data([1.0f32, -2.5], &Device::default())
        .try_into_primitive::<Cube>()
        .unwrap();
    tensor
        .client
        .clone()
        .resolve_tensor_float::<Inner>(tensor)
        .unwrap()
}

#[test]
fn a_backend_int_tensor_is_an_operand_of_fused_operations() {
    let tensor = Tensor::<2, Int>::from_primitive::<Cube>(Cube::int_from_backend(int_operand()));
    (tensor + 1)
        .into_data()
        .assert_eq(&TensorData::from([[2u32, 8], [43, 10]]), true);
}

#[test]
#[should_panic(expected = "an int tensor holds integers")]
fn a_backend_float_tensor_is_no_int_tensor() {
    Cube::int_from_backend(float_operand());
}

#[test]
fn a_backend_float_tensor_is_an_operand_of_fused_operations() {
    let tensor = Tensor::<1>::from_primitive::<Cube>(Cube::float_from_backend(float_operand()));
    (tensor + 1.0)
        .into_data()
        .assert_eq(&TensorData::from([2.0f32, -1.5]), true);
}

#[test]
#[should_panic(expected = "a float tensor holds floats")]
fn a_backend_int_tensor_is_no_float_tensor() {
    Cube::float_from_backend(int_operand());
}

#[test]
fn a_backend_bool_tensor_is_an_operand_of_fused_operations() {
    let tensor = Tensor::<1, Bool>::from_data([true, false], &Device::default());
    let dtype = tensor.dtype();
    let tensor = tensor.try_into_primitive::<Cube>().unwrap();
    let raw = tensor
        .client
        .clone()
        .resolve_tensor_bool::<Inner>(tensor)
        .unwrap();
    let tensor = Tensor::<1, Bool>::from_primitive::<Cube>(Cube::bool_from_backend(raw));
    tensor
        .bool_not()
        .into_data()
        .assert_eq(&TensorData::from([false, true]).convert_dtype(dtype), true);
}

#[test]
#[should_panic(expected = "a bool tensor holds booleans")]
fn a_backend_int_tensor_is_no_bool_tensor() {
    Cube::bool_from_backend(int_operand());
}
