use burn_backend::{
    FloatDType, Shape, TensorMetadata,
    ops::{FloatTensorOps, QTensorOps},
};
use burn_cubecl::{Cube, CubeBackend, tensor::CubeTensor};
use burn_tensor::{Bool, DType, Device, Int, Tensor, TensorData, quantization::QuantScheme};

fn int_operand() -> CubeTensor {
    let tensor =
        Tensor::<2, Int>::from_data([[1u32, 7], [42, 9]], (&Device::default(), DType::U32))
            .try_into_primitive::<Cube>()
            .unwrap();
    tensor
        .client
        .clone()
        .resolve_tensor_int::<CubeBackend>(tensor)
        .unwrap()
}

fn float_operand() -> CubeTensor {
    let tensor = Tensor::<1>::from_data([1.0f32, -2.5], &Device::default())
        .try_into_primitive::<Cube>()
        .unwrap();
    tensor
        .client
        .clone()
        .resolve_tensor_float::<CubeBackend>(tensor)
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
        .resolve_tensor_bool::<CubeBackend>(tensor)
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

#[test]
fn a_backend_quantized_tensor_is_an_operand_of_fused_operations() {
    let scheme = QuantScheme::default();
    let source = Tensor::<1>::from_data([1.0f32, -2.5, 0.5, 4.0], &Device::default());
    let expected = (source.clone().quantize_dynamic(&scheme).dequantize() + 1.0).into_data();

    let raw = source.try_into_primitive::<Cube>().unwrap();
    let raw = raw
        .client
        .clone()
        .resolve_tensor_float::<CubeBackend>(raw)
        .unwrap();
    let raw_quantized = CubeBackend::quantize_dynamic(raw, &scheme);

    let quantized = Cube::quantized_from_backend(raw_quantized);
    let dequantized =
        Tensor::<1>::from_primitive::<Cube>(Cube::dequantize(quantized, FloatDType::F32));
    (dequantized + 1.0).into_data().assert_eq(&expected, true);
}

#[test]
#[should_panic(expected = "a quantized tensor holds QFloat")]
fn a_backend_float_tensor_is_no_quantized_tensor() {
    Cube::quantized_from_backend(float_operand());
}

#[test]
fn a_view_of_a_read_only_backend_tensor_stays_read_only() {
    let raw = Tensor::<2>::from_data([[1.0f32, 2.0], [3.0, 4.0]], &Device::default())
        .try_into_primitive::<Cube>()
        .unwrap();
    let raw = raw
        .client
        .clone()
        .resolve_tensor_float::<CubeBackend>(raw)
        .unwrap();
    let shared = raw.clone();
    assert!(!raw.can_mut());

    let tensor = Cube::float_from_backend(raw);
    drop(shared);

    let swapped = Cube::float_swap_dims(tensor, 0, 1);
    let reshaped = Cube::float_reshape(swapped, Shape::new([4]));
    assert!(!reshaped.can_mut());
}
