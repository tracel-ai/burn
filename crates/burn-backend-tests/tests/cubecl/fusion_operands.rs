use burn_backend::{
    DType, DeviceOps, Scalar, TensorData,
    ops::{BoolTensorOps, FloatTensorOps, IntTensorOps},
};
use burn_cubecl::{CubeBackend, CubeDevice, ops::into_data_sync};
use burn_dispatch::DispatchDevice;
use burn_fusion::Fusion;

type Fused = Fusion<CubeBackend>;

fn cube_device() -> CubeDevice {
    let device = burn_tensor::Device::default();
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        panic!("the fusion operand tests require a CubeCL device");
    };
    cube.clone()
}

#[test]
fn a_backend_int_tensor_is_an_operand_of_fused_operations() {
    let device = cube_device();
    let tensor = CubeBackend::int_from_data(TensorData::from([[1u32, 7], [42, 9]]), &device);

    let added = Fused::int_add_scalar(Fused::int_from_backend(tensor), Scalar::from(1u32));
    let read = added
        .client
        .clone()
        .resolve_tensor_int::<CubeBackend>(added)
        .unwrap();

    into_data_sync(read).assert_eq(&TensorData::from([[2u32, 8], [43, 10]]), true);
}

#[test]
#[should_panic(expected = "an int tensor holds integers")]
fn a_backend_float_tensor_is_no_int_tensor() {
    let device = cube_device();
    let tensor = CubeBackend::float_from_data(TensorData::from([1.0f32, 2.0]), &device);

    Fused::int_from_backend(tensor);
}

#[test]
fn a_backend_float_tensor_is_an_operand_of_fused_operations() {
    let device = cube_device();
    let tensor = CubeBackend::float_from_data(TensorData::from([1.0f32, -2.5]), &device);

    let added = Fused::float_add_scalar(Fused::float_from_backend(tensor), Scalar::from(1.0f32));
    let read = added
        .client
        .clone()
        .resolve_tensor_float::<CubeBackend>(added)
        .unwrap();

    into_data_sync(read).assert_eq(&TensorData::from([2.0f32, -1.5]), true);
}

#[test]
#[should_panic(expected = "a float tensor holds floats")]
fn a_backend_int_tensor_is_no_float_tensor() {
    let device = cube_device();
    let tensor = CubeBackend::int_from_data(TensorData::from([1u32, 2]), &device);

    Fused::float_from_backend(tensor);
}

#[test]
fn a_backend_bool_tensor_is_an_operand_of_fused_operations() {
    let device = cube_device();
    let bools = DType::from(device.defaults().bool_dtype);
    let data = TensorData::from([true, false]).convert_dtype(bools);
    let tensor = CubeBackend::bool_from_data(data, &device);

    let negated = Fused::bool_not(Fused::bool_from_backend(tensor));
    let read = negated
        .client
        .clone()
        .resolve_tensor_bool::<CubeBackend>(negated)
        .unwrap();

    into_data_sync(read).assert_eq(&TensorData::from([false, true]).convert_dtype(bools), true);
}

#[test]
#[should_panic(expected = "a bool tensor holds booleans")]
fn a_backend_int_tensor_is_no_bool_tensor() {
    let device = cube_device();
    let tensor = CubeBackend::int_from_data(TensorData::from([1u32, 0]), &device);

    Fused::bool_from_backend(tensor);
}
