//! Tensor programs on a card that is only described: their kernels are launched and none runs,
//! so reading a result is an error.
//!
//! The execution observer is process-wide, so the tests are `#[serial]`.

#![cfg(feature = "described")]

use std::sync::{Arc, Mutex};

use burn_cubecl::CubeDevice;
use burn_cubecl::cubecl::client::Client;
use burn_cubecl::cubecl::described::CardReport;
use burn_cubecl::cubecl::ir::devices::{Codegen, hip::HipDeviceReport};
use burn_cubecl::cubecl::logging::{
    Execution, ExecutionKind, ExecutionObservation, ExecutionObserver,
};
use burn_tensor::module::attention;
use burn_tensor::ops::AttentionModuleOptions;
use burn_tensor::quantization::{BlockScale, QuantStore, QuantValue, ScaleDtype};
use burn_tensor::{DType, Device, Tensor, TensorData};
use serial_test::serial;

/// An AMD Radeon AI PRO R9700.
fn r9700() -> CubeDevice {
    let report = HipDeviceReport {
        arch_name: "gfx1201".into(),
        name: "AMD Radeon AI PRO R9700".into(),
        memory_bytes: 32 << 30,
        plane_lane_count: 32,
        multiprocessor_count: Some(32),
        max_shared_memory_bytes: 64 << 10,
        max_cube_count: (2_147_483_647, 65535, 65535),
        max_cube_unit_count: 1024,
        max_cube_dim: (1024, 1024, 1024),
        alignment_bytes: 256,
        integrated: false,
        host_memory_import: true,
        physical: None,
    };

    let report = CardReport::Hip {
        report,
        codegen: Codegen::Llvm,
    };
    CubeDevice::described(report, None).expect("the report should describe a card")
}

/// Hears the kernels launched on one device.
struct Launches {
    client: Client,
    names: Mutex<Vec<&'static str>>,
}

impl ExecutionObserver for Launches {
    fn observe(&self, execution: &Execution) {
        if let ExecutionKind::Kernel { place, name, .. } = &execution.kind
            && place.service == self.client.service_id()
        {
            self.names.lock().unwrap().push(*name);
        }
    }
}

/// The result of `program` on `card`, and the kernels it launched there.
fn launched<const D: usize>(
    card: &CubeDevice,
    device: &Device,
    program: impl FnOnce() -> Tensor<D>,
) -> (Tensor<D>, Vec<&'static str>) {
    // What the inputs still have pending is not the program's.
    device.sync().expect("the inputs should be accepted");
    let launches = Arc::new(Launches {
        client: card.client(),
        names: Mutex::default(),
    });

    let watching = ExecutionObservation::new(launches.clone());
    let output = program();
    device.sync().expect("no launch should be refused");
    drop(watching);

    let names = launches.names.lock().unwrap().clone();
    (output, names)
}

fn zeros<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
    let data = TensorData::new(vec![0.0f32; shape.iter().product()], shape);

    Tensor::from_data(data, device)
}

#[test]
#[serial]
fn a_float_matmul_launches_and_its_result_is_unreadable() {
    let card = r9700();
    let device = Device::new(card.clone());
    let lhs = zeros([64, 128], &device);
    let rhs = zeros([128, 64], &device);

    let (output, kernels) = launched(&card, &device, || lhs.matmul(rhs));

    assert!(!kernels.is_empty());
    assert!(output.try_into_data().is_err());
}

#[test]
#[serial]
fn an_nvfp4_matmul_launches_and_its_result_is_unreadable() {
    let card = r9700();
    let device = Device::new(card.clone());
    let scheme = device
        .settings()
        .quantization
        .scheme
        .with_value(QuantValue::E2M1)
        .with_levels([
            BlockScale::per_block([16], ScaleDtype::UE4M3),
            BlockScale::per_tensor(ScaleDtype::F32),
        ])
        .with_store(QuantStore::PackedU32(0));
    assert!(device.supports_dtype(DType::QFloat(scheme)));
    let lhs = zeros([48, 64], &device);
    let rhs = zeros([64, 64], &device).quantize_dynamic(&scheme);

    let (output, kernels) = launched(&card, &device, || lhs.matmul(rhs));

    assert!(!kernels.is_empty());
    assert!(output.try_into_data().is_err());
}

#[test]
#[serial]
fn an_attention_launches_and_its_result_is_unreadable() {
    let card = r9700();
    let device = Device::new(card.clone());
    let query = zeros([1, 4, 64, 64], &device);
    let key = zeros([1, 4, 64, 64], &device);
    let value = zeros([1, 4, 64, 64], &device);

    let (output, kernels) = launched(&card, &device, || {
        attention(
            query,
            key,
            value,
            None,
            None,
            None,
            AttentionModuleOptions::default(),
        )
    });

    assert!(!kernels.is_empty());
    assert!(output.try_into_data().is_err());
}

#[test]
#[serial]
fn a_fused_chain_launches_one_kernel_and_its_result_is_unreadable() {
    let card = r9700();
    let device = Device::new(card.clone());
    let input = zeros([64, 64], &device);

    let (output, kernels) = launched(&card, &device, || {
        input.mul_scalar(2.0).add_scalar(1.0).exp()
    });

    assert_eq!(kernels.len(), 1, "{kernels:?}");
    assert!(output.try_into_data().is_err());
}
