//! Tests of what a device answers about itself: its description, its capabilities, and its
//! measurements. Run with the `remote` feature, the server answers them.

#![cfg(any(feature = "cube", feature = "remote"))]

extern crate alloc;

pub type FloatElem = f32;
#[allow(unused)]
pub type IntElem = i32;

#[path = "common/backend.rs"]
mod backend;

use backend::*;
use burn_tensor::{Device, MatmulTile, MemoryAccess, PeakKey};
use serial_test::serial;

/// A device on a runtime with a driver describes itself without being opened.
#[test]
fn a_device_describes_itself() {
    let device = Device::default();

    // WGPU's default selector has no description until an adapter is named explicitly.
    #[cfg(feature = "wgpu")]
    let device = match device.as_dispatch() {
        burn_dispatch::DispatchDevice::Cube(burn_dispatch::devices::CubeDevice::Wgpu(_)) => {
            Device::enumerate(burn_tensor::DeviceType::Wgpu)
                .into_iter()
                .next()
                .expect("a WGPU adapter is available")
        }
        _ => device,
    };

    let description = device
        .description()
        .expect("the driver describes the device");

    assert!(!description.name.is_empty(), "{description:?}");
}

/// WGPU chooses the default adapter when opening a client, so a driver-only query has no name.
#[cfg(feature = "wgpu")]
#[test]
fn the_default_wgpu_selector_has_no_description() {
    let device = Device::wgpu(burn_tensor::DeviceKind::DefaultDevice);

    assert!(device.description().is_none());
}

/// The counters answer, whichever of them the card keeps: a figure is a reading or nothing,
/// never a failure.
#[test]
fn a_telemetry_reading_answers() {
    let device = Device::default();

    let telemetry = device.measure_telemetry();

    if let Some(busy) = telemetry.busy_percent {
        assert!((0.0..=100.0).contains(&busy), "{telemetry:?}");
    }
}

/// The allocator reports the bytes of a live tensor. Serialize with the cleanup test so its
/// temporary allocations cannot disappear between the two readings.
#[test]
#[serial(memory)]
fn the_memory_report_holds_a_live_tensor() {
    let device = Device::default();
    device.sync().unwrap();
    let before = device
        .measure_memory()
        .expect("the allocator reports")
        .usage;

    let kept = TestTensor::<2>::ones([256, 256], &device);
    device.sync().unwrap();
    let after = device
        .measure_memory()
        .expect("the allocator reports")
        .usage;

    assert!(
        after.bytes_in_use >= before.bytes_in_use + 256 * 256 * 4,
        "{before:?} then {after:?}"
    );
    core::mem::drop(kept);
}

/// A cleanup gives back what a tensor held once it is dropped, even while its drop waits behind
/// work still queued on its stream: no sync comes first.
#[test]
#[serial(memory)]
fn a_cleanup_gives_back_a_tensor_dropped_behind_queued_work() {
    let device = Device::default();
    device.sync().unwrap();
    device.memory_cleanup();
    let before = device
        .measure_memory()
        .expect("the allocator reports")
        .usage;

    let dropped = TestTensor::<2>::ones([2048, 2048], &device) * 2.0;
    device.sync().unwrap();
    let queued = TestTensor::<1>::ones([16], &device) * 3.0;
    core::mem::drop(dropped);
    device.memory_cleanup();
    let after = device
        .measure_memory()
        .expect("the allocator reports")
        .usage;

    assert!(
        after.bytes_reserved < before.bytes_reserved + 2048 * 2048 * 4,
        "{before:?} then {after:?}"
    );
    core::mem::drop(queued);
}

/// A cubecl device states what it can do: who it is, and what its kernels compile for. A
/// remote device states its server's device, without the card.
#[cfg(feature = "cube")]
#[test]
fn a_cubecl_device_states_its_capabilities() {
    let device = Device::default();

    let capabilities = device
        .capabilities()
        .expect("a cubecl device has capabilities");

    assert!(!capabilities.properties.identity.fingerprint.is_empty());
    #[cfg(feature = "remote")]
    if let burn_dispatch::DispatchDevice::Remote(_) = device.as_dispatch() {
        assert_eq!(capabilities.properties.identity.physical, None);
    }
}

/// A cubecl device names the one hardware its measurements hold for, as its own client does. A
/// remote device names its server's.
#[cfg(feature = "cube")]
#[test]
fn a_cubecl_device_names_its_hardware() {
    let device = Device::default();

    let hardware = device.hardware_identities();

    assert_eq!(hardware.len(), 1, "{hardware:?}");
    assert!(!hardware[0].is_empty());
    if let burn_dispatch::DispatchDevice::Cube(local) = device.as_dispatch() {
        assert_eq!(hardware[0], local.client().hardware_identity().to_string());
    }
}

/// Populate the shared throughput cache before running the correctness suites.
/// Run after process startup so CUDA can use LLVM's initialized runtime.
#[cfg(all(feature = "cube", feature = "shared-environment"))]
#[test]
#[ignore = "run separately by xtask before GPU correctness tests"]
fn measure_device_peaks() {
    Device::default().measure_device_peaks();
}

/// Every key is answered, in order: a peak, or why there is none — a matrix tile no hardware
/// implements is unsupported rather than a failure of the others.
#[test]
#[ignore = "launches throughput probes, which saturate the device"]
fn every_peak_key_is_answered_in_order() {
    let device = Device::default();
    let keys = [
        PeakKey::Launch,
        PeakKey::Memory(MemoryAccess::Read),
        PeakKey::Matmul {
            dtype: burn_tensor::DType::F16,
            accumulator: burn_tensor::DType::F32,
            tile: MatmulTile { m: 3, n: 5, k: 7 },
        },
    ];

    let peaks = device.measure_peaks(&keys);

    assert_eq!(peaks.len(), keys.len());
    assert!(peaks[2].is_err(), "{peaks:?}");
}

#[test]
fn a_local_device_runs_no_host_link_probe() {
    let device = Device::default();
    #[cfg(feature = "remote")]
    if let burn_dispatch::DispatchDevice::Remote(_) = device.as_dispatch() {
        return;
    }

    let peaks = device.measure_host_link(burn_tensor::HostTransfer::Upload, &[4096]);

    assert_eq!(peaks, [Err(burn_tensor::PeakError::Unsupported)]);
}

#[test]
fn a_device_has_no_link_to_itself() {
    let device = Device::default();

    assert_eq!(
        device.measure_link(&device, &[4096]),
        [Err(burn_tensor::PeakError::Unsupported)]
    );
}
