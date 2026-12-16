//! Import operands from the execution device while tracing a single Rust call. Only symbolic
//! tensors reach the user function. Hardware recording happens later, outside this scope.

use super::{GraphTensors, GraphValue};
use crate::{
    Device, DeviceConfig, DeviceSettings, ExecutionError, TensorId,
    bridge::{BridgeKind, BridgeTensor},
};
use burn_backend::TensorMetadata;
use burn_capture::CaptureDevice;
use burn_dispatch::{
    BackendTensor, DispatchDevice, DispatchTensor, DispatchTensorKind,
    inference::{InferencePlan, placeholder},
};
use std::cell::RefCell;

struct Trace {
    target: Device,
    recorder: CaptureDevice,
    inputs: Vec<TensorId>,
    weights: Vec<DispatchTensor>,
}

thread_local! {
    // Capture device IDs are finite and settings are immutable. Reuse the device across
    // independent scopes on this thread, with one recorder for each set of defaults.
    static RECORDERS: RefCell<Vec<(DeviceSettings, CaptureDevice)>> = const { RefCell::new(Vec::new()) };
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

fn recorder(settings: DeviceSettings) -> CaptureDevice {
    RECORDERS.with_borrow_mut(|devices| {
        if let Some((_, device)) = devices.iter().find(|(defaults, _)| *defaults == settings) {
            return *device;
        }
        let device = CaptureDevice::default();
        devices.push((settings, device));
        device
    })
}

struct Scope;

impl Scope {
    fn enter(trace: Trace) -> Self {
        TRACE.with_borrow_mut(|active| {
            assert!(active.is_none(), "Nested inference capture is unsupported");
            *active = Some(trace);
        });
        Self
    }

    fn finish(self) -> Trace {
        TRACE.take().unwrap()
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        TRACE.take();
    }
}

impl Trace {
    fn bind(&mut self, tensor: &DispatchTensor) -> DispatchTensor {
        let (id, input) = placeholder(&self.recorder, tensor);
        self.inputs.push(id);
        input
    }

    fn import(&mut self, tensor: DispatchTensor) -> DispatchTensor {
        if matches!(tensor.kind, DispatchTensorKind::Capture(_)) {
            return tensor;
        }
        let device = Device::new(tensor.device());
        assert!(
            device == self.target && !device.is_autodiff(),
            "capture_fn expected an inference operand on {:?}, got {device:?}",
            self.target
        );
        let weight = self.bind(&tensor);
        self.weights.push(tensor);
        weight
    }
}

// Device checks on mixed expressions (a symbolic input multiplied by real weights)
// must see the same device as the operation that follows.
pub(crate) fn device(device: Device) -> Device {
    TRACE.with_borrow(|trace| match trace {
        Some(trace) if trace.target == device && !device.is_autodiff() => {
            Device::new(DispatchDevice::Capture(trace.recorder))
        }
        _ => device,
    })
}

pub(crate) fn import(tensor: DispatchTensor) -> DispatchTensor {
    TRACE.with_borrow_mut(|trace| match trace {
        Some(trace) => trace.import(tensor),
        None => tensor,
    })
}

pub(super) struct Traced {
    pub plan: InferencePlan,
    pub outputs: Vec<(BridgeKind, usize)>,
}

pub(super) fn record<I: GraphValue, O: GraphValue>(
    target: &Device,
    inputs: &GraphTensors,
    f: impl FnOnce(I) -> O,
) -> Result<Traced, ExecutionError> {
    let settings = target.settings();
    let recorder = recorder(settings);
    let mut outputs = Vec::new();
    let mut weights = Vec::new();
    let captured = recorder
        .capture_scope(|scope| {
            let mut device = Device::new(DispatchDevice::Capture(recorder));
            let defaults = device.settings();
            if defaults.float_dtype != settings.float_dtype
                || defaults.int_dtype != settings.int_dtype
                || defaults.bool_dtype != settings.bool_dtype
            {
                device
                    .configure(
                        DeviceConfig::default()
                            .float_dtype(settings.float_dtype)
                            .int_dtype(settings.int_dtype)
                            .bool_dtype(settings.bool_dtype),
                    )
                    .expect("the capture device accepts the inference device defaults");
            }

            let mut trace = Trace {
                target: target.clone(),
                recorder,
                inputs: vec![],
                weights: vec![],
            };
            let symbolic = GraphTensors(
                inputs
                    .0
                    .iter()
                    .map(|leaf| {
                        BridgeTensor::from_parts(leaf.kind(), trace.bind(leaf.as_dispatch()))
                    })
                    .collect(),
            );
            let guard = Scope::enter(trace);
            let result = GraphTensors::collect(f(symbolic.unpack()));
            let ids = output_ids(result, &mut outputs);
            let trace = guard.finish();
            weights = trace.weights;
            scope.complete(trace.inputs, ids)
        })
        .map_err(|e| ExecutionError::with_context(e.to_string()))?;
    let plan = InferencePlan::new(target.as_dispatch().clone(), captured, weights)?;
    Ok(Traced { plan, outputs })
}

// Repeated outputs share one IR boundary, but keep all their positions in the return value.
fn output_ids(result: GraphTensors, outputs: &mut Vec<(BridgeKind, usize)>) -> Vec<TensorId> {
    let mut ids = Vec::new();
    for leaf in result.0 {
        let (kind, tensor) = leaf.into_parts();
        #[allow(irrefutable_let_patterns)]
        let DispatchTensorKind::Capture(tensor) = tensor.kind else {
            unreachable!("every output was imported")
        };
        let id = match tensor {
            BackendTensor::Float(t) | BackendTensor::Int(t) | BackendTensor::Bool(t) => t.id(),
            BackendTensor::Quantized(_) => {
                panic!("Quantized graph outputs are unsupported")
            }
        };
        let index = ids
            .iter()
            .position(|&existing| existing == id)
            .unwrap_or_else(|| {
                ids.push(id);
                ids.len() - 1
            });
        outputs.push((kind, index));
    }
    ids
}
