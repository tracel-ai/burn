//! Retain a single eager or symbolic invocation for subsequent device recording.

use super::GraphTensors;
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
    #[cfg(feature = "autodiff")]
    training: bool,
    samples: Vec<Sample>,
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
            assert!(active.is_none(), "Nested graph capture is unsupported");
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
        if matches!(tensor.kind.concrete(), DispatchTensorKind::Capture(_)) {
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

// A training trace binds the result of random_like as an input so planning never
// consumes randomness and replay never reuses the mask from the first update.
struct Sample {
    shape: crate::Shape,
    dtype: crate::FloatDType,
    distribution: crate::Distribution,
}

#[cfg(feature = "autodiff")]
pub(crate) fn random_like(
    tensor: &DispatchTensor,
    distribution: crate::Distribution,
) -> Option<DispatchTensor> {
    use burn_backend::AutodiffBackend;
    TRACE.with_borrow_mut(|active| {
        let trace = active.as_mut()?;
        if !trace.training || !matches!(tensor.kind.concrete(), DispatchTensorKind::Capture(_)) {
            return None;
        }
        let (id, value) = placeholder(&trace.recorder, tensor);
        // Keep user inputs and the trailing state contiguous. Constants follow both.
        trace.inputs.insert(trace.samples.len(), id);
        trace.samples.push(Sample {
            shape: tensor.shape(),
            dtype: tensor.dtype().into(),
            distribution,
        });
        Some(if Device::new(tensor.device()).is_autodiff() {
            burn_dispatch::Dispatch::from_inner(value)
        } else {
            value
        })
    })
}

impl Traced {
    pub(super) fn samples(&self, device: &Device) -> impl Iterator<Item = DispatchTensor> {
        use burn_backend::{Backend, ops::FloatTensorOps};
        use burn_dispatch::Dispatch;
        let device = device.as_dispatch();
        self.samples.iter().map(move |s| {
            Dispatch::float_random(
                s.shape.clone(),
                s.distribution,
                device,
                s.dtype,
                Dispatch::next_random_key(device),
            )
        })
    }

    pub(super) fn distributions(&self) -> impl ExactSizeIterator<Item = crate::Distribution> + '_ {
        self.samples.iter().map(|s| s.distribution)
    }
}

pub(super) struct Traced {
    samples: Vec<Sample>,
    pub plan: Plan,
    pub outputs: Vec<(BridgeKind, usize)>,
}

pub(super) fn record(
    target: &Device,
    inputs: &GraphTensors,
    training: bool,
    f: impl FnOnce(GraphTensors) -> GraphTensors,
) -> Result<Traced, ExecutionError> {
    let settings = target.settings();
    let recorder = recorder(settings);
    let mut outputs = Vec::new();
    let mut weights = Vec::new();
    let mut samples = Vec::new();
    let record = |scope: burn_capture::CaptureScope| {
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
            #[cfg(feature = "autodiff")]
            training,
            samples: vec![],
        };
        let symbolic = GraphTensors(
            inputs
                .0
                .iter()
                .map(|leaf| BridgeTensor::from_parts(leaf.kind(), trace.bind(leaf.as_dispatch())))
                .collect(),
        );
        let guard = Scope::enter(trace);
        let result = f(symbolic);
        let ids = output_ids(result, &mut outputs);
        let trace = guard.finish();
        weights = trace.weights;
        samples = trace.samples;
        scope.complete(trace.inputs, ids)
    };
    let captured = if training {
        recorder.capture_training_scope(record)
    } else {
        recorder.capture_scope(record)
    }
    .map_err(|e| ExecutionError::with_context(e.to_string()))?;
    let plan = InferencePlan::new(target.as_dispatch().clone(), captured, weights)?;
    Ok(Traced {
        plan: Plan::Symbolic(plan),
        outputs,
        samples,
    })
}

// Repeated outputs share one IR boundary, but keep all their positions in the return value.
fn output_ids(result: GraphTensors, outputs: &mut Vec<(BridgeKind, usize)>) -> Vec<TensorId> {
    let mut ids = Vec::new();
    for leaf in result.0 {
        let (kind, tensor) = leaf.into_parts();
        #[allow(irrefutable_let_patterns)]
        let DispatchTensorKind::Capture(tensor) = tensor.kind.concrete() else {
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

pub(super) enum Plan {
    Symbolic(InferencePlan),
    Eager(burn_dispatch::inference::EagerPlan),
}
impl Plan {
    pub fn execute(
        &self,
        inputs: &[DispatchTensor],
    ) -> Result<Vec<DispatchTensor>, ExecutionError> {
        match self {
            Self::Symbolic(p) => p.execute(inputs),
            // Safety: hardware runs bind private slots. Software replay supplies
            // fresh draws before the validated batch and detached state.
            Self::Eager(p) => unsafe { p.execute(inputs, 0) },
        }
    }
    pub fn can_record(&self) -> bool {
        match self {
            Self::Symbolic(p) => p.can_record(),
            Self::Eager(_) => true,
        }
    }
}

pub(super) fn eager(
    inputs: &mut GraphTensors,
    batch_len: usize,
    step: burn_dispatch::inference::EagerStep,
    bindings: Vec<DispatchTensor>,
    f: impl FnOnce(GraphTensors) -> GraphTensors,
) -> Result<(Traced, Vec<DispatchTensor>), ExecutionError> {
    let args = GraphTensors(
        inputs
            .0
            .iter()
            .zip(bindings)
            .map(|(leaf, t)| BridgeTensor::from_parts(leaf.kind(), t))
            .collect(),
    );
    let device = inputs.0[0].as_dispatch().device();
    // Release the original state before fusion selects in-place outputs.
    // The batch stays pinned for the replay slots.
    let state_len = inputs.0.len() - batch_len;
    inputs.0.truncate(batch_len);
    let result = f(args);
    #[cfg(feature = "autodiff")]
    let result = super::training::detach(result);
    let mut outputs = Vec::new();
    let mut values = Vec::new();
    for leaf in result.0 {
        if leaf.as_dispatch().device() != device || leaf.is_qfloat() {
            return Err(ExecutionError::with_context(
                "Training outputs must be plain tensors on the recording device",
            ));
        }
        let (kind, t) = leaf.into_parts();
        outputs.push((kind, values.len()));
        values.push(t);
    }
    let plan = step.finish(&values, state_len)?;
    let samples = plan
        .samples()
        .iter()
        .map(|r| Sample {
            shape: r.out.shape.clone(),
            dtype: r.out.dtype.into(),
            distribution: r.distribution,
        })
        .collect();
    Ok((
        Traced {
            plan: Plan::Eager(plan),
            outputs,
            samples,
        },
        values,
    ))
}
