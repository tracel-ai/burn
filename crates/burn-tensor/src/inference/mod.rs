//! Typed, stateless inference over a closed operation trace.

pub(crate) mod trace;
mod value;

pub use burn_derive::GraphValue;
pub use value::{GraphTensors, GraphValue};

use crate::{DType, Device, ExecutionError, Shape, StreamId, bridge::BridgeTensor, capture};
use burn_backend::{Backend, TensorMetadata};
use burn_dispatch::{Dispatch, DispatchDevice, DispatchGraph, DispatchTensor, inference};
use std::{marker::PhantomData, rc::Rc};
use trace::Traced;

/// Trace a deterministic inference function once and run it on the first input.
///
/// The closure receives symbolic tensors. Tensor operations are recorded, including uses of
/// weights on `device`, which are retained at their current values. Rust control flow runs
/// only once. Use [`InferenceGraph::output`] for the initial result and
/// [`InferenceGraph::replay`] for subsequent batches. Without a device graph, replay executes
/// the same recorded operations through Burn's interpreter.
///
/// # Assumptions
///
/// The computation uses ordinary tensor operations on one inference device and one thread.
/// No host reads, random operations, custom kernels or data-dependent control flow.
///
/// # Errors
///
/// Returns an error on incompatible inputs, an invalid trace or an execution failure.
///
/// # Panics
///
/// Tracing panics on unsupported symbolic operations such as reading an intermediate tensor,
/// mixing devices or sampling implicitly. Nested captures are unsupported.
///
/// # Examples
///
/// ```rust,no_run
/// use burn_tensor::{Device, Tensor, capture_fn};
/// # fn main() -> Result<(), burn_tensor::ExecutionError> {
/// let device = Device::default();
/// let weights = Tensor::<2>::ones([2, 1], &device);
/// let input = Tensor::<2>::from_floats([[1., 2.]], &device);
/// let mut graph = capture_fn(&device, input, |x| x.matmul(weights))?;
/// let first = graph.output()?;
/// let second = graph.replay(Tensor::from_floats([[3., 4.]], &device))?;
/// # Ok(())
/// # }
/// ```
pub fn capture_fn<I: GraphValue, O: GraphValue>(
    device: &Device,
    input: I,
    f: impl FnOnce(I) -> O,
) -> Result<InferenceGraph<I, O>, ExecutionError> {
    if device.is_autodiff() || matches!(device.as_dispatch(), DispatchDevice::Capture(_)) {
        return Err(ExecutionError::with_context(
            "capture_fn requires an executing inference device",
        ));
    }
    let inputs = GraphTensors::collect(input);
    let signature = inputs
        .0
        .iter()
        .enumerate()
        .map(|(index, tensor)| input_spec(device, index, tensor))
        .collect::<Result<Vec<_>, _>>()?;
    let trace = trace::record(device, &inputs, f)?;
    let mut slots = Vec::new();
    let (hardware, outputs) = if trace.plan.can_record() {
        slots = inputs
            .0
            .iter()
            .map(|t| inference::snapshot(t.as_dispatch()))
            .collect::<Result<_, _>>()?;
        let (recording, output) = capture(device, || trace.plan.execute(&slots)).into_recording();
        if recording.is_err() {
            slots.clear();
        } else if output.is_err() {
            // The first replay has already been submitted. Keep the bindings alive until
            // it finishes even if the interpreter failed to produce one of the outputs.
            let _ = device.sync();
        }
        (recording, output?)
    } else {
        let inputs = inputs.0.into_iter().map(Into::into).collect::<Vec<_>>();
        (
            Err(ExecutionError::with_context(
                "No device recording for this trace",
            )),
            trace.plan.execute(&inputs)?,
        )
    };
    Ok(InferenceGraph {
        device: device.clone(),
        stream: StreamId::current(),
        hardware,
        signature,
        trace,
        slots,
        outputs,
        marker: PhantomData,
    })
}

/// A fixed-shape inference function produced by [`capture_fn`].
///
/// Each returned value is independent of later replays. Use the graph on the stream that
/// recorded it. Only the runtime owns the live bindings of a device recording.
pub struct InferenceGraph<I, O> {
    device: Device,
    stream: StreamId,
    hardware: Result<DispatchGraph, ExecutionError>,
    signature: Vec<(Shape, DType)>,
    trace: Traced,
    slots: Vec<DispatchTensor>,
    outputs: Vec<DispatchTensor>,
    marker: PhantomData<(I, O, Rc<()>)>,
}

impl<I: GraphValue, O: GraphValue> InferenceGraph<I, O> {
    /// Whether replay submits a recorded device graph.
    pub fn is_hardware(&self) -> bool {
        self.hardware.is_ok()
    }

    /// Why this graph runs through the interpreter, if it does.
    pub fn capture_error(&self) -> Option<&ExecutionError> {
        self.hardware.as_ref().err()
    }

    /// Return an independent snapshot of the most recent result, initially the first batch.
    ///
    /// # Errors
    ///
    /// Returns an error on another stream or when copying a result fails.
    pub fn output(&self) -> Result<O, ExecutionError> {
        self.check_stream()?;
        let mut tensors = GraphTensors::default();
        for &(kind, index) in &self.trace.outputs {
            let tensor = &self.outputs[index];
            let value = if self.is_hardware() {
                inference::snapshot(tensor)?
            } else {
                tensor.clone()
            };
            tensors.0.push_back(BridgeTensor::from_parts(kind, value));
        }
        Ok(tensors.unpack())
    }

    /// Run on a fresh input with the original device, shapes and dtypes.
    ///
    /// # Errors
    ///
    /// An incompatible input or stream is rejected before a replay is submitted.
    /// Execution and output copy errors are propagated without retrying.
    pub fn replay(&mut self, input: I) -> Result<O, ExecutionError> {
        let values = GraphTensors::collect(input);
        self.check_stream()?;
        if values.0.len() != self.signature.len() {
            return Err(ExecutionError::with_context(format!(
                "InferenceGraph::replay expected {} tensors, got {}",
                self.signature.len(),
                values.0.len()
            )));
        }
        for (i, (tensor, expected)) in values.0.iter().zip(&self.signature).enumerate() {
            let actual = input_spec(&self.device, i, tensor)?;
            if &actual != expected {
                return Err(ExecutionError::with_context(format!(
                    "InferenceGraph::replay expected input {i} to have {expected:?}, got {actual:?}"
                )));
            }
        }
        let inputs = values.0.into_iter().map(Into::into);
        if let Ok(graph) = &self.hardware {
            for (slot, tensor) in self.slots.iter().zip(inputs) {
                // Safety: slots are private snapshots, never exposed to user code. Signature
                // checks above ensure identical metadata. Every use is on the recording stream.
                unsafe { inference::refresh(slot, tensor)? };
            }
            // Safety: the interpreter alone ran inside capture. The plan owns all constants,
            // the graph retains inputs and outputs until completion, and callers only see
            // snapshots. Exclusive access and the stream check order refresh, replay and reads.
            unsafe { Dispatch::graph_replay(self.device.as_dispatch(), graph)? };
        } else {
            self.outputs = self.trace.plan.execute(&inputs.collect::<Vec<_>>())?;
        }
        self.output()
    }

    fn check_stream(&self) -> Result<(), ExecutionError> {
        if self.stream != StreamId::current() {
            return Err(ExecutionError::with_context(
                "Use the inference graph on its capture stream",
            ));
        }
        Ok(())
    }
}

impl<I, O> Drop for InferenceGraph<I, O> {
    fn drop(&mut self) {
        if self.hardware.is_ok() {
            // Recorded launches reference raw addresses until the stream has completed.
            let _ = self.stream.executes(|| self.device.sync());
        }
    }
}

fn input_spec(
    device: &Device,
    index: usize,
    tensor: &BridgeTensor,
) -> Result<(Shape, DType), ExecutionError> {
    let actual = Device::new(tensor.as_dispatch().device());
    if actual != *device || actual.is_autodiff() || tensor.is_qfloat() {
        return Err(ExecutionError::with_context(format!(
            "Expected inference input {index} on {device:?} with a plain dtype, got {:?} on {actual:?}",
            tensor.dtype()
        )));
    }
    Ok((tensor.shape(), tensor.dtype()))
}
