//! Typed replay over a closed operation trace.

#[cfg(feature = "autodiff")]
mod session;
pub(crate) mod trace;
#[cfg(feature = "autodiff")]
mod training;
#[cfg(feature = "autodiff")]
pub use session::GraphSession;
mod value;
#[cfg(feature = "autodiff")]
pub use training::{TrainingGraph, capture_train_fn};

pub use burn_derive::GraphValue;
pub use value::{GraphTensors, GraphValue};

use crate::{DType, Device, ExecutionError, Shape, StreamId, bridge::BridgeTensor, capture};
use burn_backend::{Backend, TensorMetadata};
use burn_dispatch::{Dispatch, DispatchDevice, DispatchGraph, DispatchTensor, inference};
use std::{marker::PhantomData, rc::Rc};
use trace::Traced;

/// Trace a deterministic tensor function once and run it on the first input.
///
/// The closure receives symbolic tensors. Tensor operations are recorded, including uses of
/// weights on `device`, which are retained at their current values. Rust control flow runs
/// only once. Use [`CapturedFn::output`] for the initial result and
/// [`CapturedFn::replay`] for subsequent batches. Without a device graph, replay executes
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
) -> Result<CapturedFn<I, O>, ExecutionError> {
    let graph = record_graph(
        device,
        GraphTensors::collect(input),
        None,
        SharedSlots::default(),
        |inputs| GraphTensors::collect(f(inputs.unpack())),
    )?;
    Ok(CapturedFn {
        graph,
        marker: PhantomData,
    })
}

#[derive(Default)]
struct SharedSlots<'a> {
    input: Option<&'a DispatchTensor>,
    state: Option<&'a [DispatchTensor]>,
}

impl SharedSlots<'_> {
    // An optional packet follows the ordinary batch leaves. Both precede state.
    fn bind_batch(
        &self,
        slots: &mut Vec<DispatchTensor>,
        inputs: &GraphTensors,
        batch_len: usize,
    ) -> Result<(), ExecutionError> {
        for leaf in inputs
            .0
            .iter()
            .take(batch_len - usize::from(self.input.is_some()))
        {
            slots.push(inference::snapshot(leaf.as_dispatch())?);
        }
        slots.extend(self.input.cloned());
        Ok(())
    }
}

fn record_graph(
    device: &Device,
    inputs: GraphTensors,
    state_len: Option<usize>,
    shared: SharedSlots<'_>,
    f: impl FnOnce(GraphTensors) -> GraphTensors,
) -> Result<RecordedGraph, ExecutionError> {
    if device.is_autodiff() || matches!(device.as_dispatch(), DispatchDevice::Capture(_)) {
        return Err(ExecutionError::with_context(
            "Graph recording requires an executing device without autodiff",
        ));
    }
    let signature = inputs
        .0
        .iter()
        .enumerate()
        .map(|(index, tensor)| input_spec(device, index, tensor))
        .collect::<Result<Vec<_>, _>>()?;

    if let Some(state_len) = state_len
        && let Some((step, bindings)) =
            inference::EagerStep::begin(inputs.0.iter().map(|v| v.as_dispatch().clone()).collect())?
    {
        use burn_backend::ops::FloatTensorOps;
        let mut inputs = inputs;
        let batch_len = inputs.0.len() - state_len;
        let (trace, mut outputs) = trace::eager(&mut inputs, batch_len, step, bindings, f)?;
        device.flush()?;
        let trace::Plan::Eager(plan) = &trace.plan else {
            unreachable!()
        };
        let mut slots = Vec::with_capacity(plan.samples().len() + inputs.0.len());
        for draw in plan.samples() {
            slots.push(Dispatch::float_empty(
                draw.out.shape.clone(),
                device.as_dispatch(),
                draw.out.dtype.into(),
            ));
        }
        shared.bind_batch(&mut slots, &inputs, batch_len)?;
        let start = outputs
            .len()
            .checked_sub(state_len)
            .ok_or_else(|| ExecutionError::with_context("Too few state tensors"))?;
        for (i, t) in outputs[start..].iter().enumerate() {
            if (t.shape(), t.dtype()) != signature[batch_len + i]
                || t.device() != *device.as_dispatch()
            {
                return Err(ExecutionError::with_context(
                    "Training step changed its state signature",
                ));
            }
        }
        if let Some(state) = shared.state {
            // The warm-up ran on independent snapshots. Commit its update before
            // recording the next invocation against the shared allocations.
            // Safety: state belongs to the session on this stream.
            unsafe { inference::refresh_state(state, &mut outputs, start..start + state_len)? };
            slots.extend_from_slice(state);
        } else {
            slots.extend(plan.snapshots(&outputs[start..])?);
        }
        let run = || execute_recording(&trace, &slots, state_len);
        let (hardware, replay_outputs) = match crate::record_launches(device.as_dispatch(), run) {
            Ok((graph, result)) => (Ok(graph), Some(result?)),
            Err(e) => {
                slots.clear();
                (Err(e), None)
            }
        };
        return Ok(RecordedGraph {
            _local: PhantomData,
            device: device.clone(),
            stream: StreamId::current(),
            hardware,
            signature,
            trace,
            slots,
            replay_outputs,
            outputs,
        });
    }
    let trace = trace::record(device, &inputs, state_len.is_some(), f)?;
    let samples = trace.samples(device);
    let mut replay_outputs = None;
    let mut slots = Vec::new();
    let (hardware, outputs) = if trace.plan.can_record() {
        // Random draws are fresh private allocations already. Keep them as the leading
        // bindings so the same generator can fill them in place before each replay.
        slots.extend(samples);
        let batch_len = inputs.0.len() - state_len.unwrap_or_default();
        shared.bind_batch(&mut slots, &inputs, batch_len)?;
        if let Some(state) = shared.state {
            slots.extend_from_slice(state);
        } else {
            for input in inputs.0.iter().skip(batch_len) {
                slots.push(inference::snapshot(input.as_dispatch())?);
            }
        }
        if let Some(state_len) = state_len {
            // Run once outside capture so fusion can profile kernels. This is the first
            // update, including feedback into the private state slots.
            let run = || execute_recording(&trace, &slots, state_len);
            let initial = run()?;
            device.flush()?;
            match crate::record_launches(device.as_dispatch(), run) {
                Ok((graph, bindings)) => {
                    replay_outputs = Some(bindings?);
                    (Ok(graph), initial)
                }
                Err(error) => {
                    // Symbolic warm-up outputs may be views of a shared input.
                    // Software replay exposes these outputs without another copy.
                    let initial = if shared.input.is_some() || shared.state.is_some() {
                        initial
                            .iter()
                            .map(inference::snapshot)
                            .collect::<Result<_, _>>()?
                    } else {
                        initial
                    };
                    slots.clear();
                    (Err(error), initial)
                }
            }
        } else {
            let (recording, output) =
                capture(device, || trace.plan.execute(&slots)).into_recording();
            if recording.is_err() {
                slots.clear();
            } else if output.is_err() {
                // The first replay may still reference these bindings.
                let _ = device.sync();
            }
            (recording, output?)
        }
    } else {
        let inputs = samples
            .chain(inputs.0.into_iter().map(Into::into))
            .collect::<Vec<_>>();
        (
            Err(ExecutionError::with_context(
                "No device recording for this trace",
            )),
            trace.plan.execute(&inputs)?,
        )
    };
    Ok(RecordedGraph {
        _local: PhantomData,
        device: device.clone(),
        stream: StreamId::current(),
        hardware,
        signature,
        trace,
        slots,
        replay_outputs,
        outputs,
    })
}

// Only called with private slots, in the recording stream. Leave all feedback copies
// in the recording so a training replay only needs to supply a fresh batch.
fn execute_recording(
    trace: &Traced,
    slots: &[DispatchTensor],
    state_len: usize,
) -> Result<Vec<DispatchTensor>, ExecutionError> {
    if state_len == 0 {
        return trace.plan.execute(slots);
    }
    let state = &slots[slots.len() - state_len..];
    let mut outputs = match &trace.plan {
        trace::Plan::Symbolic(p) => p.execute(slots)?,
        // Safety: each draw and each state slot has its own private allocation.
        trace::Plan::Eager(p) => unsafe { p.execute(slots, state_len)? },
    };
    let start = trace.outputs.len().checked_sub(state_len).ok_or_else(|| {
        ExecutionError::with_context("Training step returned too few state tensors")
    })?;
    for (slot, &(_, index)) in state.iter().zip(&trace.outputs[start..]) {
        let next = &outputs[index];
        if next.shape() != slot.shape()
            || next.dtype() != slot.dtype()
            || next.device() != slot.device()
        {
            return Err(ExecutionError::with_context(
                "Training step changed its state signature",
            ));
        }
    }
    let indices = trace.outputs[start..].iter().map(|&(_, index)| index);
    // Safety: every state slot was independently copied onto this stream.
    // The graph owns all bindings and only exposes snapshots to callers.
    unsafe { inference::refresh_state(state, &mut outputs, indices)? };
    Ok(outputs)
}

/// A fixed-shape, stateless tensor function produced by [`capture_fn`].
///
/// Each returned value is independent of later replays. Use the graph on the stream that
/// recorded it. Only the runtime owns the live bindings of a device recording.
pub struct CapturedFn<I, O> {
    graph: RecordedGraph,
    marker: PhantomData<(I, O)>,
}

struct RecordedGraph {
    device: Device,
    stream: StreamId,
    hardware: Result<DispatchGraph, ExecutionError>,
    signature: Vec<(Shape, DType)>,
    trace: Traced,
    slots: Vec<DispatchTensor>,
    // The training warm-up produced the current outputs. Keep the recorded buffers
    // alive but unread until the first successful replay replaces those outputs.
    replay_outputs: Option<Vec<DispatchTensor>>,
    outputs: Vec<DispatchTensor>,
    _local: PhantomData<Rc<()>>,
}

impl<I: GraphValue, O: GraphValue> CapturedFn<I, O> {
    /// Whether replay submits a recorded device graph.
    pub fn is_hardware(&self) -> bool {
        self.graph.hardware.is_ok()
    }

    /// Why this graph runs through the interpreter, if it does.
    pub fn capture_error(&self) -> Option<&ExecutionError> {
        self.graph.hardware.as_ref().err()
    }

    /// Return an independent snapshot of the most recent result, initially the first batch.
    ///
    /// # Errors
    ///
    /// Returns an error on another stream or when copying a result fails.
    pub fn output(&self) -> Result<O, ExecutionError> {
        let tensors = self.graph.snapshot(0..self.graph.trace.outputs.len())?;
        Ok(tensors.unpack())
    }

    /// Run on a fresh input with the original device, shapes and dtypes.
    ///
    /// # Errors
    ///
    /// An incompatible input or stream is rejected before a replay is submitted.
    /// Execution and output copy errors are propagated without retrying.
    pub fn replay(&mut self, input: I) -> Result<O, ExecutionError> {
        self.graph.execute(GraphTensors::collect(input))?;
        self.output()
    }
}

impl RecordedGraph {
    /// The range must be within the logical output leaves, counting duplicates separately.
    fn snapshot(&self, range: core::ops::Range<usize>) -> Result<GraphTensors, ExecutionError> {
        self.check_stream()?;
        let mut tensors = GraphTensors::default();
        for &(kind, index) in &self.trace.outputs[range] {
            let tensor = &self.outputs[index];
            let value = if self.hardware.is_ok() {
                inference::snapshot(tensor)?
            } else {
                tensor.clone()
            };
            tensors.0.push_back(BridgeTensor::from_parts(kind, value));
        }
        Ok(tensors)
    }

    fn execute(&mut self, values: GraphTensors) -> Result<(), ExecutionError> {
        self.check_stream()?;
        if values.0.len() != self.signature.len() {
            return Err(ExecutionError::with_context(format!(
                "Graph replay expected {} tensors, got {}",
                self.signature.len(),
                values.0.len()
            )));
        }
        for (i, (tensor, expected)) in values.0.iter().zip(&self.signature).enumerate() {
            let actual = input_spec(&self.device, i, tensor)?;
            if &actual != expected {
                return Err(ExecutionError::with_context(format!(
                    "Graph replay expected input {i} to have {expected:?}, got {actual:?}"
                )));
            }
        }
        self.execute_validated(values)
    }

    /// The caller has checked the stream, device and full input signature.
    fn execute_validated(&mut self, values: GraphTensors) -> Result<(), ExecutionError> {
        let inputs = values.0.into_iter().map(Into::into);
        if let Ok(graph) = &self.hardware {
            let distributions = self.trace.distributions();
            let (samples, slots) = self.slots.split_at(distributions.len());
            for (slot, distribution) in samples.iter().zip(distributions) {
                let key = Dispatch::next_random_key(self.device.as_dispatch());
                // Safety: the sample prefix owns the original draws. All graph reads
                // and redraws are ordered on this stream, after batch validation.
                unsafe { inference::resample(slot, distribution, key)? };
            }
            for (slot, tensor) in slots.iter().zip(inputs) {
                // Safety: slots are private snapshots, never exposed to user code. Signature
                // checks above ensure identical metadata. Every use is on the recording stream.
                unsafe { inference::refresh(slot, tensor)? };
            }
            // Safety: the closed plan owns its constants and all writable inputs are private,
            // the graph retains inputs and outputs until completion, and callers only see
            // snapshots. Exclusive access and the stream check order refresh, replay and reads.
            unsafe { Dispatch::graph_replay(self.device.as_dispatch(), graph) }?;
            if let Some(outputs) = self.replay_outputs.take() {
                self.outputs = outputs;
            }
            return Ok(());
        }
        let inputs = self
            .trace
            .samples(&self.device)
            .chain(inputs)
            .collect::<Vec<_>>();
        self.outputs = self.trace.plan.execute(&inputs)?;
        Ok(())
    }

    fn check_stream(&self) -> Result<(), ExecutionError> {
        if self.stream != StreamId::current() {
            return Err(ExecutionError::with_context(
                "Use the graph on its capture stream",
            ));
        }
        Ok(())
    }
}

impl Drop for RecordedGraph {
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
            "Expected graph input {index} on {device:?} with a plain dtype, got {:?} on {actual:?}",
            tensor.dtype()
        )));
    }
    Ok((tensor.shape(), tensor.dtype()))
}
