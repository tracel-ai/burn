//! Training graphs carry detached tensor values across step boundaries.

use super::{GraphTensors, GraphValue, RecordedGraph, record_graph};
use crate::{
    Device, ExecutionError,
    bridge::{BridgeKind, BridgeTensor},
};
use burn_backend::{AutodiffBackend, TensorMetadata};
use burn_dispatch::Dispatch;
use core::marker::PhantomData;

/// Trace forward, backward and an update, then execute one step on the first batch.
///
/// The closure receives detached state and a batch on an autodiff device. Attach autodiff to
/// trainable leaves with `tensor.autodiff().require_grad()`. Return the updated state
/// and the step's metrics. The closure runs once, eagerly on fused CubeCL or with
/// symbolic tensors on other backends. Only tensor operations run again on replay.
///
/// # Assumptions
///
/// The step uses one device and one stream and keeps every changing
/// value (including optimizer statistics) in its tensor state. Rust branches, scalar
/// counters and captured constants are fixed when the closure runs.
///
/// # Guarantees
///
/// The first batch advances the state once. Replays use the previous step's state.
/// Each `random_like` on a training tensor draws fresh values per step, including
/// dropout masks. Planning and recording do not consume additional draws.
/// Returned metrics and state snapshots are detached from autodiff and later replays.
///
/// # Errors
///
/// Returns an error for incompatible inputs, a changed state signature or a failed execution.
///
/// # Panics
///
/// Host reads of symbolic tensors, direct `Tensor::random` calls and mixed devices can panic.
pub fn capture_train_fn<S: GraphValue, I: GraphValue, O: GraphValue>(
    device: &Device,
    state: S,
    batch: I,
    step: impl FnOnce(S, I) -> (S, O),
) -> Result<TrainingGraph<S, I, O>, ExecutionError> {
    let device = device.clone().inner();
    let mut inputs = detached(batch);
    let batch_len = inputs.0.len();
    let mut state = detached(state);
    let state_len = state.0.len();
    inputs.0.append(&mut state.0);
    let mut metrics = 0;
    let mut graph = record_graph(
        &device,
        inputs,
        Some(state_len),
        super::SharedSlots::default(),
        |mut tensors| {
            let batch = I::decode(&mut tensors);
            let state = tensors.unpack();
            let (next, output) = step(state, training_batch(batch));
            let mut values = GraphTensors::collect(output);
            metrics = values.0.len();
            next.encode(&mut values);
            values
        },
    )?;
    let next = &graph.trace.outputs[metrics..];
    let expected = &graph.signature[batch_len..];
    if next.len() != state_len
        || next
            .iter()
            .zip(expected)
            .any(|((_, index), (shape, dtype))| {
                let value = &graph.outputs[*index];
                value.shape() != *shape || value.dtype() != *dtype
            })
    {
        return Err(ExecutionError::with_context(
            "Training step must preserve the number, shape and dtype of state tensors",
        ));
    }
    if graph.hardware.is_ok() {
        // The state slots now refresh themselves in the recording.
        graph.signature.truncate(batch_len);
    }
    Ok(TrainingGraph {
        graph,
        metrics,
        marker: PhantomData,
    })
}

// Layers such as batch normalization choose training behavior from their input device,
// even when that input does not itself require gradients.
pub(super) fn training_batch<I: GraphValue>(batch: I) -> I {
    let mut batch = GraphTensors::collect(batch);
    for leaf in &mut batch.0 {
        let (kind, tensor) = leaf.clone().into_parts();
        let tensor = match kind {
            BridgeKind::Float => Dispatch::from_inner(tensor),
            BridgeKind::Int => Dispatch::int_from_inner(tensor),
            BridgeKind::Bool => Dispatch::bool_from_inner(tensor),
            BridgeKind::QFloat => {
                unreachable!("quantized graph inputs are rejected before tracing")
            }
        };
        *leaf = BridgeTensor::from_parts(kind, tensor);
    }
    batch.unpack()
}

pub(super) fn detached(value: impl GraphValue) -> GraphTensors {
    detach(GraphTensors::collect(value))
}

pub(super) fn detach(mut tensors: GraphTensors) -> GraphTensors {
    for leaf in &mut tensors.0 {
        if Device::new(leaf.as_dispatch().device()).is_autodiff() {
            let (kind, tensor) = leaf.clone().into_parts();
            let tensor = match kind {
                BridgeKind::Float => Dispatch::inner(tensor),
                BridgeKind::Int => Dispatch::int_inner(tensor),
                BridgeKind::Bool => Dispatch::bool_inner(tensor),
                BridgeKind::QFloat => Dispatch::q_inner(tensor),
            };
            *leaf = BridgeTensor::from_parts(kind, tensor);
        }
    }
    tensors
}

/// A fixed-shape training step created by [`capture_train_fn`].
///
/// # Assumptions
///
/// Use the graph on its original stream, with the same batch structure, shapes and dtypes.
///
/// # Guarantees
///
/// State is private. A rejected batch leaves the previous state and metrics intact.
pub struct TrainingGraph<S, I, O> {
    graph: RecordedGraph,
    metrics: usize,
    marker: PhantomData<(S, I, O)>,
}

impl<S: GraphValue, I: GraphValue, O: GraphValue> TrainingGraph<S, I, O> {
    /// Snapshot the latest metrics, including the result of the first step.
    ///
    /// # Errors
    ///
    /// Returns an error on another stream or if a copy fails.
    pub fn output(&self) -> Result<O, ExecutionError> {
        Ok(self.graph.snapshot(0..self.metrics)?.unpack())
    }

    /// Snapshot all state after the latest step.
    ///
    /// # Errors
    ///
    /// Returns an error on another stream or if a copy fails.
    pub fn state(&self) -> Result<S, ExecutionError> {
        Ok(self.state_tensors()?.unpack())
    }

    /// Advance the state by one batch and return that step's metrics.
    ///
    /// # Errors
    ///
    /// Rejects a mismatched batch or stream before execution. Execution and copy failures
    /// are propagated without retry or rollback.
    pub fn replay(&mut self, batch: I) -> Result<O, ExecutionError> {
        self.advance(batch)?;
        self.output()
    }

    /// Advance the state without taking a snapshot of the metrics.
    ///
    /// Call [`Self::output`] before the next update to read this step's metrics.
    ///
    /// # Errors
    ///
    /// Rejects an incompatible batch or stream before execution. Execution failures
    /// are propagated without retry or rollback.
    pub fn advance(&mut self, batch: I) -> Result<(), ExecutionError> {
        let mut inputs = detached(batch);
        if self.graph.hardware.is_err() {
            inputs.0.append(&mut self.state_tensors()?.0);
        }
        self.graph.execute(inputs)
    }

    /// Whether the step replays a recorded device graph.
    pub fn is_hardware(&self) -> bool {
        self.graph.hardware.is_ok()
    }

    /// The reason the step runs without device replay, if applicable.
    pub fn capture_error(&self) -> Option<&ExecutionError> {
        self.graph.hardware.as_ref().err()
    }
}

impl<S: GraphValue, I: GraphValue, O: GraphValue> TrainingGraph<S, I, O> {
    fn state_tensors(&self) -> Result<GraphTensors, ExecutionError> {
        self.graph
            .snapshot(self.metrics..self.graph.trace.outputs.len())
    }
}
