//! Execution of a closed, single-device inference trace.

use crate::{BackendTensor, Dispatch, DispatchDevice, DispatchTensor, DispatchTensorKind};
use burn_backend::{DType, ExecutionError, TensorMetadata};
use burn_capture::{CaptureChannel, CaptureDevice, CapturedGraph};
use burn_ir::{GraphIr, HandleKind, InitOperationIr, OperationIr, TensorId, TensorIr};
use burn_router::{RouterClient, RouterTensor, TensorInterpreter, get_client};

#[cfg(cube_backend)]
use crate::backends::Cube;

type Handle = HandleKind<Dispatch>;

/// A symbolic input with the metadata of a live tensor. Its data stays on the live device.
pub fn placeholder(device: &CaptureDevice, tensor: &DispatchTensor) -> (TensorId, DispatchTensor) {
    let client = get_client::<CaptureChannel>(device);
    let id = client.create_empty_handle();
    let dtype = tensor.dtype();
    let shape = tensor.shape();
    client.register_op(OperationIr::Init(InitOperationIr {
        out: TensorIr::uninit(id, shape.clone(), dtype),
    }));
    let value = RouterTensor::new(id, shape, dtype, client);
    let value = match dtype {
        DType::QFloat(_) => panic!("Inference capture does not support quantized operands"),
        dtype if dtype.is_float() => BackendTensor::Float(value),
        dtype if dtype.is_bool() => BackendTensor::Bool(value),
        _ => BackendTensor::Int(value),
    };
    (
        id,
        DispatchTensor {
            kind: DispatchTensorKind::Capture(value),
            autodiff: crate::DispatchAutodiffContext::Disabled,
        },
    )
}

fn handle(tensor: DispatchTensor) -> Handle {
    match tensor.dtype() {
        dtype if dtype.is_float() => Handle::Float(tensor),
        dtype if dtype.is_bool() => Handle::Bool(tensor),
        _ => Handle::Int(tensor),
    }
}

fn primitive(handle: &Handle) -> &DispatchTensor {
    match handle {
        Handle::Float(t) | Handle::Int(t) | Handle::Bool(t) | Handle::Quantized(t) => t,
    }
}

/// Concrete operations and constants retained independently of the tracing closure.
pub struct InferencePlan {
    device: DispatchDevice,
    graph: GraphIr,
    constants: Vec<(TensorId, Handle)>,
}

impl InferencePlan {
    /// Materialize constants before any hardware planning runs.
    pub fn new(
        device: DispatchDevice,
        trace: CapturedGraph,
        weights: Vec<DispatchTensor>,
    ) -> Result<Self, ExecutionError> {
        let mut graph = trace.graph;
        for op in &graph.operations {
            if let OperationIr::Custom(op) = op {
                return Err(ExecutionError::with_context(format!(
                    "Inference capture does not support custom operation {}",
                    op.id
                )));
            }
            if op
                .nodes()
                .iter()
                .any(|t| matches!(t.dtype, DType::QFloat(_)))
            {
                return Err(ExecutionError::with_context(
                    "Inference capture does not support quantized tensors",
                ));
            }
        }
        graph
            .operations
            .retain(|op| !matches!(op, OperationIr::Init(_)));
        let mut constants = Vec::new();
        let mut initializer = TensorInterpreter::<Dispatch>::new(device.clone());
        for (id, data) in trace.values {
            initializer.register_tensor_data_id(id, data);
            constants.push((
                id,
                initializer
                    .handles_mut()
                    .get_handle_ref(&id)
                    .unwrap()
                    .clone(),
            ));
        }
        for (id, weight) in graph
            .inputs
            .split_off(graph.inputs.len() - weights.len())
            .into_iter()
            .zip(weights)
        {
            constants.push((id, handle(snapshot(&weight)?)));
        }
        Ok(Self {
            device,
            graph,
            constants,
        })
    }

    /// Only local CubeCL graphs have private, writable replay bindings.
    pub fn can_record(&self) -> bool {
        #[cfg(cube_backend)]
        if matches!(self.device, DispatchDevice::Cube(_)) {
            return !self.graph.operations.is_empty();
        }
        false
    }

    /// Execute from scratch so the interpreter never reuses a previous invocation's outputs.
    pub fn execute(
        &self,
        inputs: &[DispatchTensor],
    ) -> Result<Vec<DispatchTensor>, ExecutionError> {
        let mut interpreter = TensorInterpreter::<Dispatch>::new(self.device.clone());
        for (id, tensor) in self.graph.inputs.iter().zip(inputs) {
            interpreter
                .handles_mut()
                .register_handle(*id, handle(tensor.clone()));
        }
        for (id, value) in &self.constants {
            interpreter
                .handles_mut()
                .register_handle(*id, value.clone());
        }
        for op in &self.graph.operations {
            interpreter.register_op(op.clone());
        }
        self.graph
            .outputs
            .iter()
            .map(|id| {
                if let Some(error) = interpreter.read_failure(id) {
                    return Err(ExecutionError::with_context(error));
                }
                Ok(primitive(interpreter.handles_mut().get_handle_ref(id).unwrap()).clone())
            })
            .collect()
    }
}

/// Take an independent value of a graph operand. Ordinary tensors have value semantics,
/// but a device recording will overwrite its storage regardless of outstanding handles.
pub fn snapshot(tensor: &DispatchTensor) -> Result<DispatchTensor, ExecutionError> {
    #[cfg(cube_backend)]
    if let DispatchTensorKind::Cube(value) = &tensor.kind {
        let value = match value.clone() {
            BackendTensor::Float(t) => {
                BackendTensor::<Cube>::Float(burn_cubecl::graph::snapshot(t)?)
            }
            BackendTensor::Int(t) => BackendTensor::Int(burn_cubecl::graph::snapshot(t)?),
            BackendTensor::Bool(t) => BackendTensor::Bool(burn_cubecl::graph::snapshot(t)?),
            BackendTensor::Quantized(_) => {
                return Err(ExecutionError::with_context("Quantized graph input"));
            }
        };
        return Ok(DispatchTensor {
            kind: DispatchTensorKind::Cube(value),
            autodiff: crate::DispatchAutodiffContext::Disabled,
        });
    }
    Ok(tensor.clone())
}

/// Feed the next state back into private input slots. Outputs include metrics and
/// may be views of the previous state, or even a permutation of the slots.
///
/// # Safety
///
/// The state slots must be distinct private snapshots. All users must be ordered
/// on the recording stream. Each index identifies the next value for one slot.
pub unsafe fn refresh_state(
    state: &[DispatchTensor],
    outputs: &mut [DispatchTensor],
    indices: impl Iterator<Item = usize>,
) -> Result<(), ExecutionError> {
    #[cfg(cube_backend)]
    {
        use burn_cubecl::graph::{refresh_resolved, resolve_bindings};

        let binding = |tensor: &DispatchTensor| match &tensor.kind {
            DispatchTensorKind::Cube(
                BackendTensor::Float(t) | BackendTensor::Int(t) | BackendTensor::Bool(t),
            ) => Ok(t.clone()),
            _ => Err(ExecutionError::with_context(
                "Expected a plain Cube graph tensor",
            )),
        };
        let bindings = state
            .iter()
            .chain(outputs.iter())
            .map(binding)
            .collect::<Result<Vec<_>, _>>()?;
        let mut resolved = resolve_bindings(bindings)?;
        let (slots, values) = resolved.split_at_mut(state.len());
        let allocation =
            |tensor: &burn_cubecl::tensor::CubeTensor| tensor.handle.clone().binding().memory.id();
        // A fused last use may already have written exactly the target slot.
        // Only destinations that still need a copy can clobber an output.
        let writes = slots
            .iter()
            .zip(indices)
            .filter(|(slot, index)| {
                let value = &values[*index];
                slot.handle.overlap(&value.handle) != burn_cubecl::cubecl::server::Overlap::Same
                    || slot.meta.is_tiled()
                    || value.meta.is_tiled()
                    || slot.meta.strides() != value.meta.strides()
            })
            .collect::<Vec<_>>();
        let allocations = writes
            .iter()
            .map(|(slot, _)| allocation(slot))
            .collect::<std::collections::HashSet<_>>();
        // Finish every old-state read before the first write, including views
        // returned as metrics and state leaves shared by multiple outputs.
        for (value, output) in values.iter_mut().zip(outputs) {
            if allocations.contains(&allocation(value)) {
                *output = snapshot(output)?;
                *value = burn_cubecl::graph::resolve(binding(output)?)?;
            }
        }
        for (slot, index) in writes {
            // Safety: all state aliases were isolated above and all accesses
            // are ordered on the same stream by the caller.
            unsafe { refresh_resolved(slot.clone(), values[index].clone())? };
        }
        Ok(())
    }
    #[cfg(not(cube_backend))]
    {
        let _ = (state, outputs, indices);
        Err(ExecutionError::with_context(
            "Device cannot record graph state",
        ))
    }
}

/// A private float binding resolved once for repeated host writes.
pub struct InputSlot {
    #[cfg(cube_backend)]
    resolved: burn_cubecl::tensor::CubeTensor,
    tensor: DispatchTensor,
}

impl InputSlot {
    /// Resolve a contiguous recording input without copying its allocation.
    ///
    /// # Errors
    ///
    /// Returns an error if the input is not a plain contiguous CubeCL float tensor.
    pub fn resolve(tensor: &DispatchTensor) -> Result<Self, ExecutionError> {
        #[cfg(cube_backend)]
        if let DispatchTensorKind::Cube(BackendTensor::Float(t)) = &tensor.kind {
            let resolved = burn_cubecl::graph::resolve(t.clone())?;
            if resolved.is_contiguous() && !resolved.meta.is_tiled() && resolved.qparams.is_none() {
                return Ok(Self {
                    resolved,
                    tensor: tensor.clone(),
                });
            }
        }
        #[cfg(not(cube_backend))]
        let _ = tensor;
        Err(ExecutionError::with_context(
            "Expected contiguous CubeCL float storage",
        ))
    }

    /// Reuse the same address when recording another graph on this stream.
    pub fn tensor(&self) -> &DispatchTensor {
        &self.tensor
    }

    /// Upload one packet before launching the graph.
    ///
    /// # Errors
    ///
    /// Rejects a packet that does not match the binding.
    ///
    /// # Safety
    ///
    /// The allocation must be private to the session. All reads and writes must
    /// be ordered on its original stream, including uses by other recordings.
    pub unsafe fn write(&self, data: burn_backend::TensorData) -> Result<(), ExecutionError> {
        #[cfg(cube_backend)]
        if data.shape() == &self.resolved.shape() && data.dtype() == self.resolved.dtype {
            self.resolved
                .client
                .write(&self.resolved.handle, data.into_bytes());
            return Ok(());
        }
        #[cfg(not(cube_backend))]
        let _ = data;
        Err(ExecutionError::with_context(
            "Incompatible graph input storage",
        ))
    }
}

/// Refresh a private input before replay.
///
/// # Safety
///
/// The destination must be a private snapshot on the capture stream, with no outstanding
/// users except work ordered on that stream. It must not alias the source.
pub unsafe fn refresh(
    destination: &DispatchTensor,
    source: DispatchTensor,
) -> Result<(), ExecutionError> {
    #[cfg(not(cube_backend))]
    let _ = (destination, source);
    #[cfg(cube_backend)]
    if let (DispatchTensorKind::Cube(dest), DispatchTensorKind::Cube(src)) =
        (&destination.kind, source.kind)
    {
        match (dest.clone(), src) {
            (BackendTensor::Float(dest), BackendTensor::Float(src))
            | (BackendTensor::Int(dest), BackendTensor::Int(src))
            | (BackendTensor::Bool(dest), BackendTensor::Bool(src)) => {
                // Safety: forwarded from this method's contract.
                return unsafe { burn_cubecl::graph::refresh(dest, src) };
            }
            _ => {}
        }
    }

    Err(ExecutionError::with_context(
        "Device cannot refresh a graph input",
    ))
}

/// Redraw a graph's private random tensor before replay.
///
/// # Safety
///
/// The destination must still own its original float random allocation and all uses
/// must be ordered on the capture stream.
pub unsafe fn resample(
    destination: &DispatchTensor,
    distribution: burn_backend::Distribution,
    key: burn_backend::RandomKey,
) -> Result<(), ExecutionError> {
    #[cfg(not(cube_backend))]
    let _ = (destination, distribution, key);
    #[cfg(cube_backend)]
    if let DispatchTensorKind::Cube(BackendTensor::Float(dest)) = &destination.kind {
        // Safety: forwarded from this method's contract.
        return unsafe { burn_cubecl::graph::resample(dest.clone(), distribution, key) };
    }
    Err(ExecutionError::with_context(
        "Device cannot refresh a random graph input",
    ))
}

/// First eager invocation of a training graph.
pub struct EagerStep {
    #[cfg(all(cube_backend, feature = "fusion"))]
    guard: burn_cubecl::graph::EagerGuard,
    // Keep the step counter shared while the scheduler is submitted.
    #[cfg(all(cube_backend, feature = "fusion"))]
    _pinned: Vec<burn_cubecl::tensor::CubeTensor>,
}

/// Fused operations retained from the first eager invocation.
pub struct EagerPlan {
    #[cfg(all(cube_backend, feature = "fusion"))]
    recording: burn_cubecl::graph::EagerRecording,
}

#[cfg(all(cube_backend, feature = "fusion"))]
fn fused(
    tensor: &DispatchTensor,
) -> Result<&burn_backend::tensor::FloatTensor<Cube>, ExecutionError> {
    match &tensor.kind {
        DispatchTensorKind::Cube(
            BackendTensor::Float(t) | BackendTensor::Int(t) | BackendTensor::Bool(t),
        ) => Ok(t),
        _ => Err(ExecutionError::with_context(
            "Expected a plain fused tensor",
        )),
    }
}

#[cfg(all(cube_backend, feature = "fusion"))]
fn from_fused(t: burn_backend::tensor::FloatTensor<Cube>) -> DispatchTensor {
    let value = match t.dtype {
        d if d.is_float() => BackendTensor::<Cube>::Float(t),
        d if d.is_bool() => BackendTensor::Bool(t),
        _ => BackendTensor::Int(t),
    };
    DispatchTensor {
        kind: DispatchTensorKind::Cube(value),
        autodiff: crate::DispatchAutodiffContext::Disabled,
    }
}
impl EagerStep {
    /// Give repeated leaves independent ids and observe one ordinary training step.
    pub fn begin(
        inputs: Vec<DispatchTensor>,
    ) -> Result<Option<(Self, Vec<DispatchTensor>)>, ExecutionError> {
        #[cfg(all(cube_backend, feature = "fusion"))]
        if let Some(first) = inputs.first()
            && let Ok(t) = fused(first)
        {
            let values = inputs
                .iter()
                .map(|v| fused(v).cloned())
                .collect::<Result<_, _>>()?;
            let mut pinned = Vec::new();
            let bindings = burn_cubecl::graph::resolve_bindings(values)?
                .into_iter()
                .map(|mut v| {
                    // A pitched weight would otherwise specialize the first step
                    // differently from its contiguous replay storage.
                    if !v.is_contiguous() || v.meta.is_tiled() {
                        v = burn_cubecl::graph::snapshot_resolved(v);
                    }
                    // Converted float state must still be eligible for the same
                    // final use as an originally contiguous optimizer buffer.
                    if !v.dtype.is_float() {
                        pinned.push(v.clone());
                    }
                    from_fused(burn_cubecl::graph::bind(v))
                })
                .collect::<Vec<_>>();
            let ids = bindings
                .iter()
                .map(|v| Ok(fused(v)?.id))
                .collect::<Result<_, ExecutionError>>()?;
            return Ok(Some((
                Self {
                    guard: t.client.record_step(ids)?,
                    _pinned: pinned,
                },
                bindings,
            )));
        }
        let _ = inputs;
        Ok(None)
    }

    /// Close the fusion sequence with these result bindings.
    pub fn finish(
        self,
        outputs: &[DispatchTensor],
        state_len: usize,
    ) -> Result<EagerPlan, ExecutionError> {
        #[cfg(all(cube_backend, feature = "fusion"))]
        {
            let outputs = outputs
                .iter()
                .map(|t| Ok(fused(t)?.to_ir_out()))
                .collect::<Result<_, ExecutionError>>()?;
            Ok(EagerPlan {
                recording: self.guard.finish(outputs, state_len)?,
            })
        }
        #[cfg(not(all(cube_backend, feature = "fusion")))]
        {
            let _ = (outputs, state_len);
            unreachable!()
        }
    }
}

impl EagerPlan {
    /// Copy the initial state in one batch of fusion reads.
    pub fn snapshots(
        &self,
        state: &[DispatchTensor],
    ) -> Result<Vec<DispatchTensor>, ExecutionError> {
        #[cfg(all(cube_backend, feature = "fusion"))]
        {
            use burn_cubecl::graph::{bind, resolve_bindings, snapshot_resolved};
            let values = state
                .iter()
                .map(|v| fused(v).cloned())
                .collect::<Result<_, _>>()?;
            Ok(resolve_bindings(values)?
                .into_iter()
                .map(|v| from_fused(bind(snapshot_resolved(v))))
                .collect())
        }
        #[cfg(not(all(cube_backend, feature = "fusion")))]
        {
            let _ = state;
            unreachable!()
        }
    }

    /// Random inputs in eager draw order.
    pub fn samples(&self) -> &[burn_ir::RandomOpIr] {
        #[cfg(all(cube_backend, feature = "fusion"))]
        return self.recording.samples();
        #[cfg(not(all(cube_backend, feature = "fusion")))]
        unreachable!()
    }

    /// Rebind eager operations to private storage and replay their fusion queue.
    ///
    /// # Safety
    ///
    /// Provide private draw slots followed by compatible graph inputs on the
    /// original device and stream. The draws and trailing state slots must be
    /// independent private allocations and may be overwritten.
    pub unsafe fn execute(
        &self,
        inputs: &[DispatchTensor],
        state_len: usize,
    ) -> Result<Vec<DispatchTensor>, ExecutionError> {
        #[cfg(all(cube_backend, feature = "fusion"))]
        {
            let ids = inputs
                .iter()
                .map(|t| Ok(fused(t)?.id))
                .collect::<Result<_, ExecutionError>>()?;
            // Safety: the caller guarantees the ordered, private bindings.
            let results = unsafe {
                fused(&inputs[0])?
                    .client
                    .execute_step(&self.recording, ids, state_len)?
            };
            Ok(results.into_iter().map(from_fused).collect())
        }
        #[cfg(not(all(cube_backend, feature = "fusion")))]
        {
            let _ = (inputs, state_len);
            unreachable!()
        }
    }
}
