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
