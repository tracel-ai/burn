//! Retain the operations submitted by one eager step, including their last-use information.
use crate::{
    FusionRuntime, FusionTensor, UnfusedOp,
    stream::{Operation, StreamId},
};
use burn_backend::ExecutionError;
use burn_ir::{FloatOperationIr, HandleContainer, OperationIr, RandomOpIr, TensorId, TensorIr};
use std::collections::{HashMap, HashSet};

/// A single stream's eager operations with the original fusion boundaries.
pub struct Recording<R: FusionRuntime> {
    pub(crate) stream: StreamId,
    ops: Vec<(OperationIr, UnfusedOp<R>)>,
    pending: Vec<(OperationIr, UnfusedOp<R>)>,
    feedback: HashMap<TensorId, TensorId>,
    state_len: usize,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorIr>,
    constants: HashMap<TensorId, R::FusionHandle>,
    produced: HashSet<TensorId>,
    samples: Vec<RandomOpIr>,
    reusable: HashSet<TensorId>,
    error: Option<ExecutionError>,
}

// A standalone operation cannot select a destination for a later output.
// Hold the old value through its execution, just as replay holds every slot.
struct PinnedInput<R: FusionRuntime> {
    id: TensorId,
    op: UnfusedOp<R>,
}

impl<R: FusionRuntime> core::fmt::Debug for PinnedInput<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("PinnedInput").field(&self.id).finish()
    }
}

impl<R: FusionRuntime> Operation<R> for PinnedInput<R> {
    fn execute(
        &self,
        handles: &mut HandleContainer<R::FusionHandle>,
    ) -> Result<(), ExecutionError> {
        let _pin = handles.get_handle_ref(&self.id).cloned();
        self.op.execute(handles)
    }
    fn skipped(&self) {
        self.op.skipped()
    }
}

#[derive(Debug)]
struct Draw;

impl<R: FusionRuntime> Operation<R> for Draw {
    fn execute(&self, _: &mut HandleContainer<R::FusionHandle>) -> Result<(), ExecutionError> {
        Ok(())
    }
}

impl<R: FusionRuntime> Recording<R> {
    pub(crate) fn new(stream: StreamId, inputs: Vec<TensorId>) -> Self {
        let produced = inputs.iter().copied().collect();
        Self {
            stream,
            inputs,
            ops: vec![],
            pending: vec![],
            feedback: HashMap::new(),
            state_len: 0,
            outputs: vec![],
            constants: HashMap::new(),
            produced,
            samples: vec![],
            reusable: HashSet::new(),
            error: None,
        }
    }

    pub(crate) fn enqueue(
        &mut self,
        repr: OperationIr,
        op: UnfusedOp<R>,
        handles: &HandleContainer<R::FusionHandle>,
    ) -> Option<(OperationIr, UnfusedOp<R>)> {
        self.push(&repr, &op, handles);
        // Keep submitting the forward and backward passes eagerly. Only the
        // suffix starting at a potential state update needs the output ids.
        if self.pending.is_empty()
            && !matches!(
                &repr,
                OperationIr::NumericFloat(_, burn_ir::NumericOperationIr::MulScalar(scale))
                    if scale.lhs.status == burn_ir::TensorStatus::ReadWrite
                        && self.inputs.contains(&scale.lhs.id)
            )
        {
            return Some((repr, op));
        }
        self.pending.push((repr, op));
        None
    }

    pub(crate) fn flush(&mut self, server: &mut crate::FusionServer<R>) {
        for (repr, op) in core::mem::take(&mut self.pending) {
            let op = match &repr {
                OperationIr::NumericFloat(_, burn_ir::NumericOperationIr::MulScalar(scale))
                    if self.feedback.contains_key(&scale.lhs.id) =>
                {
                    UnfusedOp::new(
                        PinnedInput {
                            id: scale.lhs.id,
                            op,
                        },
                        self.stream,
                    )
                }
                _ => op,
            };
            server
                .streams
                .register(self.stream, repr, op, &mut server.handles);
        }
    }

    // Wait for output ids so the eager planner can prefer the same state
    // destinations as the recording. Ordinary eager ownership checks still apply.
    pub(crate) fn warmup(
        &mut self,
        server: &mut crate::FusionServer<R>,
        outputs: &[TensorIr],
        state_len: usize,
    ) {
        if state_len <= self.inputs.len() && state_len <= outputs.len() {
            self.state_len = state_len;
            self.feedback = self.inputs[self.inputs.len() - state_len..]
                .iter()
                .copied()
                .zip(outputs[outputs.len() - state_len..].iter().map(|t| t.id))
                .collect();
            // The old momentum must have one consuming read. An earlier
            // read could have exposed a view, even as a returned metric.
            for (op, _) in &self.ops {
                for t in op.inputs() {
                    if t.status != burn_ir::TensorStatus::ReadWrite
                        || !matches!(
                            op,
                            OperationIr::NumericFloat(_, burn_ir::NumericOperationIr::MulScalar(_))
                        )
                    {
                        self.feedback.remove(&t.id);
                    }
                }
            }
            for t in outputs {
                self.feedback.remove(&t.id);
            }
        }
        let _pinned = self
            .inputs
            .iter()
            .filter(|id| !self.feedback.contains_key(id))
            .filter_map(|id| server.handles.get_handle_ref(id).cloned())
            .collect::<Vec<_>>();
        let _scope = PrivateStep::enter(HashSet::new(), self.feedback.clone());
        self.flush(server);
        server.drain_stream(self.stream);
    }

    fn push(
        &mut self,
        repr: &OperationIr,
        op: &UnfusedOp<R>,
        handles: &HandleContainer<R::FusionHandle>,
    ) {
        if self.error.is_some() {
            return;
        }
        if matches!(
            repr,
            OperationIr::Custom(_)
                | OperationIr::NumericInt(_, burn_ir::NumericOperationIr::IntRandom(_))
        ) {
            self.error = Some(ExecutionError::with_context(
                "Unsupported operation during eager recording",
            ));
            return;
        }
        for t in repr.inputs() {
            if !self.produced.contains(&t.id) {
                if matches!(repr, OperationIr::Drop(_)) {
                    return;
                }
                let Some(h) = handles.get_handle_ref(&t.id) else {
                    self.error = Some(ExecutionError::with_context(format!(
                        "Missing eager graph operand {:?}",
                        t.id
                    )));
                    return;
                };
                self.constants.insert(t.id, h.clone());
                self.produced.insert(t.id);
            }
        }
        self.produced.extend(repr.outputs().map(|t| t.id));
        let op = if let OperationIr::Float(_, FloatOperationIr::Random(draw)) = repr {
            // The draw is refreshed before replay. Keep its original position in
            // the queue so fusion sees the same break as during eager execution.
            self.samples.push(draw.clone());
            UnfusedOp::new(Draw, self.stream)
        } else {
            op.clone()
        };
        self.ops.push((repr.clone(), op));
    }

    /// Float draws to refresh before each replay, in original seed order.
    pub fn samples(&self) -> &[RandomOpIr] {
        &self.samples
    }

    pub(crate) fn finish(
        mut self,
        outputs: Vec<TensorIr>,
        handles: &HandleContainer<R::FusionHandle>,
    ) -> Result<Self, ExecutionError> {
        if let Some(err) = self.error.take() {
            return Err(err);
        }
        // A closed-over constant may be returned without being used by an op.
        for output in &outputs {
            if !self.produced.contains(&output.id) {
                let handle = handles
                    .get_handle_ref(&output.id)
                    .ok_or_else(|| ExecutionError::with_context("Unknown eager graph output"))?;
                self.constants.insert(output.id, handle.clone());
            }
        }
        // A mask used only as a multiplier cannot escape through a view.
        // Refill it before replay and allow its final consumer to reuse it.
        self.reusable.extend(self.samples.iter().map(|d| d.out.id));
        if !self.reusable.is_empty() {
            for (op, _) in &self.ops {
                if !matches!(
                    op,
                    OperationIr::NumericFloat(_, burn_ir::NumericOperationIr::Mul(_))
                ) {
                    for tensor in op.inputs() {
                        self.reusable.remove(&tensor.id);
                    }
                }
            }
            for output in &outputs {
                self.reusable.remove(&output.id);
            }
        }
        self.outputs = outputs;
        self.produced = HashSet::new();
        Ok(self)
    }

    pub(crate) fn execute(
        &self,
        server: &mut crate::FusionServer<R>,
        values: &[TensorId],
        state_len: usize,
    ) -> Result<Vec<R::FusionHandle>, ExecutionError> {
        if state_len != 0 && state_len != self.state_len {
            return Err(ExecutionError::with_context(
                "Replay must bind the recorded state slots",
            ));
        }
        if values.len() != self.samples.len() + self.inputs.len() {
            return Err(ExecutionError::with_context(
                "Wrong number of eager bindings",
            ));
        }
        server.drain_stream(self.stream);
        let mut handles = HandleContainer::new();
        for (id, value) in self
            .samples
            .iter()
            .map(|s| s.out.id)
            .chain(self.inputs.iter().copied())
            .zip(values)
        {
            let h = server
                .handles
                .get_handle_ref(value)
                .ok_or_else(|| ExecutionError::with_context("Missing graph binding"))?;
            handles.register_handle(id, h.clone());
        }
        for (id, h) in &self.constants {
            handles.register_handle(*id, h.clone());
        }
        // External bindings are held by the caller for the entire run. Only
        // temporaries produced and consumed inside this queue can be unique.
        let mut reusable = self.reusable.clone();
        if state_len != 0 {
            reusable.extend(self.feedback.keys().copied());
        }
        let _scope = PrivateStep::enter(reusable, self.feedback.clone());
        for (repr, op) in &self.ops {
            server
                .streams
                .register(self.stream, repr.clone(), op.clone(), &mut handles);
        }
        server.streams.drain(&mut handles, self.stream);
        self.outputs
            .iter()
            .map(|o| {
                if let Some(err) = handles.error(&o.id) {
                    return Err(ExecutionError::from(err.clone()));
                }
                handles
                    .get_handle_ref(&o.id)
                    .cloned()
                    .ok_or_else(|| ExecutionError::with_context("Missing eager graph result"))
            })
            .collect()
    }

    pub(crate) fn tensors(
        &self,
        client: &crate::client::GlobalFusionClient<R>,
        ids: Vec<TensorId>,
    ) -> Vec<FusionTensor<R>> {
        self.outputs
            .iter()
            .zip(ids)
            .map(|(t, id)| {
                FusionTensor::new(id, t.shape.clone(), t.dtype, client.clone(), self.stream)
            })
            .collect()
    }
}

struct Reuse {
    inputs: HashSet<TensorId>,
    feedback: HashMap<TensorId, TensorId>,
}
thread_local! {
    static PRIVATE_STEP: std::cell::RefCell<Option<Reuse>> = const { std::cell::RefCell::new(None) };
}

struct PrivateStep(Option<Reuse>);
impl PrivateStep {
    fn enter(inputs: HashSet<TensorId>, feedback: HashMap<TensorId, TensorId>) -> Self {
        Self(PRIVATE_STEP.replace(Some(Reuse { inputs, feedback })))
    }
}
impl Drop for PrivateStep {
    fn drop(&mut self) {
        PRIVATE_STEP.replace(self.0.take());
    }
}

/// Whether this worker is executing a closed step over pinned inputs.
pub fn in_private_step() -> bool {
    PRIVATE_STEP.with_borrow(Option::is_some)
}

/// Whether the final use of this tensor can consume a private graph input.
pub fn reusable_input(id: TensorId) -> bool {
    PRIVATE_STEP.with_borrow(|step| step.as_ref().is_some_and(|s| s.inputs.contains(&id)))
}

/// The output that should occupy this input's slot, if one was identified.
pub fn feedback_output(id: TensorId) -> Option<TensorId> {
    PRIVATE_STEP.with_borrow(|step| step.as_ref()?.feedback.get(&id).copied())
}
