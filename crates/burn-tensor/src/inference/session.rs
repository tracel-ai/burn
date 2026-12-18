//! A cache belongs to one execution stream. Every recording binds the same state
//! allocations, even when a different batch shape or a separate update runs next.
use super::{
    GraphTensors, GraphValue, RecordedGraph, SharedSlots, input_spec, record_graph,
    training::{detach, detached, training_batch},
};
use crate::{
    DType, Device, ExecutionError, Shape, StreamId, Tensor, TensorData,
    bridge::{BridgeKind, BridgeTensor},
};
use burn_dispatch::{DispatchTensor, inference};
use std::collections::VecDeque;

type Signature = Vec<(Shape, DType)>;
const MAX_BATCH_GRAPHS: usize = 4;

struct Entry {
    graph: RecordedGraph,
    batch_len: usize,
    metrics: usize,
    has_inputs: bool,
}

enum Storage {
    Values(GraphTensors),
    // Private allocations can only be accessed through the owning session.
    Bound {
        slots: Vec<DispatchTensor>,
        kinds: Vec<BridgeKind>,
    },
}

/// Internal execution context shared by the learner's microbatch and update graphs.
#[doc(hidden)]
pub struct GraphSession<I, O> {
    marker: core::marker::PhantomData<fn(I) -> O>,
    stream: StreamId,
    device: Device,
    state: Storage,
    signature: Signature,
    batches: Vec<Entry>,
    pending: VecDeque<Signature>,
    update: Option<Entry>,
    input_layout: Option<(Shape, DType)>,
    input_slot: Option<inference::InputSlot>,
}

impl<I: GraphValue, O: GraphValue> GraphSession<I, O> {
    pub fn new(device: &Device, values: GraphTensors) -> Result<Self, ExecutionError> {
        let device = device.clone().inner();
        let values = detach(values);
        let signature = signature(&device, &values)?;
        Ok(Self {
            device,
            stream: StreamId::current(),
            state: Storage::Values(values),
            marker: core::marker::PhantomData,
            signature,
            batches: Vec::new(),
            pending: VecDeque::new(),
            update: None,
            input_layout: None,
            input_slot: None,
        })
    }

    fn check_stream(&self) -> Result<(), ExecutionError> {
        if self.stream != StreamId::current() {
            return Err(ExecutionError::with_context(
                "Training graph used on another stream",
            ));
        }
        Ok(())
    }

    /// Copy only at observation boundaries, or before handing state to arbitrary Rust code.
    pub fn snapshot(&self) -> Result<GraphTensors, ExecutionError> {
        self.check_stream()?;
        self.state.snapshot()
    }

    /// The first device capture failure, if any graph uses interpreted replay.
    pub fn capture_error(&self) -> Option<&ExecutionError> {
        self.batches
            .iter()
            .chain(&self.update)
            .find_map(|entry| entry.graph.hardware.as_ref().err())
    }

    fn commit(&mut self, state: GraphTensors) -> Result<(), ExecutionError> {
        if signature(&self.device, &state)? != self.signature {
            return Err(ExecutionError::with_context(
                "Training step changed its state signature",
            ));
        }
        match &self.state {
            Storage::Values(_) => self.state = Storage::Values(state),
            Storage::Bound { slots, .. } => {
                let mut outputs = state.0.into_iter().map(Into::into).collect::<Vec<_>>();
                // Safety: only this session writes its disjoint slots, on the original stream.
                unsafe { inference::refresh_state(slots, &mut outputs, 0..slots.len())? };
            }
        }
        Ok(())
    }

    /// Record the common shape immediately. A different shape must recur before
    /// it earns a recording. The history of misses is bounded too.
    pub fn step(
        &mut self,
        batch: I,
        step: impl FnOnce(GraphTensors, I) -> (GraphTensors, O),
    ) -> Result<O, ExecutionError> {
        self.run_batch(batch, None, |state, batch| {
            step(state, training_batch(batch.unpack()))
        })
    }

    /// Pass a detached vector of changing coefficients alongside the autodiff batch.
    ///
    /// # Errors
    ///
    /// Rejects another stream, incompatible batch or changed input layout. Inputs
    /// must be a nonempty vector of F32 or F64. Execution errors are propagated.
    pub fn step_with_inputs(
        &mut self,
        batch: I,
        inputs: TensorData,
        step: impl FnOnce(GraphTensors, I, Tensor<1>) -> (GraphTensors, O),
    ) -> Result<O, ExecutionError> {
        self.run_batch(batch, Some(inputs), |state, mut tensors| {
            let batch = training_batch(I::decode(&mut tensors));
            step(state, batch, tensors.unpack())
        })
    }

    fn check_inputs(
        &self,
        entry: Option<&Entry>,
        inputs: Option<&TensorData>,
    ) -> Result<(), ExecutionError> {
        self.check_stream()?;
        if entry.is_some_and(|entry| entry.has_inputs != inputs.is_some()) {
            return Err(ExecutionError::with_context(
                "Training graph input count changed",
            ));
        }
        if let Some(data) = inputs {
            let shape = data.shape();
            let dtype = data.dtype();
            let valid = match &self.input_layout {
                Some((expected, kind)) => shape == expected && dtype == *kind,
                None => {
                    matches!(shape.as_slice(), [n] if *n > 0)
                        && matches!(dtype, DType::F32 | DType::F64)
                        && self.device.supports_dtype(dtype)
                }
            };
            if !valid {
                return Err(ExecutionError::with_context(format!(
                    "Invalid training graph input vector {shape:?} with dtype {dtype:?}"
                )));
            }
        }
        Ok(())
    }

    fn run_batch(
        &mut self,
        batch: I,
        inputs: Option<TensorData>,
        step: impl FnOnce(GraphTensors, GraphTensors) -> (GraphTensors, O),
    ) -> Result<O, ExecutionError> {
        self.check_inputs(self.batches.first(), inputs.as_ref())?;
        let batch = detached(batch);
        let key = signature(&self.device, &batch)?;
        let entry = self
            .batches
            .iter_mut()
            .find(|entry| entry.graph.signature[..entry.batch_len] == key);
        if let Some(entry) = entry {
            let (output, state) =
                entry.replay(batch, inputs, self.input_slot.as_ref(), &self.state)?;
            if let Some(state) = state {
                self.commit(state)?;
            }
            return Ok(output.unpack());
        }
        let run = |state, batch: GraphTensors| {
            let (next, result) = step(state, batch);
            (next, detached(result))
        };
        if !self.batches.is_empty()
            && (self.batches.len() >= MAX_BATCH_GRAPHS || !self.pending.contains(&key))
        {
            if self.pending.len() == MAX_BATCH_GRAPHS {
                self.pending.pop_front();
            }
            self.pending.push_back(key);
            let mut batch = batch;
            if let Some(data) = inputs {
                input_tensor(data, &self.device).encode(&mut batch);
            }
            let (state, result) = run(self.snapshot()?, batch);
            self.commit(detach(state))?;
            return Ok(result.unpack());
        }
        let (entry, result) = self.record(batch, inputs, run)?;
        self.batches.push(entry);
        Ok(result.unpack())
    }

    /// Run a batch-independent update against the same parameter and gradient slots.
    pub fn update(
        &mut self,
        step: impl FnOnce(GraphTensors) -> GraphTensors,
    ) -> Result<(), ExecutionError> {
        self.run_update(None, |state, _| step(state))
    }

    /// Run a batch-independent update with detached coefficients.
    ///
    /// # Errors
    ///
    /// The same input and execution checks apply as in [Self::step_with_inputs].
    pub fn update_with_inputs(
        &mut self,
        inputs: TensorData,
        step: impl FnOnce(GraphTensors, Tensor<1>) -> GraphTensors,
    ) -> Result<(), ExecutionError> {
        self.run_update(Some(inputs), |state, inputs| step(state, inputs.unpack()))
    }

    fn run_update(
        &mut self,
        inputs: Option<TensorData>,
        step: impl FnOnce(GraphTensors, GraphTensors) -> GraphTensors,
    ) -> Result<(), ExecutionError> {
        self.check_inputs(self.update.as_ref(), inputs.as_ref())?;
        if let Some(entry) = &mut self.update {
            let (_, state) = entry.replay(
                GraphTensors::default(),
                inputs,
                self.input_slot.as_ref(),
                &self.state,
            )?;
            if let Some(state) = state {
                self.commit(state)?;
            }
        } else {
            let (entry, _) = self.record(GraphTensors::default(), inputs, |state, inputs| {
                (step(state, inputs), GraphTensors::default())
            })?;
            self.update = Some(entry);
        }
        Ok(())
    }

    fn record(
        &mut self,
        mut inputs: GraphTensors,
        data: Option<TensorData>,
        step: impl FnOnce(GraphTensors, GraphTensors) -> (GraphTensors, GraphTensors),
    ) -> Result<(Entry, GraphTensors), ExecutionError> {
        let batch_len = inputs.0.len();
        let has_inputs = data.is_some();
        let mut shared = SharedSlots::default();
        if let Some(data) = data {
            if let Some(slot) = &self.input_slot {
                // Safety: the session checked the stream and exclusively owns this slot.
                unsafe { slot.write(data)? };
                shared.input = Some(slot.tensor());
                // The closure can retain its input. Never expose writable storage.
                inputs.0.push_back(BridgeTensor::from_parts(
                    BridgeKind::Float,
                    inference::snapshot(slot.tensor())?,
                ));
            } else {
                input_tensor(data, &self.device).encode(&mut inputs);
            }
        }
        let state_start = inputs.0.len();
        inputs.0.append(&mut self.snapshot()?.0);
        if let Storage::Bound { slots, .. } = &self.state {
            shared.state = Some(slots);
        }
        let n = self.signature.len();
        let mut metrics = 0;
        let mut graph = record_graph(&self.device, inputs, Some(n), shared, |mut batch| {
            let state = GraphTensors(batch.0.split_off(state_start));
            let (next, mut result) = step(state, batch);
            metrics = result.0.len();
            result.0.append(&mut detach(next).0);
            result
        })?;
        if graph.trace.outputs.len() != metrics + n {
            return Err(ExecutionError::with_context(
                "Training step changed the number of state tensors",
            ));
        }
        if has_inputs {
            self.input_layout = Some(graph.signature[batch_len].clone());
            if graph.hardware.is_ok() && self.input_slot.is_none() {
                let input = &graph.slots[graph.slots.len() - n - 1];
                self.input_slot = Some(inference::InputSlot::resolve(input)?);
            }
        }
        if graph.hardware.is_ok() {
            if let Storage::Values(values) = &self.state {
                self.state = Storage::Bound {
                    slots: graph.slots[graph.slots.len() - n..].to_vec(),
                    kinds: values.0.iter().map(BridgeTensor::kind).collect(),
                };
            }
            graph.signature.truncate(batch_len);
        } else {
            self.commit(graph.snapshot(metrics..metrics + n)?)?;
        }
        let result = graph.snapshot(0..metrics)?;
        Ok((
            Entry {
                graph,
                batch_len,
                metrics,
                has_inputs,
            },
            result,
        ))
    }
}

impl Storage {
    fn snapshot(&self) -> Result<GraphTensors, ExecutionError> {
        match self {
            Storage::Values(values) => Ok(values.clone()),
            Storage::Bound { slots, kinds } => {
                let mut state = GraphTensors::default();
                for (slot, kind) in slots.iter().zip(kinds) {
                    state
                        .0
                        .push_back(BridgeTensor::from_parts(*kind, inference::snapshot(slot)?));
                }
                Ok(state)
            }
        }
    }
}

impl Entry {
    fn replay(
        &mut self,
        mut batch: GraphTensors,
        inputs: Option<TensorData>,
        slot: Option<&inference::InputSlot>,
        state: &Storage,
    ) -> Result<(GraphTensors, Option<GraphTensors>), ExecutionError> {
        let software = self.graph.hardware.is_err();
        if software {
            if let Some(data) = inputs {
                input_tensor(data, &self.graph.device).encode(&mut batch);
            }
            batch.0.append(&mut state.snapshot()?.0);
        } else if let Some(data) = inputs {
            let slot = slot.expect("Hardware recordings with inputs retain the session slot");
            // Safety: all graphs sharing this private allocation run on the checked stream.
            unsafe { slot.write(data)? };
        }
        // The session checked the stream and matched the batch signature. State
        // is validated on every commit and stays bound on hardware replay.
        self.graph.execute_validated(batch)?;
        let output = self.graph.snapshot(0..self.metrics)?;
        let next = software
            .then(|| {
                self.graph
                    .snapshot(self.metrics..self.graph.trace.outputs.len())
            })
            .transpose()?;
        Ok((output, next))
    }
}

fn input_tensor(data: TensorData, device: &Device) -> Tensor<1> {
    let dtype = data.dtype();
    Tensor::from_data(data, (device, dtype))
}

fn signature(device: &Device, values: &GraphTensors) -> Result<Signature, ExecutionError> {
    values
        .0
        .iter()
        .enumerate()
        .map(|(i, t)| input_spec(device, i, t))
        .collect()
}

#[cfg(all(test, any(feature = "cuda", feature = "flex")))]
mod tests {
    use super::*;

    fn device() -> Device {
        #[cfg(feature = "cuda")]
        return Device::cuda(crate::DeviceIndex::Default);
        #[cfg(not(feature = "cuda"))]
        Device::flex()
    }

    #[test]
    fn coefficients_change_across_cached_batches_misses_and_updates() {
        let device = device();
        let initial = GraphTensors::collect(Tensor::<1>::zeros([1], &device));
        let mut session = GraphSession::new(&device, initial).unwrap();
        let mut outputs = Vec::new();
        for (n, scale) in [(2, 1_f32), (2, 3.), (1, -1.), (1, 2.), (1, 5.), (2, 4.)] {
            let batch = Tensor::<1>::ones([n], &device);
            let value = session
                .step_with_inputs(batch, [scale].into(), |state, batch, inputs| {
                    assert!(!inputs.device().is_autodiff());
                    let next = state.unpack::<Tensor<1>>() + batch.inner().sum() * inputs;
                    (GraphTensors::collect(next.clone()), next)
                })
                .unwrap();
            outputs.push(value);
            session
                .update_with_inputs([scale + 1.].into(), |state, inputs| {
                    GraphTensors::collect(state.unpack::<Tensor<1>>() - inputs)
                })
                .unwrap();
        }
        #[cfg(feature = "cuda")]
        assert!(
            session.capture_error().is_none(),
            "{:?}",
            session.capture_error()
        );
        let values = outputs
            .into_iter()
            .map(Tensor::into_scalar::<f32>)
            .collect::<Vec<_>>();
        assert_eq!(values, [2., 6., 1., 3., 5., 7.]);
        let state = session.snapshot().unwrap().unpack::<Tensor<1>>();
        assert_eq!(state.into_scalar::<f32>(), 2.);
    }

    #[test]
    fn rejected_inputs_leave_the_update_state_intact() {
        let device = device();
        let initial = GraphTensors::collect(Tensor::<1>::zeros([1], (&device, DType::F64)));
        let mut session = GraphSession::<Tensor<1>, Tensor<1>>::new(&device, initial).unwrap();
        for data in [
            TensorData::from([1_i32]),
            TensorData::from([[1_f64]]),
            TensorData::new(Vec::<f32>::new(), [0]),
        ] {
            assert!(
                session
                    .update_with_inputs(data, |_, _| unreachable!())
                    .is_err()
            );
        }
        let offset = 1. + f64::EPSILON;
        session
            .update_with_inputs([offset].into(), |state, inputs| {
                GraphTensors::collect(state.unpack::<Tensor<1>>() + inputs)
            })
            .unwrap();
        assert!(session.update(|_| unreachable!()).is_err());
        for data in [TensorData::from([2_f32]), TensorData::from([2_f64, 3.])] {
            assert!(
                session
                    .update_with_inputs(data, |_, _| unreachable!())
                    .is_err()
            );
        }
        StreamId::allocate().executes(|| {
            assert!(
                session
                    .update_with_inputs([3_f64].into(), |_, _| unreachable!())
                    .is_err()
            );
        });
        session
            .update_with_inputs([-1_f64].into(), |_, _| unreachable!())
            .unwrap();
        let state = session.snapshot().unwrap().unpack::<Tensor<1>>();
        assert_eq!(state.into_scalar::<f64>(), f64::EPSILON);
    }

    #[test]
    fn batch_and_update_recordings_share_one_state() {
        let device = device();
        let initial = GraphTensors::collect(Tensor::<1>::zeros([1], &device));
        let mut session = GraphSession::new(&device, initial).unwrap();
        let mut outputs = Vec::new();
        for n in [2, 2, 1, 1, 1, 2, 3] {
            let batch = Tensor::<1>::ones([n], &device);
            let output = session
                .step(batch, |state, batch| {
                    let value = state.unpack::<Tensor<1>>() + batch.inner().sum();
                    (GraphTensors::collect(value.clone()), value)
                })
                .unwrap();
            outputs.push(output);
            session
                .update(|state| GraphTensors::collect(state.unpack::<Tensor<1>>() * 2.))
                .unwrap();
        }
        assert_eq!(session.batches.len(), 2);
        #[cfg(feature = "cuda")]
        for entry in session.batches.iter().chain(&session.update) {
            assert!(
                entry.graph.hardware.is_ok(),
                "{:?}",
                entry.graph.hardware.as_ref().err()
            );
        }
        let values = outputs
            .into_iter()
            .map(Tensor::into_scalar::<f32>)
            .collect::<Vec<_>>();
        assert_eq!(values, [2., 6., 13., 27., 55., 112., 227.]);
        assert_eq!(
            session
                .snapshot()
                .unwrap()
                .unpack::<Tensor<1>>()
                .into_scalar::<f32>(),
            454.
        );
    }
}
