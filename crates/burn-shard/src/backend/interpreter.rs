use burn_backend::RandomKey;
use std::{any::Any, collections::HashMap};

use burn_backend::{DType, DTypeUsageSet, DeviceSettings, ExecutionError, Shape, TensorData};
use burn_ir::{
    BaseOperationIr, CapturedGraphId, HandleKind, IrBackend, IrVisitorMut, OperationIr,
    TensorError, TensorId, TensorIr, TensorStatus,
};
use burn_router::TensorInterpreter;
use burn_std::{
    QuantConfig, Slice,
    distributed::{ReshardingTally, Shards, ShardsError},
    future::DynFut,
};

use super::{
    CollectiveMember, CollectiveOpRegistry, MemberDevice, ShardCustomOps, ShardError, SplitGathers,
    batch_reader::BatchReader,
    custom_ops::{CustomOpRuleMap, MemberCustomOps},
    graph::MemberGraphs,
    plan::{Execution, OpPlan},
    reshardings::{OpName, ReshardingRecorder},
    shardings::Shardings,
    shards::MemberShards,
    tensor::ShardedTensor,
};
use crate::{Resharding, ShardMember, Sharding, ShardingError};

/// A sharded compute device's [`ShardInterpreter`] as a trait object, so the [`ShardClient`] of every sharded compute device
/// has one type whatever backend the members run.
///
/// It interprets the sharded compute device's IR in burn-router's sense, as [`TensorInterpreter`] does one device's.
///
/// [`ShardClient`]: super::ShardClient
pub trait DynShardInterpreter: Send {
    /// A fresh id for a tensor the client is about to create.
    fn new_tensor_id(&mut self) -> TensorId;

    /// Where the shards of the tensor `id` sit.
    ///
    /// # Panics
    ///
    /// When the tensor is not on the sharded compute device.
    fn sharding(&self, id: &TensorId) -> Sharding;

    /// How many members the tensors are split over.
    fn num_members(&self) -> usize;

    /// Every resharding an op asked for that sends part of an input between members, tallied by
    /// operation and shardings, in the order each tally was first recorded.
    fn reshardings(&self) -> &[ReshardingTally];

    /// A new tensor holding `data`, uploaded whole to every member.
    fn register_tensor_data(&mut self, data: TensorData) -> TensorId;

    /// A new tensor of the shards a caller made, a `Shards<HandleKind<B>>` of the members'
    /// backend, with its whole shape and dtype.
    ///
    /// # Errors
    ///
    /// When the shards are of another backend than the members', or do not make up one tensor
    /// as their sharding says.
    fn register_shards(&mut self, shards: Box<dyn Any + Send>)
    -> Result<JoinedTensor, ShardsError>;

    /// The shards of `tensor`, as a `Shards<HandleKind<B>>`.
    fn take_shards(&mut self, tensor: TensorIr) -> Box<dyn Any + Send>;

    /// Runs `op` on every member's shards, after resharding each input as the op's
    /// rule asks for.
    fn register_op(&mut self, op: OperationIr);

    /// The whole value of `tensor`, its shards gathered onto the first member and read there.
    fn read(&mut self, tensor: TensorIr) -> DynFut<Result<TensorData, ExecutionError>>;

    /// The whole values of `tensors` in order, their shards gathered onto the first member and
    /// read together through one backend transaction for non-quantized tensors.
    ///
    /// # Assumptions
    ///
    /// - Every tensor in `tensors` is live on this interpreter (`ReadOnly` or `ReadWrite`), and
    ///   any `ReadWrite` entry is the last occurrence of its id in `tensors`.
    ///
    /// # Guarantees
    ///
    /// - Submits all non-quantized reads in one backend transaction and all quantized reads before
    ///   returning the future, yielding each tensor's [`TensorData`] in input order.
    /// - When any tensor carries a member failure, submits no reads, releases every `ReadWrite`
    ///   tensor in `tensors` while keeping `ReadOnly` tensors intact, and yields the first failure.
    fn read_tensors(
        &mut self,
        tensors: Vec<TensorIr>,
    ) -> DynFut<Result<Vec<TensorData>, ExecutionError>>;

    /// Waits for every member's work to finish.
    fn sync(&mut self) -> Result<(), ExecutionError>;

    /// Submits every member's queued work without waiting, and returns the first member's error.
    fn flush(&mut self) -> Result<(), ExecutionError>;

    /// Seeds future draws on every member's backend without executing pending operations.
    fn seed(&mut self, seed: u64);

    /// Reserves a key while the random operation is being registered.
    fn next_random_key(&self) -> RandomKey;

    /// What every member can do with `dtype`, since each op runs on all of them.
    fn dtype_usage(&self, dtype: DType) -> DTypeUsageSet;

    /// Prepares every member for a graph capture, and starts planning its work.
    fn graph_prepare(&mut self) -> Result<(), ExecutionError>;

    /// Ends one planning run on every member, and answers whether every member's settled.
    fn graph_end_run(&mut self) -> Result<bool, ExecutionError>;

    /// Starts the next planning run on every member, once the last one ended.
    fn graph_start_run(&mut self) -> Result<(), ExecutionError>;

    /// Starts recording every member's launches, each into a graph of its own.
    fn graph_start_capture(&mut self) -> Result<(), ExecutionError>;

    /// Stops every member's recording, and keeps their graphs under the id returned.
    fn graph_stop_capture(&mut self) -> Result<CapturedGraphId, ExecutionError>;

    /// Replays every member's graph of `graph`.
    ///
    /// # Safety
    ///
    /// The contract of [`Backend::graph_replay`](burn_backend::Backend::graph_replay), for every
    /// member's tensors the graph read or wrote.
    unsafe fn graph_replay(&mut self, graph: CapturedGraphId) -> Result<(), ExecutionError>;

    /// Frees every member's graph of `graph`.
    fn graph_release(&mut self, graph: CapturedGraphId);
}

/// The tensor a caller's shards make up once joined: its id on the sharded compute device, and
/// its whole shape and dtype.
pub struct JoinedTensor {
    pub id: TensorId,
    pub shape: Shape,
    pub dtype: DType,
}

/// The interpreter of a sharded compute device whose members run `B`: one [`TensorInterpreter`] per member, and
/// where each tensor's shards sit.
pub struct ShardInterpreter<B: IrBackend> {
    interpreters: Vec<TensorInterpreter<B>>,
    devices: Vec<B::Device>,
    shardings: Shardings,
    next_id: u64,
    collectives: CollectiveOpRegistry<B>,
    rules: CustomOpRuleMap,
    graphs: MemberGraphs<B>,
    split_gathers: SplitGathers,
    reshardings: ReshardingRecorder,
    /// Scratch Usage: holds taken `(shards, sharding)` entries while validating a batch read so
    /// every tensor is checked before any shard transfer or backend read is submitted.
    read_scratch: Vec<(ShardedTensor<B>, Sharding)>,
}

impl<B: IrBackend> ShardInterpreter<B> {
    /// The members of `devices` run the custom operations of `custom_ops`, and gather a split
    /// input when an op asks for it whole.
    ///
    /// # Errors
    ///
    /// When `custom_ops` are another backend's.
    pub fn new(devices: Vec<B::Device>, custom_ops: ShardCustomOps) -> Result<Self, ShardError> {
        let MemberCustomOps {
            handlers,
            collectives,
            rules,
        } = MemberCustomOps::<B>::try_from(custom_ops)?;
        Ok(Self {
            interpreters: devices
                .iter()
                .map(|device| TensorInterpreter::with_custom_ops(device.clone(), handlers.clone()))
                .collect(),
            devices,
            shardings: Shardings::default(),
            next_id: 0,
            collectives,
            rules,
            graphs: MemberGraphs::default(),
            split_gathers: SplitGathers::Allowed,
            reshardings: ReshardingRecorder::default(),
            read_scratch: Vec::new(),
        })
    }

    /// The same interpreter, gathering a split input as `split_gathers` says.
    pub fn with_split_gathers(self, split_gathers: SplitGathers) -> Self {
        Self {
            split_gathers,
            ..self
        }
    }

    /// Each default dtype is the first of the `members`' own that every member supports, so a
    /// tensor made on the sharded compute device runs on all of them.
    pub fn default_settings(
        &self,
        members: &[MemberDevice<B::Device>],
    ) -> Result<DeviceSettings, ShardError> {
        let settings = || members.iter().map(|it| it.settings);
        Ok(DeviceSettings::new(
            self.first_supported_everywhere(settings().map(|it| it.float_dtype))?,
            self.first_supported_everywhere(settings().map(|it| it.int_dtype))?,
            self.first_supported_everywhere(settings().map(|it| it.bool_dtype))?,
            Self::shared_quantization(settings().map(|it| it.quantization))?,
        ))
    }

    fn shared_quantization(
        configs: impl Iterator<Item = QuantConfig> + Clone,
    ) -> Result<QuantConfig, ShardError> {
        let mut rest = configs.clone();
        let first = rest
            .next()
            .expect("A sharded compute device has at least one member");
        match rest.all(|config| config == first) {
            true => Ok(first),
            false => Err(ShardError::MixedQuantization {
                configs: configs.collect(),
            }),
        }
    }

    fn first_supported_everywhere<T: Copy + Into<DType>>(
        &self,
        candidates: impl Iterator<Item = T> + Clone,
    ) -> Result<T, ShardError> {
        candidates
            .clone()
            .find(|&dtype| {
                let dtype = dtype.into();
                self.devices
                    .iter()
                    .all(|device| B::supports_dtype(device, dtype))
            })
            .ok_or_else(|| ShardError::NoSharedDefault {
                candidates: candidates.map(Into::into).collect(),
            })
    }
}

impl<B: IrBackend> DynShardInterpreter for ShardInterpreter<B> {
    fn new_tensor_id(&mut self) -> TensorId {
        self.next_id += 1;
        TensorId::new(self.next_id)
    }

    fn sharding(&self, id: &TensorId) -> Sharding {
        self.shardings.get(id)
    }

    fn num_members(&self) -> usize {
        self.interpreters.len()
    }

    fn reshardings(&self) -> &[ReshardingTally] {
        self.reshardings.tallies()
    }

    fn register_tensor_data(&mut self, data: TensorData) -> TensorId {
        let id = self.new_tensor_id();
        for interpreter in &mut self.interpreters {
            interpreter.register_tensor_data_id(id, data.clone());
        }
        self.shardings.insert(id, Sharding::Replicated);
        id
    }

    fn register_shards(
        &mut self,
        shards: Box<dyn Any + Send>,
    ) -> Result<JoinedTensor, ShardsError> {
        // Shards of another backend than the members' are on no member's device.
        let Shards { shards, sharding } = *shards
            .downcast::<Shards<HandleKind<B>>>()
            .map_err(|_| ShardsError::Device { shard: 0 })?;
        let shards = MemberShards::new(shards);
        let shape = shards.whole_shape(sharding, &self.devices)?;
        let dtype = shards.dtype();
        let id = self.new_tensor_id();
        self.register_sharded(id, ShardedTensor::new(shards.into_handles()));
        self.shardings.insert(id, sharding);
        Ok(JoinedTensor { id, shape, dtype })
    }

    fn take_shards(&mut self, tensor: TensorIr) -> Box<dyn Any + Send> {
        let sharding = self.shardings.get(&tensor.id);
        let shards = self.sharded_tensor(&tensor, sharding).into_handles();
        Box::new(Shards { shards, sharding })
    }

    fn register_op(&mut self, op: OperationIr) {
        match op {
            // The data was registered with the tensor.
            OperationIr::Init(_) => {}
            OperationIr::Drop(tensor) => self.drop_tensor(tensor.id),
            op => self.run(op),
        }
    }

    fn read(&mut self, tensor: TensorIr) -> DynFut<Result<TensorData, ExecutionError>> {
        if let Some(error) = self.take_member_error(&tensor) {
            self.drop_if_consumed(&tensor);
            let error = ExecutionError::from(error);
            return Box::pin(async move { Err(error) });
        }
        let sharding = self.shardings.get(&tensor.id);
        self.sharded_tensor(&tensor, sharding)
            .into_data(sharding, &self.devices[0])
    }

    fn read_tensors(
        &mut self,
        tensors: Vec<TensorIr>,
    ) -> DynFut<Result<Vec<TensorData>, ExecutionError>> {
        if let Some(error) = self.take_batch_for_read(tensors) {
            self.read_scratch.clear();
            let error = ExecutionError::from(error);
            return Box::pin(async move { Err(error) });
        }
        let mut reader = BatchReader::new(&self.devices[0]);
        for (shards, sharding) in self.read_scratch.drain(..) {
            reader.push(shards, sharding);
        }
        reader.read()
    }

    fn sync(&mut self) -> Result<(), ExecutionError> {
        self.interpreters
            .iter()
            .try_for_each(TensorInterpreter::sync)
    }

    fn flush(&mut self) -> Result<(), ExecutionError> {
        // Every member is flushed, whichever fails first.
        let mut first_error = None;
        for device in &self.devices {
            if let Err(error) = B::flush(device) {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    fn next_random_key(&self) -> RandomKey {
        B::next_random_key(&self.devices[0])
    }

    fn seed(&mut self, seed: u64) {
        self.interpreters
            .iter()
            .for_each(|interpreter| interpreter.seed(seed));
    }

    fn dtype_usage(&self, dtype: DType) -> DTypeUsageSet {
        self.interpreters
            .iter()
            .fold(DTypeUsageSet::all(), |usage, interpreter| {
                usage & interpreter.dtype_usage(dtype)
            })
    }

    fn graph_prepare(&mut self) -> Result<(), ExecutionError> {
        self.graphs.prepare(&self.interpreters)
    }

    fn graph_end_run(&mut self) -> Result<bool, ExecutionError> {
        self.graphs.end_run(&self.interpreters)
    }

    fn graph_start_run(&mut self) -> Result<(), ExecutionError> {
        self.graphs.start_run(&self.interpreters)
    }

    fn graph_start_capture(&mut self) -> Result<(), ExecutionError> {
        self.graphs.start(&self.interpreters)
    }

    fn graph_stop_capture(&mut self) -> Result<CapturedGraphId, ExecutionError> {
        self.graphs.stop(&self.interpreters)
    }

    unsafe fn graph_replay(&mut self, graph: CapturedGraphId) -> Result<(), ExecutionError> {
        // Safety: forwarded verbatim from this method's own contract.
        unsafe { self.graphs.replay(&self.interpreters, graph) }
    }

    fn graph_release(&mut self, graph: CapturedGraphId) {
        self.graphs.release(graph);
    }
}

impl<B: IrBackend> ShardInterpreter<B> {
    fn run(&mut self, mut op: OperationIr) {
        let plan = OpPlan::new(&op, &self.shardings, &self.rules, self.interpreters.len());
        if let Some(error) = self.failure(&op, &plan) {
            return self.fail(&op, &error);
        }
        let temporaries = match self.shard_inputs(&mut op, &plan) {
            Ok(temporaries) => temporaries,
            Err(error) => {
                let reason = format!("An input of `{}` cannot be resharded: {error}", op.name());
                return self.fail(&op, &TensorError::new(ExecutionError::with_context(reason)));
            }
        };
        for (id, sharding) in plan.output_shardings() {
            self.shardings.insert(*id, *sharding);
        }

        match plan.execution() {
            Execution::EveryMember => self.run_on_every_member(&op),
            Execution::FirstMemberCopied => self.run_copied_from_first_member(&op),
            Execution::Collective => self.run_collective(&op),
            Execution::Refused(_) => unreachable!("A refused op fails before it runs"),
        }

        for input in op.inputs() {
            if input.status == TensorStatus::ReadWrite {
                self.shardings.remove(&input.id);
            }
        }
        temporaries.into_iter().for_each(|id| self.drop_tensor(id));
    }

    /// Reshards every input of `op` as the plan asks for. Returns the temporaries to drop after
    /// the op.
    ///
    /// # Errors
    ///
    /// When an input cannot take the sharding the plan asks for, or its shards do not join,
    /// after dropping the temporaries made so far.
    fn shard_inputs(
        &mut self,
        op: &mut OperationIr,
        plan: &OpPlan,
    ) -> Result<Vec<TensorId>, ShardingError> {
        let inputs: Vec<TensorIr> = op.inputs().cloned().collect();
        let name = OpName::new(op);
        let mut resharded = ReshardedInputs::default();
        for input in &inputs {
            if resharded.temporaries.contains_key(&input.id) {
                continue;
            }
            let target = plan.input_sharding(&input.id);
            let current = self.shardings.get(&input.id);
            if current == target {
                continue;
            }
            let consumed = inputs
                .iter()
                .any(|other| other.id == input.id && other.status == TensorStatus::ReadWrite);
            let read = TensorIr {
                status: match consumed {
                    true => TensorStatus::ReadWrite,
                    false => TensorStatus::ReadOnly,
                },
                ..input.clone()
            };
            match self.resharded(&name, &read, current, target) {
                Ok(temporary) => resharded.temporaries.insert(input.id, temporary),
                Err(error) => {
                    let made: Vec<_> = resharded.temporaries.into_values().collect();
                    made.into_iter().for_each(|id| self.drop_tensor(id));
                    return Err(error);
                }
            };
        }
        op.visit_mut(&mut resharded);
        Ok(resharded.temporaries.into_values().collect())
    }

    fn run_on(&mut self, member: usize, op: &OperationIr) {
        let op = self.member_op(member, op);
        self.interpreters[member].register_op(op);
    }

    /// `op` as `member` runs it, on its own shards.
    fn member_op(&self, member: usize, op: &OperationIr) -> OperationIr {
        let mut op = op.clone();
        op.visit_mut(&mut MemberShapes {
            member: ShardMember {
                index: member,
                num_members: self.interpreters.len(),
            },
            shardings: &self.shardings,
        });
        self.localize_slice_ranges(&mut op);
        op
    }

    /// Why `op` fails on every member without running: an input a failure claimed, as a
    /// member's own interpreter fails an op, a rule its inputs cannot follow, or a collective
    /// op with no handler. Checked before any input is resharded, which reads every shard.
    fn failure(&mut self, op: &OperationIr, plan: &OpPlan) -> Option<TensorError> {
        let input_error = self
            .interpreters
            .iter_mut()
            .find_map(|interpreter| interpreter.handles_mut().input_error(op).cloned());
        if let Some(error) = input_error {
            return Some(error.propagated());
        }
        let custom = match op {
            OperationIr::Custom(custom) => custom,
            _ => return None,
        };
        let reason = match plan.execution() {
            Execution::Refused(error) => {
                format!(
                    "`{}` cannot run on the sharded compute device: {error}",
                    custom.id
                )
            }
            Execution::Collective if self.collectives.get(&custom.id).is_none() => format!(
                "No collective handler registered for `{}`. Register one in the \
                 `CollectiveOpRegistry` the sharded compute device is made with.",
                custom.id
            ),
            _ => return None,
        };
        Some(TensorError::new(ExecutionError::with_context(reason)))
    }

    /// Fails the outputs of `op` on every member with `error`, and gives up the inputs it
    /// consumes.
    fn fail(&mut self, op: &OperationIr, error: &TensorError) {
        for out in op.outputs() {
            self.shardings.insert(out.id, Sharding::Replicated);
        }
        for interpreter in &mut self.interpreters {
            interpreter.handles_mut().set_output_errors(op, error);
        }
        for input in op.inputs() {
            if input.status == TensorStatus::ReadWrite {
                self.drop_tensor(input.id);
            }
        }
    }

    /// Runs a custom op once over every member by its collective handler.
    fn run_collective(&mut self, op: &OperationIr) {
        let OperationIr::Custom(custom) = op else {
            unreachable!("Only a custom op is planned collective")
        };
        let ops: Vec<OperationIr> = (0..self.interpreters.len())
            .map(|member| self.member_op(member, op))
            .collect();
        let handler = self
            .collectives
            .get(&custom.id)
            .cloned()
            .expect("A collective op without a handler fails before it runs");
        let mut members: Vec<CollectiveMember<'_, B>> = self
            .interpreters
            .iter_mut()
            .zip(&ops)
            .zip(&self.devices)
            .map(|((interpreter, op), device)| {
                let OperationIr::Custom(op) = op else {
                    unreachable!("A member's op is the op it was cut from")
                };
                CollectiveMember {
                    handles: interpreter.handles_mut(),
                    op,
                    device,
                }
            })
            .collect();
        handler(&mut members);
    }

    /// Gives a slice the ranges of the shard one member holds, since a backend may reject the
    /// whole tensor's range on a shard. Its rule keeps a split only on a dim the slice takes whole,
    /// so on a member that dim's range is the whole shard.
    fn localize_slice_ranges(&self, op: &mut OperationIr) {
        let (tensor, ranges) = match op {
            OperationIr::BaseFloat(BaseOperationIr::Slice(desc))
            | OperationIr::BaseInt(BaseOperationIr::Slice(desc))
            | OperationIr::BaseBool(BaseOperationIr::Slice(desc)) => {
                (&desc.tensor, &mut desc.ranges)
            }
            OperationIr::BaseFloat(BaseOperationIr::SliceAssign(desc))
            | OperationIr::BaseInt(BaseOperationIr::SliceAssign(desc))
            | OperationIr::BaseBool(BaseOperationIr::SliceAssign(desc)) => {
                (&desc.tensor, &mut desc.ranges)
            }
            _ => return,
        };
        if let Some(dim) = self.shardings.get(&tensor.id).split_dim()
            && let Some(range) = ranges.get_mut(dim)
        {
            *range = Slice::full();
        }
    }

    fn run_copied_from_first_member(&mut self, op: &OperationIr) {
        self.run_on(0, op);
        for output in op.outputs() {
            let read = TensorIr {
                status: TensorStatus::ReadOnly,
                ..output.clone()
            };
            let copies =
                ShardedTensor::replicated(self.interpreters[0].get_tensor(&read), &self.devices);
            for (interpreter, copy) in self.interpreters.iter_mut().zip(copies.into_handles()) {
                interpreter.register_tensor_to_device(output.id, copy);
            }
        }
    }

    fn run_on_every_member(&mut self, op: &OperationIr) {
        (0..self.interpreters.len()).for_each(|member| self.run_on(member, op));
    }

    fn sharded_tensor(&mut self, tensor: &TensorIr, sharding: Sharding) -> ShardedTensor<B> {
        let num_members = self.interpreters.len();
        let shards = self
            .interpreters
            .iter_mut()
            .enumerate()
            .map(|(index, interpreter)| {
                let member = ShardMember { index, num_members };
                interpreter.get_tensor(&member.local_tensor(tensor, sharding))
            })
            .collect();
        if tensor.status == TensorStatus::ReadWrite {
            self.shardings.remove(&tensor.id);
        }
        ShardedTensor::new(shards)
    }

    /// The value of `tensor`, an input of `op`, resharded from `current` to `target`, under a
    /// new id.
    fn resharded(
        &mut self,
        op: &OpName<'_>,
        tensor: &TensorIr,
        current: Sharding,
        target: Sharding,
    ) -> Result<TensorId, ShardingError> {
        let resharding = Resharding::of_tensor(current, target, tensor, self.interpreters.len())?;
        if resharding.gathers_split() && self.split_gathers == SplitGathers::Refused {
            return Err(ShardingError::SplitGathered {
                from: current,
                to: target,
            });
        }
        let shards = self
            .sharded_tensor(tensor, current)
            .reshard(resharding, &tensor.shape)?;
        if self.interpreters.len() > 1 && resharding.sends(tensor.dtype) {
            self.reshardings.record(op, tensor, current, target);
        }
        let id = self.new_tensor_id();
        self.register_sharded(id, shards);
        self.shardings.insert(id, target);
        Ok(id)
    }

    fn register_sharded(&mut self, id: TensorId, shards: ShardedTensor<B>) {
        for (interpreter, handle) in self.interpreters.iter_mut().zip(shards.into_handles()) {
            interpreter.register_tensor_to_device(id, handle);
        }
    }

    fn take_member_error(&mut self, tensor: &TensorIr) -> Option<TensorError> {
        self.interpreters
            .iter_mut()
            .find_map(|interpreter| interpreter.take_error(tensor))
    }

    fn drop_if_consumed(&mut self, tensor: &TensorIr) {
        if tensor.status == TensorStatus::ReadWrite {
            self.drop_tensor(tensor.id);
        }
    }

    /// Takes every tensor of `tensors` into `self.read_scratch`, returning the first member
    /// failure when any tensor failed while still releasing every consumed tensor.
    fn take_batch_for_read(&mut self, tensors: Vec<TensorIr>) -> Option<TensorError> {
        self.read_scratch.clear();
        self.read_scratch.reserve(tensors.len());
        let mut first_error = None;
        for tensor in tensors {
            self.take_entry_for_read(tensor, &mut first_error);
        }
        first_error
    }

    fn take_entry_for_read(&mut self, tensor: TensorIr, first_error: &mut Option<TensorError>) {
        if first_error.is_some() {
            self.drop_if_consumed(&tensor);
            return;
        }
        if let Some(error) = self.take_member_error(&tensor) {
            *first_error = Some(error);
            self.drop_if_consumed(&tensor);
            return;
        }
        let sharding = self.shardings.get(&tensor.id);
        let shards = self.sharded_tensor(&tensor, sharding);
        self.read_scratch.push((shards, sharding));
    }

    fn drop_tensor(&mut self, id: TensorId) {
        if self.shardings.remove(&id).is_some() {
            for interpreter in &mut self.interpreters {
                interpreter.register_op(OperationIr::Drop(TensorIr {
                    id,
                    shape: Vec::<usize>::new().into(),
                    status: TensorStatus::ReadWrite,
                    dtype: DType::F32,
                }));
            }
        }
    }
}

/// Points an op's inputs at their resharded temporaries, which outlive it.
#[derive(Default)]
struct ReshardedInputs {
    temporaries: HashMap<TensorId, TensorId>,
}

impl IrVisitorMut for ReshardedInputs {
    fn visit_tensor_mut(&mut self, tensor: &mut TensorIr) {
        if tensor.status != TensorStatus::NotInit
            && let Some(id) = self.temporaries.get(&tensor.id)
        {
            tensor.id = *id;
            tensor.status = TensorStatus::ReadOnly;
        }
    }
}

/// Gives every tensor of an op the shape of the shard one member holds.
struct MemberShapes<'a> {
    member: ShardMember,
    shardings: &'a Shardings,
}

impl IrVisitorMut for MemberShapes<'_> {
    fn visit_tensor_mut(&mut self, tensor: &mut TensorIr) {
        *tensor = self
            .member
            .local_tensor(tensor, self.shardings.get(&tensor.id));
    }
}

#[cfg(test)]
mod tests {
    use burn_backend::ops::{DimSplit, FloatTensorOps, QTensorOps};
    use burn_flex::{Flex, FlexDevice};
    use burn_ir::{CustomOpIr, SliceOpIr};
    use burn_std::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype, future::block_on};

    use super::*;
    use crate::{CustomOpPlan, CustomOpRule, OpKind};

    /// Runs its op collective, its one input taken as `input`.
    struct CollectiveRule {
        input: Sharding,
    }

    impl CustomOpRule for CollectiveRule {
        fn plan<'a>(&self, _op: &'a CustomOpIr) -> CustomOpPlan<'a> {
            CustomOpPlan::Collective {
                inputs: vec![self.input],
                outputs: vec![Sharding::Replicated],
            }
        }
    }

    /// Plans its op as a built-in op of `kind`.
    struct KindRule {
        kind: OpKind<'static>,
    }

    impl CustomOpRule for KindRule {
        fn plan<'a>(&self, _op: &'a CustomOpIr) -> CustomOpPlan<'a> {
            CustomOpPlan::Kind(self.kind)
        }
    }

    /// The custom op `id` reading `input` and writing `out`, of the input's shape.
    fn custom_op(id: &str, input: TensorIr, out: TensorId) -> OperationIr {
        OperationIr::Custom(CustomOpIr {
            id: id.into(),
            outputs: vec![TensorIr {
                id: out,
                status: TensorStatus::NotInit,
                ..input.clone()
            }],
            inputs: vec![input],
            scalars: Vec::new(),
        })
    }

    /// A Flex pair whose custom ops `ids` are each run collective, `input` as their input.
    fn collective_pair(
        ids: &[&str],
        input: Sharding,
        collectives: CollectiveOpRegistry<Flex>,
    ) -> ShardInterpreter<Flex> {
        let custom_ops = ids.iter().fold(
            ShardCustomOps::default().with_collectives(collectives),
            |custom_ops, id| custom_ops.with_rule(id, CollectiveRule { input }),
        );
        ShardInterpreter::<Flex>::new(vec![FlexDevice, FlexDevice], custom_ops).unwrap()
    }

    fn assert_fails_on_every_member(
        interpreter: &ShardInterpreter<Flex>,
        id: &TensorId,
        why: &str,
    ) {
        for member in &interpreter.interpreters {
            let failure = member.read_failure(id).expect("The output failed");
            assert!(failure.contains(why), "{failure}");
        }
    }

    /// The op a test's resharding is tallied under.
    fn asking_op() -> OperationIr {
        OperationIr::Drop(whole(TensorId::new(0), TensorStatus::ReadWrite))
    }

    fn whole(id: TensorId, status: TensorStatus) -> TensorIr {
        TensorIr {
            id,
            shape: [4, 6].into(),
            status,
            dtype: DType::F32,
        }
    }

    /// The shards of `data` laid out as `sharding` says, and the value they make up: a partial
    /// sum is every member holding `data`, so the value is `data` times the members.
    fn joined(
        interpreter: &mut ShardInterpreter<Flex>,
        data: &TensorData,
        sharding: Sharding,
    ) -> (TensorId, TensorData) {
        let num_members = interpreter.num_members();
        let chunks: Vec<TensorData> = match (sharding.split_dim(), sharding.num_chunks(num_members))
        {
            (Some(dim), Some(chunks)) => {
                let cut: Vec<_> = DimSplit {
                    dim,
                    len: data.shape()[dim],
                    members: chunks,
                }
                .data_chunks(data)
                .collect();
                (0..num_members)
                    .map(|index| cut[ShardMember { index, num_members }.chunk(chunks)].clone())
                    .collect()
            }
            _ => vec![data.clone(); num_members],
        };
        let value = match sharding {
            Sharding::PartialSum => {
                let summed: Vec<f32> = data.iter::<f32>().map(|x| x * num_members as f32).collect();
                TensorData::new(summed, data.shape().clone())
            }
            _ => data.clone(),
        };
        let shards: Vec<HandleKind<Flex>> = chunks
            .into_iter()
            .map(|chunk| HandleKind::Float(Flex::float_from_data(chunk, &FlexDevice)))
            .collect();
        let id = interpreter
            .register_shards(Box::new(Shards { shards, sharding }))
            .unwrap()
            .id;
        (id, value)
    }

    #[test]
    fn a_slice_taking_a_replicated_splits_dim_whole_takes_each_shard_whole() {
        let pairs = Sharding::ReplicatedSplit { dim: 1, groups: 2 };
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice; 4], ShardCustomOps::default()).unwrap();
        let data = TensorData::new(vec![0f32; 24], [6, 4]);
        let (id, _) = joined(&mut interpreter, &data, pairs);
        let tensor = |id, shape: [usize; 2]| TensorIr {
            id,
            shape: shape.into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::F32,
        };
        let rows = Slice::new(1, Some(3), 1);
        let mut op = OperationIr::BaseFloat(BaseOperationIr::Slice(SliceOpIr {
            tensor: tensor(id, [6, 4]),
            ranges: vec![rows, Slice::new(0, Some(4), 1)],
            out: tensor(TensorId::new(1), [2, 4]),
        }));

        interpreter.localize_slice_ranges(&mut op);

        let OperationIr::BaseFloat(BaseOperationIr::Slice(slice)) = op else {
            unreachable!("Localizing keeps the op")
        };
        assert_eq!(slice.ranges, [rows, Slice::full()]);
    }

    #[test]
    fn every_sharding_reshards_to_every_other_and_keeps_its_value() {
        // Ten rows cut unevenly into three groups, so a group's chunk can be one row longer.
        let data = TensorData::new((0..60).map(|i| i as f32).collect::<Vec<_>>(), [10, 6]);
        let tensor = |id, status| TensorIr {
            id,
            shape: [10, 6].into(),
            status,
            dtype: DType::F32,
        };
        for num_members in [1usize, 2, 3, 4, 6] {
            let mut shardings = vec![
                Sharding::Replicated,
                Sharding::PartialSum,
                Sharding::Split { dim: 0 },
                Sharding::Split { dim: 1 },
            ];
            for groups in (2..num_members).filter(|groups| num_members.is_multiple_of(*groups)) {
                shardings.extend([0, 1].map(|dim| Sharding::ReplicatedSplit { dim, groups }));
            }
            let mut interpreter = ShardInterpreter::<Flex>::new(
                vec![FlexDevice; num_members],
                ShardCustomOps::default(),
            )
            .unwrap();
            for &from in &shardings {
                for &to in &shardings {
                    if to == Sharding::PartialSum && from != Sharding::PartialSum {
                        continue;
                    }
                    let (id, value) = joined(&mut interpreter, &data, from);

                    let moved = interpreter
                        .resharded(
                            &OpName::new(&asking_op()),
                            &tensor(id, TensorStatus::ReadWrite),
                            from,
                            to,
                        )
                        .unwrap();

                    let case = format!("{num_members} members, {from:?} to {to:?}");
                    assert_eq!(interpreter.sharding(&moved), to, "{case}");
                    if to != Sharding::PartialSum {
                        let held = interpreter
                            .sharded_tensor(&tensor(moved, TensorStatus::ReadOnly), to)
                            .into_handles();
                        for (member, handle) in held.into_iter().enumerate() {
                            let HandleKind::Float(shard) = handle else {
                                unreachable!("A float tensor's shards are float")
                            };
                            let shard = block_on(Flex::float_into_data(shard)).unwrap();
                            let expected = member_part(&value, to, member, num_members);
                            assert_eq!(shard, expected, "{case}, member {member}");
                        }
                    }
                    let read = block_on(interpreter.read(tensor(moved, TensorStatus::ReadWrite)));
                    assert_eq!(read.unwrap(), value, "{case}");
                }
            }
        }
    }

    /// What `member` of `num_members` holds of `data` as `sharding` lays it, worked out from the
    /// rows of the whole so it does not share the interpreter's own mapping.
    fn member_part(
        data: &TensorData,
        sharding: Sharding,
        member: usize,
        num_members: usize,
    ) -> TensorData {
        let (Some(dim), Some(chunks)) = (sharding.split_dim(), sharding.num_chunks(num_members))
        else {
            return data.clone();
        };
        // Contiguous groups: member `m` of `n` is in group `m * chunks / n`.
        let chunk = member * chunks / num_members;
        DimSplit {
            dim,
            len: data.shape()[dim],
            members: chunks,
        }
        .data_chunks(data)
        .nth(chunk)
        .expect("A member's group is one of the chunks")
    }

    /// Codes and scales cut by group stay as they are, read back from one member per group, and
    /// the copies of a group are its chunk.
    #[test]
    fn a_quantized_replicated_split_reads_back_unchanged() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_block([2], ScaleDtype::F32)]);
        let codes: Vec<i8> = (0..32).collect();
        let scales: Vec<f32> = (1..=16).map(|i| i as f32 * 0.1).collect();
        let data = TensorData::quantized(codes, [4, 8], scheme, &scales, None);
        let pairs = Sharding::ReplicatedSplit { dim: 0, groups: 2 };
        let tensor = |id| TensorIr {
            id,
            shape: [4, 8].into(),
            status: TensorStatus::ReadOnly,
            dtype: data.dtype(),
        };
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice; 4], ShardCustomOps::default()).unwrap();
        let replicated = interpreter.register_tensor_data(data.clone());

        let split = interpreter
            .resharded(
                &OpName::new(&asking_op()),
                &tensor(replicated),
                Sharding::Replicated,
                pairs,
            )
            .unwrap();
        let held = interpreter
            .sharded_tensor(&tensor(split), pairs)
            .into_handles();
        let gathered = interpreter
            .resharded(
                &OpName::new(&asking_op()),
                &tensor(split),
                pairs,
                Sharding::Replicated,
            )
            .unwrap();

        for (member, handle) in held.into_iter().enumerate() {
            let HandleKind::Quantized(shard) = handle else {
                unreachable!("A quantized tensor's shards are quantized")
            };
            let shard = block_on(Flex::q_into_data(shard)).unwrap();
            assert_eq!(
                shard,
                member_part(&data, pairs, member, 4),
                "member {member}"
            );
        }
        assert_eq!(block_on(interpreter.read(tensor(split))).unwrap(), data);
        assert_eq!(block_on(interpreter.read(tensor(gathered))).unwrap(), data);
    }

    /// Its codes and scales are cut and joined as they are, so the value reads back exactly.
    #[test]
    fn a_quantized_split_reshards_to_another_dim_and_gathers_unchanged() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_block([2], ScaleDtype::F32)]);
        let codes: Vec<i8> = (0..32).collect();
        let scales: Vec<f32> = (1..=16).map(|i| i as f32 * 0.1).collect();
        let data = TensorData::quantized(codes, [4, 8], scheme, &scales, None);
        let tensor = |id| TensorIr {
            id,
            shape: [4, 8].into(),
            status: TensorStatus::ReadWrite,
            dtype: data.dtype(),
        };
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice, FlexDevice], ShardCustomOps::default())
                .unwrap();
        let rows = DimSplit {
            dim: 0,
            len: 4,
            members: 2,
        };
        let shards: Vec<HandleKind<Flex>> = rows
            .data_chunks(&data)
            .map(|chunk| HandleKind::Quantized(Flex::q_from_data(chunk, &FlexDevice)))
            .collect();
        let by_rows = interpreter
            .register_shards(Box::new(Shards {
                shards,
                sharding: Sharding::Split { dim: 0 },
            }))
            .unwrap()
            .id;

        let by_columns = interpreter
            .resharded(
                &OpName::new(&asking_op()),
                &tensor(by_rows),
                Sharding::Split { dim: 0 },
                Sharding::Split { dim: 1 },
            )
            .unwrap();
        let gathered = interpreter
            .resharded(
                &OpName::new(&asking_op()),
                &tensor(by_columns),
                Sharding::Split { dim: 1 },
                Sharding::Replicated,
            )
            .unwrap();

        assert_eq!(block_on(interpreter.read(tensor(gathered))).unwrap(), data);
    }

    /// Two shards quantized each on their own, split along the rows of a `[4, 2]` tensor.
    fn unjoinable_quantized(interpreter: &mut ShardInterpreter<Flex>) -> TensorIr {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);
        let shard = |scale| {
            let data = TensorData::quantized(vec![0i8, 1, 2, 3], [2, 2], scheme, &[scale], None);
            HandleKind::<Flex>::Quantized(Flex::q_from_data(data, &FlexDevice))
        };
        let joined = interpreter
            .register_shards(Box::new(Shards {
                shards: vec![shard(0.5), shard(0.25)],
                sharding: Sharding::Split { dim: 0 },
            }))
            .unwrap();
        TensorIr {
            id: joined.id,
            shape: joined.shape,
            status: TensorStatus::ReadOnly,
            dtype: joined.dtype,
        }
    }

    #[test]
    fn quantized_shards_with_their_own_per_tensor_scales_are_never_joined() {
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice, FlexDevice], ShardCustomOps::default())
                .unwrap();
        let tensor = unjoinable_quantized(&mut interpreter);

        let read = block_on(interpreter.read(tensor.clone()));
        let gathered = interpreter.resharded(
            &OpName::new(&asking_op()),
            &tensor,
            Sharding::Split { dim: 0 },
            Sharding::Replicated,
        );

        assert!(read.is_err());
        assert_eq!(gathered, Err(ShardingError::QuantizedScales { shard: 1 }));
    }

    /// A group's copies are read from its first member, which the error names.
    #[test]
    fn a_group_quantized_with_another_scale_is_named_by_its_first_member() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);
        let shard = |scale| {
            let data = TensorData::quantized(vec![0i8, 1, 2, 3], [2, 2], scheme, &[scale], None);
            HandleKind::<Flex>::Quantized(Flex::q_from_data(data, &FlexDevice))
        };
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice; 4], ShardCustomOps::default()).unwrap();
        let pairs = Sharding::ReplicatedSplit { dim: 0, groups: 2 };
        let joined = interpreter
            .register_shards(Box::new(Shards {
                shards: vec![shard(0.5), shard(0.5), shard(0.25), shard(0.25)],
                sharding: pairs,
            }))
            .unwrap();
        let tensor = TensorIr {
            id: joined.id,
            shape: joined.shape,
            status: TensorStatus::ReadOnly,
            dtype: joined.dtype,
        };

        let gathered = interpreter.resharded(
            &OpName::new(&asking_op()),
            &tensor,
            pairs,
            Sharding::Replicated,
        );

        assert_eq!(gathered, Err(ShardingError::QuantizedScales { shard: 2 }));
    }

    /// A failed gather reports its cause on repeated reads and releases it on the last use.
    /// The float input creates a temporary before the quantized input fails to join.
    #[test]
    fn an_op_gathering_unjoinable_quantized_shards_fails_its_outputs() {
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice, FlexDevice], ShardCustomOps::default())
                .unwrap();
        let (split, _) = joined(
            &mut interpreter,
            &TensorData::new(vec![1f32; 24], [4, 6]),
            Sharding::Split { dim: 0 },
        );
        let quantized = unjoinable_quantized(&mut interpreter);
        let out = interpreter.new_tensor_id();
        let OperationIr::Custom(mut op) =
            custom_op("plain", whole(split, TensorStatus::ReadOnly), out)
        else {
            unreachable!("custom_op builds a custom op")
        };
        op.inputs.push(quantized);

        interpreter.register_op(OperationIr::Custom(op));

        let first_error =
            block_on(interpreter.read(whole(out, TensorStatus::ReadOnly))).unwrap_err();
        assert!(
            first_error.reason().contains("per-tensor or global scale"),
            "{first_error}"
        );

        let repeated_error =
            block_on(interpreter.read(whole(out, TensorStatus::ReadOnly))).unwrap_err();
        assert_eq!(repeated_error.reason(), first_error.reason());

        let consumed_error =
            block_on(interpreter.read(whole(out, TensorStatus::ReadWrite))).unwrap_err();
        assert_eq!(consumed_error.reason(), first_error.reason());
        assert!(
            interpreter.interpreters[0]
                .handles_mut()
                .error(&out)
                .is_none()
        );
        assert!(
            interpreter.interpreters[1]
                .handles_mut()
                .error(&out)
                .is_none()
        );
    }

    #[test]
    fn a_collective_op_without_a_handler_fails_its_outputs() {
        let mut interpreter = collective_pair(
            &["gather"],
            Sharding::Replicated,
            CollectiveOpRegistry::new(),
        );
        let x = interpreter.register_tensor_data(TensorData::new(vec![1f32; 24], [4, 6]));
        let out = interpreter.new_tensor_id();

        interpreter.register_op(custom_op("gather", whole(x, TensorStatus::ReadOnly), out));

        assert_fails_on_every_member(&interpreter, &out, "No collective handler registered");
    }

    /// The failed input is replicated and the op asks for it split, so a resharding before the
    /// check would read the shards the failure never wrote.
    #[test]
    fn a_collective_op_reading_a_failed_input_fails_without_running() {
        let mut collectives = CollectiveOpRegistry::<Flex>::new();
        collectives.register("second", |_| panic!("The handler ran on a failed input"));
        let mut interpreter = collective_pair(
            &["first", "second"],
            Sharding::Split { dim: 0 },
            collectives,
        );
        let x = interpreter.register_tensor_data(TensorData::new(vec![1f32; 24], [4, 6]));
        let (failed, out) = (interpreter.new_tensor_id(), interpreter.new_tensor_id());

        interpreter.register_op(custom_op("first", whole(x, TensorStatus::ReadOnly), failed));
        interpreter.register_op(custom_op(
            "second",
            whole(failed, TensorStatus::ReadWrite),
            out,
        ));

        assert_fails_on_every_member(&interpreter, &out, "skipped 1 operation");
    }

    #[test]
    fn a_collective_op_whose_input_cannot_take_its_sharding_fails_its_outputs() {
        let mut interpreter = collective_pair(
            &["gather"],
            Sharding::Split { dim: 0 },
            CollectiveOpRegistry::new(),
        );
        let x = interpreter.register_tensor_data(TensorData::new(vec![1f32; 6], [1, 6]));
        let out = interpreter.new_tensor_id();
        let input = TensorIr {
            shape: [1, 6].into(),
            ..whole(x, TensorStatus::ReadOnly)
        };

        interpreter.register_op(custom_op("gather", input, out));

        assert_fails_on_every_member(&interpreter, &out, "shorter than");
    }

    fn run_unruled_op(split_gathers: SplitGathers) -> (ShardInterpreter<Flex>, TensorId) {
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice, FlexDevice], ShardCustomOps::default())
                .unwrap()
                .with_split_gathers(split_gathers);
        let data = TensorData::new(vec![1f32; 24], [4, 6]);
        let (x, _) = joined(&mut interpreter, &data, Sharding::Split { dim: 0 });
        let out = interpreter.new_tensor_id();
        interpreter.register_op(custom_op("unruled", whole(x, TensorStatus::ReadOnly), out));
        (interpreter, out)
    }

    #[test]
    fn a_gathered_input_is_tallied_under_its_op() {
        let (interpreter, _) = run_unruled_op(SplitGathers::Allowed);

        assert_eq!(
            interpreter.reshardings(),
            [ReshardingTally {
                operation: "Custom::unruled".into(),
                from: Sharding::Split { dim: 0 },
                to: Sharding::Replicated,
                count: 1,
                bytes: 4 * 6 * 4,
            }]
        );
    }

    #[test]
    fn strict_gathers_fail_an_op_that_gathers_a_split_input() {
        let (interpreter, out) = run_unruled_op(SplitGathers::Refused);

        assert_fails_on_every_member(&interpreter, &out, "strict gathers");
    }

    /// A built-in reshape keeps this split, but a custom one reads its target shape from its own
    /// scalars, which no member's shard matches.
    #[test]
    fn a_custom_reshape_gathers_its_split_input() {
        let custom_ops = ShardCustomOps::default().with_rule(
            "reshape",
            KindRule {
                kind: OpKind::Reshape,
            },
        );
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice, FlexDevice], custom_ops).unwrap();
        let data = TensorData::new(vec![1f32; 24], [4, 6]);
        let rows = DimSplit {
            dim: 0,
            len: 4,
            members: 2,
        };
        let shards: Vec<HandleKind<Flex>> = rows
            .data_chunks(&data)
            .map(|chunk| HandleKind::Float(Flex::float_from_data(chunk, &FlexDevice)))
            .collect();
        let x = interpreter
            .register_shards(Box::new(Shards {
                shards,
                sharding: Sharding::Split { dim: 0 },
            }))
            .unwrap()
            .id;
        let out = interpreter.new_tensor_id();
        let OperationIr::Custom(mut op) =
            custom_op("reshape", whole(x, TensorStatus::ReadOnly), out)
        else {
            unreachable!()
        };
        op.outputs[0].shape = [4, 2, 3].into();

        interpreter.register_op(OperationIr::Custom(op));

        assert_eq!(interpreter.sharding(&out), Sharding::Replicated);
    }

    /// Splits its one input on dim 1 and writes two outputs split the same way.
    struct ShardedRule;

    impl CustomOpRule for ShardedRule {
        fn plan<'a>(&self, _op: &'a CustomOpIr) -> CustomOpPlan<'a> {
            let split = Sharding::Split { dim: 1 };
            CustomOpPlan::Sharded {
                inputs: vec![split],
                outputs: vec![split, split],
            }
        }
    }

    /// No kind describes an op of two outputs, so only its rule's shardings keep it split: each
    /// member runs its own handler on its half, and the halves make up the whole results.
    #[test]
    fn a_sharded_op_runs_on_each_members_shards() {
        use burn_backend::ops::FloatTensorOps;

        let mut handlers = burn_router::CustomOpRegistry::<Flex>::new();
        handlers.register("double_and_shift", |handles, ir, _device| {
            assert_eq!(
                ir.inputs[0].shape,
                [4, 3].into(),
                "a member reads its own half"
            );
            let x = handles.get_float_tensor::<Flex>(&ir.inputs[0]);
            let doubled = Flex::float_mul_scalar(x.clone(), 2.0f32.into());
            let shifted = Flex::float_add_scalar(x, 1.0f32.into());
            handles.register_float_tensor::<Flex>(&ir.outputs[0].id, doubled);
            handles.register_float_tensor::<Flex>(&ir.outputs[1].id, shifted);
        });
        let custom_ops = ShardCustomOps::default()
            .with_handlers(handlers)
            .with_rule("double_and_shift", ShardedRule);
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice, FlexDevice], custom_ops).unwrap();
        let values: Vec<f32> = (0..24).map(|value| value as f32).collect();
        let x = interpreter.register_tensor_data(TensorData::new(values.clone(), [4, 6]));
        let (doubled, shifted) = (interpreter.new_tensor_id(), interpreter.new_tensor_id());
        let input = whole(x, TensorStatus::ReadOnly);
        let output = |id| TensorIr {
            id,
            status: TensorStatus::NotInit,
            ..input.clone()
        };

        interpreter.register_op(OperationIr::Custom(CustomOpIr {
            id: "double_and_shift".into(),
            outputs: vec![output(doubled), output(shifted)],
            inputs: vec![input.clone()],
            scalars: Vec::new(),
        }));

        let read = |interpreter: &mut ShardInterpreter<Flex>, id| {
            block_on(interpreter.read(whole(id, TensorStatus::ReadOnly)))
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap()
        };
        for id in [doubled, shifted] {
            assert_eq!(interpreter.sharding(&id), Sharding::Split { dim: 1 });
        }
        let expected = |f: fn(f32) -> f32| values.iter().copied().map(f).collect::<Vec<_>>();
        assert_eq!(read(&mut interpreter, doubled), expected(|x| 2.0 * x));
        assert_eq!(read(&mut interpreter, shifted), expected(|x| x + 1.0));
    }

    #[test]
    fn read_tensors_reads_sharded_batch_and_keeps_read_only_tensors() {
        let mut interpreter =
            ShardInterpreter::<Flex>::new(vec![FlexDevice, FlexDevice], ShardCustomOps::default())
                .unwrap();
        let float_data = TensorData::new((0..24).map(|v| v as f32).collect::<Vec<_>>(), [4, 6]);
        let (split_float, _) = joined(&mut interpreter, &float_data, Sharding::Split { dim: 0 });
        let int_data = TensorData::new(vec![3i64, 7, 11], [3]);
        let replicated_int = interpreter.register_tensor_data(int_data.clone());
        let kept_ir = TensorIr {
            id: replicated_int,
            shape: [3].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::I64,
        };

        let results = block_on(interpreter.read_tensors(vec![
            whole(split_float, TensorStatus::ReadWrite),
            kept_ir.clone(),
        ]))
        .unwrap();

        assert_eq!(results.len(), 2);
        results[0].assert_eq(&float_data, true);
        results[1].assert_eq(&int_data, true);
        for member in &interpreter.interpreters {
            assert_eq!(
                member.read_failure(&split_float),
                Some(format!("tensor {split_float:?} was never produced"))
            );
        }
        let reread = block_on(interpreter.read_tensors(vec![kept_ir])).unwrap();
        reread[0].assert_eq(&int_data, true);
    }

    #[test]
    fn read_tensors_returns_first_failure_and_releases_only_consumed_tensors() {
        let (mut interpreter, failed_ro) = run_unruled_op(SplitGathers::Refused);
        let before_rw = interpreter.register_tensor_data(TensorData::from([1.0f32]));
        let kept_ro = interpreter.register_tensor_data(TensorData::from([2.0f32]));
        let partial_failed_rw = interpreter.register_tensor_data(TensorData::from([3.0f32]));
        let after_rw = interpreter.register_tensor_data(TensorData::from([4.0f32]));
        let scalar_ir = |id, status| TensorIr {
            id,
            shape: [1].into(),
            status,
            dtype: DType::F32,
        };
        // Fail only member 1 so member 0 still holds a live handle that must also be dropped.
        let partial_op = custom_op(
            "partial",
            scalar_ir(before_rw, TensorStatus::ReadOnly),
            partial_failed_rw,
        );
        interpreter.interpreters[1].handles_mut().set_output_errors(
            &partial_op,
            &TensorError::new(ExecutionError::with_context("member 1 failed")),
        );
        let batch = vec![
            scalar_ir(before_rw, TensorStatus::ReadWrite),
            scalar_ir(kept_ro, TensorStatus::ReadOnly),
            scalar_ir(partial_failed_rw, TensorStatus::ReadWrite),
            whole(failed_ro, TensorStatus::ReadOnly),
            scalar_ir(after_rw, TensorStatus::ReadWrite),
        ];

        let error = block_on(interpreter.read_tensors(batch)).unwrap_err();

        assert!(error.to_string().contains("member 1 failed"), "{error}");
        for id in [before_rw, partial_failed_rw, after_rw] {
            for member in &interpreter.interpreters {
                assert_eq!(
                    member.read_failure(&id),
                    Some(format!("tensor {id:?} was never produced")),
                    "consumed tensor {id:?} should have been released on every member"
                );
            }
        }
        let kept =
            block_on(interpreter.read_tensors(vec![scalar_ir(kept_ro, TensorStatus::ReadOnly)]))
                .unwrap();
        kept[0].assert_eq(&TensorData::from([2.0f32]), true);
        let second_error =
            block_on(interpreter.read_tensors(vec![whole(failed_ro, TensorStatus::ReadOnly)]))
                .unwrap_err();
        assert!(
            second_error.to_string().contains("strict gathers"),
            "{second_error}"
        );
    }
}
