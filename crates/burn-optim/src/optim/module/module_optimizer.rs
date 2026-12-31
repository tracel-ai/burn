use burn_core as burn;
use burn_core::module::ParamGroup;

use super::global_norm::GlobalNorm;
use super::group::OptimizerGroup;
use super::{
    GroupOptimizer, GroupParameter, GroupStepper, GroupUpdate, ModuleLearningRate,
    OptimizerGroupSettings, ParameterContext,
};
use crate::{
    DynOptimizer, DynState, MultiGradientsParams, Optimizer, OptimizerPrecision, OptimizerRecord,
    OptimizerStateStorage, RecordTensor, StateSink, StateSource, WeightStorage,
    grad_clipping::GradientClipping, optim::GradientsParams, optim::state::join_path,
};

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
use burn::module::{Module, ModuleMapper, Param, ParamId};
use burn::store::RecordError;
use burn::tensor::{Bytes, Device, FloatDType, Tensor, kind::BridgeTensor};
use hashbrown::HashMap;

/// Scalar key (per parameter) under which the parameter's state rank is persisted.
///
/// Reserved: a custom [`Optimizer::State`](crate::Optimizer::State) must not have a top-level
/// scalar field named `__rank`, as it would collide with this key in the record.
const RANK_KEY: &str = "__rank";

fn matching_group(groups: &[OptimizerGroup], id: ParamId, path: Option<&str>) -> usize {
    groups
        .iter()
        .rposition(|g| g.group.matches(&id, path))
        .expect("Should match at least one parameter group.")
}

#[derive(Clone)]
struct OptimizationContext {
    // Groups are append-only. Cache the match while using its current clipping configuration.
    group_index: usize,
    path: Option<String>,
    state: ParameterState,
}

#[derive(Clone)]
enum ParameterState {
    Live(DynState),
    Recorded {
        rank: Option<usize>,
        source: Arc<StateSource>,
        checked: bool,
    },
}

/// Optimizes a module using per-parameter or [group](crate::GroupOptimizer) updates.
///
/// It is non-generic over the module and optimizer: any `O: Optimizer` is type-erased behind a
/// dynamic optimizer, and per-parameter states are kept as type-erased states keyed by
/// [`ParamId`](burn::module::ParamId). Build one with `optimizer.into()` or
/// `OptimizerConfig::init()`.
///
/// It is possible to use different optimizers for different parameters. To do so, use the
/// [ModuleOptimizer::with_group] function to add an optimizer for all parameters matching the
/// provided group.
#[derive(Clone)]
pub struct ModuleOptimizer {
    optimizers: Vec<OptimizerGroup>,
    param_context: HashMap<ParamId, OptimizationContext>,
}

impl<O: DynOptimizer + 'static> From<O> for ModuleOptimizer {
    fn from(optim: O) -> Self {
        Self::from_default_optimizer(optim, None)
    }
}

impl ModuleOptimizer {
    /// Set the default optimizer's update dtype, statistic storage, and weight storage.
    ///
    /// Explicit precision wraps [`Optimizer::step`] and bypasses
    /// [`GroupOptimizer::step_group`]. Use native precision for updates that
    /// depend on other group members.
    pub fn with_precision<O: Optimizer, S: OptimizerStateStorage<O>, W: WeightStorage>(
        optim: O,
        precision: OptimizerPrecision<S, W>,
    ) -> Self {
        let compute = precision.compute;
        Self::from_default_optimizer(precision.apply_to(optim), Some(compute))
    }

    fn from_default_optimizer(
        optim: impl DynOptimizer + 'static,
        compute_dtype: Option<FloatDType>,
    ) -> Self {
        Self {
            param_context: HashMap::new(),
            optimizers: vec![OptimizerGroup {
                group: ParamGroup::all(),
                optim: Arc::new(optim),
                compute_dtype,
                grad_clipping: None,
            }],
        }
    }

    /// Discard statistics and master weights after replacing model parameters.
    pub fn reset_state(&mut self) {
        self.param_context.clear();
    }

    /// Check if the optimizer has gradient clipping.
    /// If there are multiple optimizers, checks if any group has gradient clipping.
    pub fn has_gradient_clipping(&self) -> bool {
        self.optimizers.iter().any(|g| g.grad_clipping.is_some())
    }

    /// Returns the clipping set by [`Self::with_grad_clipping`], including a module-wide norm limit.
    pub fn grad_clipping(&self) -> Option<&GradientClipping> {
        self.optimizers
            .first()
            .expect("Should have at least one optimizer")
            .grad_clipping
            .as_ref()
    }

    /// Sets clipping for optimizer updates. [`GradientClipping::GlobalNorm`] limits the joint L2
    /// norm across all parameter groups after gradient accumulation. Leave per-group clipping unset
    /// in every [`with_group`](Self::with_group) when this mode is selected.
    /// [`GradientClipping::Norm`] and [`GradientClipping::Value`] apply only to the fallback group.
    ///
    /// # Panics
    ///
    /// Panics if the global norm limit is negative or NaN, or if an added group has its own
    /// clipping configured when selecting [`GradientClipping::GlobalNorm`].
    pub fn with_grad_clipping(mut self, gradient_clipping: GradientClipping) -> Self {
        gradient_clipping.validate_global_limit();
        if matches!(gradient_clipping, GradientClipping::GlobalNorm(_)) {
            assert!(
                self.optimizers[1..]
                    .iter()
                    .all(|g| g.grad_clipping.is_none()),
                "GlobalNorm requires all parameter groups to use None for clipping"
            );
        }
        self.optimizers[0].grad_clipping = Some(gradient_clipping);
        self
    }

    fn step_common<M: Module>(
        &mut self,
        lr_policy: ModuleLearningRate,
        module: M,
        grads: GradAdaptor,
    ) -> M {
        let (mut grads, global_norm) = match self.grad_clipping() {
            Some(GradientClipping::GlobalNorm(max_norm)) => {
                let f64_updates = self
                    .optimizers
                    .iter()
                    .any(|group| group.compute_dtype == Some(FloatDType::F64));
                let (grads, norm) = GlobalNorm::prepare(&module, grads, *max_norm, f64_updates);
                (grads.into(), norm)
            }
            _ => (grads, None),
        };
        let mut mapper = ModuleOptimizerMapper {
            path: Vec::new(),
            updates: Vec::new(),
            optimizer_groups: &self.optimizers,
            states: &mut self.param_context,
            grads: &mut grads,
            global_norm,
            lr_module: lr_policy,
        };
        let module = module.map(&mut mapper);
        mapper.finish(module)
    }

    /// Adds an optimizer specific to a parameter group.
    ///
    /// Pass an [`OptimizerPrecision`] directly, or use [`OptimizerGroupSettings::with_precision`]
    /// followed by [`OptimizerGroupSettings::with_grad_clipping`] to also clip this group's
    /// gradients. Pass `None` or `Some(clipping)` for native precision.
    /// Only native precision supports [`GroupOptimizer::step_group`]. Explicit
    /// precision uses the per-parameter [`Optimizer::step`] implementation.
    ///
    /// ### Matching Rules
    /// * **Precedence:** If a parameter matches multiple groups, the *last* group added takes precedence.
    /// * **Fallback:** The first optimizer added must match all parameters to act as a global fallback.
    ///
    /// ### Side Effects
    /// * **State Reset:** Adding a new group will reset any existing optimizer states for parameters
    ///   that match the new group.
    ///
    /// # Panics
    ///
    /// Panics for [`GradientClipping::GlobalNorm`]. Set it with [`Self::with_grad_clipping`]
    /// to include gradients from every group. Panics if group clipping is supplied while
    /// the module optimizer uses `GlobalNorm`.
    pub fn with_group<O>(
        mut self,
        group: ParamGroup,
        optim: O,
        settings: impl Into<OptimizerGroupSettings<O>>,
    ) -> Self
    where
        O: DynOptimizer + 'static,
    {
        let settings = settings.into();
        assert!(
            !matches!(
                settings.grad_clipping,
                Some(GradientClipping::GlobalNorm(_))
            ),
            "Set GlobalNorm on the module optimizer with with_grad_clipping"
        );
        assert!(
            settings.grad_clipping.is_none()
                || !matches!(self.grad_clipping(), Some(GradientClipping::GlobalNorm(_))),
            "GlobalNorm requires all parameter groups to use None for clipping"
        );
        self.optimizers
            .push(settings.register(group.clone(), optim));
        self.param_context
            .retain(|id, param_state| !group.matches(id, param_state.path.as_deref()));
        self
    }
}

impl ModuleOptimizer {
    /// Update the `module` parameters with the given `gradients`, advancing the optimizer state.
    ///
    /// # Assumptions
    ///
    /// On resume, the update device must support the saved dtypes. The optimizer or its
    /// storage policy must be able to use the saved statistics with the update operands.
    ///
    /// # Panics
    ///
    /// Panics if `GlobalNorm` receives a quantized parameter gradient or if a checked checkpoint
    /// is incompatible with the parameter's rank or its state reader.
    /// A group optimizer must update every supplied parameter and preserve its shape.
    pub fn step<M: Module>(
        &mut self,
        lr_module: impl Into<ModuleLearningRate>,
        module: M,
        grads: GradientsParams,
    ) -> M {
        self.step_common(lr_module.into(), module, grads.into())
    }

    /// Like [`step`](Self::step), but accumulating gradients sourced from multiple devices.
    ///
    /// Without `GlobalNorm`, contributions are added in the incoming gradient dtype before
    /// per-parameter clipping and the group's optimizer update. To accumulate F16 gradients
    /// in F32, cast each contribution to F32 before registering it in [`GradientsParams`].
    /// With `GlobalNorm`, the sum uses F32 (F64 for F64 gradients) before clipping.
    ///
    /// # Assumptions
    ///
    /// Each parameter's running sum must fit the accumulation dtype. The dtype requirement of
    /// [`step`](Self::step) applies to the device selected for each update.
    ///
    /// # Panics
    ///
    /// Panics if `GlobalNorm` receives a quantized gradient contribution or if a checked checkpoint
    /// is incompatible with the parameter's rank or its state reader.
    /// A group optimizer must update every supplied parameter and preserve its shape.
    pub fn step_multi<M: Module>(
        &mut self,
        lr_module: impl Into<ModuleLearningRate>,
        module: M,
        grads: MultiGradientsParams,
    ) -> M {
        self.step_common(lr_module.into(), module, grads.into())
    }

    /// Decompose the optimizer state into a serializable [`OptimizerRecord`].
    ///
    /// Includes state loaded from a checkpoint for parameters that have yet to receive an update.
    pub fn to_record(&self) -> OptimizerRecord {
        let mut tensors = Vec::new();
        let mut scalars = BTreeMap::new();
        let mut paths = BTreeMap::new();

        for (id, param_state) in self.param_context.iter() {
            let prefix = id.val().to_string();
            let (rank, sink) = match &param_state.state {
                ParameterState::Live(state) => (
                    Some(state.rank()),
                    self.flatten_live_state(param_state.group_index, &prefix, state),
                ),
                ParameterState::Recorded { rank, source, .. } => (*rank, source.to_sink()),
            };

            // Persist the parameter rank explicitly so the state can be reconstructed even when it
            // carries no tensors, and without inferring the rank from tensor shapes.
            scalars.extend(sink.scalars);
            if let Some(rank) = rank {
                scalars.insert(join_path(&prefix, RANK_KEY), burn_pack::Scalar::from(rank));
            }
            // Save parameter path to be able to match to the right group when loading.
            if let Some(path) = &param_state.path {
                paths.insert(prefix, path.clone());
            }

            for (name, data) in sink.tensors {
                tensors.push(RecordTensor {
                    name,
                    param_id: Some(id.val()),
                    data,
                });
            }
        }

        OptimizerRecord {
            tensors,
            scalars,
            paths,
        }
    }

    /// Reuse compatible per-parameter state from a partial record.
    ///
    /// Each parameter's first update restores its statistics in their saved dtypes. A parameter
    /// whose state cannot be reconstructed starts with fresh statistics. If rank metadata is
    /// absent, the reader uses the live parameter's rank.
    ///
    /// Migration between storage policies is unsupported. Saving before a parameter receives
    /// a gradient copies its staged record as supplied, including any auxiliary weights.
    /// Use [`Self::try_load_record`] for checked training resume.
    pub fn load_record(mut self, record: OptimizerRecord) -> Self {
        self.restore_record(record, false)
            .expect("permissive optimizer loading skips incompatible states");
        self
    }

    /// Check and stage optimizer state without acquiring a device.
    ///
    /// Resume with the matching model checkpoint, parameter groups, optimizer, and precision
    /// policy for each group. The first update restores each parameter's state on its update
    /// device in the saved dtypes. The device and storage policy must support that representation.
    ///
    /// Validation checks the fields of each recorded component. The record does not identify
    /// the optimizer. With an explicit precision policy, a parameter with no statistic fields
    /// resumes with `None` for its statistics, even when a master weight is present.
    ///
    /// # Errors
    ///
    /// Returns a validation error for incompatible record structure. Codecs that use the same
    /// fields must agree on their meaning. Manual readers can defer validation until the first
    /// update. Use [`Self::load_record`] to reuse compatible state from a partial record.
    pub fn try_load_record(mut self, record: OptimizerRecord) -> Result<Self, RecordError> {
        self.restore_record(record, true)?;
        Ok(self)
    }

    fn restore_record(
        &mut self,
        record: OptimizerRecord,
        checked: bool,
    ) -> Result<(), RecordError> {
        let mut sources: BTreeMap<u64, (Option<usize>, StateSource)> = BTreeMap::new();
        for (name, value) in record.scalars {
            let (id, field) = name.split_once('.').unwrap_or((&name, ""));
            let Ok(id) = id.parse::<u64>() else {
                continue;
            };
            let (rank, source) = sources.entry(id).or_default();
            if field == RANK_KEY {
                *rank = usize::try_from(value).ok();
                if checked && rank.is_none() {
                    return Err(RecordError::Validation(alloc::format!(
                        "Invalid optimizer parameter rank {name} = {value:?}"
                    )));
                }
            } else {
                source.insert_scalar(name, value);
            }
        }

        for RecordTensor {
            name,
            param_id,
            data,
        } in record.tensors
        {
            let Some(id) = param_id else {
                if checked {
                    return Err(RecordError::Validation(alloc::format!(
                        "Missing parameter id for optimizer tensor {name}"
                    )));
                }
                continue;
            };
            if checked && name.split('.').next().and_then(|id| id.parse::<u64>().ok()) != Some(id) {
                return Err(RecordError::Validation(alloc::format!(
                    "Optimizer tensor {name} does not belong to parameter {id}"
                )));
            }
            sources.entry(id).or_default().1.insert_tensor(name, data);
        }

        let mut paths: BTreeMap<_, _> = record
            .paths
            .into_iter()
            .filter_map(|(id, path)| Some((id.parse::<u64>().ok()?, path)))
            .collect();
        let mut states = HashMap::new();
        for (id, (rank, source)) in sources {
            let prefix = id.to_string();
            let path = paths.remove(&id);
            let id = ParamId::from(id);
            let group_index = matching_group(&self.optimizers, id, path.as_deref());
            if checked {
                let rank = rank.ok_or_else(|| {
                    RecordError::Validation(alloc::format!(
                        "Missing {RANK_KEY} for optimizer parameter {id}"
                    ))
                })?;
                let mut metadata = source.metadata_only();
                let valid =
                    self.optimizers[group_index]
                        .optim
                        .state_validate(rank, &prefix, &mut metadata);
                check_restored_state(&metadata, &prefix, valid.is_some())?;
            }
            states.insert(
                id,
                OptimizationContext {
                    group_index,
                    path,
                    state: ParameterState::Recorded {
                        rank,
                        source: Arc::new(source),
                        checked,
                    },
                },
            );
        }
        if checked && let Some(id) = paths.keys().next() {
            return Err(RecordError::Validation(alloc::format!(
                "Missing optimizer state for parameter {id}"
            )));
        }
        self.param_context = states;
        Ok(())
    }

    /// Serialize the optimizer state to an in-memory burnpack byte buffer.
    pub fn into_bytes(&self) -> Result<Bytes, RecordError> {
        self.to_record().into_bytes()
    }

    /// Load the optimizer state from an in-memory burnpack byte buffer.
    pub fn from_bytes(self, bytes: Bytes) -> Result<Self, RecordError> {
        self.try_load_record(OptimizerRecord::from_bytes(bytes)?)
    }

    /// Save the optimizer state to a burnpack file on disk.
    #[cfg(feature = "std")]
    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), RecordError> {
        self.to_record().save(path)
    }

    /// Load the optimizer state from a burnpack file on disk.
    #[cfg(feature = "std")]
    pub fn load<P: AsRef<std::path::Path>>(self, path: P) -> Result<Self, RecordError> {
        self.try_load_record(OptimizerRecord::load(path)?)
    }
}

impl ModuleOptimizer {
    fn flatten_live_state(&self, group_index: usize, prefix: &str, state: &DynState) -> StateSink {
        let mut sink = StateSink::default();
        self.optimizers[group_index]
            .optim
            .state_flatten(prefix, state, &mut sink);
        sink
    }
}

fn check_restored_state(source: &StateSource, id: &str, valid: bool) -> Result<(), RecordError> {
    if let Some(field) = source.invalid_field() {
        return Err(RecordError::Validation(alloc::format!(
            "Missing or incompatible optimizer field {field} for parameter {id}"
        )));
    }
    if !valid {
        return Err(RecordError::Validation(alloc::format!(
            "Missing or incompatible optimizer state for parameter {id}"
        )));
    }
    if let Some(field) = source.unused_field() {
        return Err(RecordError::Validation(alloc::format!(
            "Unexpected optimizer state field {field} for the configured policy"
        )));
    }
    Ok(())
}

/// Wrapper to unify the `remove` method for [GradientsParams] and [MultiGradientsParams].
pub enum GradAdaptor {
    /// Wrapper for [`GradientsParams`].
    Single(GradientsParams),

    /// Wrapper for [`MultiGradientsParams`].
    Multi(MultiGradientsParams),
}

impl From<GradientsParams> for GradAdaptor {
    fn from(grads: GradientsParams) -> Self {
        Self::Single(grads)
    }
}

impl From<MultiGradientsParams> for GradAdaptor {
    fn from(grads: MultiGradientsParams) -> Self {
        Self::Multi(grads)
    }
}

impl GradAdaptor {
    /// Remove a gradient parameter by ID.
    ///
    /// # Returns
    /// Maybe the (tensor, device) pair.
    pub fn remove<const D: usize>(&mut self, id: ParamId) -> Option<(Tensor<D>, Device)> {
        match self {
            GradAdaptor::Single(grads) => grads.remove(id).map(|t| {
                let device = t.device();
                (t, device)
            }),
            GradAdaptor::Multi(grads) => grads.remove(id),
        }
    }
}

enum GroupExecution<'a> {
    Streaming(Box<dyn GroupStepper + 'a>),
    Collected(&'a dyn GroupOptimizer, GroupUpdate),
}

impl<'a> GroupExecution<'a> {
    fn new(optimizer: &'a dyn GroupOptimizer) -> Self {
        match optimizer.streaming() {
            Some(stepper) => Self::Streaming(stepper),
            None => Self::Collected(optimizer, GroupUpdate::new()),
        }
    }
}

struct ModuleOptimizerMapper<'a> {
    path: Vec<String>,
    optimizer_groups: &'a [OptimizerGroup],
    // Indexed by group. Stays unallocated for per-parameter optimizers.
    updates: Vec<Option<GroupExecution<'a>>>,
    global_norm: Option<GlobalNorm>,
    states: &'a mut HashMap<ParamId, OptimizationContext>,
    grads: &'a mut GradAdaptor,
    lr_module: ModuleLearningRate,
}

impl ModuleOptimizerMapper<'_> {
    fn prepare_state<const D: usize>(
        &mut self,
        id: ParamId,
        device: &Device,
    ) -> Option<(usize, DynState)> {
        let context = self.states.remove(&id)?;
        let group_index = context.group_index;
        let optim = self.optimizer_groups[group_index].optim.as_ref();
        let state = match context.state {
            ParameterState::Live(state) => state,
            ParameterState::Recorded {
                rank,
                source,
                checked,
            } => {
                if let Some(rank) = rank
                    && rank != D
                {
                    assert!(
                        !checked,
                        "Checkpoint rank {rank} does not match rank {D} for parameter {id}"
                    );
                    return None;
                }
                let prefix = id.val().to_string();
                let mut source = Arc::unwrap_or_clone(source);
                if checked {
                    source.check_fields();
                }
                // The placement device may carry a different autodiff context than the gradient.
                let state = optim.state_unflatten(
                    D,
                    &prefix,
                    &mut source,
                    &device.clone().without_autodiff(),
                );
                if checked {
                    check_restored_state(&source, &prefix, state.is_some())
                        .expect("Cannot restore optimizer checkpoint on its update device");
                }
                state.filter(|_| source.invalid_field().is_none())?
            }
        };
        Some((group_index, optim.to_device_dyn(state, device)))
    }

    fn store_state(
        states: &mut HashMap<ParamId, OptimizationContext>,
        id: ParamId,
        path: String,
        group_index: usize,
        state: Option<DynState>,
    ) {
        if let Some(state) = state {
            states.insert(
                id,
                OptimizationContext {
                    group_index,
                    path: Some(path),
                    state: ParameterState::Live(state),
                },
            );
        }
    }

    fn finish<M: Module>(self, module: M) -> M {
        let mut writer = GroupWriter::default();
        for (index, execution) in self.updates.into_iter().enumerate() {
            let Some(GroupExecution::Collected(optimizer, mut update)) = execution else {
                continue;
            };
            optimizer.step_group(&mut update);
            for member in update.into_parameters() {
                let (id, path, tensor, state) = member.into_result();
                Self::store_state(self.states, id, path, index, state);
                writer.tensors.insert(id, tensor);
            }
        }
        if writer.tensors.is_empty() {
            return module;
        }
        module.map(&mut writer)
    }
}

impl ModuleMapper for ModuleOptimizerMapper<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let id = param.id;
        let Some((grad, device)) = self.grads.remove::<D>(id) else {
            return param;
        };
        let path = self.path.join(".");
        let (group_index, state) = match self.prepare_state::<D>(id, &device) {
            Some((group_index, state)) => (group_index, Some(state)),
            // An incomplete record follows the same group selection as a new parameter.
            None => (matching_group(self.optimizer_groups, id, Some(&path)), None),
        };
        let group = &self.optimizer_groups[group_index];
        debug_assert_eq!(
            grad.device(),
            device,
            "The gradient is on the provided device"
        );
        let grad = match (&self.global_norm, &group.grad_clipping) {
            (Some(norm), _) => norm.clip(id, grad, &device, group.compute_dtype),
            (None, Some(clipping)) => clipping.clip_for_update(grad, group.compute_dtype),
            (None, None) => grad,
        };
        let lr = self.lr_module.lr_from_param(id, Some(&path));
        let prepare = |tensor: Tensor<D>| {
            if tensor.device() != device {
                tensor.to_device(&device).inner()
            } else {
                tensor.inner()
            }
        };
        let optimizer = if let Some(group_optimizer) = group.optim.group_optimizer_dyn() {
            if self.updates.is_empty() {
                self.updates
                    .resize_with(self.optimizer_groups.len(), || None);
            }
            let execution = self.updates[group_index]
                .get_or_insert_with(|| GroupExecution::new(group_optimizer));
            match execution {
                GroupExecution::Streaming(stepper) => stepper.prepare(lr, D, state.as_ref()),
                GroupExecution::Collected(_, update) => {
                    let tensor = prepare(param.base());
                    update.push(GroupParameter::new(id, path, lr, tensor, grad, state));
                    return param;
                }
            }
        } else {
            group.optim.as_ref()
        };

        let (_, tensor, mapper) = param.consume();
        let context = ParameterContext::capture(&tensor);
        let (tensor, state) = optimizer.step_dyn(
            D,
            lr,
            prepare(tensor).into_bridge(),
            grad.into_bridge(),
            state,
        );
        Self::store_state(self.states, id, path, group_index, state);
        let tensor = context.restore(Tensor::from_bridge(tensor), id);
        Param::from_mapped_value(id, tensor, mapper)
    }
}

#[derive(Default)]
struct GroupWriter {
    // Keyed by parameter ID so updates stay associated through module traversal.
    tensors: HashMap<ParamId, BridgeTensor>,
}

impl ModuleMapper for GroupWriter {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(updated) = self.tensors.remove(&param.id) else {
            return param;
        };
        let (id, tensor, mapper) = param.consume();
        assert_eq!(
            updated.shape(),
            tensor.shape(),
            "Group optimizer changed the shape of parameter {id}"
        );
        let context = ParameterContext::capture(&tensor);
        let tensor = context.restore(Tensor::from_bridge(updated), id);
        Param::from_mapped_value(id, tensor, mapper)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AdamConfig, GradientsParams, SgdConfig,
        lr_scheduler::module_lr_scheduler::ModuleLearningRate,
    };
    use burn::module::ParamGroup;
    use burn::tensor::{DType, Distribution, FloatDType, Tensor, Tolerance};
    use burn_derive::Module;
    use burn_nn::{Linear, LinearConfig};

    #[derive(Module, Debug)]
    struct TwoLayerModel {
        layer_a: Linear,
        layer_b: Linear,
    }

    fn make_model(device: &Device) -> TwoLayerModel {
        TwoLayerModel {
            layer_a: LinearConfig::new(4, 4).init(device),
            layer_b: LinearConfig::new(4, 4).init(device),
        }
    }

    fn make_grads(model: &TwoLayerModel, x: Tensor<2>) -> GradientsParams {
        let out = model.layer_a.forward(x.clone()) + model.layer_b.forward(x);
        GradientsParams::from_grads(out.mean().backward(), model)
    }

    fn lr() -> ModuleLearningRate {
        ModuleLearningRate::from(0.01_f64)
    }

    /// A parameter trains under the checkpointing strategy of the device it
    /// was created on. The update leaves the tape and comes back, and it must
    /// come back with that strategy, or the next step's operations merge
    /// parameters of two strategies and refuse.
    #[test]
    fn step_keeps_the_gradient_checkpointing_strategy() {
        let device = Device::default().autodiff().gradient_checkpointing();
        let model = make_model(&device);
        let mut optim = sgd();

        let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
        let model = optim.step(lr(), model.clone(), make_grads(&model, x.clone()));

        assert_eq!(
            model.layer_a.weight.val().gradient_checkpointing_strategy(),
            device.gradient_checkpointing_strategy()
        );
        // Panics without the fix: the updated parameter and the input meet
        // under two strategies.
        let _ = optim.step(lr(), model.clone(), make_grads(&model, x));
    }

    fn sgd() -> ModuleOptimizer {
        SgdConfig::new().init()
    }

    /// to_record / load_record must fully preserve a stateful optimizer's internal state so that
    /// a step on the restored optimizer is numerically identical to one taken on the original.
    #[test]
    fn default_optimizer_state_survives_round_trip() {
        let device = Device::default().autodiff();
        let mut model = make_model(&device);
        let mut optim: ModuleOptimizer = AdamConfig::new().init();

        for _ in 0..3 {
            let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
            model = optim.step(lr(), model.clone(), make_grads(&model, x));
        }

        let record = optim.to_record();
        let mut reloaded: ModuleOptimizer = AdamConfig::new().init().load_record(record);

        let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
        let grads_a = make_grads(&model, x.clone());
        let grads_b = make_grads(&model, x);
        let from_orig = optim.step(lr(), model.clone(), grads_a);
        let from_reload = reloaded.step(lr(), model, grads_b);

        from_orig
            .layer_a
            .weight
            .val()
            .into_data()
            .assert_approx_eq::<f32>(
                &from_reload.layer_a.weight.val().into_data(),
                Tolerance::absolute(1e-6),
            );
    }

    #[test]
    fn checkpoint_resume_keeps_state_outside_autodiff() {
        let device = Device::default();
        let id = ParamId::new();
        let grad_device = device.clone().autodiff();
        let param = Param::initialized(id, Tensor::<1>::from_floats([1.], &grad_device));
        let mut uninterrupted = AdamConfig::new().init();
        let mut grads = GradientsParams::new();
        grads.register(id, Tensor::<1>::from_floats([2.], &device));
        let param = uninterrupted.step(lr(), param, grads);
        let mut resumed = AdamConfig::new()
            .init()
            .load_record(uninterrupted.to_record());

        let update_device = grad_device.clone().gradient_checkpointing();
        let multi_grads = || {
            let mut grads = GradientsParams::new();
            grads.register(id, Tensor::<1>::from_floats([-1.], &grad_device));
            MultiGradientsParams {
                grads: vec![(grads, update_device.clone())],
            }
        };
        let expected = uninterrupted.step_multi(lr(), param.clone(), multi_grads());
        let actual = resumed.step_multi(lr(), param, multi_grads());
        actual
            .val()
            .into_data()
            .assert_approx_eq::<f32>(&expected.val().into_data(), Tolerance::absolute(1e-6));
    }

    #[test]
    fn checkpoint_resume_places_custom_state_before_update() {
        #[derive(Clone)]
        struct StagingOptimizer;

        #[derive(Clone, crate::RecordState)]
        struct StagedState {
            pub placed: bool,
        }

        impl Optimizer for StagingOptimizer {
            type State<const D: usize> = StagedState;

            fn step<const D: usize>(
                &self,
                lr: crate::LearningRate,
                tensor: Tensor<D>,
                grad: Tensor<D>,
                state: Option<StagedState>,
            ) -> (Tensor<D>, Option<StagedState>) {
                let tensor = if state.is_some_and(|state| state.placed) {
                    tensor - grad.mul_scalar(lr)
                } else {
                    tensor
                };
                (tensor, Some(StagedState { placed: false }))
            }

            fn to_device<const D: usize>(mut state: StagedState, _: &Device) -> StagedState {
                state.placed = true;
                state
            }
        }

        let device = Device::default();
        let id = ParamId::new();
        let param = Param::initialized(
            id,
            Tensor::<1>::from_floats([4.], &device.clone().autodiff()),
        );
        let gradients = || {
            let mut grads = GradientsParams::new();
            grads.register(id, Tensor::<1>::from_floats([2.], &device));
            grads
        };
        let mut optimizer = ModuleOptimizer::from(StagingOptimizer);
        let param = optimizer.step(0.5, param, gradients());
        let mut resumed =
            ModuleOptimizer::from(StagingOptimizer).load_record(optimizer.to_record());

        let updated = resumed.step(0.5, param, gradients());
        updated.val().into_data().assert_eq(&[3.0_f32].into(), true);
    }

    #[test]
    fn checkpoint_after_partial_update_preserves_pending_state() {
        let model = scalar_params(DType::F32);
        let mut uninterrupted = AdamConfig::new().init();
        let grads = scalar_grads(&model, [1., 2.]);
        let model = uninterrupted.step(lr(), model, grads);
        let mut resumed = AdamConfig::new()
            .init()
            .load_record(uninterrupted.to_record());

        let partial_grads = || {
            let mut grads = GradientsParams::new();
            let grad = Tensor::<1>::from_floats([3.], &model[0].val().device().inner());
            grads.register(model[0].id, grad);
            grads
        };
        let expected = uninterrupted.step(lr(), model.clone(), partial_grads());
        let actual = resumed.step(lr(), model.clone(), partial_grads());

        let mut resumed = AdamConfig::new()
            .init()
            .from_bytes(resumed.into_bytes().unwrap())
            .unwrap();
        let grads = scalar_grads(&expected, [-2., -1.]);
        let expected = uninterrupted.step(lr(), expected, grads);
        let grads = scalar_grads(&actual, [-2., -1.]);
        let grads = MultiGradientsParams {
            grads: vec![(grads, actual[0].val().device().inner())],
        };
        let actual = resumed.step_multi(lr(), actual, grads);

        for (actual, expected) in actual.iter().zip(expected.iter()) {
            actual
                .val()
                .into_data()
                .assert_approx_eq::<f32>(&expected.val().into_data(), Tolerance::absolute(1e-6));
        }
    }

    /// The paths saved in OptimizerRecord enable load_record to route each parameter to the
    /// correct group optimizer. A step on the restored optimizer must be numerically identical
    /// to one on the original — for both the group (Adam) and the default (SGD) optimizer.
    #[test]
    fn group_optimizer_routes_correctly_after_record_round_trip() {
        let device = Device::default().autodiff();
        let mut model = make_model(&device);

        let make_optim = || {
            sgd().with_group(
                ParamGroup::from_predicate("layer_a"),
                AdamConfig::new().build(),
                None,
            )
        };
        let mut optim = make_optim();

        for _ in 0..3 {
            let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
            model = optim.step(lr(), model.clone(), make_grads(&model, x));
        }

        let record = optim.to_record();
        let mut reloaded = make_optim().load_record(record);

        let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
        let grads_a = make_grads(&model, x.clone());
        let grads_b = make_grads(&model, x);
        let from_orig = optim.step(lr(), model.clone(), grads_a);
        let from_reload = reloaded.step(lr(), model, grads_b);

        from_orig
            .layer_a
            .weight
            .val()
            .into_data()
            .assert_approx_eq::<f32>(
                &from_reload.layer_a.weight.val().into_data(),
                Tolerance::absolute(1e-6),
            );
        from_orig
            .layer_b
            .weight
            .val()
            .into_data()
            .assert_approx_eq::<f32>(
                &from_reload.layer_b.weight.val().into_data(),
                Tolerance::absolute(1e-6),
            );
    }

    /// Adding a group after training must clear accumulated state for matching params
    /// while leaving state for non-matching params untouched.
    #[test]
    fn with_group_clears_state_for_matching_params() {
        let device = Device::default().autodiff();
        let mut model = make_model(&device);
        let mut optim: ModuleOptimizer = AdamConfig::new().init();

        for _ in 0..2 {
            let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
            model = optim.step(lr(), model.clone(), make_grads(&model, x));
        }

        let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
        let restored = AdamConfig::new().init().load_record(optim.to_record());
        for optim in [optim, restored] {
            let mut optim = optim.with_group(
                ParamGroup::from_predicate("layer_a"),
                SgdConfig::new().build(),
                None,
            );
            _ = optim.step(lr(), model.clone(), make_grads(&model, x.clone()));

            let record = optim.to_record();
            let time_key_count = record.scalars.keys().filter(|k| k.contains("time")).count();
            assert_eq!(
                time_key_count, 2,
                "only layer_b params should carry Adam's time scalar after group switch"
            );
        }
    }

    #[test]
    fn group_reduction_shares_clipped_gradients_across_ranks_and_rates() {
        #[derive(Module, Debug)]
        struct Model {
            vector: Param<Tensor<1>>,
            matrix: Param<Tensor<2>>,
            separate: Param<Tensor<1>>,
            missing: Param<Tensor<1>>,
        }

        #[derive(Clone)]
        struct CoupledOptimizer(Option<Tensor<1>>);

        impl crate::GroupOptimizer for CoupledOptimizer {
            fn step_group(&self, group: &mut GroupUpdate) {
                let total = group
                    .iter()
                    .map(|p| p.flat_grad().sum())
                    .reduce(|a, b| a + b);
                group.step_each(&Self(total));
            }
        }

        impl Optimizer for CoupledOptimizer {
            type State<const D: usize> = ();

            fn group_optimizer(&self) -> Option<&dyn crate::GroupOptimizer> {
                Some(self)
            }

            fn step<const D: usize>(
                &self,
                lr: crate::LearningRate,
                tensor: Tensor<D>,
                grad: Tensor<D>,
                _: Option<()>,
            ) -> (Tensor<D>, Option<()>) {
                let total = self.0.clone().unwrap_or_else(|| grad.clone().sum());
                (
                    tensor - (grad * total.unsqueeze::<D>()).mul_scalar(lr),
                    None,
                )
            }

            fn to_device<const D: usize>(_: (), _: &Device) {}
        }

        let device = Device::default();
        let train = device.clone().autodiff();
        let model = Model {
            vector: Param::from_tensor(Tensor::zeros([1], &train)),
            matrix: Param::from_tensor(Tensor::zeros([1, 1], &train)),
            separate: Param::from_tensor(Tensor::zeros([1], &train)),
            missing: Param::from_tensor(Tensor::ones([1], &train)),
        };
        let mut grads = GradientsParams::new();
        grads.register(model.vector.id, Tensor::<1>::from_floats([1.], &device));
        grads.register(model.matrix.id, Tensor::<2>::from_floats([[3.]], &device));
        grads.register(model.separate.id, Tensor::<1>::from_floats([9.], &device));

        let rates = ModuleLearningRate::from_ordered_groups([
            (ParamGroup::all(), 0.5),
            (ParamGroup::from_path("matrix"), 0.125),
        ]);
        let mut optimizer = ModuleOptimizer::from(CoupledOptimizer(None))
            .with_grad_clipping(GradientClipping::Value(2.0))
            .with_group(
                ParamGroup::from_path("separate"),
                SgdConfig::new().build(),
                None,
            );
        let model = optimizer.step(rates, model, grads);

        // Only the vector and matrix share the clipped sum of 1 + 2.
        assert_eq!(model.vector.val().into_scalar::<f32>(), -1.5);
        assert_eq!(model.matrix.val().into_scalar::<f32>(), -0.75);
        assert_eq!(model.separate.val().into_scalar::<f32>(), -4.5);
        assert_eq!(model.missing.val().into_scalar::<f32>(), 1.0);
    }

    #[test]
    fn group_grad_clipping_applies_only_to_matching_params() {
        let device = Device::default().autodiff();
        let mut model = make_model(&device);

        let lr_value = 0.01;
        let threshold = 0.01_f32;
        let bound = (lr_value * threshold as f64) as f32;

        let mut optim = sgd().with_group(
            ParamGroup::from_predicate("layer_a"),
            SgdConfig::new().build(),
            Some(GradientClipping::Value(threshold)),
        );

        // Large inputs produce gradients that clearly exceed the clipping threshold.
        let x = Tensor::<2>::random([2, 4], Distribution::Uniform(100.0, 200.0), &device);
        let weight_a_before = model.layer_a.weight.val();
        let weight_b_before = model.layer_b.weight.val();

        model = optim.step(
            ModuleLearningRate::from(lr_value),
            model.clone(),
            make_grads(&model, x),
        );

        let diff_a = weight_a_before - model.layer_a.weight.val();
        let diff_b = weight_b_before - model.layer_b.weight.val();

        let eps = 1e-6_f32;
        for value in diff_a.into_data().iter::<f32>() {
            assert!(
                value.abs() <= bound + eps,
                "layer_a's group grad_clipping should keep every update within lr * threshold"
            );
        }
        assert!(
            diff_b
                .into_data()
                .iter::<f32>()
                .any(|value| value.abs() > bound + eps),
            "layer_b uses the default optimizer and should not be clipped"
        );
    }

    fn scalar_params(dtype: DType) -> [Param<Tensor<1>>; 2] {
        let device = Device::default().autodiff();
        core::array::from_fn(|_| Param::from_tensor(Tensor::zeros([1], (&device, dtype))))
    }

    fn scalar_grads(params: &[Param<Tensor<1>>; 2], values: [f32; 2]) -> GradientsParams {
        let mut grads = GradientsParams::new();
        for (param, value) in params.iter().zip(values) {
            grads.register(
                param.id,
                Tensor::<1>::from_floats([value], &Device::default()).cast(param.val().dtype()),
            );
        }
        grads
    }

    fn assert_params(params: &[Param<Tensor<1>>; 2], expected: [f32; 2]) {
        for (param, value) in params.iter().zip(expected) {
            let actual = param.val().into_scalar::<f32>();
            assert!(
                (actual - value).abs() < 1e-5,
                "expected {value}, got {actual}"
            );
        }
    }

    #[test]
    fn global_norm_scales_jointly_and_rounds_to_each_groups_gradient_dtype() {
        let model = scalar_params(DType::F16);
        let limit = 5.0 * 2.0_f32.powi(-30);
        let mut optim = sgd()
            .with_grad_clipping(GradientClipping::GlobalNorm(limit))
            .with_group(
                ParamGroup::from_ids(vec![model[1].id]),
                SgdConfig::new().build(),
                OptimizerPrecision::new(FloatDType::F32),
            );
        let grads = scalar_grads(&model, [3.0, 4.0]);
        let [bare, wrapped] = optim.step(32768.0, model, grads);
        // Both scaled gradients round to zero in F16. Only the F32 group retains
        // its 4 * 2^-30 gradient until the learning rate makes the update representable.
        assert_eq!(bare.val().into_scalar::<f32>(), 0.0);
        assert_eq!(wrapped.val().into_scalar::<f32>(), -1.0 / 8192.0);
    }

    #[test]
    fn norm_clips_f32_gradients_before_f16_updates() {
        let device = Device::default().autodiff();
        let model = Param::from_tensor(Tensor::<1>::zeros([2], (&device, DType::F32)));
        let mut grads = GradientsParams::new();
        grads.register(
            model.id,
            Tensor::<1>::from_floats([80_000.0, 60_000.0], &device.inner()),
        );
        let mut optim = ModuleOptimizer::with_precision(
            SgdConfig::new().build(),
            OptimizerPrecision::new(FloatDType::F16),
        )
        .with_grad_clipping(GradientClipping::Norm(5.0));
        let clipped = optim.step(1.0, model, grads);
        clipped
            .val()
            .into_data()
            .assert_eq(&[-4.0_f32, -3.0].into(), true);
    }

    #[test]
    fn global_norm_preserves_small_products_for_f64_updates() {
        if !Device::default().supports_dtype(DType::F64) {
            return;
        }

        let model = scalar_params(DType::F64);
        let small = 2.0_f32.powi(-80);
        let mut grads = GradientsParams::new();
        for (param, grad) in model.iter().zip([small, 1.0]) {
            grads.register(
                param.id,
                Tensor::<1>::from_floats([grad], &Device::default()),
            );
        }
        let mut optim = ModuleOptimizer::with_precision(
            SgdConfig::new().build(),
            OptimizerPrecision::new(FloatDType::F64),
        )
        .with_grad_clipping(GradientClipping::GlobalNorm(small));
        let [small_param, _] = optim.step(1.0, model, grads);
        assert_eq!(small_param.val().into_scalar::<f64>(), -2.0_f64.powi(-160));
    }

    #[test]
    fn global_norm_shares_the_f64_coefficient_across_groups() {
        if !Device::default().supports_dtype(DType::F64) {
            return;
        }

        let model = scalar_params(DType::F32);
        let limit = 2.0_f32.powi(-80);
        let mut optim = sgd()
            .with_grad_clipping(GradientClipping::GlobalNorm(limit))
            .with_group(
                ParamGroup::from_path("1"),
                SgdConfig::new().build(),
                OptimizerPrecision::new(FloatDType::F64),
            );
        let grads = scalar_grads(&model, [2.0_f32.powi(100); 2]);
        let clipped = optim.step(1.0, model, grads);
        // The shared scale underflows in F32, but both updates fit their F32 parameters.
        let expected = -limit * core::f32::consts::FRAC_1_SQRT_2;
        for param in clipped {
            assert_eq!(param.val().into_scalar::<f32>(), expected);
        }
    }

    #[test]
    #[should_panic(expected = "GlobalNorm requires all parameter groups to use None for clipping")]
    fn global_norm_rejects_adding_a_group_with_clipping() {
        sgd()
            .with_grad_clipping(GradientClipping::GlobalNorm(1.0))
            .with_group(
                ParamGroup::all(),
                SgdConfig::new().build(),
                Some(GradientClipping::Value(0.5)),
            );
    }

    #[test]
    #[should_panic(expected = "GlobalNorm requires all parameter groups to use None for clipping")]
    fn global_norm_rejects_existing_group_clipping() {
        sgd()
            .with_group(
                ParamGroup::all(),
                SgdConfig::new().build(),
                Some(GradientClipping::Norm(0.5)),
            )
            .with_grad_clipping(GradientClipping::GlobalNorm(1.0));
    }

    #[test]
    fn global_norm_scales_gradients_before_momentum() {
        let model = scalar_params(DType::F32);
        let momentum = crate::momentum::MomentumConfig::new().with_momentum(0.5);
        let mut optim = SgdConfig::new()
            .with_momentum(Some(momentum))
            .init()
            .with_grad_clipping(GradientClipping::GlobalNorm(4.5));
        let grads = scalar_grads(&model, [3.0, 4.0]);
        let model = optim.step(0.0, model, grads);

        // Suppress the new gradients so this update exposes only the previous velocity.
        let grads = scalar_grads(&model, [10.0, 10.0]);
        let model = optim
            .with_grad_clipping(GradientClipping::Value(0.0))
            .step(1.0, model, grads);
        assert_params(&model, [-1.35, -1.8]);
    }

    #[test]
    fn global_norm_uses_accumulated_gradients_in_step_multi() {
        let model = scalar_params(DType::F32);
        let mut optim = sgd().with_grad_clipping(GradientClipping::GlobalNorm(4.5));
        let contributions = MultiGradientsParams {
            grads: [[8.0, 1.0], [-5.0, 3.0]]
                .map(|values| (scalar_grads(&model, values), Device::default()))
                .into(),
        };
        let single = optim
            .clone()
            .step(1.0, model.clone(), scalar_grads(&model, [3.0, 4.0]));
        let multi = optim.step_multi(1.0, model, contributions);
        assert_params(&single, [-2.7, -3.6]);
        assert_params(&multi, single.map(|p| p.val().into_scalar::<f32>()));
    }

    fn quantized_grad() -> Tensor<1> {
        let device = Device::default();
        let scheme = device.settings().quantization.scheme;
        Tensor::from_floats([1., 2., 3., 4.], &device).quantize_dynamic(&scheme)
    }

    #[test]
    #[should_panic(expected = "GlobalNorm requires floating-point gradients")]
    fn global_norm_rejects_quantized_gradient_in_step() {
        let device = Device::default().autodiff();
        let param = Param::from_tensor(Tensor::<1>::zeros([4], &device));
        let mut grads = GradientsParams::new();
        grads.register(param.id, quantized_grad());
        sgd()
            .with_grad_clipping(GradientClipping::GlobalNorm(1.))
            .step(1., param, grads);
    }

    #[test]
    #[should_panic(expected = "GlobalNorm requires floating-point gradients")]
    fn global_norm_rejects_quantized_contribution_before_accumulation() {
        let device = Device::default();
        let param = Param::from_tensor(Tensor::<1>::zeros([4], &device.clone().autodiff()));
        let contributions = [Tensor::ones([4], &device), quantized_grad()].map(|grad| {
            let mut grads = GradientsParams::new();
            grads.register(param.id, grad);
            (grads, device.clone())
        });
        sgd()
            .with_grad_clipping(GradientClipping::GlobalNorm(1.))
            .step_multi(
                1.,
                param,
                MultiGradientsParams {
                    grads: contributions.into(),
                },
            );
    }

    #[test]
    fn global_norm_handles_zero_and_missing_gradients() {
        let model = scalar_params(DType::F32);
        let mut optim = sgd().with_grad_clipping(GradientClipping::GlobalNorm(0.0));
        let mut grads = GradientsParams::new();
        grads.register(model[0].id, Tensor::<1>::zeros([1], &Device::default()));
        let updated = optim.step(1.0, model, grads);
        assert_params(&updated, [0.0, 0.0]);
        let paths = optim.to_record().paths;
        assert_eq!(paths.len(), 1);
        assert!(paths.contains_key(&updated[0].id.val().to_string()));
        let updated = optim.step(1.0, updated, GradientsParams::new());
        assert_params(&updated, [0.0, 0.0]);
    }

    #[test]
    fn global_norm_counts_only_distinct_module_gradients() {
        let params = scalar_params(DType::F32);
        let mut grads = scalar_grads(&params, [3.0, 4.0]);
        grads.register(
            ParamId::new(),
            Tensor::<1>::from_floats([100.0], &Device::default()),
        );
        let model = [params[0].clone(), params[0].clone(), params[1].clone()];
        let updated = sgd()
            .with_grad_clipping(GradientClipping::GlobalNorm(5.5))
            .step(1.0, model, grads);
        let [first, _, last] = updated;
        assert_params(&[first, last], [-3.0, -4.0]);
    }

    #[test]
    fn global_norm_widens_the_sum_of_squares_for_fp16_gradients() {
        let device = Device::default();
        // The sum of squares is 65,536, which overflows F16. Its square root is exactly 256.
        let shape = [65_536];
        let param = Param::from_tensor(Tensor::<1>::zeros(
            shape,
            (&device.clone().autodiff(), DType::F16),
        ));
        let mut grads = GradientsParams::new();
        grads.register(param.id, Tensor::<1>::ones(shape, (&device, DType::F16)));

        let updated = sgd()
            .with_grad_clipping(GradientClipping::GlobalNorm(1.0))
            .step(1.0, param, grads)
            .val();

        assert_eq!(updated.dtype(), DType::F16);
        for value in updated.into_data().iter::<f32>() {
            assert_eq!(value, -1.0 / 256.0);
        }
    }

    #[test]
    fn global_norm_widens_contributions_before_accumulation() {
        let model = scalar_params(DType::F16);
        let grads = MultiGradientsParams {
            grads: [[40_000., 20_000.]; 2]
                .map(|values| (scalar_grads(&model, values), Device::default()))
                .into(),
        };
        let mut optim = sgd().with_grad_clipping(GradientClipping::GlobalNorm(5f32.sqrt()));
        let updated = optim.step_multi(1., model, grads);
        assert_params(&updated, [-2., -1.]);
        assert_eq!(updated[0].val().dtype(), DType::F16);
    }

    #[test]
    fn global_norm_combines_large_finite_gradients() {
        let model = scalar_params(DType::F32);
        let grads = scalar_grads(&model, [3e20, 4e20]);
        let mut optim = sgd().with_grad_clipping(GradientClipping::GlobalNorm(1.));
        assert_params(&optim.step(1., model, grads), [-0.6, -0.8]);
    }

    #[test]
    #[should_panic(expected = "GlobalNorm requires a nonnegative limit")]
    fn global_norm_rejects_nan_limit() {
        sgd().with_grad_clipping(GradientClipping::GlobalNorm(f32::NAN));
    }

    #[test]
    #[should_panic(expected = "Set GlobalNorm on the module optimizer")]
    fn global_norm_rejects_group_level_clipping() {
        sgd().with_group(
            ParamGroup::all(),
            SgdConfig::new().build(),
            Some(GradientClipping::GlobalNorm(1.)),
        );
    }

    /// An OptimizerRecord with empty paths map must load cleanly.
    /// Parameters default to the default optimizer.
    #[test]
    fn record_without_paths_loads_without_panic() {
        let device = Device::default().autodiff();
        let mut model = make_model(&device);
        let mut optim: ModuleOptimizer = AdamConfig::new().init();

        let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
        model = optim.step(lr(), model.clone(), make_grads(&model, x));

        // Simulate a record with empty paths.
        let mut record = optim.to_record();
        record.paths.clear();

        let mut optim_loaded: ModuleOptimizer = AdamConfig::new().init().load_record(record);

        let x = Tensor::<2>::random([2, 4], Distribution::Default, &device);
        let grads_a = make_grads(&model, x.clone());
        let grads_b = make_grads(&model, x);
        let from_orig = optim.step(lr(), model.clone(), grads_a);
        let from_reload = optim_loaded.step(lr(), model, grads_b);

        from_orig
            .layer_a
            .weight
            .val()
            .into_data()
            .assert_approx_eq::<f32>(
                &from_reload.layer_a.weight.val().into_data(),
                Tolerance::absolute(1e-6),
            );
        from_orig
            .layer_b
            .weight
            .val()
            .into_data()
            .assert_approx_eq::<f32>(
                &from_reload.layer_b.weight.val().into_data(),
                Tolerance::absolute(1e-6),
            );
    }
}
