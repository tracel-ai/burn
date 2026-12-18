//! Bind an initialized module optimizer to a shared device state. The first
//! eager update has already restored any staged checkpoint and created moments.
use crate::lr_scheduler::module_lr_scheduler::ModuleLrScheduler;
use crate::optim::{
    GradientsParams, ModuleOptimizer, UpdateGraph, module_optimizer::ParameterState,
};
use burn_core::{
    module::{Module, ModuleMapper, Param, ParamId},
    tensor::{Bool, DType, GraphTensors, GraphValue, Int, Tensor, TensorData},
};
use std::sync::Arc;

/// Layout of one learner's model, gradients, optimizer statistics and update clock.
#[doc(hidden)]
pub struct TrainingGraphPlan<M> {
    template: M,
    optimizer: ModuleOptimizer,
    algorithm: Arc<dyn UpdateGraph>,
    double: bool,
    initial_time: usize,
    accumulate: bool,
    ids: Vec<ParamId>,
}

impl<M: Module> TrainingGraphPlan<M> {
    pub fn new(
        model: &M,
        optimizer: &ModuleOptimizer,
        scheduler: &ModuleLrScheduler,
        accumulate: bool,
    ) -> Option<(Self, GraphTensors)> {
        let devices = model.devices();
        let [_] = devices.as_slice() else {
            return None;
        };
        let [group] = optimizer.optimizers.as_slice() else {
            return None;
        };
        if scheduler.num_groups() != 1
            || group.grad_clipping.is_some()
            || group.compute_dtype.is_some()
        {
            return None;
        }
        let algorithm = group.optim.group_optimizer_dyn()?.graph()?;
        let template = model.valid();
        let mut plan = Self {
            template,
            optimizer: optimizer.clone(),
            algorithm,
            double: false,
            initial_time: 0,
            accumulate,
            ids: Vec::new(),
        };
        let mut state = GraphTensors::default();
        let mut writer = Write {
            state: &mut state,
            optimizer,
            algorithm: plan.algorithm.as_ref(),
            ids: Vec::new(),
            gradients: None,
            accumulate,
            time: None,
            supported: true,
            double: false,
        };
        // Use map in both directions. Module::visit may walk in a different order.
        plan.template.valid().map(&mut writer);
        if !writer.supported {
            return None;
        }
        plan.ids = writer.ids;
        plan.initial_time = writer.time?;
        plan.double = writer.double;
        Some((plan, state))
    }

    /// Prepare the next update from the same learning rate as eager training.
    pub fn inputs(&self, lr: f64, updates: usize) -> TensorData {
        // A zero count after warm-up means that the optimizer ignores time.
        let time = if self.initial_time == 0 {
            1
        } else {
            self.initial_time + updates + 1
        };
        self.algorithm.inputs(lr, time, self.double)
    }

    /// Record forward and backward, adding gradients to the shared buffers.
    pub fn accumulate<O>(
        &self,
        state: GraphTensors,
        train: impl FnOnce(&M) -> (GradientsParams, O),
    ) -> (GraphTensors, O) {
        let (mut step, grads, output) = self.train(state, train);
        step.grads.accumulate(&step.model, grads);
        (self.encode(step), output)
    }

    /// Record forward, backward and the update in the same graph.
    pub fn batch<O>(
        &self,
        state: GraphTensors,
        inputs: Tensor<1>,
        train: impl FnOnce(&M) -> (GradientsParams, O),
        optimize: impl FnOnce(M, &mut ModuleOptimizer, GradientsParams) -> M,
    ) -> (GraphTensors, O) {
        let (mut step, grads, output) = self.train(state, train);
        step.grads = grads;
        (self.encode(self.apply(step, inputs, optimize)), output)
    }

    fn train<O>(
        &self,
        state: GraphTensors,
        train: impl FnOnce(&M) -> (GradientsParams, O),
    ) -> (Step<M>, GradientsParams, O) {
        let step = self.bind(state, 0);
        let (grads, output) = train(&step.model);
        assert!(
            grads.len() == self.optimizer.param_context.len()
                && grads
                    .ids()
                    .iter()
                    .all(|id| self.optimizer.param_context.contains_key(*id)),
            "Training graph changed gradient participation"
        );
        (step, grads, output)
    }

    pub fn update(
        &self,
        state: GraphTensors,
        inputs: Tensor<1>,
        optimize: impl FnOnce(M, &mut ModuleOptimizer, GradientsParams) -> M,
    ) -> GraphTensors {
        let step = self.bind(state, 0);
        self.encode(self.apply(step, inputs, optimize))
    }

    /// Materialize ordinary optimizer state only at learner observation boundaries.
    pub fn restore(&mut self, state: GraphTensors, updates: usize) -> (M, ModuleOptimizer) {
        let step = self.bind(state, updates);
        // Share the learner snapshot instead of pinning the initial parameters and
        // moments for the entire run. The initial update count stays unchanged.
        self.template = step.model.valid();
        self.optimizer = step.optimizer.clone();
        (step.model, step.optimizer)
    }

    fn apply(
        &self,
        mut step: Step<M>,
        inputs: Tensor<1>,
        optimize: impl FnOnce(M, &mut ModuleOptimizer, GradientsParams) -> M,
    ) -> Step<M> {
        step.optimizer.optimizers[0].optim = self.algorithm.bind(inputs);
        let grads = core::mem::take(&mut step.grads);
        step.model = optimize(step.model, &mut step.optimizer, grads);
        step
    }

    fn bind(&self, mut state: GraphTensors, updates: usize) -> Step<M> {
        let mut optimizer = self.optimizer.clone();
        let mut grads = GradientsParams::new();
        let mut reader = Read {
            state: &mut state,
            optimizer: &mut optimizer,
            algorithm: self.algorithm.as_ref(),
            ids: self.ids.iter(),
            gradients: self.accumulate.then_some(&mut grads),
            time: self.initial_time + updates,
        };
        let model = self.template.valid().map(&mut reader).train();
        assert!(
            reader.ids.next().is_none(),
            "Missing training graph parameter"
        );
        Step {
            model,
            optimizer,
            grads,
        }
    }

    fn encode(&self, step: Step<M>) -> GraphTensors {
        let mut state = GraphTensors::default();
        let mut writer = Write {
            state: &mut state,
            optimizer: &step.optimizer,
            algorithm: self.algorithm.as_ref(),
            ids: Vec::new(),
            gradients: Some(step.grads),
            accumulate: self.accumulate,
            time: None,
            supported: true,
            double: false,
        };
        step.model.valid().map(&mut writer);
        assert!(
            writer.supported && writer.ids == self.ids,
            "Training graph changed parameter identity or optimizer state"
        );
        state
    }
}

struct Step<M> {
    model: M,
    optimizer: ModuleOptimizer,
    grads: GradientsParams,
}

struct Write<'a> {
    state: &'a mut GraphTensors,
    optimizer: &'a ModuleOptimizer,
    algorithm: &'a dyn UpdateGraph,
    ids: Vec<ParamId>,
    gradients: Option<GradientsParams>,
    accumulate: bool,
    time: Option<usize>,
    supported: bool,
    double: bool,
}

impl ModuleMapper for Write<'_> {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        self.ids.push(p.id);
        p.val().encode(self.state);
        let Some(context) = self.optimizer.param_context.get(&p.id) else {
            return p;
        };
        let ParameterState::Live(state) = &context.state else {
            self.supported = false;
            return p;
        };
        if self.accumulate {
            self.gradients
                .as_mut()
                .and_then(|g| g.remove::<D>(p.id))
                .unwrap_or_else(|| p.val().zeros_like())
                .encode(self.state);
        }
        self.double |= p.val().dtype() == DType::F64;
        let time = self.algorithm.write(state, self.state);
        self.supported &= *self.time.get_or_insert(time) == time;
        p
    }
    fn map_int<const D: usize>(&mut self, p: Param<Tensor<D, Int>>) -> Param<Tensor<D, Int>> {
        self.ids.push(p.id);
        p.val().encode(self.state);
        p
    }
    fn map_bool<const D: usize>(&mut self, p: Param<Tensor<D, Bool>>) -> Param<Tensor<D, Bool>> {
        self.ids.push(p.id);
        p.val().encode(self.state);
        p
    }
}

struct Read<'a> {
    state: &'a mut GraphTensors,
    optimizer: &'a mut ModuleOptimizer,
    algorithm: &'a dyn UpdateGraph,
    ids: std::slice::Iter<'a, ParamId>,
    gradients: Option<&'a mut GradientsParams>,
    time: usize,
}

impl ModuleMapper for Read<'_> {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        assert_eq!(self.ids.next(), Some(&p.id));
        let p = p.map(|_| Tensor::decode(self.state));
        let Some(context) = self.optimizer.param_context.get_mut(&p.id) else {
            return p;
        };
        let ParameterState::Live(state) = &mut context.state else {
            unreachable!()
        };
        if let Some(grads) = &mut self.gradients {
            grads.register(p.id, Tensor::<D>::decode(self.state));
        }
        *state = self.algorithm.read(state, self.state, self.time);
        p
    }
    fn map_int<const D: usize>(&mut self, p: Param<Tensor<D, Int>>) -> Param<Tensor<D, Int>> {
        assert_eq!(self.ids.next(), Some(&p.id));
        p.map(|_| Tensor::decode(self.state))
    }
    fn map_bool<const D: usize>(&mut self, p: Param<Tensor<D, Bool>>) -> Param<Tensor<D, Bool>> {
        assert_eq!(self.ids.next(), Some(&p.id));
        p.map(|_| Tensor::decode(self.state))
    }
}
