//! Prepare host values once per distinct learning rate and parameter age.
use crate::{
    DynOptimizer, DynState, GroupOptimizer, GroupStepper, GroupUpdate, LearningRate,
    MappableOptimizer, Optimizer, dispatch_rank,
};
use alloc::{boxed::Box, collections::BTreeMap};
use burn_core::tensor::{Device, Tensor};
use core::ops::{Add, Mul};

/// A value shared by the tensor operations of one optimizer update.
///
/// Use `tensor * &value` or `tensor + &value` to apply it without allocating a tensor.
#[derive(Clone)]
pub struct StepScalar(f64);

impl<const D: usize> Mul<&StepScalar> for Tensor<D> {
    type Output = Self;
    fn mul(self, rhs: &StepScalar) -> Self {
        self.mul_scalar(rhs.0)
    }
}

impl<const D: usize> Add<&StepScalar> for Tensor<D> {
    type Output = Self;
    fn add(self, rhs: &StepScalar) -> Self {
        self.add_scalar(rhs.0)
    }
}

/// Inputs for a shared optimizer update.
pub struct StepContext {
    lr: LearningRate,
    time: usize,
}

impl StepContext {
    fn eager(lr: LearningRate, time: usize) -> Self {
        Self { lr, time }
    }

    /// Compute a fixed number of values from the effective learning rate and
    /// one-based update number. The closure must be pure. For optimizers that
    /// omit [PreparedOptimizer::time], the update number is always one.
    pub fn values<const N: usize>(
        self,
        compute: impl FnOnce(LearningRate, usize) -> [f64; N],
    ) -> [StepScalar; N] {
        compute(self.lr, self.time).map(StepScalar)
    }
}

/// A per-parameter update with shared scalar preparation.
///
/// Return `Some(self)` from [Optimizer::group_optimizer] and delegate
/// [Optimizer::step] to [Self::step_prepared]. The module then prepares
/// values once for each (learning rate, update count) pair.
pub trait PreparedOptimizer: MappableOptimizer {
    /// Shared values, for example `[StepScalar; 3]` for Adam.
    type Step: Clone + Send + Sync + 'static;

    /// Describe the shared values using [StepContext::values].
    fn prepare(&self, context: StepContext) -> Self::Step;

    /// Apply the prepared values using tensor operations, advancing the state.
    fn apply<const D: usize>(
        &self,
        step: &Self::Step,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>);

    /// Completed updates to this parameter. Return zero for count-independent
    /// updates. A positive count must increase by one on each update.
    fn time<const D: usize>(_state: &Self::State<D>) -> usize {
        0
    }

    /// Run the same update for an individual parameter.
    fn step_prepared<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let time = state.as_ref().map_or(0, Self::time::<D>);
        let step = self.prepare(StepContext::eager(lr, time + 1));
        self.apply(&step, tensor, grad, state)
    }
}

struct PreparedGroup<'a, O: PreparedOptimizer> {
    optimizer: &'a O,
    steps: BTreeMap<(u64, usize), Bound<O>>,
}

impl<O: PreparedOptimizer> GroupStepper for PreparedGroup<'_, O> {
    fn prepare(
        &mut self,
        lr: LearningRate,
        rank: usize,
        state: Option<&DynState>,
    ) -> &dyn DynOptimizer {
        let time = state.map_or(0, |state| {
            dispatch_rank!(rank, D => {
                O::time::<D>(state.downcast_ref::<O::State<D>>())
            })
        });
        self.steps
            .entry((lr.to_bits(), time))
            .or_insert_with(|| Bound {
                optimizer: self.optimizer.clone(),
                step: self.optimizer.prepare(StepContext::eager(lr, time + 1)),
            })
    }
}

impl<O: PreparedOptimizer> GroupOptimizer for O {
    fn step_group(&self, group: &mut GroupUpdate) {
        let mut steps = PreparedGroup {
            optimizer: self,
            steps: BTreeMap::new(),
        };
        for p in group {
            p.step(steps.prepare(p.lr(), p.rank(), p.state()));
        }
    }

    fn streaming(&self) -> Option<Box<dyn GroupStepper + '_>> {
        Some(Box::new(PreparedGroup {
            optimizer: self,
            steps: BTreeMap::new(),
        }))
    }
}

// Delegate rank dispatch and state handling to the existing per-parameter implementation.
#[derive(Clone)]
struct Bound<O: PreparedOptimizer> {
    optimizer: O,
    step: O::Step,
}

impl<O: PreparedOptimizer> Optimizer for Bound<O> {
    type State<const D: usize> = O::State<D>;
    fn step<const D: usize>(
        &self,
        _: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        self.optimizer.apply(&self.step, tensor, grad, state)
    }
    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        O::to_device::<D>(state, device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradientsParams, ModuleLearningRate, ModuleOptimizer, OptimizerStateMapper};
    use alloc::sync::Arc;
    use burn_core::module::ParamGroup;
    use burn_nn::LinearConfig;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, crate::RecordState)]
    struct Count {
        time: usize,
    }

    #[derive(Clone, Default)]
    struct Counting(Arc<AtomicUsize>);

    impl Optimizer for Counting {
        type State<const D: usize> = Count;

        fn group_optimizer(&self) -> Option<&dyn GroupOptimizer> {
            Some(self)
        }

        fn step<const D: usize>(
            &self,
            lr: LearningRate,
            tensor: Tensor<D>,
            grad: Tensor<D>,
            state: Option<Self::State<D>>,
        ) -> (Tensor<D>, Option<Self::State<D>>) {
            self.step_prepared(lr, tensor, grad, state)
        }

        fn to_device<const D: usize>(state: Count, _: &Device) -> Count {
            state
        }
    }

    impl MappableOptimizer for Counting {
        fn map_state<const D: usize, M: OptimizerStateMapper>(
            state: Self::State<D>,
            _: &M,
        ) -> Self::State<D> {
            state
        }
    }

    impl PreparedOptimizer for Counting {
        type Step = [StepScalar; 1];

        fn prepare(&self, context: StepContext) -> Self::Step {
            self.0.fetch_add(1, Ordering::Relaxed);
            context.values(|lr, time| [lr * time as f64])
        }

        fn time<const D: usize>(state: &Self::State<D>) -> usize {
            state.time
        }

        fn apply<const D: usize>(
            &self,
            [factor]: &Self::Step,
            tensor: Tensor<D>,
            grad: Tensor<D>,
            state: Option<Self::State<D>>,
        ) -> (Tensor<D>, Option<Self::State<D>>) {
            let time = state.map_or(1, |s| s.time + 1);
            (tensor - grad * factor, Some(Count { time }))
        }
    }

    #[test]
    fn preparation_is_shared_only_for_matching_rates_and_update_counts() {
        let device = Device::default();
        let mut model = LinearConfig::new(1, 1).init(&device.clone().autodiff());
        let weight = model.weight.id;
        let bias = model.bias.as_ref().unwrap().id;
        let initial = model.bias.as_ref().unwrap().val().into_scalar::<f32>();
        let optimizer = Counting::default();
        let mut module = ModuleOptimizer::from(optimizer.clone());
        for (bias_lr, expected) in [(Some(0.5), 1), (Some(0.25), 2), (None, 1), (Some(0.5), 2)] {
            let mut grads = GradientsParams::new();
            grads.register(weight, Tensor::<2>::ones([1, 1], &device));
            if bias_lr.is_some() {
                grads.register(bias, Tensor::<1>::ones([1], &device));
            }
            let rates = ModuleLearningRate::from_ordered_groups([
                (ParamGroup::all(), 0.5),
                (ParamGroup::from_path("bias"), bias_lr.unwrap_or(0.5)),
            ]);
            model = module.step(rates, model, grads);
            assert_eq!(optimizer.0.swap(0, Ordering::Relaxed), expected);
        }
        let actual = model.bias.unwrap().val().into_scalar::<f32>();
        assert!((actual - (initial - 2.5)).abs() < 1e-6);
    }
}
