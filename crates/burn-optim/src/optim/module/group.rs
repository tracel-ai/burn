use alloc::sync::Arc;
use burn_core::{module::ParamGroup, tensor::FloatDType};

use crate::{
    DynOptimizer, Optimizer, OptimizerPrecision, OptimizerStateStorage, WeightStorage,
    grad_clipping::GradientClipping,
};

/// An optimizer and its precision policy for one parameter group.
///
/// Pass it to [`crate::ModuleOptimizer::from`] for the default group or to
/// [`crate::ModuleOptimizer::with_group`] for a selection of parameters.
#[derive(Clone)]
pub struct OptimizerGroup<O> {
    optimizer: O,
    compute_dtype: Option<FloatDType>,
}

impl<O: DynOptimizer + 'static> OptimizerGroup<O> {
    /// Use the optimizer with its native precision and state representation.
    pub fn new(optimizer: O) -> Self {
        Self {
            optimizer,
            compute_dtype: None,
        }
    }

    pub(super) fn register(
        self,
        group: ParamGroup,
        grad_clipping: Option<GradientClipping>,
    ) -> RegisteredGroup {
        RegisteredGroup {
            group,
            optim: Arc::new(self.optimizer),
            compute_dtype: self.compute_dtype,
            grad_clipping,
        }
    }
}

impl<O: Optimizer> OptimizerGroup<O> {
    /// Configure compute precision, statistic storage, and weight storage for this group.
    /// The module optimizer clips gradients before rounding them to the update dtype.
    pub fn with_precision<S: OptimizerStateStorage<O>, W: WeightStorage>(
        self,
        precision: OptimizerPrecision<S, W>,
    ) -> OptimizerGroup<impl DynOptimizer + Clone> {
        OptimizerGroup {
            compute_dtype: Some(precision.compute),
            optimizer: precision.apply_to(self.optimizer),
        }
    }
}

impl<O: DynOptimizer + 'static> From<O> for OptimizerGroup<O> {
    fn from(optimizer: O) -> Self {
        Self::new(optimizer)
    }
}

#[derive(Clone)]
pub(super) struct RegisteredGroup {
    pub(super) group: ParamGroup,
    pub(super) optim: Arc<dyn DynOptimizer>,
    pub(super) compute_dtype: Option<FloatDType>,
    pub(super) grad_clipping: Option<GradientClipping>,
}
