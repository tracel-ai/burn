use alloc::{boxed::Box, sync::Arc};
use burn_core::{module::ParamGroup, tensor::FloatDType};

use crate::{
    DynOptimizer, Optimizer, OptimizerPrecision, OptimizerStateStorage, WeightStorage,
    grad_clipping::GradientClipping,
};

/// Optional precision and gradient clipping for [`ModuleOptimizer::with_group`](crate::ModuleOptimizer::with_group).
/// Pass an [`OptimizerPrecision`] directly when the group needs no clipping of its own.
/// Pass `None` or `Some(clipping)` directly to keep the optimizer's native precision.
pub struct OptimizerGroupSettings<O> {
    compute_dtype: Option<FloatDType>,
    configure: Box<dyn FnOnce(O) -> Arc<dyn DynOptimizer> + Send + Sync>,
    pub(super) grad_clipping: Option<GradientClipping>,
}

impl<O: Optimizer> OptimizerGroupSettings<O> {
    /// Set the group's update dtype, statistic storage, and weight storage.
    pub fn with_precision<S: OptimizerStateStorage<O>, W: WeightStorage>(
        precision: OptimizerPrecision<S, W>,
    ) -> Self {
        Self {
            compute_dtype: Some(precision.compute),
            configure: Box::new(move |optimizer| Arc::new(precision.apply_to(optimizer))),
            grad_clipping: None,
        }
    }
}

impl<O> OptimizerGroupSettings<O> {
    /// Clip the gradients of parameters in this group before the optimizer update.
    pub fn with_grad_clipping(mut self, clipping: GradientClipping) -> Self {
        self.grad_clipping = Some(clipping);
        self
    }

    pub(super) fn register(self, group: ParamGroup, optimizer: O) -> OptimizerGroup {
        OptimizerGroup {
            group,
            optim: (self.configure)(optimizer),
            compute_dtype: self.compute_dtype,
            grad_clipping: self.grad_clipping,
        }
    }
}

impl<O: Optimizer, S: OptimizerStateStorage<O>, W: WeightStorage> From<OptimizerPrecision<S, W>>
    for OptimizerGroupSettings<O>
{
    fn from(precision: OptimizerPrecision<S, W>) -> Self {
        Self::with_precision(precision)
    }
}

impl<O: DynOptimizer + 'static> From<Option<GradientClipping>> for OptimizerGroupSettings<O> {
    fn from(grad_clipping: Option<GradientClipping>) -> Self {
        Self {
            compute_dtype: None,
            configure: Box::new(|optimizer| Arc::new(optimizer)),
            grad_clipping,
        }
    }
}

#[derive(Clone)]
pub(super) struct OptimizerGroup {
    pub(super) group: ParamGroup,
    pub(super) optim: Arc<dyn DynOptimizer>,
    pub(super) compute_dtype: Option<FloatDType>,
    pub(super) grad_clipping: Option<GradientClipping>,
}
