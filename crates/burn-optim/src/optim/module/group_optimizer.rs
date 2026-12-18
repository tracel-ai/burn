use super::{GroupStepper, GroupUpdate};
use alloc::boxed::Box;

/// Updates the active parameters of one optimizer group together.
///
/// Implement [`Optimizer::group_optimizer`](crate::Optimizer::group_optimizer)
/// by returning `Some(self)` to opt in. For example, compute a reduction over
/// [`GroupUpdate::iter`] and then apply it through [`GroupUpdate::iter_mut`].
///
/// Use native precision for cross-parameter updates. An explicit
/// [`OptimizerPrecision`](crate::OptimizerPrecision) policy applies the
/// per-parameter [`Optimizer::step`](crate::Optimizer::step) implementation.
///
/// # Assumptions
///
/// Each member receives an update that preserves its shape and device and produces the
/// state expected by the optimizer's checkpoint and placement methods.
/// Members can have different ranks, devices, dtypes and learning rates.
///
/// # Guarantees
///
/// [`ModuleOptimizer`](crate::ModuleOptimizer) provides each nonempty group
/// with clipped gradients and restored state. Missing gradients leave their
/// parameters and state untouched.
pub trait GroupOptimizer: Send + Sync {
    /// Compute updates once for the entire group before installing any of them.
    fn step_group(&self, group: &mut GroupUpdate);

    /// Prepare an equivalent one-pass update when each parameter can be
    /// processed before the next one's gradient is available.
    #[doc(hidden)]
    fn streaming(&self) -> Option<Box<dyn GroupStepper + '_>> {
        None
    }

    /// Provide graph bindings for an initialized group when supported.
    #[cfg(all(feature = "capture", feature = "std"))]
    #[doc(hidden)]
    fn graph(&self) -> Option<alloc::sync::Arc<dyn crate::optim::UpdateGraph>> {
        None
    }
}
