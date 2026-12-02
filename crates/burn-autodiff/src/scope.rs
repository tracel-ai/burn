//! Record the scope in which every backward operation runs, based on the scope of the forward
//! operation that registered it.
//!
//! A backward runs every step of the graph from one call, so an observer of the forward sees all
//! of its work under that call alone. A [`StepScoper`], once installed, captures a scope for each
//! operation as it is recorded and has each step's work run inside the scope its operation was
//! recorded in: a profiler can then place the backward of every layer under that layer.

use alloc::boxed::Box;
use burn_std::sync::Arc;

/// The scope an operation was recorded in, opaque to autodiff: what the installed
/// [`StepScoper`] captured for it.
pub type StepScope = Arc<dyn core::any::Any + Send + Sync>;

/// The scoper the process installed, if any.
static SCOPER: spin::Once<&'static dyn StepScoper> = spin::Once::new();

/// Captures the scope of each recorded operation, and runs each step of a backward inside it.
///
/// # Assumptions
///
/// An operation is recorded, and its backward run, on the thread whose scope it belongs to:
/// autodiff calls [`capture`](Self::capture) on the thread recording the operation and
/// [`scoping`](Self::scoping) on the thread calling `backward`.
pub trait StepScoper: Send + Sync {
    /// The scope of an operation recorded now on this thread, or `None` where it has none.
    fn capture(&self) -> Option<StepScope>;

    /// A backward's scoping, which every step enters before it runs, in the order the steps
    /// run. Dropping it leaves every scope it entered.
    fn scoping(&self) -> Box<dyn StepScoping>;

    /// Makes this the process's scoper. The first one installed stays: installing another later
    /// does nothing.
    fn install(&'static self)
    where
        Self: Sized,
    {
        SCOPER.call_once(|| self);
    }
}

/// The scopes one backward runs its steps in.
pub trait StepScoping {
    /// Runs the step about to run inside `scope`, the one its operation was recorded in, or
    /// outside every recorded scope where it has none.
    fn enter(&mut self, scope: Option<&StepScope>);
}

/// The installed scoper, or `None` before one is.
pub(crate) fn installed_scoper() -> Option<&'static dyn StepScoper> {
    SCOPER.get().copied()
}
