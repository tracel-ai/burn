use alloc::boxed::Box;
use burn_std::sync::Arc;

use super::StepPlacer;

/// The scope an operation was recorded in, opaque to autodiff: what the installed
/// [`ScopeCapturer`] captured for it.
pub type StepScope = Arc<dyn core::any::Any + Send + Sync>;

static CAPTURER: spin::Once<&'static dyn ScopeCapturer> = spin::Once::new();

/// Captures the scope each operation is recorded in, and makes the placer that enters it for
/// each step of a backward.
pub trait ScopeCapturer: Send + Sync {
    /// The scope of the operation being recorded, or `None` where it has none.
    ///
    /// # Assumptions
    ///
    /// Called on the thread that records the operation, while it records it.
    fn capture(&self) -> Option<StepScope>;

    /// The placer of a backward about to run.
    ///
    /// # Assumptions
    ///
    /// Called on the thread that runs the backward.
    fn placer(&self) -> Box<dyn StepPlacer>;

    /// Makes this the process's capturer.
    ///
    /// # Guarantees
    ///
    /// The first capturer installed stays: installing another later does nothing.
    fn install(&'static self)
    where
        Self: Sized,
    {
        CAPTURER.call_once(|| self);
    }
}

/// The installed capturer, or `None` before one is.
pub fn installed_capturer() -> Option<&'static dyn ScopeCapturer> {
    CAPTURER.get().copied()
}
