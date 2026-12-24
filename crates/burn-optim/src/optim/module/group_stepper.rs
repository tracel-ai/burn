use super::{DynOptimizer, DynState};
use crate::LearningRate;

/// Prepares rank-generic updates as parameters arrive during one module step.
///
/// # Assumptions
///
/// A stepper belongs to a single optimizer group for a single step.
///
/// # Guarantees
///
/// The returned optimizer receives the same rate, rank and state as the
/// corresponding preparation, with no intervening group member.
#[doc(hidden)]
pub trait GroupStepper {
    /// Reuse group computations that apply to this member.
    fn prepare(
        &mut self,
        lr: LearningRate,
        rank: usize,
        state: Option<&DynState>,
    ) -> &dyn DynOptimizer;
}
