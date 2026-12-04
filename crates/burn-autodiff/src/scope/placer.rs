use super::StepScope;

/// Places each step of one backward in the scope its operation was recorded in.
///
/// # Assumptions
///
/// [`place`](Self::place) is called before each step, in the order the steps run, on the thread
/// that runs them, with the scope the installed capturer captured for the step's operation.
///
/// # Guarantees
///
/// Dropping it leaves every scope it entered.
pub trait StepPlacer {
    /// Enters `scope` for the step about to run, or no recorded scope where it has none.
    fn place(&mut self, scope: Option<&StepScope>);
}
