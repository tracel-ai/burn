//! Typed refusal reason when a fused tile launch does not apply: [`TileFusionDecline`].

/// Why a [`TileOptimization`](super::TileOptimization) declined to execute its fused path and fell
/// back to unfused operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileFusionDecline {
    /// The underlying tile routine or stateful destination declined to serve the launch.
    Unserved(&'static str),
    /// No elected strategy was settled by the backend's [`RoutineElector`](crate::RoutineElector).
    NoElectedStrategy,
    /// Input/output shapes or dtypes do not satisfy the fused launch's preconditions.
    UnsupportedShape,
    /// Binding count would exceed the device's limit.
    BindingLimitExceeded,
}
