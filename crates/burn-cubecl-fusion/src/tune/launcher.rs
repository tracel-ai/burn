//! Strategy trait ([`FusedCandidate`]) and execution target classification ([`LaunchTarget`])
//! for fused-vs-fallback autotune races.

use crate::CubeFusionHandle;
use crate::engine::trace::{FuseTrace, TuneOutput};
use burn_fusion::stream::Context;
use cubecl::tune::AutotuneKey;

/// Execution context of a fused autotune candidate launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchTarget {
    /// Live execution against the caller's real fusion context; outputs are kept.
    Original,
    /// Sandboxed execution against a forked context during an autotune benchmark trial.
    Benchmark,
}

/// Strategy describing a fused optimization raced against its unfused fallback by
/// [`ComposedCandidate`](super::ComposedCandidate).
///
/// # Assumptions
///
/// - Any unfused routine election required by [`launch_fused`](Self::launch_fused) has settled
///   before the candidate is passed to [`ComposedCandidate::execute`](super::ComposedCandidate::execute).
///
/// # Guarantees
///
/// - [`launch_fallback`](Self::launch_fallback) succeeds and populates every expected output
///   handle in `context`.
/// - [`launch_fused`](Self::launch_fused) leaves `context` unmodified whenever it returns `Err`,
///   so [`LaunchTarget::Original`] may transparently fall back to
///   [`launch_fallback`](Self::launch_fallback).
pub trait FusedCandidate: Send + Sync + 'static {
    /// Autotune key uniquely identifying this fused candidate's kernel shape and settings.
    type Key: AutotuneKey;

    /// Returns the fusion trace whose index inputs must be zeroed in benchmark sandboxes.
    fn trace(&self) -> &FuseTrace;

    /// Builds the autotune key for this candidate from the original `context`.
    ///
    /// # Assumptions
    ///
    /// - `context` is the original (unforked) fusion context for this candidate.
    fn key(&self, context: &Context<CubeFusionHandle>) -> Self::Key;

    /// Attempts to run the fused kernel into `context` for `target`.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic message when the fused kernel declines or fails validation before
    /// modifying `context`.
    fn launch_fused(
        &self,
        context: &mut Context<CubeFusionHandle>,
        target: LaunchTarget,
    ) -> Result<TuneOutput, String>;

    /// Runs the unfused fallback operations into `context` and returns its [`TuneOutput`].
    fn launch_fallback(&self, context: &mut Context<CubeFusionHandle>) -> TuneOutput;
}
