//! Fixed ordering phases for [`GraphTransformer`](super::GraphTransformer) passes:
//! [`TransformPhase`].

/// Fixed phase order in which [`FusionPipeline`](super::FusionPipeline) runs registered
/// [`GraphTransformer`](super::GraphTransformer) passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TransformPhase {
    /// Structural rewrites such as single-use reshape folding.
    ProblemRewrite = 0,
    /// Storage layout propagation (e.g. NHWC hints for spatial ops).
    StorageLayout = 1,
    /// Automatic tile and row-pipeline region formation.
    AutoFusion = 2,
    /// Extension-registered custom passes.
    Custom = 3,
}
