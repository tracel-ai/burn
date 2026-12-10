//! Typed hazard errors for [`FusionGraph::fuse_region`](super::FusionGraph::fuse_region):
//! [`GraphHazardError`].

/// Why a candidate region contraction in [`FusionGraph`](super::FusionGraph) was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphHazardError {
    /// Contracting the requested nodes would introduce a dependency cycle in the quotient DAG.
    Cycle,
    /// Contracting the requested nodes would violate a `ReadWrite` tensor lifetime (e.g., reading
    /// a tensor after another node freed/overwrote it).
    LifetimeViolation,
    /// One of the requested nodes was listed twice or already belongs to another fused region.
    DuplicateNode,
    /// One of the requested node indices is outside `0..operations.len()` or the set is empty.
    NodeOutOfBounds,
}
