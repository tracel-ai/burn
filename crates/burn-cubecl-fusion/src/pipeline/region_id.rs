//! Fused region identifier inside [`FusionGraph`](super::FusionGraph): [`RegionId`].

/// Identifier of a fused region in [`FusionGraph`](super::FusionGraph).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RegionId {
    /// Index of the region in `FusionGraph::regions()`.
    pub index: usize,
}
