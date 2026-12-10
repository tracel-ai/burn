//! Hazard-free fused region inside [`FusionGraph`](super::FusionGraph): [`GraphRegion`].

use super::RegionId;

/// A validated, hazard-free set of operation indices paired with its backend payload `P`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphRegion<P> {
    /// Region identifier inside its owning [`FusionGraph`](super::FusionGraph).
    pub id: RegionId,
    /// Sorted stream operation indices contracted into this region.
    pub node_indices: Vec<usize>,
    /// Backend-specific payload attached by the pass that formed this region.
    pub payload: P,
}
