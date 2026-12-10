//! Tier 1 + Tier 2A anchored tile fusion plan: [`AnchoredTileSpec`].

use super::{DestinationChainSpec, TileAnchor};
use serde::{Deserialize, Serialize};

/// Planned Tier 1 + Tier 2A region centered on a single tile anchor, with optional elementwise
/// prologues, epilogue, and stateful destination.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AnchoredTileSpec {
    /// Anchor operation family driving the iteration space.
    pub anchor: TileAnchor,
    /// Stream index of the anchor operation inside the segment.
    pub anchor_op_index: usize,
    /// Stream indices of elementwise prologue operations feeding the anchor.
    pub prologue_op_indices: Vec<usize>,
    /// Stream indices of elementwise epilogue operations consuming the anchor.
    pub epilogue_op_indices: Vec<usize>,
    /// Destination chain applied to each finished anchor tile.
    pub destination: DestinationChainSpec,
}
