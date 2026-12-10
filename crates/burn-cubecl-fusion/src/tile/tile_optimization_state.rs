//! Serializable state for [`TileOptimization`](super::TileOptimization):
//! [`TileOptimizationState`].

use super::TileRegionSpec;
use serde::{Deserialize, Serialize};

/// Serializable state recorded by [`TileOptimization::to_state`](super::TileOptimization).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileOptimizationState {
    /// Unified region specification describing the fused plan.
    pub spec: TileRegionSpec,
    /// Number of operations covered by this region.
    pub op_count: usize,
}
