//! Single stage of a Tier 2B co-partitioned row pipeline: [`RowStageSpec`].

use super::TileReduceOp;
use serde::{Deserialize, Serialize};

/// One reduction stage and its post-reduction broadcast elementwise operations inside a
/// [`RowPipelineRegionSpec`](super::RowPipelineRegionSpec).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RowStageSpec {
    /// Stream index of the reduction operation.
    pub reduce_op_index: usize,
    /// Reduction operation executed at this stage.
    pub operation: TileReduceOp,
    /// Stream indices of elementwise broadcast operations consuming this stage's reduced scalar.
    pub broadcast_op_indices: Vec<usize>,
}
