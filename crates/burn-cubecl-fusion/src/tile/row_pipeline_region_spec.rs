//! Tier 2B co-partitioned multi-reduce-broadcast plan: [`RowPipelineRegionSpec`].

use super::{DestinationChainSpec, RowStageSpec};
use serde::{Deserialize, Serialize};

/// Planned Tier 2B co-partitioned row pipeline sharing one `(outer, axis)` iteration space across
/// sequential reductions and broadcast elementwise stages (e.g. Softmax, LayerNorm, RMSNorm).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RowPipelineRegionSpec {
    /// Common reduction axis shared by every stage.
    pub axis: usize,
    /// Sequential reduction + broadcast elementwise stages.
    pub stages: Vec<RowStageSpec>,
    /// Stream indices of elementwise prologue operations preceding stage 0.
    pub prologue_op_indices: Vec<usize>,
    /// Stream indices of final elementwise epilogue operations.
    pub epilogue_op_indices: Vec<usize>,
    /// Output destination chain.
    pub destination: DestinationChainSpec,
}
