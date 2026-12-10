//! Stateful Tier 2A downstream consumer specification: [`StatefulSinkSpec`].

use serde::{Deserialize, Serialize};

/// Reduction kind recorded in a serializable [`StatefulSinkSpec`] or [`RowStageSpec`](super::RowStageSpec).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TileReduceOp {
    Sum,
    Mean,
    Prod,
    Max,
    Min,
    MaxAbs,
}

impl TileReduceOp {
    /// Convert to `cubek`'s device [`ReduceOperation`](cubek::reduce::components::ReduceOperation).
    pub fn to_cubek(self) -> cubek::microkernel::reduce::ReduceOperation {
        use cubek::microkernel::reduce::ReduceOperation;
        match self {
            Self::Sum => ReduceOperation::Sum,
            Self::Mean => ReduceOperation::Mean,
            Self::Prod => ReduceOperation::Prod,
            Self::Max => ReduceOperation::Max,
            Self::Min => ReduceOperation::Min,
            Self::MaxAbs => ReduceOperation::MaxAbs,
        }
    }
}

/// Stateful Tier 2A consumer fused onto an anchor's output destination, validated against the
/// anchor's `OwnerContract` at bind time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StatefulSinkSpec {
    /// Owner-local reduction along `axis`.
    Reduce { axis: usize, op: TileReduceOp },
    /// Cube-cooperative block-scaled row encoding along `axis`.
    EncodedRow { axis: usize },
}
