//! Unified region payload produced by [`GraphTransformer`](crate::pipeline::GraphTransformer)
//! passes: [`TileRegionSpec`].

use super::{AnchoredTileSpec, RowPipelineRegionSpec};
use serde::{Deserialize, Serialize};

/// Unified region specification lowered into [`TileOptimization`](super::TileOptimization).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TileRegionSpec {
    /// Pure elementwise region.
    Elemwise { op_indices: Vec<usize> },
    /// Tier 1 / Tier 2A anchored tile region.
    Anchored(AnchoredTileSpec),
    /// Tier 2B co-partitioned multi-stage row pipeline.
    RowPipeline(RowPipelineRegionSpec),
    /// Extension-defined custom region payload identified by name.
    Custom {
        name: String,
        op_indices: Vec<usize>,
    },
}

impl TileRegionSpec {
    /// Total number of stream operations covered by this region specification.
    pub fn op_count(&self) -> usize {
        match self {
            Self::Elemwise { op_indices } | Self::Custom { op_indices, .. } => op_indices.len(),
            Self::Anchored(spec) => {
                1 + spec.prologue_op_indices.len()
                    + spec.epilogue_op_indices.len()
                    + usize::from(spec.destination.stateful_sink.is_some())
            }
            Self::RowPipeline(spec) => {
                spec.prologue_op_indices.len()
                    + spec.epilogue_op_indices.len()
                    + spec
                        .stages
                        .iter()
                        .map(|s| 1 + s.broadcast_op_indices.len())
                        .sum::<usize>()
            }
        }
    }
}
