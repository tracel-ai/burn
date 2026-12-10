//! Unified tile fusion plans and execution facade (`TileOptimization`).

mod anchored_tile_spec;
mod destination_chain_spec;
mod row_pipeline_region_spec;
mod row_stage_spec;
mod stateful_sink_spec;
mod tile_anchor;
mod tile_fusion_decline;
mod tile_optimization;
mod tile_optimization_state;
mod tile_region_spec;

pub use anchored_tile_spec::AnchoredTileSpec;
pub use destination_chain_spec::DestinationChainSpec;
pub use row_pipeline_region_spec::RowPipelineRegionSpec;
pub use row_stage_spec::RowStageSpec;
pub use stateful_sink_spec::{StatefulSinkSpec, TileReduceOp};
pub use tile_anchor::TileAnchor;
pub use tile_fusion_decline::TileFusionDecline;
pub use tile_optimization::{TILE_OPTIMIZATION_NAME, TileOptimization};
pub use tile_optimization_state::TileOptimizationState;
pub use tile_region_spec::TileRegionSpec;
