//! Compiler-pass fusion pipeline over segment dependency DAGs (`FusionGraph`, `GraphTransformer`,
//! `FusionPipeline`).

mod fusion_graph;
mod fusion_limits;
mod fusion_pipeline;
mod graph_hazard_error;
mod graph_region;
mod graph_transformer;
mod layout_hint;
mod passes;
mod region_id;
mod transform_identity;
mod transform_phase;

pub use fusion_graph::{FusionGraph, LoweredStep};
pub use fusion_limits::FusionLimits;
pub use fusion_pipeline::FusionPipeline;
pub use graph_hazard_error::GraphHazardError;
pub use graph_region::GraphRegion;
pub use graph_transformer::GraphTransformer;
pub use layout_hint::LayoutHint;
pub use region_id::RegionId;
pub use transform_identity::TransformIdentity;
pub use transform_phase::TransformPhase;
