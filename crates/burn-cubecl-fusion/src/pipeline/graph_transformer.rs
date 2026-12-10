//! Single-concern compiler pass over [`FusionGraph`](super::FusionGraph): [`GraphTransformer`].

use super::{FusionGraph, FusionLimits, TransformIdentity};
use crate::tile::TileRegionSpec;

/// A single-concern compiler pass transforming a [`FusionGraph`] during its declared
/// [`TransformPhase`](super::TransformPhase).
///
/// # Assumptions
///
/// - `graph` is valid and `limits` accurately states the device's binding limit.
///
/// # Guarantees
///
/// - `transform` mutates `graph` solely through [`FusionGraph`]'s validated commands and relies
///   only on `graph` and `limits` (reading no hardware features, device names, or vendor
///   constants).
pub trait GraphTransformer: Send + Sync {
    /// Pass name and execution phase.
    fn identity(&self) -> TransformIdentity;

    /// Apply this pass's transformations to `graph` under `limits`.
    fn transform(&self, graph: &mut FusionGraph<TileRegionSpec>, limits: &FusionLimits);
}
