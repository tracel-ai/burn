//! Composed output destination specification: [`DestinationChainSpec`].

use super::StatefulSinkSpec;
use serde::{Deserialize, Serialize};

/// Output destination chain attached to a fused tile region: an optional elementwise epilogue
/// followed by an optional Tier 2A stateful consumer (`ReduceDestination` or
/// `EncodedRowDestination`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct DestinationChainSpec {
    /// Whether an elementwise epilogue transform runs before the terminal destination.
    pub has_epilogue: bool,
    /// Optional Tier 2A stateful consumer fused behind the epilogue.
    pub stateful_sink: Option<StatefulSinkSpec>,
}
