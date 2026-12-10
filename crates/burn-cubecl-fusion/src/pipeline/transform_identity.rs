//! Pass metadata for [`GraphTransformer`](super::GraphTransformer): [`TransformIdentity`].

use super::TransformPhase;

/// Identity metadata naming a [`GraphTransformer`](super::GraphTransformer) and its
/// [`TransformPhase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransformIdentity {
    /// Stable unique name of the pass.
    pub name: &'static str,
    /// Fixed phase in which the pass executes.
    pub phase: TransformPhase,
}
