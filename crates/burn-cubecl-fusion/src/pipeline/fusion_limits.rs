//! Planning limits passed to [`GraphTransformer`](super::GraphTransformer) passes:
//! [`FusionLimits`].

/// Device-feature-agnostic planning limits exposed to [`GraphTransformer`](super::GraphTransformer)
/// passes, keeping hardware feature flags out of graph planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FusionLimits {
    /// Maximum number of tensor bindings a single fused region may reference.
    pub max_binding_count: u32,
}

impl Default for FusionLimits {
    fn default() -> Self {
        Self {
            max_binding_count: 16,
        }
    }
}
