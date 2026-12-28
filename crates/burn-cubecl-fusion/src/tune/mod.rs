//! Autotune bridge for fused optimizations: racing a fused launch against its unfused
//! fallback ([`ComposedCandidate`], [`FusedLauncher`], [`LaunchTarget`]).

mod candidate;
mod input;
mod launcher;

pub use candidate::ComposedCandidate;
pub use launcher::{FusedLauncher, LaunchTarget};
