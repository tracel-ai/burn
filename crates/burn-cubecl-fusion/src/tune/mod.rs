//! Autotune bridge for fused optimizations: racing a fused launch against its unfused
//! fallback ([`ComposedCandidate`], [`FusedCandidate`], [`LaunchTarget`]).

mod candidate;
mod input;
mod launcher;

pub use candidate::ComposedCandidate;
pub(crate) use input::{FusionInputGen, TuneInput, TunedTrace};
pub use launcher::{FusedCandidate, LaunchTarget};
