//! A strided data gradient split by input coordinate modulo the stride: each phase is a data
//! gradient at stride one, over the filter taps that reach it.

mod gemm;
mod phase;
mod tile;

#[cfg(all(test, feature = "cuda"))]
mod tests;

pub(super) use gemm::dgrad_stride_phases;
pub(super) use phase::MOST_PHASE_COUNT;
pub(super) use tile::{PhasedTileCandidate, dgrad_tile_phases};
