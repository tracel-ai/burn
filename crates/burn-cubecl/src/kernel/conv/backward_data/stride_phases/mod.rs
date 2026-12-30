//! A strided data gradient split by input coordinate modulo the stride: each phase is a data
//! gradient at stride one, over the filter taps that reach it.

mod phase;
mod tile;

#[cfg(all(test, feature = "cuda"))]
mod tests;

pub(super) use tile::{PhasedTileCandidate, dgrad_tile_phases};
