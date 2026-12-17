//! The fused matmul on cubek's tile routines.
//!
//! A routine stores its product through a destination the caller chooses, so the fused one is
//! the unfused routine's own kernel storing into the trace's element-wise block
//! ([`TraceSink`](sink::TraceSink)) instead of a buffer. Which routine runs is the one the
//! backend's matmul autotune elected for the product ([`TileMatmulExecutor::elect`]); the
//! autotune then races it fused against the fallback, the routine storing its product and the
//! block running as its own kernel.

mod executor;
mod operand;
mod runner;
mod sink;

pub use executor::{TileFusedMatmulError, TileMatmulExecutor};
