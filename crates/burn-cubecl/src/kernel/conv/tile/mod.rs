//! The tile convolution, cubek's one tile contraction over a gathered input for the forward and
//! both backwards, and its autotune.

mod launch;
mod tune;

pub(crate) use launch::{conv_tile, dgrad_tile, wgrad_tile};
pub use tune::*;
