//! The tile convolution, cubek's one tile contraction over a gathered input for the forward and
//! both backwards. The weight gradient has its own autotune here; the forward's settings race
//! with the other forward kernels.

mod launch;
mod tune;

pub(crate) use launch::{conv_tile, elems, is_depthwise_channels, wgrad_tile, windows};
pub use tune::*;
