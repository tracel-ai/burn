//! The tile convolution, cubek's one tile contraction over a gathered input. The forward launches
//! it as a candidate of its own race; the weight gradient races its settings here.

mod launch;
mod tune;

pub(crate) use launch::{conv_tile, elems, is_depthwise_channels, wgrad_tile, windows};
pub use tune::*;
