//! The tile convolution, cubek's one tile contraction over a gathered input for the forward and
//! both backwards. Its settings are candidates of the forward and weight gradient races.

mod candidate;
mod key;
mod launch;

pub(crate) use candidate::TileCandidate;
pub(crate) use key::{conv_key, staged_key};
pub(crate) use launch::{conv_tile, elems, is_depthwise_channels, wgrad_tile, windows};
