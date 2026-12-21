//! The tile convolution, cubek's one tile contraction over a gathered input.

mod candidate;
mod key;
mod launch;

pub(crate) use candidate::TileCandidate;
use launch::{is_depthwise_channels, windows};

pub(crate) use key::staged_key;
pub(crate) use launch::{conv_tile, dgrad_tile, elems, features_support_elements, wgrad_tile};
