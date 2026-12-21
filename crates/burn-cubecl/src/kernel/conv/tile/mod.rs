//! The tile convolution, cubek's one tile contraction over a gathered input.

mod candidate;
mod key;
mod launch;

pub(crate) use candidate::TileCandidate;
pub(crate) use key::{conv_key, staged_key};
pub(crate) use launch::{
    conv_tile, elems, features_support_elements, is_depthwise_channels, wgrad_tile, windows,
};
