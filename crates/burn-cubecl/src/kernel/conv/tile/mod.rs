//! The tile convolution, cubek's one tile contraction over a gathered input.

mod candidate;
mod key;
mod launch;
crate::tune::checks_tests_mod!(tests);

pub(crate) use candidate::TileCandidate;
use launch::{is_depthwise_channels, reading};

pub(crate) use key::{spatial_dims, staged_key};

pub(crate) use launch::{
    conv_tile, dgrad_tile, elems, features_support_elements, wgrad_tile, windows,
};
