//! The tile convolution, cubek's one tile contraction over a gathered input.

mod candidate;
mod key;
mod launch;
crate::tune::checks_tests_mod!(tests);

pub(crate) use candidate::TileCandidate;
use key::staged_key;
use launch::{is_depthwise_channels, reading, windows};

pub(crate) use launch::{conv_tile, dgrad_tile, elems, features_support_elements, wgrad_tile};
