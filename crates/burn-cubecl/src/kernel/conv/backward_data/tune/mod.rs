//! The data gradient's one autotune race: the tile settings and the other data gradient kernels
//! compete for a key, every candidate writing into the dense gradient the caller allocated once.
//!
//! A candidate refuses from the key where it can and is then placed last. A refusal that needs the
//! real shapes comes back as an error before the candidate allocates a workspace, and cubecl runs
//! the next candidate on a spare of the call. `dgrad_direct` serves every data gradient, so it is
//! the floor.

mod base;
mod candidate;
mod floor;
mod key;
crate::tune::checks_tests_mod!(race_checks);
#[cfg(test)]
mod tests;

pub(crate) use base::{ConvDataCall, conv_data_race};
