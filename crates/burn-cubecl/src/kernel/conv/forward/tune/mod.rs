//! The forward convolution's one autotune race: the tile settings and the other forward kernels
//! compete for a key, every candidate writing into the output the caller allocated once.
//!
//! A candidate refuses from the key where it can and is then placed last. A refusal that needs the
//! real shapes comes back as an error before the candidate allocates anything, and cubecl runs the
//! next candidate on a spare of the call. `conv_direct` serves every convolution, so it is the
//! floor.

mod base;
mod candidate;
mod floor;
mod key;
#[cfg(all(
    test,
    feature = "autotune-checks",
    any(
        feature = "wgpu",
        feature = "metal",
        feature = "cpu",
        feature = "cuda",
        feature = "hip"
    )
))]
mod race_checks;
#[cfg(test)]
mod tests;

pub(crate) use base::{ConvForwardCall, conv_race};
