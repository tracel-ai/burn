//! What the convolution races share: the key, the product a candidate hands back, the identity it
//! is cached under, the kernels other than the tile routine with their placement from the key, and
//! how a race registers its candidates and runs.

#[cfg(all(feature = "autotune", test))]
mod fixture;
#[cfg(feature = "autotune")]
mod kernel;
#[cfg(feature = "autotune")]
mod key;
#[cfg(feature = "autotune")]
mod product;
mod refusal;
#[cfg(feature = "autotune")]
mod register;

#[cfg(all(feature = "autotune", test))]
pub(crate) use fixture::dense_key;
#[cfg(feature = "autotune")]
pub(crate) use kernel::{ConvKernel, GemmKind, KernelCandidate};
#[cfg(feature = "autotune")]
pub(crate) use key::{ConvRaceKey, conv_key, read_width};
#[cfg(feature = "autotune")]
pub(crate) use product::{ConvIdentity, ConvProduct};
pub(crate) use refusal::cause;
#[cfg(feature = "autotune")]
pub(crate) use refusal::tile_refusal;
#[cfg(feature = "autotune")]
pub(crate) use register::{ConvCandidates, ConvTunables, race, register};
