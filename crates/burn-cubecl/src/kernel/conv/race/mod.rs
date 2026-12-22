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
mod register;

#[cfg(all(feature = "autotune", test))]
pub(crate) use fixture::dense_key;
#[cfg(feature = "autotune")]
pub(crate) use kernel::{ConvKernel, GEMM_KERNELS, GemmKind, KernelCandidate};
#[cfg(feature = "autotune")]
pub(crate) use key::{ConvRaceKey, conv_key, read_width};
#[cfg(feature = "autotune")]
pub(crate) use register::{ConvCandidates, ConvIdentity, ConvTunables, conv_group, race, register};
