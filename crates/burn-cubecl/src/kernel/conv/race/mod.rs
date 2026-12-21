//! What the convolution races share: the product a candidate hands back, the identity it is
//! cached under, and the kernels other than the tile routine with their placement from the key.

#[cfg(test)]
mod fixture;
mod kernel;
mod product;

#[cfg(test)]
pub(crate) use fixture::dense_key;
pub(crate) use kernel::{
    ConvKernel, GemmKind, KernelCandidate, gemm_serves, offers_tile, unit_serves,
};
pub(crate) use product::{ConvIdentity, ConvProduct};
