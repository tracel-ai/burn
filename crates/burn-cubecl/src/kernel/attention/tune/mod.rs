//! Attention's autotunes: the forward pass's routines raced per problem, at one query position or
//! many ([`AttentionAutotune`], [`AttentionAutotuneGroups`]), and the backward pass's strategies.

mod backward;
mod forward;
#[cfg(all(test, any(feature = "cuda", feature = "wgpu", feature = "metal")))]
mod packed_tests;

pub(crate) use backward::*;
pub use forward::{AttentionAutotune, AttentionAutotuneGroups};
