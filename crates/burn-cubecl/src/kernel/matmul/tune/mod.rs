//! Matmul execution facade and roofline helpers.

mod base;
mod roofline;

pub use base::{MatmulAutotuneGroups, MatmulTuneCall, launch_tuned};
pub use roofline::matmul_ceiling;
