mod base;
mod tile;
mod tune;

/// Contains utilities for matmul operation
pub mod utils;

pub use base::*;
pub(crate) use tile::{accepts_rhs as matmul_accepts_rhs, matmul_into};
#[cfg(any(feature = "fusion", test))]
pub use tune::fastest_routine;
pub use tune::{
    MatmulAutotuneGroups, MatmulTuneCall, block_scaled_arithmetic, launch_tuned, matmul_ceiling,
    problem_pricing_element,
};
pub use utils::*;
