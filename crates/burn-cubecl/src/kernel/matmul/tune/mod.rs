//! The matmul family's autotunes: **few-rows**, **many-rows**, **block-scaled** and
//! **few-rows-block-scaled**, the races cubek's
//! selection sends a measured product to ([`MatmulAutotune`](cubek::matmul::kernels::select::MatmulAutotune)).
//!
//! Every candidate is a routine of cubek's, at one of its settings. Float and packed products race
//! the same two autotunes, each candidate listed for one kind and declining the other before
//! compiling anything. Under each autotune sits a floor that serves any product: the unit routine
//! on every packed input decoded first, which asks nothing of the device.
//!
//! An autotune's groups run in the order its caller gives them ([`MatmulAutotuneGroups`]), a
//! **cutoff** rather than a tie-break: the tuner measures the highest group whose candidates
//! launch, and stops there. Inside a group a round tries the candidates in the order their cuts
//! suit the key, and the first one close enough to the device's roofline ends it before the ones
//! after it are compiled.
//!
//! A cached winner is an index into one autotune's candidates under its name, so each autotune has
//! its own tuner, named rather than taken from the module path.
//!
//! The block-scaled autotune races only the block-scaled kernel's settings, which all give the
//! same numbers. The few-rows-block-scaled autotune races the few-rows candidates and those
//! settings together, for a decode's product of two inputs the block-scaled kernel reads.

mod base;
mod block_scaled;
mod candidate;
mod few_rows;
mod few_rows_block_scaled;
mod floor;
mod many_rows;
mod packed_candidate;
crate::tune::checks_tests_mod!(race_checks);
mod roofline;
#[cfg(test)]
mod tests;

#[cfg(any(feature = "fusion", test))]
pub use base::fastest_routine;
pub use base::{MatmulAutotuneGroups, MatmulTuneCall, launch_tuned};
pub use roofline::{block_scaled_arithmetic, matmul_ceiling, problem_pricing_element};
