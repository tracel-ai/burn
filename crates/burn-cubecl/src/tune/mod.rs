//! How a kernel family races its candidates: the priority band that orders a round, and the
//! autotune a family builds its candidates into ([`Autotune`]), measured against the problem's
//! roofline ([`Roofline`]).
//!
//! Every autotune of cubek's routines is built here, at the level of the backend, so that a race
//! can hold combinations of backend functions; cubek states its routines, their settings and their
//! launches, and measures nothing.

mod base;
mod checked;
#[cfg(feature = "autotune-checks")]
mod checks;
mod group;
mod instruction;
mod kernel;
mod prediction;
mod predictor;
mod priority;
mod priority_resolver;
mod roofline;
#[cfg(all(test, any(feature = "cuda", feature = "wgpu", feature = "metal")))]
mod tests;
mod worker;

pub use base::*;
pub(crate) use checked::CheckedOutput;
#[cfg(feature = "autotune-checks")]
pub(crate) use checks::check_equivalent;
pub use group::*;
pub(crate) use instruction::{MatrixLists, PRODUCT_ACCUMULATOR};
pub use prediction::{Arithmetic, Peaks, Prediction};
pub use predictor::Predictor;
pub use priority::*;
pub use roofline::*;
pub use worker::WorkerLimits;
