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

/// Declares a module of the device tests of the autotune checks, which run only where a runtime
/// and the feature are on.
macro_rules! checks_tests_mod {
    ($vis:vis $name:ident) => {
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
        $vis mod $name;
    };
}
pub(crate) use checks_tests_mod;

checks_tests_mod!(pub(crate) flagged);

pub use base::*;
pub(crate) use checked::{CheckedOutput, HasDestination};
#[cfg(feature = "autotune-checks")]
pub(crate) use checks::check_equivalent;
pub use group::*;
pub(crate) use instruction::{MatrixLists, PRODUCT_ACCUMULATOR};
pub use prediction::{Arithmetic, Peaks, Prediction};
pub use predictor::Predictor;
pub(crate) use predictor::probes_peaks;
pub use priority::*;
pub use roofline::*;
pub use worker::WorkerLimits;
