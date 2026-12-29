//! The routines the backend's unfused autotunes elected, as a fused operation reads them
//! ([`RoutineElector`]).
//!
//! The autotunes of cubek's routines are the backend's, which depends on this crate, so a fused
//! operation cannot reach their tuners; the backend installs an elector that reads them instead.

mod installed;
mod routine;

pub(crate) use installed::InstalledElector;
pub use routine::RoutineElector;
