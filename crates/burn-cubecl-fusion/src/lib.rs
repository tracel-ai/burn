//! Fused CubeCL kernels for `burn-fusion`.
//!
//! This crate is the CubeCL side of kernel fusion. `burn-fusion` decides which queued
//! operations can be grouped; this crate generates and launches the fused kernels for them on
//! any CubeCL runtime. [`engine`] traces a group of operations and compiles it into one
//! kernel, [`optim`] holds the fused optimizations (element-wise chains, matmul, and reductions
//! with their surrounding element-wise work), [`ComposedSink`] and [`TraceSink`] bridge
//! composition sinks into fusion traces, and under the `autotune` feature [`tune::ComposedCandidate`]
//! races fused launches against their unfused fallbacks.
//!
//! It is used by `burn-cubecl` when its `fusion` feature is on (the default). Applications do
//! not use this crate directly.
//!
//! # Feature flags
//!
//! - `std` (default): standard library support.
//! - `autotune` (default): benchmark fused kernel variants at runtime and keep the fastest.
//! - `autotune-checks`: check autotuned variants against each other for correctness.

#[macro_use]
extern crate derive_new;

pub mod optim;

#[cfg(feature = "test-util")]
pub mod inspect;

mod base;
mod elector;

pub mod engine;
#[cfg(feature = "autotune")]
pub mod tune;

pub use base::*;
pub use elector::RoutineElector;
pub use engine::tile::{
    ComposedSink, ComposedSinkError, TraceSink, TraceSinkArg, TraceSinkArgLaunch,
};
#[cfg(feature = "autotune")]
pub use tune::{ComposedCandidate, FusedCandidate, LaunchTarget};
