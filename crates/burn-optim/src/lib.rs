#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

//! Optimizers and learning rate schedulers for Burn.
//!
//! Applications use these through `burn::optim`, `burn::ema`, `burn::lr_scheduler` and
//! `burn::grad_clipping`.
//! An optimizer is built from its config and applied to a module with gradients from a backward pass:
//!
//! ```rust,ignore
//! let mut optimizer = AdamConfig::new().init();
//! let grads = GradientsParams::from_grads(loss.backward(), &model);
//! model = optimizer.step(learning_rate, model, grads);
//! ```
//!
//! - Optimizers: SGD, Adam, AdamW, Adagrad, Adafactor, Adan, LAMB, L-BFGS, Lion, Muon and RMSprop,
//!   with momentum, weight decay and gradient accumulation helpers.
//! - [`lr_scheduler`]: constant, step, exponential, linear, cosine, Noam, and sequential or
//!   composed schedules.
//! - [`ema`]: exponential moving average of module parameters.
//! - [`grad_clipping`]: clipping by value or by norm.
//!
//! # Feature flags
//!
//! - `std` (default): standard library support. Without it the crate is `no_std` with `alloc`.

#[macro_use]
extern crate derive_new;

extern crate alloc;
extern crate self as burn_optim;

/// Device on which an optimizer record is restored.
pub use burn_core::tensor::Device;

/// Optimizer module.
mod optim;
pub use optim::*;

/// Exponential moving average module.
pub mod ema;
pub use ema::*;

/// Gradient clipping module.
pub mod grad_clipping;

/// Learning rate scheduler module.
#[cfg(feature = "std")]
pub mod lr_scheduler;

#[cfg(feature = "std")]
pub mod parallel;

/// Type alias for the learning rate.
///
/// LearningRate also implements [learning rate scheduler](crate::lr_scheduler::LrScheduler) so it
/// can be used for constant learning rate.
pub type LearningRate = f64; // We could potentially change the type.
