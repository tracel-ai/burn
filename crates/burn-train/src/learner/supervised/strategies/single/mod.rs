#[cfg(feature = "capture")]
pub(crate) mod capture;
pub(crate) mod epoch;
mod strategy;

pub use strategy::*;
