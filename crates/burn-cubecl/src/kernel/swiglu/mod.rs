//! The SwiGLU gate, through `cubek::swiglu::Swiglu`.

mod tune;

pub use tune::{SwigluCall, launch_into_tuned, launch_tuned};
