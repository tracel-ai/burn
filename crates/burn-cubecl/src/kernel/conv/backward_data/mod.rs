mod fallback;
mod implicit_gemm;

#[cfg(feature = "autotune")]
mod stride_phases;

#[cfg(feature = "autotune")]
mod tune;

pub(crate) use fallback::dgrad_direct;
pub(crate) use implicit_gemm::dgrad_gemm_simple_sync;
#[cfg(feature = "autotune")]
pub(crate) use tune::{ConvDataCall, conv_data_race};
