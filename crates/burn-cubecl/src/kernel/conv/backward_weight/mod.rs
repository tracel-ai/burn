#[cfg(feature = "autotune")]
mod depthwise;
mod direct;
mod implicit_gemm;

#[cfg(feature = "autotune")]
mod split_implicit;

#[cfg(feature = "autotune")]
mod tune;

#[cfg(feature = "autotune")]
pub(crate) use direct::wgrad_depthwise_folded;
pub(crate) use direct::wgrad_direct;
pub(crate) use implicit_gemm::wgrad_gemm_simple_sync;
#[cfg(feature = "autotune")]
pub(crate) use tune::{ConvWeightCall, conv_weight_race};
