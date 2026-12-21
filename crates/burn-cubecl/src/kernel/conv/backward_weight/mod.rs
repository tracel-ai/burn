#[cfg(feature = "autotune")]
mod depthwise;
mod fallback;
mod implicit_gemm;

#[cfg(feature = "autotune")]
mod split_implicit;

#[cfg(feature = "autotune")]
mod tune;

pub(crate) use fallback::{wgrad_depthwise_folded, wgrad_direct};
pub(crate) use implicit_gemm::wgrad_gemm_simple_sync;
#[cfg(feature = "autotune")]
pub(crate) use tune::{ConvWeightCall, conv_weight_race};
