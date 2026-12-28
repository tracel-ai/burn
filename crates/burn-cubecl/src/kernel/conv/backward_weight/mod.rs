#[cfg(feature = "autotune")]
mod depthwise;
mod direct;

#[cfg(feature = "autotune")]
mod split_implicit;

#[cfg(feature = "autotune")]
mod tune;

#[cfg(feature = "autotune")]
pub(crate) use direct::wgrad_depthwise_folded;
pub(crate) use direct::wgrad_direct;
#[cfg(feature = "autotune")]
pub(crate) use tune::{ConvWeightCall, conv_weight_race};
