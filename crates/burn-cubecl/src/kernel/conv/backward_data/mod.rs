mod direct;

#[cfg(feature = "autotune")]
mod stride_phases;

#[cfg(feature = "autotune")]
mod tune;

pub(crate) use direct::dgrad_direct;
#[cfg(feature = "autotune")]
pub(crate) use tune::{ConvDataCall, conv_data_race};
