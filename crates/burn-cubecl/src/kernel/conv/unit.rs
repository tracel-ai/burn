//! The f32 convolutions in the units' registers, for devices without a matrix instruction that
//! serves them.

use super::{ConvRaceKey, MOST_LOWERED_TAPS, tile::operands, windows};
use crate::tensor::CubeTensor;
use burn_backend::ops::ConvOptions;
use cubek::{
    convolution::{
        components::ConvSetupError,
        kernels::tiled::{ConvRoutineKind, CubeUnitsConvSettings},
    },
    std::Hardware,
};

impl ConvRaceKey {
    /// Whether the units' registers serve this `f32` convolution on `hw`.
    pub(crate) fn served_by_units(&self, hw: &Hardware) -> bool {
        self.lowers_f32() && self.lowers_to_units(hw)
    }

    /// Whether the units' registers serve a convolution of this shape on `hw`, whatever floats it
    /// reads.
    pub(crate) fn lowers_to_units(&self, hw: &Hardware) -> bool {
        self.is_ungrouped()
            && self.taps() <= MOST_LOWERED_TAPS
            && (1..=3).contains(&self.kernel_size.len())
            && hw.properties.hardware.num_cpu_cores.is_none()
    }
}

/// The name a race knows the units' registers at `settings` by, for the pass `pass` prefixes.
pub(crate) fn units_name(pass: &str, settings: &CubeUnitsConvSettings) -> String {
    format!("{pass}_units_{settings}")
}

/// The forward convolution at `settings`, written into `out`.
///
/// # Assumptions
///
/// What `ConvForwardCall` states of its operands and `out`.
pub(crate) fn conv_units<const N: usize>(
    hw: &Hardware,
    settings: CubeUnitsConvSettings,
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: Option<&CubeTensor>,
    options: &ConvOptions<N>,
    out: &CubeTensor,
) -> Result<(), ConvSetupError> {
    let tensors = operands::forward(input, weight, bias, out, &options_windows(options))?;
    Ok(ConvRoutineKind::CubeUnits(Some(settings)).launch_on(hw, tensors)?)
}

/// The data gradient at `settings`, written into `in_grad`.
///
/// # Assumptions
///
/// What `ConvDataCall` states of its operands and `in_grad`.
pub(crate) fn dgrad_units<const N: usize>(
    hw: &Hardware,
    settings: CubeUnitsConvSettings,
    out_grad: &CubeTensor,
    weights: &CubeTensor,
    in_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let tensors = operands::data_grad(out_grad, weights, in_grad, &options_windows(options))?;
    Ok(ConvRoutineKind::CubeUnits(Some(settings)).launch_on(hw, tensors)?)
}

fn options_windows<const N: usize>(
    options: &ConvOptions<N>,
) -> Vec<cubek::convolution::SpatialWindow> {
    windows(&options.stride, &options.padding, &options.dilation)
}

#[cfg(test)]
mod unit_tests {
    use crate::kernel::conv::dense_key;
    use cubek::std::devices;

    #[test]
    fn a_filter_of_many_taps_is_refused_by_the_units() {
        let hw = devices::h100();
        assert!(dense_key(1, 64, 3).served_by_units(&hw));
        assert!(!dense_key(1, 64, 8).served_by_units(&hw));
    }
}
