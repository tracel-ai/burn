use crate::{
    kernel::conv::{spatial_dims, windows},
    tensor::CubeTensor,
};
use burn_backend::ops::ConvOptions;
use burn_std::Metadata;
use cubek::convolution::{SpatialWindow, kernels::tiled::SpatialDim};

/// The most phases a split launches.
pub const MOST_PHASE_COUNT: usize = 16;

/// One phase along one spatial dim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PhaseDim {
    /// The first input position of the phase, the others following at the stride.
    pub input_start: usize,
    /// The first filter tap that reaches the phase, the others following at the stride.
    pub weight_start: usize,
    /// The data gradient at stride one that writes the phase.
    pub spatial: SpatialDim,
}

impl PhaseDim {
    /// The phase of `whole` that starts at `input_start`.
    ///
    /// # Assumptions
    ///
    /// `whole` is undilated and has a position at `input_start` and a tap for every phase.
    fn of(whole: &SpatialDim, input_start: usize) -> Self {
        let stride = whole.window.stride;
        let shifted = input_start + whole.window.padding_start;
        let (weight_start, padding) = (shifted % stride, shifted / stride);
        let tap_count = (whole.tap_count - weight_start).div_ceil(stride);
        let out_cells = (whole.out_cells - input_start).div_ceil(stride);
        let padded = whole.gathered_cells + tap_count - 1;
        Self {
            input_start,
            weight_start,
            spatial: SpatialDim {
                gathered_cells: whole.gathered_cells,
                tap_count,
                out_cells,
                window: SpatialWindow {
                    stride: 1,
                    padding_start: padding,
                    dilation: 1,
                    padding_end: padded as isize - (out_cells + padding) as isize,
                },
            },
        }
    }
}

/// The phases of the data gradient over `whole`, one entry a spatial dim, or `None` where it does
/// not split: at stride one, dilated, into too many, or with a phase no tap reaches.
pub(super) fn phases(whole: &[SpatialDim]) -> Option<Vec<Vec<PhaseDim>>> {
    let count = whole
        .iter()
        .try_fold(1usize, |count, dim| count.checked_mul(dim.window.stride))?;
    let undilated = whole.iter().all(|dim| dim.window.dilation == 1);
    let reached = whole.iter().all(|dim| dim.window.stride <= dim.tap_count);
    if !(2..=MOST_PHASE_COUNT).contains(&count) || !undilated || !reached {
        return None;
    }
    let mut phases = vec![Vec::new()];
    for dim in whole {
        let starts = 0..dim.window.stride.min(dim.out_cells);
        phases = phases
            .iter()
            .flat_map(|outer: &Vec<PhaseDim>| {
                starts.clone().map(|start| {
                    let mut phase = outer.clone();
                    phase.push(PhaseDim::of(dim, start));
                    phase
                })
            })
            .collect();
    }
    Some(phases)
}

/// Each spatial dim of the whole data gradient.
///
/// # Assumptions
///
/// The operands are channels-last, of rank `N + 2`.
pub(super) fn whole_dims<const N: usize>(
    out_grad: &CubeTensor,
    weights: &CubeTensor,
    in_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> Vec<SpatialDim> {
    let extents = |tensor: &CubeTensor| tensor.meta.shape()[1..=N].to_vec();
    spatial_dims(
        &extents(out_grad),
        &extents(weights),
        &extents(in_grad),
        &windows(&options.stride, &options.padding, &options.dilation),
    )
}

/// The filter taps `phase` reads and the input positions it writes.
///
/// # Assumptions
///
/// `phase` is one of the phases of these operands at `stride`, and both are stored in rows.
pub(super) fn phase_views<const N: usize>(
    weights: &CubeTensor,
    in_grad: &CubeTensor,
    phase: &[PhaseDim],
    stride: [usize; N],
) -> (CubeTensor, CubeTensor) {
    let view = |tensor, start: fn(&PhaseDim) -> usize| {
        spatial_phase(tensor, phase.iter().map(start).zip(stride))
    };
    (
        view(weights, |dim| dim.weight_start),
        view(in_grad, |dim| dim.input_start),
    )
}

/// A view of the channels-last `tensor` holding, of each spatial dim, the positions from its
/// `start` on at its `stride`.
///
/// # Assumptions
///
/// `tensor` is stored in rows, has one spatial dim a step, and each start is inside its extent.
fn spatial_phase(tensor: &CubeTensor, steps: impl Iterator<Item = (usize, usize)>) -> CubeTensor {
    let mut shape = tensor.meta.shape().to_vec();
    let mut strides = tensor.meta.strides().to_vec();
    let mut offset = 0;
    for (axis, (start, stride)) in steps.enumerate() {
        offset += start * strides[axis + 1];
        shape[axis + 1] = (shape[axis + 1] - start).div_ceil(stride);
        strides[axis + 1] *= stride;
    }
    CubeTensor::new(
        tensor.client.clone(),
        tensor
            .handle
            .clone()
            .offset_start((offset * tensor.dtype.size()) as u64),
        Metadata::new(shape, strides),
        tensor.device.clone(),
        tensor.dtype,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A data gradient of `taps` taps at `stride`, padded alike by `padding`, into `input` cells.
    fn whole(input: usize, taps: usize, stride: usize, padding: usize) -> SpatialDim {
        SpatialDim {
            gathered_cells: (input + 2 * padding - taps) / stride + 1,
            tap_count: taps,
            out_cells: input,
            window: SpatialWindow {
                stride,
                padding_start: padding,
                dilation: 1,
                padding_end: padding as isize,
            },
        }
    }

    fn end_paddings(whole: SpatialDim) -> Vec<isize> {
        let phases = phases(&[whole]).expect("the data gradient splits");
        phases
            .iter()
            .map(|phase| phase[0].spatial.window.padding_end)
            .collect()
    }

    #[test]
    fn a_phase_pads_its_end_apart_from_its_beginning() {
        assert_eq!(end_paddings(whole(56, 4, 2, 1)), [1, 0]);
        assert_eq!(end_paddings(whole(56, 7, 2, 3)), [1, 1]);
    }

    #[test]
    fn a_phase_whose_last_position_no_window_reads_pads_less_than_none() {
        assert_eq!(end_paddings(whole(56, 3, 2, 0)), [0, -1]);
    }

    #[test]
    fn the_phases_share_the_input_and_the_taps_between_them() {
        let phases = phases(&[whole(13, 4, 3, 1), whole(11, 3, 2, 1)]).unwrap();
        assert_eq!(phases.len(), 6);
        let cells = |phase: &Vec<PhaseDim>| -> usize {
            phase.iter().map(|dim| dim.spatial.out_cells).product()
        };
        let taps = |phase: &Vec<PhaseDim>| -> usize {
            phase.iter().map(|dim| dim.spatial.tap_count).product()
        };
        assert_eq!(phases.iter().map(cells).sum::<usize>(), 13 * 11);
        assert_eq!(phases.iter().map(taps).sum::<usize>(), 4 * 3);
    }

    #[test]
    fn a_data_gradient_with_a_phase_no_tap_reaches_does_not_split() {
        assert!(phases(&[whole(8, 1, 2, 0)]).is_none());
    }

    #[test]
    fn a_data_gradient_at_stride_one_has_no_phases() {
        assert!(phases(&[whole(8, 3, 1, 1)]).is_none());
    }

    #[test]
    fn a_dilated_data_gradient_does_not_split() {
        let mut dilated = whole(8, 3, 2, 1);
        dilated.window.dilation = 2;
        assert!(phases(&[dilated]).is_none());
    }

    #[test]
    fn a_data_gradient_of_too_many_phases_does_not_split() {
        assert!(phases(&[whole(40, 20, 17, 0)]).is_none());
    }
}
