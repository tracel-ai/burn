use super::phase::{PhaseDim, phases, spatial_phase};
use crate::{
    CubeDevice,
    kernel::conv::{ConvRaceKey, TileCandidate, dgrad_tile, spatial_dims, staged_key, windows},
    tensor::CubeTensor,
    tune::{CandidatePriority, Predictor, TuneCandidate},
};
use burn_backend::ops::ConvOptions;
use cubek::convolution::{
    components::{ConvSetupError, ConvolutionOperation},
    kernels::tiled::{CubeStagedConvCandidate, CubeStagedConvTuneKey},
};

/// One setting of the tile routine launched once a phase, named apart from the same setting
/// launched on the whole data gradient.
#[derive(Clone)]
pub(crate) struct PhasedTileCandidate {
    name: String,
    tile: TileCandidate,
}

impl PhasedTileCandidate {
    /// Every setting the device lists.
    pub(crate) fn list(predictor: &Predictor) -> Vec<Self> {
        TileCandidate::list(predictor, ConvolutionOperation::BackwardData)
            .into_iter()
            .map(|tile| Self {
                name: format!("stride_phases_{}", tile.strategy()),
                tile,
            })
            .collect()
    }

    pub(crate) fn tile(&self) -> &TileCandidate {
        &self.tile
    }
}

impl TuneCandidate for PhasedTileCandidate {
    type Strategy = String;
    type Key = ConvRaceKey;
    type Blueprint = ();

    fn strategy(&self) -> &String {
        &self.name
    }

    /// Its phases timed one after the other; last where the key does not split.
    fn priority(&self, key: &ConvRaceKey) -> CandidatePriority {
        match phase_keys(key) {
            Some(keys) => self.tile.priority_of_launches(&keys),
            None => CandidatePriority::LAST,
        }
    }
}

/// The tile path's key of each phase of the data gradient `key` states, or `None` where it does
/// not split.
fn phase_keys(key: &ConvRaceKey) -> Option<Vec<CubeStagedConvTuneKey>> {
    let whole = staged_key(key, ConvolutionOperation::BackwardData)?;
    if !key.is_ungrouped() {
        return None;
    }
    let keys = phases(&whole.spatial)?.into_iter().map(|phase| {
        let spatial = phase.iter().map(|dim| dim.spatial).collect();
        CubeStagedConvTuneKey {
            spatial,
            ..whole.clone()
        }
    });
    Some(keys.collect())
}

/// Writes the data gradient of `out_grad` and `weights` into the channels-last `in_grad`, one
/// launch of `candidate` a phase.
///
/// # Errors
///
/// A data gradient that does not split, before launching anything. A setting that declines one
/// phase does so after launching the ones before it.
///
/// # Assumptions
///
/// What `ConvDataCall` states of its operands and `in_grad`.
pub(crate) fn dgrad_tile_phases<const N: usize>(
    candidate: &CubeStagedConvCandidate,
    out_grad: &CubeTensor,
    weights: &CubeTensor,
    in_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let extents = |tensor: &CubeTensor| tensor.meta.shape()[1..=N].to_vec();
    let whole = spatial_dims(
        &extents(out_grad),
        &extents(weights),
        &extents(in_grad),
        &windows(&options.stride, &options.padding, &options.dilation),
    );
    // A phase starts at any byte of its buffer, which only CUDA is known to bind.
    let binds = matches!(out_grad.device, CubeDevice::Cuda(_));
    let phases = phases(&whole).filter(|_| binds && options.groups == 1);
    for phase in phases.ok_or(ConvSetupError::Unknown)? {
        let view = |tensor, start: fn(&PhaseDim) -> usize| {
            spatial_phase(tensor, phase.iter().map(start).zip(options.stride))
        };
        let filter = view(weights, |dim| dim.weight_start);
        let output = view(in_grad, |dim| dim.input_start);
        let windows: Vec<_> = phase.iter().map(|dim| dim.spatial.window).collect();
        dgrad_tile(candidate, out_grad, &filter, &output, &windows, 1)?;
    }
    Ok(())
}
