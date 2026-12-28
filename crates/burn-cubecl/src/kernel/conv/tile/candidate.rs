use super::staged_key;
use crate::{
    kernel::conv::ConvRaceKey,
    tune::{Arithmetic, CandidatePriority, Predictor, TuneCandidate},
};
use cubek::convolution::{
    components::ConvolutionOperation,
    kernels::tiled::{CubeStagedConvCandidate, CubeStagedConvPrepared, CubeStagedConvSettings},
};
use cubek::matmul::kernels::MatmulReading;
use std::fmt::Debug;

/// One setting of the tile routine for `operation`, placed in a race by its estimate for the key.
#[derive(Clone)]
pub(crate) struct TileCandidate {
    candidate: CubeStagedConvCandidate,
    predictor: Predictor,
    operation: ConvolutionOperation,
}

impl TileCandidate {
    /// Every setting the device lists, as candidates of `operation`.
    pub(crate) fn list(predictor: &Predictor, operation: ConvolutionOperation) -> Vec<Self> {
        CubeStagedConvCandidate::list(predictor.hardware())
            .into_iter()
            .map(|candidate| Self {
                candidate,
                predictor: predictor.clone(),
                operation,
            })
            .collect()
    }

    pub(crate) fn routine(&self) -> &CubeStagedConvCandidate {
        &self.candidate
    }

    /// The error of this setting declining a launch for `why`.
    pub(crate) fn refusal(&self, why: impl Debug) -> String {
        format!("the tile setting does not serve this problem: {why:?}")
    }
}

impl TuneCandidate for TileCandidate {
    type Strategy = CubeStagedConvSettings;
    type Key = ConvRaceKey;
    type Blueprint = CubeStagedConvPrepared;

    fn strategy(&self) -> &CubeStagedConvSettings {
        self.candidate.settings()
    }

    /// Its estimate timed at the device's peaks; last where the key is one the tile path does not
    /// state or its routine declines.
    fn priority(&self, key: &ConvRaceKey) -> CandidatePriority {
        let Some(staged) = staged_key(key, self.operation) else {
            return CandidatePriority::LAST;
        };
        let hw = self.predictor.hardware();
        let exact = Arithmetic::contraction(hw, staged.lhs, staged.rhs, staged.sum);
        let arithmetic = match staged.reading {
            MatmulReading::AsStored => exact,
            MatmulReading::RoundedTf32 => exact.rounded_to_tf32(hw),
        };
        self.predictor
            .priority_of(self.candidate.estimate(&staged), arithmetic)
    }

    fn blueprint(&self, key: &ConvRaceKey) -> Option<CubeStagedConvPrepared> {
        self.candidate.prepared(&staged_key(key, self.operation)?)
    }
}
