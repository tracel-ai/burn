use super::staged_key;
use crate::{
    kernel::conv::ConvRaceKey,
    tune::{Arithmetic, CandidatePriority, Predictor, TuneCandidate},
};
use cubecl::tune::Work;
use cubek::convolution::{
    components::ConvolutionOperation,
    kernels::tiled::{
        CubeStagedConvCandidate, CubeStagedConvPrepared, CubeStagedConvSettings,
        CubeStagedConvTuneKey,
    },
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

    /// The race priority of launching the convolutions of `keys` one after the other, last where
    /// this setting declines one of them.
    pub(crate) fn priority_of_launches(&self, keys: &[CubeStagedConvTuneKey]) -> CandidatePriority {
        let estimates = keys.iter().map(|key| self.candidate.estimate(key));
        let (Some(first), Some(estimates)) = (keys.first(), estimates.collect::<Option<Vec<_>>>())
        else {
            return CandidatePriority::LAST;
        };
        let nothing = Work {
            compute_ops: 0,
            bytes: 0,
        };
        let demands = estimates.iter().filter_map(|estimate| estimate.demand);
        let demand = demands.fold(nothing, |total, demand| Work {
            compute_ops: total.compute_ops + demand.compute_ops,
            bytes: total.bytes + demand.bytes,
        });
        self.predictor
            .priority_of_launches(&estimates, demand, self.arithmetic(first))
    }

    /// The arithmetic the convolution `key` states is timed at, its inputs read as it asks.
    fn arithmetic(&self, key: &CubeStagedConvTuneKey) -> Arithmetic {
        let hw = self.predictor.hardware();
        let exact = Arithmetic::contraction(hw, key.lhs, key.rhs, key.sum);
        match key.reading {
            MatmulReading::AsStored => exact,
            MatmulReading::RoundedTf32 => exact.rounded_to_tf32(hw),
        }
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
        self.predictor
            .priority_of(self.candidate.estimate(&staged), self.arithmetic(&staged))
    }

    fn blueprint(&self, key: &ConvRaceKey) -> Option<CubeStagedConvPrepared> {
        self.candidate.prepared(&staged_key(key, self.operation)?)
    }
}
