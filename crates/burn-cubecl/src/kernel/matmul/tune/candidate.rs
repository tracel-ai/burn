//! The candidate the many-rows and few-rows autotunes race a float routine as
//! ([`MatmulTuneCandidate`]).

use super::base::{MatmulTuneCall, tensors_for_setting};
use crate::tune::{CandidatePriority, CheckedOutput, Predictor, TuneCandidate};
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulPrepared, MatmulRoutineSettings,
};
use cubek::std::routine::EstimatedProblem;

/// One candidate of a matmul autotune: a float routine at one of its settings, prepared for the
/// device the autotune is built for.
///
/// Its priority is its routine's estimate timed at the device's peaks, against the product's
/// roofline ([`Predictor::priority_of`]).
#[derive(Debug, Clone)]
pub(super) struct MatmulTuneCandidate {
    settings: MatmulRoutineSettings,
    candidate: MatmulCandidate,
    predictor: Predictor,
}

impl MatmulTuneCandidate {
    /// Every setting in `settings` on `predictor`'s device, in their order.
    pub(super) fn list(
        settings: impl IntoIterator<Item = impl Into<MatmulRoutineSettings>>,
        predictor: &Predictor,
    ) -> Vec<Self> {
        let hw = predictor.hardware();
        settings
            .into_iter()
            .map(|settings| {
                let settings = settings.into();
                Self {
                    settings,
                    candidate: MatmulCandidate::from_settings(
                        hw.clone(),
                        settings,
                        CandidateGroup::Float,
                    ),
                    predictor: predictor.clone(),
                }
            })
            .collect()
    }

    /// `call`'s product by the routine at its setting ([`MatmulCandidate::launch`]).
    pub(super) fn launch(&self, call: MatmulTuneCall) -> Result<CheckedOutput, String> {
        let (call, product) = CheckedOutput::swapped(call);
        let tensors = tensors_for_setting(&call, self.settings.rows_kind(), self.settings)
            .map_err(|why| why.to_string())?;
        self.candidate
            .launch(&tensors)
            .map_err(|why| why.to_string())?;
        Ok(product)
    }
}

impl TuneCandidate for MatmulTuneCandidate {
    type Strategy = MatmulRoutineSettings;
    type Key = MatmulKey;
    type Blueprint = MatmulPrepared;

    fn strategy(&self) -> &MatmulRoutineSettings {
        &self.settings
    }

    /// Its estimate timed at the device's peaks, on the largest matrix instruction the device
    /// offers the product's element where it runs on one; last on a packed key, which a float
    /// routine declines before compiling anything.
    fn priority(&self, key: &MatmulKey) -> CandidatePriority {
        let Some(problem) = key.to_problem(self.predictor.hardware()) else {
            return CandidatePriority::LAST;
        };
        let Some(prepared) = self.candidate.prepare(key) else {
            return CandidatePriority::LAST;
        };
        let mut estimate = prepared.estimate(&problem);
        estimate.demand = Some(problem.demand());
        let arithmetic = super::roofline::float_arithmetic(self.predictor.hardware(), key);
        self.predictor.priority_of(Some(estimate), arithmetic)
    }

    fn blueprint(&self, key: &MatmulKey) -> Option<MatmulPrepared> {
        self.candidate.prepare(key)
    }
}
