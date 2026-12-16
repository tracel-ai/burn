//! The candidate the many-rows and few-rows autotunes race a float routine as
//! ([`MatmulTuneCandidate`]).

use super::base::{MatmulProduct, MatmulTuneCall, tensors_for_setting};
use crate::tune::{CandidatePriority, Predictor, TuneCandidate};
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulPrepared, MatmulReading, MatmulRoutine,
    MatmulRoutineProblem, MatmulRoutineSettings,
};
use cubek::microkernel::matmul::MatmulMicrokernel;
use cubek::std::routine::{EstimatedProblem, PreparedLaunches, Routine};
use std::sync::Arc;

/// One candidate of a matmul autotune: a float routine at one of its settings, prepared for the
/// device the autotune is built for.
///
/// Its priority is its routine's estimate timed at the device's peaks, against the product's
/// roofline ([`Predictor::priority_of`]).
#[derive(Debug, Clone)]
pub(super) struct MatmulTuneCandidate<R: Routine> {
    settings: R::Settings,
    candidate: MatmulCandidate,
    predictor: Predictor,
    prepared: Arc<PreparedLaunches<R>>,
}

impl<R: Routine + Copy> MatmulTuneCandidate<R>
where
    R::Settings: Copy + Into<MatmulRoutineSettings>,
{
    /// Every setting `routine` lists on `predictor`'s device, its default first.
    pub(super) fn list(_routine: R, predictor: &Predictor) -> Vec<Self> {
        Self::from_settings(R::settings(predictor.hardware()), predictor)
    }

    pub(super) fn from_settings(settings: Vec<R::Settings>, predictor: &Predictor) -> Vec<Self> {
        let hw = predictor.hardware();
        settings
            .into_iter()
            .map(|settings| Self {
                settings,
                candidate: MatmulCandidate::from_settings(
                    hw.clone(),
                    settings.into(),
                    CandidateGroup::Float,
                ),
                predictor: predictor.clone(),
                prepared: Arc::default(),
            })
            .collect()
    }

    /// Launch this setting into the call's destination.
    pub(super) fn launch<M: MatmulMicrokernel, SM>(
        &self,
        call: MatmulTuneCall,
    ) -> Result<MatmulProduct, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        let tensors = tensors_for_setting(&call, R::ROWS_KIND, self.settings.into())
            .map_err(|why| why.to_string())?;
        if tensors.reading() == MatmulReading::RoundedTf32 {
            // Only plain F32 inputs can request rounding. A tune key buckets shapes, so
            // reuse the plan by exact problem and bind the current buffers each time.
            let (blueprint, grid) = self
                .prepared
                .prepare(&call.hw, &tensors.problem(), &self.settings)
                .map_err(|why| why.to_string())?;
            R::dispatch_into_buffer(&tensors, blueprint, grid)
        } else {
            self.candidate.launch(&tensors)
        }
        .map_err(|why| why.to_string())?;
        Ok(MatmulProduct {
            client: call.client,
            handle: call.destination,
        })
    }
}

impl<R> TuneCandidate for MatmulTuneCandidate<R>
where
    R: Routine<Problem = MatmulRoutineProblem>,
{
    type Strategy = R::Settings;
    type Key = MatmulKey;
    type Blueprint = MatmulPrepared;

    fn strategy(&self) -> &R::Settings {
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
