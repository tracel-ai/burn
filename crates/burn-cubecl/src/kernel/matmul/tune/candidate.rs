//! The candidate the many-rows and few-rows autotunes race a float routine as
//! ([`MatmulTuneCandidate`]).

use super::base::{MatmulProduct, MatmulTuneCall, tensors_for_setting};
use crate::tune::{Arithmetic, CandidatePriority, Predictor, TuneCandidate};
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulPrepared, MatmulRoutine,
    MatmulRoutineProblem, MatmulRoutineSettings,
};
use cubek::microkernel::matmul::MatmulMicrokernel;
use cubek::std::routine::{EstimatedProblem, Routine};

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
}

impl<R: Routine + Copy> MatmulTuneCandidate<R>
where
    R::Settings: Copy + Into<MatmulRoutineSettings>,
{
    /// Every setting `routine` lists on `predictor`'s device, its default first.
    pub(super) fn list(_routine: R, predictor: &Predictor) -> Vec<Self> {
        let hw = predictor.hardware();
        R::settings(hw)
            .into_iter()
            .map(|settings| Self {
                settings,
                candidate: MatmulCandidate::from_settings(
                    hw.clone(),
                    settings.into(),
                    CandidateGroup::Float,
                ),
                predictor: predictor.clone(),
            })
            .collect()
    }

    /// `call`'s product by the routine at its setting ([`MatmulCandidate::launch`]).
    pub(super) fn launch<M: MatmulMicrokernel, SM>(
        &self,
        call: MatmulTuneCall,
    ) -> Result<MatmulProduct, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        let tensors = tensors_for_setting(&call, R::ROWS_KIND, self.settings.into())
            .map_err(|why| why.to_string())?;
        self.candidate
            .launch(&tensors)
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
        let arithmetic = Arithmetic::product(self.predictor.hardware(), key.elements.out);
        self.predictor.priority_of(Some(estimate), arithmetic)
    }

    fn blueprint(&self, key: &MatmulKey) -> Option<MatmulPrepared> {
        self.candidate.prepare(key)
    }
}
