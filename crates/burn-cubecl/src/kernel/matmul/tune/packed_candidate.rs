//! The candidate the autotunes race a routine as at the settings it lists for a packed input
//! ([`MatmulPackedTuneCandidate`]).

use super::base::{MatmulProduct, RoutineIdentity};
use crate::tune::{Arithmetic, CandidateIdentity, CandidatePriority, Predictor, TuneCandidate};
use cubek::matmul::kernels::plan::MatmulCall;
use cubek::matmul::kernels::{
    MatmulBlueprint, MatmulPackedCandidate, MatmulRoutine, MatmulRoutinePrepared,
    MatmulRoutineProblem, MatmulTuneKey,
};
use cubek::microkernel::matmul::MatmulMicrokernel;
use cubek::std::routine::Routine;

/// One routine at one of the settings it lists for a packed input, reading the packed inputs as
/// stored.
///
/// Its priority is the estimate of the launch it prepares for the packed problem a key describes
/// ([`MatmulPackedCandidate::estimate`]), timed at the device's peaks
/// ([`Predictor::priority_of`]); last on a float key, which the routine declines before compiling
/// anything.
#[derive(Debug, Clone)]
pub struct MatmulPackedTuneCandidate<R: Routine> {
    candidate: MatmulPackedCandidate<R>,
    predictor: Predictor,
    activation_decoded: bool,
}

impl<R: Routine + Copy> MatmulPackedTuneCandidate<R> {
    /// `routine` at each of `settings` on `predictor`'s device, in their order.
    pub fn of(
        routine: R,
        settings: impl IntoIterator<Item = R::Settings>,
        predictor: &Predictor,
    ) -> Vec<Self> {
        Self::build(routine, settings, predictor, false)
    }

    /// `routine` at each of `settings` on `predictor`'s device for
    /// [`launch_activation_decoded`](Self::launch_activation_decoded), where the lhs is decoded
    /// to float before launch so blueprint deduplication must not compare `packed × packed`
    /// blueprints.
    pub fn of_activation_decoded(
        routine: R,
        settings: impl IntoIterator<Item = R::Settings>,
        predictor: &Predictor,
    ) -> Vec<Self> {
        Self::build(routine, settings, predictor, true)
    }

    /// `call`'s product by the routine at its setting, the packed inputs read as stored
    /// ([`MatmulPackedCandidate::launch`]).
    pub fn launch<M: MatmulMicrokernel, SM>(
        &self,
        call: MatmulCall,
    ) -> Result<MatmulProduct, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        let client = call.client.clone();
        self.candidate
            .launch(call)
            .map(|handle| MatmulProduct { client, handle })
    }

    /// [`launch`](Self::launch) with a packed lhs decoded first
    /// ([`MatmulPackedCandidate::launch_activation_decoded`]).
    pub fn launch_activation_decoded<M: MatmulMicrokernel, SM>(
        &self,
        call: MatmulCall,
    ) -> Result<MatmulProduct, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        let client = call.client.clone();
        self.candidate
            .launch_activation_decoded(call)
            .map(|handle| MatmulProduct { client, handle })
    }

    /// What a [`launch_activation_decoded`](Self::launch_activation_decoded) candidate is
    /// identified by: its setting, named apart from the same setting reading the lhs as stored,
    /// which a caller may launch again as a routine; this one it may not, since its lhs is decoded
    /// first.
    pub fn activation_decoded_identity(&self) -> RoutineIdentity
    where
        R::Settings: core::fmt::Display,
    {
        CandidateIdentity::Named(format!("{} activation decoded", self.candidate.settings()))
    }
}

impl<R: Routine + Copy> MatmulPackedTuneCandidate<R> {
    fn build(
        routine: R,
        settings: impl IntoIterator<Item = R::Settings>,
        predictor: &Predictor,
        activation_decoded: bool,
    ) -> Vec<Self> {
        MatmulPackedCandidate::of(routine, settings, predictor.hardware())
            .into_iter()
            .map(|candidate| Self {
                candidate,
                predictor: predictor.clone(),
                activation_decoded,
            })
            .collect()
    }
}

impl<R, M: MatmulMicrokernel, SM: PartialEq> TuneCandidate for MatmulPackedTuneCandidate<R>
where
    R: Routine<Problem = MatmulRoutineProblem, Microkernel = M, Blueprint = MatmulBlueprint<M, SM>>,
    R::Settings: core::fmt::Display,
{
    type Strategy = R::Settings;
    type Key = MatmulTuneKey;
    type Blueprint = MatmulRoutinePrepared<M, SM>;

    fn strategy(&self) -> &R::Settings {
        self.candidate.settings()
    }

    /// Its estimate on the packed problem the key describes, timed at the device's peaks, on the
    /// largest matrix instruction the device offers the product's element. Last where the
    /// routine declines that problem, which it then does at launch before compiling anything;
    /// first where the key states no packed problem a read takes, nothing about the launch being
    /// known before it runs.
    fn priority(&self, key: &MatmulTuneKey) -> CandidatePriority {
        if !key.is_packed() {
            return CandidatePriority::LAST;
        }
        if key.packed_problem(self.predictor.hardware()).is_none() {
            return CandidatePriority::FIRST;
        }
        let Some(estimate) = self.candidate.estimate(key) else {
            return CandidatePriority::LAST;
        };
        let arithmetic = Arithmetic::product(self.predictor.hardware(), key.shape().elem);
        self.predictor.priority_of(Some(estimate), arithmetic)
    }

    fn blueprint(&self, key: &MatmulTuneKey) -> Option<MatmulRoutinePrepared<M, SM>> {
        if self.activation_decoded {
            return None;
        }
        self.candidate.prepared(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::Predictor;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek::matmul::kernels::{
        MatmulBatching, OperandKey, OperandLayout, PlaneShuffleMatmulRoutine,
    };
    use cubek::std::devices;
    use cubek::std::matmul_dimensions::K;

    fn packed_key() -> MatmulTuneKey {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(1))
            .with_levels([
                BlockScale::per_block([16, 1], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);
        MatmulTuneKey::new(
            ElemType::Float(FloatKind::F16),
            4096,
            4096,
            1,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey {
                kind: cubek::matmul::kernels::select::problem::OperandKind::Quantized(scheme),
                layout: OperandLayout::Along(K),
                batching: MatmulBatching::Shared,
                roles: Default::default(),
            },
        )
    }

    #[test]
    fn blueprint_is_some_for_stored_packed_candidate() {
        let predictor = Predictor::described(devices::strix_halo());
        let candidate = MatmulPackedTuneCandidate::of(
            PlaneShuffleMatmulRoutine,
            PlaneShuffleMatmulRoutine::packed_settings(),
            &predictor,
        )
        .swap_remove(0);
        assert!(candidate.blueprint(&packed_key()).is_some());
    }

    #[test]
    fn blueprint_is_none_for_activation_decoded_candidate() {
        let predictor = Predictor::described(devices::strix_halo());
        let candidate = MatmulPackedTuneCandidate::of_activation_decoded(
            PlaneShuffleMatmulRoutine,
            PlaneShuffleMatmulRoutine::packed_settings(),
            &predictor,
        )
        .swap_remove(0);
        assert!(candidate.blueprint(&packed_key()).is_none());
    }
}
