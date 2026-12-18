//! The candidate the autotunes race a routine as at the settings it lists for a packed input
//! ([`MatmulPackedTuneCandidate`]).

use super::base::{MatmulProduct, MatmulTuneCall, RoutineIdentity, tensors_for_setting};
use super::roofline;
use crate::tune::{Arithmetic, CandidateIdentity, CandidatePriority, Predictor, TuneCandidate};
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulPrepared, MatmulRoutine,
    MatmulRoutineProblem, MatmulRoutineSettings,
};
use cubek::microkernel::matmul::MatmulMicrokernel;
use cubek::std::routine::{EstimatedProblem, Routine};

/// One routine at one of the settings it lists for a packed input, reading the packed inputs as
/// stored.
///
/// Its priority is the estimate of the launch it prepares for the packed problem a key describes,
/// timed at the device's peaks ([`Predictor::priority_of`]); last on a float key, which the
/// routine declines before compiling anything.
#[derive(Debug, Clone)]
pub struct MatmulPackedTuneCandidate<R: Routine> {
    settings: R::Settings,
    candidate: MatmulCandidate,
    predictor: Predictor,
    activation_decoded: bool,
}

impl<R: Routine + Copy> MatmulPackedTuneCandidate<R>
where
    R::Settings: Copy + Into<MatmulRoutineSettings>,
{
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
    /// ([`MatmulCandidate::launch`]).
    pub fn launch<M: MatmulMicrokernel, SM>(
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

    /// [`launch`](Self::launch) with a packed lhs decoded first
    /// ([`MatmulCandidate::launch_activation_decoded`]).
    pub fn launch_activation_decoded<M: MatmulMicrokernel, SM>(
        &self,
        call: MatmulTuneCall,
    ) -> Result<MatmulProduct, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        let tensors = call.tensors(R::ROWS_KIND).map_err(|why| why.to_string())?;
        self.candidate
            .launch_activation_decoded(&tensors, call.dequantizer.as_ref())
            .map_err(|why| why.to_string())?;
        Ok(MatmulProduct {
            client: call.client,
            handle: call.destination,
        })
    }

    /// What a [`launch_activation_decoded`](Self::launch_activation_decoded) candidate is
    /// identified by: its setting, named apart from the same setting reading the lhs as stored,
    /// which a caller may launch again as a routine; this one it may not, since its lhs is decoded
    /// first.
    pub fn activation_decoded_identity(&self) -> RoutineIdentity
    where
        R::Settings: core::fmt::Display,
    {
        CandidateIdentity::Named(format!("{} activation decoded", self.settings))
    }
}

impl<R: Routine + Copy> MatmulPackedTuneCandidate<R>
where
    R::Settings: Copy + Into<MatmulRoutineSettings>,
{
    fn build(
        _routine: R,
        settings: impl IntoIterator<Item = R::Settings>,
        predictor: &Predictor,
        activation_decoded: bool,
    ) -> Vec<Self> {
        let hw = predictor.hardware();
        settings
            .into_iter()
            .map(|settings| Self {
                settings,
                candidate: MatmulCandidate::from_settings(
                    hw.clone(),
                    settings.into(),
                    CandidateGroup::Packed,
                ),
                predictor: predictor.clone(),
                activation_decoded,
            })
            .collect()
    }
}

impl<R: Routine> MatmulPackedTuneCandidate<R> {
    fn arithmetic(&self, problem: &MatmulRoutineProblem) -> Arithmetic {
        let hw = self.predictor.hardware();
        Arithmetic::product(hw, roofline::problem_pricing_element(hw, problem))
    }
}

impl<R> TuneCandidate for MatmulPackedTuneCandidate<R>
where
    R: Routine<Problem = MatmulRoutineProblem>,
    R::Settings: core::fmt::Display,
{
    type Strategy = R::Settings;
    type Key = MatmulKey;
    type Blueprint = MatmulPrepared;

    fn strategy(&self) -> &R::Settings {
        &self.settings
    }

    /// Its estimate on the packed problem the key describes, timed at the device's peaks, on the
    /// largest matrix instruction the device offers the product's contraction element. Last where
    /// the routine declines that problem, which it then does at launch before compiling anything;
    /// first where the key states no packed problem a read takes, nothing about the launch being
    /// known before it runs.
    fn priority(&self, key: &MatmulKey) -> CandidatePriority {
        if !key.is_packed() {
            return CandidatePriority::LAST;
        }
        let Some(problem) = key.to_problem(self.predictor.hardware()) else {
            return CandidatePriority::FIRST;
        };
        let Some(prepared) = self.candidate.prepare(key) else {
            return CandidatePriority::LAST;
        };
        let mut estimate = prepared.estimate(&problem);
        estimate.demand = Some(problem.demand());
        let arithmetic = self.arithmetic(&problem);
        self.predictor.priority_of(Some(estimate), arithmetic)
    }

    fn blueprint(&self, key: &MatmulKey) -> Option<MatmulPrepared> {
        if self.activation_decoded {
            return None;
        }
        self.candidate.prepare(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::Predictor;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek::matmul::kernels::{
        MatmulBatching, OperandKey, OperandKind, PlaneShuffleMatmulRoutine,
    };
    use cubek::std::matmul_dimensions::{K, N};
    use cubek::std::{Hardware, devices};

    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const F32_ELEM: ElemType = ElemType::Float(FloatKind::F32);

    fn fp8_cmma_hw() -> Hardware {
        devices::offering_cmma(
            devices::strix_halo(),
            [
                MmaConfig {
                    a_type: BF16,
                    b_type: BF16,
                    cd_type: F32_ELEM,
                    m: 16,
                    n: 16,
                    k: 16,
                },
                MmaConfig {
                    a_type: E4M3,
                    b_type: E4M3,
                    cd_type: F32_ELEM,
                    m: 16,
                    n: 16,
                    k: 32,
                },
            ],
        )
    }

    fn plane_shuffle_candidate(
        hw: Hardware,
        activation_decoded: bool,
    ) -> MatmulPackedTuneCandidate<PlaneShuffleMatmulRoutine> {
        let predictor = Predictor::described(hw);
        let mut candidates = match activation_decoded {
            true => MatmulPackedTuneCandidate::of_activation_decoded(
                PlaneShuffleMatmulRoutine,
                PlaneShuffleMatmulRoutine::packed_settings(predictor.hardware()),
                &predictor,
            ),
            false => MatmulPackedTuneCandidate::of(
                PlaneShuffleMatmulRoutine,
                PlaneShuffleMatmulRoutine::packed_settings(predictor.hardware()),
                &predictor,
            ),
        };
        candidates.swap_remove(0)
    }

    fn packed_key() -> MatmulKey {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(1))
            .with_levels([
                BlockScale::per_block([16, 1], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);
        MatmulKey::dense(
            ElemType::Float(FloatKind::F16),
            1,
            4096,
            4096,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey {
                kind: OperandKind::Quantized(scheme),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
        )
    }

    fn fp8_packed_key() -> MatmulKey {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(1))
            .with_levels([
                BlockScale::per_block([32, 1], ScaleDtype::UE8M0),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);
        MatmulKey::dense(
            BF16,
            2048,
            34816,
            5120,
            1,
            OperandKey {
                kind: OperandKind::Quantized(QuantScheme::fp8_per_row()),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
            OperandKey {
                kind: OperandKind::Quantized(scheme),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
        )
    }

    #[test]
    fn blueprint_is_some_for_stored_packed_candidate() {
        let candidate = plane_shuffle_candidate(devices::strix_halo(), false);
        assert!(candidate.blueprint(&packed_key()).is_some());
    }

    #[test]
    fn blueprint_is_none_for_activation_decoded_candidate() {
        let candidate = plane_shuffle_candidate(devices::strix_halo(), true);
        assert!(candidate.blueprint(&packed_key()).is_none());
    }

    #[test]
    fn fp8_candidates_share_e4m3_arithmetic_floor_when_cmma_supports_it() {
        let hw = fp8_cmma_hw();
        let stored = plane_shuffle_candidate(hw.clone(), false);
        let decoded = plane_shuffle_candidate(hw.clone(), true);
        let key = fp8_packed_key();
        let problem = key.to_problem(&hw).expect("packed fp8 problem");
        let expected = Arithmetic::product(&hw, E4M3);
        assert_eq!(stored.arithmetic(&problem), expected);
        assert_eq!(decoded.arithmetic(&problem), expected);
    }

    #[test]
    fn priority_returns_last_for_float_key() {
        let candidate = plane_shuffle_candidate(devices::strix_halo(), false);
        let float_key = MatmulKey::dense(
            BF16,
            2048,
            34816,
            5120,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey::float(Some(N), MatmulBatching::Shared),
        );
        assert_eq!(candidate.priority(&float_key), CandidatePriority::LAST);
    }

    #[test]
    fn priority_returns_first_for_unreadable_packed_key() {
        let hw = devices::strix_halo();
        let candidate = plane_shuffle_candidate(hw.clone(), false);
        let unreadable = MatmulKey::dense(
            BF16,
            2048,
            34816,
            5120,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey {
                kind: OperandKind::Quantized(QuantScheme::default().with_value(QuantValue::Q8S)),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
        );
        assert!(unreadable.is_packed());
        assert!(unreadable.to_problem(&hw).is_none());
        assert_eq!(candidate.priority(&unreadable), CandidatePriority::FIRST);
    }

    #[test]
    fn priority_returns_last_when_routine_declines_packed_problem() {
        let hw = devices::wgpu_no_subgroups();
        let candidate = plane_shuffle_candidate(hw.clone(), false);
        let key = packed_key();
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(candidate.priority(&key), CandidatePriority::LAST);
    }

    #[test]
    fn priority_returns_first_for_accepted_packed_problem_without_client() {
        let hw = devices::strix_halo();
        let candidate = plane_shuffle_candidate(hw.clone(), false);
        let key = packed_key();
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(candidate.priority(&key), CandidatePriority::FIRST);
    }
}
