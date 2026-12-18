//! The candidate the autotunes race a routine as at the settings it lists for a packed input
//! ([`MatmulPackedTuneCandidate`]).

use super::base::{MatmulProduct, MatmulTuneCall, RoutineIdentity, tensors_for_setting};
use super::roofline;
use crate::tune::{Arithmetic, CandidateIdentity, CandidatePriority, Predictor, TuneCandidate};
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulPrepared, MatmulRoutine,
    MatmulRoutineProblem, MatmulRoutineSettings, OperandKey,
};
use cubek::microkernel::matmul::MatmulMicrokernel;
use cubek::std::Hardware;
use cubek::std::matmul_dimensions::{K, M, N};
use cubek::std::routine::{EstimatedProblem, Routine};

/// Which matrix instruction family prices a packed candidate's arithmetic in the predictor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackedPricing {
    /// Decoded contraction priced at cooperative/manual matrix instructions.
    Decoded,
    /// Native block-scaled contraction priced at the device's block-scaled matrix instruction.
    BlockScaled,
}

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
    pricing: PackedPricing,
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
        Self::build(routine, settings, predictor, false, PackedPricing::Decoded)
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
        Self::build(routine, settings, predictor, true, PackedPricing::Decoded)
    }

    /// `routine` at each of `settings` on `predictor`'s device for native block-scaled
    /// contractions, pricing its arithmetic at the device's matching block-scaled matrix
    /// instruction.
    pub fn of_block_scaled(
        routine: R,
        settings: impl IntoIterator<Item = R::Settings>,
        predictor: &Predictor,
    ) -> Vec<Self> {
        Self::build(
            routine,
            settings,
            predictor,
            false,
            PackedPricing::BlockScaled,
        )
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
        pricing: PackedPricing,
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
                pricing,
            })
            .collect()
    }
}

impl<R: Routine> MatmulPackedTuneCandidate<R> {
    fn evaluation_key(&self, key: &MatmulKey) -> Option<MatmulKey> {
        if !key.is_packed() {
            return None;
        }
        match self.activation_decoded {
            true => activation_decoded_key(self.predictor.hardware(), key),
            false => Some(key.clone()),
        }
    }

    fn arithmetic(&self, problem: &MatmulRoutineProblem) -> Arithmetic {
        let hw = self.predictor.hardware();
        match self.pricing {
            PackedPricing::Decoded => {
                Arithmetic::product(hw, roofline::problem_pricing_element(hw, problem))
            }
            PackedPricing::BlockScaled => roofline::block_scaled_arithmetic(hw, problem),
        }
    }
}

/// Key seen by an activation-decoded packed candidate after decoding `lhs` to `key.elements.out`:
/// `None` unless both operands are block-packed (the exact precondition of
/// [`MatmulCandidate::launch_activation_decoded`]).
fn activation_decoded_key(hw: &Hardware, key: &MatmulKey) -> Option<MatmulKey> {
    let lhs_blocks = matches!(key.lhs.packing([M, K], hw), Some(Some(_)));
    let rhs_blocks = matches!(key.rhs.packing([K, N], hw), Some(Some(_)));
    if !lhs_blocks || !rhs_blocks {
        return None;
    }
    let mut decoded = key.clone();
    decoded.elements.lhs = key.elements.out;
    decoded.lhs = OperandKey::float(Some(K), key.lhs.batching);
    Some(decoded)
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
    /// largest matrix instruction the device offers the product's contraction element. Activation-
    /// decoded candidates evaluate against the decoded-lhs `float × packed` key and return last on
    /// keys whose operands are not both block-packed. Last where the routine declines that problem,
    /// which it then does at launch before compiling anything; first where a non-activation-decoded
    /// key states no packed problem a read takes, nothing about the launch being known before it
    /// runs.
    fn priority(&self, key: &MatmulKey) -> CandidatePriority {
        let Some(key) = self.evaluation_key(key) else {
            return CandidatePriority::LAST;
        };
        let Some(problem) = key.to_problem(self.predictor.hardware()) else {
            return CandidatePriority::FIRST;
        };
        let Some(prepared) = self.candidate.prepare(&key) else {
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
    use cubecl::throughput::{CmmaDims, ThroughputKey};
    use cubek::matmul::kernels::{
        CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings,
        HypercubeLastArrivalMatmulRoutine, MatmulBatching, OperandKey, OperandKind,
        PlaneShuffleMatmulRoutine,
    };
    use cubek::std::layout::tile_order::{nvfp4_row_scheme, nvfp4_scheme};
    use cubek::std::matmul_dimensions::{K, N};
    use cubek::std::{Hardware, devices};

    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const E2M1X2: ElemType = ElemType::Float(FloatKind::E2M1x2);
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

    fn nvfp4_pair_key() -> MatmulKey {
        MatmulKey::dense(
            BF16,
            2048,
            4096,
            4096,
            1,
            OperandKey {
                kind: OperandKind::Quantized(nvfp4_row_scheme()),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
            OperandKey {
                kind: OperandKind::Quantized(nvfp4_scheme()),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
        )
    }

    fn bf16_cmma() -> MmaConfig {
        MmaConfig {
            a_type: BF16,
            b_type: BF16,
            cd_type: F32_ELEM,
            m: 16,
            n: 16,
            k: 16,
        }
    }

    fn block_scaled_default_candidate(
        hw: Hardware,
    ) -> MatmulPackedTuneCandidate<CubeStagedMatmulRoutine> {
        let predictor = Predictor::described(hw);
        MatmulPackedTuneCandidate::of_block_scaled(
            CubeStagedMatmulRoutine,
            [CubeStagedMatmulRoutineSettings::DEFAULT],
            &predictor,
        )
        .swap_remove(0)
    }

    #[test]
    fn priority_returns_first_for_accepted_packed_problem_without_client() {
        let hw = devices::strix_halo();
        let candidate = plane_shuffle_candidate(hw.clone(), false);
        let key = packed_key();
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(candidate.priority(&key), CandidatePriority::FIRST);
    }

    #[test]
    fn block_scaled_candidate_prices_at_scaled_mma_on_blackwell_nvfp4() {
        let hw = devices::offering_nvfp4(devices::offering_cmma(
            devices::rtx_pro_6000(),
            [bf16_cmma()],
        ));
        let predictor = Predictor::described(hw.clone());
        let decoded = MatmulPackedTuneCandidate::of(
            CubeStagedMatmulRoutine,
            [CubeStagedMatmulRoutineSettings::DEFAULT],
            &predictor,
        )
        .swap_remove(0);
        let scaled = MatmulPackedTuneCandidate::of_block_scaled(
            CubeStagedMatmulRoutine,
            [CubeStagedMatmulRoutineSettings::DEFAULT],
            &predictor,
        )
        .swap_remove(0);
        let problem = nvfp4_pair_key().to_problem(&hw).expect("nvfp4 problem");
        assert_eq!(decoded.arithmetic(&problem), Arithmetic::product(&hw, BF16));
        assert_eq!(
            scaled.arithmetic(&problem),
            Arithmetic {
                vector: ThroughputKey::compute(None, BF16, F32_ELEM),
                matrix: Some(ThroughputKey::compute(
                    Some(CmmaDims { m: 16, n: 8, k: 64 }),
                    E2M1X2,
                    F32_ELEM,
                )),
            }
        );
    }

    #[test]
    fn block_scaled_candidate_falls_back_on_h100_without_scaled_mma() {
        let hw = devices::offering_cmma(devices::h100(), [bf16_cmma()]);
        let candidate = block_scaled_default_candidate(hw.clone());
        let problem = nvfp4_pair_key().to_problem(&hw).expect("nvfp4 problem");
        assert_eq!(
            candidate.arithmetic(&problem),
            Arithmetic::product(&hw, BF16)
        );
    }

    #[test]
    fn block_scaled_candidate_falls_back_to_plain_without_subgroups() {
        let hw = devices::wgpu_no_subgroups();
        let candidate = block_scaled_default_candidate(hw.clone());
        let problem = nvfp4_pair_key().to_problem(&hw).expect("nvfp4 problem");
        let arithmetic = candidate.arithmetic(&problem);
        assert_eq!(arithmetic, Arithmetic::product(&hw, BF16));
        assert_eq!(arithmetic.matrix, None);
    }

    #[test]
    fn block_scaled_candidate_exposes_blueprint_for_deduplication() {
        let hw = devices::offering_nvfp4(devices::rtx_pro_6000());
        let predictor = Predictor::described(hw.clone());
        let candidates = MatmulPackedTuneCandidate::of_block_scaled(
            CubeStagedMatmulRoutine,
            CubeStagedMatmulRoutine::block_scaled_settings(&hw),
            &predictor,
        );
        let key = nvfp4_pair_key();
        assert!(
            candidates
                .iter()
                .any(|candidate| candidate.blueprint(&key).is_some()),
            "at least one block-scaled setting should prepare an NVFP4 blueprint on Blackwell"
        );
    }

    #[test]
    fn block_scaled_hypercube_candidate_prepares_nvfp4_with_workspace() {
        let hw = devices::offering_nvfp4(devices::rtx_pro_6000());
        let predictor = Predictor::described(hw.clone());
        let candidates = MatmulPackedTuneCandidate::of_block_scaled(
            HypercubeLastArrivalMatmulRoutine,
            HypercubeLastArrivalMatmulRoutine::block_scaled_settings(&hw),
            &predictor,
        );
        let mut key = nvfp4_pair_key();
        key.m_count = 16;
        key.n_count = 1024;
        key.has_workspace = true;
        assert!(
            candidates
                .iter()
                .any(|candidate| candidate.blueprint(&key).is_some()),
            "at least one block-scaled hypercube setting should prepare an NVFP4 decode key"
        );
    }

    #[test]
    fn activation_decoded_priority_is_last_when_lhs_is_not_block_packed() {
        let hw = devices::offering_mma(
            devices::rtx_pro_6000(),
            [MmaConfig {
                a_type: BF16,
                b_type: BF16,
                cd_type: F32_ELEM,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let predictor = Predictor::described(hw.clone());
        let shuffle_decoded = MatmulPackedTuneCandidate::of_activation_decoded(
            cubek::matmul::kernels::CubeShuffleMatmulRoutine,
            cubek::matmul::kernels::CubeShuffleMatmulRoutine::packed_settings(&hw),
            &predictor,
        );
        let float_by_packed = packed_key();
        let fp8_by_packed = fp8_packed_key();
        assert!(
            shuffle_decoded
                .iter()
                .all(|c| c.priority(&float_by_packed) == CandidatePriority::LAST),
            "activation-decoded candidates must rank LAST on float x packed"
        );
        assert!(
            shuffle_decoded
                .iter()
                .all(|c| c.priority(&fp8_by_packed) == CandidatePriority::LAST),
            "activation-decoded candidates must rank LAST on scales-along FP8 x packed"
        );
    }

    #[test]
    fn activation_decoded_priority_ranks_shuffles_and_sizes_workspace_on_packed_pair() {
        use cubek::matmul::kernels::{
            CubeShuffleMatmulRoutine, HypercubeShuffleLastArrivalMatmulRoutine,
        };

        let hw = devices::offering_mma(
            devices::rtx_pro_6000(),
            [MmaConfig {
                a_type: BF16,
                b_type: BF16,
                cd_type: F32_ELEM,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let predictor = Predictor::described(hw.clone());
        let mut key = nvfp4_pair_key();
        key.m_count = 16;
        key.n_count = 1024;
        key.has_workspace = true;

        let cube_candidates = MatmulPackedTuneCandidate::of_activation_decoded(
            CubeShuffleMatmulRoutine,
            CubeShuffleMatmulRoutine::packed_settings(&hw),
            &predictor,
        );
        assert!(
            cube_candidates
                .iter()
                .any(|c| c.priority(&key) > CandidatePriority::LAST),
            "CubeShuffle activation-decoded should rank above LAST on nvfp4 x nvfp4 decode"
        );

        let hypercube_candidates = MatmulPackedTuneCandidate::of_activation_decoded(
            HypercubeShuffleLastArrivalMatmulRoutine,
            HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(&hw),
            &predictor,
        );
        assert!(
            hypercube_candidates
                .iter()
                .any(|c| c.priority(&key) > CandidatePriority::LAST),
            "HypercubeShuffleLastArrival activation-decoded should rank above LAST on nvfp4 x nvfp4 decode"
        );

        // Decoded key yields a float x packed problem that sizes a HypercubeShuffleLastArrival
        // workspace, while the raw packed x packed problem declines it.
        let raw_problem = key.to_problem(&hw).expect("raw packed pair problem");
        let decoded_problem = activation_decoded_key(&hw, &key)
            .expect("decoded key for packed pair")
            .to_problem(&hw)
            .expect("decoded float x packed problem");
        let setting = HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(&hw)
            .into_iter()
            .next()
            .expect("packed settings on RTX PRO 6000");
        assert!(
            HypercubeShuffleLastArrivalMatmulRoutine::workspace_bytes(&hw, &raw_problem, &setting)
                .is_none()
        );
        let ws_bytes = HypercubeShuffleLastArrivalMatmulRoutine::workspace_bytes(
            &hw,
            &decoded_problem,
            &setting,
        )
        .expect("decoded problem should size a workspace");
        assert!(ws_bytes.partials_bytes > 0 && ws_bytes.arrivals_bytes > 0);
    }
}
