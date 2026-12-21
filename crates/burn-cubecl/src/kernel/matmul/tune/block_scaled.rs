use super::base::{
    CandidateList, MatmulAutotuneGroups, MatmulTunables, RoutineIdentity, candidate_list,
};
use super::packed_candidate::MatmulPackedTuneCandidate;
use super::{floor, roofline};
use crate::tune::{GroupPriority, Predictor};
use cubecl::tune::TuneGroup;
use cubek::matmul::kernels::{
    CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings, CubeStagedTmaStoredMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, MatmulKey,
};

/// The block-scaled autotune's candidates on the predictor's device: the staged, TMA-stored, and
/// last-arrival hypercube routines reading both inputs as stored on the block-scaled tensor cores,
/// prioritized by the predictor against the matching block-scaled instruction, plus the staged
/// routine's default, and the decoded floor ([`floor::decoded`]) for any product none of them
/// binds.
///
/// Bounded by [`roofline::block_scaled`] so rounds stop early against the block-scaled tensor-core
/// or read-bandwidth ceiling and evict the last-level cache before measuring operands that fit in
/// it. Its one group is its own: the autotune races only block-scaled candidates, which sum each
/// output in the same order.
pub(super) fn candidates(predictor: Predictor, _groups: MatmulAutotuneGroups) -> MatmulTunables {
    let hw = predictor.hardware().clone();
    let mut autotune = candidate_list();
    let group = autotune.group("block-scaled", GroupPriority::DEFAULT);
    listed(autotune.bounded(roofline::block_scaled), &group, &predictor)
        .floor(floor::decoded(&hw))
        .finish()
}

/// `autotune` with the block-scaled candidates on the predictor's device added to `group`,
/// prioritized by predicted time against the device's matching block-scaled instruction: the
/// staged routine's block-scaled settings and its default, the TMA-stored staged routine's
/// block-scaled settings, and the last-arrival hypercube routine's split-K TMA block-scaled
/// settings.
pub(super) fn listed(
    autotune: CandidateList,
    group: &TuneGroup<MatmulKey>,
    predictor: &Predictor,
) -> CandidateList {
    let hw = predictor.hardware();
    autotune
        .identified(
            group,
            MatmulPackedTuneCandidate::of_block_scaled(
                CubeStagedMatmulRoutine,
                CubeStagedMatmulRoutine::block_scaled_settings(hw)
                    .into_iter()
                    .chain(core::iter::once(CubeStagedMatmulRoutineSettings::DEFAULT)),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .identified(
            group,
            MatmulPackedTuneCandidate::of_block_scaled(
                CubeStagedTmaStoredMatmulRoutine,
                CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .identified(
            group,
            MatmulPackedTuneCandidate::of_block_scaled(
                HypercubeLastArrivalMatmulRoutine,
                HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hw),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
}
