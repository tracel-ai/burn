use super::base::{
    CandidateList, MatmulAutotuneGroups, MatmulTunables, RoutineIdentity, candidate_list,
};
use super::candidate::MatmulTuneCandidate;
use super::packed_candidate::MatmulPackedTuneCandidate;
use super::{floor, roofline};
use crate::tune::Predictor;
use cubecl::tune::TuneGroup;
use cubek::matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedIntegerMatmulRoutine, CubeStagedMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, HypercubeShuffleLastArrivalMatmulRoutine, MatmulKey,
    PlaneShuffleMatmulRoutine, UnitWholeKMatmulRoutine,
};

/// The few-rows autotune's candidates on `hw`. Against float inputs the plane and cube shuffles and
/// the unit whole-K routine at their own settings; against a packed input the shuffles at the
/// settings worth trying against it, reading it as stored, the packed staged routine at a decode's
/// settings, and the integer staged routine where both inputs are packed in 8-bit integers; against
/// a packed activation, the same again with the activation decoded first
/// ([`launch_activation_decoded`](MatmulPackedTuneCandidate::launch_activation_decoded)).
///
/// Keyed by the power of two at or above the call's rows, as the many-rows autotune is: a routine
/// that does not stage holds that many rows whatever the call's count inside it, so it serves or
/// declines every count of a key alike, and the one kernel it compiles serves them all. The integer
/// staged routine cuts its box without reading that count, so it serves or declines alike too, each
/// count compiling a kernel of its own.
pub(super) fn candidates(predictor: Predictor, groups: MatmulAutotuneGroups) -> MatmulTunables {
    let hw = predictor.hardware().clone();
    let mut autotune = candidate_list();
    let shuffles = autotune.group_ending_alone("microkernel", groups.few_rows);
    let staged = autotune.group_ending_alone("staged", groups.few_rows);
    listed(
        autotune.bounded(roofline::few_rows),
        &shuffles,
        &staged,
        &predictor,
    )
    .floor(floor::decoded(&hw))
    .finish()
}

/// `autotune` with the few-rows candidates on the predictor's device added to `shuffles` and
/// `staged`, in the order a round tries them: what the few-rows autotune races, and what the
/// few-rows block-scaled autotune races beside the block-scaled kernel's settings.
///
/// The shuffle routines and the staged routines sit in separate groups that end alone so one
/// family's patience cannot prune the other before its fastest setting is measured.
pub(super) fn listed(
    autotune: CandidateList,
    shuffles: &TuneGroup<MatmulKey>,
    staged: &TuneGroup<MatmulKey>,
    predictor: &Predictor,
) -> CandidateList {
    let hw = predictor.hardware();
    autotune
        .identified(
            shuffles,
            MatmulTuneCandidate::list(PlaneShuffleMatmulRoutine, predictor),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            shuffles,
            MatmulTuneCandidate::list(CubeShuffleMatmulRoutine, predictor),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            shuffles,
            MatmulTuneCandidate::list(UnitWholeKMatmulRoutine, predictor),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        // Against a packed input, read as stored, in rows or in its tile order. The plane routine
        // leads, so a tie resolves to what a pin runs.
        .identified(
            shuffles,
            MatmulPackedTuneCandidate::of(
                PlaneShuffleMatmulRoutine,
                PlaneShuffleMatmulRoutine::packed_settings(hw),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .identified(
            shuffles,
            MatmulPackedTuneCandidate::of(
                CubeShuffleMatmulRoutine,
                CubeShuffleMatmulRoutine::packed_settings(hw),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .identified(
            shuffles,
            MatmulPackedTuneCandidate::of(
                HypercubeShuffleLastArrivalMatmulRoutine,
                HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(hw),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        // The packed staged routine at a decode's settings: each packed input decoded into its
        // stages and contracted on the tensor cores, which the shuffles' software sums cannot keep
        // up with past a few rows.
        .identified(
            staged,
            MatmulPackedTuneCandidate::of(
                CubeStagedMatmulRoutine,
                CubeStagedMatmulRoutine::packed_one_step_settings(),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        // The same compact boxes split across cubes along `K` for narrow projections (`down`,
        // `out_proj`) with long `K` at few rows (`M = 8, 16`).
        .identified(
            staged,
            MatmulPackedTuneCandidate::of(
                HypercubeLastArrivalMatmulRoutine,
                HypercubeLastArrivalMatmulRoutine::packed_one_step_settings(hw),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .identified(
            staged,
            MatmulPackedTuneCandidate::of(
                CubeStagedIntegerMatmulRoutine,
                CubeStagedIntegerMatmulRoutine::packed_settings(hw),
                predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        // The same, against a packed activation decoded first.
        .identified(
            shuffles,
            MatmulPackedTuneCandidate::of_activation_decoded(
                PlaneShuffleMatmulRoutine,
                PlaneShuffleMatmulRoutine::packed_settings(hw),
                predictor,
            ),
            MatmulPackedTuneCandidate::activation_decoded_identity,
            MatmulPackedTuneCandidate::launch_activation_decoded,
        )
        .identified(
            shuffles,
            MatmulPackedTuneCandidate::of_activation_decoded(
                CubeShuffleMatmulRoutine,
                CubeShuffleMatmulRoutine::packed_settings(hw),
                predictor,
            ),
            MatmulPackedTuneCandidate::activation_decoded_identity,
            MatmulPackedTuneCandidate::launch_activation_decoded,
        )
        .identified(
            shuffles,
            MatmulPackedTuneCandidate::of_activation_decoded(
                HypercubeShuffleLastArrivalMatmulRoutine,
                HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(hw),
                predictor,
            ),
            MatmulPackedTuneCandidate::activation_decoded_identity,
            MatmulPackedTuneCandidate::launch_activation_decoded,
        )
        .identified(
            staged,
            MatmulPackedTuneCandidate::of_activation_decoded(
                CubeStagedMatmulRoutine,
                CubeStagedMatmulRoutine::packed_one_step_settings(),
                predictor,
            ),
            MatmulPackedTuneCandidate::activation_decoded_identity,
            MatmulPackedTuneCandidate::launch_activation_decoded,
        )
}
