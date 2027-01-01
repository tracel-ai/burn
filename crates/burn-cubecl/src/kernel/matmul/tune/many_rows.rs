use super::base::{MatmulAutotuneGroups, MatmulTunables, RoutineIdentity, candidate_list};
use super::candidate::MatmulTuneCandidate;
use super::packed_candidate::MatmulPackedTuneCandidate;
use super::{floor, roofline};
use crate::tune::Predictor;
use cubek::matmul::kernels::{
    CubeStagedFillerMatmulRoutineSettings, CubeStagedIntegerMatmulRoutineSettings,
    CubeStagedMatmulRoutineSettings, CubeStagedRegistersMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutineSettings, CubeStagedWgmmaMatmulRoutineSettings,
    HypercubeLastArrivalMatmulRoutineSettings, UnitRegistersMatmulRoutineSettings,
};

/// The many-rows autotune's candidates on `hw`: the cube staged routine, the last-arrival hypercube
/// routine, the staged routine contracting in registers and the unit routine, in that order; against
/// a packed input the staged routines reading it as stored, in rows or in tiles, decoding it into
/// their stages, the integer staged one multiplying two inputs of 8-bit integers with neither
/// decoded, the cube staged one again with a packed activation decoded first
/// ([`launch_activation_decoded`](MatmulPackedTuneCandidate::launch_activation_decoded)), and the
/// last-arrival routine reading it as stored, several cubes sharing each box along `K`.
///
/// The unit routine prepares everywhere, though a round orders the candidates by priority and its
/// small block often tiles a key the others mask. The last-arrival routine sizes its grid by the
/// device's workers and declines where it cannot.
pub(super) fn candidates(predictor: Predictor, groups: MatmulAutotuneGroups) -> MatmulTunables {
    let hw = predictor.hardware().clone();
    let mut autotune = candidate_list();
    let microkernel = autotune.group_ending_alone("microkernel", groups.many_rows);
    autotune
        .bounded(roofline::many_rows)
        .identified(
            &microkernel,
            MatmulTuneCandidate::list(CubeStagedMatmulRoutineSettings::list(&hw), &predictor),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulTuneCandidate::list(CubeStagedFillerMatmulRoutineSettings::list(&hw), &predictor),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulTuneCandidate::list(
                CubeStagedTmaStoredMatmulRoutineSettings::list(&hw),
                &predictor,
            ),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulTuneCandidate::list(CubeStagedWgmmaMatmulRoutineSettings::list(&hw), &predictor),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulTuneCandidate::list(
                HypercubeLastArrivalMatmulRoutineSettings::list(&hw),
                &predictor,
            ),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulTuneCandidate::list(
                CubeStagedRegistersMatmulRoutineSettings::list(&hw),
                &predictor,
            ),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulTuneCandidate::list(UnitRegistersMatmulRoutineSettings::list(&hw), &predictor),
            RoutineIdentity::new,
            MatmulTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulPackedTuneCandidate::of(
                CubeStagedMatmulRoutineSettings::packed_list(&hw),
                &predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulPackedTuneCandidate::of(
                CubeStagedFillerMatmulRoutineSettings::packed_list(&hw),
                &predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulPackedTuneCandidate::of(
                CubeStagedRegistersMatmulRoutineSettings::list(&hw),
                &predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .identified(
            &microkernel,
            MatmulPackedTuneCandidate::of(
                CubeStagedIntegerMatmulRoutineSettings::packed_list(&hw),
                &predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        // The staged boxes again, against a packed activation decoded first.
        .identified(
            &microkernel,
            MatmulPackedTuneCandidate::of_activation_decoded(
                CubeStagedMatmulRoutineSettings::packed_list(&hw),
                &predictor,
            ),
            MatmulPackedTuneCandidate::activation_decoded_identity,
            MatmulPackedTuneCandidate::launch_activation_decoded,
        )
        .identified(
            &microkernel,
            MatmulPackedTuneCandidate::of_activation_decoded(
                CubeStagedFillerMatmulRoutineSettings::packed_list(&hw),
                &predictor,
            ),
            MatmulPackedTuneCandidate::activation_decoded_identity,
            MatmulPackedTuneCandidate::launch_activation_decoded,
        )
        // The packed boxes again, several cubes sharing each along `K`: what a product with too
        // few boxes to fill the device and a long `K` wants.
        .identified(
            &microkernel,
            MatmulPackedTuneCandidate::of(
                HypercubeLastArrivalMatmulRoutineSettings::packed_list(&hw),
                &predictor,
            ),
            RoutineIdentity::new,
            MatmulPackedTuneCandidate::launch,
        )
        .floor(floor::decoded(&hw))
        .finish()
}
