//! The floor under every matmul autotune: the candidate that serves any product.

use super::base::{MatmulProduct, RoutineIdentity};
use crate::tune::CandidateIdentity;
use cubecl::tune::Tunable;
use cubek::matmul::kernels::plan::{Decoded, MatmulCall};
use cubek::matmul::kernels::{
    MatmulRoutineCandidate, MatmulTuneKey, UnitRegistersMatmulRoutine,
    UnitRegistersMatmulRoutineSettings,
};
use cubek::microkernel::matmul::cube::MatmulPlaneLayout;
use cubek::std::Hardware;
use cubek::std::plan::Step;

/// Every matmul autotune's floor: [`UnitRegistersMatmulRoutine`], using as many planes as fit the
/// device's `cube_dim.y` budget on single-unit-plane hardware and its default setting elsewhere,
/// with every packed input decoded first ([`Decoded`]). It asks nothing of the device, so it serves
/// what no other candidate binds: an input laid out no body can describe, or two packed inputs
/// whose scales group `k` apart, which every routine reading packed inputs as stored declines. A
/// float input passes through as it is.
///
/// It is named apart from the unit routine, as a candidate with its activation decoded is
/// (`MatmulPackedTuneCandidate::activation_decoded_identity`): one set of candidates serves float
/// and packed calls alike, and over a packed input the routine cannot be launched again on its
/// own, since the floor decodes first.
pub(super) fn decoded(
    hw: &Hardware,
) -> Tunable<MatmulTuneKey, MatmulCall, MatmulProduct, RoutineIdentity> {
    let lead = floor_candidate(hw);
    let identity = CandidateIdentity::Named(format!("{} decoded floor", lead.settings()));
    Tunable::identified(identity, move |call: MatmulCall| {
        let decoded = Decoded.apply(&call).map_err(|why| why.to_string())?;
        let client = decoded.client.clone();
        lead.launch(decoded)
            .map(|handle| MatmulProduct { client, handle })
    })
}

/// The `UnitRegistersMatmulRoutine` candidate that backs [`decoded`]: the default setting with the
/// largest listed `along_m × 1` plane layout fitting the device's `cube_dim.y` budget on
/// single-unit-plane hardware so every unit in a cube participates when packed matmuls fall through
/// to the decoded floor, and the default setting elsewhere.
fn floor_candidate(hw: &Hardware) -> MatmulRoutineCandidate<UnitRegistersMatmulRoutine> {
    let mut list = MatmulRoutineCandidate::list(UnitRegistersMatmulRoutine, hw);
    let index = if hw.plane_size() == Ok(1) {
        single_unit_plane_index(&list, hw)
    } else {
        0
    };
    list.swap_remove(index)
}

/// Index in `list` of the candidate matching [`UnitRegistersMatmulRoutineSettings::DEFAULT`] except
/// for an `along_m × 1` plane layout with the largest `along_m` fitting `hw.strip_budget(1)`, or
/// `0` if none fits.
fn single_unit_plane_index(
    list: &[MatmulRoutineCandidate<UnitRegistersMatmulRoutine>],
    hw: &Hardware,
) -> usize {
    let budget = hw.strip_budget(1);
    list.iter()
        .enumerate()
        .filter_map(|(index, candidate)| {
            let settings = candidate.settings();
            let along_m = settings.planes.along_m.get();
            let expected = UnitRegistersMatmulRoutineSettings {
                planes: MatmulPlaneLayout::new(along_m, 1),
                ..UnitRegistersMatmulRoutineSettings::DEFAULT
            };
            (along_m <= budget && *settings == expected).then_some((along_m, index))
        })
        .max_by_key(|&(along_m, _)| along_m)
        .map_or(0, |(_, index)| index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek::std::devices;

    #[test]
    fn decoded_floor_uses_full_cube_planes_on_single_unit_planes() {
        let hw = devices::cpu_12();
        let expected = UnitRegistersMatmulRoutineSettings {
            planes: MatmulPlaneLayout::new(hw.full_cube_planes(), 1),
            ..UnitRegistersMatmulRoutineSettings::DEFAULT
        };
        assert_eq!(*floor_candidate(&hw).settings(), expected);
    }

    #[test]
    fn decoded_floor_respects_cube_dim_y_budget_on_single_unit_planes() {
        let mut hw = devices::cpu_12();
        devices::topology(&mut hw).max_cube_dim.1 = 3;
        let expected = UnitRegistersMatmulRoutineSettings {
            planes: MatmulPlaneLayout::new(2, 1),
            ..UnitRegistersMatmulRoutineSettings::DEFAULT
        };
        assert_eq!(*floor_candidate(&hw).settings(), expected);
    }

    #[test]
    fn decoded_floor_keeps_default_planes_on_wide_planes() {
        let hw = devices::strix_halo();
        assert_eq!(
            *floor_candidate(&hw).settings(),
            UnitRegistersMatmulRoutineSettings::DEFAULT
        );
    }
}
