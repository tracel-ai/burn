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

/// Every matmul autotune's floor: [`UnitRegistersMatmulRoutine`], using full-cube planes on
/// single-unit-plane hardware and its default setting elsewhere, with every packed input decoded
/// first ([`Decoded`]). It asks nothing of the device, so it serves what no other candidate binds:
/// an input laid out no body can describe, or two packed inputs whose scales group `k` apart, which
/// every routine reading packed inputs as stored declines. A float input passes through as it is.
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

/// The `UnitRegistersMatmulRoutine` candidate that backs [`decoded`]: full-cube planes within the
/// device's `cube_dim.y` budget on single-unit-plane hardware so every unit in a cube participates
/// when packed matmuls fall through to the decoded floor, and the default setting elsewhere.
fn floor_candidate(hw: &Hardware) -> MatmulRoutineCandidate<UnitRegistersMatmulRoutine> {
    let mut list = MatmulRoutineCandidate::list(UnitRegistersMatmulRoutine, hw);
    let full_cube = UnitRegistersMatmulRoutineSettings {
        planes: MatmulPlaneLayout::new(hw.strip_budget(1), 1),
        ..UnitRegistersMatmulRoutineSettings::DEFAULT
    };
    let index = if hw.plane_size() == Ok(1) {
        list.iter()
            .position(|candidate| *candidate.settings() == full_cube)
            .unwrap_or(0)
    } else {
        0
    };
    list.swap_remove(index)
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
        let max_planes = 8;
        devices::topology(&mut hw).max_cube_dim.1 = max_planes;
        let expected = UnitRegistersMatmulRoutineSettings {
            planes: MatmulPlaneLayout::new(max_planes as usize, 1),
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
