//! The floor under the few-rows and many-rows autotunes: the candidate that serves any product.

use super::base::{MatmulProduct, RoutineIdentity};
use crate::tune::CandidateIdentity;
use cubecl::tune::Tunable;
use cubek::matmul::kernels::plan::{Decoded, MatmulCall};
use cubek::matmul::kernels::{MatmulRoutineCandidate, MatmulTuneKey, UnitRegistersMatmulRoutine};
use cubek::std::Hardware;
use cubek::std::plan::Step;

/// Both autotunes' floor: the unit routine at its default, every packed input decoded first
/// ([`Decoded`]). It asks nothing of the device, so it serves what no other candidate binds: an
/// input laid out no body can describe, or two packed inputs whose scales group `k` apart, which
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

/// The `UnitRegistersMatmulRoutine` candidate that backs [`decoded`]: full-cube planes on
/// single-unit-plane hardware (CPU) so every core participates when packed many-rows matmuls fall
/// through to the decoded floor, and the default setting elsewhere.
fn floor_candidate(hw: &Hardware) -> MatmulRoutineCandidate<UnitRegistersMatmulRoutine> {
    let mut list = MatmulRoutineCandidate::list(UnitRegistersMatmulRoutine, hw);
    if hw.plane_size() == Ok(1) {
        let full = hw.full_cube_planes();
        let index = list
            .iter()
            .position(|candidate| candidate.settings().planes.count() == full)
            .unwrap_or(0);
        list.swap_remove(index)
    } else {
        list.swap_remove(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek::std::devices;

    #[test]
    fn decoded_floor_uses_full_cube_planes_on_single_unit_planes() {
        let cpu = devices::cpu_12();
        assert_eq!(
            floor_candidate(&cpu).settings().planes.count(),
            cpu.full_cube_planes()
        );

        let gpu = devices::strix_halo();
        assert_eq!(floor_candidate(&gpu).settings().planes.count(), 4);
    }
}
