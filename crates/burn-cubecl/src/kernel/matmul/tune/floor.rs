//! The floor under every matmul autotune: the candidate that serves any product.

use super::base::{MatmulTuneCall, RoutineIdentity};
use crate::tune::{CandidateIdentity, CheckedOutput};
use cubecl::tune::Tunable;
use cubek::matmul::kernels::tensor::{PlainTensor, StoredRead, StoredTensor};
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulRoutine, MatmulTensors,
    PlaneDequantizeMatmulRoutine, UnitRegistersMatmulRoutine, UnitRegistersMatmulRoutineSettings,
};
use cubek::microkernel::matmul::MatmulOperand;
use cubek::microkernel::matmul::cube::MatmulPlaneLayout;
use cubek::std::Hardware;
use cubek::std::matmul_dimensions::{K, M, N};
use cubek::std::routine::Routine;

/// Every matmul autotune's floor: [`UnitRegistersMatmulRoutine`], using as many planes as fit the
/// device's `cube_dim.y` budget on single-unit-plane hardware and its default setting elsewhere,
/// with every packed input decoded first. It asks nothing of the device, so it serves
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
) -> Tunable<MatmulKey, MatmulTuneCall, CheckedOutput, RoutineIdentity> {
    let lead = floor_settings(hw);
    let candidate = MatmulCandidate::from_settings(hw.clone(), lead.into(), CandidateGroup::Float);
    let identity = CandidateIdentity::Named(format!("{lead} decoded floor"));
    Tunable::identified(
        identity,
        move |call: MatmulTuneCall| -> Result<CheckedOutput, String> {
            let (call, product) = CheckedOutput::swapped(call);
            let lhs =
                decode_input(&call, &call.lhs, MatmulOperand::Lhs).map_err(|w| w.to_string())?;
            let rhs =
                decode_input(&call, &call.rhs, MatmulOperand::Rhs).map_err(|w| w.to_string())?;
            let tensors = MatmulTensors::writing_into(
                &call.client,
                lhs,
                rhs,
                PlainTensor::from_handle(call.destination.clone()),
                UnitRegistersMatmulRoutine::ROWS_KIND,
            )
            .map_err(|why| why.to_string())?;
            candidate.launch(&tensors).map_err(|why| why.to_string())?;
            Ok(product)
        },
    )
}

fn decode_input(
    call: &MatmulTuneCall,
    input: &StoredTensor,
    operand: MatmulOperand,
) -> Result<StoredTensor, cubecl::tile::launch::Decline> {
    if input.read() == StoredRead::Float {
        return Ok(input.clone());
    }
    let matrix = match operand {
        MatmulOperand::Lhs => input.clone().renamed(M, N),
        MatmulOperand::Rhs | MatmulOperand::Out => input.clone(),
    };
    let laid_along_k = matrix.packing().is_some_and(|p| p.operand.lined() == K);
    match PlaneDequantizeMatmulRoutine::launch_on(
        &call.hw,
        &call.client,
        matrix,
        call.out,
        &PlaneDequantizeMatmulRoutine::for_hardware(&call.hw),
    ) {
        Ok(handle) => {
            let decoded = PlainTensor::from_handle(handle);
            let oriented = match operand {
                MatmulOperand::Lhs => decoded.transposed(),
                MatmulOperand::Rhs | MatmulOperand::Out => decoded,
            };
            let _ = laid_along_k;
            Ok(StoredTensor::plain(oriented))
        }
        Err(why) if why.is_broken() => Err(why),
        Err(_) => call
            .dequantizer
            .dequantize(operand, call.out)
            .map(StoredTensor::plain),
    }
}

/// The `UnitRegistersMatmulRoutine` settings that back [`decoded`]: the default setting with the
/// largest listed `along_m × 1` plane layout fitting the device's `cube_dim.y` budget on
/// single-unit-plane hardware so every unit in a cube participates when packed matmuls fall through
/// to the decoded floor, and the default setting elsewhere.
fn floor_settings(hw: &Hardware) -> UnitRegistersMatmulRoutineSettings {
    let mut list = UnitRegistersMatmulRoutine::settings(hw);
    let index = if hw.plane_size() == Ok(1) {
        single_unit_plane_index(&list, hw)
    } else {
        0
    };
    list.swap_remove(index)
}

/// Index in `list` of the setting matching [`UnitRegistersMatmulRoutineSettings::DEFAULT`] except
/// for an `along_m × 1` plane layout with the largest `along_m` fitting `hw.strip_budget(1)`, or
/// `0` if none fits.
fn single_unit_plane_index(list: &[UnitRegistersMatmulRoutineSettings], hw: &Hardware) -> usize {
    let budget = hw.strip_budget(1);
    list.iter()
        .enumerate()
        .filter_map(|(index, settings)| {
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
        assert_eq!(floor_settings(&hw), expected);
    }

    #[test]
    fn decoded_floor_respects_cube_dim_y_budget_on_single_unit_planes() {
        let mut hw = devices::cpu_12();
        devices::topology(&mut hw).max_cube_dim.1 = 3;
        let expected = UnitRegistersMatmulRoutineSettings {
            planes: MatmulPlaneLayout::new(2, 1),
            ..UnitRegistersMatmulRoutineSettings::DEFAULT
        };
        assert_eq!(floor_settings(&hw), expected);
    }

    #[test]
    fn decoded_floor_keeps_default_planes_on_wide_planes() {
        let hw = devices::strix_halo();
        assert_eq!(
            floor_settings(&hw),
            UnitRegistersMatmulRoutineSettings::DEFAULT
        );
    }
}
