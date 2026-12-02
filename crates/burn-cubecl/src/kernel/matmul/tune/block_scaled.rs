use super::base::{
    MatmulAutotuneGroups, MatmulProduct, MatmulTunable, MatmulTunables, candidate_list,
};
use super::floor;
use crate::tune::Predictor;
use crate::tune::{CandidateIdentity, GroupPriority};
use cubecl::tile::StageStorage;
use cubecl::tune::Tunable;
use cubek::matmul::kernels::plan::MatmulCall;
use cubek::matmul::kernels::tensor::PlainTensor;
use cubek::matmul::kernels::{
    CubeStagedAsyncCopyMatmulRoutine, CubeStagedMatmulRoutine, CubeStagedMatmulRoutineBlueprint,
    CubeStagedMatmulRoutineSettings, CubeStagedTmaMatmulRoutine, CubeStagedTmaStoredMatmulRoutine,
    MatmulRoutine, MatmulRoutineProblem, MatmulRoutineSettings, MatmulTensors,
};
use cubek::microkernel::matmul::cube::CubeStagedMicrokernel;
use cubek::std::Hardware;
use cubek::std::routine::Routine;

/// The block-scaled autotune's candidates on `hw`: the staged routines reading both inputs as
/// stored on the block-scaled tensor cores, at each of their block-scaled settings (the TMA
/// engine's, its store's, the copy engine's), and the units' default, then the floor every
/// autotune ends on, the packed inputs decoded first ([`floor::decoded`]): autotune sends a
/// product here by its formats and its `k`, which no candidate's own binding is asked about
/// first, so a product none of them binds — batched, say — is still answered.
///
/// Every candidate sums each output in the same order, so the race moves the time and no number.
/// Not bounded: a roofline is a 16-bit product's peak, which a block-scaled instruction runs past,
/// so a bound would end every round at its first candidate. Its one group is its own: the autotune
/// races one kernel's settings.
pub(super) fn candidates(predictor: Predictor, _groups: MatmulAutotuneGroups) -> MatmulTunables {
    let hw = predictor.hardware().clone();
    let mut autotune = candidate_list();
    let group = autotune.group("block-scaled", GroupPriority::DEFAULT);
    listed(&hw)
        .fold(autotune, |autotune, tunable| {
            autotune.candidate(&group, tunable)
        })
        .floor(floor::decoded(&hw))
        .finish()
}

/// The block-scaled kernel's candidates on `hw`, in the order a round tries them: its settings on
/// the TMA engine, its store and the copy engine, then the units' default. What the block-scaled
/// autotune races, and what the few-rows block-scaled autotune races after the few-rows
/// candidates.
pub(super) fn listed(hw: &Hardware) -> impl Iterator<Item = MatmulTunable> {
    let tma = CubeStagedTmaMatmulRoutine.block_scaled_settings(hw);
    let tma_stored = CubeStagedTmaStoredMatmulRoutine.block_scaled_settings(hw);
    let async_copy = CubeStagedAsyncCopyMatmulRoutine.block_scaled_settings(hw);
    let (on_tma, on_store, on_copy) = (hw.clone(), hw.clone(), hw.clone());
    let tma = tma
        .into_iter()
        .map(move |settings| candidate(on_tma.clone(), CubeStagedTmaMatmulRoutine, settings));
    let tma_stored = tma_stored.into_iter().map(move |settings| {
        candidate(on_store.clone(), CubeStagedTmaStoredMatmulRoutine, settings)
    });
    let async_copy = async_copy.into_iter().map(move |settings| {
        candidate(on_copy.clone(), CubeStagedAsyncCopyMatmulRoutine, settings)
    });
    let default = candidate(
        hw.clone(),
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutineSettings::DEFAULT,
    );
    tma.chain(tma_stored)
        .chain(async_copy)
        .chain(std::iter::once(default))
}

/// `routine` at `settings` as a candidate of the block-scaled autotune: both inputs contracted as
/// they are stored. Identified by its routine and setting, so a caller storing the product through
/// a sink of its own launches the winner again
/// ([`fastest_routine`](super::fastest_routine)).
fn candidate<R>(hw: Hardware, routine: R, settings: R::Settings) -> MatmulTunable
where
    R: MatmulRoutine<CubeStagedMicrokernel, StageStorage>
        + Routine<
            Problem = MatmulRoutineProblem,
            Microkernel = CubeStagedMicrokernel,
            Blueprint = CubeStagedMatmulRoutineBlueprint,
        > + Copy
        + Send
        + Sync
        + 'static,
    R::Settings: Copy + Send + Sync + Into<MatmulRoutineSettings> + 'static,
{
    Tunable::identified(
        CandidateIdentity::Routine(settings.into()),
        move |call: MatmulCall| {
            let declined = |why| format!("{settings} does not serve this product: {why:?}");
            let (lhs, rhs) = (call.lhs.tensor, call.rhs.tensor);
            let tensors = match &call.destination {
                Some(destination) => MatmulTensors::writing_into(
                    &call.client,
                    lhs,
                    rhs,
                    PlainTensor::of_handle(destination.clone()),
                    R::ROWS_KIND,
                ),
                None => MatmulTensors::written_in(&call.client, lhs, rhs, call.out),
            }
            .map_err(declined)?;
            let (blueprint, grid) =
                R::prepare(&hw, &tensors.problem(), &settings).map_err(declined)?;
            routine
                .dispatch_into_buffer(&tensors, blueprint, grid)
                .map_err(declined)?;
            let handle = match call.destination {
                Some(destination) => destination,
                None => tensors
                    .into_out()
                    .expect("a launch allocating its output hands it back"),
            };
            Ok::<_, String>(MatmulProduct {
                client: call.client,
                handle,
            })
        },
    )
}
