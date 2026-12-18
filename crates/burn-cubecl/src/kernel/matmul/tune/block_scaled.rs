use super::base::{
    MatmulAutotuneGroups, MatmulProduct, MatmulTunable, MatmulTunables, MatmulTuneCall,
    candidate_list,
};
use super::floor;
use crate::tune::Predictor;
use crate::tune::{CandidateIdentity, GroupPriority};
use cubecl::tune::Tunable;
use cubek::matmul::kernels::{
    CubeStagedMatmulRoutine, CubeStagedMatmulRoutineBlueprint, CubeStagedMatmulRoutineSettings,
    CubeStagedMatmulRoutineWalk, CubeStagedTmaStoredMatmulRoutine, MatmulRoutine,
    MatmulRoutineProblem, MatmulRoutineSettings,
};
use cubek::microkernel::matmul::cube::CubeStagedMatmulMicrokernel;
use cubek::std::Hardware;
use cubek::std::routine::Routine;

/// The block-scaled autotune's candidates on `hw`: the staged routines reading both inputs as
/// stored on the block-scaled tensor cores, at each of their block-scaled settings (the staged
/// routine's, its stages filled by the engine the launch picks, then the TMA engine's store's),
/// and the staged routine's default, then the floor every autotune ends on, the packed inputs
/// decoded first ([`floor::decoded`]): autotune sends a product here by its formats and its `k`,
/// which no candidate's own binding is asked about first, so a product none of them binds —
/// batched, say — is still answered.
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
/// the staged routine, then on the TMA store, then the units' default. What the block-scaled
/// autotune races, and what the few-rows block-scaled autotune races after the few-rows
/// candidates.
pub(super) fn listed(hw: &Hardware) -> impl Iterator<Item = MatmulTunable> {
    let staged = CubeStagedMatmulRoutine::block_scaled_settings(hw);
    let tma_stored = CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw);
    let (on_stage, on_store) = (hw.clone(), hw.clone());
    let staged = staged
        .into_iter()
        .map(move |settings| candidate(on_stage.clone(), CubeStagedMatmulRoutine, settings));
    let tma_stored = tma_stored.into_iter().map(move |settings| {
        candidate(on_store.clone(), CubeStagedTmaStoredMatmulRoutine, settings)
    });
    let default = candidate(
        hw.clone(),
        CubeStagedMatmulRoutine,
        CubeStagedMatmulRoutineSettings::DEFAULT,
    );
    staged.chain(tma_stored).chain(std::iter::once(default))
}

/// `routine` at `settings` as a candidate of the block-scaled autotune: both inputs contracted as
/// they are stored. Identified by its routine and setting, so a caller storing the product through
/// a sink of its own launches the winner again
/// ([`fastest_routine`](super::fastest_routine)).
fn candidate<R>(hw: Hardware, _routine: R, settings: R::Settings) -> MatmulTunable
where
    R: MatmulRoutine<CubeStagedMatmulMicrokernel, CubeStagedMatmulRoutineWalk>
        + Routine<
            Problem = MatmulRoutineProblem,
            Microkernel = CubeStagedMatmulMicrokernel,
            Blueprint = CubeStagedMatmulRoutineBlueprint,
        > + Copy
        + Send
        + Sync
        + 'static,
    R::Settings: Copy + Send + Sync + Into<MatmulRoutineSettings> + 'static,
{
    Tunable::identified(
        CandidateIdentity::Routine(settings.into()),
        move |call: MatmulTuneCall| {
            let declined = |why| format!("{settings} does not serve this product: {why:?}");
            let tensors = call.tensors(R::ROWS_KIND).map_err(declined)?;
            let (blueprint, grid) =
                R::prepare(&hw, &tensors.problem(), &settings).map_err(declined)?;
            R::dispatch_into_buffer(&tensors, blueprint, grid).map_err(declined)?;
            Ok::<_, String>(MatmulProduct {
                client: call.client,
                handle: call.destination,
            })
        },
    )
}
