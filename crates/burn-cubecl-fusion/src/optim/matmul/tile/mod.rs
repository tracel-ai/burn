//! The fused matmul on cubek's tile routines.
//!
//! A routine stores its product through a destination the caller chooses, so the fused one is
//! the unfused routine's own kernel storing into the trace's element-wise block ([`TraceSink`](sink::TraceSink))
//! instead of a buffer. Which routine runs is the one the backend's matmul autotune elected for
//! the product ([`elected`]); the autotune then races it fused against the fallback, the routine
//! storing its product and the block running as its own kernel.

mod operand;
mod runner;
mod sink;

use super::optimization::{MatmulOptimizationInfo, MatmulOptimizationTuneArg};
use crate::{
    CubeFusionHandle,
    elector::elected_matmul,
    engine::{
        launch::FuseTraceLauncher,
        trace::{TraceError, TuneOutput},
    },
    tune::{FusionInputGen, TuneInput},
};
use burn_backend::cubecl::autotune::{RACED_PRIORITY, raced_group};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_fusion::stream::Context;
use cubecl::{
    AutotuneKey, CubeTuneId,
    tile::launch::Decline,
    tune::{LocalTuner, Tunable, TunableSet, local_tuner},
};
use cubek::matmul::Matmul;
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulRace, MatmulReading, MatmulRoutineSettings,
    MatmulTensors, MatmulWorkspace, OperandLayout, OperandMetadata,
};
use cubek::microkernel::matmul::{MatmulDestination, MatmulRowsKind};
use cubek::std::{
    Hardware,
    config::MatmulConfig,
    matmul_dimensions::{K, M, N},
};
use operand::TraceOperand;
use runner::SinkRunner;
use serde::{Deserialize, Serialize};

/// Why a fused product did not run fused; the fallback runs it instead.
#[derive(Debug)]
pub enum TileFusedMatmulError {
    /// No routine is elected for the product.
    NoRoutineElected,
    /// An operand the routines do not read as it is stored.
    Operand(Decline),
    /// The elected routine declined the product, or a sink.
    Routine(Decline),
    /// The launcher ran the trace twice, and the routine's launch is taken by the first.
    RanTwice,
    /// The trace holds other than one block, which the routine stores into.
    NotOneBlock { blocks: usize },
    /// The block stores in lines of another width than the routine's.
    BlockWidth { block: usize, store: usize },
    /// The block covers another count of elements than the routine stores.
    BlockCoverage { block: usize, store: usize },
}

impl core::fmt::Display for TileFusedMatmulError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoRoutineElected => write!(f, "no routine is elected for the product"),
            Self::Operand(why) => write!(f, "an operand is not read as stored: {why:?}"),
            Self::Routine(why) => write!(f, "the routine declined: {why:?}"),
            Self::RanTwice => write!(f, "the launcher ran the trace twice"),
            Self::NotOneBlock { blocks } => write!(f, "the trace holds {blocks} blocks, not one"),
            Self::BlockWidth { block, store } => write!(
                f,
                "the block stores lines of {block}, the routine lines of {store}"
            ),
            Self::BlockCoverage { block, store } => write!(
                f,
                "the block covers {block} elements, the routine stores {store}"
            ),
        }
    }
}

#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct TileFusedMatmulAutotuneKey {
    matmul: MatmulKey,
    #[autotune(anchor)]
    num_out_buffers: usize,
    #[autotune(anchor)]
    num_ops: usize,
    /// The routine the plain matmul's race elected for the product, by its name: `None` while
    /// that race has not settled. A fused race run before then measures the tile candidate on no
    /// routine, so its persisted decision must not answer a key whose routine is elected.
    routine: Option<String>,
}

/// Run the fused product: its elected routine storing into the block, or the fallback, whichever
/// the autotune measured faster for its key.
pub(crate) fn execute(mut arg: MatmulOptimizationTuneArg, context: &mut Context<CubeFusionHandle>) {
    static TUNER: LocalTuner<TileFusedMatmulAutotuneKey, CubeTuneId> = local_tuner!();

    arg.routine = elected(&arg.info, context);

    let client = arg.info.client.clone();
    let tune_id = CubeTuneId::new(&client, &arg.info.device);
    let tunables = TUNER.init(&tune_id, || {
        // The fallback first: it always runs.
        let raced = raced_group("kernels");
        TunableSet::new(create_autotune_key, FusionInputGen)
            .with(
                Tunable::new("fused_matmul_fallback", tune_fallback)
                    .group(&raced, |_| RACED_PRIORITY),
            )
            .with(Tunable::new("fused_matmul_tile", tune_fused).group(&raced, |_| RACED_PRIORITY))
    });

    TUNER.execute(&tune_id, &client, tunables, TuneInput::new(context, arg));
}

/// The matmul autotune key of `info` in `context`, matching the unfused matmul's key so the
/// fused product queries whichever routine the unfused race settled.
fn unfused_key(
    info: &MatmulOptimizationInfo,
    context: &Context<CubeFusionHandle>,
    hw: &Hardware,
) -> MatmulKey {
    let op = &info.matmul.op;
    let out = dtype_to_storage_type(context.tensors[&op.out.id].dtype);
    let lhs = TraceOperand::new(context, &op.lhs).key(out);
    let rhs = TraceOperand::new(context, &op.rhs).key(out);
    MatmulKey::from_metadata(
        out,
        OperandMetadata {
            meta: &lhs.0,
            kind: lhs.1,
            elem: lhs.2,
            start_bytes: lhs.3,
        },
        OperandMetadata {
            meta: &rhs.0,
            kind: rhs.1,
            elem: rhs.2,
            start_bytes: rhs.3,
        },
        OperandLayout::Along(N),
        None,
        0,
        MatmulDestination::Buffer,
        MatmulReading::from_config(MatmulConfig::get(), [(lhs.1, lhs.2), (rhs.1, rhs.2)]),
        Matmul::supports_workspace(hw),
        None,
    )
}

/// The routine the backend's matmul autotune elected for `info` in `context`; `None` where the
/// product has no single race, or the race has not measured the product's key yet
/// ([`RoutineElector::elect_matmul`](crate::RoutineElector::elect_matmul)).
///
/// The race is the one cubek's classification sends the unfused product to, under the same device
/// identity, so the fused product launches whichever routine the unfused one settled.
fn elected(
    info: &MatmulOptimizationInfo,
    context: &Context<CubeFusionHandle>,
) -> Option<MatmulRoutineSettings> {
    let hw = Hardware::from_client(&info.client);
    let key = unfused_key(info, context, &hw);
    let race = MatmulRace::from_key(&hw, &key)?;
    elected_matmul(race, &info.client, &info.device, &key)
}

/// The product's routine storing into the trace's block.
fn execute_fused(
    arg: &MatmulOptimizationTuneArg,
    context: &mut Context<CubeFusionHandle>,
) -> Result<TuneOutput, TraceError<TileFusedMatmulError>> {
    let Some(settings) = arg.routine else {
        return Err(TraceError::RunnerError(
            TileFusedMatmulError::NoRoutineElected,
        ));
    };
    let info = &arg.info;
    let op = &info.matmul.op;
    let hw = Hardware::from_client(&info.client);
    let lhs = TraceOperand::new(context, &op.lhs)
        .stored(&hw, [M, K])
        .map_err(TraceError::RunnerError)?;
    let rhs = TraceOperand::new(context, &op.rhs)
        .stored(&hw, [K, N])
        .map_err(TraceError::RunnerError)?;
    let reading = MatmulReading::from_config(
        MatmulConfig::get(),
        [&lhs, &rhs].map(|input| (input.kind(), input.logical_elem())),
    );
    let mut tensors = MatmulTensors::sink(&info.client, lhs, rhs, MatmulRowsKind::Tiled)
        .map_err(|why| TraceError::RunnerError(TileFusedMatmulError::Routine(why)))?
        .with_reading(reading);
    if let Some(workspace) =
        MatmulWorkspace::allocate_for_setting(&info.client, &hw, &tensors.problem(), settings)
    {
        tensors = tensors.with_workspace(workspace);
    }
    let candidate = MatmulCandidate::from_settings(hw, settings, CandidateGroup::Either);
    let launch = candidate
        .prepare_sink(tensors)
        .map_err(|why| TraceError::RunnerError(TileFusedMatmulError::Routine(why)))?;
    let runner = SinkRunner::new(launch, info.matmul.out.clone());
    FuseTraceLauncher::new(&info.trace, &runner).launch(&info.client, &info.device, context)
}

fn create_autotune_key(input: &TuneInput<MatmulOptimizationTuneArg>) -> TileFusedMatmulAutotuneKey {
    let opt = input.optimization();
    let routine = opt.routine.map(|settings| settings.to_string());
    let hw = Hardware::from_client(&opt.info.client);
    TileFusedMatmulAutotuneKey::new(
        unfused_key(&opt.info, input.context(), &hw),
        opt.info.num_output_buffers(),
        opt.info.num_ops_fused(),
        routine,
    )
}

fn tune_fused(input: TuneInput<MatmulOptimizationTuneArg>) -> Result<TuneOutput, String> {
    let is_original = input.is_original();
    input.execute(|context, opt| match execute_fused(opt, context) {
        Ok(output) => Ok(output),
        Err(_) if is_original => Ok(opt.execute_fallback(context)),
        Err(TraceError::RunnerError(error)) => Err(error.to_string()),
        Err(error) => Err(format!("{error:?}")),
    })
}

fn tune_fallback(input: TuneInput<MatmulOptimizationTuneArg>) -> Result<TuneOutput, String> {
    Ok(input.execute(|context, opt| opt.execute_fallback(context)))
}
