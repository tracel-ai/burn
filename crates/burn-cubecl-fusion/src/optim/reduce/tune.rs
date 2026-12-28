use super::optimization::{ReduceOptimizationInfo, ReduceOptimizationTuneArg, reduce_operation};
use crate::{
    CubeFusionHandle,
    elector::InstalledElector,
    engine::trace::{FuseTrace, TuneOutput},
    tune::{ComposedCandidate, FusedCandidate, LaunchTarget},
};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_fusion::stream::Context;
use burn_ir::{TensorId, TensorIr};
use cubecl::{
    AutotuneKey, CubeTuneId,
    tile::Geometry,
    tune::{LocalTuner, local_tuner},
};
use cubek::reduce::{ReduceElements, ReduceKey};
use hashbrown::HashMap;
use serde::{Deserialize, Serialize};

/// Autotune key for standard fused reduction operations: the reduce's own key, as the backend's reduce
/// autotune states it, beside what the trace fuses around it.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct FusedReduceAutotuneKey {
    reduce_key: ReduceKey,
    #[autotune(anchor)]
    fuse_num_reads: usize,
    #[autotune(anchor)]
    fuse_num_writes: usize,
    #[autotune(anchor)]
    fuse_num_ops: usize,
}

/// Run the fused reduce: the routine the backend's reduce autotune elected for the unfused reduce,
/// reading through the trace's read block, then the write block, or the fallback, whichever the
/// autotune measured faster for its key.
pub fn fused_reduce_autotune(
    arg: ReduceOptimizationTuneArg,
    context: &mut Context<CubeFusionHandle>,
) {
    static TUNER: LocalTuner<FusedReduceAutotuneKey, CubeTuneId> = local_tuner!();
    const CANDIDATE: ComposedCandidate =
        ComposedCandidate::new("fused_reduce_fallback", "fused_reduce_tile");

    // Until the backend's reduce autotune has elected a routine for the unfused reduce, the fused launch
    // has nothing to run. The fallback runs alone, outside a round, and its unfused reduce settles
    // that election; a round raced before it would settle the fused key on the fallback for good.
    let reduce_key = reduce_key(&arg.info, &context.tensors);
    if InstalledElector::global()
        .elect_reduce(&arg.info.client, &arg.info.device, &reduce_key)
        .is_none()
    {
        arg.execute_fallback(context);
        return;
    }

    let client = arg.info.client.clone();
    let device = arg.info.device.clone();
    CANDIDATE.execute(
        &TUNER,
        &client,
        &device,
        context,
        ReduceFusedCandidate { arg, reduce_key },
    );
}

/// [`FusedCandidate`] adapter racing a fused tile reduce against its unfused fallback.
struct ReduceFusedCandidate {
    arg: ReduceOptimizationTuneArg,
    reduce_key: ReduceKey,
}

impl FusedCandidate for ReduceFusedCandidate {
    type Key = FusedReduceAutotuneKey;

    fn trace(&self) -> &FuseTrace {
        &self.arg.info.trace
    }

    fn key(&self, _context: &Context<CubeFusionHandle>) -> FusedReduceAutotuneKey {
        // Assume the fusion contains at least a read and a write block.
        let read_block = &self.arg.info.trace.blocks[0];
        let write_block = &self.arg.info.trace.blocks[1];

        FusedReduceAutotuneKey::new(
            self.reduce_key.clone(),
            read_block.reads.len() + write_block.reads.len(),
            read_block.writes.len() + write_block.writes.len(),
            read_block.ops.len() + write_block.ops.len(),
        )
    }

    fn launch_fused(
        &self,
        context: &mut Context<CubeFusionHandle>,
        _target: LaunchTarget,
    ) -> Result<TuneOutput, String> {
        self.arg
            .execute_fused(context)
            .map_err(|error| format!("{error:?}"))
    }

    fn launch_fallback(&self, context: &mut Context<CubeFusionHandle>) -> TuneOutput {
        self.arg.execute_fallback(context)
    }
}

/// The unfused reduce's key, as the backend's reduce autotune states it: the problem the operands
/// state, not the widths they are read at.
///
/// Assumes both the reduce input and output tensors are registered in `tensors`.
fn reduce_key(info: &ReduceOptimizationInfo, tensors: &HashMap<TensorId, TensorIr>) -> ReduceKey {
    let reduce = &info.reduce;
    let input = &tensors[&reduce.op.input.id];
    let out = &tensors[&reduce.op.out.id];
    let key = ReduceKey::stated(
        &Geometry::row_major(&input.shape),
        &Geometry::row_major(&out.shape),
        reduce.axis,
        reduce_operation(reduce.inst),
        ReduceElements {
            input: dtype_to_storage_type(input.dtype),
            accumulator: reduce.acc.into_elem(),
            out: dtype_to_storage_type(out.dtype),
        },
    );
    // The unfused reduce and the fused launch both give cubek scratch, which its key tells apart
    // from a call given none.
    ReduceKey {
        has_workspace: true,
        ..key
    }
}
