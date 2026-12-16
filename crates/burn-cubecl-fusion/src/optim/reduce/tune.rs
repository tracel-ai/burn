//! Compositional reduction autotune wrapper in `burn-cubecl-fusion`.

use super::optimization::ReduceOptimizationTuneArg;
use crate::CubeFusionHandle;
use burn_fusion::stream::Context;

/// Execute a fused reduction optimization through its compositional fallback path.
pub fn fused_reduce_autotune(
    arg: ReduceOptimizationTuneArg,
    context: &mut Context<CubeFusionHandle>,
) {
    arg.execute_fallback(context);
}
