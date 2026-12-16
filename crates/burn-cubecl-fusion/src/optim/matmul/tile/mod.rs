//! Compositional matmul fusion entrypoint in `burn-cubecl-fusion`.

use super::optimization::MatmulOptimizationTuneArg;
use crate::CubeFusionHandle;
use burn_fusion::stream::Context;

/// Execute the matmul optimization cleanly through its compositional fallback trace.
pub(crate) fn execute(arg: MatmulOptimizationTuneArg, context: &mut Context<CubeFusionHandle>) {
    let _ = arg.execute_fallback(context);
}
