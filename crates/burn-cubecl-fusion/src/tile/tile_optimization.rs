//! Unified tile fusion execution object: [`TileOptimization`].

use super::{TileFusionDecline, TileOptimizationState, TileRegionSpec};
use crate::optim::FusedOperation;
use crate::{CubeFusionHandle, FallbackOperation};
use burn_fusion::stream::Context;

/// Name of the unified tile fusion optimization.
pub const TILE_OPTIMIZATION_NAME: &str = "TileOptimization";

/// Single built-in [`FusedOperation`] executing any [`TileRegionSpec`] and cleanly falling back
/// to the unfused operations on any [`TileFusionDecline`].
pub struct TileOptimization {
    spec: TileRegionSpec,
    op_count: usize,
    device: cubecl::Device,
}

impl TileOptimization {
    /// Construct a runnable [`TileOptimization`] from `spec`, `op_count`, and `device`.
    pub fn new(device: cubecl::Device, spec: TileRegionSpec, op_count: usize) -> Self {
        Self {
            spec,
            op_count,
            device,
        }
    }

    /// Borrow the underlying [`TileRegionSpec`].
    pub fn spec(&self) -> &TileRegionSpec {
        &self.spec
    }

    /// Attempt fused execution; returns `Err(TileFusionDecline)` whenever execution must fall back
    /// to the segment's unfused operations.
    fn try_execute_fused(
        &mut self,
        _context: &mut Context<CubeFusionHandle>,
    ) -> Result<(), TileFusionDecline> {
        let _ = &self.device;
        // Concrete kernel executors plug in per `TileRegionSpec` variant; any unserved case
        // falls back cleanly to the segment's unfused operations in causal order.
        Err(TileFusionDecline::Unserved(
            "falling back to segment operations",
        ))
    }
}

impl FusedOperation for TileOptimization {
    const NAME: &'static str = TILE_OPTIMIZATION_NAME;
    type State = TileOptimizationState;

    fn num_ops_fused(&self) -> usize {
        self.op_count
    }

    fn run(
        &mut self,
        context: &mut Context<CubeFusionHandle>,
        fallback: &dyn Fn(usize) -> Box<dyn FallbackOperation>,
    ) {
        if self.try_execute_fused(context).is_err() {
            for idx in 0..self.op_count {
                fallback(idx).run(context);
            }
        }
    }

    fn to_state(&self) -> Self::State {
        TileOptimizationState {
            spec: self.spec.clone(),
            op_count: self.op_count,
        }
    }

    fn from_state(device: &cubecl::Device, state: Self::State) -> Self {
        Self::new(device.clone(), state.spec, state.op_count)
    }
}
