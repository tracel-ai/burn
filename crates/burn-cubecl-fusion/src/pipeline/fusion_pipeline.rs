//! Phase-ordered [`GraphTransformer`] execution pipeline: [`FusionPipeline`].

use super::passes::{
    AnchoredTileFusionPass, ElemwiseFusionPass, LayoutPropagationPass, ReshapeFoldingPass,
    RowPipelineFusionPass,
};
use super::{FusionGraph, FusionLimits, GraphTransformer, LoweredStep};
use crate::tile::TileRegionSpec;
use burn_ir::OperationIr;

/// Executes registered [`GraphTransformer`] passes deterministically in
/// [`TransformPhase`](super::TransformPhase) order (`ProblemRewrite` -> `StorageLayout` ->
/// `AutoFusion` -> `Custom`) over a [`FusionGraph<TileRegionSpec>`].
pub struct FusionPipeline {
    transformers: Vec<Box<dyn GraphTransformer>>,
    limits: FusionLimits,
}

impl FusionPipeline {
    /// Construct a pipeline from `transformers`, sorting them stably by
    /// [`TransformPhase`](super::TransformPhase).
    pub fn new(mut transformers: Vec<Box<dyn GraphTransformer>>, limits: FusionLimits) -> Self {
        transformers.sort_by_key(|t| t.identity().phase);
        Self {
            transformers,
            limits,
        }
    }

    /// Construct the default built-in pipeline (`ReshapeFolding` -> `LayoutPropagation` ->
    /// `RowPipelineFusion` -> `AnchoredTileFusion` -> `ElemwiseFusion`).
    pub fn default_passes(limits: FusionLimits) -> Self {
        Self::new(
            vec![
                Box::new(ReshapeFoldingPass),
                Box::new(LayoutPropagationPass),
                Box::new(RowPipelineFusionPass),
                Box::new(AnchoredTileFusionPass),
                Box::new(ElemwiseFusionPass),
            ],
            limits,
        )
    }

    /// Run all passes over `operations` and return the resulting [`FusionGraph`] and lowered
    /// execution steps.
    pub fn optimize(
        &self,
        operations: &[OperationIr],
    ) -> (
        FusionGraph<TileRegionSpec>,
        Vec<LoweredStep<TileRegionSpec>>,
    ) {
        let mut graph = FusionGraph::new(operations);
        for transformer in &self.transformers {
            transformer.transform(&mut graph, &self.limits);
        }
        let lowered = graph.lower();
        (graph, lowered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{TransformIdentity, TransformPhase};
    use burn_ir::{FloatOperationIr, TensorId, TensorIr, TensorStatus, UnaryOpIr};
    use burn_std::{DType, Shape};
    use std::sync::{Arc, Mutex};

    struct RecordingPass {
        id: TransformIdentity,
        log: Arc<Mutex<Vec<&'static str>>>,
    }

    impl GraphTransformer for RecordingPass {
        fn identity(&self) -> TransformIdentity {
            self.id
        }

        fn transform(&self, _graph: &mut FusionGraph<TileRegionSpec>, _limits: &FusionLimits) {
            self.log.lock().unwrap().push(self.id.name);
        }
    }

    #[test]
    fn pipeline_phase_ordering_and_composition() {
        let log = Arc::new(Mutex::new(Vec::new()));
        // Intentionally register out of phase order.
        let pipeline = FusionPipeline::new(
            vec![
                Box::new(RecordingPass {
                    id: TransformIdentity {
                        name: "custom_ext",
                        phase: TransformPhase::Custom,
                    },
                    log: log.clone(),
                }),
                Box::new(RecordingPass {
                    id: TransformIdentity {
                        name: "auto_fuse",
                        phase: TransformPhase::AutoFusion,
                    },
                    log: log.clone(),
                }),
                Box::new(RecordingPass {
                    id: TransformIdentity {
                        name: "layout_prop",
                        phase: TransformPhase::StorageLayout,
                    },
                    log: log.clone(),
                }),
                Box::new(RecordingPass {
                    id: TransformIdentity {
                        name: "rewrite",
                        phase: TransformPhase::ProblemRewrite,
                    },
                    log: log.clone(),
                }),
            ],
            FusionLimits::default(),
        );

        let ops = vec![OperationIr::Float(
            DType::F32,
            FloatOperationIr::Exp(UnaryOpIr {
                input: TensorIr {
                    id: TensorId::new(1),
                    shape: Shape::from([4, 8]),
                    status: TensorStatus::ReadOnly,
                    dtype: DType::F32,
                },
                out: TensorIr {
                    id: TensorId::new(2),
                    shape: Shape::from([4, 8]),
                    status: TensorStatus::NotInit,
                    dtype: DType::F32,
                },
            }),
        )];

        let (_graph, lowered) = pipeline.optimize(&ops);
        assert_eq!(lowered.len(), 1);
        assert_eq!(
            *log.lock().unwrap(),
            vec!["rewrite", "layout_prop", "auto_fuse", "custom_ext"]
        );
    }
}
