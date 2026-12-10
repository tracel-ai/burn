//! Built-in single-Category [`GraphTransformer`](super::GraphTransformer) passes.

use super::{
    FusionGraph, FusionLimits, GraphTransformer, LayoutHint, TransformIdentity, TransformPhase,
};
use crate::tile::{
    AnchoredTileSpec, DestinationChainSpec, RowPipelineRegionSpec, RowStageSpec, StatefulSinkSpec,
    TileAnchor, TileReduceOp, TileRegionSpec,
};
use burn_ir::{
    BaseOperationIr, FloatOperationIr, ModuleOperationIr, NumericOperationIr, OperationIr,
};
use hashbrown::HashMap;

/// `ProblemRewrite` pass identifying single-use reshape/swap-dims adjacent to tile anchors.
pub(crate) struct ReshapeFoldingPass;

impl GraphTransformer for ReshapeFoldingPass {
    fn identity(&self) -> TransformIdentity {
        TransformIdentity {
            name: "reshape_folding",
            phase: TransformPhase::ProblemRewrite,
        }
    }

    fn transform(&self, _graph: &mut FusionGraph<TileRegionSpec>, _limits: &FusionLimits) {
        // Single-use view folding hints are consumed by downstream AutoFusion passes without
        // violating tensor lifetimes.
    }
}

/// `StorageLayout` pass propagating NHWC layout hints across spatial anchors (Conv2d, MaxPool2d,
/// Interpolate).
pub(crate) struct LayoutPropagationPass;

impl GraphTransformer for LayoutPropagationPass {
    fn identity(&self) -> TransformIdentity {
        TransformIdentity {
            name: "layout_propagation",
            phase: TransformPhase::StorageLayout,
        }
    }

    fn transform(&self, graph: &mut FusionGraph<TileRegionSpec>, _limits: &FusionLimits) {
        let mut hints = Vec::new();
        for op in graph.operations() {
            if let OperationIr::Module(module_op) = op {
                match module_op {
                    ModuleOperationIr::Conv2d(desc) => {
                        hints.push((
                            desc.x.id,
                            LayoutHint {
                                permutation: vec![0, 2, 3, 1],
                            },
                        ));
                        hints.push((
                            desc.out.id,
                            LayoutHint {
                                permutation: vec![0, 2, 3, 1],
                            },
                        ));
                    }
                    ModuleOperationIr::MaxPool2d(desc) => {
                        hints.push((
                            desc.x.id,
                            LayoutHint {
                                permutation: vec![0, 2, 3, 1],
                            },
                        ));
                        hints.push((
                            desc.out.id,
                            LayoutHint {
                                permutation: vec![0, 2, 3, 1],
                            },
                        ));
                    }
                    ModuleOperationIr::Interpolate(desc) => {
                        hints.push((
                            desc.x.id,
                            LayoutHint {
                                permutation: vec![0, 2, 3, 1],
                            },
                        ));
                        hints.push((
                            desc.out.id,
                            LayoutHint {
                                permutation: vec![0, 2, 3, 1],
                            },
                        ));
                    }
                    _ => {}
                }
            }
        }
        for (tid, hint) in hints {
            graph.set_layout_hint(tid, hint);
        }
    }
}

/// `AutoFusion` Tier 2B pass contracting co-partitioned multi-reduce + broadcast chains sharing one
/// reduction axis into [`TileRegionSpec::RowPipeline`].
pub(crate) struct RowPipelineFusionPass;

impl GraphTransformer for RowPipelineFusionPass {
    fn identity(&self) -> TransformIdentity {
        TransformIdentity {
            name: "co_partitioned_row_pipeline",
            phase: TransformPhase::AutoFusion,
        }
    }

    fn transform(&self, graph: &mut FusionGraph<TileRegionSpec>, limits: &FusionLimits) {
        let ops = graph.operations().to_vec();
        let n = ops.len();
        let mut i = 0usize;
        while i < n {
            if graph.region_of(i).is_some() {
                i += 1;
                continue;
            }
            let Some((axis, first_op, row_shape)) = classify_reduce(&ops[i]) else {
                i += 1;
                continue;
            };
            let mut stages = vec![RowStageSpec {
                reduce_op_index: i,
                operation: first_op,
                broadcast_op_indices: Vec::new(),
            }];
            let mut members = vec![i];
            let mut j = i + 1;
            while j < n && graph.region_of(j).is_none() {
                if let Some((next_axis, next_op, next_shape)) = classify_reduce(&ops[j]) {
                    if next_axis == axis && next_shape == row_shape {
                        stages.push(RowStageSpec {
                            reduce_op_index: j,
                            operation: next_op,
                            broadcast_op_indices: Vec::new(),
                        });
                        members.push(j);
                        j += 1;
                        continue;
                    }
                    break;
                }
                if is_elemwise(&ops[j]) && members.len() < limits.max_binding_count as usize {
                    stages
                        .last_mut()
                        .expect("at least one stage")
                        .broadcast_op_indices
                        .push(j);
                    members.push(j);
                    j += 1;
                    continue;
                }
                break;
            }

            // Require at least two reductions or a reduction with a post-broadcast elemwise stage.
            let multi_stage =
                stages.len() >= 2 || stages.iter().any(|s| !s.broadcast_op_indices.is_empty());
            if multi_stage && graph.can_fuse_nodes(&members).is_ok() {
                let spec = TileRegionSpec::RowPipeline(RowPipelineRegionSpec {
                    axis,
                    stages,
                    prologue_op_indices: Vec::new(),
                    epilogue_op_indices: Vec::new(),
                    destination: DestinationChainSpec::default(),
                });
                let _ = graph.fuse_region(members, spec);
                i = j;
            } else {
                i += 1;
            }
        }
    }
}

/// `AutoFusion` Tier 1 + Tier 2A pass contracting anchored tile operations (`Matmul`, `Conv`,
/// `Reduce`, `Pool`, `Interpolate`) with adjacent single-use elemwise prologues, epilogues, and
/// compatible stateful reduce destinations into [`TileRegionSpec::Anchored`].
pub(crate) struct AnchoredTileFusionPass;

impl GraphTransformer for AnchoredTileFusionPass {
    fn identity(&self) -> TransformIdentity {
        TransformIdentity {
            name: "anchored_tile_fusion",
            phase: TransformPhase::AutoFusion,
        }
    }

    fn transform(&self, graph: &mut FusionGraph<TileRegionSpec>, limits: &FusionLimits) {
        let ops = graph.operations().to_vec();
        let n = ops.len();
        let mut producers: HashMap<burn_ir::TensorId, usize> = HashMap::new();
        for (idx, op) in ops.iter().enumerate() {
            for t in op.nodes() {
                if matches!(t.status, burn_ir::TensorStatus::NotInit) {
                    producers.insert(t.id, idx);
                }
            }
        }

        for anchor_idx in 0..n {
            if graph.region_of(anchor_idx).is_some() {
                continue;
            }
            let Some(anchor) = classify_anchor(&ops[anchor_idx]) else {
                continue;
            };

            let mut members = vec![anchor_idx];
            let mut prologues = Vec::new();
            let mut epilogues = Vec::new();
            let mut stateful_sink = None;

            // Absorb immediately preceding single-use elemwise producers if hazard-free.
            for t in ops[anchor_idx].nodes() {
                if matches!(t.status, burn_ir::TensorStatus::ReadWrite)
                    && let Some(&prod_idx) = producers.get(&t.id)
                    && graph.region_of(prod_idx).is_none()
                    && is_elemwise(&ops[prod_idx])
                    && !members.contains(&prod_idx)
                    && members.len() < limits.max_binding_count as usize
                {
                    let mut trial = members.clone();
                    trial.push(prod_idx);
                    if graph.can_fuse_nodes(&trial).is_ok() {
                        members = trial;
                        prologues.push(prod_idx);
                    }
                }
            }

            // Absorb following elemwise epilogue ops and an optional Tier 2A Reduce tail.
            let mut next = anchor_idx + 1;
            while next < n
                && graph.region_of(next).is_none()
                && members.len() < limits.max_binding_count as usize
            {
                if is_elemwise(&ops[next]) {
                    let mut trial = members.clone();
                    trial.push(next);
                    if graph.can_fuse_nodes(&trial).is_ok() {
                        members = trial;
                        epilogues.push(next);
                        next += 1;
                        continue;
                    }
                }
                if stateful_sink.is_none()
                    && matches!(anchor, TileAnchor::Matmul | TileAnchor::Conv)
                    && let Some((axis, reduce_op, _)) = classify_reduce(&ops[next])
                {
                    let mut trial = members.clone();
                    trial.push(next);
                    if graph.can_fuse_nodes(&trial).is_ok() {
                        members = trial;
                        stateful_sink = Some(StatefulSinkSpec::Reduce {
                            axis,
                            op: reduce_op,
                        });
                    }
                }
                break;
            }

            if members.len() > 1 {
                let spec = TileRegionSpec::Anchored(AnchoredTileSpec {
                    anchor,
                    anchor_op_index: anchor_idx,
                    prologue_op_indices: prologues,
                    epilogue_op_indices: epilogues.clone(),
                    destination: DestinationChainSpec {
                        has_epilogue: !epilogues.is_empty(),
                        stateful_sink,
                    },
                });
                let _ = graph.fuse_region(members, spec);
            }
        }
    }
}

/// `AutoFusion` cleanup pass contracting remaining contiguous elemwise operations into
/// [`TileRegionSpec::Elemwise`].
pub(crate) struct ElemwiseFusionPass;

impl GraphTransformer for ElemwiseFusionPass {
    fn identity(&self) -> TransformIdentity {
        TransformIdentity {
            name: "elemwise_fusion",
            phase: TransformPhase::AutoFusion,
        }
    }

    fn transform(&self, graph: &mut FusionGraph<TileRegionSpec>, limits: &FusionLimits) {
        let ops = graph.operations().to_vec();
        let n = ops.len();
        let mut i = 0usize;
        while i < n {
            if graph.region_of(i).is_some() || !is_elemwise(&ops[i]) {
                i += 1;
                continue;
            }
            let mut members = vec![i];
            let mut j = i + 1;
            while j < n
                && graph.region_of(j).is_none()
                && is_elemwise(&ops[j])
                && members.len() < limits.max_binding_count as usize
            {
                let mut trial = members.clone();
                trial.push(j);
                if graph.can_fuse_nodes(&trial).is_ok() {
                    members = trial;
                    j += 1;
                } else {
                    break;
                }
            }
            if members.len() > 1 {
                let spec = TileRegionSpec::Elemwise {
                    op_indices: members.clone(),
                };
                let _ = graph.fuse_region(members, spec);
            }
            i = j;
        }
    }
}

fn classify_anchor(op: &OperationIr) -> Option<TileAnchor> {
    match op {
        OperationIr::Float(_, FloatOperationIr::Matmul(_)) => Some(TileAnchor::Matmul),
        OperationIr::Module(ModuleOperationIr::Conv2d(_)) => Some(TileAnchor::Conv),
        OperationIr::Module(ModuleOperationIr::MaxPool2d(_)) => Some(TileAnchor::Pool),
        OperationIr::Module(ModuleOperationIr::Interpolate(_)) => Some(TileAnchor::Interpolate),
        other if classify_reduce(other).is_some() => Some(TileAnchor::Reduce),
        _ => None,
    }
}

fn classify_reduce(op: &OperationIr) -> Option<(usize, TileReduceOp, Vec<usize>)> {
    match op {
        OperationIr::NumericFloat(_, num) => match num {
            NumericOperationIr::SumDim(desc) => {
                Some((desc.axis, TileReduceOp::Sum, desc.input.shape.to_vec()))
            }
            NumericOperationIr::MeanDim(desc) => {
                Some((desc.axis, TileReduceOp::Mean, desc.input.shape.to_vec()))
            }
            NumericOperationIr::ProdDim(desc) => {
                Some((desc.axis, TileReduceOp::Prod, desc.input.shape.to_vec()))
            }
            NumericOperationIr::MaxDim(desc) => {
                Some((desc.axis, TileReduceOp::Max, desc.input.shape.to_vec()))
            }
            NumericOperationIr::MinDim(desc) => {
                Some((desc.axis, TileReduceOp::Min, desc.input.shape.to_vec()))
            }
            NumericOperationIr::MaxAbsDim(desc) => {
                Some((desc.axis, TileReduceOp::MaxAbs, desc.input.shape.to_vec()))
            }
            _ => None,
        },
        _ => None,
    }
}

fn is_elemwise(op: &OperationIr) -> bool {
    match op {
        OperationIr::BaseFloat(
            BaseOperationIr::Cast(_)
            | BaseOperationIr::Equal(_)
            | BaseOperationIr::MaskWhere(_)
            | BaseOperationIr::MaskFill(_),
        ) => true,
        OperationIr::NumericFloat(_, num) => matches!(
            num,
            NumericOperationIr::Add(_)
                | NumericOperationIr::AddScalar(_)
                | NumericOperationIr::Sub(_)
                | NumericOperationIr::SubScalar(_)
                | NumericOperationIr::Mul(_)
                | NumericOperationIr::MulScalar(_)
                | NumericOperationIr::Div(_)
                | NumericOperationIr::DivScalar(_)
                | NumericOperationIr::Abs(_)
                | NumericOperationIr::Neg(_)
                | NumericOperationIr::PowiScalar(_)
                | NumericOperationIr::Clamp(_)
                | NumericOperationIr::ClampMax(_)
                | NumericOperationIr::ClampMin(_)
                | NumericOperationIr::Lower(_)
                | NumericOperationIr::LowerElem(_)
                | NumericOperationIr::Greater(_)
                | NumericOperationIr::GreaterElem(_)
        ),
        OperationIr::Float(_, fl) => matches!(
            fl,
            FloatOperationIr::Exp(_)
                | FloatOperationIr::Log(_)
                | FloatOperationIr::Log1p(_)
                | FloatOperationIr::Sqrt(_)
                | FloatOperationIr::Sin(_)
                | FloatOperationIr::Cos(_)
                | FloatOperationIr::Tanh(_)
                | FloatOperationIr::Erf(_)
                | FloatOperationIr::Recip(_)
                | FloatOperationIr::Powf(_)
                | FloatOperationIr::PowfScalar(_)
        ),
        _ => false,
    }
}
