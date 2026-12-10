//! Single-launch co-partitioned [`RowPipeline`](cubek::reduce::kernels::RowPipeline) execution
//! for compatible [`ReduceBroadcastedOptimization`](super::ReduceBroadcastedOptimization) chains
//! (Softmax, LayerNorm, RMSNorm, and arbitrary single-input broadcast-reduce compositions).

use crate::CubeFusionHandle;
use crate::base::strides_dyn_rank;
use crate::engine::codegen::ir::{FuseArg, FuseOp};
use crate::engine::tile::{
    DirectRowBufferOperand, DirectRowBufferSink, RowExprOp, RowExprProgram, TraceRowStageOperand,
    TraceRowStageProgram,
};
use crate::engine::trace::{FuseTrace, RegisterTensor};
use crate::optim::reduce::ReduceInstruction;
use crate::optim::reduce_broadcasted::ReduceBlockOptimInfo;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_fusion::stream::{Context, ScalarId};
use burn_ir::{ScalarIr, TensorId, TensorStatus};
use burn_std::DType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Decline, TileLaunchReceiver, TileLauncher};
use cubek::microkernel::reduce::ReduceOperation;
use cubek::reduce::kernels::{
    ReduceElements, RowPipeline, RowPipelineProblem, RowPipelineStrategy,
};
use cubek::std::Hardware;
use hashbrown::HashMap;

/// Symbolically evaluated slot tables for a single `FuseBlock`.
struct EvalBlockSlots {
    locals: HashMap<usize, usize>,
    multi_block_locals: HashMap<usize, usize>,
    outputs: HashMap<usize, usize>,
}

/// Symbolic SSA expression builder accumulating operations across all blocks of a
/// `ReduceBroadcasted` chain.
struct ExprBuilder {
    row_shape: Vec<usize>,
    row_axis: usize,
    ops: Vec<RowExprOp>,
    scalars: Vec<f32>,
    /// External 1D column-aligned broadcast weights `(rel_id, weight_axis)`.
    col_weights: Vec<(TensorId, usize)>,
    tensor_expr: HashMap<TensorId, usize>,
    /// Last observed `TensorStatus` for every relative tensor id referenced inside the chain.
    last_status: HashMap<TensorId, TensorStatus>,
    /// Relative tensor ids produced by blocks in this chain.
    produced: Vec<TensorId>,
    /// The single external row input tensor id (not produced by any earlier block in the chain).
    root_input: Option<TensorId>,
    root_input_slot: Option<usize>,
}

/// If `weight_shape` right-aligned against `row_shape` broadcasts purely along every axis except
/// `row_axis` (where it has length `row_shape[row_axis]`), returns the physical axis index inside
/// `weight_shape` corresponding to `row_axis`.
fn col_aligned_broadcast_axis(
    weight_shape: &[usize],
    row_shape: &[usize],
    row_axis: usize,
) -> Option<usize> {
    if weight_shape.is_empty() || weight_shape.len() > row_shape.len() {
        return None;
    }
    let row_len = *row_shape.get(row_axis)?;
    if row_len == 0 {
        return None;
    }
    let pad = row_shape.len() - weight_shape.len();
    if row_axis < pad {
        return None;
    }
    let w_axis = row_axis - pad;
    for (i, &dim) in weight_shape.iter().enumerate() {
        if i == w_axis {
            if dim != row_len {
                return None;
            }
        } else if dim != 1 {
            return None;
        }
    }
    Some(w_axis)
}

impl ExprBuilder {
    fn new(row_shape: Vec<usize>, row_axis: usize) -> Self {
        Self {
            row_shape,
            row_axis,
            ops: Vec::new(),
            scalars: Vec::new(),
            col_weights: Vec::new(),
            tensor_expr: HashMap::new(),
            last_status: HashMap::new(),
            produced: Vec::new(),
            root_input: None,
            root_input_slot: None,
        }
    }

    fn push_op(&mut self, op: RowExprOp) -> usize {
        let slot = self.ops.len();
        self.ops.push(op);
        slot
    }

    fn load_root_input(&mut self, tid: TensorId) -> Option<usize> {
        match self.root_input {
            Some(existing) if existing == tid => self.root_input_slot,
            Some(_) => None, // Second distinct external row tensor -> fall back to multi-block.
            None => {
                let slot = self.push_op(RowExprOp::LoadInput);
                self.root_input = Some(tid);
                self.root_input_slot = Some(slot);
                self.tensor_expr.insert(tid, slot);
                Some(slot)
            }
        }
    }

    fn resolve_tensor(
        &mut self,
        tid: TensorId,
        status: TensorStatus,
        context: &Context<CubeFusionHandle>,
    ) -> Option<usize> {
        self.last_status.insert(tid, status);
        if let Some(&slot) = self.tensor_expr.get(&tid) {
            return Some(slot);
        }
        let global = context.tensors.get(&tid)?;
        if global.shape.as_slice() == self.row_shape.as_slice() {
            return self.load_root_input(tid);
        }
        if global.dtype == DType::F32
            && let Some(w_axis) =
                col_aligned_broadcast_axis(global.shape.as_slice(), &self.row_shape, self.row_axis)
        {
            let w_idx = self.col_weights.len();
            self.col_weights.push((tid, w_axis));
            let slot = self.push_op(RowExprOp::LoadColWeight(w_idx));
            self.tensor_expr.insert(tid, slot);
            return Some(slot);
        }
        None
    }

    fn resolve_scalar(
        &mut self,
        trace: &FuseTrace,
        pos: usize,
        context: &Context<CubeFusionHandle>,
    ) -> Option<usize> {
        let &(_ty, id) = trace.resources.scalars.get(pos)?;
        let val = match context.scalars.get(&ScalarId { value: id })? {
            ScalarIr::Float(v) => *v as f32,
            ScalarIr::Int(v) => *v as f32,
            ScalarIr::UInt(v) => *v as f32,
            ScalarIr::Bool(v) => {
                if *v {
                    1.0
                } else {
                    0.0
                }
            }
        };
        let scalar_idx = self.scalars.len();
        self.scalars.push(val);
        Some(self.push_op(RowExprOp::LoadScalar(scalar_idx)))
    }

    /// Evaluate a single-block `FuseTrace` symbolically into `self`, updating `self.tensor_expr`
    /// for every written output tensor and returning its evaluated slot tables.
    fn eval_trace_block(
        &mut self,
        trace: &FuseTrace,
        context: &Context<CubeFusionHandle>,
        mut locals: HashMap<usize, usize>,
        mut inputs_override: HashMap<usize, usize>,
    ) -> Option<EvalBlockSlots> {
        let blocks_ok = trace.blocks.len() == 1
            || (trace.blocks.len() == 2
                && trace.blocks[1].ops.is_empty()
                && trace.blocks[1].writes.is_empty());
        if !blocks_ok
            || !trace.resources.views.is_empty()
            || !trace.resources.indexed.is_empty()
            || !trace.resources.buffers.is_empty()
        {
            return None;
        }
        for &dropped_id in &trace.resources.dropped {
            self.last_status.insert(dropped_id, TensorStatus::ReadWrite);
        }
        let block = &trace.blocks[0];

        // Resolve all registered inputs for this trace.
        for (pos, reg) in trace.resources.inputs.iter().enumerate() {
            let RegisterTensor::Normal(ir, _) = reg else {
                return None;
            };
            if inputs_override.contains_key(&pos) {
                self.last_status.insert(ir.id, ir.status);
                continue;
            }
            let slot = self.resolve_tensor(ir.id, ir.status, context)?;
            inputs_override.insert(pos, slot);
        }

        let mut multi_block_locals: HashMap<usize, usize> = HashMap::new();
        let mut output_slots: HashMap<usize, usize> = HashMap::new();

        // Execute block reads + ops + writes in order.
        let all_ops = block
            .reads
            .values()
            .flat_map(|ops| ops.iter())
            .chain(block.ops.iter())
            .chain(block.writes.values().flat_map(|ops| ops.iter()));

        for op in all_ops {
            let (out_arg, res_slot) =
                self.eval_fuse_op(op, trace, context, &locals, &inputs_override, &output_slots)?;
            match out_arg {
                FuseArg::BlockLocal { pos, .. } => {
                    locals.insert(*pos, res_slot);
                }
                FuseArg::MultiBlockLocal(mpos, _) | FuseArg::MultiBlockGlobal(mpos, _) => {
                    multi_block_locals.insert(mpos.block_local_pos, res_slot);
                }
                FuseArg::Output(pos, ..) => {
                    output_slots.insert(*pos, res_slot);
                    if let Some(tid) = trace.resources.outputs.get_id(*pos) {
                        self.tensor_expr.insert(tid, res_slot);
                        if !self.produced.contains(&tid) {
                            self.produced.push(tid);
                        }
                    }
                }
                FuseArg::Input(pos, ..) => {
                    inputs_override.insert(*pos, res_slot);
                }
                _ => return None,
            }
        }

        Some(EvalBlockSlots {
            locals,
            multi_block_locals,
            outputs: output_slots,
        })
    }

    fn resolve_arg(
        &mut self,
        arg: &FuseArg,
        trace: &FuseTrace,
        context: &Context<CubeFusionHandle>,
        locals: &HashMap<usize, usize>,
        inputs: &HashMap<usize, usize>,
        outputs: &HashMap<usize, usize>,
    ) -> Option<usize> {
        match arg {
            FuseArg::Input(pos, ..) => inputs.get(pos).copied(),
            FuseArg::BlockLocal { pos, .. } => locals.get(pos).copied(),
            FuseArg::Output(pos, ..) => outputs.get(pos).copied(),
            FuseArg::Scalar(pos, _) => self.resolve_scalar(trace, *pos, context),
            FuseArg::Literal(val, _) => {
                let scalar_idx = self.scalars.len();
                self.scalars.push(*val as f32);
                Some(self.push_op(RowExprOp::LoadScalar(scalar_idx)))
            }
            _ => None,
        }
    }

    fn eval_fuse_op<'a>(
        &mut self,
        op: &'a FuseOp,
        trace: &FuseTrace,
        context: &Context<CubeFusionHandle>,
        locals: &HashMap<usize, usize>,
        inputs: &HashMap<usize, usize>,
        outputs: &HashMap<usize, usize>,
    ) -> Option<(&'a FuseArg, usize)> {
        match op {
            FuseOp::Assign(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, s))
            }
            FuseOp::Add(b) => {
                let l = self.resolve_arg(&b.lhs, trace, context, locals, inputs, outputs)?;
                let r = self.resolve_arg(&b.rhs, trace, context, locals, inputs, outputs)?;
                Some((&b.out, self.push_op(RowExprOp::Add(l, r))))
            }
            FuseOp::Sub(b) => {
                let l = self.resolve_arg(&b.lhs, trace, context, locals, inputs, outputs)?;
                let r = self.resolve_arg(&b.rhs, trace, context, locals, inputs, outputs)?;
                Some((&b.out, self.push_op(RowExprOp::Sub(l, r))))
            }
            FuseOp::Mul(b) => {
                let l = self.resolve_arg(&b.lhs, trace, context, locals, inputs, outputs)?;
                let r = self.resolve_arg(&b.rhs, trace, context, locals, inputs, outputs)?;
                Some((&b.out, self.push_op(RowExprOp::Mul(l, r))))
            }
            FuseOp::Div(b) => {
                let l = self.resolve_arg(&b.lhs, trace, context, locals, inputs, outputs)?;
                let r = self.resolve_arg(&b.rhs, trace, context, locals, inputs, outputs)?;
                Some((&b.out, self.push_op(RowExprOp::Div(l, r))))
            }
            FuseOp::Powf(b) => {
                let l = self.resolve_arg(&b.lhs, trace, context, locals, inputs, outputs)?;
                let r = self.resolve_arg(&b.rhs, trace, context, locals, inputs, outputs)?;
                Some((&b.out, self.push_op(RowExprOp::Powf(l, r))))
            }
            FuseOp::Abs(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Abs(s))))
            }
            FuseOp::Exp(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Exp(s))))
            }
            FuseOp::Log(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Log(s))))
            }
            FuseOp::Log1p(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Log1p(s))))
            }
            FuseOp::Sqrt(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Sqrt(s))))
            }
            FuseOp::Recip(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Recip(s))))
            }
            FuseOp::Tanh(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Tanh(s))))
            }
            FuseOp::Sin(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Sin(s))))
            }
            FuseOp::Cos(u) => {
                let s = self.resolve_arg(&u.input, trace, context, locals, inputs, outputs)?;
                Some((&u.out, self.push_op(RowExprOp::Cos(s))))
            }
            _ => None,
        }
    }

    /// Extract a minimal self-contained [`RowExprProgram`] computing `target_slot`.
    fn extract_program(&self, target_slot: usize) -> RowExprProgram {
        let mut needed = vec![false; self.ops.len()];
        let mut stack = vec![target_slot];
        while let Some(s) = stack.pop() {
            if needed[s] {
                continue;
            }
            needed[s] = true;
            match self.ops[s] {
                RowExprOp::LoadInput
                | RowExprOp::LoadReduced(_)
                | RowExprOp::LoadScalar(_)
                | RowExprOp::LoadColWeight(_) => {}
                RowExprOp::Add(l, r)
                | RowExprOp::Sub(l, r)
                | RowExprOp::Mul(l, r)
                | RowExprOp::Div(l, r)
                | RowExprOp::Powf(l, r) => {
                    stack.push(l);
                    stack.push(r);
                }
                RowExprOp::Neg(a)
                | RowExprOp::Abs(a)
                | RowExprOp::Exp(a)
                | RowExprOp::Log(a)
                | RowExprOp::Log1p(a)
                | RowExprOp::Sqrt(a)
                | RowExprOp::Recip(a)
                | RowExprOp::Tanh(a)
                | RowExprOp::Sin(a)
                | RowExprOp::Cos(a) => {
                    stack.push(a);
                }
            }
        }

        let mut remap = vec![usize::MAX; self.ops.len()];
        let mut ops = Vec::new();
        for (old_idx, &is_needed) in needed.iter().enumerate() {
            if !is_needed {
                continue;
            }
            let mapped = match self.ops[old_idx] {
                RowExprOp::LoadInput => RowExprOp::LoadInput,
                RowExprOp::LoadReduced(st) => RowExprOp::LoadReduced(st),
                RowExprOp::LoadScalar(idx) => RowExprOp::LoadScalar(idx),
                RowExprOp::LoadColWeight(idx) => RowExprOp::LoadColWeight(idx),
                RowExprOp::Add(l, r) => RowExprOp::Add(remap[l], remap[r]),
                RowExprOp::Sub(l, r) => RowExprOp::Sub(remap[l], remap[r]),
                RowExprOp::Mul(l, r) => RowExprOp::Mul(remap[l], remap[r]),
                RowExprOp::Div(l, r) => RowExprOp::Div(remap[l], remap[r]),
                RowExprOp::Powf(l, r) => RowExprOp::Powf(remap[l], remap[r]),
                RowExprOp::Neg(a) => RowExprOp::Neg(remap[a]),
                RowExprOp::Abs(a) => RowExprOp::Abs(remap[a]),
                RowExprOp::Exp(a) => RowExprOp::Exp(remap[a]),
                RowExprOp::Log(a) => RowExprOp::Log(remap[a]),
                RowExprOp::Log1p(a) => RowExprOp::Log1p(remap[a]),
                RowExprOp::Sqrt(a) => RowExprOp::Sqrt(remap[a]),
                RowExprOp::Recip(a) => RowExprOp::Recip(remap[a]),
                RowExprOp::Tanh(a) => RowExprOp::Tanh(remap[a]),
                RowExprOp::Sin(a) => RowExprOp::Sin(remap[a]),
                RowExprOp::Cos(a) => RowExprOp::Cos(remap[a]),
            };
            remap[old_idx] = ops.len();
            ops.push(mapped);
        }

        RowExprProgram {
            ops,
            result_slot: remap[target_slot],
        }
    }
}

fn value_reduce_op(inst: ReduceInstruction) -> Option<ReduceOperation> {
    match inst {
        ReduceInstruction::Sum => Some(ReduceOperation::Sum),
        ReduceInstruction::Mean => Some(ReduceOperation::Mean),
        ReduceInstruction::Prod => Some(ReduceOperation::Prod),
        ReduceInstruction::Max => Some(ReduceOperation::Max),
        ReduceInstruction::Min => Some(ReduceOperation::Min),
        ReduceInstruction::MaxAbs => Some(ReduceOperation::MaxAbs),
        ReduceInstruction::ArgMax
        | ReduceInstruction::ArgMin
        | ReduceInstruction::Any
        | ReduceInstruction::All => None,
    }
}

fn is_supported_float_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16 | DType::Flex32)
}

struct DirectRowReceiver {
    out_arg: cubecl::prelude::TensorArg,
}

impl TileLaunchReceiver for DirectRowReceiver {
    type Output = Result<(), Decline>;

    fn receive<L: TileLauncher>(self, launcher: Result<L, Decline>) -> Self::Output {
        let launcher = launcher?;
        launcher.launch_into::<DirectRowBufferSink>(|sink| DirectRowBufferOperand {
            values: self.out_arg,
            sink,
        })
    }
}

/// Attempt to execute `blocks` in a single co-partitioned [`RowPipeline`] GPU kernel launch.
///
/// Returns `true` if executed (with `context` updated atomically) or `false` if the chain is not
/// eligible or declined, leaving `context` completely untouched for the multi-block fallback.
pub(super) fn try_execute_row_pipeline(
    blocks: &[ReduceBlockOptimInfo],
    context: &mut Context<CubeFusionHandle>,
) -> bool {
    try_execute_row_pipeline_inner(blocks, context).is_ok()
}

fn try_execute_row_pipeline_inner(
    blocks: &[ReduceBlockOptimInfo],
    context: &mut Context<CubeFusionHandle>,
) -> Result<(), String> {
    let Some((last_block, prefix_blocks)) = blocks.split_last() else {
        return Err("empty blocks".into());
    };
    if prefix_blocks.is_empty() {
        return Err("single block".into());
    }
    let ReduceBlockOptimInfo::Elemwise(final_elemwise) = last_block else {
        return Err("last block not elemwise".into());
    };

    let ReduceBlockOptimInfo::Reduce(first_info) = &prefix_blocks[0] else {
        return Err("prefix block 0 not reduce".into());
    };
    let row_axis = first_info.reduce.axis;
    let Some(first_in_global) = context.tensors.get(&first_info.reduce.op.input.id) else {
        return Err("missing first reduce input tensor".into());
    };
    let row_shape: Vec<usize> = first_in_global.shape.to_vec();

    let mut builder = ExprBuilder::new(row_shape, row_axis);
    let mut operations = Vec::with_capacity(prefix_blocks.len());
    let mut stage_programs = Vec::with_capacity(prefix_blocks.len());
    let mut common_axis: Option<usize> = None;
    let mut client_ref: Option<&cubecl::client::Client> = None;

    for (stage_idx, block) in prefix_blocks.iter().enumerate() {
        let ReduceBlockOptimInfo::Reduce(info) = block else {
            return Err(format!("prefix block {stage_idx} not reduce"));
        };
        let Some(reduce_op) = value_reduce_op(info.reduce.inst) else {
            return Err(format!("unsupported reduce inst {:?}", info.reduce.inst));
        };
        if let Some(ax) = common_axis {
            if info.reduce.axis != ax {
                return Err(format!("axis mismatch {} vs {ax}", info.reduce.axis));
            }
        } else {
            common_axis = Some(info.reduce.axis);
            client_ref = Some(&info.client);
        }

        // Evaluate read block preceding this reduction.
        let Some(read_slots) =
            builder.eval_trace_block(&info.trace_read, context, HashMap::new(), HashMap::new())
        else {
            return Err(format!(
                "eval_trace_block failed on stage {stage_idx} read: blocks={} views={} indexed={} buffers={} ops={:?}",
                info.trace_read.blocks.len(),
                info.trace_read.resources.views.len(),
                info.trace_read.resources.indexed.len(),
                info.trace_read.resources.buffers.len(),
                info.trace_read.blocks.first().map(|b| &b.ops),
            ));
        };

        // Determine the expression fed into this reduction stage.
        let stage_input_slot = match &info.reduce.input {
            FuseArg::BlockLocal { pos, .. } => read_slots.locals.get(pos).copied(),
            FuseArg::MultiBlockLocal(mpos, _) | FuseArg::MultiBlockGlobal(mpos, _)
                if mpos.block_pos == 0 =>
            {
                read_slots
                    .multi_block_locals
                    .get(&mpos.block_local_pos)
                    .or_else(|| read_slots.locals.get(&mpos.block_local_pos))
                    .copied()
            }
            FuseArg::Output(pos, ..) => read_slots.outputs.get(pos).copied(),
            FuseArg::Input(pos, ..) => info
                .trace_read
                .resources
                .inputs
                .get_id(*pos)
                .and_then(|tid| builder.tensor_expr.get(&tid).copied()),
            _ => None,
        };
        let Some(stage_input_slot) = stage_input_slot else {
            return Err(format!(
                "missing stage_input_slot on stage {stage_idx}: reduce.input={:?}, locals={:?}, read_outputs={:?}, tensor_expr={:?}",
                info.reduce.input, read_slots.locals, read_slots.outputs, builder.tensor_expr
            ));
        };

        // Mark reduce's input tensor as consumed according to op.input.status.
        builder
            .last_status
            .insert(info.reduce.op.input.id, info.reduce.op.input.status);

        stage_programs.push(builder.extract_program(stage_input_slot));
        operations.push(reduce_op);

        // Bind the reduction's output tensor to `LoadReduced(stage_idx)`.
        let reduced_slot = builder.push_op(RowExprOp::LoadReduced(stage_idx));
        let reduce_out_id = info.reduce.op.out.id;
        builder.tensor_expr.insert(reduce_out_id, reduced_slot);
        if !builder.produced.contains(&reduce_out_id) {
            builder.produced.push(reduce_out_id);
        }

        // If the reduce block also fused scalar post-reduce writes, replay them symbolically.
        if !info.trace_write_fallback.blocks.is_empty()
            && !info.trace_write_fallback.blocks[0].ops.is_empty()
        {
            let mut override_inputs = HashMap::new();
            if let Some(pos) = info
                .trace_write_fallback
                .resources
                .inputs
                .get_index(reduce_out_id)
            {
                override_inputs.insert(pos, reduced_slot);
            }
            if builder
                .eval_trace_block(
                    &info.trace_write_fallback,
                    context,
                    HashMap::new(),
                    override_inputs,
                )
                .is_none()
            {
                return Err(format!(
                    "eval_trace_block failed on stage {stage_idx} write_fallback: ops={:?}",
                    info.trace_write_fallback.blocks.first().map(|b| &b.ops)
                ));
            }
        }
    }

    // Evaluate the final broadcast elemwise block.
    if final_elemwise.trace.resources.outputs.len() != 1 {
        return Err(format!(
            "final outputs len = {}",
            final_elemwise.trace.resources.outputs.len()
        ));
    }
    let Some(final_slots) = builder.eval_trace_block(
        &final_elemwise.trace,
        context,
        HashMap::new(),
        HashMap::new(),
    ) else {
        return Err(format!(
            "eval_trace_block failed on final_elemwise: ops={:?}",
            final_elemwise.trace.blocks.first().map(|b| &b.ops)
        ));
    };
    let Some(&finish_slot) = final_slots.outputs.get(&0) else {
        return Err("missing final output slot 0".into());
    };
    let Some(final_out_rel_id) = final_elemwise.trace.resources.outputs.get_id(0) else {
        return Err("missing final output rel id 0".into());
    };

    // Every intermediate tensor produced before `final_out_rel_id` must be freed (ReadWrite) at
    // its last use inside this chain so nothing outside depends on an unmaterialized buffer.
    for &prod_id in &builder.produced {
        if prod_id == final_out_rel_id {
            continue;
        }
        if !matches!(
            builder.last_status.get(&prod_id),
            Some(TensorStatus::ReadWrite)
        ) {
            return Err(format!(
                "intermediate {:?} status = {:?} (not ReadWrite)",
                prod_id,
                builder.last_status.get(&prod_id)
            ));
        }
    }

    let Some(root_rel_id) = builder.root_input else {
        return Err("no root_input".into());
    };
    let Some(axis) = common_axis else {
        return Err("no axis".into());
    };
    let Some(client) = client_ref else {
        return Err("no client".into());
    };

    let Some(root_global) = context.tensors.get(&root_rel_id).cloned() else {
        return Err("no root_global".into());
    };
    let Some(out_global) = context.tensors.get(&final_out_rel_id).cloned() else {
        return Err("no out_global".into());
    };
    if root_global.shape != out_global.shape || root_global.shape.num_elements() == 0 {
        return Err(format!(
            "shape mismatch {:?} vs {:?}",
            root_global.shape, out_global.shape
        ));
    }
    if !is_supported_float_dtype(root_global.dtype) || !is_supported_float_dtype(out_global.dtype) {
        return Err(format!(
            "unsupported dtype {:?}/{:?}",
            root_global.dtype, out_global.dtype
        ));
    }

    // Peek at the input handle without removing it yet so rollback on Decline is 100% atomic.
    let Some(in_handle) = context.handles.get_handle_ref(&root_global.id).cloned() else {
        return Err("missing in_handle".into());
    };
    if in_handle.tiles.is_some() || in_handle.qparams.is_some() {
        return Err("tiled or quantized handle".into());
    }

    let in_elem = dtype_to_storage_type(root_global.dtype);
    let out_elem = dtype_to_storage_type(out_global.dtype);
    let acc_elem = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32);
    let shape: Vec<usize> = root_global.shape.to_vec();

    let out_strides = strides_dyn_rank(&shape);
    let out_bytes = shape.iter().product::<usize>() * out_elem.size();
    let out_buffer = client.empty(out_bytes);
    let out_binding = TensorBinding {
        handle: out_buffer.clone().binding(),
        strides: out_strides.clone(),
        shape: shape.clone().into(),
        tiling: Default::default(),
    };
    let in_binding = in_handle.clone().binding(root_global.shape.clone());
    let out_geometry = Geometry::row_major(&shape);

    // Peek at every column-aligned broadcast weight handle without removing it yet so rollback on
    // Decline remains 100% atomic.
    let row_len = shape[axis];
    let mut col_weight_args = Vec::with_capacity(builder.col_weights.len());
    let mut col_weight_globals = Vec::with_capacity(builder.col_weights.len());
    for &(w_rel_id, w_axis) in &builder.col_weights {
        let Some(w_global) = context.tensors.get(&w_rel_id).cloned() else {
            return Err("missing col_weight global tensor".into());
        };
        let Some(w_handle) = context.handles.get_handle_ref(&w_global.id).cloned() else {
            return Err("missing col_weight handle".into());
        };
        if w_handle.tiles.is_some()
            || w_handle.qparams.is_some()
            || w_handle.strides.get(w_axis).copied() != Some(1)
        {
            return Err("non-contiguous or tiled col_weight handle".into());
        }
        let w_binding = TensorBinding {
            handle: w_handle.handle.binding(),
            strides: vec![1].into(),
            shape: vec![row_len].into(),
            tiling: Default::default(),
        };
        col_weight_args.push(w_binding.into_tensor_arg());
        col_weight_globals.push((w_rel_id, w_global.id));
    }

    let problem = RowPipelineProblem {
        shape,
        axis,
        operations,
        elements: ReduceElements {
            input: in_elem,
            accumulator: acc_elem,
            out: out_elem,
        },
    };
    let finish_program = builder.extract_program(finish_slot);
    let operand = TraceRowStageOperand {
        scalars: builder.scalars,
        col_weights: col_weight_args,
        stage_programs,
        finish_program,
    };

    let hw = Hardware::from_client(client);
    let launch_res = RowPipeline::new(RowPipelineStrategy::Auto)
        .launch_tile::<TraceRowStageProgram, _>(
            client,
            &hw,
            problem,
            in_binding,
            &out_geometry,
            operand,
            DirectRowReceiver {
                out_arg: out_binding.into_tensor_arg(),
            },
        );

    if let Err(err) = launch_res {
        return Err(format!("RowPipeline launch declined: {err:?}"));
    }

    // Commit handle transitions atomically after successful GPU dispatch.
    if matches!(
        builder.last_status.get(&root_rel_id),
        Some(TensorStatus::ReadWrite)
    ) {
        let _ = context
            .handles
            .get_handle(&root_global.id, &TensorStatus::ReadWrite);
    }
    for (w_rel_id, w_global_id) in col_weight_globals {
        if matches!(
            builder.last_status.get(&w_rel_id),
            Some(TensorStatus::ReadWrite)
        ) {
            let _ = context
                .handles
                .get_handle(&w_global_id, &TensorStatus::ReadWrite);
        }
    }

    let out_handle = CubeFusionHandle {
        client: client.clone(),
        handle: out_buffer,
        device: in_handle.device,
        dtype: out_global.dtype,
        strides: out_strides,
        tiles: None,
        qparams: None,
    };
    context.handles.register_handle(out_global.id, out_handle);

    #[cfg(feature = "test-util")]
    crate::inspect::record_row_pipeline_launch();

    Ok(())
}
