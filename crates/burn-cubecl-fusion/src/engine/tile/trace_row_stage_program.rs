//! Comptime-unrolled [`RowStageProgram`] executing fused multi-stage row pipelines
//! (Softmax, LayerNorm, RMSNorm, and arbitrary broadcast-reduce chains) on
//! [`RowPipeline`](cubek::reduce::kernels::RowPipeline): [`TraceRowStageProgram`].

use core::marker::PhantomData;
use cubecl::ir::{ExpandValue, VectorSize};
use cubecl::prelude::*;
use cubecl::std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{Destination, DestinationLaunch, Unbound};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::tile::{Partitioning, Tile, TileSpec};
use cubecl::unexpanded;
use cubek::reduce::kernels::{RowStageProgram, RowStageProgramLaunch};

/// One SSA register instruction inside a comptime-unrolled row expression program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowExprOp {
    /// Load the current row element `x`.
    LoadInput,
    /// Load the finalized broadcast scalar from reduction stage `stage`.
    LoadReduced(usize),
    /// Load runtime scalar `scalars[idx]` cast to `E`.
    LoadScalar(usize),
    /// Load element `col` from column-aligned 1D broadcast weight tensor `col_weights[idx]`.
    LoadColWeight(usize),
    /// `regs[lhs] + regs[rhs]`.
    Add(usize, usize),
    /// `regs[lhs] - regs[rhs]`.
    Sub(usize, usize),
    /// `regs[lhs] * regs[rhs]`.
    Mul(usize, usize),
    /// `regs[lhs] / regs[rhs]`.
    Div(usize, usize),
    /// `-regs[src]`.
    Neg(usize),
    /// `abs(regs[src])`.
    Abs(usize),
    /// `exp(regs[src])`.
    Exp(usize),
    /// `ln(regs[src])`.
    Log(usize),
    /// `ln(1 + regs[src])`.
    Log1p(usize),
    /// `sqrt(regs[src])`.
    Sqrt(usize),
    /// `1 / regs[src]`.
    Recip(usize),
    /// `tanh(regs[src])`.
    Tanh(usize),
    /// `sin(regs[src])`.
    Sin(usize),
    /// `cos(regs[src])`.
    Cos(usize),
    /// `powf(regs[lhs], regs[rhs])`.
    Powf(usize, usize),
}

/// Comptime expression list plus its output register slot.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RowExprProgram {
    pub ops: Vec<RowExprOp>,
    pub result_slot: usize,
}

/// Device launch argument for [`TraceRowStageProgram`].
#[derive(CubeType, CubeLaunch)]
pub struct TraceRowStageArg<E: Numeric> {
    pub scalars: Sequence<f32>,
    pub col_weights: Sequence<OwnedTensor<E>>,
    #[cube(comptime)]
    pub stage_programs: Vec<RowExprProgram>,
    #[cube(comptime)]
    pub finish_program: RowExprProgram,
}

/// Served device state for [`TraceRowStageProgram`].
#[derive(CubeType)]
pub struct ServedTraceRowStage<E: Numeric> {
    scalars: Sequence<f32>,
    col_weights: Sequence<OwnedTensor<E>>,
    #[cube(comptime)]
    stage_programs: Vec<RowExprProgram>,
    #[cube(comptime)]
    finish_program: RowExprProgram,
}

/// Host operand preparing a [`TraceRowStageProgram`] launch.
pub struct TraceRowStageOperand {
    pub scalars: Vec<f32>,
    pub col_weights: Vec<TensorArg>,
    pub stage_programs: Vec<RowExprProgram>,
    pub finish_program: RowExprProgram,
}

/// Comptime-unrolled [`RowStageProgram`] executing fused Burn row-pipeline expressions with zero
/// interpreter overhead on device.
pub struct TraceRowStageProgram;

#[cube]
fn eval_row_expr<E: Float>(
    #[comptime] program: RowExprProgram,
    scalars: &Sequence<f32>,
    col_weights: &Sequence<OwnedTensor<E>>,
    col: usize,
    x: E,
    reduced: &Array<E>,
) -> E {
    let op_count = comptime!(program.ops.len());
    let mut regs = Array::<E>::new(comptime!(op_count.max(1)));
    #[unroll]
    for i in 0..comptime!(op_count) {
        let val = match comptime!(program.ops[i]) {
            RowExprOp::LoadInput => x,
            RowExprOp::LoadReduced(stage) => reduced[comptime!(stage)],
            RowExprOp::LoadScalar(idx) => E::cast_from(*scalars.index(comptime!(idx))),
            RowExprOp::LoadColWeight(idx) => {
                let weight = col_weights.index(comptime!(idx));
                weight[col]
            }
            RowExprOp::Add(lhs, rhs) => regs[comptime!(lhs)] + regs[comptime!(rhs)],
            RowExprOp::Sub(lhs, rhs) => regs[comptime!(lhs)] - regs[comptime!(rhs)],
            RowExprOp::Mul(lhs, rhs) => regs[comptime!(lhs)] * regs[comptime!(rhs)],
            RowExprOp::Div(lhs, rhs) => regs[comptime!(lhs)] / regs[comptime!(rhs)],
            RowExprOp::Neg(src) => -regs[comptime!(src)],
            RowExprOp::Abs(src) => regs[comptime!(src)].abs(),
            RowExprOp::Exp(src) => regs[comptime!(src)].exp(),
            RowExprOp::Log(src) => regs[comptime!(src)].ln(),
            RowExprOp::Log1p(src) => regs[comptime!(src)].log1p(),
            RowExprOp::Sqrt(src) => regs[comptime!(src)].sqrt(),
            RowExprOp::Recip(src) => regs[comptime!(src)].recip(),
            RowExprOp::Tanh(src) => regs[comptime!(src)].tanh(),
            RowExprOp::Sin(src) => regs[comptime!(src)].sin(),
            RowExprOp::Cos(src) => regs[comptime!(src)].cos(),
            RowExprOp::Powf(lhs, rhs) => regs[comptime!(lhs)].powf(regs[comptime!(rhs)]),
        };
        regs[i] = val;
    }
    regs[comptime!(program.result_slot)]
}

#[cube]
impl RowStageProgram for TraceRowStageProgram {
    type Arg<E: Numeric> = TraceRowStageArg<E>;
    type Served<E: Numeric> = ServedTraceRowStage<E>;

    fn serve<E: Numeric>(arg: &mut Self::Arg<E>) -> Self::Served<E> {
        ServedTraceRowStage::<E> {
            scalars: arg.scalars.clone(),
            col_weights: arg.col_weights.clone(),
            stage_programs: comptime!(arg.stage_programs.clone()),
            finish_program: comptime!(arg.finish_program.clone()),
        }
    }

    fn prepare_stage<E: Float>(
        served: &Self::Served<E>,
        #[comptime] stage: usize,
        _outer: usize,
        col: usize,
        x: E,
        reduced: &Array<E>,
    ) -> E {
        eval_row_expr::<E>(
            comptime!(served.stage_programs[stage].clone()),
            &served.scalars,
            &served.col_weights,
            col,
            x,
            reduced,
        )
    }

    fn finish_cell<E: Float>(
        served: &Self::Served<E>,
        _outer: usize,
        col: usize,
        x: E,
        reduced: &Array<E>,
    ) -> E {
        eval_row_expr::<E>(
            comptime!(served.finish_program.clone()),
            &served.scalars,
            &served.col_weights,
            col,
            x,
            reduced,
        )
    }
}

impl RowStageProgramLaunch for TraceRowStageProgram {
    type Operand = TraceRowStageOperand;

    fn into_arg<E: Numeric>(operand: Self::Operand) -> TraceRowStageArgLaunch<E> {
        TraceRowStageArgLaunch::new(
            operand.scalars.into_iter().collect(),
            operand.col_weights.into_iter().collect(),
            operand.stage_programs,
            operand.finish_program,
        )
    }
}

/// Direct buffer [`Destination`] storing each output line unchanged into `values` at the geometry
/// settled by the upstream [`TileLauncher`](cubecl::tile::launch::TileLauncher).
pub(crate) struct DirectRowBufferSink;

#[derive(CubeType, CubeLaunch)]
pub(crate) struct DirectRowBufferSinkArg<E: Numeric> {
    values: OwnedTensor<E>,
    shape: Sequence<u32>,
    strides: Sequence<u32>,
    #[cube(comptime)]
    axis_count: usize,
    #[cube(comptime)]
    spec: TileSpec,
}

struct DirectRowWrites<E: Numeric, N: Size> {
    values: <OwnedTensor<E> as CubeType>::ExpandType,
    _n: PhantomData<N>,
}

impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for DirectRowWrites<E, N> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        <N as Size>::__expand_value(scope)
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        let scalars = self.values.__expand_len_method(scope);
        let width = <N as Size>::__expand_value(scope).__expand_runtime_method(scope);
        scalars.__expand_div_method(scope, width)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        store_row_line::expand::<E, N>(scope, &mut self.values, index, value.into());
    }
}

impl<E: Numeric, N: Size> WritesLines<E> for DirectRowWrites<E, N> {}

#[cube]
fn store_row_line<E: Numeric, N: Size>(
    values: &mut OwnedTensor<E>,
    index: usize,
    value: Vector<E, N>,
) {
    let base = index * N::value();
    #[unroll]
    for lane in 0..N::value() {
        values[base + lane] = value.extract(lane);
    }
}

#[allow(clippy::extra_unused_type_parameters)]
fn direct_row_sink<E: Numeric, V: Size>(_values: &OwnedTensor<E>) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod direct_row_sink {
    use super::*;

    pub fn expand<E: Numeric, V: Size>(
        _scope: &Scope,
        values: &<OwnedTensor<E> as CubeType>::ExpandType,
    ) -> ErasedTensorExpand<E, WriteOnly> {
        ErasedTensorExpand::new(DirectRowWrites::<E, V> {
            values: ExpandTypeClone::clone_unchecked(values),
            _n: PhantomData,
        })
    }
}

#[cube]
impl Destination for DirectRowBufferSink {
    type Arg<E: Numeric> = DirectRowBufferSinkArg<E>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for axis in 0..comptime!(arg.axis_count) {
            geometry.push(*arg.shape.index(axis), *arg.strides.index(axis));
        }
        let sink = direct_row_sink::<E, V>(&arg.values);
        let width = V::value();
        GlobalOperand::sink::<E>(
            sink,
            geometry,
            width,
            comptime!(partitioning.space().clone()),
            comptime!(arg.spec.clone()),
            Write::Replace,
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()))
    }
}

pub(crate) struct DirectRowBufferOperand {
    pub(crate) values: TensorArg,
    pub(crate) sink: Unbound,
}

impl DestinationLaunch for DirectRowBufferSink {
    type Operand = DirectRowBufferOperand;

    fn arg<E: Numeric>(operand: Self::Operand) -> DirectRowBufferSinkArgLaunch<E> {
        let Unbound { spec, geometry, .. } = operand.sink;
        DirectRowBufferSinkArgLaunch::new(
            operand.values,
            geometry.shape().iter().map(|&e| e as u32).collect(),
            geometry.strides().iter().map(|&s| s as u32).collect(),
            geometry.rank(),
            spec,
        )
    }
}
