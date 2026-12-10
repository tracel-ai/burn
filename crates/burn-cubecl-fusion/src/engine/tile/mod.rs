//! A trace's read and write blocks as tile routine operands ([`TraceReadTileOperand`], [`TraceSink`]).

mod geometry;
mod read;
mod sink;
mod sink_arg;
mod sink_error;
#[cfg(feature = "autotune")]
mod sink_runner;
mod trace_row_stage_program;
mod trace_tile_transform;

pub(crate) use geometry::{block_element_count, block_geometry};
pub use read::*;
pub use sink::TraceSink;
pub use sink_arg::*;
pub use sink_error::TileSinkError;
#[cfg(feature = "autotune")]
pub(crate) use sink_runner::SinkRunner;
pub(crate) use trace_row_stage_program::{DirectRowBufferOperand, DirectRowBufferSink};
pub use trace_row_stage_program::{
    RowExprOp, RowExprProgram, ServedTraceRowStage, TraceRowStageArg, TraceRowStageArgLaunch,
    TraceRowStageOperand, TraceRowStageProgram,
};
pub use trace_tile_transform::{
    ServedTraceTileTransform, TraceTileTransform, TraceTileTransformArg,
    TraceTileTransformArgLaunch, TraceTileTransformOperand,
};
