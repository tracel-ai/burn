//! Tile-routine bridges into fusion traces: reading a trace block as a tile operand
//! ([`TraceReadTileOperand`]) and writing a tile routine's output into a trace block
//! ([`TraceSink`], [`ComposedSink`]).

mod composed_sink;
mod read;
mod sink;

pub use composed_sink::{ComposedSink, ComposedSinkError};
pub use read::{TraceReadArg, TraceReadArgLaunch, TraceReadTileOperand};
pub use sink::{TraceSink, TraceSinkArg, TraceSinkArgLaunch};
