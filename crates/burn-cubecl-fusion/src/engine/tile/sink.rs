use super::sink_arg::{TraceSinkArg, TraceSinkArgLaunch};
use crate::engine::codegen::{
    io::ref_len, ir::multi_block_variables_init, kernel::init_locals, view::FusedOutput,
};
use cubecl::{
    prelude::*,
    std::tensor::{
        ErasedTensor, ViewMut, WriteOnly,
        layout::{Coords1d, plain::PlainLayout},
    },
    tile::{
        Partitioning, Tile,
        kind::{GlobalOperand, Write},
        launch::{Destination, DestinationLaunch},
        layout::RuntimeGeometry,
    },
};

/// The trace's element-wise block as a tile routine's output: each line the routine stores runs
/// the block, which writes the fused outputs, instead of landing at an address.
///
/// A sink is never read, so only a routine that finishes each cell before storing it once can take
/// one; cubek declines the others when it prepares the launch.
pub struct TraceSink;

#[cube]
impl Destination for TraceSink {
    type Arg<E: Numeric> = TraceSinkArg;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut TraceSinkArg, partitioning: &Partitioning) -> Tile {
        let config = comptime!(arg.config.clone());
        let mut outputs = arg.outputs.clone();
        multi_block_variables_init(&config, &mut outputs.variables);
        let mut locals = init_locals(&arg.inputs, &mut outputs, &config);
        let lines = ref_len(&arg.inputs, &outputs, &locals, &config);
        let block = FusedOutput::new(
            &arg.inputs,
            &mut outputs,
            &mut locals,
            comptime!(arg.product.clone()),
            config,
        );
        let view = ViewMut::new::<FusedOutput, Coords1d>(block, PlainLayout::new(lines));
        let sink =
            ErasedTensor::<E, WriteOnly>::of_view_mut::<ViewMut<Vector<E, V>, Coords1d>, V>(view);

        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for axis in 0..comptime!(arg.axis_count) {
            geometry.push(*arg.shape.index(axis), *arg.strides.index(axis));
        }
        // Read at expansion: a launch-time `Size` has no value as a Rust constant.
        let width = V::value();
        GlobalOperand::sink(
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

impl DestinationLaunch for TraceSink {
    type Operand = TraceSinkArgLaunch;

    fn arg<E: Numeric>(operand: TraceSinkArgLaunch) -> TraceSinkArgLaunch {
        operand
    }
}
