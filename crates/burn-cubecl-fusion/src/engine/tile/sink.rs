//! Destination marker ([`TraceSink`]) and launch payload ([`TraceSinkArg`]) streaming a tile
//! routine's stored lines directly into a fusion trace's element-wise output block.

use crate::engine::codegen::{
    io::ref_len,
    ir::{FuseArg, FuseBlockConfig, GlobalArgs, GlobalArgsLaunch, multi_block_variables_init},
    kernel::init_locals,
    view::FusedOutput,
};
use cubecl::{
    prelude::*,
    std::tensor::{
        ErasedTensor, ViewMut, WriteOnly,
        layout::{Coords1d, plain::PlainLayout},
    },
    tile::{
        Partitioning, Tile, TileSpec,
        kind::{GlobalOperand, Write},
        launch::{Destination, DestinationLaunch, Unbound},
        layout::RuntimeGeometry,
    },
};

/// The trace's element-wise block as a tile routine's output: each line the routine stores runs
/// the block, which writes the fused outputs, instead of landing at an address.
///
/// # Assumptions
///
/// - Every output cell is written at most once (`Write::Replace`).
/// - The trace block's line width equals the producer's settled output vector width.
///
/// # Guarantees
///
/// - Evaluates [`FusedOutput`] inline without allocating an intermediate product buffer.
pub struct TraceSink;

/// Runtime and compile-time arguments binding a fusion trace's output block as a tile destination.
///
/// # Assumptions
///
/// - `shape` and `strides` hold `axis_count` entries representing extents and strides fitting in
///   `u32`.
/// - `config.width` equals the producer's settled output vector width.
///
/// # Guarantees
///
/// - Supplies output geometry as runtime `Sequence<u32>` values so shape changes trigger no
///   shader recompilation.
#[derive(CubeType, CubeLaunch)]
pub struct TraceSinkArg {
    /// Global input arguments for the fused trace block.
    pub inputs: GlobalArgs,
    /// Global output arguments for the fused trace block.
    pub outputs: GlobalArgs,
    /// Runtime extents of the producer output along each axis.
    pub shape: Sequence<u32>,
    /// Runtime strides of the producer output along each axis.
    pub strides: Sequence<u32>,
    /// Number of axes in `shape` and `strides`.
    #[cube(comptime)]
    pub axis_count: usize,
    /// Tile specification settled by the producer for its unbound output.
    #[cube(comptime)]
    pub spec: TileSpec,
    /// Trace slot receiving the producer's output values.
    #[cube(comptime)]
    pub product: FuseArg,
    /// Compiled block configuration for the trace epilogue.
    #[cube(comptime)]
    pub config: FuseBlockConfig,
}

impl TraceSinkArgLaunch {
    /// Builds the launch argument for a producer output bound as `sink`, stored through
    /// `config`'s block into the trace's `product` slot.
    ///
    /// # Assumptions
    ///
    /// - Every extent and stride in `sink.geometry` fits in `u32`.
    ///
    /// # Guarantees
    ///
    /// - Copies `sink`'s shape and strides into runtime sequences and binds `sink.spec`,
    ///   `product`, and `config` at compile time.
    ///
    /// # Panics
    ///
    /// - Panics if any extent or stride in `sink.geometry` does not fit in `u32`.
    pub fn of(
        inputs: GlobalArgsLaunch,
        outputs: GlobalArgsLaunch,
        sink: Unbound,
        product: FuseArg,
        config: FuseBlockConfig,
    ) -> Self {
        let Unbound { spec, geometry, .. } = sink;
        TraceSinkArgLaunch::new(
            inputs,
            outputs,
            geometry
                .shape()
                .iter()
                .map(|&e| u32::try_from(e).expect("sink geometry extent fits in u32"))
                .collect(),
            geometry
                .strides()
                .iter()
                .map(|&s| u32::try_from(s).expect("sink geometry stride fits in u32"))
                .collect(),
            geometry.rank(),
            spec,
            product,
            config,
        )
    }
}

#[cube]
impl Destination for TraceSink {
    type Arg<E: Numeric> = TraceSinkArg;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut TraceSinkArg, partitioning: &Partitioning) -> Tile {
        let config = comptime!(arg.config.clone());
        // Read at expansion: a launch-time `Size` has no value as a Rust constant.
        let width = V::value();
        comptime!(assert_eq!(
            width, config.width,
            "TraceSink::serve: vector width must match FuseBlockConfig::width"
        ));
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
