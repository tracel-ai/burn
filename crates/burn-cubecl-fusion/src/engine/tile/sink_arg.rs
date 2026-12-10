use crate::engine::codegen::ir::{FuseArg, FuseBlockConfig, GlobalArgs, GlobalArgsLaunch};
use cubecl::{
    prelude::*,
    tile::{TileSpec, launch::Unbound},
};

/// The trace's arguments, the block that runs at the store and the slot it reads the product from,
/// and the product's geometry, which a sink has no address to answer for.
///
/// The geometry is the one the routine settled when it bound its output ([`Unbound`]), as runtime
/// values so a new shape compiles nothing.
#[derive(CubeType, CubeLaunch)]
pub struct TraceSinkArg {
    pub inputs: GlobalArgs,
    pub outputs: GlobalArgs,
    pub shape: Sequence<u32>,
    pub strides: Sequence<u32>,
    #[cube(comptime)]
    pub axis_count: usize,
    #[cube(comptime)]
    pub spec: TileSpec,
    #[cube(comptime)]
    pub product: FuseArg,
    #[cube(comptime)]
    pub config: FuseBlockConfig,
}

impl TraceSinkArgLaunch {
    /// The argument for a product the routine bound as `sink`, stored through `config`'s block
    /// into the trace's `product` slot.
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
            geometry.shape().iter().map(|&e| e as u32).collect(),
            geometry.strides().iter().map(|&s| s as u32).collect(),
            geometry.rank(),
            spec,
            product,
            config,
        )
    }
}
