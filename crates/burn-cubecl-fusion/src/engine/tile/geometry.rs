use crate::engine::codegen::ir::{
    FuseArg, FuseBlockConfig, GlobalArgsLaunch, RefLayout, VirtualLayout,
};
use cubecl::tile::Geometry;

fn ref_args<'a>(
    inputs: &'a GlobalArgsLaunch,
    outputs: &'a GlobalArgsLaunch,
    ref_layout: &RefLayout,
) -> &'a GlobalArgsLaunch {
    match ref_layout {
        RefLayout::Concrete(FuseArg::Output(..))
        | RefLayout::Virtual(
            VirtualLayout::Shape(FuseArg::Output(..))
            | VirtualLayout::SwapDims(FuseArg::Output(..), _),
        ) => outputs,
        _ => inputs,
    }
}

/// The shape and strides of `config`'s reference layout, which its block reads or writes lines of.
pub(crate) fn block_geometry(
    inputs: &GlobalArgsLaunch,
    outputs: &GlobalArgsLaunch,
    config: &FuseBlockConfig,
) -> Geometry {
    let args = ref_args(inputs, outputs, &config.ref_layout);
    let shape = args.shape_ref(&config.ref_layout, config.rank);
    let strides = args.strides_ref(&config.ref_layout, config.rank);
    let dims: Vec<(usize, usize)> = shape.iter().copied().zip(strides.iter().copied()).collect();
    Geometry::new(&dims)
}

/// Number of elements covered by `config`'s reference layout.
pub(crate) fn block_element_count(
    inputs: &GlobalArgsLaunch,
    outputs: &GlobalArgsLaunch,
    config: &FuseBlockConfig,
) -> usize {
    let args = ref_args(inputs, outputs, &config.ref_layout);
    args.shape_ref(&config.ref_layout, config.rank)
        .iter()
        .product()
}
