use crate::{
    kernel::conv::{elems, reading, tile::operands, windows},
    tensor::CubeTensor,
};
use burn_backend::ops::ConvOptions;
use cubek::{
    convolution::{
        components::ConvSetupError,
        kernels::tiled::{ConvRoutineKind, SplitWeightGrad},
    },
    std::Hardware,
};

/// The weight gradient as `split` cuts it, written into `weight_grad`: its batch in parts summed in
/// f32 before the cast to the output's element, where that keeps more cubes busy.
pub(crate) fn wgrad_split<const N: usize>(
    hw: &Hardware,
    split: SplitWeightGrad,
    input: &CubeTensor,
    out_grad: &CubeTensor,
    weight_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let windows = windows(&options.stride, &options.padding, &options.dilation);
    let dtypes = elems(input.dtype, out_grad.dtype, out_grad.dtype);
    let tensors = operands::weight_grad(input, out_grad, weight_grad, &windows)?;
    // Only a matrix instruction rounds its inputs: the units contract them as stored.
    let tensors = match split.routine {
        ConvRoutineKind::CubeUnits(_) => tensors,
        _ => tensors.with_reading(reading(&dtypes, options.groups)),
    };
    Ok(split.launch_on(hw, tensors)?)
}
