use crate::{
    kernel::conv::{elems, reading, tile::operands, windows},
    tensor::CubeTensor,
};
use burn_backend::ops::ConvOptions;
use core::num::NonZeroUsize;
use cubek::{
    convolution::{
        components::ConvSetupError,
        kernels::tiled::{ConvRoutineKind, SplitWeightGrad},
    },
    std::Hardware,
};

/// Output positions a part of the batch holds at least.
const PART_POSITION_COUNT: NonZeroUsize = NonZeroUsize::new(512).unwrap();

/// The weight gradient on the device's matrix instruction, its batch cut into parts summed in f32
/// before the cast to the output's element.
pub(crate) fn wgrad_split_tile<const N: usize>(
    hw: &Hardware,
    input: &CubeTensor,
    out_grad: &CubeTensor,
    weight_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let windows = windows(&options.stride, &options.padding, &options.dilation);
    let dtypes = elems(input.dtype, out_grad.dtype, out_grad.dtype);
    let tensors = operands::weight_grad(input, out_grad, weight_grad, &windows)?
        .with_reading(reading(&dtypes, options.groups));
    let split = SplitWeightGrad {
        routine: ConvRoutineKind::CubeStaged(None),
        part_position_count: PART_POSITION_COUNT,
    };
    Ok(split.launch_on(hw, tensors)?)
}
