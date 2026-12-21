//! F32 implicit convolution candidates for devices without a suitable matrix accelerator.

use burn_backend::{DType, cubecl::dtype_to_storage_type, ops::ConvOptions};
use cubek::{
    convolution::{
        ConvolutionArgs, ConvolutionInputs, Strategy, UnitStrategy, components::ConvSetupError,
        launch_ref,
    },
    matmul::definition::MatmulElems,
};

use super::MOST_LOWERED_TAPS;
use crate::tensor::CubeTensor;

fn check<const N: usize>(
    input: &CubeTensor,
    kernel: &[usize],
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }
    // Only the data gradient's key buckets spatial dimensions and channel counts, so
    // nothing here declines on them.
    if input.dtype != DType::F32
        || !(1..=3).contains(&N)
        || kernel.iter().product::<usize>() > MOST_LOWERED_TAPS
        || input.client.properties().hardware.num_cpu_cores.is_some()
    {
        return Err(ConvSetupError::Unknown);
    }
    Ok(())
}

fn args<const N: usize>(options: &ConvOptions<N>) -> ConvolutionArgs<N> {
    ConvolutionArgs {
        stride: options.stride,
        padding: options.padding_begin(),
        dilation: options.dilation,
    }
}

/// The unit routine at `strategy`, writing into `out`. It declines what its launcher cannot take,
/// never falling back, so the race places the next candidate.
///
/// # Assumptions
///
/// What `ConvForwardCall` states of its operands and `out`.
pub(crate) fn conv_unit<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    out: CubeTensor,
    strategy: UnitStrategy,
) -> Result<(), ConvSetupError> {
    check(&input, &weight.meta.shape()[1..N + 1], &options)?;
    launch_ref(
        &Strategy::Unit(strategy),
        &input.client,
        ConvolutionInputs::Forward {
            input: input.clone().input_binding(),
            weight: weight.input_binding(),
            bias: bias.map(CubeTensor::input_binding),
            out: out.binding(),
        },
        args(&options),
        MatmulElems::from_single_dtype(dtype_to_storage_type(input.dtype)),
    )
}

/// The unit routine at `strategy`, writing the data gradient into `in_grad`.
///
/// # Assumptions
///
/// What `ConvDataCall` states of its operands and `in_grad`.
pub(crate) fn dgrad_unit<const N: usize>(
    out_grad: CubeTensor,
    weight: CubeTensor,
    in_grad: CubeTensor,
    options: ConvOptions<N>,
    strategy: UnitStrategy,
) -> Result<(), ConvSetupError> {
    check(&out_grad, &weight.meta.shape()[1..N + 1], &options)?;
    launch_ref(
        &Strategy::Unit(strategy),
        &out_grad.client,
        ConvolutionInputs::BackwardData {
            out_grad: out_grad.clone().input_binding(),
            weights: weight.input_binding(),
            in_grad: in_grad.binding(),
        },
        args(&options),
        MatmulElems::from_single_dtype(dtype_to_storage_type(out_grad.dtype)),
    )
}

/// The weight gradient on the unit lowering, written into `weight_grad`; it declines where its
/// tiling cannot serve the problem.
pub(crate) fn wgrad_unit<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
    strategy: UnitStrategy,
) -> Result<(), ConvSetupError> {
    check(&input, &weight_grad.meta.shape()[1..N + 1], &options)?;
    launch_ref(
        &Strategy::Unit(strategy),
        &input.client,
        ConvolutionInputs::BackwardWeight {
            input: input.clone().input_binding(),
            out_grad: out_grad.input_binding(),
            weight_grad: weight_grad.binding(),
        },
        args(&options),
        MatmulElems::from_single_dtype(dtype_to_storage_type(input.dtype)),
    )
}
