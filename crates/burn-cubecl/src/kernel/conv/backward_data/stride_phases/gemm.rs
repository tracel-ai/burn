use burn_backend::{cubecl::dtype_to_storage_type, ops::ConvOptions};
use cubek::{
    convolution::{
        AcceleratedTileKind, ConvAlgorithm, ConvolutionArgs, ConvolutionInputs, Strategy,
        components::ConvSetupError, launch_ref,
    },
    matmul::definition::{MatmulElems, MatmulGlobalElems},
};

use super::phase::{PhaseDim, phases, spatial_phase};
use crate::{
    CubeDevice,
    kernel::conv::{spatial_dims, windows},
    tensor::CubeTensor,
};

/// Computes NHWC input gradients from NHWC output gradients and channel-last weights into
/// `in_grad`.
/// Splits input pixels by their spatial coordinates modulo the convolution stride.
/// Each phase uses a unit-stride convolution with only the matching filter taps.
///
/// Declines, before launching anything, what its views cannot read. Only a tiled `out_grad` is
/// copied, to lay it back in rows.
///
/// # Assumptions
///
/// What `ConvDataCall` states of its operands and `in_grad`.
pub(crate) fn dgrad_stride_phases<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    in_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }
    let phase_count = options
        .stride
        .iter()
        .try_fold(1usize, |count, stride| count.checked_mul(*stride));
    if !matches!(out_grad.device, CubeDevice::Cuda(_))
        || !matches!(phase_count, Some(2..=16))
        || options.dilation.iter().any(|dilation| *dilation != 1)
        || options
            .padding
            .iter()
            .any(|padding| padding.0 > i32::MAX as usize || padding.1 > i32::MAX as usize)
        || !out_grad.dtype.is_float()
        || !weights.dtype.is_float()
    {
        return Err(ConvSetupError::Unknown);
    }
    let out_grad = crate::kernel::untile(out_grad);
    if out_grad.meta.strides()[N + 1] != 1 {
        return Err(ConvSetupError::Unknown);
    }
    let contraction = weights.meta.shape()[..N + 1]
        .iter()
        .try_fold(1usize, |size, extent| size.checked_mul(*extent));
    if !contraction.is_some_and(|size| size > 0 && size <= u32::MAX as usize) {
        return Err(ConvSetupError::Unknown);
    }
    let alignment = out_grad.client.properties().io_width() as usize / 8;
    // CUDA supports byte-offset pointers; keep each view aligned to vector I/O.
    // These constraints use channel counts and stride alignment held by the tuning key.
    let input_shape = in_grad.meta.shape();
    if !(input_shape[N + 1] * out_grad.dtype.size()).is_multiple_of(alignment)
        || weights.meta.strides()[N + 1] != 1
        || weights.meta.strides()[..N + 1]
            .iter()
            .any(|stride| !(stride * weights.dtype.size()).is_multiple_of(alignment))
        || (0..N).any(|axis| options.stride[axis] > weights.meta.shape()[axis + 1])
    {
        return Err(ConvSetupError::Unknown);
    }
    // The layout's coordinate limits.
    if !input_shape[..N + 1]
        .iter()
        .try_fold(1usize, |size, extent| size.checked_mul(*extent))
        .is_some_and(|size| size <= u32::MAX as usize)
        || (0..N).any(|axis| {
            input_shape[axis + 1] as u128
                + options.padding[axis].0 as u128
                + options.padding[axis].1 as u128
                > i32::MAX as u128
        })
    {
        return Err(ConvSetupError::Unknown);
    }

    launch_phases(&out_grad, &weights, &in_grad, &options)
}

/// Reads NHWC gradients and channel-last weights into disjoint views of the NHWC input gradient.
/// Requires unit dilation, nonzero strides, matching filter taps, and aligned view offsets.
fn launch_phases<const N: usize>(
    out_grad: &CubeTensor,
    weights: &CubeTensor,
    input_grad: &CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(out_grad.dtype),
        rhs: dtype_to_storage_type(weights.dtype),
        out: dtype_to_storage_type(out_grad.dtype),
    });
    let strategy = Strategy::Inferred {
        algorithm: ConvAlgorithm::SimpleSyncStrided,
        tile_kind: AcceleratedTileKind::Mma,
    };
    let extents = |tensor: &CubeTensor| tensor.meta.shape()[1..=N].to_vec();
    let whole = spatial_dims(
        &extents(out_grad),
        &extents(weights),
        &extents(input_grad),
        &windows(&options.stride, &options.padding, &options.dilation),
    );
    for phase in phases(&whole).ok_or(ConvSetupError::Unknown)? {
        let view = |tensor, start: fn(&PhaseDim) -> usize| {
            spatial_phase(tensor, phase.iter().map(start).zip(options.stride))
        };
        let filter = view(weights, |dim| dim.weight_start);
        let output = view(input_grad, |dim| dim.input_start);
        launch_ref::<N>(
            &strategy,
            &out_grad.client,
            ConvolutionInputs::BackwardData {
                out_grad: out_grad.clone().input_binding(),
                weights: filter.input_binding(),
                in_grad: output.binding(),
            },
            ConvolutionArgs {
                stride: [1; N],
                padding: std::array::from_fn(|axis| phase[axis].spatial.window.padding_start),
                dilation: [1; N],
            },
            dtypes.clone(),
        )?;
    }
    Ok(())
}
