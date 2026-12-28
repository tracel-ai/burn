use burn_backend::ops::ConvOptions;
use cubek::convolution::{
    AcceleratedTileKind, ConvAlgorithm, ConvolutionArgs, ConvolutionInputs, Strategy,
    components::ConvSetupError, launch_ref,
};

use super::phase::{phase_views, phases, whole_dims};
use crate::{CubeDevice, kernel::conv::elems, tensor::CubeTensor};

/// Computes NHWC input gradients from NHWC output gradients and channel-last weights into
/// `in_grad`, one simple convolution a phase.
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
    if !matches!(out_grad.device, CubeDevice::Cuda(_))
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
    let contraction = &weights.meta.shape()[..N + 1];
    if contraction.contains(&0) || !fits_coordinates(contraction) {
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
    {
        return Err(ConvSetupError::Unknown);
    }
    // The layout's coordinate limits.
    if !fits_coordinates(&input_shape[..N + 1])
        || (0..N).any(|axis| {
            input_shape[axis + 1] as u128
                + options.padding[axis].0 as u128
                + options.padding[axis].1 as u128
                > i32::MAX as u128
        })
    {
        return Err(ConvSetupError::Unknown);
    }

    let whole = whole_dims(&out_grad, &weights, &in_grad, &options);
    let phases = phases(&whole).ok_or(ConvSetupError::Unknown)?;
    let dtypes = elems(out_grad.dtype, weights.dtype, out_grad.dtype);
    let strategy = Strategy::Inferred {
        algorithm: ConvAlgorithm::SimpleSyncStrided,
        tile_kind: AcceleratedTileKind::Mma,
    };
    for phase in phases {
        let (filter, output) = phase_views(&weights, &in_grad, &phase, options.stride);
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

/// Whether the coordinates of a tensor of `extents` fit the layout's `u32`.
fn fits_coordinates(extents: &[usize]) -> bool {
    extents
        .iter()
        .try_fold(1usize, |size, extent| size.checked_mul(*extent))
        .is_some_and(|size| size <= u32::MAX as usize)
}
