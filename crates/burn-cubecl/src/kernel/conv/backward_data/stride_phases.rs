use burn_backend::{cubecl::dtype_to_storage_type, ops::ConvOptions};
use burn_std::Metadata;
use cubek::{
    convolution::{
        AcceleratedTileKind, ConvAlgorithm, ConvolutionArgs, ConvolutionInputs, Strategy,
        components::ConvSetupError, launch_ref,
    },
    matmul::definition::{MatmulElems, MatmulGlobalElems},
    std::InputBinding,
};

use crate::{CubeDevice, tensor::CubeTensor};

/// Selects one residue in each NHWC spatial axis using metadata and a storage offset.
/// Preserves rank, batch, channels, dtype, and device. Spatial axes shrink by `stride`.
/// Requires untiled rank `N + 2` storage, in-range starts, and aligned phase offsets.
fn spatial_phase<const N: usize>(
    tensor: &CubeTensor,
    start: &[usize; N],
    stride: &[usize; N],
) -> CubeTensor {
    let mut shape = tensor.meta.shape().to_vec();
    let mut strides = tensor.meta.strides().to_vec();
    let mut offset = 0;
    for axis in 0..N {
        offset += start[axis] * strides[axis + 1];
        shape[axis + 1] = (shape[axis + 1] - start[axis]).div_ceil(stride[axis]);
        strides[axis + 1] *= stride[axis];
    }
    CubeTensor::new(
        tensor.client.clone(),
        tensor
            .handle
            .clone()
            .offset_start((offset * tensor.dtype.size()) as u64),
        Metadata::new(shape, strides),
        tensor.device.clone(),
        tensor.dtype,
    )
}

/// Computes NHWC input gradients from NHWC output gradients and channel-last weights into
/// `in_grad`.
/// Splits input pixels by their spatial coordinates modulo the convolution stride.
/// Each phase uses a unit-stride convolution with only the matching filter taps.
///
/// Declines, before launching anything, what its views cannot read: the operands are read as they
/// are, never copied.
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
    let phase_count = options.stride.iter().product::<usize>();
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype_to_storage_type(out_grad.dtype),
        rhs: dtype_to_storage_type(weights.dtype),
        out: dtype_to_storage_type(out_grad.dtype),
    });
    let strategy = Strategy::Inferred {
        algorithm: ConvAlgorithm::SimpleSyncStrided,
        tile_kind: AcceleratedTileKind::Mma,
    };
    for mut phase in 0..phase_count {
        let mut input_start = [0; N];
        let mut weight_start = [0; N];
        let mut padding = [0; N];
        for axis in (0..N).rev() {
            input_start[axis] = phase % options.stride[axis];
            phase /= options.stride[axis];
            let shifted = input_start[axis] + options.padding[axis].0;
            weight_start[axis] = shifted % options.stride[axis];
            padding[axis] = shifted / options.stride[axis];
        }
        if (0..N).any(|axis| input_start[axis] >= input_grad.meta.shape()[axis + 1]) {
            continue;
        }
        let output = spatial_phase(input_grad, &input_start, &options.stride);
        let filter = spatial_phase(weights, &weight_start, &options.stride);
        launch_ref::<N>(
            &strategy,
            &out_grad.client,
            ConvolutionInputs::BackwardData {
                out_grad: InputBinding::new(
                    (*out_grad).clone().binding(),
                    dtype_to_storage_type(out_grad.dtype),
                ),
                weights: InputBinding::new(filter.binding(), dtype_to_storage_type(weights.dtype)),
                in_grad: output.binding(),
            },
            ConvolutionArgs {
                stride: [1; N],
                padding,
                dilation: [1; N],
            },
            dtypes.clone(),
        )?;
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::ops::numeric::empty_device_contiguous_dtype;
    use burn_backend::{TensorData, ops::conv::calculate_conv_output_sizes};
    use cubek::matmul::definition::MatmulSetupError;

    /// Checks NHWC input gradients against host accumulation of each output-gradient contribution.
    fn assert_input_gradient(
        kernel: [usize; 2],
        options: ConvOptions<2>,
        strided_weights: bool,
        channels: usize,
        check_kernel: bool,
    ) {
        let device = CubeDevice::cuda(0).unwrap();
        let probe = crate::ops::from_data(TensorData::new(vec![0.0_f32], [1]), &device);
        let channels = (probe.client.properties().io_width() as usize / 8 / 4).max(channels);
        let shape = [2, 11, 13, channels];
        let weight_shape = [8, kernel[0], kernel[1], channels];
        let weights: Vec<f32> = (0..weight_shape.iter().product())
            .map(|i| ((i % 11) as i32 - 5) as f32 / 8.0)
            .collect();
        let mut weights = crate::ops::from_data(TensorData::new(weights, weight_shape), &device);
        if strided_weights {
            weights = crate::ops::swap_dims(weights, 1, 2);
        }
        let kernel = [weights.meta.shape()[1], weights.meta.shape()[2]];
        let weight_values = crate::ops::into_data_sync(weights.clone())
            .try_to_vec::<f32>()
            .unwrap();
        let out_spatial = calculate_conv_output_sizes(
            &kernel,
            &options.stride,
            &options.padding,
            &options.dilation,
            &shape[1..3],
        );
        let grad_shape = [2, out_spatial[0], out_spatial[1], 8];
        let grad_values: Vec<f32> = (0..grad_shape.iter().product())
            .map(|i| ((i % 7) as i32 - 3) as f32 / 4.0)
            .collect();
        let mut expected = vec![0.0; shape.iter().product()];
        for b in 0..2 {
            for y in 0..out_spatial[0] {
                for x in 0..out_spatial[1] {
                    for ky in 0..kernel[0] {
                        for kx in 0..kernel[1] {
                            let input_y = (y * options.stride[0] + ky) as isize
                                - options.padding[0].0 as isize;
                            let input_x = (x * options.stride[1] + kx) as isize
                                - options.padding[1].0 as isize;
                            if !(0..11).contains(&input_y) || !(0..13).contains(&input_x) {
                                continue;
                            }
                            for co in 0..8 {
                                for ci in 0..channels {
                                    expected[((b * 11 + input_y as usize) * 13
                                        + input_x as usize)
                                        * channels
                                        + ci] += grad_values
                                        [((b * out_spatial[0] + y) * out_spatial[1] + x) * 8 + co]
                                        * weight_values[((co * kernel[0] + ky) * kernel[1] + kx)
                                            * channels
                                            + ci];
                                }
                            }
                        }
                    }
                }
            }
        }
        let grad = crate::ops::from_data(TensorData::new(grad_values, grad_shape), &device);
        let output = || {
            empty_device_contiguous_dtype(
                grad.client.clone(),
                device.clone(),
                shape.into(),
                grad.dtype,
            )
        };
        let checked = output();
        let result = dgrad_stride_phases(
            grad.clone(),
            weights.clone(),
            checked.clone(),
            options.clone(),
        );
        if lacks_f32_tile(&result) {
            return;
        }
        result.unwrap();
        assert_values(checked, &expected);
        if check_kernel {
            let launched = output();
            launch_phases(&grad, &weights, &launched, &options).unwrap();
            assert_values(launched, &expected);
        }
    }

    /// A card with no f32 matrix instruction has no tile for these f32 problems: the kernel is
    /// not meant to run there, so the test skips.
    fn lacks_f32_tile(result: &Result<(), ConvSetupError>) -> bool {
        matches!(
            result,
            Err(ConvSetupError::Matmul(MatmulSetupError::Unavailable(_)))
        )
    }

    /// Checks rank-four NHWC values in batch, row, column, channel order.
    fn assert_values(output: CubeTensor, expected: &[f32]) {
        let actual = crate::ops::into_data_sync(output)
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual, expected, "input-gradient element {index}");
        }
    }

    #[test]
    fn stride_phases_match_host_input_gradients() {
        assert_input_gradient(
            [4, 4],
            ConvOptions::new([2; 2], [0; 2], [1; 2], 1),
            false,
            32,
            true,
        );
    }

    #[test]
    fn stride_phases_handle_asymmetric_padding_and_unequal_strides() {
        assert_input_gradient(
            [3, 4],
            ConvOptions::new_with_padding([2, 3], [(1, 2), (2, 1)], [1; 2], 1),
            false,
            32,
            true,
        );
    }

    #[test]
    fn stride_phases_handle_strided_weights() {
        assert_input_gradient(
            [4, 4],
            ConvOptions::new([2; 2], [1; 2], [1; 2], 1),
            true,
            32,
            true,
        );
    }

    #[test]
    fn stride_phases_support_small_channel_counts() {
        assert_input_gradient(
            [3, 4],
            ConvOptions::new_with_padding([2, 3], [(1, 2), (2, 1)], [1; 2], 1),
            false,
            4,
            false,
        );
    }
    #[test]
    fn stride_phases_decline_channel_strided_weights_without_launching() {
        let device = CubeDevice::cuda(0).unwrap();
        let weights: Vec<f32> = (0..8 * 32 * 4 * 4)
            .map(|index| (index % 7) as f32 / 8.0)
            .collect();
        let weights = crate::ops::from_data(TensorData::new(weights, [8, 32, 4, 4]), &device);
        let weights = crate::ops::permute_nchw_to_nhwc(weights);
        assert_ne!(weights.meta.strides()[3], 1);
        let gradients: Vec<f32> = (0..2 * 4 * 5 * 8)
            .map(|index| (index % 5) as f32 / 4.0)
            .collect();
        let gradients = crate::ops::from_data(TensorData::new(gradients, [2, 4, 5, 8]), &device);
        let in_grad = empty_device_contiguous_dtype(
            gradients.client.clone(),
            device,
            [2, 11, 13, 32].into(),
            gradients.dtype,
        );
        let options = ConvOptions::new([2; 2], [0; 2], [1; 2], 1);
        assert!(dgrad_stride_phases(gradients, weights, in_grad, options).is_err());
    }
}
