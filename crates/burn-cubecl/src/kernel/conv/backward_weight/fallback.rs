use burn_backend::ops::ConvOptions;
use burn_std::{DType, Slice};
use cubek::convolution::components::ConvSetupError;

use crate::{
    kernel::{cast, conv::conv_direct, into_contiguous_aligned, slice, slice_assign_into},
    ops::{numeric::empty_device_contiguous_dtype, permute, reshape, swap_dims},
    tensor::CubeTensor,
};

/// The weight gradient as a direct convolution of the input by the output gradient, written into
/// `weight_grad`: the batch and the input channels trade places, through copies of the operands
/// that are a workspace of this call. It serves every weight gradient, so it is the floor.
///
/// The kernel sums in its element type, which a half float loses over the batch and the image, so
/// a half float gradient is computed in f32 and cast back.
pub(crate) fn wgrad_direct<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    in_f32(input, out_grad, weight_grad, options, direct_f32::<N>)
}

/// Runs `launch` on f32 operands and an f32 gradient, then casts the gradient into `weight_grad`
/// when that is not f32.
fn in_f32<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
    launch: fn(CubeTensor, CubeTensor, CubeTensor, ConvOptions<N>) -> Result<(), ConvSetupError>,
) -> Result<(), ConvSetupError> {
    if weight_grad.dtype == DType::F32 {
        return launch(input, out_grad, weight_grad, options);
    }
    let dtype = weight_grad.dtype;
    let wide = empty_device_contiguous_dtype(
        weight_grad.client.clone(),
        weight_grad.device.clone(),
        weight_grad.meta.shape().clone(),
        DType::F32,
    );
    launch(
        cast(input, DType::F32),
        cast(out_grad, DType::F32),
        wide.clone(),
        options,
    )?;
    let region: Vec<Slice> = wide
        .meta
        .shape()
        .iter()
        .map(|&size| Slice::from(0..size))
        .collect();
    slice_assign_into(weight_grad, &region, cast(wide, dtype));
    Ok(())
}

fn direct_f32<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let dim_c = input.meta.num_dims() - 1;
    if options.groups > 1 && options.groups == input.meta.shape()[dim_c] {
        return folded_f32(input, out_grad, weight_grad, options);
    }
    let input = into_contiguous_aligned(swap_dims(input, 0, dim_c));
    let out_grad = into_contiguous_aligned(swap_dims(out_grad, 0, dim_c));
    match options.groups {
        1 => direct_swapped(input, out_grad, swap_dims(weight_grad, 0, dim_c), &options),
        _ => direct_per_group(input, out_grad, weight_grad, &options),
    }
}

/// The convolution of `input` `[C_in, ..spatial, N]` by `out_grad` `[C_out, ..taps, N]` written
/// into `out` `[C_in, ..kernel, C_out]`, which holds the first taps of the output when a stride
/// leaves some over.
fn direct_swapped<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    out: CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    // Stride and dilation trade places, because the gradient is the kernel: the step between its
    // taps is the convolution's stride, and the step between the image's is its dilation.
    let swapped =
        ConvOptions::new_with_padding(options.dilation, options.padding, options.stride, 1);
    conv_direct::<N>(input, out_grad, None, swapped, out)
}

fn direct_per_group<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let dim_c = input.meta.num_dims() - 1;
    let shape = weight_grad.meta.shape().to_vec();
    let (out_per_group, in_per_group) = (shape[0] / options.groups, shape[dim_c]);

    let mut group_shape = shape.clone();
    group_shape[0] = out_per_group;
    for group in 0..options.groups {
        let inputs = slice(
            input.clone(),
            &[group * in_per_group..(group + 1) * in_per_group],
        );
        let grads = slice(
            out_grad.clone(),
            &[group * out_per_group..(group + 1) * out_per_group],
        );
        let partial = empty_device_contiguous_dtype(
            weight_grad.client.clone(),
            weight_grad.device.clone(),
            group_shape.clone().into(),
            weight_grad.dtype,
        );
        direct_swapped(inputs, grads, swap_dims(partial.clone(), 0, dim_c), options)?;

        let mut region = vec![Slice::from(
            group * out_per_group..(group + 1) * out_per_group,
        )];
        region.extend(shape[1..].iter().map(|&size| Slice::from(0..size)));
        slice_assign_into(weight_grad.clone(), &region, partial);
    }
    Ok(())
}

/// The weight gradient of a depthwise convolution as one grouped direct convolution, written
/// into `weight_grad`: the batch is folded into the channels so a channel is one group.
pub(crate) fn wgrad_depthwise_folded<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    in_f32(input, out_grad, weight_grad, options, folded_f32::<N>)
}

fn folded_f32<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let rank = input.meta.num_dims();
    let dim_c = rank - 1;
    let batch_size = input.meta.shape()[0];
    let channels = input.meta.shape()[dim_c];
    if options.groups == 1 || options.groups != channels {
        return Err(ConvSetupError::Unknown);
    }

    // `[N, ..spatial, C]` -> `[1, ..spatial, C * N]`.
    let mut rolled_axes = (1..rank).collect::<Vec<_>>();
    rolled_axes.push(0);
    let mut image_shape = vec![1];
    image_shape.extend(input.meta.shape()[1..dim_c].iter().copied());
    image_shape.push(channels * batch_size);
    let image = reshape(permute(input, &rolled_axes), image_shape.into());

    // `[N, ..out spatial, C_out]` -> `[C_out, ..out spatial, N]`, the gradient read as `C_out`
    // filters of `N` channels, written into the gradient `[1, ..kernel, C_out]`.
    let filter = into_contiguous_aligned(swap_dims(out_grad, 0, dim_c));
    let swapped =
        ConvOptions::new_with_padding(options.dilation, options.padding, options.stride, channels);
    conv_direct::<N>(
        image,
        filter,
        None,
        swapped,
        swap_dims(weight_grad, 0, dim_c),
    )
}

#[cfg(all(test, any(feature = "cuda", feature = "vulkan", feature = "metal")))]
mod tests {
    use super::*;
    use crate::{
        CubeDevice,
        ops::{from_data, into_data_sync},
    };
    use burn_backend::{DType, TensorData};

    const BATCH: usize = 3;
    const SIZE: usize = 56;
    const KERNEL: usize = 3;

    fn values(len: usize, salt: usize) -> Vec<f32> {
        (0..len)
            .map(|index| ((index * 7 + salt) % 11) as f32 * 0.25 - 1.0)
            .collect()
    }

    fn output_size(options: &ConvOptions<2>, dim: usize) -> usize {
        let (begin, end) = options.padding[dim];
        (SIZE + begin + end - options.dilation[dim] * (KERNEL - 1) - 1) / options.stride[dim] + 1
    }

    /// The weight gradient of the NHWC `input` and `grad`, summed tap by tap on the host.
    fn reference(
        input: &[f32],
        grad: &[f32],
        options: &ConvOptions<2>,
        (cin, cout): (usize, usize),
    ) -> Vec<f32> {
        let (out_h, out_w) = (output_size(options, 0), output_size(options, 1));
        let (in_per_group, out_per_group) = (cin / options.groups, cout / options.groups);
        let mut expected = vec![0.0; cout * KERNEL * KERNEL * in_per_group];
        for out in 0..cout {
            let group = out / out_per_group;
            for (tap_y, tap_x) in (0..KERNEL).flat_map(|y| (0..KERNEL).map(move |x| (y, x))) {
                for local in 0..in_per_group {
                    let mut sum = 0.0;
                    for (batch, y, x) in (0..BATCH).flat_map(|b| {
                        (0..out_h).flat_map(move |y| (0..out_w).map(move |x| (b, y, x)))
                    }) {
                        let at = |tap: usize, pos: usize, dim: usize| {
                            (pos * options.stride[dim] + tap * options.dilation[dim]) as isize
                                - options.padding[dim].0 as isize
                        };
                        let (read_y, read_x) = (at(tap_y, y, 0), at(tap_x, x, 1));
                        if (0..SIZE as isize).contains(&read_y)
                            && (0..SIZE as isize).contains(&read_x)
                        {
                            let read = ((batch * SIZE + read_y as usize) * SIZE + read_x as usize)
                                * cin
                                + group * in_per_group
                                + local;
                            let grad_at = ((batch * out_h + y) * out_w + x) * cout + out;
                            sum += input[read] * grad[grad_at];
                        }
                    }
                    expected[((out * KERNEL + tap_y) * KERNEL + tap_x) * in_per_group + local] =
                        sum;
                }
            }
        }
        expected
    }

    fn assert_floor_matches_reference(options: ConvOptions<2>) {
        assert_matches_reference((4, 6), options);
    }

    fn assert_matches_reference((cin, cout): (usize, usize), options: ConvOptions<2>) {
        assert_matches_reference_in(wgrad_direct::<2>, DType::F32, (cin, cout), options);
    }

    fn assert_matches_reference_in(
        launch: fn(
            CubeTensor,
            CubeTensor,
            CubeTensor,
            ConvOptions<2>,
        ) -> Result<(), ConvSetupError>,
        dtype: DType,
        (cin, cout): (usize, usize),
        options: ConvOptions<2>,
    ) {
        let device = CubeDevice::default();
        let (out_h, out_w) = (output_size(&options, 0), output_size(&options, 1));
        let in_per_group = cin / options.groups;
        let input = values(BATCH * SIZE * SIZE * cin, 1);
        let grad = values(BATCH * out_h * out_w * cout, 5);
        let expected = reference(&input, &grad, &options, (cin, cout));

        let weight_shape = [cout, KERNEL, KERNEL, in_per_group];
        let weight_grad = empty_device_contiguous_dtype(
            device.client(),
            device.clone(),
            weight_shape.into(),
            dtype,
        );
        let tensor = |data: Vec<f32>, shape: [usize; 4]| {
            from_data(TensorData::new(data, shape).convert_dtype(dtype), &device)
        };
        launch(
            tensor(input, [BATCH, SIZE, SIZE, cin]),
            tensor(grad, [BATCH, out_h, out_w, cout]),
            weight_grad.clone(),
            options,
        )
        .unwrap();

        let actual = into_data_sync(weight_grad)
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let peak = expected
            .iter()
            .fold(0f32, |peak, value| peak.max(value.abs()));
        let tolerance = if dtype == DType::F32 {
            1e-3
        } else {
            peak * 2e-3
        };
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                (actual - expected).abs() <= tolerance,
                "{actual} != {expected}"
            );
        }
    }

    #[test]
    fn the_floor_writes_a_strided_padded_gradient_through_the_swapped_view() {
        assert_floor_matches_reference(ConvOptions::new([2, 2], [1, 1], [1, 1], 1));
    }

    #[test]
    fn the_floor_writes_a_dilated_asymmetric_gradient_through_the_swapped_view() {
        assert_floor_matches_reference(ConvOptions::new_with_padding(
            [1, 2],
            [(0, 2), (1, 0)],
            [2, 1],
            1,
        ));
    }

    #[test]
    fn the_floor_writes_each_group_into_its_own_slice_of_the_gradient() {
        assert_floor_matches_reference(ConvOptions::new([1, 1], [1, 1], [1, 1], 2));
    }

    #[test]
    fn a_depthwise_gradient_with_a_multiplier_is_written_in_one_folded_launch() {
        assert_matches_reference((4, 8), ConvOptions::new([2, 1], [1, 1], [1, 1], 4));
    }

    #[test]
    fn a_wide_depthwise_gradient_is_written_in_one_folded_launch() {
        assert_matches_reference((64, 64), ConvOptions::new([1, 1], [1, 1], [1, 1], 64));
    }

    #[test]
    fn a_half_float_depthwise_gradient_keeps_its_sums() {
        assert_matches_reference_in(
            wgrad_direct::<2>,
            DType::F16,
            (64, 64),
            ConvOptions::new([1, 1], [1, 1], [1, 1], 64),
        );
    }

    #[test]
    fn a_half_float_dense_gradient_keeps_its_sums() {
        assert_matches_reference_in(
            wgrad_direct::<2>,
            DType::F16,
            (16, 16),
            ConvOptions::new([1, 1], [1, 1], [1, 1], 1),
        );
    }

    fn entry_matches_reference(strategy: crate::kernel::conv::ConvStrategy) {
        use crate::ops::permute;
        let (device, dtype, (cin, cout)) = (CubeDevice::default(), DType::F16, (64, 64));
        let options = ConvOptions::new([1, 1], [1, 1], [1, 1], 64);
        let (out_h, out_w) = (output_size(&options, 0), output_size(&options, 1));
        let input = values(BATCH * SIZE * SIZE * cin, 1);
        let grad = values(BATCH * out_h * out_w * cout, 5);
        let expected = reference(&input, &grad, &options, (cin, cout));
        let nchw = |data: Vec<f32>, shape: [usize; 4]| {
            let tensor = from_data(TensorData::new(data, shape).convert_dtype(dtype), &device);
            permute(tensor, &[0, 3, 1, 2])
        };
        let out = crate::kernel::conv::conv_weight_backward::<2>(
            nchw(input, [BATCH, SIZE, SIZE, cin]),
            nchw(grad, [BATCH, out_h, out_w, cout]),
            [cout, 1, KERNEL, KERNEL].into(),
            options,
            strategy,
        )
        .unwrap();
        let actual = into_data_sync(permute(out, &[0, 2, 3, 1]))
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let peak = expected
            .iter()
            .fold(0f32, |peak, value| peak.max(value.abs()));
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                (actual - expected).abs() <= peak * 2e-3,
                "{actual} != {expected}"
            );
        }
    }

    #[test]
    fn the_direct_entry_keeps_a_half_float_depthwise_gradient() {
        entry_matches_reference(crate::kernel::conv::ConvStrategy::Direct);
    }

    #[cfg(feature = "autotune")]
    #[test]
    fn the_autotuned_entry_keeps_a_half_float_depthwise_gradient() {
        entry_matches_reference(crate::kernel::conv::ConvStrategy::Autotune);
    }

    #[test]
    fn the_folded_launch_keeps_a_half_float_depthwise_gradient() {
        assert_matches_reference_in(
            wgrad_depthwise_folded::<2>,
            DType::F16,
            (64, 64),
            ConvOptions::new([1, 1], [1, 1], [1, 1], 64),
        );
    }
}
