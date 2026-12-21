use burn_backend::ops::{ConvOptions, ConvTransposeOptions, conv::calculate_padding_out};
use burn_std::{Metadata, Slice};
use core::ops::Range;
use cubek::convolution::components::ConvSetupError;

use crate::{
    kernel::{
        conv::{ConvTranspose3dStrategy, conv_transpose2d_direct_nhwc_into, conv_transpose3d},
        into_contiguous, slice, slice_assign_into,
    },
    ops::{permute_nchw_to_nhwc, permute_nhwc_to_nchw},
    tensor::CubeTensor,
};

/// The data gradient written into `in_grad`, which serves every data gradient, so it is the floor.
///
/// One and two spatial dims are a transposed convolution over the output gradient whose output
/// is `in_grad` itself, so asymmetric padding is the begin padding and the extents `in_grad` has.
/// The kernel sums in f32 for a half float and rounds once at the write. Three dims go through
/// `conv_transpose3d`, which has no channels-last kernel: it allocates its result over the padded
/// extents, copies the window `in_grad` covers into it and sums in the element type.
///
/// # Assumptions
///
/// What `ConvDataCall` states of its operands and `in_grad`.
pub(crate) fn dgrad_direct<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    in_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    match N {
        1 => direct_1d(out_grad, weights, in_grad, &options),
        2 => direct_2d(out_grad, weights, in_grad, &options),
        3 => direct_3d(out_grad, weights, in_grad, &options),
        _ => unimplemented!("Invalid dimensionality"),
    }
}

fn direct_2d<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    in_grad: CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let begin = options.padding_begin();
    conv_transpose2d_direct_nhwc_into(
        out_grad,
        weights,
        None,
        ConvTransposeOptions::new(
            [options.stride[0], options.stride[1]],
            [begin[0], begin[1]],
            [0, 0],
            [options.dilation[0], options.dilation[1]],
            options.groups,
        ),
        in_grad,
    )
}

/// A 1D data gradient as a 2D one whose width is a single column, through views of the tensors.
fn direct_1d<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    in_grad: CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let begin = options.padding_begin();
    conv_transpose2d_direct_nhwc_into(
        with_unit_column(out_grad),
        with_unit_column(weights),
        None,
        ConvTransposeOptions::new(
            [options.stride[0], 1],
            [begin[0], 0],
            [0, 0],
            [options.dilation[0], 1],
            options.groups,
        ),
        with_unit_column(in_grad),
    )
}

/// `tensor`, `[.., length, channels]`, seen as `[.., length, 1, channels]` over its own buffer.
fn with_unit_column(tensor: CubeTensor) -> CubeTensor {
    let mut shape = tensor.meta.shape().to_vec();
    let mut strides = tensor.meta.strides().to_vec();
    let column = shape.len() - 1;
    shape.insert(column, 1);
    strides.insert(column, strides[column - 1]);
    let mut view = tensor;
    *view.meta = Metadata::new(shape, strides);
    view
}

fn direct_3d<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    in_grad: CubeTensor,
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let in_shape = in_grad.meta.shape().to_vec();
    let out_shape = out_grad.meta.shape().to_vec();
    let kernel = weights.meta.shape()[1..4].to_vec();
    // Without padding over the padded extents, then the window `in_grad` covers: the transposed
    // convolution's own padding is symmetric.
    let padded: [usize; 3] = core::array::from_fn(|axis| {
        in_shape[axis + 1] + options.padding[axis].0 + options.padding[axis].1
    });
    let padding_out: [usize; 3] = core::array::from_fn(|axis| {
        calculate_padding_out(
            kernel[axis],
            options.stride[axis],
            0,
            options.dilation[axis],
            padded[axis],
            out_shape[axis + 1],
        )
    });
    let transposed = conv_transpose3d(
        permute_nhwc_to_nchw(out_grad),
        permute_nhwc_to_nchw(weights),
        None,
        ConvTransposeOptions::new(
            [options.stride[0], options.stride[1], options.stride[2]],
            [0; 3],
            padding_out,
            [
                options.dilation[0],
                options.dilation[1],
                options.dilation[2],
            ],
            options.groups,
        ),
        ConvTranspose3dStrategy::default(),
    )?;
    let mut window: Vec<Range<usize>> = in_shape.iter().map(|&size| 0..size).collect();
    for axis in 0..3 {
        let begin = options.padding[axis].0;
        window[axis + 1] = begin..begin + in_shape[axis + 1];
    }
    let region: Vec<Slice> = in_shape.iter().map(|&size| Slice::from(0..size)).collect();
    slice_assign_into(
        in_grad,
        &region,
        into_contiguous(slice(permute_nchw_to_nhwc(transposed), &window)),
    );
    Ok(())
}

/// The floor against the definition of a data gradient, computed on the host.
#[cfg(all(
    test,
    any(
        feature = "wgpu",
        feature = "metal",
        feature = "cpu",
        feature = "cuda",
        feature = "hip"
    )
))]
mod tests {
    use super::*;
    use crate::{
        CubeDevice,
        ops::{from_data, into_data_sync, numeric::empty_device_contiguous_dtype},
    };
    use burn_backend::ops::conv::calculate_conv_output_sizes;
    use burn_std::TensorData;

    fn data(len: usize, seed: u32) -> Vec<f32> {
        (0..len as u32)
            .map(|i| {
                ((i.wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 97) as f32 / 97.0 - 0.5
            })
            .collect()
    }

    /// Calls `visit` with every index of a tensor of `extents`, last axis fastest.
    fn for_each_index(extents: &[usize], mut visit: impl FnMut(&[usize])) {
        let total = extents.iter().product::<usize>();
        let mut index = vec![0; extents.len()];
        for flat in 0..total {
            let mut rest = flat;
            for axis in (0..extents.len()).rev() {
                index[axis] = rest % extents[axis];
                rest /= extents[axis];
            }
            visit(&index);
        }
    }

    fn offset(extents: &[usize], index: &[usize]) -> usize {
        index
            .iter()
            .zip(extents)
            .fold(0, |offset, (&at, &extent)| offset * extent + at)
    }

    /// Scatters every output gradient through the weight onto the input position its tap read,
    /// which is what a data gradient is. Deliberately unlike the kernel, which gathers.
    fn reference<const N: usize>(
        out_grad: &[f32],
        weight: &[f32],
        [batch, out_channels, in_channels]: [usize; 3],
        [in_spatial, out_spatial, kernel]: [&[usize]; 3],
        options: &ConvOptions<N>,
    ) -> Vec<f32> {
        let in_per_group = in_channels / options.groups;
        let out_per_group = out_channels / options.groups;
        let in_positions = in_spatial.iter().product::<usize>();
        let out_positions = out_spatial.iter().product::<usize>();
        let taps = kernel.iter().product::<usize>();
        let mut grad = vec![0f32; batch * in_positions * in_channels];
        for b in 0..batch {
            for_each_index(out_spatial, |at| {
                for_each_index(kernel, |tap| {
                    let mut position = vec![0; N];
                    for axis in 0..N {
                        let read = (at[axis] * options.stride[axis]
                            + tap[axis] * options.dilation[axis])
                            as isize
                            - options.padding[axis].0 as isize;
                        if read < 0 || read >= in_spatial[axis] as isize {
                            return;
                        }
                        position[axis] = read as usize;
                    }
                    let into = (b * in_positions + offset(in_spatial, &position)) * in_channels;
                    for oc in 0..out_channels {
                        let group = oc / out_per_group;
                        let from = (b * out_positions + offset(out_spatial, at)) * out_channels;
                        let filter = (oc * taps + offset(kernel, tap)) * in_per_group;
                        for ic in 0..in_per_group {
                            grad[into + group * in_per_group + ic] +=
                                out_grad[from + oc] * weight[filter + ic];
                        }
                    }
                });
            });
        }
        grad
    }

    #[track_caller]
    fn assert_floor_matches<const N: usize>(
        case: &str,
        batch: usize,
        in_spatial: [usize; N],
        [in_channels, out_channels]: [usize; 2],
        kernel: [usize; N],
        options: ConvOptions<N>,
    ) {
        let device = CubeDevice::default();
        let out_spatial = calculate_conv_output_sizes(
            &kernel,
            &options.stride,
            &options.padding,
            &options.dilation,
            &in_spatial,
        );
        let shape = |outer: usize, spatial: &[usize], channels: usize| {
            [&[outer], spatial, &[channels]].concat()
        };
        let weight_shape = shape(out_channels, &kernel, in_channels / options.groups);
        let out_grad_shape = shape(batch, &out_spatial, out_channels);
        let in_grad_shape = shape(batch, &in_spatial, in_channels);
        let weight = data(weight_shape.iter().product(), 2);
        let out_grad = data(out_grad_shape.iter().product(), 1);

        let expected = reference(
            &out_grad,
            &weight,
            [batch, out_channels, in_channels],
            [&in_spatial, &out_spatial, &kernel],
            &options,
        );

        let in_grad = empty_device_contiguous_dtype(
            device.client(),
            device.clone(),
            in_grad_shape.into(),
            burn_std::DType::F32,
        );
        dgrad_direct::<N>(
            from_data(TensorData::new(out_grad, out_grad_shape), &device),
            from_data(TensorData::new(weight, weight_shape), &device),
            in_grad.clone(),
            options,
        )
        .expect("the floor serves every data gradient");

        let actual = into_data_sync(in_grad).try_to_vec::<f32>().unwrap();
        assert_eq!(
            actual.len(),
            expected.len(),
            "{case}: element counts differ"
        );
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() < 1e-4, "{case}: at {i}, got {a}, want {e}");
        }
    }

    #[test]
    fn the_floor_matches_the_definition_in_two_dims() {
        let options = |stride, padding, dilation, groups| {
            ConvOptions::<2>::new_with_padding(stride, padding, dilation, groups)
        };
        let cases = [
            ("plain", [4, 6], options([1; 2], [(1, 1); 2], [1; 2], 1)),
            ("strided", [4, 6], options([2, 3], [(0, 0); 2], [1; 2], 1)),
            (
                "padded asymmetrically",
                [4, 6],
                options([1; 2], [(2, 1), (1, 2)], [1; 2], 1),
            ),
            (
                "dilated",
                [4, 6],
                options([1; 2], [(2, 2), (3, 3)], [2, 3], 1),
            ),
            ("grouped", [4, 6], options([1; 2], [(1, 1); 2], [1; 2], 2)),
            ("depthwise", [6, 6], options([1; 2], [(1, 1); 2], [1; 2], 6)),
            (
                "strided, dilated, grouped and asymmetric",
                [4, 6],
                options([2, 1], [(1, 0), (0, 2)], [1, 2], 2),
            ),
        ];
        for (case, channels, options) in cases {
            assert_floor_matches(case, 2, [6, 7], channels, [3, 3], options);
        }
    }

    #[test]
    fn the_floor_matches_the_definition_in_one_dim() {
        let options = ConvOptions::<1>::new_with_padding([2], [(1, 0)], [2], 1);
        assert_floor_matches("strided and dilated", 2, [9], [4, 6], [3], options);
        let grouped = ConvOptions::<1>::new_with_padding([1], [(2, 1)], [1], 2);
        assert_floor_matches("grouped", 2, [9], [4, 6], [3], grouped);
    }

    #[test]
    fn the_floor_matches_the_definition_in_three_dims() {
        let options =
            ConvOptions::<3>::new_with_padding([1, 2, 1], [(1, 0), (0, 1), (1, 1)], [1; 3], 1);
        assert_floor_matches("asymmetric", 1, [4, 5, 4], [2, 3], [3, 2, 3], options);
    }

    /// Four input channels each summing `terms` products of `0.3` and `0.1` over the output
    /// channels, as the floor sums them wide and rounds once.
    fn assert_long_reduction_is_rounded_once<E: burn_std::Element + Copy>(
        encode: impl Fn(f32) -> E,
        decode: impl Fn(E) -> f32,
        relative_tolerance: f64,
    ) {
        const TERMS: usize = 4096;
        const CHANNELS: usize = 4;
        let device = CubeDevice::default();
        let out_grad = from_data(
            TensorData::new(vec![encode(0.3); TERMS], [1, 1, 1, TERMS]),
            &device,
        );
        let weights = from_data(
            TensorData::new(vec![encode(0.1); TERMS * CHANNELS], [TERMS, 1, 1, CHANNELS]),
            &device,
        );
        let in_grad = empty_device_contiguous_dtype(
            device.client(),
            device,
            [1, 1, 1, CHANNELS].into(),
            out_grad.dtype,
        );
        dgrad_direct::<2>(
            out_grad,
            weights,
            in_grad.clone(),
            ConvOptions::new([1; 2], [0; 2], [1; 2], 1),
        )
        .expect("the floor serves every data gradient");

        let expected =
            TERMS as f64 * f64::from(decode(encode(0.3))) * f64::from(decode(encode(0.1)));
        for value in into_data_sync(in_grad).try_to_vec::<E>().unwrap() {
            let value = f64::from(decode(value));
            assert!(
                (value - expected).abs() <= expected * relative_tolerance,
                "got {value}, want {expected}"
            );
        }
    }

    #[test]
    fn a_long_f16_data_gradient_reduction_is_rounded_once() {
        assert_long_reduction_is_rounded_once(
            burn_std::f16::from_f32,
            burn_std::f16::to_f32,
            2f64.powi(-10),
        );
    }

    #[test]
    fn a_long_bf16_data_gradient_reduction_is_rounded_once() {
        assert_long_reduction_is_rounded_once(
            burn_std::bf16::from_f32,
            burn_std::bf16::to_f32,
            2f64.powi(-8),
        );
    }
}
