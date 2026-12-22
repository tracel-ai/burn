//! The tiled split against the host, on a device.

use super::tile::dgrad_tile_phases;
use crate::{
    CubeDevice,
    ops::{from_data, into_data_sync, swap_dims},
    tensor::CubeTensor,
};
use burn_backend::{
    DType, TensorData,
    ops::{ConvOptions, conv::calculate_conv_output_sizes},
};
use cubek::{convolution::kernels::tiled::CubeStagedConvCandidate, std::Hardware};

/// Checks every tile setting that serves the split against host accumulation of each output-gradient
/// contribution, over values whose sums `f16` holds exactly.
fn assert_input_gradient(
    kernel: [usize; 2],
    options: ConvOptions<2>,
    strided_weights: bool,
    channels: usize,
) {
    let device = CubeDevice::cuda(0).unwrap();
    let shape = [2, 11, 13, channels];
    let weight_shape = [8, kernel[0], kernel[1], channels];
    let weights: Vec<f32> = (0..weight_shape.iter().product())
        .map(|i| ((i % 11) as i32 - 5) as f32 / 8.0)
        .collect();
    let mut weights = half(weights, weight_shape, &device);
    if strided_weights {
        weights = swap_dims(weights, 1, 2);
    }
    let kernel = [weights.meta.shape()[1], weights.meta.shape()[2]];
    let weight_values = values(weights.clone());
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
                        let input_y =
                            (y * options.stride[0] + ky) as isize - options.padding[0].0 as isize;
                        let input_x =
                            (x * options.stride[1] + kx) as isize - options.padding[1].0 as isize;
                        if !(0..11).contains(&input_y) || !(0..13).contains(&input_x) {
                            continue;
                        }
                        for co in 0..8 {
                            for ci in 0..channels {
                                expected[((b * 11 + input_y as usize) * 13 + input_x as usize)
                                    * channels
                                    + ci] += grad_values
                                    [((b * out_spatial[0] + y) * out_spatial[1] + x) * 8 + co]
                                    * weight_values
                                        [((co * kernel[0] + ky) * kernel[1] + kx) * channels + ci];
                            }
                        }
                    }
                }
            }
        }
    }
    let grad = half(grad_values, grad_shape, &device);
    let settings = CubeStagedConvCandidate::list(&Hardware::from_client(&grad.client));
    let written = settings.iter().filter_map(|setting| {
        let in_grad = half(vec![UNWRITTEN; expected.len()], shape, &device);
        dgrad_tile_phases(setting, &grad, &weights, &in_grad, &options).ok()?;
        Some((setting.settings(), values(in_grad)))
    });
    let written: Vec<_> = written.collect();
    if settings.is_empty() {
        println!("skipped: the device lists no tile setting");
        return;
    }
    assert!(!written.is_empty(), "no tile setting serves the split");
    for (setting, actual) in written {
        let wrong = (0..expected.len()).find(|&index| actual[index] != expected[index]);
        let wrong = wrong.map(|index| (index, actual[index], expected[index]));
        assert_eq!(wrong, None, "{setting}: element, written, expected");
    }
}

/// A value no input gradient holds.
const UNWRITTEN: f32 = 100.0;

fn half(values: Vec<f32>, shape: [usize; 4], device: &CubeDevice) -> CubeTensor {
    from_data(
        TensorData::new(values, shape).convert_dtype(DType::F16),
        device,
    )
}

fn values(tensor: CubeTensor) -> Vec<f32> {
    into_data_sync(tensor)
        .convert_dtype(DType::F32)
        .try_to_vec()
        .unwrap()
}

#[test]
fn stride_phases_match_host_input_gradients() {
    assert_input_gradient(
        [4, 4],
        ConvOptions::new([2; 2], [0; 2], [1; 2], 1),
        false,
        32,
    );
}

#[test]
fn stride_phases_handle_asymmetric_padding_and_unequal_strides() {
    assert_input_gradient(
        [3, 4],
        ConvOptions::new_with_padding([2, 3], [(1, 2), (2, 1)], [1; 2], 1),
        false,
        32,
    );
}

#[test]
fn stride_phases_handle_strided_weights() {
    assert_input_gradient(
        [4, 4],
        ConvOptions::new([2; 2], [1; 2], [1; 2], 1),
        true,
        32,
    );
}

#[test]
fn stride_phases_support_small_channel_counts() {
    assert_input_gradient(
        [3, 4],
        ConvOptions::new_with_padding([2, 3], [(1, 2), (2, 1)], [1; 2], 1),
        false,
        4,
    );
}

#[test]
fn stride_phases_pad_their_ends_apart_from_their_beginnings() {
    assert_input_gradient(
        [6, 7],
        ConvOptions::new([2; 2], [2, 3], [1; 2], 1),
        false,
        32,
    );
}

#[test]
fn stride_phases_write_zero_where_no_window_reads() {
    assert_input_gradient(
        [4, 3],
        ConvOptions::new([3, 3], [0; 2], [1; 2], 1),
        false,
        32,
    );
}

#[test]
fn stride_phases_of_one_tap_match_host_input_gradients() {
    assert_input_gradient(
        [2, 3],
        ConvOptions::new([2, 3], [0; 2], [1; 2], 1),
        false,
        32,
    );
}

#[test]
fn a_data_gradient_at_stride_one_does_not_split() {
    let device = CubeDevice::cuda(0).unwrap();
    let zeros = |shape: [usize; 4]| half(vec![0.0; shape.iter().product()], shape, &device);
    let (grad, weights) = (zeros([1, 4, 4, 8]), zeros([8, 3, 3, 8]));
    let options = ConvOptions::new([1; 2], [1; 2], [1; 2], 1);
    for setting in CubeStagedConvCandidate::list(&Hardware::from_client(&grad.client)) {
        let in_grad = zeros([1, 4, 4, 8]);
        assert!(dgrad_tile_phases(&setting, &grad, &weights, &in_grad, &options).is_err());
    }
}
