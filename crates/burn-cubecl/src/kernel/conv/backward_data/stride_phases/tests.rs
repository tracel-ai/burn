//! Both splits against the host, on a device.

use super::{gemm::dgrad_stride_phases, tile::dgrad_tile_phases};
use crate::{
    CubeDevice,
    ops::{from_data, into_data_sync, permute_nchw_to_nhwc, swap_dims},
    tensor::CubeTensor,
};
use burn_backend::{
    DType, TensorData,
    ops::{ConvOptions, conv::calculate_conv_output_sizes},
};
use cubek::{
    convolution::{components::ConvSetupError, kernels::tiled::CubeStagedConvCandidate},
    matmul::definition::MatmulSetupError,
    std::Hardware,
};

/// A data gradient over values whose sums `f16` holds exactly, with the input gradient the host
/// accumulates from each output-gradient contribution.
struct Problem {
    options: ConvOptions<2>,
    weights: Vec<f32>,
    weight_shape: [usize; 4],
    strided_weights: bool,
    grad: Vec<f32>,
    grad_shape: [usize; 4],
    shape: [usize; 4],
    expected: Vec<f32>,
}

impl Problem {
    fn new(
        kernel: [usize; 2],
        options: ConvOptions<2>,
        strided_weights: bool,
        channels: usize,
    ) -> Self {
        let shape = [2, 11, 13, channels];
        let weight_shape = [8, kernel[0], kernel[1], channels];
        let weights: Vec<f32> = (0..weight_shape.iter().product())
            .map(|i| ((i % 11) as i32 - 5) as f32 / 8.0)
            .collect();
        // Strided weights swap the two spatial dims of the stored ones.
        let kernel = match strided_weights {
            true => [kernel[1], kernel[0]],
            false => kernel,
        };
        let stored = |co: usize, ky: usize, kx: usize, ci: usize| {
            let (row, column) = match strided_weights {
                true => (kx, ky),
                false => (ky, kx),
            };
            ((co * weight_shape[1] + row) * weight_shape[2] + column) * channels + ci
        };
        let out_spatial = calculate_conv_output_sizes(
            &kernel,
            &options.stride,
            &options.padding,
            &options.dilation,
            &shape[1..3],
        );
        let grad_shape = [2, out_spatial[0], out_spatial[1], 8];
        let grad: Vec<f32> = (0..grad_shape.iter().product())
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
                                        + ci] += grad
                                        [((b * out_spatial[0] + y) * out_spatial[1] + x) * 8 + co]
                                        * weights[stored(co, ky, kx, ci)];
                                }
                            }
                        }
                    }
                }
            }
        }
        Self {
            options,
            weights,
            weight_shape,
            strided_weights,
            grad,
            grad_shape,
            shape,
            expected,
        }
    }

    fn operands(&self, dtype: DType, device: &CubeDevice) -> (CubeTensor, CubeTensor) {
        let grad = tensor(self.grad.clone(), self.grad_shape, dtype, device);
        let weights = tensor(self.weights.clone(), self.weight_shape, dtype, device);
        match self.strided_weights {
            true => (grad, swap_dims(weights, 1, 2)),
            false => (grad, weights),
        }
    }

    fn unwritten(&self, dtype: DType, device: &CubeDevice) -> CubeTensor {
        tensor(
            vec![UNWRITTEN; self.expected.len()],
            self.shape,
            dtype,
            device,
        )
    }

    fn assert_written(&self, in_grad: CubeTensor, launcher: &str) {
        let actual = values(in_grad);
        let wrong = (0..self.expected.len()).find(|&i| actual[i] != self.expected[i]);
        let wrong = wrong.map(|i| (i, actual[i], self.expected[i]));
        assert_eq!(wrong, None, "{launcher}: element, written, expected");
    }
}

/// Checks every tile setting that serves the split.
fn assert_tiled(problem: &Problem, device: &CubeDevice) {
    let (grad, weights) = problem.operands(DType::F16, device);
    let settings = CubeStagedConvCandidate::list(&Hardware::from_client(&grad.client));
    if settings.is_empty() {
        println!("skipped: the device lists no tile setting");
        return;
    }
    let mut served = 0;
    for setting in &settings {
        let in_grad = problem.unwritten(DType::F16, device);
        match dgrad_tile_phases(setting, &grad, &weights, &in_grad, &problem.options) {
            Ok(()) => problem.assert_written(in_grad, &format!("{}", setting.settings())),
            Err(ConvSetupError::Launch(error)) => panic!("{}: {error:?}", setting.settings()),
            Err(why) => {
                println!("{} declines: {why:?}", setting.settings());
                continue;
            }
        }
        served += 1;
    }
    assert!(served > 0, "no tile setting serves the split");
}

/// Checks the split over the simple convolution at `dtype`.
fn assert_gemm(problem: &Problem, dtype: DType, device: &CubeDevice) {
    let (grad, weights) = problem.operands(dtype, device);
    let in_grad = problem.unwritten(dtype, device);
    let options = problem.options.clone();
    match dgrad_stride_phases(grad, weights, in_grad.clone(), options) {
        Err(ConvSetupError::Matmul(MatmulSetupError::Unavailable(_))) => {
            println!("skipped: the device has no {dtype:?} matrix instruction");
        }
        result => {
            result.unwrap();
            problem.assert_written(in_grad, "simple");
        }
    }
}

fn assert_input_gradient(
    kernel: [usize; 2],
    options: ConvOptions<2>,
    strided_weights: bool,
    channels: usize,
) {
    let device = CubeDevice::cuda(0).unwrap();
    let problem = Problem::new(kernel, options.clone(), strided_weights, channels);
    assert_tiled(&problem, &device);
    let probe = from_data(TensorData::new(vec![0.0_f32], [1]), &device);
    let alignment = probe.client.properties().io_width() as usize / 8;
    for dtype in [DType::F16, DType::F32] {
        // The simple split declines a view narrower than a vector read.
        let channels = (alignment / dtype.size()).max(channels);
        let problem = Problem::new(kernel, options.clone(), strided_weights, channels);
        assert_gemm(&problem, dtype, &device);
    }
}

/// A value no input gradient holds.
const UNWRITTEN: f32 = 100.0;

fn tensor(values: Vec<f32>, shape: [usize; 4], dtype: DType, device: &CubeDevice) -> CubeTensor {
    from_data(TensorData::new(values, shape).convert_dtype(dtype), device)
}

fn half(values: Vec<f32>, shape: [usize; 4], device: &CubeDevice) -> CubeTensor {
    tensor(values, shape, DType::F16, device)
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
    let settings = CubeStagedConvCandidate::list(&Hardware::from_client(&grad.client));
    if settings.is_empty() {
        println!("skipped: the device lists no tile setting");
    }
    for setting in settings {
        let in_grad = zeros([1, 4, 4, 8]);
        assert!(dgrad_tile_phases(&setting, &grad, &weights, &in_grad, &options).is_err());
    }
}

#[test]
fn stride_phases_decline_channel_strided_weights_without_launching() {
    let device = CubeDevice::cuda(0).unwrap();
    let weights: Vec<f32> = (0..8 * 32 * 4 * 4)
        .map(|index| (index % 7) as f32 / 8.0)
        .collect();
    let weights = from_data(TensorData::new(weights, [8, 32, 4, 4]), &device);
    let weights = permute_nchw_to_nhwc(weights);
    assert_ne!(weights.meta.strides()[3], 1);
    let zeros = |shape: [usize; 4]| {
        let values = vec![0.0; shape.iter().product()];
        tensor(values, shape, DType::F32, &device)
    };
    let (grad, in_grad) = (zeros([2, 4, 5, 8]), zeros([2, 11, 13, 32]));
    let options = ConvOptions::new([2; 2], [0; 2], [1; 2], 1);
    assert!(dgrad_stride_phases(grad, weights, in_grad, options).is_err());
}
