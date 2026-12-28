//! Both splits against the host, on a device.

use super::{gemm::dgrad_stride_phases, tile::dgrad_tile_phases};
use crate::{
    CubeDevice,
    kernel::conv::backward_data::{ConvDataCall, conv_data_race, dgrad_direct},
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

/// The spatial extents of the input, odd so that the phases of a stride differ in size.
const IMAGE: [usize; 2] = [11, 13];

/// A data gradient over values whose sums `f16` holds exactly.
struct Problem<const N: usize> {
    options: ConvOptions<N>,
    weight_shape: Vec<usize>,
    strided_weights: bool,
    grad_shape: Vec<usize>,
    shape: Vec<usize>,
}

impl<const N: usize> Problem<N> {
    fn new(
        image: [usize; N],
        kernel: [usize; N],
        options: ConvOptions<N>,
        strided_weights: bool,
        channels: usize,
    ) -> Self {
        let channels_last = |first: usize, spatial: &[usize], last: usize| {
            [&[first][..], spatial, &[last]].concat()
        };
        let weight_shape = channels_last(8, &kernel, channels);
        // Strided weights swap the first two spatial dims of the stored ones.
        let mut kernel = kernel;
        if strided_weights {
            kernel.swap(0, 1);
        }
        let out_spatial = calculate_conv_output_sizes(
            &kernel,
            &options.stride,
            &options.padding,
            &options.dilation,
            &image,
        );
        Self {
            options,
            weight_shape,
            strided_weights,
            grad_shape: channels_last(2, &out_spatial, 8),
            shape: channels_last(2, &image, channels),
        }
    }

    fn operands(&self, dtype: DType, device: &CubeDevice) -> (CubeTensor, CubeTensor) {
        let grad = patterned(&self.grad_shape, 7, 4.0, dtype, device);
        let weights = patterned(&self.weight_shape, 11, 8.0, dtype, device);
        match self.strided_weights {
            true => (grad, swap_dims(weights, 1, 2)),
            false => (grad, weights),
        }
    }

    fn unwritten(&self, dtype: DType, device: &CubeDevice) -> CubeTensor {
        filled(UNWRITTEN, &self.shape, dtype, device)
    }

    /// The input gradient the direct kernel writes.
    fn expected(&self, dtype: DType, device: &CubeDevice) -> Vec<f32> {
        let (grad, weights) = self.operands(dtype, device);
        let in_grad = self.unwritten(dtype, device);
        dgrad_direct(grad, weights, in_grad.clone(), self.options.clone())
            .expect("the direct kernel serves");
        let expected = values(in_grad);
        assert!(
            !expected.contains(&UNWRITTEN),
            "the direct kernel skips an element"
        );
        expected
    }
}

fn assert_written(in_grad: CubeTensor, expected: &[f32], launcher: &str) {
    let actual = values(in_grad);
    let wrong = (0..expected.len()).find(|&i| actual[i] != expected[i]);
    let wrong = wrong.map(|i| (i, actual[i], expected[i]));
    assert_eq!(wrong, None, "{launcher}: element, written, expected");
}

/// Checks every tile setting that serves the split.
fn assert_tiled<const N: usize>(problem: &Problem<N>, device: &CubeDevice) {
    let (grad, weights) = problem.operands(DType::F16, device);
    let settings = CubeStagedConvCandidate::list(&Hardware::from_client(&grad.client));
    if settings.is_empty() {
        println!("skipped: the device lists no tile setting");
        return;
    }
    let expected = problem.expected(DType::F16, device);
    let mut served = 0;
    for setting in &settings {
        let in_grad = problem.unwritten(DType::F16, device);
        match dgrad_tile_phases(setting, &grad, &weights, &in_grad, &problem.options) {
            Ok(()) => assert_written(in_grad, &expected, &format!("{}", setting.settings())),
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
fn assert_gemm<const N: usize>(problem: &Problem<N>, dtype: DType, device: &CubeDevice) {
    let (grad, weights) = problem.operands(dtype, device);
    let in_grad = problem.unwritten(dtype, device);
    let options = problem.options.clone();
    match dgrad_stride_phases(grad, weights, in_grad.clone(), options) {
        Err(ConvSetupError::Matmul(MatmulSetupError::Unavailable(_))) => {
            println!("skipped: the device has no {dtype:?} matrix instruction");
        }
        result => {
            result.unwrap();
            assert_written(in_grad, &problem.expected(dtype, device), "simple");
        }
    }
}

fn assert_input_gradient(
    kernel: [usize; 2],
    options: ConvOptions<2>,
    strided_weights: bool,
    channels: usize,
) {
    assert_input_gradient_over(IMAGE, kernel, options, strided_weights, channels);
}

fn assert_input_gradient_over<const N: usize>(
    image: [usize; N],
    kernel: [usize; N],
    options: ConvOptions<N>,
    strided_weights: bool,
    channels: usize,
) {
    let device = CubeDevice::cuda(0).unwrap();
    let problem =
        |channels| Problem::new(image, kernel, options.clone(), strided_weights, channels);
    assert_tiled(&problem(channels), &device);
    let probe = from_data(TensorData::new(vec![0.0_f32], [1]), &device);
    let alignment = probe.client.properties().io_width() as usize / 8;
    for dtype in [DType::F16, DType::F32] {
        // The simple split declines a view narrower than a vector read.
        let channels = (alignment / dtype.size()).max(channels);
        assert_gemm(&problem(channels), dtype, &device);
    }
}

/// A value no input gradient holds.
const UNWRITTEN: f32 = 100.0;

/// Eighths or quarters around zero, repeating every `period` elements.
fn patterned(
    shape: &[usize],
    period: usize,
    divisor: f32,
    dtype: DType,
    device: &CubeDevice,
) -> CubeTensor {
    let values = (0..shape.iter().product())
        .map(|i: usize| ((i % period) as f32 - (period / 2) as f32) / divisor)
        .collect();
    tensor(values, shape, dtype, device)
}

fn filled(value: f32, shape: &[usize], dtype: DType, device: &CubeDevice) -> CubeTensor {
    tensor(vec![value; shape.iter().product()], shape, dtype, device)
}

fn tensor(values: Vec<f32>, shape: &[usize], dtype: DType, device: &CubeDevice) -> CubeTensor {
    from_data(
        TensorData::new(values, shape.to_vec()).convert_dtype(dtype),
        device,
    )
}

fn values(tensor: CubeTensor) -> Vec<f32> {
    into_data_sync(tensor)
        .convert_dtype(DType::F32)
        .try_to_vec()
        .unwrap()
}

/// Checks that no tile setting splits the data gradient of these shapes.
fn assert_tiled_declines(
    grad_shape: [usize; 4],
    weight_shape: [usize; 4],
    shape: [usize; 4],
    options: ConvOptions<2>,
) {
    let device = CubeDevice::cuda(0).unwrap();
    let zeros = |shape: [usize; 4]| filled(0.0, &shape, DType::F16, &device);
    let (grad, weights) = (zeros(grad_shape), zeros(weight_shape));
    let settings = CubeStagedConvCandidate::list(&Hardware::from_client(&grad.client));
    if settings.is_empty() {
        println!("skipped: the device lists no tile setting");
    }
    for setting in settings {
        let in_grad = zeros(shape);
        assert!(dgrad_tile_phases(&setting, &grad, &weights, &in_grad, &options).is_err());
    }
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
fn stride_phases_match_where_a_phases_rows_join_up() {
    // An unstrided height and a width the stride divides.
    assert_input_gradient_over(
        [12, 16],
        [3, 4],
        ConvOptions::new([1, 2], [1; 2], [1; 2], 1),
        false,
        32,
    );
}

#[test]
fn stride_phases_match_in_one_dim_padded_past_the_kernel() {
    assert_input_gradient_over([21], [3], ConvOptions::new([2], [4], [1], 1), false, 32);
}

#[test]
fn stride_phases_match_in_three_dims() {
    assert_input_gradient_over(
        [5, 6, 7],
        [3, 3, 4],
        ConvOptions::new([2, 1, 2], [1; 3], [1; 3], 1),
        false,
        32,
    );
}

#[test]
fn stride_phases_match_where_a_phase_is_one_cell_wide() {
    assert_input_gradient_over(
        [12, 2],
        [3, 3],
        ConvOptions::new([2; 2], [1; 2], [1; 2], 1),
        false,
        32,
    );
}

/// The race runs the split candidates here, each checked against the others under
/// `autotune-checks`.
#[test]
fn the_race_of_a_strided_half_float_gradient_matches_the_direct_kernel() {
    let device = CubeDevice::cuda(0).unwrap();
    let options = ConvOptions::new([2; 2], [1; 2], [1; 2], 1);
    let problem = Problem::new(IMAGE, [3, 4], options.clone(), false, 32);
    let (out_grad, weights) = problem.operands(DType::F16, &device);
    let in_grad = problem.unwritten(DType::F16, &device);
    conv_data_race(ConvDataCall {
        out_grad,
        weights,
        in_grad: in_grad.clone(),
        options,
    });
    assert_written(in_grad, &problem.expected(DType::F16, &device), "the race");
}

#[test]
fn a_grouped_data_gradient_does_not_split() {
    assert_tiled_declines(
        [1, 4, 4, 8],
        [8, 3, 3, 4],
        [1, 8, 8, 8],
        ConvOptions::new([2; 2], [1; 2], [1; 2], 2),
    );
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
    let zeros = |shape: [usize; 4]| filled(0.0, &shape, DType::F32, &device);
    let (grad, in_grad) = (zeros([2, 4, 5, 8]), zeros([2, 11, 13, 32]));
    let options = ConvOptions::new([2; 2], [0; 2], [1; 2], 1);
    assert!(dgrad_stride_phases(grad, weights, in_grad, options).is_err());
}
