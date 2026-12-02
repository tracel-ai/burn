//! The backward of batch normalization over the batch's own statistics, in three launches.
//!
//! Out of tensor operations, the backward reduces the output gradient and its product with the
//! normalized input over every axis but the channels, then broadcasts both back: a fuser cannot
//! fold the elementwise work into a reduction over several axes, so the input and the gradient
//! are read six or seven times. Here they are read twice and the input gradient written once:
//!
//! 1. each unit sums the gradient and its product with the normalized input over a chunk of the
//!    rows of one channel, into partial sums;
//! 2. one unit per channel adds a channel's partial sums up, writing the scale and shift
//!    gradients and the coefficients of the input gradient;
//! 3. each unit writes one element of the input gradient from them.
//!
//! The tensors are read channels-last, as `[rows, channels]` in row-major order with no padding, so the units of a plane read
//! neighbouring channels of one row: a channels-last input, as a convolution leaves it, is read in
//! place, and any other layout is first copied to it.

use crate::{
    CubeBackend,
    kernel::{into_contiguous, utils::address_type},
    ops::{numeric::empty_device_contiguous_dtype, permute},
    tensor::CubeTensor,
};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::BatchNormTrainBackward;
use burn_backend::ops::batch_norm::batch_norm_train_backward as composed;
use burn_std::{DType, Shape};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

/// The units the partial sums are spread over, enough to keep a device's memory busy.
const PARTIAL_UNITS_COUNT: usize = 1 << 16;

/// The coefficients the input gradient reads per channel, each a row of `channels` values.
const COEFFICIENT_ROWS_COUNT: usize = 5;

#[cube(launch_unchecked, address_type = "dynamic")]
fn partial_sums_kernel<F: Float>(
    x: &Tensor<F>,
    grad: &Tensor<F>,
    mean: &Tensor<F>,
    variance: &Tensor<F>,
    partials: &mut Tensor<f32>,
    epsilon: f32,
    rows: usize,
    channels: usize,
    rows_per_chunk: usize,
    chunks: usize,
    #[define(F)] _dtype: ElemType,
) {
    if ABSOLUTE_POS >= chunks * channels {
        terminate!();
    }
    let channel = ABSOLUTE_POS % channels;
    let chunk = ABSOLUTE_POS / channels;

    let mean = f32::cast_from(mean[channel]);
    let inv_std = 1.0 / f32::sqrt(f32::cast_from(variance[channel]) + epsilon);
    let start = chunk * rows_per_chunk;
    let mut end = start + rows_per_chunk;
    if end > rows {
        end = rows;
    }

    let mut grad_sum = 0.0f32;
    let mut normalized_grad_sum = 0.0f32;
    for row in start..end {
        let at = row * channels + channel;
        let g = f32::cast_from(grad[at]);
        grad_sum += g;
        normalized_grad_sum += g * (f32::cast_from(x[at]) - mean) * inv_std;
    }

    partials[chunk * channels + channel] = grad_sum;
    partials[(chunks + chunk) * channels + channel] = normalized_grad_sum;
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn finish_kernel<F: Float>(
    partials: &Tensor<f32>,
    gamma: &Tensor<F>,
    mean: &Tensor<F>,
    variance: &Tensor<F>,
    gamma_grad: &mut Tensor<F>,
    beta_grad: &mut Tensor<F>,
    coefficients: &mut Tensor<f32>,
    epsilon: f32,
    rows: usize,
    channels: usize,
    chunks: usize,
    #[define(F)] _dtype: ElemType,
) {
    if ABSOLUTE_POS >= channels {
        terminate!();
    }
    let channel = ABSOLUTE_POS;

    let mut grad_sum = 0.0f32;
    let mut normalized_grad_sum = 0.0f32;
    for chunk in 0..chunks {
        grad_sum += partials[chunk * channels + channel];
        normalized_grad_sum += partials[(chunks + chunk) * channels + channel];
    }

    let inv_std = 1.0 / f32::sqrt(f32::cast_from(variance[channel]) + epsilon);
    let count = f32::cast_from(rows);
    beta_grad[channel] = F::cast_from(grad_sum);
    gamma_grad[channel] = F::cast_from(normalized_grad_sum);
    coefficients[channel] = f32::cast_from(gamma[channel]) * inv_std;
    coefficients[channels + channel] = f32::cast_from(mean[channel]);
    coefficients[2 * channels + channel] = inv_std;
    coefficients[3 * channels + channel] = grad_sum / count;
    coefficients[4 * channels + channel] = normalized_grad_sum / count;
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn input_grad_kernel<F: Float>(
    x: &Tensor<F>,
    grad: &Tensor<F>,
    coefficients: &Tensor<f32>,
    x_grad: &mut Tensor<F>,
    channels: usize,
    #[define(F)] _dtype: ElemType,
) {
    if ABSOLUTE_POS >= x_grad.len() {
        terminate!();
    }
    let at = ABSOLUTE_POS;
    let channel = at % channels;

    let normalized = (f32::cast_from(x[at]) - coefficients[channels + channel])
        * coefficients[2 * channels + channel];
    let centred = f32::cast_from(grad[at])
        - coefficients[3 * channels + channel]
        - normalized * coefficients[4 * channels + channel];
    x_grad[at] = F::cast_from(coefficients[channel] * centred);
}

/// The gradients of batch normalization over the batch's statistics, with respect to its input,
/// its scale and its shift. The input gradient is laid out channels-last.
///
/// A tensor of another float type than the input, or of an input whose float type the kernels do
/// not take, goes through tensor operations instead.
pub(crate) fn batch_norm_train_backward(
    x: CubeTensor,
    gamma: CubeTensor,
    mean: CubeTensor,
    variance: CubeTensor,
    epsilon: f64,
    output_grad: CubeTensor,
) -> BatchNormTrainBackward<CubeBackend> {
    let dtype = x.dtype;
    let takes = matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        && [&gamma, &mean, &variance, &output_grad]
            .iter()
            .all(|tensor| tensor.dtype == dtype);
    if !takes {
        return composed::<CubeBackend>(x, gamma, mean, variance, epsilon, output_grad);
    }

    let shape = x.meta.shape().clone();
    let rank = shape.num_dims();
    let channels = shape[1];
    let rows = shape.num_elements() / channels;
    let client = x.client.clone();
    let device = x.device.clone();

    // Channels innermost: `[batch, spatial..., channels]`, read as `[rows, channels]`.
    let channels_last: Vec<usize> = core::iter::once(0)
        .chain(2..rank)
        .chain(core::iter::once(1))
        .collect();
    let x = into_contiguous(permute(x, &channels_last));
    let grad = into_contiguous(permute(output_grad, &channels_last));
    let [gamma, mean, variance] = [gamma, mean, variance].map(into_contiguous);

    let chunks = PARTIAL_UNITS_COUNT.div_ceil(channels).clamp(1, rows.max(1));
    let rows_per_chunk = rows.div_ceil(chunks).max(1);
    let chunks = rows.div_ceil(rows_per_chunk).max(1);

    let storage = dtype_to_storage_type(dtype);
    let epsilon = epsilon as f32;
    let partials = empty_device_contiguous_dtype(
        client.clone(),
        device.clone(),
        Shape::new([2 * chunks * channels]),
        DType::F32,
    );
    let units = chunks * channels;
    let cube_dim = CubeDim::new(&client, units);
    unsafe {
        partial_sums_kernel::launch_unchecked(
            &client,
            calculate_cube_count_elemwise(&client, units, cube_dim),
            cube_dim,
            address_type!(x, grad, partials),
            x.clone().into_tensor_arg(),
            grad.clone().into_tensor_arg(),
            mean.clone().into_tensor_arg(),
            variance.clone().into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            epsilon,
            rows,
            channels,
            rows_per_chunk,
            chunks,
            storage,
        )
    };

    let per_channel = || {
        empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::new([channels]),
            dtype,
        )
    };
    let (gamma_grad, beta_grad) = (per_channel(), per_channel());
    let coefficients = empty_device_contiguous_dtype(
        client.clone(),
        device.clone(),
        Shape::new([COEFFICIENT_ROWS_COUNT * channels]),
        DType::F32,
    );
    let cube_dim = CubeDim::new(&client, channels);
    unsafe {
        finish_kernel::launch_unchecked(
            &client,
            calculate_cube_count_elemwise(&client, channels, cube_dim),
            cube_dim,
            address_type!(partials, coefficients),
            partials.into_tensor_arg(),
            gamma.into_tensor_arg(),
            mean.into_tensor_arg(),
            variance.into_tensor_arg(),
            gamma_grad.clone().into_tensor_arg(),
            beta_grad.clone().into_tensor_arg(),
            coefficients.clone().into_tensor_arg(),
            epsilon,
            rows,
            channels,
            chunks,
            storage,
        )
    };

    let x_grad =
        empty_device_contiguous_dtype(client.clone(), device, x.meta.shape().clone(), dtype);
    let elements = x_grad.meta.num_elements();
    let cube_dim = CubeDim::new(&client, elements);
    unsafe {
        input_grad_kernel::launch_unchecked(
            &client,
            calculate_cube_count_elemwise(&client, elements, cube_dim),
            cube_dim,
            address_type!(x, grad, x_grad),
            x.into_tensor_arg(),
            grad.into_tensor_arg(),
            coefficients.into_tensor_arg(),
            x_grad.clone().into_tensor_arg(),
            channels,
            storage,
        )
    };

    // Back to the logical axis order, the memory staying channels-last.
    let mut logical = vec![0; rank];
    for (position, &axis) in channels_last.iter().enumerate() {
        logical[axis] = position;
    }
    BatchNormTrainBackward::new(permute(x_grad, &logical), gamma_grad, beta_grad)
}
