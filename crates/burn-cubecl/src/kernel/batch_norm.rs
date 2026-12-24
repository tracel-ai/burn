//! The backward of batch normalization over the batch's own statistics, in three launches.
//!
//! Out of tensor operations, the backward reduces the output gradient and its product with the
//! normalized input over every axis but the channels, then broadcasts both back: a fuser cannot
//! fold the elementwise work into a reduction over several axes, so the input and the gradient
//! are read six or seven times. Here they are read twice and the input gradient written once:
//!
//! 1. each unit sums the gradient and its product with the normalized input over a chunk of the
//!    rows of one channel vector, into partial sums;
//! 2. one unit per channel vector adds its partial sums up, writing the scale and shift
//!    gradients and the coefficients of the input gradient;
//! 3. each unit writes one vector of the input gradient from them.
//!
//! The tensors are read channels-last, as `[rows, channels]` in row-major order with no padding,
//! so the units of a plane read neighbouring channels of one row: a channels-last input, as a
//! convolution leaves it, is read in place, and any other layout is first copied to it.

use crate::{
    CubeBackend,
    kernel::{into_contiguous, utils::address_type},
    ops::{
        numeric::{empty_device_contiguous_dtype, zeros_client},
        permute,
    },
    tensor::CubeTensor,
};
use burn_backend::TensorMetadata;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::BatchNormTrainBackward;
use burn_std::{DType, Shape};
use cubecl::{calculate_cube_count_elemwise, client::Client, prelude::*};
use cubek::std::Hardware;

/// Partial-sum section holding output-gradient sums.
const GRAD_SUM_SECTION: usize = 0;

/// Partial-sum section holding normalized-input times output-gradient sums.
const NORMALIZED_GRAD_SUM_SECTION: usize = 1;

/// Number of partial-sum sections stored per `(chunk, channel)`.
const PARTIAL_SECTIONS_COUNT: usize = 2;

/// Coefficient row holding `gamma * inv_std`.
const COEFF_SCALE_ROW: usize = 0;

/// Coefficient row holding `mean`.
const COEFF_MEAN_ROW: usize = 1;

/// Coefficient row holding `inv_std`.
const COEFF_INV_STD_ROW: usize = 2;

/// Coefficient row holding `mean(grad)`.
const COEFF_MEAN_GRAD_ROW: usize = 3;

/// Coefficient row holding `mean(grad * normalized)`.
const COEFF_MEAN_NORMALIZED_GRAD_ROW: usize = 4;

/// Number of per-channel coefficient rows read by `input_grad_kernel`.
const COEFFICIENT_ROWS_COUNT: usize = 5;

/// Reciprocal standard deviation `1 / sqrt(variance + epsilon)` computed in `Acc`.
#[cube]
fn inv_std<F: Float, Acc: Float, N: Size>(variance: Vector<F, N>, epsilon: Acc) -> Vector<Acc, N> {
    let var = Vector::<Acc, N>::cast_from(variance);
    Vector::one() / Vector::sqrt(var + Vector::new(epsilon))
}

/// Linear vector index into `partials` for `(section, chunk, channel)`.
#[cube]
fn partial_offset(
    #[comptime] section: usize,
    chunk: usize,
    chunks: usize,
    vec_channels: usize,
    channel: usize,
) -> usize {
    (section * chunks + chunk) * vec_channels + channel
}

/// Linear vector index into `coefficients` for `(row, channel)`.
#[cube]
fn coefficient_offset(#[comptime] row: usize, vec_channels: usize, channel: usize) -> usize {
    row * vec_channels + channel
}

/// Accumulates per-chunk partial sums of `grad` and `grad * normalized(x)` in `Acc`.
///
/// # Operand leaves
///
/// - `x`: contiguous channels-last input `[rows, channels]`, vectorized along `channels`.
/// - `grad`: contiguous channels-last output gradient `[rows, channels]`, vectorized along `channels`.
/// - `mean`: contiguous per-channel batch mean `[channels]`, vectorized along `channels`.
/// - `variance`: contiguous per-channel batch variance `[channels]`, vectorized along `channels`.
/// - `partials`: mutable contiguous `Acc` buffer `[2, chunks, channels]` receiving the chunk sums.
/// - `epsilon`: variance stabilizer scalar in `Acc`.
/// - `rows`: number of samples per channel.
/// - `vec_channels`: number of channel vectors (`channels / N`).
/// - `rows_per_chunk`: maximum rows summed by one unit.
/// - `chunks`: number of row chunks per channel vector.
#[cube(launch_unchecked, address_type = "dynamic")]
fn partial_sums_kernel<F: Float, Acc: Float, N: Size>(
    x: &Tensor<Vector<F, N>>,
    grad: &Tensor<Vector<F, N>>,
    mean: &Tensor<Vector<F, N>>,
    variance: &Tensor<Vector<F, N>>,
    partials: &mut Tensor<Vector<Acc, N>>,
    epsilon: InputScalar,
    rows: usize,
    vec_channels: usize,
    rows_per_chunk: usize,
    chunks: usize,
    #[define(F, Acc)] _dtypes: [ElemType; 2],
) {
    if ABSOLUTE_POS >= chunks * vec_channels {
        terminate!();
    }
    let channel = ABSOLUTE_POS % vec_channels;
    let chunk = ABSOLUTE_POS / vec_channels;

    let mean_val = Vector::<Acc, N>::cast_from(mean[channel]);
    let inv_std_val = inv_std::<F, Acc, N>(variance[channel], epsilon.get::<Acc>());
    let start = chunk * rows_per_chunk;
    let remaining = rows - start;
    let chunk_rows = if rows_per_chunk < remaining {
        rows_per_chunk
    } else {
        remaining
    };
    let end = start + chunk_rows;

    let mut grad_sum = Vector::<Acc, N>::zero();
    let mut normalized_grad_sum = Vector::<Acc, N>::zero();
    for row in start..end {
        let at = row * vec_channels + channel;
        let g = Vector::<Acc, N>::cast_from(grad[at]);
        let x_val = Vector::<Acc, N>::cast_from(x[at]);
        grad_sum += g;
        normalized_grad_sum += g * (x_val - mean_val) * inv_std_val;
    }

    partials[partial_offset(GRAD_SUM_SECTION, chunk, chunks, vec_channels, channel)] = grad_sum;
    partials[partial_offset(
        NORMALIZED_GRAD_SUM_SECTION,
        chunk,
        chunks,
        vec_channels,
        channel,
    )] = normalized_grad_sum;
}

/// Finishes per-channel reductions, writing `gamma_grad`, `beta_grad`, and input-gradient
/// coefficients.
///
/// # Operand leaves
///
/// - `partials`: contiguous `Acc` partial sums `[2, chunks, channels]` from `partial_sums_kernel`.
/// - `gamma`: contiguous scale parameter `[channels]`, vectorized along `channels`.
/// - `mean`: contiguous per-channel batch mean `[channels]`, vectorized along `channels`.
/// - `variance`: contiguous per-channel batch variance `[channels]`, vectorized along `channels`.
/// - `gamma_grad`: mutable contiguous `[channels]` output for `dL/dgamma`.
/// - `beta_grad`: mutable contiguous `[channels]` output for `dL/dbeta`.
/// - `coefficients`: mutable contiguous `Acc` `[5, channels]` per-channel coefficients for
///   `input_grad_kernel`.
/// - `epsilon`: variance stabilizer scalar in `Acc`.
/// - `row_count`: sample count per channel as a scalar in `Acc`.
/// - `vec_channels`: number of channel vectors (`channels / N`).
/// - `chunks`: number of row chunks per channel vector.
#[cube(launch_unchecked, address_type = "dynamic")]
fn finish_kernel<F: Float, Acc: Float, N: Size>(
    partials: &Tensor<Vector<Acc, N>>,
    gamma: &Tensor<Vector<F, N>>,
    mean: &Tensor<Vector<F, N>>,
    variance: &Tensor<Vector<F, N>>,
    gamma_grad: &mut Tensor<Vector<F, N>>,
    beta_grad: &mut Tensor<Vector<F, N>>,
    coefficients: &mut Tensor<Vector<Acc, N>>,
    epsilon: InputScalar,
    row_count: InputScalar,
    vec_channels: usize,
    chunks: usize,
    #[define(F, Acc)] _dtypes: [ElemType; 2],
) {
    if ABSOLUTE_POS >= vec_channels {
        terminate!();
    }
    let channel = ABSOLUTE_POS;

    let mut grad_sum = Vector::<Acc, N>::zero();
    let mut normalized_grad_sum = Vector::<Acc, N>::zero();
    for chunk in 0..chunks {
        grad_sum +=
            partials[partial_offset(GRAD_SUM_SECTION, chunk, chunks, vec_channels, channel)];
        normalized_grad_sum += partials[partial_offset(
            NORMALIZED_GRAD_SUM_SECTION,
            chunk,
            chunks,
            vec_channels,
            channel,
        )];
    }

    let inv_std_val = inv_std::<F, Acc, N>(variance[channel], epsilon.get::<Acc>());
    let count = Vector::new(row_count.get::<Acc>());
    beta_grad[channel] = Vector::cast_from(grad_sum);
    gamma_grad[channel] = Vector::cast_from(normalized_grad_sum);
    coefficients[coefficient_offset(COEFF_SCALE_ROW, vec_channels, channel)] =
        Vector::<Acc, N>::cast_from(gamma[channel]) * inv_std_val;
    coefficients[coefficient_offset(COEFF_MEAN_ROW, vec_channels, channel)] =
        Vector::<Acc, N>::cast_from(mean[channel]);
    coefficients[coefficient_offset(COEFF_INV_STD_ROW, vec_channels, channel)] = inv_std_val;
    coefficients[coefficient_offset(COEFF_MEAN_GRAD_ROW, vec_channels, channel)] = grad_sum / count;
    coefficients[coefficient_offset(COEFF_MEAN_NORMALIZED_GRAD_ROW, vec_channels, channel)] =
        normalized_grad_sum / count;
}

/// Computes `x_grad` elementwise from `x`, `grad`, and the per-channel `coefficients`.
///
/// # Operand leaves
///
/// - `x`: contiguous channels-last input `[rows, channels]`, vectorized along `channels`.
/// - `grad`: contiguous channels-last output gradient `[rows, channels]`, vectorized along `channels`.
/// - `coefficients`: contiguous `Acc` `[5, channels]` table produced by `finish_kernel`.
/// - `x_grad`: mutable contiguous channels-last `[rows, channels]` output for `dL/dx`.
/// - `vec_elements`: total number of vectors in `x_grad` (`rows * vec_channels`).
/// - `vec_channels`: number of channel vectors (`channels / N`).
#[cube(launch_unchecked, address_type = "dynamic")]
fn input_grad_kernel<F: Float, Acc: Float, N: Size>(
    x: &Tensor<Vector<F, N>>,
    grad: &Tensor<Vector<F, N>>,
    coefficients: &Tensor<Vector<Acc, N>>,
    x_grad: &mut Tensor<Vector<F, N>>,
    vec_elements: usize,
    vec_channels: usize,
    #[define(F, Acc)] _dtypes: [ElemType; 2],
) {
    if ABSOLUTE_POS >= vec_elements {
        terminate!();
    }
    let at = ABSOLUTE_POS;
    let channel = at % vec_channels;

    let mean_val = coefficients[coefficient_offset(COEFF_MEAN_ROW, vec_channels, channel)];
    let inv_std_val = coefficients[coefficient_offset(COEFF_INV_STD_ROW, vec_channels, channel)];
    let mean_grad = coefficients[coefficient_offset(COEFF_MEAN_GRAD_ROW, vec_channels, channel)];
    let mean_norm_grad =
        coefficients[coefficient_offset(COEFF_MEAN_NORMALIZED_GRAD_ROW, vec_channels, channel)];
    let scale = coefficients[coefficient_offset(COEFF_SCALE_ROW, vec_channels, channel)];

    let normalized = (Vector::<Acc, N>::cast_from(x[at]) - mean_val) * inv_std_val;
    let centred = Vector::<Acc, N>::cast_from(grad[at]) - mean_grad - normalized * mean_norm_grad;
    x_grad[at] = Vector::cast_from(scale * centred);
}

/// How the rows of each channel vector are split across partial-sum units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChunkPlan {
    /// Number of row chunks per channel vector.
    pub chunk_count: usize,
    /// Maximum number of rows accumulated by one chunk.
    pub rows_per_chunk_count: usize,
}

impl ChunkPlan {
    fn of(rows: usize, vec_channels: usize, target_units: usize) -> Self {
        let initial_chunks = target_units.div_ceil(vec_channels).clamp(1, rows);
        let rows_per_chunk_count = rows.div_ceil(initial_chunks);
        let chunk_count = rows.div_ceil(rows_per_chunk_count);
        Self {
            chunk_count,
            rows_per_chunk_count,
        }
    }
}

/// Accumulation float dtype for `dtype`, or `None` if the kernels do not support `dtype`.
fn accumulator_dtype(dtype: DType) -> Option<DType> {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 | DType::Flex32 => Some(DType::F32),
        DType::F64 => Some(DType::F64),
        _ => None,
    }
}

/// Target partial-sum unit count derived from the device's hardware properties.
fn target_partial_units(client: &Client) -> usize {
    let hw = Hardware::from_client(client);
    if let Some(units) = hw.units_to_fill() {
        return (units as usize).max(1);
    }
    let props = &hw.properties.hardware;
    let per_cube = props.max_units_per_cube.max(1) as usize;
    let planes = props.plane_size_max.max(1) as usize;
    per_cube.saturating_mul(planes)
}

/// Largest vector width supported for both `dtype` and `acc_dtype` that divides `channels`.
fn channel_vector_size(
    client: &Client,
    dtype: DType,
    acc_dtype: DType,
    channels: usize,
) -> VectorSize {
    let acc_sizes: Vec<VectorSize> = client.io_optimized_vector_sizes(acc_dtype.size()).collect();
    client
        .io_optimized_vector_sizes(dtype.size())
        .filter(|size| channels.is_multiple_of(*size) && acc_sizes.contains(size))
        .max()
        .unwrap_or(1)
}

/// The gradients of batch normalization over the batch's statistics, with respect to its input,
/// its scale and its shift.
///
/// On the three-launch kernel path (all standard float dtypes), the input gradient is laid out
/// channels-last in memory; unsupported dtypes delegate to
/// [`BatchNormTrainBackward::composed`].
pub fn batch_norm_train_backward(
    x: CubeTensor,
    gamma: CubeTensor,
    mean: CubeTensor,
    variance: CubeTensor,
    epsilon: f64,
    output_grad: CubeTensor,
) -> BatchNormTrainBackward<CubeBackend> {
    let dtype = x.dtype;
    let Some(acc_dtype) = accumulator_dtype(dtype) else {
        return BatchNormTrainBackward::composed(x, gamma, mean, variance, epsilon, output_grad);
    };

    let shape = x.shape();
    let rank = shape.num_dims();
    let channels = shape[1];
    let rows = shape.num_elements().checked_div(channels).unwrap_or(0);
    let client = x.client.clone();
    let device = x.device.clone();

    if channels == 0 || rows == 0 {
        let x_grad = empty_device_contiguous_dtype(client.clone(), device.clone(), shape, dtype);
        let param_grad = || match channels == 0 {
            true => empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::new([0]),
                dtype,
            ),
            false => zeros_client(
                client.clone(),
                device.clone(),
                Shape::new([channels]),
                dtype,
            ),
        };
        return BatchNormTrainBackward::new(x_grad, param_grad(), param_grad());
    }

    // Channels innermost: `[batch, spatial..., channels]`, read as `[rows, channels]`.
    let channels_last: Vec<usize> = core::iter::once(0)
        .chain(2..rank)
        .chain(core::iter::once(1))
        .collect();
    let x = into_contiguous(permute(x, &channels_last));
    let grad = into_contiguous(permute(output_grad, &channels_last));
    let [gamma, mean, variance] = [gamma, mean, variance].map(into_contiguous);

    let vector_size = channel_vector_size(&client, dtype, acc_dtype, channels);
    let vec_channels = channels / vector_size;
    let plan = ChunkPlan::of(rows, vec_channels, target_partial_units(&client));

    let storage = dtype_to_storage_type(dtype);
    let acc_storage = dtype_to_storage_type(acc_dtype);
    let dtypes = [storage, acc_storage];
    let epsilon_scalar = InputScalar::new(epsilon, acc_storage);

    let partials = empty_device_contiguous_dtype(
        client.clone(),
        device.clone(),
        Shape::new([PARTIAL_SECTIONS_COUNT * plan.chunk_count * channels]),
        acc_dtype,
    );
    let partial_units = plan.chunk_count * vec_channels;
    let cube_dim = CubeDim::new(&client, partial_units);
    unsafe {
        partial_sums_kernel::launch_unchecked(
            &client,
            calculate_cube_count_elemwise(&client, partial_units, cube_dim),
            cube_dim,
            address_type!(x, grad, mean, variance, partials),
            vector_size,
            x.clone().into_tensor_arg(),
            grad.clone().into_tensor_arg(),
            mean.clone().into_tensor_arg(),
            variance.clone().into_tensor_arg(),
            partials.clone().into_tensor_arg(),
            epsilon_scalar,
            rows,
            vec_channels,
            plan.rows_per_chunk_count,
            plan.chunk_count,
            dtypes,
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
        acc_dtype,
    );
    let row_count_scalar = InputScalar::new(rows as f64, acc_storage);
    let cube_dim = CubeDim::new(&client, vec_channels);
    unsafe {
        finish_kernel::launch_unchecked(
            &client,
            calculate_cube_count_elemwise(&client, vec_channels, cube_dim),
            cube_dim,
            address_type!(
                partials,
                gamma,
                mean,
                variance,
                gamma_grad,
                beta_grad,
                coefficients
            ),
            vector_size,
            partials.into_tensor_arg(),
            gamma.into_tensor_arg(),
            mean.into_tensor_arg(),
            variance.into_tensor_arg(),
            gamma_grad.clone().into_tensor_arg(),
            beta_grad.clone().into_tensor_arg(),
            coefficients.clone().into_tensor_arg(),
            epsilon_scalar,
            row_count_scalar,
            vec_channels,
            plan.chunk_count,
            dtypes,
        )
    };

    let x_grad =
        empty_device_contiguous_dtype(client.clone(), device, x.meta.shape().clone(), dtype);
    let vec_elements = rows * vec_channels;
    let cube_dim = CubeDim::new(&client, vec_elements);
    unsafe {
        input_grad_kernel::launch_unchecked(
            &client,
            calculate_cube_count_elemwise(&client, vec_elements, cube_dim),
            cube_dim,
            address_type!(x, grad, coefficients, x_grad),
            vector_size,
            x.into_tensor_arg(),
            grad.into_tensor_arg(),
            coefficients.into_tensor_arg(),
            x_grad.clone().into_tensor_arg(),
            vec_elements,
            vec_channels,
            dtypes,
        )
    };

    // Back to the logical axis order, the memory staying channels-last.
    let mut logical = vec![0; rank];
    for (position, &axis) in channels_last.iter().enumerate() {
        logical[axis] = position;
    }
    BatchNormTrainBackward::new(permute(x_grad, &logical), gamma_grad, beta_grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_plan_covers_non_divisible_rows_without_empty_tail_chunks() {
        let plan = ChunkPlan::of(10, 4, 16);
        assert_eq!(plan.rows_per_chunk_count, 3);
        assert_eq!(plan.chunk_count, 4);
        assert!(plan.chunk_count * plan.rows_per_chunk_count >= 10);
        assert!((plan.chunk_count - 1) * plan.rows_per_chunk_count < 10);
    }

    #[test]
    fn chunk_plan_uses_one_chunk_when_channels_fill_target() {
        let plan = ChunkPlan::of(100, 256, 64);
        assert_eq!(plan.chunk_count, 1);
        assert_eq!(plan.rows_per_chunk_count, 100);
    }

    #[test]
    fn chunk_plan_caps_chunks_at_row_count() {
        let plan = ChunkPlan::of(3, 2, 1024);
        assert_eq!(plan.chunk_count, 3);
        assert_eq!(plan.rows_per_chunk_count, 1);
    }

    #[test]
    fn accumulator_dtype_keeps_f64_precision_and_promotes_narrow_floats() {
        assert_eq!(accumulator_dtype(DType::F64), Some(DType::F64));
        assert_eq!(accumulator_dtype(DType::F32), Some(DType::F32));
        assert_eq!(accumulator_dtype(DType::Flex32), Some(DType::F32));
        assert_eq!(accumulator_dtype(DType::F16), Some(DType::F32));
        assert_eq!(accumulator_dtype(DType::BF16), Some(DType::F32));
        assert_eq!(accumulator_dtype(DType::I32), None);
    }
}
