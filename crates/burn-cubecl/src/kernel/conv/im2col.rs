use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::{DType, ops::ConvOptions};
use burn_std::{Metadata, Shape, Slice};
use core::{fmt::Debug, iter};
use cubecl::{
    calculate_cube_count_elemwise,
    prelude::*,
    std::{
        FastDivmod,
        tensor::{TensorHandle, into_contiguous_pitched, layout::linear::LinearViewMut},
    },
};
use cubek::convolution::components::ConvSetupError;

use crate::{
    CubeDevice,
    kernel::{
        AddOp, into_contiguous_aligned, launch_binop_inplace,
        matmul::{MatmulStrategy, matmul_accepts_rhs, matmul_into},
        reduce::{KernelReduceStrategy, sum_dim_into},
        slice_assign, slice_with_steps,
        utils::{address_type, decompose_linear, shape_divmod, split_dim},
    },
    ops::{
        numeric::{empty_device_contiguous_dtype, empty_device_dtype, fill_device_dtype},
        reshape, swap_dims,
    },
    tensor::CubeTensor,
};

/// The most taps of an F32 filter the unit and im2col lowerings take.
pub(crate) const MOST_LOWERED_TAPS: usize = 49;

/// The cause a launch failed with, as the message of the candidate's error.
pub(crate) fn cause(why: impl Debug) -> String {
    format!("{why:?}")
}

#[cfg(not(test))]
pub(crate) fn batches_per_run(
    batch_size: usize,
    out_shape: usize,
    plane_size: usize,
) -> Result<usize, ConvSetupError> {
    use cubek::matmul::definition::MatmulAvailabilityError;

    let cube_count_per_batch = out_shape.div_ceil(plane_size);
    let max_cube_count = u16::MAX as usize;
    let max_simultaneous = Ord::min(max_cube_count / cube_count_per_batch, batch_size);
    if max_simultaneous == 0 {
        return Err(MatmulAvailabilityError::CubeCountTooBig(CubeCount::Static(
            cube_count_per_batch as u32,
            1,
            1,
        ))
        .into());
    }
    Ok((0..=max_simultaneous)
        .rev()
        .find(|per_run| batch_size.is_multiple_of(*per_run))
        .expect("Logically not possible"))
}

#[cfg(test)]
#[allow(unused)]
pub(crate) fn batches_per_run(
    batch_size: usize,
    out_shape: usize,
    plane_size: usize,
) -> Result<usize, ConvSetupError> {
    Ok(1)
}

/// A pointwise convolution as one matmul into `out`.
///
/// # Assumptions
///
/// What `ConvForwardCall` states of its operands and `out`.
pub fn conv_im2col_1x1<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    out: CubeTensor,
) -> Result<(), ConvSetupError> {
    let rank = input.meta.num_dims();
    let dim_c = rank - 1;

    check_pointwise_strided(&weight.meta.shape()[1..dim_c], &options)?;

    // Permute to N-major, while keeping memory layout K-major. K-major for both sides is the most
    // efficient for matmul, and allows skipping a contiguous kernel
    let weight = swap_dims(reshape_weight(weight), 0, 1); // [K, N]
    matmul_accepts_rhs(&weight)?;

    let out_shape = out.meta.shape()[1..dim_c].to_vec();
    let input = match options.stride.iter().all(|stride| *stride == 1) {
        true => input,
        false => strided_spatial_view(input, &out_shape, &options.stride),
    };

    let input = reshape_input(input); // [(NHW), C] : [M, K]
    let dtype = input.dtype;

    matmul_into(
        input,
        weight,
        rows_view(&out),
        dtype,
        MatmulStrategy::default(),
    )?;
    add_bias_in_place(out, bias);
    Ok(())
}

/// `out`, a dense channels-last tensor, as the matrix `[positions, channels]` over its buffer.
fn rows_view(out: &CubeTensor) -> CubeTensor {
    let shape = out.meta.shape();
    let channels = shape[shape.len() - 1];
    dense_view(out, &[out.meta.num_elements() / channels, channels])
}

/// `tensor`, a dense tensor, seen as `shape` over its own buffer.
fn dense_view(tensor: &CubeTensor, shape: &[usize]) -> CubeTensor {
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len() - 1).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    let mut view = tensor.clone();
    *view.meta = Metadata::new(shape.to_vec(), strides);
    view
}

fn add_bias_in_place(out: CubeTensor, bias: Option<CubeTensor>) {
    if let Some(bias) = bias {
        let rank = out.meta.num_dims();
        let mut bias_shape = iter::repeat_n(1, rank - 1).collect::<Vec<_>>();
        bias_shape.push(out.meta.shape()[rank - 1]);
        launch_binop_inplace::<AddOp>(out, reshape(bias, bias_shape.into()));
    }
}

/// Explicit lowering for small dense F32 filters, including devices without
/// a compatible accelerated convolution tile. A column matrix over the workspace bound is
/// declined.
///
/// # Assumptions
///
/// What `ConvForwardCall` states of its operands and `out`.
pub fn conv_im2col<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    out: CubeTensor,
) -> Result<(), ConvSetupError> {
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }
    let rank = input.meta.num_dims();
    let dim_c = rank - 1;
    let kernel_shape = weight.meta.shape()[1..dim_c].to_vec();
    let taps = kernel_shape.iter().product::<usize>();
    if input.dtype != DType::F32 || taps <= 1 || taps > MOST_LOWERED_TAPS {
        return Err(ConvSetupError::Unknown);
    }
    let out_shape = out.meta.shape()[1..dim_c].to_vec();
    let rows = out.meta.num_elements() / out.meta.shape()[dim_c];
    let cols = taps * input.meta.shape()[dim_c];

    if !fits_workspace(&input, rows, cols) {
        return Err(ConvSetupError::Unknown);
    }
    let out_channels = weight.meta.shape()[0];
    let weight = swap_dims(reshape(weight, Shape::new([out_channels, cols])), 0, 1);
    matmul_accepts_rhs(&weight)?;

    let dtype = input.dtype;
    let columns = forward_columns(&input, rows, cols);
    let columns = im2col_matrix::<N>(input, columns, &out_shape, &kernel_shape, &options);
    matmul_into(
        columns,
        weight,
        rows_view(&out),
        dtype,
        MatmulStrategy::default(),
    )?;
    add_bias_in_place(out, bias);
    Ok(())
}

fn fits_workspace(input: &CubeTensor, rows: usize, cols: usize) -> bool {
    !im2col_workspace_too_large(rows, cols, input.dtype.size())
}

pub(crate) fn im2col_workspace_too_large(rows: usize, cols: usize, element_size: usize) -> bool {
    const MAX_WORKSPACE_BYTES: usize = 128 * 1024 * 1024;
    rows.checked_mul(cols)
        .and_then(|elems| elems.checked_mul(element_size))
        .is_none_or(|bytes| bytes > MAX_WORKSPACE_BYTES)
}

fn forward_columns(input: &CubeTensor, rows: usize, cols: usize) -> CubeTensor {
    // The budget counts dense rows. A pitched allocator can double the size
    // of narrow rows, so request contiguous storage explicitly.
    empty_device_contiguous_dtype(
        input.client.clone(),
        input.device.clone(),
        Shape::new([rows, cols]),
        input.dtype,
    )
}

/// Reshapes NHWC input to [(N, H, W), C]
fn reshape_input(input: CubeTensor) -> CubeTensor {
    let input = crate::kernel::untile(input);
    let rank = input.meta.num_dims();
    let dim_c = rank - 1;
    let dtype = input.dtype;

    let batch_size = input.meta.shape()[0];
    let in_c: usize = input.meta.shape()[dim_c];
    let in_shape: Shape = input.meta.shape()[1..dim_c].into();

    let mut input = if !are_rows_contiguous(input.meta.shape(), input.meta.strides()) {
        let (client, device) = (input.client.clone(), input.device.clone());
        let contiguous =
            into_contiguous_pitched(&client, input.binding(), dtype_to_storage_type(dtype));
        from_handle(client, device, contiguous, dtype)
    } else {
        input
    };

    *input.meta = Metadata::new(
        [batch_size * in_shape.num_elements(), in_c], // [M, K]
        [input.meta.strides()[dim_c - 1], input.meta.strides()[dim_c]],
    );
    input
}

/// Whether the batch and the positions lie one row of channels after the other, as a view of them
/// as one dimension reads them. A batch of one has no stride to check.
pub(super) fn are_rows_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    let dim_c = shape.len() - 1;
    let outermost = usize::from(shape[0] == 1);

    strides[dim_c] == 1
        && (outermost..dim_c).all(|dim| strides[dim] == strides[dim + 1] * shape[dim + 1])
}

fn from_handle(
    client: Client,
    device: CubeDevice,
    handle: TensorHandle,
    dtype: DType,
) -> CubeTensor {
    CubeTensor::new(
        client.clone(),
        handle.handle,
        *handle.metadata,
        device.clone(),
        dtype,
    )
}

/// Errors unless the convolution is pointwise, the case this module reduces to
/// a single matmul.
///
/// A 1x1 convolution with unit stride, no padding and no dilation maps every
/// output pixel to the input pixel under it, so `im2col` is the identity and
/// the convolution is a per-pixel `[C_in, C_out]` matmul. A 1x1 that strides or
/// pads reads outside its own pixel and is declined, even where its output
/// happens to come back the size of its input — `in = 2 * padding + 1` under a
/// stride of 2 is such a shape.
///
/// The shapes are NHWC, as everything below `conv/base.rs` is.
pub(crate) fn check_pointwise<const N: usize>(
    kernel_shape: &[usize],
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    check_pointwise_strided(kernel_shape, options)?;

    match options.stride.iter().all(|stride| *stride == 1) {
        true => Ok(()),
        false => Err(ConvSetupError::Unknown),
    }
}

/// The same, minus the stride: a strided pointwise convolution reads a regular
/// subset of its input, which a view can hold exactly, so the forward pass
/// still lowers to one matmul. The gradient paths have no such view and keep
/// [`check_pointwise`].
fn check_pointwise_strided<const N: usize>(
    kernel_shape: &[usize],
    options: &ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }

    let pointwise = kernel_shape.iter().all(|size| *size == 1)
        && options
            .padding
            .iter()
            .all(|&(begin, end)| begin == 0 && end == 0)
        && options.dilation.iter().all(|dilation| *dilation == 1);

    match pointwise {
        true => Ok(()),
        false => Err(ConvSetupError::Unknown),
    }
}

/// The view a strided pointwise convolution actually reads: every `stride`-th
/// position along each spatial dim. Multiplying the spatial strides leaves the
/// contiguous copy in [`reshape_input`] to gather exactly those rows.
fn strided_spatial_view(input: CubeTensor, out_shape: &[usize], stride: &[usize]) -> CubeTensor {
    let mut input = crate::kernel::untile(input);
    let mut shape = input.meta.shape().to_vec();
    let mut strides = input.meta.strides().to_vec();

    for (dim, (out, step)) in out_shape.iter().zip(stride).enumerate() {
        shape[dim + 1] = *out;
        strides[dim + 1] *= *step;
    }

    *input.meta = Metadata::new(shape, strides);
    input
}

/// Drops a pointwise weight's unit kernel dimensions, giving `[C_out, C_in]`.
///
/// Rewriting the metadata rather than reshaping keeps a padded channel stride,
/// so a weight the pitched allocator already aligned for TMA is not copied to
/// say so. One that is not gets a pitched copy here rather than a second kernel
/// inside the matmul.
fn reshape_weight(weight: CubeTensor) -> CubeTensor {
    let mut weight = crate::kernel::untile(weight);
    let dim_c = weight.meta.num_dims() - 1;
    let strides = [weight.meta.strides()[0], weight.meta.strides()[dim_c]];
    let shape = [weight.meta.shape()[0], weight.meta.shape()[dim_c]];

    *weight.meta = Metadata::new(shape, strides);

    match strides[1] {
        1 => weight,
        _ => into_contiguous_aligned(weight),
    }
}

/// Data gradient of a dense convolution into `in_grad`: `[M, C_out] @ [C_out, taps * C_in]`,
/// then [`col2im`].
///
/// The matmul yields the gradient of the im2col columns `[M, taps * C_in]`;
/// [`col2im`] scatter-adds them onto the input gradient — each input pixel
/// receives the sum over every tap whose window read it. Declines `groups != 1`,
/// pointwise unit stride (kept for [`dgrad_im2col_1x1`]'s unmaterialised matmul) and columns over
/// the workspace budget, before allocating them.
///
/// # Assumptions
///
/// What `ConvDataCall` states of its operands and `in_grad`.
pub fn dgrad_im2col<const N: usize>(
    out_grad: CubeTensor,
    weight: CubeTensor,
    in_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let dim_c = out_grad.meta.num_dims() - 1;
    if options.groups != 1 {
        return Err(ConvSetupError::Groups(options.groups));
    }
    if check_pointwise(&weight.meta.shape()[1..dim_c], &options).is_ok() {
        return Err(ConvSetupError::Unknown);
    }

    let kernel_shape = weight.meta.shape()[1..dim_c].to_vec();
    let out_channels = weight.meta.shape()[0];
    let in_channels = weight.meta.shape()[dim_c];
    let cols = kernel_shape.iter().product::<usize>() * in_channels;
    let out_shape = out_grad.meta.shape()[1..dim_c].to_vec();
    let rows = out_grad.meta.shape()[..dim_c].iter().product::<usize>();

    if !fits_workspace(&out_grad, rows, cols) {
        return Err(ConvSetupError::Unknown);
    }
    let dtype = out_grad.dtype;
    let out_grad = reshape_input(out_grad);
    let weight = reshape(weight, Shape::new([out_channels, cols]));
    matmul_accepts_rhs(&weight)?;
    // Padded rows, unlike the other workspaces: the matmul writes these columns, and a dense row of
    // an odd width leaves it one element a write.
    let columns = empty_device_dtype(
        out_grad.client.clone(),
        out_grad.device.clone(),
        Shape::new([rows, cols]),
        dtype,
    );
    matmul_into(
        out_grad,
        weight,
        columns.clone(),
        dtype,
        MatmulStrategy::default(),
    )?;
    col2im::<N>(columns, &out_shape, in_grad, &kernel_shape, &options);
    Ok(())
}

/// The gradient of a pointwise convolution with respect to its input, as one
/// matmul into `in_grad`.
///
/// `grad_in[(n, h, w), c_in] = sum over c_out of grad_out[(n, h, w), c_out] *
/// weight[c_out, c_in]`. The data gradient's general path computes the same thing
/// as a transposed convolution, which has no NHWC path and runs a naive kernel on
/// a device with no accelerated matmul for the dtype.
///
/// # Assumptions
///
/// What `ConvDataCall` states of its operands and `in_grad`.
pub fn dgrad_im2col_1x1<const N: usize>(
    out_grad: CubeTensor,
    weight: CubeTensor,
    in_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), ConvSetupError> {
    let dim_c = out_grad.meta.num_dims() - 1;

    check_pointwise(&weight.meta.shape()[1..dim_c], &options)?;

    let out_grad = reshape_input(out_grad); // [(NHW), C_out] : [M, K]
    let dtype = out_grad.dtype;

    // No transpose here, unlike the forward: it wants `[K, N]` and the weight's
    // own order *is* `[C_out, C_in]`, because this reduces over `C_out` where
    // the forward reduces over `C_in`.
    let weight = reshape_weight(weight); // [K, N]
    matmul_accepts_rhs(&weight)?;

    matmul_into(
        out_grad,
        weight,
        rows_view(&in_grad), // [M, N]
        dtype,
        MatmulStrategy::default(),
    )?;
    Ok(())
}

/// The gradient of a pointwise convolution with respect to its weight, as one
/// matmul.
///
/// `grad_w[c_out, c_in] = sum over (n, h, w) of grad_out[(n, h, w), c_out] *
/// input[(n, h, w), c_in]` — a tall reduction into a small output, which the
/// direct form, convolving the input by the gradient, hides from the matmul
/// tuner.
pub(crate) fn wgrad_im2col_1x1<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), String> {
    let dim_c = input.meta.num_dims() - 1;

    check_pointwise(&weight_grad.meta.shape()[1..dim_c], &options).map_err(cause)?;

    let input = reshape_input(input); // [(NHW), C_in] : [M, N]
    let out_grad = reshape_input(out_grad); // [(NHW), C_out] : [M, K]
    contract_rows_into(out_grad, input, &weight_grad, None)
}

/// How few rows of the contraction a single piece may be left with.
///
/// The cut is worth making because it buys parallelism, and stops being worth
/// making once each piece is too short to amortise its own launch. Flat across
/// every piece count [`MAX_SPLIT`] leaves reachable, on the shapes measured, so
/// the exact value is not delicate.
const MIN_SPLIT_ROWS: usize = 2048;

/// The most pieces to cut into, so that the reduction putting them back stays
/// small next to the matmul that produced them.
const MAX_SPLIT: usize = 64;

/// How many pieces to cut a weight gradient's contraction into, or `None` when
/// cutting it does not apply.
///
/// A weight gradient contracts over every pixel in the batch, so `k` is enormous
/// against an output that is only `c_out` by `c_in`. A matmul kernel gives each
/// output element the whole of `k`, which leaves a device with far more lanes
/// than there are output elements mostly idle — the arithmetic is fine and the
/// *shape* is wrong. Cutting `k` into independent pieces multiplies the work
/// items by the cut and costs one small reduction to put back.
///
/// Declines a contraction too short to be worth cutting, and one that none of
/// the cuts it considers divides — the search tries powers of two only, which is
/// where `k = batch * height * width` almost always has its factors, so the rare
/// `k` whose only equal cuts are odd is left uncut rather than sent down a shape
/// nothing measured. Whether the cut *pays* is left to autotune, which measures
/// it against the uncut form on the actual shape — a guess about where the
/// crossover lies would only be a worse version of that measurement.
///
/// The count has to divide `k` exactly, since the whole point is that the
/// reshape splitting it is free.
fn split_count(k: usize) -> Option<usize> {
    if k < MIN_SPLIT_ROWS * 2 {
        return None;
    }

    let by_rows = k / MIN_SPLIT_ROWS;
    let ceiling = Ord::min(by_rows, MAX_SPLIT);

    // Powers of two downward, so the split divides `k` and the pieces are
    // equal. `k` is `batch * height * width` and usually has many factors of
    // two, but nothing guarantees it, so this can come back empty.
    (1..=ceiling.ilog2())
        .rev()
        .map(|log| 1usize << log)
        .find(|split| k.is_multiple_of(*split))
}

/// The gradient with respect to a 1x1 convolution's weight, with the
/// contraction cut into independent pieces and summed.
///
/// Identical arithmetic to [`wgrad_im2col_1x1`] up to the order the products
/// are added in, and the same single matmul underneath — only batched, over a
/// `k` that has been cut. See [`split_count`] for why that is worth doing.
///
/// Registered beside the uncut form rather than replacing it, so that autotune
/// decides per shape: the cut is a large win where the output is small and a
/// small loss where it is not, and which side a shape falls on is exactly the
/// kind of thing measuring answers better than a rule.
pub(crate) fn wgrad_im2col_1x1_split<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), String> {
    let dim_c = input.meta.num_dims() - 1;

    check_pointwise(&weight_grad.meta.shape()[1..dim_c], &options).map_err(cause)?;

    // The key holds the batch only anchored, so whether the contraction can be cut turns on the
    // real shape and is refused here.
    let rows: usize = input.meta.shape()[..dim_c].iter().product();
    let split = split_count(rows)
        .ok_or_else(|| format!("the contraction of {rows} rows has no equal cut"))?;

    let input = reshape_input(input); // [M, C_in]
    let out_grad = reshape_input(out_grad); // [M, C_out]
    contract_rows_into(out_grad, input, &weight_grad, Some(split))
}

/// `grad`, `[rows, c_out]`, and `columns`, `[rows, cols]`, contracted over their rows into
/// `weight_grad`, a dense tensor of `c_out * cols` elements. `pieces`, which divides `rows`, cuts
/// the contraction into that many partial products in a workspace of this call, then sums them.
fn contract_rows_into(
    grad: CubeTensor,
    columns: CubeTensor,
    weight_grad: &CubeTensor,
    pieces: Option<usize>,
) -> Result<(), String> {
    let (rows, out_channels) = (grad.meta.shape()[0], grad.meta.shape()[1]);
    let cols = columns.meta.shape()[1];
    let dtype = grad.dtype;

    // Metadata swaps, so the matmul reads the gradient K-major rather than a transposed copy of
    // it being made, and reshapes of the leading axis, which are free too.
    let Some(split) = pieces else {
        return matmul_into(
            swap_dims(grad, 0, 1), // [c_out, rows]
            columns,
            dense_view(weight_grad, &[out_channels, cols]),
            dtype,
            MatmulStrategy::default(),
        )
        .map_err(cause);
    };
    let per = rows / split;
    let grad = swap_dims(reshape(grad, Shape::new([split, per, out_channels])), 1, 2);
    let columns = reshape(columns, Shape::new([split, per, cols]));

    let partials = empty_device_contiguous_dtype(
        weight_grad.client.clone(),
        weight_grad.device.clone(),
        Shape::new([split, out_channels, cols]),
        dtype,
    );
    matmul_into(
        grad,
        columns,
        partials.clone(),
        dtype,
        MatmulStrategy::default(),
    )
    .map_err(cause)?;
    sum_dim_into(
        partials,
        dense_view(weight_grad, &[1, out_channels, cols]),
        0,
        KernelReduceStrategy::default(),
    )
    .map_err(cause)
}

/// One kernel tap's gather slices: the image window and the column window it
/// fills. `image` indexes `[batch, ..in_spatial, channels]`; `columns` indexes
/// `[batch, ..out_spatial, taps * channels]`. Both select the same number of
/// elements: the outputs whose read lands inside the image, and the input
/// pixels those outputs read.
struct TapBlock {
    image: Vec<Slice>,
    columns: Vec<Slice>,
}

/// Merge only the batch/spatial axes, retaining the column matrix's row pitch.
/// A pitched allocation is not strictly contiguous, but its leading axes can
/// still form one regularly strided row axis.
fn flatten_columns(mut columns: CubeTensor) -> CubeTensor {
    let rank = columns.meta.num_dims();
    let dim_c = rank - 1;
    let shape = columns.meta.shape();
    let strides = columns.meta.strides();
    let rows = shape[..dim_c].iter().product::<usize>();
    let width = shape[dim_c];
    if (0..dim_c - 1).all(|i| strides[i] == strides[i + 1] * shape[i + 1]) {
        let matrix_strides = [strides[dim_c - 1], strides[dim_c]];
        *columns.meta = Metadata::new([rows, width], matrix_strides);
        columns
    } else {
        reshape(columns, Shape::new([rows, width]))
    }
}

/// Prefer direct lowering into a matrix, and keep the slice implementation for
/// unsupported types and runtimes. Both paths write into the caller's allocation,
/// preserving its row pitch and workspace bound.
fn im2col_matrix<const N: usize>(
    input: CubeTensor,
    columns: CubeTensor,
    out_shape: &[usize],
    kernel_shape: &[usize],
    options: &ConvOptions<N>,
) -> CubeTensor {
    let input = if input.dtype == DType::F32
        && (1..=3).contains(&N)
        && input.client.properties().hardware.num_cpu_cores.is_none()
    {
        // In particular, weight gradients can receive an NCHW view. Convert it
        // once rather than gather that layout independently for every tap.
        let input = into_contiguous_aligned(input);
        let launched = cubek::convolution::launch_im2col::<N>(
            &input.client,
            cubek::convolution::Im2colTensors {
                input: input.clone().binding(),
                columns: columns.clone().binding(),
            },
            core::array::from_fn(|axis| out_shape[axis]),
            core::array::from_fn(|axis| kernel_shape[axis]),
            cubek::convolution::ConvolutionArgs {
                stride: options.stride,
                padding: options.padding_begin(),
                dilation: options.dilation,
            },
            dtype_to_storage_type(input.dtype),
        );
        if launched.is_ok() {
            return columns;
        }
        input
    } else {
        input
    };
    flatten_columns(im2col::<N>(
        input,
        columns,
        out_shape,
        kernel_shape,
        options,
    ))
}

/// The windows [`im2col`] gathers. [`col2im_kernel`] re-derives the same
/// geometry from the tap formula rather than reading [`TapBlock`]s.
///
/// Tap `0` is the zero offset. The index increases with the last kernel axis
/// varying fastest, which is the weight's NHWC order. A tap that misses the
/// image on every output is omitted; `clipped` is set when any column is left
/// unwritten, which is what tells [`im2col`] to zero its buffer first.
fn plan_taps<const N: usize>(
    batch: usize,
    channels: usize,
    in_shape: &[usize],
    out_shape: &[usize],
    kernel_shape: &[usize],
    options: &ConvOptions<N>,
) -> (Vec<TapBlock>, bool) {
    let taps: usize = kernel_shape.iter().product();
    let mut blocks = Vec::with_capacity(taps);
    let mut clipped = false;

    for tap in 0..taps {
        // The tap's index per spatial dimension, innermost varying fastest —
        // the order the column axis is laid out in.
        let mut rest = tap;
        let mut offsets = [0usize; N];
        for axis in (0..N).rev() {
            offsets[axis] = rest % kernel_shape[axis];
            rest /= kernel_shape[axis];
        }

        let mut image = vec![Slice::from(0..batch)];
        let mut columns = vec![Slice::from(0..batch)];
        let mut covers_nothing = false;

        for axis in 0..N {
            let stride = options.stride[axis] as isize;
            // Where this tap reads for output zero. Negative under padding.
            let base = (offsets[axis] * options.dilation[axis]) as isize
                - options.padding_begin()[axis] as isize;
            let extent = in_shape[axis] as isize;

            // The outputs whose read lands inside the image. Everything else is
            // padding, and zero is already the answer there.
            // Rounded up by hand: `isize::div_ceil` is not stable, and both
            // operands are positive here.
            let first = match base >= 0 {
                true => 0,
                false => (-base + stride - 1) / stride,
            };
            let last = match extent - 1 - base {
                reach if reach < 0 => 0,
                reach => Ord::min(out_shape[axis] as isize, reach / stride + 1),
            };

            if last <= first {
                covers_nothing = true;
                break;
            }

            clipped |= first > 0 || last < out_shape[axis] as isize;

            // Exactly `last - first` elements: the end is one past the last one
            // the step actually lands on, not one past the range it spans.
            let start = first * stride + base;
            image.push(Slice {
                start,
                end: Some(start + (last - first - 1) * stride + 1),
                step: stride,
            });
            columns.push(Slice {
                start: first,
                end: Some(last),
                step: 1,
            });
        }

        // A tap that reads outside the image everywhere — a kernel wider than
        // the padded image. Its columns stay zero.
        if covers_nothing {
            clipped = true;
            continue;
        }

        image.push(Slice::from(0..channels));
        columns.push(Slice::from(tap * channels..(tap + 1) * channels));
        blocks.push(TapBlock { image, columns });
    }

    (blocks, clipped)
}

/// The input laid out as the matrix a weight gradient contracts against:
/// `[(batch, ..out spatial), (..kernel, channels)]`.
///
/// `columns[(n, ..o), (..k, c)] = input[n, ..o * stride + k * dilation -
/// padding.., c]`, and zero where that reads outside the image — a padded
/// position contributes nothing to the gradient, so zero *is* the answer.
///
/// Built from one assignment per kernel tap rather than a kernel of its own.
/// Each tap owns a contiguous block of columns and reads a sub-rectangle of the
/// image, so at unit stride its source is a plain slice — metadata only. A
/// strided convolution pays a gather per tap on top.
///
/// The column axis is ordered `(..kernel, channels)` deliberately: that is the
/// weight's own NHWC layout, so what the matmul produces needs reshaping and
/// not permuting.
///
/// **This materialises.** The column matrix holds every pixel once per tap that
/// reads it — nine times over for a 3x3 — which is what im2col costs everywhere
/// and what buys the contraction a shape a matmul can hold.
fn im2col<const N: usize>(
    input: CubeTensor,
    columns: CubeTensor,
    out_shape: &[usize],
    kernel_shape: &[usize],
    options: &ConvOptions<N>,
) -> CubeTensor {
    let rank = input.meta.num_dims();
    let dim_c = rank - 1;

    let batch = input.meta.shape()[0];
    let channels = input.meta.shape()[dim_c];
    let in_shape = input.meta.shape()[1..dim_c].to_vec();

    // Any clipped tap leaves unwritten columns that must be zeroed first.
    let (blocks, clipped) =
        plan_taps::<N>(batch, channels, &in_shape, out_shape, kernel_shape, options);

    // Only a clipped tap leaves a hole, and with no padding there is none: the
    // taps together write every column, so the fill would be a full pass over
    // the largest buffer here that nothing reads back.
    let columns = match clipped {
        true => fill_device_dtype(
            columns,
            InputScalar::new(0u32, dtype_to_storage_type(input.dtype)),
        ),
        false => columns,
    };
    let mut row_shape = vec![batch];
    row_shape.extend_from_slice(out_shape);
    let mut columns = split_dim(columns, 0, &row_shape);

    for block in blocks {
        let gathered = slice_with_steps(input.clone(), &block.image);
        columns = slice_assign(columns, &block.columns, gathered);
    }

    columns
}

/// Scatter-add [`im2col`]'s adjoint in one kernel into `grad_in`, a dense channels-last tensor.
/// One thread owns one input element and sums every tap that read it, so overlapping taps do not
/// race, and every element of `grad_in` is written.
fn col2im<const N: usize>(
    columns: CubeTensor,
    out_shape: &[usize],
    grad_in: CubeTensor,
    kernel_shape: &[usize],
    options: &ConvOptions<N>,
) {
    let channels = grad_in.meta.shape()[N + 1]; // NHWC: [batch, ..spatial, C]
    let taps = kernel_shape.iter().product::<usize>();
    let dtype = columns.dtype;
    let accumulation_dtype = match dtype {
        DType::F16 | DType::BF16 => DType::F32,
        _ => dtype,
    };
    let client = columns.client.clone();

    let num_elems = grad_in.meta.num_elements();
    let cube_dim = CubeDim::new(&client, num_elems);
    let cube_count = calculate_cube_count_elemwise(&client, num_elems, cube_dim);
    let pad = options.padding_begin();

    let mut kernel = SequenceArg::new();
    let mut stride = SequenceArg::new();
    let mut padding = SequenceArg::new();
    let mut dilation = SequenceArg::new();
    let mut out_spatial = SequenceArg::new();
    for axis in 0..N {
        kernel.push(kernel_shape[axis]);
        stride.push(options.stride[axis]);
        padding.push(pad[axis]);
        dilation.push(options.dilation[axis]);
        out_spatial.push(out_shape[axis]);
    }

    unsafe {
        col2im_kernel::launch_unchecked(
            &client,
            cube_count,
            cube_dim,
            address_type!(columns, grad_in),
            columns.into_tensor_arg(),
            grad_in.clone().into_linear_view(),
            shape_divmod(&grad_in),
            kernel,
            stride,
            padding,
            dilation,
            out_spatial,
            taps,
            channels,
            [
                dtype_to_storage_type(dtype),
                dtype_to_storage_type(accumulation_dtype),
            ],
        );
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn col2im_kernel<E: Numeric, A: Numeric>(
    columns: &Tensor<E>,
    mut grad_in: LinearViewMut<'_, E>,
    grad_in_shape: Sequence<FastDivmod<usize>>,
    kernel: Sequence<usize>,
    stride: Sequence<usize>,
    pad: Sequence<usize>,
    dilation: Sequence<usize>,
    out_spatial: Sequence<usize>,
    taps: usize,
    channels: usize,
    #[define(E, A)] _dtypes: [ElemType; 2],
) {
    if !grad_in.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }

    let spatial = comptime![kernel.len()];
    let (_, pos) = decompose_linear(ABSOLUTE_POS, &grad_in_shape);
    let n = pos[0];
    let cin = pos[spatial + 1];
    let mut val = A::zero();

    for tap in 0..taps {
        // Row-major over `[batch, ..out_spatial]`, matching `reshape_input`.
        let mut m = n;
        let mut hit = true;

        #[unroll]
        for axis in 0..spatial {
            let mut divisor = 1;
            #[unroll]
            for later in 0..spatial {
                if later > axis {
                    divisor *= kernel[later];
                }
            }
            let offset = (tap / divisor) % kernel[axis];
            let numerator = pos[axis + 1] + pad[axis];
            let shift = offset * dilation[axis];
            let fits = numerator >= shift;
            let numerator = numerator - shift;
            let step = stride[axis];
            let out_pos = numerator / step;
            hit = hit && fits && out_pos * step == numerator && out_pos < out_spatial[axis];
            m = m * out_spatial[axis] + out_pos;
        }

        if hit {
            // Through the strides: a pitched allocator pads each matmul output
            // row, so a row is not always `taps * channels` elements long.
            val += A::cast_from(
                columns[m * columns.stride(0) + (tap * channels + cin) * columns.stride(1)],
            );
        }
    }

    grad_in.write(ABSOLUTE_POS, E::cast_from(val));
}

/// The gradient with respect to a dense convolution's weight, as one matmul
/// over the input's columns.
///
/// Convolving the input *by the output gradient* gives the same numbers, but
/// makes the gradient the kernel: one as large as the whole feature map, over
/// channels numbering only the batch, which is the worst shape a direct
/// convolution can be handed.
///
/// Laid out as columns it is `[c_out, m] @ [m, ..kernel * c_in]`, a matmul —
/// and one whose contraction is enormous against a small output, so
/// [`split_count`] applies for the same reason it does to the pointwise case.
///
/// The cost is the materialisation: see [`im2col`]. That is the trade this
/// makes, and it is why it is offered to autotune rather than taken as a rule.
pub(crate) fn wgrad_im2col<const N: usize>(
    input: CubeTensor,
    out_grad: CubeTensor,
    weight_grad: CubeTensor,
    options: ConvOptions<N>,
) -> Result<(), String> {
    let rank = input.meta.num_dims();
    let dim_c = rank - 1;

    if options.groups != 1 {
        return Err(cause(ConvSetupError::Groups(options.groups)));
    }

    let in_channels = input.meta.shape()[dim_c];
    let kernel_shape = weight_grad.meta.shape()[1..dim_c].to_vec();
    let out_shape = out_grad.meta.shape()[1..dim_c].to_vec();

    let cols = kernel_shape.iter().product::<usize>() * in_channels;
    let rows = out_grad.meta.shape()[..dim_c].iter().product::<usize>();

    if !fits_workspace(&input, rows, cols) {
        return Err(format!(
            "the columns of {rows} rows by {cols} exceed the workspace budget"
        ));
    }
    let columns = forward_columns(&input, rows, cols);
    let columns = im2col_matrix::<N>(input, columns, &out_shape, &kernel_shape, &options);

    let out_grad = reshape_input(out_grad); // [m, c_out]
    contract_rows_into(out_grad, columns, &weight_grad, split_count(rows))
}

#[cfg(all(
    test,
    any(
        feature = "cuda",
        feature = "hip",
        feature = "vulkan",
        feature = "metal"
    )
))]
mod tests {
    use super::*;
    use crate::{
        kernel::into_contiguous,
        ops::{expand, from_data, into_data_sync},
    };
    use burn_backend::TensorData;

    #[test]
    fn forward_workspace_is_bounded_without_row_padding() {
        let device = CubeDevice::default();
        let input = empty_device_dtype(device.client(), device, Shape::new([1]), DType::F32);

        // A 1x2 filter over a 4096x4097 image: pitched 16-byte rows would
        // allocate 256 MiB even though the logical workspace is only 128 MiB.
        let rows = 4096 * 4096;
        assert!(fits_workspace(&input, rows, 2));
        let columns = forward_columns(&input, rows, 2);
        assert_eq!(&columns.meta.strides()[..], &[2, 1]);
        assert_eq!(columns.handle.size(), 128 * 1024 * 1024);
        assert!(!fits_workspace(&input, rows + 1, 2));
    }

    /// Expanding leaves the batch a stride of 0, though each image's rows lie together.
    #[test]
    fn a_pointwise_convolution_reads_an_expanded_batch_as_copies_of_its_image() {
        let device = CubeDevice::default();
        // Without the row padding an upload may have, which would be copied away.
        let image = into_contiguous(from_data(
            TensorData::new((1..=12).map(|v| v as f32).collect(), [1, 2, 2, 3]),
            &device,
        ));
        assert_eq!(image.meta.strides()[1..], [6, 3, 1]);
        let weight = from_data(
            TensorData::new(vec![1.0f32, 0.0, 2.0, 0.0, 1.0, -1.0], [2, 1, 1, 3]),
            &device,
        );
        let out = empty_device_contiguous_dtype(
            device.client(),
            device.clone(),
            Shape::new([3, 2, 2, 2]),
            DType::F32,
        );
        conv_im2col_1x1::<2>(
            expand(image, Shape::new([3, 2, 2, 3])),
            weight,
            None,
            ConvOptions::new([1; 2], [0; 2], [1; 2], 1),
            out.clone(),
        )
        .unwrap();

        let of_one_image = [7.0f32, -1.0, 16.0, -1.0, 25.0, -1.0, 34.0, -1.0];
        assert_eq!(
            into_data_sync(out).try_to_vec::<f32>().unwrap(),
            of_one_image.repeat(3)
        );
    }

    #[test]
    fn slice_lowering_preserves_workspace_and_zeros_padding() {
        let device = CubeDevice::default();
        let input = from_data(
            TensorData::new(vec![1.0f32, -2.0, 3.0, 5.0], [1, 4, 1]),
            &device,
        );
        // Nonzero contents ensure omitted padding positions are actually cleared.
        let columns = into_contiguous(from_data(
            TensorData::new(vec![99.0f32; 12], [4, 3]),
            &device,
        ));
        let workspace_bytes = columns.handle.size();
        let columns = flatten_columns(im2col(
            input,
            columns,
            &[4],
            &[3],
            &ConvOptions::new([1], [1], [1], 1),
        ));
        assert_eq!(&columns.meta.strides()[..], &[3, 1]);
        assert_eq!(columns.handle.size(), workspace_bytes);
        assert_eq!(
            into_data_sync(columns).try_to_vec::<f32>().unwrap(),
            [
                0.0, 1.0, -2.0, 1.0, -2.0, 3.0, -2.0, 3.0, 5.0, 3.0, 5.0, 0.0
            ]
        );
    }

    #[test]
    fn a_dense_view_reshapes_over_the_same_buffer() {
        let device = CubeDevice::default();
        let data = (0..24).map(|value| value as f32).collect::<Vec<_>>();
        let tensor = from_data(TensorData::new(data.clone(), [2, 3, 4]), &device);
        let view = dense_view(&tensor, &[6, 4]);
        assert_eq!(view.meta.shape().to_vec(), vec![6, 4]);
        assert_eq!(view.meta.strides().to_vec(), vec![4, 1]);
        assert_eq!(into_data_sync(view).try_to_vec::<f32>().unwrap(), data);
    }

    #[test]
    fn matmul_pieces_are_summed_into_the_gradient() {
        let device = CubeDevice::default();
        let grad = from_data(TensorData::new(vec![1.0f32; 8], [4, 2]), &device);
        let columns = from_data(TensorData::new(vec![1.0f32; 8], [4, 2]), &device);
        let weight_grad = empty_device_contiguous_dtype(
            device.client(),
            device.clone(),
            Shape::new([2, 2]),
            DType::F32,
        );
        contract_rows_into(grad, columns, &weight_grad, Some(2)).unwrap();
        assert_eq!(
            into_data_sync(weight_grad).try_to_vec::<f32>().unwrap(),
            vec![4.0; 4]
        );
    }
}
