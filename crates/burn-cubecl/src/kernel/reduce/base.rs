//! Reduction dispatch over `cubek::reduce::Reduce`.

#[cfg(feature = "autotune")]
use super::autotune_reduce_dims_plan;
use crate::CubeDevice;
use crate::ops::permute;
use crate::{
    ops::numeric::{empty_device_contiguous_dtype, fill_device_dtype, zeros_client},
    tensor::CubeTensor,
};
use burn_backend::cubecl::{dtype_to_elem_type, dtype_to_storage_type, elem_type_to_dtype};
use burn_backend::{DType, TensorMetadata};
use burn_std::{BoolDType, Metadata, Shape, Strides};
use core::fmt;
use cubecl::prelude::InputScalar;
use cubecl::tile::launch::Decline;
use cubek::reduce::{Reduce, ReduceOp, Strategy};

/// Reduction operations supported by `burn-cubecl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOperation {
    /// Element-wise sum along the reduced axis.
    Sum,
    /// Element-wise product along the reduced axis.
    Prod,
    /// Arithmetic mean along the reduced axis.
    Mean,
    /// Maximum value along the reduced axis.
    Max,
    /// Minimum value along the reduced axis.
    Min,
    /// Maximum absolute value along the reduced axis.
    MaxAbs,
    /// Index of the maximum value along the reduced axis.
    ArgMax,
    /// Index of the minimum value along the reduced axis.
    ArgMin,
    /// Logical OR across elements along the reduced axis.
    Any,
    /// Logical AND across elements along the reduced axis.
    All,
}

impl ReduceOperation {
    fn to_cubek(self) -> ReduceOp {
        match self {
            Self::Sum => ReduceOp::Sum,
            Self::Prod => ReduceOp::Prod,
            Self::Mean => ReduceOp::Mean,
            Self::Max => ReduceOp::Max,
            Self::Min => ReduceOp::Min,
            Self::MaxAbs => ReduceOp::MaxAbs,
            Self::ArgMax => ReduceOp::ArgMax,
            Self::ArgMin => ReduceOp::ArgMin,
            Self::Any => ReduceOp::Any,
            Self::All => ReduceOp::All,
        }
    }

    fn carries_indices(self) -> bool {
        matches!(self, Self::ArgMax | Self::ArgMin)
    }
}

/// Errors returned by `burn-cubecl` reduction dispatch.
#[derive(Debug, Clone)]
pub enum ReduceError {
    /// Reduction axis is out of bounds for the tensor rank.
    InvalidAxis {
        /// Requested reduction axis.
        axis: usize,
        /// Input tensor rank.
        rank: usize,
    },
    /// Reduction axis has fewer elements than required.
    ReduceAxisTooSmall {
        /// Actual length of the reduced axis.
        axis_length: usize,
        /// Minimum required axis length.
        k: usize,
    },
    /// Reduction operation does not produce indices.
    IndicesUnsupported {
        /// Human-readable operation name.
        operation: &'static str,
    },
    /// Underlying `cubek` compositional planner declined the reduction.
    Declined(Decline),
}

impl fmt::Display for ReduceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAxis { axis, rank } => {
                write!(f, "invalid reduction axis {axis} for tensor rank {rank}")
            }
            Self::ReduceAxisTooSmall { axis_length, k } => {
                write!(f, "reduction axis length {axis_length} is smaller than {k}")
            }
            Self::IndicesUnsupported { operation } => {
                write!(f, "reduction {operation} does not produce indices")
            }
            Self::Declined(decline) => write!(f, "reduction declined: {decline:?}"),
        }
    }
}

impl From<Decline> for ReduceError {
    fn from(value: Decline) -> Self {
        Self::Declined(value)
    }
}

fn empty_reduce_identity(config: ReduceOperation, dtype: DType) -> Option<f64> {
    match config {
        ReduceOperation::Sum | ReduceOperation::Any => Some(0.0),
        ReduceOperation::Prod | ReduceOperation::All => Some(1.0),
        ReduceOperation::Mean => dtype.is_float().then_some(f64::NAN),
        ReduceOperation::Max
        | ReduceOperation::Min
        | ReduceOperation::MaxAbs
        | ReduceOperation::ArgMax
        | ReduceOperation::ArgMin => None,
    }
}

fn reduce_empty_axis(
    output: CubeTensor,
    axis_length: usize,
    config: ReduceOperation,
) -> Result<CubeTensor, ReduceError> {
    let identity =
        empty_reduce_identity(config, output.dtype).ok_or(ReduceError::ReduceAxisTooSmall {
            axis_length,
            k: 1,
        })?;

    if output.meta.num_elements() == 0 {
        return Ok(output);
    }

    let identity = InputScalar::new(identity, dtype_to_storage_type(output.dtype));
    Ok(fill_device_dtype(output, identity))
}

/// The sum of every element of `tensor`, in a tensor of shape `[1]`.
pub fn sum(tensor: CubeTensor, strategy: KernelReduceStrategy) -> Result<CubeTensor, ReduceError> {
    if tensor.meta.num_elements() == 0 {
        return Ok(zeros_client(
            tensor.client.clone(),
            tensor.device.clone(),
            [1].into(),
            tensor.dtype,
        ));
    }
    let mut tensor = crate::kernel::untile(tensor);
    if tensor.is_contiguous() {
        *tensor.meta = Metadata::new([tensor.meta.num_elements()], [1]);
    }
    reduce(tensor, None, strategy, ReduceOperation::Sum)
}

/// Reduce all elements of `tensor` into a `[1]` scalar tensor.
pub fn reduce(
    mut tensor: CubeTensor,
    output_dtype: Option<DType>,
    strategy: KernelReduceStrategy,
    config: ReduceOperation,
) -> Result<CubeTensor, ReduceError> {
    let sorted_axis = argsort(tensor.meta.shape());
    for axis in sorted_axis {
        tensor = reduce_dim(tensor, output_dtype, axis, strategy.clone(), config)?;
    }
    *tensor.meta = Metadata::new([1], [1]);
    Ok(tensor)
}

/// Reduce several `dims` of `input`, keeping each at length 1.
pub fn reduce_dims(
    input: CubeTensor,
    output_dtype: Option<DType>,
    dims: &[usize],
    strategy: KernelReduceStrategy,
    config: ReduceOperation,
) -> Result<CubeTensor, ReduceError> {
    let input = crate::kernel::untile(input);

    #[cfg(feature = "autotune")]
    if matches!(strategy, KernelReduceStrategy::Autotune)
        && output_dtype.is_none()
        && matches!(config, ReduceOperation::Sum | ReduceOperation::Mean)
        && (matches!(config, ReduceOperation::Sum) || input.dtype.is_float())
        && (0..input.meta.num_dims())
            .filter(|dim| dims.contains(dim))
            .count()
            > 1
        && input.meta.shape().iter().all(|&size| size > 0)
    {
        return Ok(autotune_reduce_dims_plan(input, dims, config));
    }

    reduce_dims_folded(input, output_dtype, dims, strategy, config)
}

/// Reduces a rank-N input in contiguous memory runs, keeping reduced axes at size one.
pub(super) fn reduce_dims_folded(
    input: CubeTensor,
    output_dtype: Option<DType>,
    dims: &[usize],
    strategy: KernelReduceStrategy,
    config: ReduceOperation,
) -> Result<CubeTensor, ReduceError> {
    let rank = input.meta.num_dims();
    let shape = input.meta.shape();
    let reduced: Vec<usize> = (0..rank).filter(|dim| dims.contains(dim)).collect();

    let empty: Vec<usize> = reduced
        .iter()
        .copied()
        .filter(|dim| shape[*dim] == 0)
        .collect();

    let mut left: Vec<usize> = reduced
        .iter()
        .copied()
        .filter(|dim| shape[*dim] > 1)
        .collect();

    if empty.is_empty() {
        match (reduced.first(), left.len()) {
            (None, _) => return Ok(input),
            (Some(&dim), 0) => return reduce_dim(input, output_dtype, dim, strategy, config),
            (_, 1) => return reduce_dim(input, output_dtype, left[0], strategy, config),
            _ => {}
        }
    }

    let mut tensor = input;

    for dim in empty {
        tensor = reduce_dim(tensor, output_dtype, dim, strategy.clone(), config)?;
    }

    while !left.is_empty() {
        let run =
            largest_run_memory_holds_together(tensor.meta.shape(), tensor.meta.strides(), &left);
        tensor = reduce_folded_run(tensor, &run, output_dtype, strategy.clone(), config)?;

        left.retain(|dim| !run.contains(dim));
    }

    Ok(tensor)
}

fn reduce_folded_run(
    input: CubeTensor,
    run: &[usize],
    output_dtype: Option<DType>,
    strategy: KernelReduceStrategy,
    config: ReduceOperation,
) -> Result<CubeTensor, ReduceError> {
    let mut shape = input.meta.shape().clone();
    let rest = (0..shape.num_dims()).filter(|dim| !run.contains(dim));
    let order: Vec<_> = run.iter().copied().chain(rest).collect();
    let mut presented = permute(input, &order);
    fold_leading_dims(&mut presented, run.len());
    let mut output = reduce_dim(presented, output_dtype, 0, strategy, config)?;

    for &dim in run {
        shape[dim] = 1;
    }
    *output.meta = Metadata::new(shape.clone(), burn_std::tensor::contiguous_strides(&shape));
    Ok(output)
}

/// Sums a nonempty tensor over nonempty `dims` without narrowing any intermediate sums.
pub(crate) fn sum_dims_single_pass(
    input: CubeTensor,
    dims: &[usize],
) -> Result<CubeTensor, ReduceError> {
    let input = crate::kernel::untile(input);
    let shape = input.meta.shape();
    let run = largest_run_memory_holds_together(shape, input.meta.strides(), dims);
    let active_dims = dims.iter().filter(|&&dim| shape[dim] > 1).count();

    if run.len() < active_dims {
        return reduce_dims_copy(input, dims, ReduceOperation::Sum);
    }
    if run.is_empty() {
        return reduce_dim(
            input,
            None,
            dims[0],
            Default::default(),
            ReduceOperation::Sum,
        );
    }
    reduce_folded_run(input, &run, None, Default::default(), ReduceOperation::Sum)
}

/// Presents the input as `[kept_elements, reduced_elements]`, copying when required.
pub(super) fn reduce_dims_copy(
    input: CubeTensor,
    dims: &[usize],
    config: ReduceOperation,
) -> Result<CubeTensor, ReduceError> {
    let rank = input.meta.num_dims();
    let original_shape = input.meta.shape().clone();
    let kept: Vec<usize> = (0..rank).filter(|dim| !dims.contains(dim)).collect();
    let reduced: Vec<usize> = (0..rank).filter(|dim| dims.contains(dim)).collect();
    let kept_len = kept.iter().map(|&dim| original_shape[dim]).product();
    let reduced_len = reduced.iter().map(|&dim| original_shape[dim]).product();
    let order: Vec<usize> = kept.into_iter().chain(reduced.iter().copied()).collect();

    let presented = permute(input, &order);
    let folded = crate::ops::reshape(presented, Shape::new([kept_len, reduced_len]));
    let mut output = reduce_dim(folded, None, 1, Default::default(), config)?;

    let mut output_shape = original_shape;
    for dim in reduced {
        output_shape[dim] = 1;
    }
    *output.meta = Metadata::new(
        output_shape.clone(),
        burn_std::tensor::contiguous_strides(&output_shape),
    );
    Ok(output)
}

fn largest_run_memory_holds_together(
    shape: &Shape,
    strides: &Strides,
    left: &[usize],
) -> Vec<usize> {
    let mut memory_order: Vec<usize> = (0..shape.num_dims()).collect();
    memory_order.sort_by(|a, b| strides[*b].cmp(&strides[*a]).then(a.cmp(b)));

    let elements = |run: &[usize]| run.iter().map(|dim| shape[*dim]).product::<usize>();
    let mut largest: Vec<usize> = Vec::new();
    let mut run: Vec<usize> = Vec::new();

    for dim in memory_order {
        if shape[dim] == 1 {
            continue;
        }
        if !left.contains(&dim) {
            run.clear();
            continue;
        }
        if let Some(&outside) = run.last()
            && strides[outside] != strides[dim] * shape[dim]
        {
            run.clear();
        }
        run.push(dim);

        if elements(&run) > elements(&largest) {
            largest.clone_from(&run);
        }
    }

    largest
}

fn fold_leading_dims(tensor: &mut CubeTensor, count: usize) {
    let shape = tensor.meta.shape();
    let strides = tensor.meta.strides();

    let mut folded_shape: Vec<usize> = vec![shape[..count].iter().product()];
    folded_shape.extend_from_slice(&shape[count..]);

    let mut folded_strides: Vec<usize> = vec![strides[count - 1]];
    folded_strides.extend_from_slice(&strides[count..]);

    *tensor.meta = Metadata::new(Shape::from(folded_shape), Strides::new(&folded_strides));
}

/// Reduce with a logical instruction (`Any` / `All`) and return a boolean tensor.
pub fn reduce_logical(
    tensor: CubeTensor,
    dim: Option<usize>,
    config: ReduceOperation,
    out_dtype: BoolDType,
) -> CubeTensor {
    debug_assert!(
        matches!(config, ReduceOperation::Any | ReduceOperation::All),
        "reduce_logical only supports Any / All, got {config:?}"
    );
    let out_bool = DType::Bool(out_dtype);
    let backing = elem_type_to_dtype(dtype_to_elem_type(out_bool));

    let mut out = match dim {
        Some(d) => reduce_dim(tensor, Some(backing), d, Default::default(), config),
        None => reduce(tensor, Some(backing), Default::default(), config),
    }
    .expect("Any/All reduce on a valid axis cannot fail");

    out.dtype = out_bool;
    out
}

fn argsort(shape: &[usize]) -> Vec<usize> {
    let mut indices = (0..shape.len()).collect::<Vec<_>>();
    indices.sort_by_key(|&i| &shape[i]);
    indices
}

fn check_indexed_axis_len(axis_len: usize) {
    assert!(
        u32::try_from(axis_len).is_ok(),
        "CubeK indexed reductions support axis lengths up to {}, got {axis_len}",
        u32::MAX
    );
}

/// Reduce `input` along `dim` using `config` and `strategy`.
pub fn reduce_dim(
    input: CubeTensor,
    output_dtype: Option<DType>,
    dim: usize,
    strategy: KernelReduceStrategy,
    config: ReduceOperation,
) -> Result<CubeTensor, ReduceError> {
    let input = crate::kernel::untile(input);
    let out_dtype = output_dtype.unwrap_or(input.dtype);
    let output = init_reduce_output_dtype(&input, dim, out_dtype, 1).ok_or(
        ReduceError::InvalidAxis {
            axis: dim,
            rank: input.meta.num_dims(),
        },
    )?;

    let axis_length = input.meta.shape[dim];
    if axis_length == 0 {
        return reduce_empty_axis(output, axis_length, config);
    }
    if output.meta.num_elements() == 0 {
        return Ok(output);
    }

    if config.carries_indices() {
        check_indexed_axis_len(axis_length);
    }

    let client = input.client.clone();
    let device = input.device.clone();
    launch_reduce(
        strategy,
        &device,
        &client,
        input,
        output.clone(),
        dim,
        config.to_cubek(),
    )?;
    Ok(output)
}

/// Reduce `input` along `dim`, returning `(values, indices)`.
pub fn reduce_dim_with_indices(
    input: CubeTensor,
    indices_dtype: DType,
    dim: usize,
    strategy: KernelReduceStrategy,
    config: ReduceOperation,
) -> Result<(CubeTensor, CubeTensor), ReduceError> {
    let (val_op, arg_op) = match config {
        ReduceOperation::Max | ReduceOperation::ArgMax => {
            (ReduceOperation::Max, ReduceOperation::ArgMax)
        }
        ReduceOperation::Min | ReduceOperation::ArgMin => {
            (ReduceOperation::Min, ReduceOperation::ArgMin)
        }
        ReduceOperation::Sum => return Err(ReduceError::IndicesUnsupported { operation: "Sum" }),
        ReduceOperation::Prod => return Err(ReduceError::IndicesUnsupported { operation: "Prod" }),
        ReduceOperation::Mean => return Err(ReduceError::IndicesUnsupported { operation: "Mean" }),
        ReduceOperation::MaxAbs => {
            return Err(ReduceError::IndicesUnsupported {
                operation: "MaxAbs",
            });
        }
        ReduceOperation::Any => return Err(ReduceError::IndicesUnsupported { operation: "Any" }),
        ReduceOperation::All => return Err(ReduceError::IndicesUnsupported { operation: "All" }),
    };

    if dim >= input.meta.num_dims() {
        return Err(ReduceError::InvalidAxis {
            axis: dim,
            rank: input.meta.num_dims(),
        });
    }
    if input.meta.shape[dim] == 0 {
        return Err(ReduceError::ReduceAxisTooSmall {
            axis_length: 0,
            k: 1,
        });
    }

    let values = reduce_dim(input.clone(), None, dim, strategy.clone(), val_op)?;
    let indices = reduce_dim(input, Some(indices_dtype), dim, strategy, arg_op)?;
    Ok((values, indices))
}

/// Creates an empty contiguous output tensor with `dim` set to `accumulator_len`.
pub fn init_reduce_output_dtype(
    input: &CubeTensor,
    dim: usize,
    dtype: DType,
    accumulator_len: usize,
) -> Option<CubeTensor> {
    (dim < input.meta.num_dims()).then(|| {
        let mut shape_out = input.shape();
        shape_out[dim] = accumulator_len;
        empty_device_contiguous_dtype(input.client.clone(), input.device.clone(), shape_out, dtype)
    })
}

/// How a reduction picks its kernel.
#[derive(Clone, Debug)]
pub enum KernelReduceStrategy {
    /// Heuristic selection over `cubek::reduce::Reduce`.
    Unspecified,
    /// Autotune-guided selection over `cubek::reduce::Reduce`.
    #[cfg(feature = "autotune")]
    Autotune,
}

fn launch_reduce(
    _strategy: KernelReduceStrategy,
    _device: &CubeDevice,
    client: &cubecl::client::Client,
    input: CubeTensor,
    output: CubeTensor,
    dim: usize,
    op: ReduceOp,
) -> Result<(), ReduceError> {
    Reduce::new(Strategy::Heuristic)
        .execute(client, input.plain(), output.plain(), dim, op)
        .map_err(ReduceError::from)
}

impl Default for KernelReduceStrategy {
    fn default() -> Self {
        #[cfg(feature = "autotune")]
        return Self::Autotune;

        #[cfg(not(feature = "autotune"))]
        return Self::Unspecified;
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::check_indexed_axis_len;

    #[test]
    #[should_panic(
        expected = "CubeK indexed reductions support axis lengths up to 4294967295, got 4294967296"
    )]
    fn indexed_axis_length_must_fit_u32() {
        check_indexed_axis_len(u32::MAX as usize);
        check_indexed_axis_len(u32::MAX as usize + 1);
    }
}
