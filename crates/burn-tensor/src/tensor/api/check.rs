use crate::bridge::{BasicOps, Ordered};
use crate::ops::{AttentionModuleOptions, CausalAlignment, Interpolate3dOptions, InterpolateMode};
use crate::{Bool, DType, Device, Int, Shape, Slice, Tensor};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use burn_std::{IntDType, IntRange};

/// The struct should always be used with the [check](crate::check) macro.
///
/// This is a simple pub(crate) data structure that efficiently checks tensor operations and
/// formats clear error messages. It's crucial that the checks are really fast, but it doesn't matter
/// when a failed check is discovered since the program will panic.
///
/// # Notes
///
/// Failing tensor checks will always result in a panic.
/// As mentioned in [The Rust Programming Language book](https://doc.rust-lang.org/book/ch09-03-to-panic-or-not-to-panic.html),
/// when there is no way to recover, panic should be used instead of a result.
///
/// Most users will unwrap the results anyway, which will worsen the clarity of the code. Almost
/// all checks highlight programming errors, which means invalid programs that should be fixed.
/// Checks are not the ideal way to help users write correct programs, but they are still better
/// than backend errors. Other forms of compile-time validation could be developed, such as named
/// tensors, but we have to carefully evaluate the ease of use of the Tensor API. Adding overly
/// complex type validation checks might drastically worsen the API and result in harder-to-maintain
/// programs.
///
/// # Design
///
/// Maybe the Backend API should return a result for each operation, which would allow handling
/// all checks, even the ones that can't be efficiently checked before performing an operation,
/// such as the `index_select` operation. The downside of that approach is that all backend
/// implementation might re-implement the same checks, which may result in unnecessary code
/// duplication. Maybe a combination of both strategies could help to cover all use cases.
pub(crate) enum TensorCheck {
    Ok,
    Failed(FailedTensorCheck),
}

// Match BridgeTensor::into_float without materializing a quantized tensor.
fn dequantized_dtype<const D: usize, K: BasicOps>(tensor: &Tensor<D, K>) -> DType {
    match tensor.dtype() {
        DType::QFloat(_) => tensor.primitive.device_settings().float_dtype.into(),
        dtype => dtype,
    }
}

impl TensorCheck {
    pub(crate) fn interpolate3d(input_size: [usize; 3], options: &Interpolate3dOptions) -> Self {
        let mut check = match options.mode {
            InterpolateMode::Nearest
            | InterpolateMode::NearestExact
            | InterpolateMode::Bilinear { .. } => Self::Ok,
            InterpolateMode::Bicubic { .. } | InterpolateMode::Lanczos3 { .. } => Self::Ok
                .register(
                    "interpolate3d",
                    TensorError::new(format!(
                        "Unsupported 3D interpolation mode {:?}.",
                        options.mode
                    ))
                    .details("Expected Nearest, NearestExact or Bilinear."),
                ),
        };
        if input_size.contains(&0) {
            check = check.register(
                "interpolate3d",
                TensorError::new("Input spatial dimensions must be positive.")
                    .details(format!("Input size: {input_size:?}.")),
            );
        }
        match (options.output_size, options.scale_factor) {
            (Some(size), None) => {
                if size.contains(&0) {
                    check = check.register(
                        "interpolate3d",
                        TensorError::new("Output spatial dimensions must be positive.")
                            .details(format!("Output size: {size:?}.")),
                    );
                }
            }
            (None, Some(scale)) => {
                // Unlike usize::MAX, the exclusive bound is exact in f64 on both 32- and 64-bit targets.
                const USIZE_LIMIT: f64 = (1u128 << usize::BITS) as f64;
                for i in 0..3 {
                    let size = input_size[i] as f64 * f64::from(scale[i]);
                    if !scale[i].is_finite() || scale[i] <= 0.0 {
                        check = check.register(
                            "interpolate3d",
                            TensorError::new("Scale factors must be finite and strictly positive.")
                                .details(format!(
                                    "Scale factor at spatial dimension {i}: {}.",
                                    scale[i]
                                )),
                        );
                    } else if !(1.0..USIZE_LIMIT).contains(&size) {
                        check = check.register(
                            "interpolate3d",
                            TensorError::new(
                                "Scaled spatial dimensions must be positive and fit in usize.",
                            )
                            .details(format!(
                                "Input size: {input_size:?}, scale factors: {scale:?}."
                            )),
                        );
                    }
                }
            }
            _ => {
                check = check.register(
                    "interpolate3d",
                    TensorError::new("Exactly one of output_size or scale_factor must be set."),
                );
            }
        }
        check
    }

    pub(crate) fn interpolate3d_shapes(input: [usize; 5], output: [usize; 5]) -> Self {
        let intermediate = [input[0], input[1], input[2], output[3], output[4]];
        for shape in [intermediate, output] {
            if shape
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .is_none()
            {
                return Self::Ok.register(
                    "interpolate3d",
                    TensorError::new("Intermediate and output element counts must fit in usize.")
                        .details(format!("Input shape: {input:?}, output shape: {output:?}.")),
                );
            }
        }
        Self::Ok
    }

    /// Checks device, dtype, and shape compatibility for element-wise binary operations.
    ///
    /// Quantized operands are checked against the dtype produced by `into_float`.
    pub(crate) fn binary_ops_ew<const D: usize, K: BasicOps>(
        ops: &str,
        lhs: &Tensor<D, K>,
        rhs: &Tensor<D, K>,
    ) -> Self {
        Self::Ok
            .binary_ops_device(ops, &lhs.device(), &rhs.device())
            .binary_ops_float_dtype(ops, lhs, rhs)
            .binary_ops_ew_shape(ops, &lhs.shape(), &rhs.shape())
    }

    /// Checks device, dtype, and shape compatibility for element-wise binary operations
    /// that dequantize a quantized operand directly to the other operand's float dtype.
    pub(crate) fn binary_ops_ew_quantized<const D: usize, K: BasicOps>(
        ops: &str,
        lhs: &Tensor<D, K>,
        rhs: &Tensor<D, K>,
    ) -> Self {
        Self::Ok
            .binary_ops_device(ops, &lhs.device(), &rhs.device())
            .binary_ops_dtype_unless_quantized(ops, lhs.dtype(), rhs.dtype())
            .binary_ops_ew_shape(ops, &lhs.shape(), &rhs.shape())
    }

    pub(crate) fn into_scalar(shape: &Shape) -> Self {
        let mut check = Self::Ok;

        if shape.num_elements() != 1 {
            check = check.register(
                "Into Scalar",
                TensorError::new("Only tensors with 1 element can be converted into scalar.")
                    .details(format!(
                        "Current tensor has {} elements",
                        shape.num_elements()
                    )),
            );
        }

        check
    }

    #[cfg(feature = "autodiff")]
    pub(crate) fn scalar_output(shape: &Shape) -> Self {
        let mut check = Self::Ok;

        if shape.num_elements() != 1 {
            check = check.register(
                "Autodiff",
                TensorError::new(
                    "Derivative transforms require a scalar output (one element). Reduce the \
                     function output explicitly, for example with `.sum()`.",
                )
                .details(format!(
                    "The function returned shape {shape:?} with {} elements.",
                    shape.num_elements()
                )),
            );
        }

        check
    }

    pub(crate) fn creation_ops(expected_rank: Option<usize>, ops: &str, dims: &[usize]) -> Self {
        let rank = expected_rank.unwrap_or(dims.len());
        let mut check = Self::Ok;

        if rank == 0 {
            check = check.register(
                ops,
                TensorError::new("Tried to create a 0-dim tensor, which is invalid.").details(
                    format!("Tensor rank: '{rank}', given dimensions: '{dims:?}'."),
                ),
            );
        }

        if dims.len() != rank {
            check = check.register(
                ops,
                TensorError::new("Given dimensions differ from the tensor rank.").details(format!(
                    "Tensor rank: '{rank}', given dimensions: '{dims:?}'."
                )),
            );
        }

        check
    }

    pub(crate) fn narrow(shape: &[usize], dim: usize, start: usize, length: usize) -> Self {
        let mut check = Self::Ok;

        if length == 0 {
            check = check.register(
                "Narrow",
                TensorError::new(format!(
                    "Can't narrow at dimension {dim}, length must be greater than 0",
                )),
            );
        }

        if start >= shape[dim] {
            check = check.register(
                "Narrow",
                TensorError::new(format!(
                    "Can't narrow at dimension {dim}, start exceeds the size of the tensor along \
                     this dimension (Size={})",
                    shape[dim]
                )),
            );
        }

        if length > shape[dim].saturating_sub(start) {
            check = check.register(
                "Narrow",
                TensorError::new(format!(
                    "Can't narrow at dimension {dim}, start + length exceeds the size of the tensor \
                     along this dimension (Size={})",
                    shape[dim]
                )),
            );
        }

        check
    }

    pub(crate) fn movedim_args_vec(rank: usize, dims: &[usize]) -> Self {
        let mut check = Self::Ok;

        // Check out of bounds
        if dims.iter().any(|&x| x >= rank) {
            check = check.register(
                "Movedim",
                TensorError::new("The given dimensions are out of bounds.").details(format!(
                    "Current tensor has {rank} dimensions, but the given dimensions are {dims:?}.",
                )),
            );
        }

        // Check there are no duplicates
        for (i, &dim_i) in dims.iter().enumerate() {
            for &dim_j in dims.iter().skip(i + 1) {
                if dim_i == dim_j {
                    check = check.register(
                        "Movedim",
                        TensorError::new("The given dimensions contain duplicates.").details(
                            format!(
                            "The dimension {dim_i} is duplicated in the given dimensions {dims:?}.",
                        ),
                        ),
                    );
                }
            }
        }

        check
    }

    pub(crate) fn movedim_args_length(source_dims: &[usize], destination_dims: &[usize]) -> Self {
        let mut check = Self::Ok;

        if source_dims.len() != destination_dims.len() {
            check = check.register(
                "Movedim",
                TensorError::new(
                    "The number of dimensions in source and destination must be equal.",
                )
                .details(format!(
                    "Source dimensions: {source_dims:?}, Destination dimensions: {destination_dims:?}.",
                )),
            )
        }

        check
    }

    pub(crate) fn flatten(
        input_rank: usize,
        output_rank: usize,
        start_dim: usize,
        end_dim: usize,
    ) -> Self {
        if start_dim > end_dim {
            return Self::Ok.register(
                "Flatten",
                TensorError::new(format!(
                    "The start dim ({start_dim}) must be smaller than or equal to the end dim ({end_dim})"
                )),
            );
        }
        if end_dim >= input_rank {
            return Self::Ok.register(
                "Flatten",
                TensorError::new(format!(
                    "The end dim ({end_dim}) must be smaller than the tensor dim ({input_rank})"
                )),
            );
        }
        let expected = input_rank - (end_dim - start_dim);
        if output_rank != expected {
            return Self::Ok.register(
                "Flatten",
                TensorError::new(format!(
                    "Flattening axes {start_dim}..={end_dim} of a rank-{input_rank} tensor requires output rank {expected}, got {output_rank}."
                )),
            );
        }
        Self::Ok
    }

    pub(crate) fn tri(rank: usize) -> Self {
        let mut check = Self::Ok;

        if rank < 2 {
            check = check.register(
                "Tri",
                TensorError::new(format!(
                    "The input tensor must have at least 2 dimensions, got {rank}"
                )),
            );
        }

        check
    }

    pub(crate) fn reshape_args(source: &Shape, args: &[isize]) -> Self {
        let mut check = Self::Ok;
        if args.iter().any(|&dim| dim < -1) {
            check = check.register(
                "Reshape",
                TensorError::new(
                    "The given shape cannot contain negative dimensions (other than -1).",
                )
                .details(format!(
                    "Current shape: {source}, target dimensions: {args:?}."
                )),
            );
        }
        if args.iter().filter(|&&dim| dim == -1).count() > 1 {
            check = check.register(
                "Reshape",
                TensorError::new("Repeated -1 in reshape.").details(format!(
                    "Current shape: {source}, target dimensions: {args:?}."
                )),
            );
        }
        check
    }

    pub(crate) fn reshape_infer(source: &Shape, args: &[isize], known_size: usize) -> Self {
        if known_size == 0 {
            return Self::Ok.register(
                "Reshape",
                TensorError::new("Cannot infer a dimension when another resolved dimension is zero.")
                    .details(format!("Current shape: {source}, target dimensions: {args:?}. Specify all dimensions explicitly.")),
            );
        }
        if !reshape_size(source).is_multiple_of(known_size) {
            return Self::Ok.register(
                "Reshape",
                TensorError::new("Cannot infer a valid target shape.").details(format!(
                    "Current shape: {source}, target dimensions: {args:?}."
                )),
            );
        }
        Self::Ok
    }

    pub(crate) fn reshape_placeholders(source: &Shape, args: &[isize]) -> Self {
        let mut check = Self::Ok;
        for (index, &dim) in args.iter().enumerate().skip(source.num_dims()) {
            if dim == 0 {
                check = check.register(
                    "Reshape",
                    TensorError::new(format!("Zero placeholder at dimension {index} has no corresponding input dimension to copy."))
                        .details(format!("Current shape: {source}, target dimensions: {args:?}. Pass a plain array for literal zero-length dimensions.")),
                );
            }
        }
        check
    }

    /// A runtime target must have positive rank. Explicit static targets retain their
    /// existing rank contract, including scalar results.
    pub(crate) fn reshape(expected_rank: Option<usize>, source: &Shape, target: &Shape) -> Self {
        let mut check = Self::Ok;
        if expected_rank.is_none() && target.is_empty() {
            check = check.register(
                "Reshape",
                TensorError::new("Cannot reshape to a 0-dim tensor.")
                    .details(format!("Current shape: {source}, target shape: {target}.")),
            );
        }

        if reshape_size(source) != reshape_size(target) {
            check = check.register(
                "Reshape",
                TensorError::new(format!(
                    "The given shape doesn't have the same number of elements as the current shape. Current shape: {source}, target shape: {target}."
                )),
            );
        }

        if let Some(rank) = expected_rank
            && target.num_dims() != rank
        {
            check = check.register(
                "Reshape",
                TensorError::new(format!(
                    "The given shape doesn't have the same number of dimensions as the target tensor. Target shape: {target}, expected rank: {rank}."
                )),
            );
        }

        check
    }

    pub(crate) fn squeeze(dim: usize, tensor_dims: &[usize]) -> Self {
        let mut check = Self::Ok;
        if dim >= tensor_dims.len() {
            return check.register(
                "Squeeze",
                TensorError::new(format!(
                    "Dimension index {dim} is out of bounds for tensor dimensions {tensor_dims:?}."
                )),
            );
        }
        if tensor_dims[dim] != 1 {
            check = check.register(
                "Squeeze",
                TensorError::new(format!(
                    "Can't squeeze dimension {dim} because its size is not 1 (shape {tensor_dims:?})"
                )),
            );
        }

        check
    }

    pub(crate) fn squeeze_dims_input(dim_indices: &[usize], current_dims: &[usize]) -> Self {
        let mut check = Self::Ok;
        if dim_indices.len() >= current_dims.len() {
            check = check.register(
                "Squeeze",
                TensorError::new("Attempted to squeeze too many dimensions!").details(format!(
                    "Got {} dims, tensor has {}",
                    dim_indices.len(),
                    current_dims.len()
                )),
            );
        }

        check
    }

    pub(crate) fn squeeze_dims_len(expected_rank: Option<usize>, new_dims_len: usize) -> Self {
        let mut check = Self::Ok;
        if new_dims_len == 0 {
            // 0-dim tensor not supported
            check = check.register(
                "Squeeze",
                TensorError::new(
                    "Resulting dimensions cannot be zero. To remove specific singleton dimensions while preserving at least one, use `squeeze_dims` instead.".to_string()
                ),
            );
        }

        if let Some(expected) = expected_rank
            && new_dims_len != expected
        {
            check = check.register(
                "Squeeze",
                TensorError::new(format!(
                    "Resulting dimensions {new_dims_len} do not match the required D2 size {expected}.",
                )),
            );
        }

        check
    }

    pub(crate) fn unsqueeze(input_rank: usize, output_rank: usize) -> Self {
        let mut check = Self::Ok;
        if output_rank < input_rank {
            check = check.register(
                "Unsqueeze",
                TensorError::new(format!(
                    "Can't unsqueeze smaller tensor, got dim {output_rank}, expected >= {input_rank}",
                )),
            );
        }

        check
    }

    pub(crate) fn unsqueeze_dim(input_rank: usize, output_rank: usize, dim: usize) -> Self {
        let mut check = Self::Ok;
        if output_rank <= input_rank {
            check = check.register(
                "Unsqueeze",
                TensorError::new(format!(
                    "The unsqueezed rank must be greater than the input rank (D={input_rank}; D2={output_rank})",
                )),
            );
        }

        if dim > input_rank {
            check = check.register(
                "Unsqueeze",
                TensorError::new(format!(
                    "Can't unsqueeze at dimension {dim}, exceeds tensor dimensions (D={input_rank})",
                )),
            );
        }

        if dim >= output_rank {
            check = check.register(
                "Unsqueeze",
                TensorError::new(format!(
                    "Can't unsqueeze at dimension {dim}, exceeds output tensor dimensions (D2={output_rank})",
                )),
            );
        }

        check
    }

    pub(crate) fn unsqueeze_dims(rank: usize, dim: isize) -> Self {
        let mut check = Self::Ok;
        let output_rank = rank as isize;
        //contains is right exclusive, so this is to spec
        if !(-output_rank..output_rank).contains(&dim) {
            check = check.register(
                "Unsqueeze",
                TensorError::new(format!(
                    "unsqueeze arg {dim} is out of range for the output tensor of rank {output_rank}",
                )),
            );
        }
        check
    }

    /// Checks that an operation which doesn't support quantized inputs isn't given one.
    pub(crate) fn quantized_unsupported(ops: &str, dtype: DType) -> Self {
        let mut check = Self::Ok;

        if let DType::QFloat(scheme) = dtype {
            check = check.register(
                ops,
                TensorError::new("Quantized tensors are not supported by this operation.").details(
                    format!("Got dtype QFloat({scheme:?}). Dequantize the tensor first."),
                ),
            );
        }

        check
    }

    pub(crate) fn one_hot_tensor<const D: usize, K: Ordered>(
        index_tensor: &Tensor<D, K>,
        num_classes: usize,
        classes: &[Option<usize>],
    ) -> Self {
        let mut check = Self::Ok;
        if num_classes <= 1 {
            check = check.register(
                "One Hot",
                TensorError::new("Can't create a one hot tensor with less than 2 classes"),
            )
        } else if classes.iter().any(Option::is_none) {
            // `one_hot_fill` keeps an off_value row for out-of-range indices; `one_hot` rejects them
            check = check.register(
                "One Hot",
                TensorError::new(format!(
                    "Can't create a one hot tensor from ({index_tensor:?}) containing indexes outside [-{num_classes}, {num_classes})",
                )),
            );
        }
        check
    }

    pub(crate) fn one_hot_tensor_rank(input_rank: usize, output_rank: usize) -> Self {
        let mut check = Self::Ok;
        if input_rank + 1 != output_rank {
            check = check.register(
                "One Hot",
                TensorError::new(
                    "The one-hot tensor rank must correspond to the rank of the tensor + 1",
                )
                .details(format!("Expected D2={}, got {output_rank}", input_rank + 1)),
            );
        }
        check
    }

    pub(crate) fn permute(rank: usize, axes: &[usize]) -> Self {
        if axes.len() != rank {
            return Self::Ok.register(
                "Permute",
                TensorError::new("The permutation must contain one axis per dimension.")
                    .details(format!("Tensor rank {rank}, axes {axes:?}.")),
            );
        }
        Self::unique_axes("Permute", rank, axes)
    }

    pub(crate) fn flip(rank: usize, axes: &[usize]) -> Self {
        Self::unique_axes("Flip", rank, axes)
    }

    fn unique_axes(ops: &str, rank: usize, axes: &[usize]) -> Self {
        let mut seen = burn_std::shape::SmallVec::<[bool; 8]>::new();
        seen.resize(rank, false);
        for &axis in axes {
            if axis >= rank {
                return Self::Ok.register(
                    ops,
                    TensorError::new("The axes must be smaller than the tensor dimension.")
                        .details(format!("Axis {axis} is out of bounds for rank {rank}.")),
                );
            }
            if seen[axis] {
                return Self::Ok.register(
                    ops,
                    TensorError::new("The axes must be unique.")
                        .details(format!("The axes '{axes:?}' are not unique.")),
                );
            }
            seen[axis] = true;
        }
        Self::Ok
    }

    pub(crate) fn matmul<const D: usize, K>(lhs: &Tensor<D, K>, rhs: &Tensor<D, K>) -> Self
    where
        K: BasicOps,
    {
        let mut check = Self::Ok;

        check = check.binary_ops_device("Matmul", &lhs.device(), &rhs.device());

        let shape_lhs = lhs.shape();
        let shape_rhs = rhs.shape();
        let rank = shape_lhs.rank();
        if rank != shape_rhs.rank() {
            return check.rank_mismatch("Matmul", &shape_lhs, &shape_rhs);
        }
        if rank < 2 {
            return check.register(
                "Matmul",
                TensorError::new(format!(
                    "Matmul requires tensors with at least 2 dimensions, but got {rank} dimension(s)."
                )),
            );
        }

        let dim_lhs = shape_lhs[rank - 1];
        let dim_rhs = shape_rhs[rank - 2];

        if dim_lhs != dim_rhs {
            check = check.register(
                "Matmul",
                TensorError::new(format!(
                    "The inner dimension of matmul should be the same, but got {dim_lhs} and \
                     {dim_rhs}."
                ))
                .details(format!(
                    "Lhs shape {:?}, rhs shape {:?}.",
                    shape_lhs, shape_rhs
                )),
            );
        }

        // Check batch dimension broadcast compatibility. The last two dimensions
        // are the matrix dimensions (validated above), the remaining leading
        // dimensions are the batch dimensions and must be broadcast-compatible.
        for i in 0..rank - 2 {
            let l = shape_lhs[i];
            let r = shape_rhs[i];
            if l != r && l != 1 && r != 1 {
                check = check.register(
                    "Matmul",
                    TensorError::new(format!(
                        "Tensors are not broadcastable along batch dimension {i}: {l} and {r}."
                    ))
                    .details(format!(
                        "Lhs shape {:?}, rhs shape {:?}.",
                        shape_lhs, shape_rhs
                    )),
                );
            }
        }

        check
    }

    pub(crate) fn cross<const D: usize, K>(
        lhs: &Tensor<D, K>,
        rhs: &Tensor<D, K>,
        dim: usize,
    ) -> Self
    where
        K: BasicOps,
    {
        let mut check = Self::Ok;

        check = check.binary_ops_device("Cross", &lhs.device(), &rhs.device());

        let shape_lhs = lhs.shape();
        let shape_rhs = rhs.shape();

        if shape_lhs.rank() != shape_rhs.rank() {
            return check.rank_mismatch("Cross", &shape_lhs, &shape_rhs);
        }
        let dim_size_lhs = shape_lhs[dim];
        let dim_size_rhs = shape_rhs[dim];

        if dim_size_lhs != 3 || dim_size_rhs != 3 {
            check = check.register(
                "Cross",
                TensorError::new(format!(
                    "Cross product requires dimension {dim} to have size 3, but got {dim_size_lhs} and {dim_size_rhs}."
                )),
            );
        }

        // Check broadcastability of other dimensions
        for i in 0..shape_lhs.rank() {
            if i != dim {
                let l = shape_lhs[i];
                let r = shape_rhs[i];
                if l != r && l != 1 && r != 1 {
                    check = check.register(
                        "Cross",
                        TensorError::new(format!(
                            "Tensors are not broadcastable along dimension {i}: {l} and {r}."
                        )),
                    );
                }
            }
        }

        check
    }

    pub(crate) fn stack<const D: usize, K: BasicOps>(
        tensors: &[Tensor<D, K>],
        dim: usize,
        output_rank: usize,
    ) -> Self {
        let mut check = Self::Ok;

        let Some((first, rest)) = tensors.split_first() else {
            return check.register(
                "Stack",
                TensorError::new("Can't stack an empty list of tensors."),
            );
        };
        let shape_reference = first.shape();
        if shape_reference.rank() == output_rank {
            check = check.register(
                "Stack",
                TensorError::new(format!(
                    "Can't stack tensors on existing dimension {dim}, the input and output ranks are the same (D={output_rank}; D2={output_rank}).\
                    If you want to concatenate the tensors along the specified dimension ({dim}), use `Tensor::cat` instead.",
                )),
            );
        }

        for tensor in rest {
            let shape = tensor.shape();

            if shape_reference != shape {
                return check.register(
                    "Stack",
                    TensorError::new("Can't stack tensors with different shapes").details(format!(
                        "Provided dimension ({dim}), tensors shapes: {:?}",
                        tensors.iter().map(Tensor::shape).collect::<Vec<_>>()
                    )),
                );
            }
        }

        check
    }

    pub(crate) fn cat<const D: usize, K: BasicOps>(tensors: &[Tensor<D, K>], dim: usize) -> Self {
        let check = Self::Ok;

        let Some((first, rest)) = tensors.split_first() else {
            return check.register(
                "Cat",
                TensorError::new("Can't concatenate an empty list of tensors."),
            );
        };

        let reference = first.shape();
        for tensor in rest {
            let shape = tensor.shape();
            if shape.rank() != reference.rank() {
                return check.rank_mismatch("Cat", &reference, &shape);
            }
            if (0..reference.rank()).any(|i| i != dim && reference[i] != shape[i]) {
                return check.register(
                    "Cat",
                    TensorError::new(
                        "Can't concatenate tensors with different shapes, except for the provided \
                         dimension",
                    )
                    .details(format!(
                        "Provided dimension ({dim}), tensors shapes: {:?}",
                        tensors.iter().map(Tensor::shape).collect::<Vec<_>>()
                    )),
                );
            }
        }

        check
    }

    pub(crate) fn collective<const D: usize, K: BasicOps>(
        ops: &str,
        tensors: &[Tensor<D, K>],
    ) -> Self {
        let Some(first) = tensors.first() else {
            return Self::Ok.register(
                ops,
                TensorError::new("Can't run a collective over an empty list of tensors."),
            );
        };

        let shape = first.shape();
        let dtype = first.dtype();

        for (member, tensor) in tensors.iter().enumerate() {
            let quantized = Self::quantized_unsupported(ops, tensor.dtype());
            if matches!(quantized, Self::Failed(_)) {
                return quantized;
            }

            if tensor.shape() != shape || tensor.dtype() != dtype {
                return Self::Ok.register(
                    ops,
                    TensorError::new(
                        "Can't run a collective over members of different shapes or dtypes.",
                    )
                    .details(format!(
                        "Member {member} holds {:?} of {:?}, member 0 holds {:?} of {:?}.",
                        tensor.shape(),
                        tensor.dtype(),
                        shape,
                        dtype,
                    )),
                );
            }
        }

        Self::Ok
    }

    pub(crate) fn collective_chunks<const D: usize, K: BasicOps>(
        ops: &str,
        tensors: &[Tensor<D, K>],
        dim: usize,
    ) -> Self {
        let check = Self::Ok;
        // An empty list is `collective`'s to report.
        let Some(first) = tensors.first() else {
            return check;
        };

        let members = tensors.len();
        let len = first.shape()[dim];

        if len < members {
            return check.register(
                ops,
                TensorError::new(
                    "Can't give every member a chunk of a dimension shorter than the group.",
                )
                .details(format!(
                    "Dimension {dim} holds {len} elements over {members} members."
                )),
            );
        }

        check
    }

    pub(crate) fn collective_devices(ops: &str, devices: &[Device]) -> Self {
        let check = Self::Ok;

        if devices.is_empty() {
            return check.register(
                ops,
                TensorError::new("Can't broadcast to an empty list of devices."),
            );
        }

        check
    }

    fn slice_rank(ops: &str, shape: &Shape, slices: &[Slice]) -> Self {
        if slices.len() > shape.rank() {
            return Self::Ok.register(
                ops,
                TensorError::new(
                    "The provided slices array has a higher number of dimensions than the current tensor.",
                )
                .details(format!("Tensor shape {shape:?}, slices array length {}.", slices.len())),
            );
        }
        Self::Ok
    }

    pub(crate) fn slice(shape: &Shape, slices: &[Slice]) -> Self {
        let mut check = Self::slice_rank("Slice", shape, slices);
        for (i, slice) in slices.iter().enumerate().take(shape.rank()) {
            let d_tensor = shape[i];

            // Check the raw end value before conversion
            if let Some(end) = slice.end
                && end > 0
                && end as usize > d_tensor
            {
                check = check.register(
                        "Slice",
                        TensorError::new(
                            "The provided slice has a range that exceeds the current tensor \
                             size.",
                        )
                        .details(format!(
                            "The slice end index {} exceeds the size of the tensor ({}) at dimension {}. \
                             Tensor shape {:?}.",
                            end, d_tensor, i, shape,
                        )),
                    );
            }

            // Empty slices (start >= end) are allowed and produce a tensor with size 0
            // in that dimension. This matches PyTorch behavior and is required for ONNX
            // compatibility where dynamic slice ranges may become empty at runtime.

            if slice.step() == 0 {
                check = check.register(
                    "Slice",
                    TensorError::new("The provided slice has a step of 0.").details(format!(
                        "The slice at dimension '{i}' has a step of 0. Step must be non-zero.",
                    )),
                );
            }
        }

        check
    }

    pub(crate) fn slice_assign(
        shape: &Shape,
        shape_value: &Shape,
        slices: &[crate::Slice],
    ) -> Self {
        let mut check = Self::slice_rank("Slice Assign", shape, slices);
        if shape.rank() != shape_value.rank() {
            return check.rank_mismatch("Slice Assign", shape, shape_value);
        }

        for (i, slice) in slices.iter().enumerate().take(shape.rank()) {
            let d_tensor = shape[i];
            let d_tensor_value = shape_value[i];
            let range = slice.to_range(d_tensor);

            if range.end > d_tensor {
                check = check.register(
                    "Range Assign",
                    TensorError::new(
                        "The provided slice has a range that exceeds the current tensor \
                         size.",
                    )
                    .details(format!(
                        "The range ({}..{}) exceeds the size of the tensor ({}) at dimension {}. \
                         Current tensor shape {:?}, value tensor shape {:?}.",
                        range.start, range.end, d_tensor, i, shape, shape_value,
                    )),
                );
            }

            // Calculate the number of elements selected with the given step
            let num_elements = slice.output_size(d_tensor);

            if num_elements != d_tensor_value {
                check = check.register(
                    "Slice Assign",
                    TensorError::new(
                        "The value tensor must match the amount of elements selected with the \
                         slices array",
                    )
                    .details(format!(
                        "The slice with range ({}..{}) and step {} selects {} elements but the value \
                         tensor has {} elements at dimension {}. Current tensor shape {:?}, value tensor \
                         shape {:?}.",
                        range.start,
                        range.end,
                        slice.step,
                        num_elements,
                        d_tensor_value,
                        i,
                        shape,
                        shape_value,
                    )),
                );
            }

            // Note: Empty slices (start >= end with positive step) are handled at the API level
            // by returning the original tensor unchanged, so we don't check for them here.
        }

        check
    }

    pub(crate) fn gather(dim: usize, shape: &Shape, shape_indices: &Shape) -> Self {
        Self::check_gather_scatter_indices(Self::Ok, "Gather", dim, shape, shape_indices)
    }

    pub(crate) fn scatter(
        dim: usize,
        shape: &Shape,
        shape_indices: &Shape,
        shape_value: &Shape,
    ) -> Self {
        let ops = "Scatter";
        let mut check =
            Self::check_gather_scatter_indices(Self::Ok, ops, dim, shape, shape_indices);

        if shape_indices != shape_value {
            check = check.register(
                ops,
                TensorError::new(
                    "Indices tensor shape should be the same as the value tensor shape."
                        .to_string(),
                )
                .details(format!(
                    "The shape differs: {:?} != {:?}",
                    shape_indices, shape_value
                )),
            );
        }

        check
    }

    // Both operations index K leading data axes and keep all index batch axes.
    fn nd_index_depth(ops: &str, data_rank: usize, indices: &Shape) -> Result<usize, Self> {
        let Some(&depth) = indices.last() else {
            return Err(
                Self::Ok.register(ops, TensorError::new("Indices tensor must have rank >= 1"))
            );
        };
        if indices.num_elements() == 0 {
            return Err(
                Self::Ok.register(ops, TensorError::new("Indices tensor must not be empty"))
            );
        }
        if depth > data_rank {
            return Err(Self::Ok.register(
                ops,
                TensorError::new(format!(
                    "Last dimension of indices (K={depth}) must be <= data rank (D={data_rank})"
                )),
            ));
        }
        Ok(depth)
    }

    pub(crate) fn scatter_nd(data: &Shape, indices: &Shape, values: &Shape) -> Self {
        let ops = "ScatterNd";
        let depth = match Self::nd_index_depth(ops, data.rank(), indices) {
            Ok(depth) => depth,
            Err(check) => return check,
        };
        let batch_rank = indices.rank() - 1;
        let expected = batch_rank + data.rank() - depth;
        if values.rank() != expected {
            return Self::Ok.register(
                ops,
                TensorError::new(format!(
                    "Values rank DV={} does not match expected M-1+D-K = {expected}",
                    values.rank()
                )),
            );
        }

        let mut check = Self::Ok;
        for i in 0..batch_rank {
            if values[i] != indices[i] {
                check = check.register(
                    ops,
                    TensorError::new(format!(
                        "Batch dimension {i} mismatch: values={} vs indices={}",
                        values[i], indices[i]
                    )),
                );
            }
        }
        for i in 0..(data.rank() - depth) {
            let val_idx = batch_rank + i;
            let data_idx = depth + i;
            if values[val_idx] != data[data_idx] {
                check = check.register(
                    ops,
                    TensorError::new(format!(
                        "Slice dimension mismatch at values[{val_idx}]={} vs data[{data_idx}]={}",
                        values[val_idx], data[data_idx]
                    )),
                );
            }
        }
        check
    }

    pub(crate) fn gather_nd(data_rank: usize, indices: &Shape, output_rank: usize) -> Self {
        let ops = "GatherNd";
        let depth = match Self::nd_index_depth(ops, data_rank, indices) {
            Ok(depth) => depth,
            Err(check) => return check,
        };
        let expected = indices.rank() - 1 + data_rank - depth;
        if output_rank != expected {
            return Self::Ok.register(
                ops,
                TensorError::new(format!(
                    "Output rank DV={output_rank} does not match expected M-1+D-K = {expected}"
                )),
            );
        }
        Self::Ok
    }

    pub(crate) fn mask_where(input: &Shape, mask: &Shape, replacement: &Shape) -> Self {
        let mut check = Self::Ok;
        if input.rank() != mask.rank() {
            return check.rank_mismatch("Mask Where", input, mask);
        }
        if input.rank() != replacement.rank() {
            return check.rank_mismatch("Mask Where", input, replacement);
        }
        for dim in 0..input.num_dims() {
            let (input, mask, replacement) = (input[dim], mask[dim], replacement[dim]);
            let mut sizes = [input, mask, replacement].into_iter().filter(|&n| n != 1);
            if let Some(first) = sizes.next()
                && sizes.any(|size| size != first)
            {
                check = check.register(
                    "Mask Where",
                    TensorError::new(format!(
                        "Incompatible sizes at dimension {dim} (input={input}, mask={mask}, replacement={replacement})."
                    )),
                );
            }
        }
        check
    }

    pub(crate) fn mask_shape(ops: &str, shape: &Shape, shape_mask: &Shape) -> Self {
        if shape != shape_mask {
            return Self::Ok.register(
                ops,
                TensorError::new("The mask must have the same shape as the tensor.").details(
                    format!("Tensor shape {shape:?}, mask shape {shape_mask:?}."),
                ),
            );
        }
        Self::Ok
    }

    pub(crate) fn mask_scatter<const D: usize, K: BasicOps>(
        tensor: &Tensor<D, K>,
        mask: &Tensor<D, Bool>,
        source: &Tensor<1, K>,
    ) -> Self {
        let op = "Mask Scatter";
        let device = tensor.device();
        Self::mask_shape(op, &tensor.shape(), &mask.shape())
            .binary_ops_device(op, &device, &mask.device())
            .binary_ops_device(op, &device, &source.device())
            .binary_ops_float_dtype(op, tensor, source)
    }

    pub(crate) fn mask_scatter_source(len: usize, count: usize) -> Self {
        if len != count {
            return Self::Ok.register(
                "Mask Scatter",
                TensorError::new(format!(
                    "Source length ({len}) must equal the number of true mask entries ({count})."
                )),
            );
        }
        Self::Ok
    }

    pub(crate) fn take(input_rank: usize, indices_rank: usize, output_rank: usize) -> Self {
        let mut check = Self::Ok;

        // Calculate expected output dimensions
        // DO = D - 1 + DI (remove 1 dim, add DI dims)
        let expected_do = input_rank + indices_rank - 1;
        if output_rank != expected_do {
            check = check.register(
                "Take",
                TensorError::new("Output dimension mismatch").details(format!(
                    "Expected output dimension {} (D={} + DI={} - 1) but got DO={}",
                    expected_do, input_rank, indices_rank, output_rank
                )),
            );
        }

        check
    }

    pub(crate) fn select_assign(
        input_rank: usize,
        dim: usize,
        shape_indices: &Shape,
        shape_value: &Shape,
    ) -> Self {
        let mut check = Self::Ok;
        if shape_value.rank() != input_rank {
            return check.register(
                "Select Assign",
                TensorError::new(format!(
                    "Expected values of rank {input_rank}, got shape {shape_value}."
                )),
            );
        }

        if shape_value[dim] != shape_indices[0] {
            check = check.register(
                "Select Assign",
                TensorError::new(
                    format!(
                        "Number of indices ({}) should be equal to value tensor dimensions {:?} on axis (dim={dim})",
                        shape_indices[0],
                        shape_value
                    ),
                )
            );
        }

        check
    }

    fn check_gather_scatter_indices(
        mut check: Self,
        ops: &str,
        dim: usize,
        shape: &Shape,
        shape_indices: &Shape,
    ) -> Self {
        if shape.rank() != shape_indices.rank() {
            return check.rank_mismatch(ops, shape, shape_indices);
        }
        for i in 0..shape.rank() {
            if i == dim {
                continue;
            }

            let tensor_dim_i = shape[i];
            let indices_dim_i = shape_indices[i];

            if indices_dim_i > tensor_dim_i {
                check = check.register(
                    ops,
                    TensorError::new(format!(
                        "The index tensor must not be larger than the tensor on dimensions other \
                         than the indexed one (dim={dim})."
                    ))
                    .details(format!(
                        "At dimension {i}, the index tensor has size {indices_dim_i} and the \
                         tensor has size {tensor_dim_i}."
                    )),
                );
            }
        }

        check
    }

    pub(crate) fn check_prelu_shape(shape_tensor: &Shape, shape_weight: &Shape) -> Self {
        let mut check = Self::Ok;
        if shape_weight[0] == 1 {
            check
        } else if shape_tensor.rank() >= 2 {
            let channels = shape_tensor[1];
            let num_weights = shape_weight[0];
            if channels != num_weights {
                check = check.register(
                    "PReLu",
                    TensorError::new(
                        "Number of channels in input tensor and  number of weights must be equal",
                    )
                    .details(format!(
                        "Got no. of channels: {channels}, no. of weights: {num_weights}",
                    )),
                );
                return check;
            }
            check
        } else {
            check = check.register(
                "PReLu",
                TensorError::new(
                    "Number of channels in input tensor and  number of weights must be equal",
                )
                .details(format!(
                    "Got no. of channels: 1, no. of weights: {}",
                    shape_weight[0]
                )),
            );
            check
        }
    }

    pub(crate) fn split(tensor_dims: &[usize], split_size: usize, dim: usize) -> Self {
        let mut check = Self::Ok;
        let op = "Split";

        let tensor_size = tensor_dims[dim];
        if split_size == 0 && tensor_size != 0 {
            check = check.register(
                op,
                TensorError::new("split_size must be greater than 0 unless the tensor size along the dimension is 0.")
                    .details(format!("split_size: '{split_size}', tensor size along dim '{dim}': '{tensor_size}'.")),
            );
        }

        check
    }

    pub(crate) fn split_with_sizes(
        tensor_dims: &[usize],
        split_sizes: &[usize],
        dim: usize,
    ) -> Self {
        let mut check = Self::Ok;
        let op = "Split With Sizes";

        // Validate split_sizes add up to size of dimension to split along
        let tensor_size = tensor_dims[dim];
        let total_split_size: usize = split_sizes.iter().sum();
        if total_split_size != tensor_size {
            check = check.register(
                op,
                TensorError::new("The sum of split_sizes must equal the tensor size along the specified dimension.")
                    .details(format!("Sum of split_sizes: '{total_split_size}', tensor size along dim '{dim}': '{tensor_size}'.")),
            );
        }

        check
    }

    /// The goal is to minimize the cost of checks when there are no error, but it's way less
    /// important when an error occurred, crafting a comprehensive error message is more important
    /// than optimizing string manipulation.
    fn register(self, ops: &str, error: TensorError) -> Self {
        let errors = match self {
            Self::Ok => vec![error],
            Self::Failed(mut failed) => {
                failed.errors.push(error);
                failed.errors
            }
        };

        Self::Failed(FailedTensorCheck {
            ops: ops.to_string(),
            errors,
        })
    }

    fn rank_mismatch(self, ops: &str, lhs: &Shape, rhs: &Shape) -> Self {
        self.register(
            ops,
            TensorError::new(format!(
                "Expected equal ranks, got {} and {} for shapes {lhs} and {rhs}.",
                lhs.rank(),
                rhs.rank()
            )),
        )
    }

    /// Operands must be aligned to the same rank before elementwise broadcasting.
    pub(crate) fn binary_ops_ew_shape(self, ops: &str, lhs: &Shape, rhs: &Shape) -> Self {
        let mut check = self;

        if lhs.rank() != rhs.rank() {
            return check.rank_mismatch(ops, lhs, rhs);
        }
        for i in 0..lhs.rank() {
            let d_lhs = lhs[i];
            let d_rhs = rhs[i];

            if d_lhs != d_rhs {
                let is_broadcast = d_lhs == 1 || d_rhs == 1;

                if is_broadcast {
                    continue;
                }

                check = check.register(
                    ops,
                    TensorError::new("The provided tensors have incompatible shapes.").details(
                        format!(
                            "Incompatible size at dimension '{}' => '{} != {}', which can't be \
                             broadcasted. Lhs tensor shape {:?}, Rhs tensor shape {:?}.",
                            i, d_lhs, d_rhs, lhs, rhs,
                        ),
                    ),
                );
            }
        }

        check
    }

    /// Checks if tensor devices are equal.
    pub(crate) fn binary_ops_device<Device: PartialEq + core::fmt::Debug>(
        self,
        ops: &str,
        lhs: &Device,
        rhs: &Device,
    ) -> Self {
        match lhs != rhs {
            true => self.register(
                ops,
                TensorError::new("The provided tensors are not on the same device.").details(
                    format!("Lhs tensor device {lhs:?}, Rhs tensor device {rhs:?}.",),
                ),
            ),
            false => self,
        }
    }

    pub(crate) fn binary_ops_dtype(self, ops: &str, lhs: DType, rhs: DType) -> Self {
        match lhs != rhs {
            true => self.register(
                ops,
                TensorError::new("The provided tensors do not have the same dtype.").details(
                    format!("Lhs tensor dtype {lhs:?}, Rhs tensor dtype {rhs:?}."),
                ),
            ),
            false => self,
        }
    }

    /// Mixed float and quantized pairs dequantize to the float operand's dtype.
    fn binary_ops_dtype_unless_quantized(self, ops: &str, lhs: DType, rhs: DType) -> Self {
        match (lhs, rhs) {
            (DType::QFloat(_), _) | (_, DType::QFloat(_)) => self,
            _ => self.binary_ops_dtype(ops, lhs, rhs),
        }
    }

    /// Checks the dtypes passed to float backend operations after `into_float`.
    pub(crate) fn binary_ops_float_dtype<const D1: usize, const D2: usize, K: BasicOps>(
        self,
        ops: &str,
        lhs: &Tensor<D1, K>,
        rhs: &Tensor<D2, K>,
    ) -> Self {
        self.binary_ops_dtype(ops, dequantized_dtype(lhs), dequantized_dtype(rhs))
    }

    /// Checks if expand operation is possible for the given shapes.
    pub(crate) fn expand(
        expected_rank: Option<usize>,
        ops: &str,
        shape: &Shape,
        to: &Shape,
    ) -> Self {
        let mut check = TensorCheck::Ok;

        if let Some(expected) = expected_rank
            && to.rank() != expected
        {
            return check.register(
                ops,
                TensorError::new(format!(
                    "The given shape doesn't have the same number of dimensions as the target tensor. Target shape: {to}, expected rank: {expected}."
                )),
            );
        }

        let max_dims = shape.rank().max(to.rank());

        // Calculate the starting indices for each shape array, ensuring alignment from the right.
        let start_index_shape = max_dims.saturating_sub(shape.rank());
        let start_index_to = max_dims.saturating_sub(to.rank());

        for i in 0..max_dims {
            // Use 1 as the default dimension size for dimensions beyond the tensor's rank.
            let d_shape = if i >= start_index_shape {
                shape[i - start_index_shape]
            } else {
                1
            };
            let d_to = if i >= start_index_to {
                to[i - start_index_to]
            } else {
                1
            };

            if d_shape != d_to && d_shape != 1 && d_to != 1 {
                // Register an incompatibility error.
                check = check.register(
                    ops,
                    TensorError::new(
                        "The provided tensor can't be broadcasted to the target shape.",
                    )
                    .details(format!(
                        "Incompatible size at dimension '{}' => '{} != {}', which can't be \
                         broadcasted. Tensor shape {:?}, Target shape {:?}.",
                        max_dims - i - 1,
                        d_shape,
                        d_to,
                        shape,
                        to,
                    )),
                );
                break; // Incompatibility found, no need to check further.
            }
        }

        check
    }

    /// Checks if unfold operation is possible for the given shapes.
    pub(crate) fn unfold(input_rank: usize, output_rank: usize) -> Self {
        if output_rank != input_rank + 1 {
            return Self::Ok.register(
                "Unfold",
                TensorError::new("The unfold rank is incompatible with the input tensor rank.")
                    .details(format!(
                        "The output rank '{output_rank}' != the input rank + 1 '{input_rank}'.",
                    )),
            );
        }
        Self::Ok
    }

    /// Checks if input is compatible with convolution weights.
    pub(crate) fn conv<const D1: usize, const D2: usize, K: BasicOps>(
        ops: &str,
        x: &Tensor<D1, K>,
        weight: &Tensor<D2, K>,
        bias: Option<&Tensor<1, K>>,
        groups: usize,
    ) -> Self {
        let mut check = TensorCheck::Ok.binary_ops_device(ops, &x.device(), &weight.device());
        check = check.binary_ops_float_dtype(ops, x, weight);

        let channels = x.dims()[1];
        let expected = weight.dims()[1] * groups;
        if channels != expected {
            check = check.register(
                ops,
                TensorError::new("Number of channels in input tensor and input channels of convolution must be equal.")
                .details(format!("got: {channels}, expected: {expected}")),
            );
        }

        if let Some(bias) = bias {
            check = check.binary_ops_device(ops, &x.device(), &bias.device());
            check = check.binary_ops_float_dtype(ops, x, bias);
        }

        check
    }

    /// Checks if input is compatible with transposed convolution weights.
    pub(crate) fn conv_transpose<const D1: usize, const D2: usize, K: BasicOps>(
        ops: &str,
        x: &Tensor<D1, K>,
        weight: &Tensor<D2, K>,
        bias: Option<&Tensor<1, K>>,
    ) -> Self {
        let mut check = TensorCheck::Ok.binary_ops_device(ops, &x.device(), &weight.device());
        check = check.binary_ops_float_dtype(ops, x, weight);

        let channels = x.dims()[1];
        let expected = weight.dims()[0];
        if channels != expected {
            check = check.register(
                ops,
                TensorError::new("Number of channels in input tensor and input channels of convolution must be equal.")
                .details(format!("got: {channels}, expected: {expected}")),
            );
        }

        if let Some(bias) = bias {
            check = check.binary_ops_device(ops, &x.device(), &bias.device());
            check = check.binary_ops_float_dtype(ops, x, bias);
        }

        check
    }

    /// Checks if input is compatible with linear weights and bias.
    pub(crate) fn linear<const D: usize, K: BasicOps>(
        ops: &str,
        input: &Tensor<D, K>,
        weight: &Tensor<2, K>,
        bias: Option<&Tensor<1, K>>,
    ) -> Self {
        let mut check = TensorCheck::Ok.binary_ops_device(ops, &input.device(), &weight.device());

        let quantized_weight = matches!(weight.dtype(), DType::QFloat(_));
        // Packed-weight matmul accepts mixed float/quantized operands. The ordinary
        // linear path dequantizes quantized operands to the device's default dtype.
        if !quantized_weight {
            check = check.binary_ops_float_dtype(ops, input, weight);
        }

        let shape = input.shape();
        if shape.rank() < 1 {
            return check.register(
                ops,
                TensorError::new("Linear requires input with at least 1 dimension."),
            );
        }

        let d_in = shape[shape.rank() - 1];
        let expected_in = weight.dims()[0];
        if d_in != expected_in {
            check = check.register(
                ops,
                TensorError::new(format!(
                    "Last dimension of input ({d_in}) must match input dimension of weight ({expected_in})."
                )),
            );
        }

        if let Some(bias) = bias {
            check = check.binary_ops_device(ops, &input.device(), &bias.device());
            if quantized_weight {
                // The tensor addition dequantizes a quantized bias to the output dtype.
                check = check.binary_ops_dtype_unless_quantized(ops, input.dtype(), bias.dtype());
            } else {
                check = check.binary_ops_float_dtype(ops, input, bias);
            }
            let d_out = weight.dims()[1];
            let bias_dim = bias.dims()[0];
            if bias_dim != d_out {
                check = check.register(
                    ops,
                    TensorError::new(format!(
                        "Bias dimension ({bias_dim}) must match output dimension of weight ({d_out})."
                    )),
                );
            }
        }

        check
    }

    /// Checks if input is compatible with layer norm parameters.
    pub(crate) fn layer_norm<const D: usize, K: BasicOps>(
        ops: &str,
        input: &Tensor<D, K>,
        gamma: &Tensor<1, K>,
        beta: Option<&Tensor<1, K>>,
    ) -> Self {
        let mut check = TensorCheck::Ok.binary_ops_device(ops, &input.device(), &gamma.device());
        check = check.binary_ops_float_dtype(ops, input, gamma);

        let shape = input.shape();
        if shape.rank() < 1 {
            return check.register(
                ops,
                TensorError::new("Layer norm requires input with at least 1 dimension."),
            );
        }

        let d_model = shape[shape.rank() - 1];
        let gamma_dim = gamma.dims()[0];
        if d_model != gamma_dim {
            check = check.register(
                ops,
                TensorError::new(format!(
                    "Last dimension of input ({d_model}) must match gamma dimension ({gamma_dim})."
                )),
            );
        }

        if let Some(beta) = beta {
            check = check.binary_ops_device(ops, &input.device(), &beta.device());
            check = check.binary_ops_float_dtype(ops, input, beta);
            let beta_dim = beta.dims()[0];
            if d_model != beta_dim {
                check = check.register(
                    ops,
                    TensorError::new(format!(
                        "Last dimension of input ({d_model}) must match beta dimension ({beta_dim})."
                    )),
                );
            }
        }

        check
    }

    /// Checks if input is compatible with batch norm parameters.
    pub(crate) fn batch_norm<const D: usize, K: BasicOps>(
        ops: &str,
        input: &Tensor<D, K>,
        gamma: &Tensor<1, K>,
        beta: &Tensor<1, K>,
        mean: Option<&Tensor<1, K>>,
        variance: Option<&Tensor<1, K>>,
    ) -> Self {
        let mut check = TensorCheck::Ok
            .binary_ops_device(ops, &input.device(), &gamma.device())
            .binary_ops_device(ops, &input.device(), &beta.device());
        check = check.binary_ops_float_dtype(ops, input, gamma);
        check = check.binary_ops_float_dtype(ops, input, beta);

        let shape = input.shape();
        if shape.rank() < 2 {
            return check.register(
                ops,
                TensorError::new("Batch norm requires an input rank of at least 2."),
            );
        }

        let channels = shape[1];
        let gamma_dim = gamma.dims()[0];
        let beta_dim = beta.dims()[0];

        if gamma_dim != channels || beta_dim != channels {
            check = check.register(
                ops,
                TensorError::new(format!(
                    "Channels dimension of input ({channels}) must match gamma ({gamma_dim}) and beta ({beta_dim})."
                )),
            );
        }

        if let Some(mean) = mean {
            check = check.binary_ops_device(ops, &input.device(), &mean.device());
            check = check.binary_ops_float_dtype(ops, input, mean);
            let mean_dim = mean.dims()[0];
            if mean_dim != channels {
                check = check.register(
                    ops,
                    TensorError::new(format!(
                        "Channels dimension of input ({channels}) must match mean ({mean_dim})."
                    )),
                );
            }
        }

        if let Some(variance) = variance {
            check = check.binary_ops_device(ops, &input.device(), &variance.device());
            check = check.binary_ops_float_dtype(ops, input, variance);
            let var_dim = variance.dims()[0];
            if var_dim != channels {
                check = check.register(
                    ops,
                    TensorError::new(format!(
                        "Channels dimension of input ({channels}) must match variance ({var_dim})."
                    )),
                );
            }
        }

        check
    }

    /// Checks if inputs are compatible for attention.
    pub(crate) fn attention<K: BasicOps>(
        ops: &str,
        query: &Tensor<4, K>,
        key: &Tensor<4, K>,
        value: &Tensor<4, K>,
        mask: Option<&Tensor<4, Bool>>,
        attn_bias: Option<&Tensor<4, K>>,
        sliding_window: Option<u32>,
    ) -> Self {
        let mut check = Self::Ok
            .binary_ops_device(ops, &query.device(), &key.device())
            .binary_ops_device(ops, &query.device(), &value.device());
        check = check.binary_ops_float_dtype(ops, query, key);
        check = check.binary_ops_float_dtype(ops, query, value);

        if let Some(mask) = mask {
            check = check.binary_ops_device(ops, &query.device(), &mask.device());
        }

        if let Some(attn_bias) = attn_bias {
            check = check.binary_ops_device(ops, &query.device(), &attn_bias.device());
            check = check.binary_ops_float_dtype(ops, query, attn_bias);
        }

        if sliding_window == Some(0) {
            check = check.register(
                ops,
                TensorError::new("The sliding window must span at least one key.")
                    .details("Got sliding_window = Some(0); use None to disable the window."),
            );
        }

        check
    }

    /// Checks the cache of an attention over a key/value cache, contiguous or paged, beyond
    /// [`attention`](Self::attention)'s checks of its operands.
    pub(crate) fn attention_cache(
        query: &Tensor<4>,
        key: &Tensor<4>,
        value: &Tensor<4>,
        pages: Option<&Tensor<2, Int>>,
        lengths: &Tensor<1, Int>,
        options: &AttentionModuleOptions,
    ) -> Self {
        let ops = "attention";
        let mut check = Self::Ok.binary_ops_device(ops, &query.device(), &lengths.device());
        let [batch, q_heads, _, head_dim] = query.dims();
        let [cache_rows, kv_heads, page_size, k_dim] = key.dims();
        let [v_rows, v_heads, v_size, _] = value.dims();

        if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            check = check.register(
                ops,
                TensorError::new("The query heads must be a multiple of the key/value heads.")
                    .details(format!(
                        "Got {q_heads} query heads, {kv_heads} key/value heads."
                    )),
            );
        }
        if k_dim != head_dim {
            check = check.register(
                ops,
                TensorError::new("The key's head dim must be the query's.").details(format!(
                    "Got {k_dim} for the key, {head_dim} for the query."
                )),
            );
        }
        if [v_rows, v_heads, v_size] != [cache_rows, kv_heads, page_size] {
            check = check.register(
                ops,
                TensorError::new("The value must hold the key's positions.").details(format!(
                    "Got key {:?}, value {:?}.",
                    key.dims(),
                    value.dims()
                )),
            );
        }
        match pages {
            Some(pages) => {
                check = check.binary_ops_device(ops, &query.device(), &pages.device());
                if pages.dims()[0] != batch {
                    check = check.register(
                        ops,
                        TensorError::new("The page table must have one row per sequence.").details(
                            format!("Got {} rows for a batch of {batch}.", pages.dims()[0]),
                        ),
                    );
                }
            }
            None if cache_rows != batch => {
                check = check.register(
                    ops,
                    TensorError::new("A cache without pages must hold one sequence per query.")
                        .details(format!(
                            "Got {cache_rows} sequences for a batch of {batch}."
                        )),
                );
            }
            None => {}
        }
        if lengths.dims()[0] != batch {
            check = check.register(
                ops,
                TensorError::new("The lengths must hold one length per sequence.").details(
                    format!("Got {} lengths for a batch of {batch}.", lengths.dims()[0]),
                ),
            );
        }
        if options.causal_alignment != CausalAlignment::BottomRight {
            check = check.register(
                ops,
                TensorError::new("The queries over a cache are its last attended positions.")
                    .details("Got a top-left causal alignment; use CausalAlignment::BottomRight."),
            );
        }

        check
    }

    pub(crate) fn arange_dtype(op: &str, range: &IntRange, dtype: IntDType) -> Self {
        if range.fits_dtype(dtype) {
            return Self::Ok;
        }

        let first = range.start();
        let last = range
            .iter()
            .next_back()
            .expect("a range that fails the dtype check emits values");
        Self::Ok.register(
            op,
            TensorError::new(format!(
                "{dtype:?} cannot represent emitted values {first}..={last}."
            )),
        )
    }

    pub(crate) fn index_dtype(
        op: &str,
        dim: usize,
        axis_len: usize,
        dtype: burn_std::IntDType,
    ) -> Self {
        let max_index = axis_len.saturating_sub(1) as u64;
        if max_index > dtype.max_value() {
            return Self::Ok.register(op, TensorError::new(format!(
                "Index dtype {dtype:?} cannot represent index {max_index} along dimension {dim} of length {axis_len}."
            )));
        }
        Self::Ok
    }

    pub(crate) fn topk(op: &str, k: usize, dim: usize, shape: &Shape) -> Self {
        let mut check = Self::Ok;

        if k > shape[dim] {
            check = check.register(
                op,
                TensorError::new("The selected index k is out of range.").details(format!(
                    "Got k={k} for dimension {dim} with input shape {:?}.",
                    shape.as_slice(),
                )),
            );
        }

        check
    }
}

pub(crate) struct FailedTensorCheck {
    ops: String,
    errors: Vec<TensorError>,
}

impl FailedTensorCheck {
    /// Format all the checks into a single message ready to be printed by a [panic](core::panic).
    pub(crate) fn format(self) -> String {
        self.errors.into_iter().enumerate().fold(
            format!(
                "=== Tensor Operation Error ===\n  Operation: '{}'\n  Reason:",
                self.ops
            ),
            |accum, (number, error)| accum + error.format(number + 1).as_str(),
        ) + "\n"
    }
}

struct TensorError {
    description: String,
    details: Option<String>,
}

impl TensorError {
    pub(crate) fn new<S: Into<String>>(description: S) -> Self {
        TensorError {
            description: description.into(),
            details: None,
        }
    }

    pub(crate) fn details<S: Into<String>>(mut self, details: S) -> Self {
        self.details = Some(details.into());
        self
    }

    fn format(self, number: usize) -> String {
        let mut message = format!("\n    {number}. ");
        message += self.description.as_str();
        message += " ";

        if let Some(details) = self.details {
            message += details.as_str();
            message += " ";
        }

        message
    }
}

/// Module where we defined macros that can be used only in the project.
pub(crate) mod macros {
    /// We use a macro for all checks, since the panic message file and line number will match the
    /// function that does the check instead of a generic error.rs crate private unrelated file
    /// and line number.
    macro_rules! check {
        ($check:expr) => {
            if let TensorCheck::Failed(check) = $check {
                core::panic!("{}", check.format());
            }
        };
    }
    pub(crate) use check;
}

/// Counts concrete dimensions before reshaping or inferring a missing dimension.
#[track_caller]
pub(crate) fn reshape_size(dims: &[usize]) -> usize {
    unwrap_checked(
        dims.iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| format!("Element count overflows usize for shape {dims:?}.")),
        "Reshape",
    )
}

#[track_caller]
pub(crate) fn unwrap_dim_index<E: core::fmt::Display>(result: Result<usize, E>, op: &str) -> usize {
    unwrap_checked(result, op)
}

#[track_caller]
pub(crate) fn unwrap_checked<T, E: core::fmt::Display>(result: Result<T, E>, op: &str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => {
            macros::check!({ TensorCheck::Ok.register(op, TensorError::new(error.to_string())) });
            unreachable!()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use macros::check;

    #[test]
    #[should_panic(expected = "range that exceeds the current tensor")]
    fn index_range_exceed_dimension() {
        let slices = vec![Slice::from(0..2), Slice::from(0..4), Slice::from(1..8)];
        check!(TensorCheck::slice(&Shape::new([3, 5, 7]), &slices));
    }

    #[test]
    #[should_panic(expected = "higher number of dimensions than the current")]
    fn index_range_exceed_number_of_dimensions() {
        let slices = vec![Slice::from(0..1), Slice::from(0..1), Slice::from(0..1)];
        check!(TensorCheck::slice(&Shape::new([3, 5]), &slices));
    }

    #[test]
    #[should_panic(expected = "incompatible shapes")]
    fn binary_ops_shapes_no_broadcast() {
        check!(TensorCheck::binary_ops_ew_shape(
            TensorCheck::Ok,
            "TestOps",
            &Shape::new([3, 5]),
            &Shape::new([3, 6])
        ));
    }

    #[test]
    fn binary_ops_shapes_with_broadcast() {
        check!(TensorCheck::binary_ops_ew_shape(
            TensorCheck::Ok,
            "Test",
            &Shape::new([3, 5]),
            &Shape::new([1, 5])
        ));
    }

    #[test]
    #[should_panic(expected = "Expected equal ranks, got 2 and 1")]
    fn binary_ops_reject_unaligned_ranks_before_indexing() {
        check!(TensorCheck::Ok.binary_ops_ew_shape("Add", &Shape::new([3, 5]), &Shape::new([5])));
    }

    #[test]
    fn runtime_rank_reshape_allows_changing_rank() {
        let from = Shape::new([1, 2, 3]);
        let to = Shape::new([2, 3]);
        check!(TensorCheck::reshape(None, &from, &to));
    }

    #[test]
    #[should_panic(expected = "0-dim tensor")]
    fn runtime_rank_reshape_rejects_scalar_targets() {
        check!(TensorCheck::reshape(
            None,
            &Shape::new([1]),
            &Shape::new([0usize; 0])
        ));
    }

    #[test]
    #[should_panic(expected = "same number of elements")]
    fn runtime_rank_reshape_checks_element_count() {
        check!(TensorCheck::reshape(
            None,
            &Shape::new([1, 2, 3]),
            &Shape::new([3])
        ));
    }

    #[test]
    #[should_panic(expected = "one axis per dimension")]
    fn permute_requires_all_axes() {
        check!(TensorCheck::permute(3, &[1, 0]));
    }

    #[test]
    #[should_panic(expected = "Expected values of rank 2")]
    fn select_assign_checks_values_rank_before_indexing() {
        check!(TensorCheck::select_assign(
            2,
            1,
            &Shape::new([3]),
            &Shape::new([3])
        ));
    }

    #[test]
    #[should_panic(expected = "The mask must have the same shape as the tensor")]
    fn mask_scatter_rejects_different_shape_with_same_element_count() {
        let tensor = Tensor::<2>::from([[1., 2.]]);
        let mask = Tensor::<2, Bool>::from([[true], [false]]);
        let _ = tensor.mask_scatter(mask, Tensor::<1>::from([5.]));
    }

    #[test]
    #[should_panic(expected = "Source length (2) must equal the number of true mask entries (3)")]
    fn mask_scatter_rejects_short_source() {
        let tensor = Tensor::<1>::from([1., 2., 3.]);
        let mask = Tensor::<1, Bool>::from([true, true, true]);
        let _ = tensor.mask_scatter(mask, Tensor::<1>::from([4., 5.]));
    }

    #[test]
    #[should_panic(expected = "The provided tensors do not have the same dtype")]
    fn mask_scatter_rejects_mismatched_dtypes() {
        let device = Device::default();
        let tensor = Tensor::<1, Int>::from_data([1, 2], (&device, DType::I32));
        let source = Tensor::<1, Int>::from_data([3], (&device, DType::U32));
        let _ = tensor.mask_scatter(Tensor::<1, Bool>::from([false, true]), source);
    }

    #[test]
    #[should_panic(expected = "Source length (1) must equal the number of true mask entries (0)")]
    fn mask_scatter_rejects_unused_source_values() {
        let tensor = Tensor::<1>::from([1., 2.]);
        let mask = Tensor::<1, Bool>::from([false, false]);
        let _ = tensor.mask_scatter(mask, Tensor::<1>::from([3.]));
    }

    #[test]
    #[should_panic(expected = "Values rank DV=1")]
    fn scatter_nd_checks_values_rank_before_indexing_batch_axes() {
        check!(TensorCheck::scatter_nd(
            &Shape::new([3]),
            &Shape::new([2, 3, 1]),
            &Shape::new([2])
        ));
    }

    #[test]
    #[should_panic(expected = "The provided tensors do not have the same dtype")]
    fn binary_ops_ew_rejects_mismatched_float_dtypes() {
        let device = Device::default();
        let a = Tensor::<1>::from_floats([1.5, 2.0, -3.0, 4.0], &device).cast(DType::F16);
        let b = Tensor::<1>::from_floats([2.0, 2.0, 2.0, 2.0], &device);
        let _ = a * b;
    }

    #[test]
    #[should_panic(expected = "The provided tensors do not have the same dtype")]
    fn binary_ops_ew_rejects_mismatched_int_dtypes() {
        let device = Device::default();
        let a = Tensor::<1, Int>::from_data([1, 2], (&device, DType::I32));
        let b = Tensor::<1, Int>::from_data([3, 4], (&device, DType::U32));
        let _ = a + b;
    }

    #[test]
    #[should_panic(expected = "The provided tensors do not have the same dtype")]
    fn binary_ops_ew_rejects_mismatched_comparison_dtypes() {
        let device = Device::default();
        let a = Tensor::<1>::from_floats([1.0, 2.0], &device).cast(DType::F16);
        let b = Tensor::<1>::from_floats([1.0, 2.0], &device);
        let _ = a.equal(b);
    }

    #[test]
    #[should_panic(expected = "The provided tensors do not have the same dtype")]
    fn binary_ops_ew_rejects_f16_with_quantized_on_into_float_op() {
        let device = Device::default();
        let scheme = device.settings().quantization.scheme;
        let a = Tensor::<1>::from_floats([1.0, 2.0], &device).cast(DType::F16);
        let b = Tensor::<1>::from_floats([1.0, 2.0], &device).quantize_dynamic(&scheme);
        let _ = a.equal(b);
    }

    #[test]
    fn binary_ops_ew_allows_default_float_with_quantized_comparison() {
        let device = Device::default();
        let scheme = device.settings().quantization.scheme;
        let a = Tensor::<1>::from_floats([0.0, 1.0], &device);
        let b = Tensor::<1>::from_floats([0.0, 4.0], &device).quantize_dynamic(&scheme);

        a.equal(b)
            .into_data()
            .assert_eq(&crate::TensorData::from([true, false]), false);
    }

    #[test]
    fn binary_ops_ew_quantized_allows_bf16_with_quantized_operand() {
        let device = Device::default();
        let scheme = device.settings().quantization.scheme;
        let a = Tensor::<1>::from_floats([1.0, 2.0], &device).cast(DType::BF16);
        let b = Tensor::<1>::from_floats([3.0, 4.0], &device).quantize_dynamic(&scheme);
        let out = a + b;
        assert_eq!(out.dtype(), DType::BF16);
    }

    #[test]
    #[should_panic(expected = "not on the same device")]
    fn binary_ops_devices() {
        check!(TensorCheck::binary_ops_device(
            TensorCheck::Ok,
            "Test",
            &5, // We can pass anything that implements PartialEq as device
            &8
        ));
    }

    #[test]
    #[should_panic(expected = "must match input dimension of weight")]
    fn linear_shape_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<2>::ones([2, 4], &device);
        let weight = Tensor::<2>::ones([5, 8], &device);
        check!(TensorCheck::linear("linear", &input, &weight, None));
    }

    #[test]
    #[should_panic(expected = "must match output dimension of weight")]
    fn linear_bias_shape_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<2>::ones([2, 4], &device);
        let weight = Tensor::<2>::ones([4, 8], &device);
        let bias = Tensor::<1>::ones([6], &device);
        check!(TensorCheck::linear("linear", &input, &weight, Some(&bias)));
    }

    #[test]
    #[should_panic(expected = "must match gamma dimension")]
    fn layer_norm_shape_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<2>::ones([2, 4], &device);
        let gamma = Tensor::<1>::ones([5], &device);
        check!(TensorCheck::layer_norm("layer_norm", &input, &gamma, None));
    }

    #[test]
    #[should_panic(expected = "must match gamma")]
    fn batch_norm_shape_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<4>::ones([2, 3, 4, 4], &device);
        let gamma = Tensor::<1>::ones([4], &device);
        let beta = Tensor::<1>::ones([4], &device);
        check!(TensorCheck::batch_norm(
            "batch_norm",
            &input,
            &gamma,
            &beta,
            None,
            None
        ));
    }

    #[test]
    #[should_panic(expected = "The given dimensions are out of bounds")]
    fn movedim_args_vec_out_of_bounds() {
        check!(TensorCheck::movedim_args_vec(3, &[0, 1, 3]));
    }

    #[test]
    #[should_panic(expected = "contain duplicates")]
    fn movedim_args_vec_duplicates() {
        check!(TensorCheck::movedim_args_vec(3, &[0, 1, 1]));
    }

    #[test]
    #[should_panic(expected = "source and destination must be equal")]
    fn movedim_args_length() {
        check!(TensorCheck::movedim_args_length(&[0, 1], &[0, 1, 2]));
    }

    #[test]
    #[should_panic(expected = "unsqueezed rank must be greater")]
    fn unsqueeze_dim_same_rank() {
        check!(TensorCheck::unsqueeze_dim(3, 3, 2));
    }

    #[test]
    #[should_panic(expected = "Operation: 'Select'")]
    fn unwrap_dim_index_uses_operation_origin() {
        unwrap_dim_index(Err("dimension -3 out of bounds: 0..2"), "Select");
    }
}
