#![allow(missing_docs)]

use alloc::vec::Vec;
use burn_backend::{
    DType, Distribution, IntDType, RandomKey, Shape, Slice, SliceOps, calculate_matmul_output,
    ops::{
        SteppedIntRange,
        conv::{
            calculate_conv_output_shape, calculate_conv_transpose_output_shape,
            calculate_pool_output_shape,
        },
        unfold::calculate_unfold_shape,
    },
    quantization::QuantScheme,
    tensor::IndexingUpdateOp,
};

use crate::{ScalarIr, TensorId, TensorIr};

use super::operation::*;

fn permute_quantized_dtype(dtype: DType, axes: &[usize]) -> DType {
    match dtype {
        DType::QFloat(mut scheme) => {
            scheme.permute_dims(axes);
            DType::QFloat(scheme)
        }
        dtype => dtype,
    }
}

fn swap_dims_quantized_dtype(dtype: DType, rank: usize, dim1: usize, dim2: usize) -> DType {
    match dtype {
        DType::QFloat(mut scheme) => {
            scheme.swap_dims(rank, dim1, dim2);
            DType::QFloat(scheme)
        }
        dtype => dtype,
    }
}

fn reshape_quantized_dtype(dtype: DType, rank: usize) -> DType {
    match dtype {
        DType::QFloat(mut scheme) => {
            scheme.reshape_packing_dim(rank);
            DType::QFloat(scheme)
        }
        dtype => dtype,
    }
}

impl CreationOpIr {
    pub fn create(shape: Shape, dtype: DType, new_id: impl FnOnce() -> TensorId) -> Self {
        let out = TensorIr::uninit(new_id(), shape, dtype);

        CreationOpIr { out }
    }
}

impl InitOperationIr {
    pub fn create(shape: Shape, dtype: DType, new_id: impl FnOnce() -> TensorId) -> Self {
        let out = TensorIr::uninit(new_id(), shape, dtype);

        InitOperationIr { out }
    }
}

impl RandomOpIr {
    pub fn create(
        shape: Shape,
        dtype: DType,
        distribution: Distribution,
        key: RandomKey,
        new_id: impl FnOnce() -> TensorId,
    ) -> Self {
        let out = TensorIr::uninit(new_id(), shape, dtype);

        RandomOpIr {
            out,
            distribution,
            key: key.into(),
        }
    }
}

impl ArangeOpIr {
    pub fn create(
        range: core::ops::Range<i64>,
        step: usize,
        dtype: IntDType,
        new_id: impl FnOnce() -> TensorId,
    ) -> Self {
        let range = SteppedIntRange::new(range, step, dtype);
        Self {
            start: ScalarIr::Int(range.start),
            step: ScalarIr::UInt(range.step as u64),
            out: TensorIr::uninit(new_id(), Shape::new([range.len]), dtype.into()),
        }
    }

    /// Returns the range after its scalar and shape bindings have been resolved.
    pub fn range(&self) -> SteppedIntRange {
        SteppedIntRange {
            start: self.start.elem(),
            step: usize::try_from(self.step.elem::<u64>()).expect("arange step must fit usize"),
            len: self.out.shape[0],
        }
    }
}

impl FullOpIr {
    pub fn create(
        shape: Shape,
        dtype: DType,
        value: ScalarIr,
        new_id: impl FnOnce() -> TensorId,
    ) -> Self {
        // TODO: check that ScalarIr dtype matches dtype?
        let out = TensorIr::uninit(new_id(), shape, dtype);

        FullOpIr { out, value }
    }
}

impl CastOpIr {
    pub fn create(input: TensorIr, dtype: DType, new_id: impl FnOnce() -> TensorId) -> Self {
        let out = TensorIr::uninit(new_id(), input.shape.clone(), dtype);
        CastOpIr { input, out }
    }
}

impl ShapeOpIr {
    pub fn expand(input: TensorIr, shape: Shape, new_id: impl FnOnce() -> TensorId) -> Self {
        let shape = input.shape.expand(shape).unwrap();
        Self::create(input, shape, new_id)
    }

    pub fn reshape(input: TensorIr, shape: Shape, new_id: impl FnOnce() -> TensorId) -> Self {
        // The shape is already resolved; zeros represent empty dimensions here.
        assert_eq!(
            input.shape.num_elements(),
            shape.num_elements(),
            "Reshape must preserve the number of elements"
        );
        let dtype = reshape_quantized_dtype(input.dtype, shape.num_dims());
        let out = TensorIr::uninit(new_id(), shape, dtype);
        Self { input, out }
    }

    fn create(input: TensorIr, shape: Shape, new_id: impl FnOnce() -> TensorId) -> Self {
        let out = TensorIr::uninit(new_id(), shape, input.dtype);
        ShapeOpIr { input, out }
    }
}

impl PadOpIr {
    pub fn create(
        input: TensorIr,
        padding: Vec<(usize, usize)>,
        mode: PadModeIr,
        new_id: impl FnOnce() -> TensorId,
    ) -> Self {
        burn_backend::ops::validate_padding(&input.shape, &padding, mode.into());
        let shape = Shape::from(
            input
                .shape
                .iter()
                .zip(padding.iter())
                .map(|(size, (before, after))| size + before + after)
                .collect::<Vec<_>>(),
        );
        let out = TensorIr::uninit(new_id(), shape, input.dtype);

        Self {
            input,
            out,
            padding,
            mode,
        }
    }
}

// "Lower" specific operations into a binary or unary op representation.
// Useful when collecting inputs and outputs and don't care about the other semantics.
impl From<MatmulOpIr> for BinaryOpIr {
    fn from(value: MatmulOpIr) -> Self {
        Self {
            lhs: value.lhs,
            rhs: value.rhs,
            out: value.out,
        }
    }
}

impl From<ReduceOpIr> for UnaryOpIr {
    fn from(value: ReduceOpIr) -> Self {
        Self {
            input: value.input,
            out: value.out,
        }
    }
}

#[derive(Debug)]
#[allow(missing_docs)]
pub enum IrError {
    DTypeMismatch,
}

fn dtype_compat(lhs: &DType, rhs: &DType) -> bool {
    let lhs_qfloat = matches!(lhs, DType::QFloat(_));
    let rhs_qfloat = matches!(rhs, DType::QFloat(_));
    if lhs_qfloat && (rhs_qfloat || rhs.is_float())
        || lhs.is_float() && (rhs_qfloat || rhs.is_float())
    {
        true
    } else {
        lhs == rhs
    }
}

fn output_check<'a, I>(inputs: I, compat: impl Fn(&DType, &DType) -> bool) -> Result<DType, IrError>
where
    I: IntoIterator<Item = &'a DType>,
{
    let mut iter = inputs.into_iter();
    let first = iter.next().unwrap();
    for d in iter {
        if !compat(first, d) {
            return Err(IrError::DTypeMismatch);
        }
    }
    Ok(*first)
}

fn output_dtype<'a, I: IntoIterator<Item = &'a DType>>(inputs: I) -> Result<DType, IrError> {
    output_check(inputs, |a, b| a == b)
}

fn output_dtype_mixed<'a, I: IntoIterator<Item = &'a DType>>(inputs: I) -> Result<DType, IrError> {
    output_check(inputs, dtype_compat)
}

/// Macro to implement `create` constructors for operations with a single output.
///
/// Supports shape and dtype validation.
macro_rules! impl_ir_create {
    // Leaf: the default `create`, inferring the output dtype from the inputs.
    (@create_fn $op:ident { $( $field:ident : $ty:ty ),* $(,)? } , $shape:expr, $dtype:expr) => {
        #[doc = "Create a new operation IR from the given inputs."]
        #[doc = "`new_id` should generate a unique `TensorId` for the uninitialized output tensor."]
        #[allow(clippy::too_many_arguments)]
        pub fn create($( $field : $ty ),*, new_id: impl FnOnce() -> crate::TensorId) -> $op {
            let shape = $shape;
            let dtype = $dtype;
            let out = TensorIr::uninit(new_id(), shape, dtype);
            $op { $( $field ),*, out }
        }
    };

    // Leaf: a single additional constructor that takes an explicit output dtype.
    (@extra_fn $op:ident { $( $field:ident : $ty:ty ),* $(,)? } , $shape:expr, $dtype:expr, $fn_name:ident ( $extra:ident : $extra_ty:ty )) => {
        #[doc = "Create a new operation IR from the given inputs and the given output dtype."]
        #[allow(clippy::too_many_arguments)]
        pub fn $fn_name($( $field : $ty ),*, $extra: $extra_ty, new_id: impl FnOnce() -> crate::TensorId) -> $op {
            let shape = $shape;
            let _ = $dtype; // still validates dtype if needed
            let out = TensorIr::uninit(new_id(), shape, $extra);
            $op { $( $field ),*, out }
        }
    };

    // Recursively emit each additional constructor in its own `impl` block. The field list is
    // forwarded as an opaque token tree (`$fields`) so it is not iterated alongside the
    // constructor list (the two repeat independently).
    (@extras $op:ident $fields:tt, $shape:expr, $dtype:expr, $fn_name:ident ( $extra:ident : $extra_ty:ty ) $(, $rest_fn:ident ( $rest_extra:ident : $rest_extra_ty:ty ) )* $(,)?) => {
        impl $op {
            impl_ir_create!(@extra_fn $op $fields, $shape, $dtype, $fn_name ( $extra : $extra_ty ));
        }
        impl_ir_create!(@extras $op $fields, $shape, $dtype, $( $rest_fn ( $rest_extra : $rest_extra_ty ) ),*);
    };
    (@extras $op:ident $fields:tt, $shape:expr, $dtype:expr, $(,)?) => {};

    // Case: simple op, single `create`
    (
        $op:ident $fields:tt,
        shape = $shape:expr,
        dtype = $dtype:expr $(,)?
    ) => {
        impl $op {
            impl_ir_create!(@create_fn $op $fields, $shape, $dtype);
        }
    };

    // Case: op with one or more additional constructors that accept an explicit output dtype
    (
        $op:ident $fields:tt,
        shape = $shape:expr,
        dtype = $dtype:expr,
        $fn_name:ident ( $extra:ident : $extra_ty:ty )
        $(, $rest_fn:ident ( $rest_extra:ident : $rest_extra_ty:ty ) )* $(,)?
    ) => {
        impl $op {
            impl_ir_create!(@create_fn $op $fields, $shape, $dtype);
        }
        impl_ir_create!(@extras $op $fields, $shape, $dtype, $fn_name ( $extra : $extra_ty ) $(, $rest_fn ( $rest_extra : $rest_extra_ty ) )*);
    };
}

impl_ir_create!(
    UnaryOpIr { input: TensorIr },
    shape = input.shape.clone(),
    dtype = input.dtype,
    // Additional constructor for unary comparisons
    create_comparison(bool_dtype: DType)
);

impl_ir_create!(
    BinaryOpIr {
        lhs: TensorIr,
        rhs: TensorIr
    },
    shape = lhs.shape.broadcast(&rhs.shape).unwrap(),
    dtype = output_dtype([&lhs.dtype, &rhs.dtype]).unwrap(),
    // Additional constructor for binary comparisons
    create_comparison(bool_dtype: DType)
);

impl_ir_create!(
    ScalarOpIr {
        lhs: TensorIr,
        rhs: ScalarIr
    },
    shape = lhs.shape.clone(),
    dtype = lhs.dtype,
    // Additional constructor for scalar comparisons
    create_comparison(bool_dtype: DType)
);

impl_ir_create!(
    MatmulOpIr {
        lhs: TensorIr,
        rhs: TensorIr
    },
    shape = calculate_matmul_output(&lhs.shape, &rhs.shape).unwrap(),
    dtype = output_dtype_mixed([&lhs.dtype, &rhs.dtype]).unwrap(),
    // Additional constructor for mixed dtypes
    create_mixed(out_dtype: DType)
);

impl_ir_create!(
    SwapDimsOpIr {
        input: TensorIr,
        dim1: usize,
        dim2: usize
    },
    shape = input.shape.clone().swapped(dim1, dim2).unwrap(),
    dtype = swap_dims_quantized_dtype(input.dtype, input.shape.rank(), dim1, dim2)
);

impl_ir_create!(
    PermuteOpIr { input: TensorIr, axes: Vec<usize> },
    shape = input.shape.clone().permuted(&axes).unwrap(),
    dtype = permute_quantized_dtype(input.dtype, &axes)
);

impl_ir_create!(
    RepeatDimOpIr {
        tensor: TensorIr,
        dim: usize,
        times: usize
    },
    shape = tensor.shape.clone().repeat(dim, times).unwrap(),
    dtype = tensor.dtype
);

impl_ir_create!(
    FlipOpIr { input: TensorIr, axes: Vec<usize> },
    shape = input.shape.clone(), // TODO: check if axes are within the tensor dimensions
    dtype = input.dtype
);

impl_ir_create!(
    CatOpIr { tensors: Vec<TensorIr>, dim: usize },
    shape = Shape::cat(tensors.iter().map(|t| &t.shape), dim).unwrap(),
    dtype = output_dtype(tensors.iter().map(|t| &t.dtype)).unwrap()
);

impl_ir_create!(
    GatherOpIr {
        tensor: TensorIr,
        dim: usize,
        indices: TensorIr
    },
    shape = indices.shape.clone(), // TODO: check dims compat between tensor and indices
    dtype = tensor.dtype
);

impl_ir_create!(
    ScatterOpIr {
        tensor: TensorIr,
        dim: usize,
        indices: TensorIr,
        value: TensorIr,
        update: IndexingUpdateOp
    },
    shape = tensor.shape.clone(), // TODO: check dims compat between tensor and indices
    dtype = output_dtype([&tensor.dtype, &value.dtype]).unwrap()
);

impl_ir_create!(
    ScatterNdOpIr {
        data: TensorIr,
        indices: TensorIr,
        values: TensorIr,
        reduction: IndexingUpdateOp
    },
    shape = data.shape.clone(),
    dtype = output_dtype([&data.dtype, &values.dtype]).unwrap()
);

impl GatherNdOpIr {
    /// Create a new GatherNd IR operation.
    pub fn create(
        data: TensorIr,
        indices: TensorIr,
        new_id: impl FnOnce() -> crate::TensorId,
    ) -> Self {
        let m = indices.shape.num_dims();
        let k = indices.shape[m - 1];
        let mut dims = indices.shape.as_slice()[..m - 1].to_vec();
        dims.extend_from_slice(&data.shape.as_slice()[k..]);
        let shape = Shape::from(dims);
        let dtype = data.dtype;
        let out = TensorIr::uninit(new_id(), shape, dtype);
        GatherNdOpIr { data, indices, out }
    }
}

impl_ir_create!(
    ReduceOpIr { input: TensorIr },
    shape = [1].into(),
    dtype = input.dtype,
    // Additional constructor for reduce-all/reduce-any (bool output)
    create_bool(bool_dtype: DType)
);

fn reduce_output_shape(mut output_shape: Shape, axis: usize, accumulator_len: usize) -> Shape {
    assert!(output_shape.rank() > axis);
    output_shape[axis] = accumulator_len;
    output_shape
}

impl_ir_create!(
    ReduceDimOpIr {
        input: TensorIr,
        axis: usize,
        accumulator_len: usize,
    },
    shape = reduce_output_shape(input.shape.clone(), axis, accumulator_len),
    dtype = input.dtype,
    // Additional constructor for argument reduction
    create_arg(ind_dtype: DType),
    // Additional constructor for reduce-all/reduce-any along a dim (bool output)
    create_bool(bool_dtype: DType)
);

impl_ir_create!(
    DimOpIr {
        input: TensorIr,
        axis: usize
    },
    shape = input.shape.clone(), // TODO: check dims within rank
    dtype = input.dtype
);

impl_ir_create!(
    SelectOpIr {
        tensor: TensorIr,
        dim: usize,
        indices: TensorIr
    },
    // TODO: shape.select?
    shape = {
        let mut s = tensor.shape.clone();
        s[dim] = indices.shape[0];
        s
    },
    dtype = tensor.dtype
);

impl_ir_create!(
    SelectAssignOpIr {
        tensor: TensorIr,
        dim: usize,
        indices: TensorIr,
        value: TensorIr,
        update: IndexingUpdateOp
    },
    // TODO: check value and indices shape match for dim
    shape = tensor.shape.clone(),
    dtype = output_dtype([&tensor.dtype, &value.dtype]).unwrap()
);

impl_ir_create!(
    SliceOpIr {
        tensor: TensorIr,
        ranges: Vec<Slice>,
    },
    shape = tensor.shape.clone().slice(&ranges).unwrap(),
    dtype = tensor.dtype
);

impl_ir_create!(
    SliceAssignOpIr {
        tensor: TensorIr,
        ranges: Vec<Slice>,
        value: TensorIr
    },
    // TODO: check slice and value number of elements match
    shape = tensor.shape.clone(),
    dtype = output_dtype([&tensor.dtype, &value.dtype]).unwrap()
);

impl_ir_create!(
    MaskWhereOpIr {
        tensor: TensorIr,
        mask: TensorIr,
        value: TensorIr
    },
    shape = Shape::broadcast_many([&tensor.shape, &mask.shape, &value.shape]).unwrap(),
    dtype = output_dtype([&tensor.dtype, &value.dtype]).unwrap()
);

impl_ir_create!(
    MaskFillOpIr {
        tensor: TensorIr,
        mask: TensorIr,
        value: ScalarIr
    },
    shape = tensor.shape.broadcast(&mask.shape).unwrap(),
    dtype = tensor.dtype
);

impl_ir_create!(
    ClampOpIr {
        tensor: TensorIr,
        min: ScalarIr,
        max: ScalarIr
    },
    shape = tensor.shape.clone(),
    dtype = tensor.dtype
);

impl_ir_create!(
    HardSigmoidOpIr {
        tensor: TensorIr,
        alpha: ScalarIr,
        beta: ScalarIr
    },
    shape = tensor.shape.clone(),
    dtype = tensor.dtype
);

impl_ir_create!(
    SortOpIr {
        input: TensorIr,
        dim: usize,
        descending: bool
    },
    shape = input.shape.clone(),
    dtype = input.dtype,
    // Additional constructor for argsort (output is the indices tensor)
    create_arg(ind_dtype: DType)
);

impl SortWithIndicesOpIr {
    /// Create a sort-with-indices IR.
    pub fn create(
        input: TensorIr,
        dim: usize,
        descending: bool,
        indices_dtype: DType,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        let shape = input.shape.clone();
        let dtype = input.dtype;
        let out = TensorIr::uninit(new_id(), shape.clone(), dtype);
        let out_indices = TensorIr::uninit(new_id(), shape, indices_dtype);
        SortWithIndicesOpIr {
            input,
            dim,
            descending,
            out,
            out_indices,
        }
    }
}

impl LayerNormOpIr {
    /// Create a layer-norm IR.
    pub fn create(
        input: TensorIr,
        gamma: TensorIr,
        beta: Option<TensorIr>,
        epsilon: f64,
        new_id: impl FnOnce() -> TensorId,
    ) -> Self {
        let dtype = output_dtype(
            [
                Some(&input.dtype),
                Some(&gamma.dtype),
                beta.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap();
        let out = TensorIr::uninit(new_id(), input.shape.clone(), dtype);
        LayerNormOpIr {
            input,
            gamma,
            beta,
            epsilon: ScalarIr::Float(epsilon),
            out,
        }
    }
}

impl Unfold4dOpIr {
    /// Create an unfold4d IR.
    pub fn create(
        x: TensorIr,
        kernel_size: [usize; 2],
        options: Unfold4dOptionsIr,
        new_id: impl FnOnce() -> TensorId,
    ) -> Self {
        // Output shape mirrors the implementation in `unfold4d_using_unfold`:
        // [N, C * kH * kW, num_blocks_h * num_blocks_w]
        let dilation = options.dilation;
        let padding = options.padding;
        let stride = options.stride;
        let weight_shape = Shape::from([
            x.shape[1] * kernel_size[0] * kernel_size[1],
            x.shape[1],
            kernel_size[0],
            kernel_size[1],
        ]);
        let conv_options = burn_backend::ops::ConvOptions::new(stride, padding, dilation, 1);
        let out_shape = burn_backend::ops::conv::calculate_conv_output_shape(
            &x.shape,
            &weight_shape,
            &conv_options.stride,
            &conv_options.padding,
            &conv_options.dilation,
        )
        .unwrap();
        let shape = Shape::from([
            x.shape[0],
            x.shape[1] * kernel_size[0] * kernel_size[1],
            out_shape[2] * out_shape[3],
        ]);
        let out = TensorIr::uninit(new_id(), shape, x.dtype);
        Unfold4dOpIr {
            x,
            kernel_size,
            options,
            out,
        }
    }
}

impl_ir_create!(
    ConvTranspose1dWeightBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: ConvTranspose1dOptionsIr
    },
    shape = weight.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    ConvTranspose1dBiasBackwardOpIr {
        x: TensorIr,
        bias: TensorIr,
        output_grad: TensorIr,
    },
    shape = bias.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    ConvTranspose2dWeightBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: ConvTranspose2dOptionsIr
    },
    shape = weight.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    ConvTranspose2dBiasBackwardOpIr {
        x: TensorIr,
        bias: TensorIr,
        output_grad: TensorIr,
    },
    shape = bias.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    ConvTranspose3dWeightBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: ConvTranspose3dOptionsIr
    },
    shape = weight.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    ConvTranspose3dBiasBackwardOpIr {
        x: TensorIr,
        bias: TensorIr,
        output_grad: TensorIr,
    },
    shape = bias.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    AvgPool1dOpIr {
        x: TensorIr,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        count_include_pad: bool,
        ceil_mode: bool
    },
    shape = calculate_pool_output_shape(
        &x.shape,
        &[kernel_size],
        &[stride],
        &[padding],
        &[dilation],
        ceil_mode
    )
    .unwrap(),
    dtype = x.dtype
);

impl_ir_create!(
    AvgPool1dBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        count_include_pad: bool,
        ceil_mode: bool
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    AvgPool2dOpIr {
        x: TensorIr,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        count_include_pad: bool,
        ceil_mode: bool
    },
    shape = calculate_pool_output_shape(
        &x.shape,
        &kernel_size,
        &stride,
        &padding,
        &dilation,
        ceil_mode
    )
    .unwrap(),
    dtype = x.dtype
);

impl_ir_create!(
    AvgPool2dBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        count_include_pad: bool,
        ceil_mode: bool
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    AvgPool3dOpIr {
        x: TensorIr,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        count_include_pad: bool,
        ceil_mode: bool
    },
    shape = calculate_pool_output_shape(
        &x.shape,
        &kernel_size,
        &stride,
        &padding,
        &dilation,
        ceil_mode
    )
    .unwrap(),
    dtype = x.dtype
);

impl_ir_create!(
    AvgPool3dBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        count_include_pad: bool,
        ceil_mode: bool
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    MaxPool1dOpIr {
        x: TensorIr,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        ceil_mode: bool
    },
    shape = calculate_pool_output_shape(
        &x.shape,
        &[kernel_size],
        &[stride],
        &[padding],
        &[dilation],
        ceil_mode
    )
    .unwrap(),
    dtype = x.dtype
);

impl_ir_create!(
    MaxPool2dOpIr {
        x: TensorIr,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        ceil_mode: bool
    },
    shape = calculate_pool_output_shape(
        &x.shape,
        &kernel_size,
        &stride,
        &padding,
        &dilation,
        ceil_mode
    )
    .unwrap(),
    dtype = x.dtype
);

impl_ir_create!(
    MaxPool1dWithIndicesBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
        indices: TensorIr,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        ceil_mode: bool
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    MaxPool2dWithIndicesBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
        indices: TensorIr,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        ceil_mode: bool
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    MaxPool3dOpIr {
        x: TensorIr,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool
    },
    shape = calculate_pool_output_shape(
        &x.shape,
        &kernel_size,
        &stride,
        &padding,
        &dilation,
        ceil_mode
    )
    .unwrap(),
    dtype = x.dtype
);

impl_ir_create!(
    MaxPool3dWithIndicesBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
        indices: TensorIr,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    AdaptiveAvgPool1dOpIr {
        x: TensorIr,
        output_size: usize
    },
    shape = Shape::new([x.shape[0], x.shape[1], output_size]),
    dtype = x.dtype
);

impl_ir_create!(
    AdaptiveAvgPool2dOpIr {
        x: TensorIr,
        output_size: [usize; 2]
    },
    shape = Shape::new([x.shape[0], x.shape[1], output_size[0], output_size[1]]),
    dtype = x.dtype
);

impl_ir_create!(
    AdaptiveAvgPool1dBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    AdaptiveAvgPool2dBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    AdaptiveAvgPool3dOpIr {
        x: TensorIr,
        output_size: [usize; 3]
    },
    shape = Shape::new([
        x.shape[0],
        x.shape[1],
        output_size[0],
        output_size[1],
        output_size[2]
    ]),
    dtype = x.dtype
);

impl_ir_create!(
    AdaptiveAvgPool3dBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    InterpolateOpIr {
        x: TensorIr,
        output_size: [usize; 2],
        options: InterpolateOptionsIr
    },
    shape = Shape::new([x.shape[0], x.shape[1], output_size[0], output_size[1]]),
    dtype = x.dtype
);

impl_ir_create!(
    InterpolateBackwardOpIr {
        x: TensorIr,
        grad: TensorIr,
        output_size: [usize; 2],
        options: InterpolateOptionsIr
    },
    shape = x.shape.clone(),
    dtype = x.dtype
);

impl_ir_create!(
    GridSample2dOpIr {
        tensor: TensorIr,
        grid: TensorIr,
        options: GridSampleOptionsIr
    },
    // Input tensor: [N, C, H_in, W_in]
    // Grid: [N, H_out, W_out, 2]
    // Output: [N, C, H_out, W_out]
    shape = Shape::new([
        tensor.shape[0],
        tensor.shape[1],
        grid.shape[1],
        grid.shape[2]
    ]),
    dtype = tensor.dtype
);

impl_ir_create!(
    EmbeddingOpIr {
        weights: TensorIr,
        indices: TensorIr,
    },
    shape = {
        // weights: [n_embeddings, d_model]
        // indices: [batch_size, seq_length]
        // output:  [batch_size, seq_length, d_model]
        let d_model = weights.shape[1];
        Shape::from(alloc::vec![indices.shape[0], indices.shape[1], d_model])
    },
    dtype = weights.dtype
);

impl_ir_create!(
    EmbeddingBackwardOpIr {
        weights: TensorIr,
        out_grad: TensorIr,
        indices: TensorIr,
    },
    shape = weights.shape.clone(),
    dtype = output_dtype([&weights.dtype, &out_grad.dtype]).unwrap()
);

impl_ir_create!(
    BatchNormOpIr {
        x: TensorIr,
        gamma: TensorIr,
        beta: TensorIr,
        mean: TensorIr,
        variance: TensorIr,
        epsilon: ScalarIr,
    },
    shape = x.shape.clone(),
    dtype = output_dtype([
        &x.dtype,
        &gamma.dtype,
        &beta.dtype,
        &mean.dtype,
        &variance.dtype
    ])
    .unwrap()
);

impl_ir_create!(
    LinearOpIr {
        x: TensorIr,
        weight: TensorIr,
        bias: Option<TensorIr>
    },
    shape = {
        // output: [..., d_output] where x is [..., d_input] and weight is [d_input, d_output]
        let n = x.shape.num_dims();
        let mut dims: Vec<usize> = (0..n).map(|i| x.shape[i]).collect();
        dims[n - 1] = weight.shape[1];
        Shape::from(dims)
    },
    dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&weight.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap()
);

impl_ir_create!(
    LinearXBackwardOpIr {
        weight: TensorIr,
        output_grad: TensorIr,
    },
    shape = {
        // dx = output_grad @ weight^T
        // output_grad: [..., d_output], weight: [d_input, d_output]
        // result: [..., d_input]
        let n = output_grad.shape.num_dims();
        let mut dims: Vec<usize> = (0..n).map(|i| output_grad.shape[i]).collect();
        dims[n - 1] = weight.shape[0];
        Shape::from(dims)
    },
    dtype = output_grad.dtype
);

impl_ir_create!(
    LinearWeightBackwardOpIr {
        x: TensorIr,
        output_grad: TensorIr,
    },
    shape = {
        // dW: [d_input, d_output]
        let d_input = x.shape[x.shape.num_dims() - 1];
        let d_output = output_grad.shape[output_grad.shape.num_dims() - 1];
        Shape::from(alloc::vec![d_input, d_output])
    },
    dtype = output_grad.dtype
);

impl_ir_create!(
    LinearBiasBackwardOpIr {
        output_grad: TensorIr,
    },
    shape = {
        // db: [d_output]
        let d_output = output_grad.shape[output_grad.shape.num_dims() - 1];
        Shape::from(alloc::vec![d_output])
    },
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv1dOpIr {
        x: TensorIr,
        weight: TensorIr,
        bias: Option<TensorIr>,
        options: Conv1dOptionsIr
    },
    shape = calculate_conv_output_shape(
            &x.shape,
            &weight.shape,
            &options.stride,
            &options.padding,
            &options.dilation,
        )
        .unwrap(),
    dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&weight.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap()
);

impl_ir_create!(
    Conv1dXBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: Conv1dOptionsIr
    },
    shape = x.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv1dWeightBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: Conv1dOptionsIr
    },
    shape = weight.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv1dBiasBackwardOpIr {
        x: TensorIr,
        bias: TensorIr,
        output_grad: TensorIr,
    },
    shape = bias.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv2dOpIr {
        x: TensorIr,
        weight: TensorIr,
        bias: Option<TensorIr>,
        options: Conv2dOptionsIr
    },
    shape = calculate_conv_output_shape(
            &x.shape,
            &weight.shape,
            &options.stride,
            &options.padding,
            &options.dilation,
        )
        .unwrap(),
    dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&weight.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap()
);

impl_ir_create!(
    Conv2dXBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: Conv2dOptionsIr
    },
    shape = x.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv2dWeightBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: Conv2dOptionsIr
    },
    shape = weight.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv2dBiasBackwardOpIr {
        x: TensorIr,
        bias: TensorIr,
        output_grad: TensorIr,
    },
    shape = bias.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv3dOpIr {
        x: TensorIr,
        weight: TensorIr,
        bias: Option<TensorIr>,
        options: Conv3dOptionsIr
    },
    shape = calculate_conv_output_shape(
            &x.shape,
            &weight.shape,
            &options.stride,
            &options.padding.map(|padding| (padding, padding)),
            &options.dilation,
        )
        .unwrap(),
    dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&weight.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap()
);

impl_ir_create!(
    Conv3dXBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: Conv3dOptionsIr
    },
    shape = x.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv3dWeightBackwardOpIr {
        x: TensorIr,
        weight: TensorIr,
        output_grad: TensorIr,
        options: Conv3dOptionsIr
    },
    shape = weight.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    Conv3dBiasBackwardOpIr {
        x: TensorIr,
        bias: TensorIr,
        output_grad: TensorIr,
    },
    shape = bias.shape.clone(),
    dtype = output_grad.dtype
);

impl_ir_create!(
    DeformConv2dOpIr {
        x: TensorIr,
        offset: TensorIr,
        weight: TensorIr,
        mask: Option<TensorIr>,
        bias: Option<TensorIr>,
        options: DeformableConv2dOptionsIr
    },
    shape = calculate_conv_output_shape(
            &x.shape,
            &weight.shape,
            &options.stride,
            &options.padding.map(|padding| (padding, padding)),
            &options.dilation,
        )
        .unwrap(),
    dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&offset.dtype),
                Some(&weight.dtype),
                mask.as_ref().map(|m| &m.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap()
);

impl_ir_create!(
    ConvTranspose1dOpIr {
        x: TensorIr,
        weight: TensorIr,
        bias: Option<TensorIr>,
        options: ConvTranspose1dOptionsIr
    },
    shape = calculate_conv_transpose_output_shape(
            &x.shape,
            &weight.shape,
            &options.stride,
            &options.padding,
            &options.padding_out,
            &options.dilation,
            options.groups,
        )
        .unwrap(),
    dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&weight.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap()
);

impl_ir_create!(
    ConvTranspose2dOpIr {
        x: TensorIr,
        weight: TensorIr,
        bias: Option<TensorIr>,
        options: ConvTranspose2dOptionsIr
    },
    shape = calculate_conv_transpose_output_shape(
            &x.shape,
            &weight.shape,
            &options.stride,
            &options.padding,
            &options.padding_out,
            &options.dilation,
            options.groups,
        )
        .unwrap(),
    dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&weight.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap()
);

impl_ir_create!(
    ConvTranspose3dOpIr {
        x: TensorIr,
        weight: TensorIr,
        bias: Option<TensorIr>,
        options: ConvTranspose3dOptionsIr
    },
    shape = calculate_conv_transpose_output_shape(
            &x.shape,
            &weight.shape,
            &options.stride,
            &options.padding,
            &options.padding_out,
            &options.dilation,
            options.groups,
        )
        .unwrap(),
    dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&weight.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap()
);

impl_ir_create!(
    UnfoldOpIr {
        input: TensorIr,
        dim: usize,
        size: usize,
        step: usize
    },
    shape = calculate_unfold_shape(input.shape.clone(), dim, size, step),
    dtype = input.dtype
);

impl_ir_create!(
    CrossOpIr {
        lhs: TensorIr,
        rhs: TensorIr,
        dim: usize
    },
    shape = lhs.shape.broadcast(&rhs.shape).unwrap(),
    dtype = output_dtype([&lhs.dtype, &rhs.dtype]).unwrap()
);

impl_ir_create!(
    QuantizeOpIr {
        tensor: TensorIr,
        qparams: QuantizationParametersIr,
        scheme: QuantScheme
    },
    shape = tensor.shape.clone(),
    dtype = DType::QFloat(scheme)
);

impl_ir_create!(
    AttentionOpIr {
        query: TensorIr,
        key: TensorIr,
        value: TensorIr,
        mask: Option<TensorIr>,
        attn_bias: Option<TensorIr>,
        lengths: Option<TensorIr>,
        pages: Option<TensorIr>,
        depth: Option<usize>,
        options: AttentionOptionsIr,
    },
    shape = Shape::new([query.shape[0], query.shape[1], query.shape[2], value.shape[3]]),
    dtype = query.dtype
);

impl_ir_create!(
    CtcLossOpIr {
        log_probs: TensorIr,
        targets: TensorIr,
        input_lengths: TensorIr,
        target_lengths: TensorIr,
        blank: usize,
    },
    shape = Shape::new([log_probs.shape[1]]),
    dtype = log_probs.dtype
);

impl_ir_create!(
    CtcLossBackwardOpIr {
        log_probs: TensorIr,
        targets: TensorIr,
        input_lengths: TensorIr,
        target_lengths: TensorIr,
        grad_loss: TensorIr,
        blank: usize,
    },
    shape = log_probs.shape.clone(),
    dtype = log_probs.dtype
);

impl DequantizeOpIr {
    pub fn create(input: TensorIr, dtype: DType, new_id: impl FnOnce() -> TensorId) -> Self {
        let out = TensorIr::uninit(new_id(), input.shape.clone(), dtype);

        DequantizeOpIr { input, out }
    }
}

// Operations with multiple outputs

impl ReduceDimWithIndicesOpIr {
    pub fn create(
        tensor: TensorIr,
        dim: usize,
        dtype_indices: DType,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        let mut shape = tensor.shape.clone();
        shape[dim] = 1;
        let out = TensorIr::uninit(new_id(), shape.clone(), tensor.dtype);
        let out_indices = TensorIr::uninit(new_id(), shape.clone(), dtype_indices);

        ReduceDimWithIndicesOpIr {
            tensor,
            dim,
            out,
            out_indices,
        }
    }
}

impl TopKWithIndicesOpIr {
    pub fn create(
        tensor: TensorIr,
        dim: usize,
        k: usize,
        dtype_indices: DType,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        // Unlike a plain reduce-with-indices, the reduced axis keeps `k` entries
        // rather than collapsing to 1.
        let mut shape = tensor.shape.clone();
        shape[dim] = k;
        let out = TensorIr::uninit(new_id(), shape.clone(), tensor.dtype);
        let out_indices = TensorIr::uninit(new_id(), shape.clone(), dtype_indices);

        TopKWithIndicesOpIr {
            tensor,
            dim,
            k,
            out,
            out_indices,
        }
    }
}

impl DeformConv2dBackwardOpIr {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        x: TensorIr,
        offset: TensorIr,
        weight: TensorIr,
        mask: Option<TensorIr>,
        bias: Option<TensorIr>,
        out_grad: TensorIr,
        options: DeformableConv2dOptionsIr,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        let dtype = output_dtype(
            [
                Some(&x.dtype),
                Some(&weight.dtype),
                mask.as_ref().map(|m| &m.dtype),
                bias.as_ref().map(|b| &b.dtype),
            ]
            .iter()
            .filter_map(|&d| d),
        )
        .unwrap();

        let input_grad = TensorIr::uninit(new_id(), x.shape.clone(), dtype);
        let offset_grad = TensorIr::uninit(new_id(), offset.shape.clone(), dtype);
        let weight_grad = TensorIr::uninit(new_id(), weight.shape.clone(), dtype);
        let mask_grad = mask
            .as_ref()
            .map(|t| TensorIr::uninit(new_id(), t.shape.clone(), dtype));
        let bias_grad = bias
            .as_ref()
            .map(|t| TensorIr::uninit(new_id(), t.shape.clone(), dtype));

        DeformConv2dBackwardOpIr {
            x,
            offset,
            weight,
            mask,
            bias,
            out_grad,
            options,
            input_grad,
            offset_grad,
            weight_grad,
            mask_grad,
            bias_grad,
        }
    }
}

impl MaxPool1dWithIndicesOpIr {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        x: TensorIr,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
        dtype_indices: DType,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        let shape = calculate_pool_output_shape(
            &x.shape,
            &[kernel_size],
            &[stride],
            &[padding],
            &[dilation],
            ceil_mode,
        )
        .unwrap();
        let out = TensorIr::uninit(new_id(), shape.clone(), x.dtype);
        let out_indices = TensorIr::uninit(new_id(), shape, dtype_indices);

        MaxPool1dWithIndicesOpIr {
            x,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            out,
            out_indices,
        }
    }
}

impl AttentionWithLogsumexpOpIr {
    pub fn create(
        query: TensorIr,
        key: TensorIr,
        value: TensorIr,
        options: AttentionOptionsIr,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        let [batch, heads, queries] = [query.shape[0], query.shape[1], query.shape[2]];
        let out = TensorIr::uninit(
            new_id(),
            Shape::new([batch, heads, queries, value.shape[3]]),
            query.dtype,
        );
        // The logsumexp is `f32` whatever the operands: `exp(score − logsumexp)` is where the
        // backward pass's precision is lost.
        let logsumexp = TensorIr::uninit(new_id(), Shape::new([batch, heads, queries]), DType::F32);

        AttentionWithLogsumexpOpIr {
            query,
            key,
            value,
            options,
            out,
            logsumexp,
        }
    }
}

impl AttentionBackwardOpIr {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        query: TensorIr,
        key: TensorIr,
        value: TensorIr,
        out: TensorIr,
        logsumexp: TensorIr,
        out_grad: TensorIr,
        options: AttentionOptionsIr,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        let query_grad = TensorIr::uninit(new_id(), query.shape.clone(), query.dtype);
        let key_grad = TensorIr::uninit(new_id(), key.shape.clone(), key.dtype);
        let value_grad = TensorIr::uninit(new_id(), value.shape.clone(), value.dtype);

        AttentionBackwardOpIr {
            query,
            key,
            value,
            out,
            logsumexp,
            out_grad,
            options,
            query_grad,
            key_grad,
            value_grad,
        }
    }
}

impl MaxPool2dWithIndicesOpIr {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        x: TensorIr,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        ceil_mode: bool,
        dtype_indices: DType,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        let shape = calculate_pool_output_shape(
            &x.shape,
            &kernel_size,
            &stride,
            &padding,
            &dilation,
            ceil_mode,
        )
        .unwrap();
        let out = TensorIr::uninit(new_id(), shape.clone(), x.dtype);
        let out_indices = TensorIr::uninit(new_id(), shape, dtype_indices);

        MaxPool2dWithIndicesOpIr {
            x,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            out,
            out_indices,
        }
    }
}

impl MaxPool3dWithIndicesOpIr {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        x: TensorIr,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool,
        dtype_indices: DType,
        mut new_id: impl FnMut() -> TensorId,
    ) -> Self {
        let shape = calculate_pool_output_shape(
            &x.shape,
            &kernel_size,
            &stride,
            &padding,
            &dilation,
            ceil_mode,
        )
        .unwrap();
        let out = TensorIr::uninit(new_id(), shape.clone(), x.dtype);
        let out_indices = TensorIr::uninit(new_id(), shape, dtype_indices);

        MaxPool3dWithIndicesOpIr {
            x,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            out,
            out_indices,
        }
    }
}

#[cfg(test)]
mod shape_tests {
    use super::*;
    use burn_backend::quantization::QuantStore;

    #[test]
    fn reshape_preserves_concrete_shape() {
        for (source, target) in [
            (Shape::new([2, 3]), Shape::new([3, 1, 2])),
            (Shape::new([2, 0]), Shape::new([2, 1, 0])),
            (Shape::new([2, 0]), Shape::new([0, 2])),
            (Shape::new([0, 3]), Shape::new([1, 0, 3])),
        ] {
            let input = TensorIr::uninit(TensorId::new(1), source, DType::F32);
            let desc = ShapeOpIr::reshape(input.clone(), target.clone(), || TensorId::new(2));

            assert_eq!(desc.input, input);
            assert_eq!(desc.out.shape, target);
            assert_eq!(desc.out.dtype, input.dtype);
            assert_eq!(desc.out.id, TensorId::new(2));
        }
    }

    #[test]
    fn reshape_past_the_packed_axis_packs_innermost() {
        let scheme = QuantScheme::default().with_store(QuantStore::PackedU32(1));
        let input = TensorIr::uninit(TensorId::new(1), Shape::new([4, 8]), DType::QFloat(scheme));

        let desc = ShapeOpIr::reshape(input, Shape::new([32]), || TensorId::new(2));

        let packed_innermost = scheme.with_store(QuantStore::PackedU32(0));
        assert_eq!(desc.out.dtype, DType::QFloat(packed_innermost));
    }

    #[test]
    #[should_panic(expected = "Reshape must preserve the number of elements")]
    fn reshape_rejects_different_element_counts() {
        let input = TensorIr::uninit(TensorId::new(1), Shape::new([2, 3]), DType::F32);
        ShapeOpIr::reshape(input, Shape::new([2, 2]), || TensorId::new(2));
    }

    #[test]
    #[should_panic(expected = "Reshape must preserve the number of elements")]
    fn reshape_rejects_zero_as_copy_dimension() {
        let input = TensorIr::uninit(TensorId::new(1), Shape::new([2, 3]), DType::F32);
        ShapeOpIr::reshape(input, Shape::new([0, 3]), || TensorId::new(2));
    }
}
