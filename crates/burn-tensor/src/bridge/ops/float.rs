use alloc::boxed::Box;
use alloc::vec::Vec;
use burn_backend::Backend;
use burn_backend::{
    AutodiffBackend, Distribution, Scalar, TensorData, TensorMetadata, TensorPrimitive,
    distributed::ReduceOperation,
    ops::{
        BoolTensorOps, CollectiveOps, FloatTensorOps, IntTensorOps, QTensorOps, ReadFuture,
        TransactionPrimitive,
    },
    quantization::QuantPropagation,
};
use burn_dispatch::Dispatch;
use burn_std::{DType, IndexingUpdateOp, IntDType, PadMode, Shape, Slice};
use core::pin::Pin;

use crate::{
    Device, Float,
    bridge::{BasicAutodiffOps, BasicOps, FloatMathOps, Numeric, Ordered, TransactionOp},
    ops::{BridgeKind, BridgeTensor},
};

fn from_q_primitive(prim: TensorPrimitive<Dispatch>) -> BridgeTensor {
    match prim {
        TensorPrimitive::Float(out) => BridgeTensor::float(out),
        TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
    }
}

fn quantized_matmul(
    lhs: TensorPrimitive<Dispatch>,
    rhs: TensorPrimitive<Dispatch>,
) -> BridgeTensor {
    let settings = burn_backend::get_or_init_device_settings::<Dispatch>(&lhs.device());
    let out_dtype = match (settings.quantization.propagation, &lhs, &rhs) {
        (QuantPropagation::Propagate, _, TensorPrimitive::QFloat(t))
        | (QuantPropagation::Propagate, TensorPrimitive::QFloat(t), _) => t.dtype(),
        (_, TensorPrimitive::Float(t), _) | (_, _, TensorPrimitive::Float(t)) => t.dtype(),
        _ => settings.float_dtype.into(),
    };
    from_q_primitive(Dispatch::q_matmul(lhs, rhs, out_dtype))
}

macro_rules! q_bin_ops {
    ($lhs:ident, $rhs:ident, $op:ident, $q_op:ident) => {{
        let (lkind, lhs) = $lhs.into_parts();
        let (rkind, rhs) = $rhs.into_parts();
        match (lkind, rkind) {
            (BridgeKind::Float, BridgeKind::Float) => BridgeTensor::float(Dispatch::$op(lhs, rhs)),
            (BridgeKind::QFloat, BridgeKind::QFloat) => from_q_primitive(Dispatch::$q_op(lhs, rhs)),
            (BridgeKind::QFloat, BridgeKind::Float) => {
                let dtype = rhs.dtype();
                BridgeTensor::float(Dispatch::$op(Dispatch::dequantize(lhs, dtype.into()), rhs))
            }
            (BridgeKind::Float, BridgeKind::QFloat) => {
                let dtype = lhs.dtype();
                BridgeTensor::float(Dispatch::$op(lhs, Dispatch::dequantize(rhs, dtype.into())))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }};
}
impl TransactionOp for Float {
    fn register_transaction(tr: &mut TransactionPrimitive<Dispatch>, tensor: BridgeTensor) {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => tr.register_float(TensorPrimitive::Float(tensor)),
            _ => panic!("Should be Float primitive kind"),
        }
    }
}

impl BasicOps for Float {
    fn empty(shape: Shape, device: &Device, dtype: DType) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_empty(
            shape,
            device.as_dispatch(),
            dtype.into(),
        ))
    }

    fn zeros(shape: Shape, device: &Device, dtype: DType) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_zeros(
            shape,
            device.as_dispatch(),
            dtype.into(),
        ))
    }
    fn ones(shape: Shape, device: &Device, dtype: DType) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_ones(
            shape,
            device.as_dispatch(),
            dtype.into(),
        ))
    }

    fn full(shape: Shape, fill_value: Scalar, device: &Device, dtype: DType) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_full(
            shape,
            fill_value,
            device.as_dispatch(),
            dtype.into(),
        ))
    }

    fn reshape(tensor: BridgeTensor, shape: Shape) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_reshape(tensor, shape)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_reshape(tensor, shape)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn transpose(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_transpose(tensor)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_transpose(tensor)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn swap_dims(tensor: BridgeTensor, dim1: usize, dim2: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_swap_dims(tensor, dim1, dim2)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_swap_dims(tensor, dim1, dim2)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn slice(tensor: BridgeTensor, slices: &[Slice]) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_slice(tensor, slices)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_slice(tensor, slices)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn slice_assign(tensor: BridgeTensor, slices: &[Slice], value: BridgeTensor) -> BridgeTensor {
        // Slice assign is ambiguous for QFloat, so both operands are dequantized first.
        BridgeTensor::float(Dispatch::float_slice_assign(
            tensor.into_float(),
            slices,
            value.into_float(),
        ))
    }

    fn select(tensor: BridgeTensor, dim: usize, indices: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                BridgeTensor::float(Dispatch::float_select(tensor, dim, indices.into()))
            }
            BridgeKind::QFloat => {
                BridgeTensor::qfloat(Dispatch::q_select(tensor, dim, indices.into()))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn select_assign(
        tensor: BridgeTensor,
        dim: usize,
        indices: BridgeTensor,
        values: BridgeTensor,
        update: IndexingUpdateOp,
    ) -> BridgeTensor {
        // Select assign is ambiguous for QFloat
        BridgeTensor::float(Dispatch::float_select_assign(
            tensor.into_float(),
            dim,
            indices.into(),
            values.into_float(),
            update,
        ))
    }

    fn mask_where(tensor: BridgeTensor, mask: BridgeTensor, source: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_mask_where(
            tensor.into_float(),
            mask.into(),
            source.into_float(),
        ))
    }

    fn mask_fill(tensor: BridgeTensor, mask: BridgeTensor, value: Scalar) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_mask_fill(
            tensor.into_float(),
            mask.into(),
            value,
        ))
    }

    async fn mask_select(tensor: BridgeTensor, mask: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                BridgeTensor::float(Dispatch::float_mask_select(tensor, mask.into()).await)
            }
            BridgeKind::QFloat => {
                // Preserve the quantized kind by composing `argwhere` + `q_select` on the
                // quantized primitive, mirroring the default backend op (there is no
                // `q_mask_select`). Using `into_float` here would silently drop quantization.
                let out_dtype = mask.device_settings().int_dtype;
                let n = mask.shape().num_elements();
                let mask = Dispatch::bool_reshape(mask.into(), Shape::new([n]));
                let indices = Dispatch::bool_argwhere(mask, out_dtype).await; // [count, 1]
                let count = indices.shape()[0];
                let indices = Dispatch::int_reshape(indices, Shape::new([count])); // squeeze
                let tensor = Dispatch::q_reshape(tensor, Shape::new([n]));
                BridgeTensor::qfloat(Dispatch::q_select(tensor, 0, indices))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn gather(dim: usize, tensor: BridgeTensor, indices: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                BridgeTensor::float(Dispatch::float_gather(dim, tensor, indices.into()))
            }
            BridgeKind::QFloat => {
                BridgeTensor::qfloat(Dispatch::q_gather(dim, tensor, indices.into()))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn scatter(
        dim: usize,
        tensor: BridgeTensor,
        indices: BridgeTensor,
        values: BridgeTensor,
        update: IndexingUpdateOp,
    ) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_scatter(
            dim,
            tensor.into_float(),
            indices.into(),
            values.into_float(),
            update,
        ))
    }

    fn scatter_nd(
        data: BridgeTensor,
        indices: BridgeTensor,
        values: BridgeTensor,
        reduction: IndexingUpdateOp,
    ) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_scatter_nd(
            data.into_float(),
            indices.into(),
            values.into_float(),
            reduction,
        ))
    }

    fn gather_nd(data: BridgeTensor, indices: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_gather_nd(data.into_float(), indices.into()))
    }

    fn device(tensor: &BridgeTensor) -> Device {
        let (kind, tensor) = tensor.as_parts();
        match kind {
            BridgeKind::Float => Device::new(tensor.device()),
            BridgeKind::QFloat => Device::new(tensor.device()),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn to_device(tensor: BridgeTensor, device: &Device) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                BridgeTensor::float(Dispatch::float_to_device(tensor, device.as_dispatch()))
            }
            BridgeKind::QFloat => {
                BridgeTensor::qfloat(Dispatch::q_to_device(tensor, device.as_dispatch()))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn into_data_async(tensor: BridgeTensor) -> Pin<Box<dyn ReadFuture<TensorData>>> {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => Dispatch::float_into_data(tensor),
            BridgeKind::QFloat => Dispatch::q_into_data(tensor),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn from_data(data: TensorData, device: &Device, dtype: DType) -> BridgeTensor {
        if matches!(data.dtype(), DType::QFloat(_)) {
            // When the source is QFloat, there is no conversion path possible.
            BridgeTensor::qfloat(Dispatch::q_from_data(data, device.as_dispatch()))
        } else if dtype.is_float() {
            BridgeTensor::float(Dispatch::float_from_data(
                data.convert_dtype(dtype),
                device.as_dispatch(),
            ))
        } else {
            panic!("Expected float dtype, got {dtype:?}")
        }
    }

    fn repeat_dim(tensor: BridgeTensor, dim: usize, times: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                BridgeTensor::float(Dispatch::float_repeat_dim(tensor, dim, times))
            }
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_repeat_dim(tensor, dim, times)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn cat(vectors: Vec<BridgeTensor>, dim: usize) -> BridgeTensor {
        match vectors.first().unwrap().kind() {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_cat(
                BridgeTensor::into_dispatch_vec(vectors),
                dim,
            )),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_cat(
                BridgeTensor::into_dispatch_vec(vectors),
                dim,
            )),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn equal(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_equal(lhs, rhs.into_float(), bool_dtype))
    }

    fn not_equal(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_not_equal(lhs, rhs.into_float(), bool_dtype))
    }

    fn equal_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_equal_elem(lhs, rhs, bool_dtype))
    }

    fn not_equal_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_not_equal_elem(lhs, rhs, bool_dtype))
    }

    fn any(tensor: BridgeTensor) -> BridgeTensor {
        let bool_dtype = tensor.device_settings().bool_dtype;
        let tensor = tensor.into_float();
        BridgeTensor::bool(Dispatch::float_any(tensor, bool_dtype))
    }

    fn any_dim(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let bool_dtype = tensor.device_settings().bool_dtype;
        let tensor = tensor.into_float();
        BridgeTensor::bool(Dispatch::float_any_dim(tensor, dim, bool_dtype))
    }

    fn all(tensor: BridgeTensor) -> BridgeTensor {
        let bool_dtype = tensor.device_settings().bool_dtype;
        let tensor = tensor.into_float();
        BridgeTensor::bool(Dispatch::float_all(tensor, bool_dtype))
    }

    fn all_dim(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let bool_dtype = tensor.device_settings().bool_dtype;
        let tensor = tensor.into_float();
        BridgeTensor::bool(Dispatch::float_all_dim(tensor, dim, bool_dtype))
    }

    fn permute(tensor: BridgeTensor, axes: &[usize]) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_permute(tensor, axes)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_permute(tensor, axes)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn expand(tensor: BridgeTensor, shape: Shape) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_expand(tensor.into_float(), shape))
    }

    fn flip(tensor: BridgeTensor, axes: &[usize]) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_flip(tensor, axes)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_flip(tensor, axes)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn unfold(tensor: BridgeTensor, dim: usize, size: usize, step: usize) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_unfold(tensor.into_float(), dim, size, step))
    }

    fn all_gather(tensors: Vec<BridgeTensor>, dim: usize) -> Vec<BridgeTensor> {
        match tensors.first().unwrap().kind() {
            BridgeKind::Float => BridgeTensor::floats(Dispatch::float_all_gather(
                BridgeTensor::into_dispatch_vec(tensors),
                dim,
            )),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn all_to_all(
        tensors: Vec<BridgeTensor>,
        split_dim: usize,
        concat_dim: usize,
    ) -> Vec<BridgeTensor> {
        match tensors.first().unwrap().kind() {
            BridgeKind::Float => BridgeTensor::floats(Dispatch::float_all_to_all(
                BridgeTensor::into_dispatch_vec(tensors),
                split_dim,
                concat_dim,
            )),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn broadcast(tensor: BridgeTensor, devices: &[Device]) -> Vec<BridgeTensor> {
        match tensor.kind() {
            BridgeKind::Float => BridgeTensor::floats(Dispatch::float_broadcast(
                tensor.into(),
                &Device::as_dispatch_vec(devices),
            )),
            _ => panic!("Should be Float primitive kind"),
        }
    }
}

impl Numeric for Float {
    fn pad(tensor: BridgeTensor, padding: &[(usize, usize)], mode: PadMode) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_pad(tensor.into_float(), padding, mode))
    }

    fn add(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        q_bin_ops!(lhs, rhs, float_add, q_add)
    }

    fn add_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let (kind, lhs) = lhs.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_add_scalar(lhs, rhs)),
            BridgeKind::QFloat => match Dispatch::q_add_scalar(lhs, rhs) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn sub(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        q_bin_ops!(lhs, rhs, float_sub, q_sub)
    }

    fn sub_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let (kind, lhs) = lhs.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_sub_scalar(lhs, rhs)),
            BridgeKind::QFloat => match Dispatch::q_sub_scalar(lhs, rhs) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn div(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        q_bin_ops!(lhs, rhs, float_div, q_div)
    }

    fn div_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let (kind, lhs) = lhs.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_div_scalar(lhs, rhs)),
            BridgeKind::QFloat => match Dispatch::q_div_scalar(lhs, rhs) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }
    fn remainder(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_remainder(
            lhs.into_float(),
            rhs.into_float(),
        ))
    }

    fn remainder_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_remainder_scalar(lhs.into_float(), rhs))
    }

    fn mul(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        q_bin_ops!(lhs, rhs, float_mul, q_mul)
    }

    fn mul_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let (kind, lhs) = lhs.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_mul_scalar(lhs, rhs)),
            BridgeKind::QFloat => match Dispatch::q_mul_scalar(lhs, rhs) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }
    fn neg(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_neg(tensor)),
            BridgeKind::QFloat => match Dispatch::q_neg(tensor) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn sum(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_sum(tensor)),
            BridgeKind::QFloat => match Dispatch::q_sum(tensor) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn sum_dim(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_sum_dim(tensor, dim)),
            BridgeKind::QFloat => match Dispatch::q_sum_dim(tensor, dim) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn sum_dims(tensor: BridgeTensor, dims: &[usize]) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_sum_dims(tensor, dims)),
            // Quantized reductions have no multi-dimension form; one at a time.
            BridgeKind::QFloat => dims
                .iter()
                .fold(BridgeTensor::qfloat(tensor), |tensor, &dim| {
                    Self::sum_dim(tensor, dim)
                }),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn prod(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_prod(tensor)),
            BridgeKind::QFloat => match Dispatch::q_prod(tensor) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn prod_dim(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_prod_dim(tensor, dim)),
            BridgeKind::QFloat => match Dispatch::q_prod_dim(tensor, dim) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn mean(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_mean(tensor)),
            BridgeKind::QFloat => match Dispatch::q_mean(tensor) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn mean_dim(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_mean_dim(tensor, dim)),
            BridgeKind::QFloat => match Dispatch::q_mean_dim(tensor, dim) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn cumsum(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_cumsum(tensor, dim)),
            BridgeKind::QFloat => match Dispatch::q_cumsum(tensor, dim) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn cumprod(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_cumprod(tensor, dim)),
            BridgeKind::QFloat => match Dispatch::q_cumprod(tensor, dim) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn abs(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_abs(tensor)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_abs(tensor)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn powi(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        q_bin_ops!(lhs, rhs, float_powf, q_powf)
    }

    fn powi_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let (kind, lhs) = lhs.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_powi_scalar(lhs, rhs)),
            BridgeKind::QFloat => match Dispatch::q_powi_scalar(lhs, rhs) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn random(
        shape: Shape,
        distribution: Distribution,
        device: &Device,
        dtype: DType,
    ) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_random(
            shape,
            distribution,
            device.as_dispatch(),
            dtype.into(),
            Dispatch::next_random_key(device.as_dispatch()),
        ))
    }

    fn sign(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_sign(tensor.into_float()))
    }

    /// Applies the matrix multiplication operation.
    ///
    /// `C = AB`
    ///
    /// # Panics
    ///
    /// If the two tensors don't have a compatible shape.
    fn matmul(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        let (lkind, lhs) = lhs.into_parts();
        let (rkind, rhs) = rhs.into_parts();
        match (lkind, rkind) {
            (BridgeKind::Float, BridgeKind::Float) => {
                BridgeTensor::float(Dispatch::float_matmul(lhs, rhs))
            }
            (BridgeKind::Float, BridgeKind::QFloat) => {
                quantized_matmul(TensorPrimitive::Float(lhs), TensorPrimitive::QFloat(rhs))
            }
            (BridgeKind::QFloat, BridgeKind::Float) => {
                quantized_matmul(TensorPrimitive::QFloat(lhs), TensorPrimitive::Float(rhs))
            }
            (BridgeKind::QFloat, BridgeKind::QFloat) => {
                quantized_matmul(TensorPrimitive::QFloat(lhs), TensorPrimitive::QFloat(rhs))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn all_reduce(tensors: Vec<BridgeTensor>, op: ReduceOperation) -> Vec<BridgeTensor> {
        match tensors.first().unwrap().kind() {
            BridgeKind::Float => BridgeTensor::floats(Dispatch::float_all_reduce(
                BridgeTensor::into_dispatch_vec(tensors),
                op,
            )),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn reduce_scatter(
        tensors: Vec<BridgeTensor>,
        dim: usize,
        op: ReduceOperation,
    ) -> Vec<BridgeTensor> {
        match tensors.first().unwrap().kind() {
            BridgeKind::Float => BridgeTensor::floats(Dispatch::float_reduce_scatter(
                BridgeTensor::into_dispatch_vec(tensors),
                dim,
                op,
            )),
            _ => panic!("Should be Float primitive kind"),
        }
    }
}
impl Ordered for Float {
    fn sort(tensor: BridgeTensor, dim: usize, descending: bool) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_sort(tensor, dim, descending)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_sort(tensor, dim, descending)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn sort_with_indices(
        tensor: BridgeTensor,
        dim: usize,
        descending: bool,
        indices_dtype: IntDType,
    ) -> (BridgeTensor, BridgeTensor) {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                let (values, indices) =
                    Dispatch::float_sort_with_indices(tensor, dim, descending, indices_dtype);
                (BridgeTensor::float(values), BridgeTensor::int(indices))
            }
            BridgeKind::QFloat => {
                let (values, indices) =
                    Dispatch::q_sort_with_indices(tensor, dim, descending, indices_dtype);
                (BridgeTensor::qfloat(values), BridgeTensor::int(indices))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn argsort(
        tensor: BridgeTensor,
        dim: usize,
        descending: bool,
        indices_dtype: IntDType,
    ) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::int(Dispatch::float_argsort(
                tensor,
                dim,
                descending,
                indices_dtype,
            )),
            BridgeKind::QFloat => {
                BridgeTensor::int(Dispatch::q_argsort(tensor, dim, descending, indices_dtype))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn cummin(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_cummin(tensor, dim)),
            BridgeKind::QFloat => match Dispatch::q_cummin(tensor, dim) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn cummax(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_cummax(tensor, dim)),
            BridgeKind::QFloat => match Dispatch::q_cummax(tensor, dim) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn greater(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_greater(lhs, rhs.into_float(), bool_dtype))
    }

    fn greater_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_greater_elem(lhs, rhs, bool_dtype))
    }

    fn greater_equal(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_greater_equal(
            lhs,
            rhs.into_float(),
            bool_dtype,
        ))
    }

    fn greater_equal_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_greater_equal_elem(lhs, rhs, bool_dtype))
    }

    fn lower(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_lower(lhs, rhs.into_float(), bool_dtype))
    }

    fn lower_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_lower_elem(lhs, rhs, bool_dtype))
    }

    fn lower_equal(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_lower_equal(
            lhs,
            rhs.into_float(),
            bool_dtype,
        ))
    }

    fn lower_equal_scalar(lhs: BridgeTensor, rhs: Scalar) -> BridgeTensor {
        let bool_dtype = lhs.device_settings().bool_dtype;
        let lhs = lhs.into_float();
        BridgeTensor::bool(Dispatch::float_lower_equal_elem(lhs, rhs, bool_dtype))
    }

    fn argmax(tensor: BridgeTensor, dim: usize, indices_dtype: IntDType) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                BridgeTensor::int(Dispatch::float_argmax(tensor, dim, indices_dtype))
            }
            BridgeKind::QFloat => BridgeTensor::int(Dispatch::q_argmax(tensor, dim, indices_dtype)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn argtopk(
        tensor: BridgeTensor,
        dim: usize,
        k: usize,
        indices_dtype: IntDType,
    ) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                BridgeTensor::int(Dispatch::float_argtopk(tensor, dim, k, indices_dtype))
            }
            BridgeKind::QFloat => {
                BridgeTensor::int(Dispatch::q_argtopk(tensor, dim, k, indices_dtype))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn argmin(tensor: BridgeTensor, dim: usize, indices_dtype: IntDType) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                BridgeTensor::int(Dispatch::float_argmin(tensor, dim, indices_dtype))
            }
            BridgeKind::QFloat => BridgeTensor::int(Dispatch::q_argmin(tensor, dim, indices_dtype)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn max(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_max(tensor)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_max(tensor)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn max_dim(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_max_dim(tensor, dim)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_max_dim(tensor, dim)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn topk(tensor: BridgeTensor, dim: usize, k: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_topk(tensor, dim, k)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_topk(tensor, dim, k)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn topk_with_indices(
        tensor: BridgeTensor,
        dim: usize,
        k: usize,
        indices_dtype: IntDType,
    ) -> (BridgeTensor, BridgeTensor) {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                let (values, indices) =
                    Dispatch::float_topk_with_indices(tensor, dim, k, indices_dtype);
                (BridgeTensor::float(values), BridgeTensor::int(indices))
            }
            BridgeKind::QFloat => {
                let (values, indices) =
                    Dispatch::q_topk_with_indices(tensor, dim, k, indices_dtype);
                (BridgeTensor::qfloat(values), BridgeTensor::int(indices))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn max_dim_with_indices(
        tensor: BridgeTensor,
        dim: usize,
        indices_dtype: IntDType,
    ) -> (BridgeTensor, BridgeTensor) {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                let (values, indices) =
                    Dispatch::float_max_dim_with_indices(tensor, dim, indices_dtype);
                (BridgeTensor::float(values), BridgeTensor::int(indices))
            }
            BridgeKind::QFloat => {
                let (values, indices) =
                    Dispatch::q_max_dim_with_indices(tensor, dim, indices_dtype);
                (BridgeTensor::qfloat(values), BridgeTensor::int(indices))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn min(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_min(tensor)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_min(tensor)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn min_dim(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_min_dim(tensor, dim)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_min_dim(tensor, dim)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn min_dim_with_indices(
        tensor: BridgeTensor,
        dim: usize,
        indices_dtype: IntDType,
    ) -> (BridgeTensor, BridgeTensor) {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => {
                let (values, indices) =
                    Dispatch::float_min_dim_with_indices(tensor, dim, indices_dtype);
                (BridgeTensor::float(values), BridgeTensor::int(indices))
            }
            BridgeKind::QFloat => {
                let (values, indices) =
                    Dispatch::q_min_dim_with_indices(tensor, dim, indices_dtype);
                (BridgeTensor::qfloat(values), BridgeTensor::int(indices))
            }
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn clamp(tensor: BridgeTensor, min: Scalar, max: Scalar) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_clamp(tensor, min, max)),
            BridgeKind::QFloat => match Dispatch::q_clamp(tensor, min, max) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn clamp_min(tensor: BridgeTensor, min: Scalar) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_clamp_min(tensor, min)),
            BridgeKind::QFloat => match Dispatch::q_clamp_min(tensor, min) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn clamp_max(tensor: BridgeTensor, max: Scalar) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_clamp_max(tensor, max)),
            BridgeKind::QFloat => match Dispatch::q_clamp_max(tensor, max) {
                TensorPrimitive::Float(out) => BridgeTensor::float(out),
                TensorPrimitive::QFloat(out) => BridgeTensor::qfloat(out),
            },
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn max_abs(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_max_abs(tensor)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_max_abs(tensor)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn max_abs_dim(tensor: BridgeTensor, dim: usize) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::float_max_abs_dim(tensor, dim)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_max_abs_dim(tensor, dim)),
            _ => panic!("Should be Float primitive kind"),
        }
    }
}

impl FloatMathOps for Float {
    fn square(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_powi_scalar(tensor.into_float(), 2.into()))
    }
    fn sqrt(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_sqrt(tensor.into_float()))
    }
    fn cos(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_cos(tensor.into_float()))
    }

    fn sin(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_sin(tensor.into_float()))
    }

    fn tan(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_tan(tensor.into_float()))
    }

    fn cosh(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_cosh(tensor.into_float()))
    }

    fn sinh(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_sinh(tensor.into_float()))
    }

    fn tanh(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_tanh(tensor.into_float()))
    }

    fn acos(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_acos(tensor.into_float()))
    }

    fn acosh(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_acosh(tensor.into_float()))
    }

    fn asin(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_asin(tensor.into_float()))
    }

    fn asinh(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_asinh(tensor.into_float()))
    }

    fn atan(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_atan(tensor.into_float()))
    }

    fn atanh(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_atanh(tensor.into_float()))
    }

    fn atan2(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_atan2(lhs.into_float(), rhs.into_float()))
    }

    fn exp(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_exp(tensor.into_float()))
    }

    fn log(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_log(tensor.into_float()))
    }

    fn log1p(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_log1p(tensor.into_float()))
    }

    fn expm1(tensor: BridgeTensor) -> BridgeTensor {
        BridgeTensor::float(Dispatch::float_expm1(tensor.into_float()))
    }
}

impl BasicAutodiffOps for Float {
    fn inner(tensor: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = tensor.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::inner(tensor)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_inner(tensor)),
            _ => panic!("Should be Float primitive kind"),
        }
    }

    fn from_inner(inner: BridgeTensor) -> BridgeTensor {
        let (kind, tensor) = inner.into_parts();
        match kind {
            BridgeKind::Float => BridgeTensor::float(Dispatch::from_inner(tensor)),
            BridgeKind::QFloat => BridgeTensor::qfloat(Dispatch::q_from_inner(tensor)),
            _ => panic!("Should be Float primitive kind"),
        }
    }
}
