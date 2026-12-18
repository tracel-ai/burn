use burn_backend::{
    Backend, DType, TensorData, TensorMetadata, TensorPrimitive,
    ops::{FloatTensorOps, QTensorOps, ReadFuture},
    quantization::QuantizationParametersPrimitive,
    tensor::{Device, FloatTensor, IntTensor, QuantizedTensor},
};
use burn_std::{FloatDType, IntDType, QuantScheme, Shape};

use crate::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, broadcast_shape, unary},
    tensor::AutodiffTensor,
};

/// Which operand of a mixed matmul is the quantized one.
#[derive(Debug, Clone, Copy)]
enum QuantizedSide {
    Lhs,
    Rhs,
}

impl QuantizedSide {
    /// Multiplies on the inner backend, with the quantized operand on this side.
    fn matmul<B: Backend>(
        self,
        float: FloatTensor<B>,
        quantized: QuantizedTensor<B>,
        out_dtype: DType,
    ) -> TensorPrimitive<B> {
        let float = TensorPrimitive::Float(float);
        let quantized = TensorPrimitive::QFloat(quantized);

        match self {
            Self::Lhs => B::q_matmul(quantized, float, out_dtype),
            Self::Rhs => B::q_matmul(float, quantized, out_dtype),
        }
    }
}

/// A product with two frozen operands or a quantized result has no gradient history.
fn detached<B: Backend, C: CheckpointStrategy>(
    output: TensorPrimitive<B>,
) -> TensorPrimitive<Autodiff<B, C>> {
    match output {
        TensorPrimitive::Float(output) => TensorPrimitive::Float(AutodiffTensor::new(output)),
        TensorPrimitive::QFloat(output) => TensorPrimitive::QFloat(output),
    }
}

/// Only the float operand is differentiable. Save the frozen weight in packed form
/// so backward can use the backend's quantized matmul without retaining a dense copy.
fn matmul_quantized<B: Backend, C: CheckpointStrategy>(
    float: AutodiffTensor<B>,
    quantized: QuantizedTensor<B>,
    side: QuantizedSide,
    out_dtype: DType,
) -> TensorPrimitive<Autodiff<B, C>> {
    #[derive(Debug)]
    struct MatmulQuantized;

    impl<B: Backend> Backward<B, 1> for MatmulQuantized {
        type State = (QuantizedTensor<B>, QuantizedSide, Shape);

        fn backward(
            self,
            ops: Ops<Self::State, 1>,
            grads: &mut Gradients,
            _checkpointer: &mut Checkpointer,
        ) {
            let (quantized, side, float_shape) = ops.state;

            unary::<B, _>(ops.parents, ops.node, grads, |grad| {
                let dtype = grad.dtype();
                let grad = side
                    .matmul::<B>(grad, B::q_transpose(quantized), dtype)
                    .tensor();
                broadcast_shape::<B>(grad, &float_shape)
            });
        }
    }

    if matches!(out_dtype, DType::QFloat(_)) {
        return detached::<B, C>(side.matmul::<B>(float.primitive, quantized, out_dtype));
    }

    // Record the cast so backward restores the input dtype after reducing broadcast axes.
    let float = if float.dtype() != out_dtype {
        Autodiff::<B, C>::float_cast(float, out_dtype.into())
    } else {
        float
    };
    let (float, node) = float.into_parts();
    let output = match MatmulQuantized
        .prepare::<C>([node])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => {
            let state = (quantized.clone(), side, float.shape());
            prep.finish(
                state,
                side.matmul::<B>(float, quantized, out_dtype).tensor(),
            )
        }
        OpsKind::UnTracked(prep) => {
            prep.finish(side.matmul::<B>(float, quantized, out_dtype).tensor())
        }
    };

    TensorPrimitive::Float(output)
}

impl<B: Backend, C: CheckpointStrategy> QTensorOps<Self> for Autodiff<B, C> {
    fn q_from_data(data: TensorData, device: &Device<Self>) -> QuantizedTensor<Self> {
        B::q_from_data(data, device)
    }

    fn quantize(
        tensor: FloatTensor<Self>,
        scheme: &QuantScheme,
        qparams: QuantizationParametersPrimitive<Self>,
    ) -> QuantizedTensor<Self> {
        // Quantization detaches: the rounding makes it non-differentiable, so
        // the packed tensor starts a new (grad-free) history. Quantization-aware
        // training would need a straight-through estimator here instead.
        B::quantize(
            tensor.primitive,
            scheme,
            QuantizationParametersPrimitive {
                scales: qparams.scales.primitive,
                coarser: qparams.coarser.map(|coarser| coarser.primitive),
            },
        )
    }

    fn quantize_dynamic(tensor: FloatTensor<Self>, scheme: &QuantScheme) -> QuantizedTensor<Self> {
        B::quantize_dynamic(tensor.primitive, scheme)
    }

    fn dequantize(tensor: QuantizedTensor<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        // A quantized tensor carries no autodiff graph, so its float form is a
        // new leaf that does not require gradients. Ops composing it with
        // tracked tensors (e.g. a LoRA adapter over a frozen quantized base)
        // propagate gradients through the tracked side only.
        AutodiffTensor::new(B::dequantize(tensor, dtype))
    }

    fn q_matmul(
        lhs: TensorPrimitive<Self>,
        rhs: TensorPrimitive<Self>,
        out_dtype: DType,
    ) -> TensorPrimitive<Self> {
        match (lhs, rhs) {
            (TensorPrimitive::Float(lhs), TensorPrimitive::Float(rhs)) => {
                TensorPrimitive::Float(Self::float_matmul(lhs, rhs))
            }
            (TensorPrimitive::Float(lhs), TensorPrimitive::QFloat(rhs)) => {
                matmul_quantized::<B, C>(lhs, rhs, QuantizedSide::Rhs, out_dtype)
            }
            (TensorPrimitive::QFloat(lhs), TensorPrimitive::Float(rhs)) => {
                matmul_quantized::<B, C>(rhs, lhs, QuantizedSide::Lhs, out_dtype)
            }
            (TensorPrimitive::QFloat(lhs), TensorPrimitive::QFloat(rhs)) => {
                detached::<B, C>(B::q_matmul(
                    TensorPrimitive::QFloat(lhs),
                    TensorPrimitive::QFloat(rhs),
                    out_dtype,
                ))
            }
        }
    }

    fn q_to_device(tensor: QuantizedTensor<Self>, device: &Device<Self>) -> QuantizedTensor<Self> {
        B::q_to_device(tensor, device)
    }

    fn q_reshape(tensor: QuantizedTensor<Self>, shape: Shape) -> QuantizedTensor<Self> {
        B::q_reshape(tensor, shape)
    }

    fn q_into_data(tensor: QuantizedTensor<Self>) -> impl ReadFuture<TensorData> {
        B::q_into_data(tensor)
    }

    fn q_swap_dims(
        tensor: QuantizedTensor<Self>,
        dim1: usize,
        dim2: usize,
    ) -> QuantizedTensor<Self> {
        B::q_swap_dims(tensor, dim1, dim2)
    }

    fn q_permute(tensor: QuantizedTensor<Self>, axes: &[usize]) -> QuantizedTensor<Self> {
        B::q_permute(tensor, axes)
    }

    fn q_flip(tensor: QuantizedTensor<Self>, axes: &[usize]) -> QuantizedTensor<Self> {
        B::q_flip(tensor, axes)
    }

    fn q_argmax(tensor: QuantizedTensor<Self>, dim: usize, out_dtype: IntDType) -> IntTensor<Self> {
        B::q_argmax(tensor, dim, out_dtype)
    }

    fn q_argmin(tensor: QuantizedTensor<Self>, dim: usize, out_dtype: IntDType) -> IntTensor<Self> {
        B::q_argmin(tensor, dim, out_dtype)
    }
}
