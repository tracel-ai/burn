use burn_backend::{
    DType, FloatDType, IntDType, Shape, Slice, TensorData, TensorPrimitive,
    ops::QTensorOps,
    quantization::{QuantScheme, QuantizationParametersPrimitive},
    tensor::{FloatTensor, IntTensor, QuantizedTensor},
};
use burn_backend_extension::backend_dispatch;

use crate::{
    BackendTensor, Dispatch, DispatchAutodiffContext, DispatchDevice, DispatchTensor,
    DispatchTensorKind,
};

/// Wraps a concrete backend's `q_matmul` output.
macro_rules! wrap_q_matmul_concrete {
    ($Backend:ident, $output:expr, $autodiff:expr) => {{
        match $output {
            TensorPrimitive::QFloat(output) => TensorPrimitive::QFloat(DispatchTensor {
                kind: DispatchTensorKind::$Backend(BackendTensor::Quantized(output)),
                autodiff: $autodiff,
            }),
            TensorPrimitive::Float(output) => {
                let tensor = DispatchTensor {
                    kind: DispatchTensorKind::$Backend(BackendTensor::Float(output)),
                    autodiff: DispatchAutodiffContext::Disabled,
                };
                #[cfg(feature = "autodiff")]
                let tensor = match $autodiff {
                    DispatchAutodiffContext::Enabled(strategy) => {
                        with_autodiff_backend!(strategy, |AD| {
                            <DispatchTensor as crate::DispatchKindConversion<AD>>::from_backend(
                                BackendTensor::Float(
                                    <AD as burn_backend::AutodiffBackend>::from_inner(tensor),
                                ),
                            )
                        })
                    }
                    DispatchAutodiffContext::Scoped(id, strategy) => {
                        let mut tensor = with_autodiff_backend!(strategy, |AD| {
                            <DispatchTensor as crate::DispatchKindConversion<AD>>::from_backend(
                                BackendTensor::Float(
                                    <AD as burn_backend::AutodiffBackend>::from_inner(tensor),
                                ),
                            )
                        });
                        tensor.autodiff = DispatchAutodiffContext::Scoped(id, strategy);
                        tensor
                    }
                    DispatchAutodiffContext::Disabled => tensor,
                };
                TensorPrimitive::Float(tensor)
            }
        }
    }};
}

#[cfg(feature = "autodiff")]
/// Wraps an `Autodiff<Dispatch>` `q_matmul` output.
macro_rules! wrap_q_matmul_autodiff {
    ($output:expr, $autodiff:expr) => {{
        let __autodiff = $autodiff;
        match $output {
            TensorPrimitive::QFloat(output) => TensorPrimitive::QFloat(DispatchTensor {
                kind: output.kind,
                autodiff: __autodiff,
            }),
            TensorPrimitive::Float(output) => TensorPrimitive::Float(DispatchTensor {
                kind: DispatchTensorKind::autodiff(output),
                autodiff: __autodiff,
            }),
        }
    }};
}

macro_rules! q_matmul_qq_arms {
    ($lhs:expr, $rhs:expr, $autodiff:expr, $out_dtype:expr; $([$Backend:ident, $cfg:meta]),*) => {{
        match ($lhs.kind, $rhs.kind) {
            $(
                #[cfg($cfg)]
                (DispatchTensorKind::$Backend(lhs), DispatchTensorKind::$Backend(rhs)) => {
                    type B = crate::backends::$Backend;
                    let output = B::q_matmul(
                        TensorPrimitive::QFloat(lhs.quantized()),
                        TensorPrimitive::QFloat(rhs.quantized()),
                        $out_dtype,
                    );
                    wrap_q_matmul_concrete!($Backend, output, $autodiff)
                }
            )*
            #[allow(unreachable_patterns)]
            _ => panic!("q_matmul inputs are on different backends"),
        }
    }};
}

macro_rules! q_matmul_fq_arms {
    ($lhs:expr, $rhs:expr, $out_dtype:expr; $([$Backend:ident, $cfg:meta]),*) => {{
        match ($lhs.kind, $rhs.kind) {
            $(
                #[cfg($cfg)]
                (DispatchTensorKind::$Backend(lhs), DispatchTensorKind::$Backend(rhs)) => {
                    type B = crate::backends::$Backend;
                    let output = B::q_matmul(
                        TensorPrimitive::Float(lhs.float()),
                        TensorPrimitive::QFloat(rhs.quantized()),
                        $out_dtype,
                    );
                    wrap_q_matmul_concrete!($Backend, output, DispatchAutodiffContext::Disabled)
                }
            )*
            #[allow(unreachable_patterns)]
            _ => panic!("q_matmul inputs are on different backends"),
        }
    }};
}

macro_rules! q_matmul_qf_arms {
    ($lhs:expr, $rhs:expr, $out_dtype:expr; $([$Backend:ident, $cfg:meta]),*) => {{
        match ($lhs.kind, $rhs.kind) {
            $(
                #[cfg($cfg)]
                (DispatchTensorKind::$Backend(lhs), DispatchTensorKind::$Backend(rhs)) => {
                    type B = crate::backends::$Backend;
                    let output = B::q_matmul(
                        TensorPrimitive::QFloat(lhs.quantized()),
                        TensorPrimitive::Float(rhs.float()),
                        $out_dtype,
                    );
                    wrap_q_matmul_concrete!($Backend, output, DispatchAutodiffContext::Disabled)
                }
            )*
            #[allow(unreachable_patterns)]
            _ => panic!("q_matmul inputs are on different backends"),
        }
    }};
}

#[backend_dispatch]
impl QTensorOps<Self> for Dispatch {
    fn q_from_data(data: TensorData, device: &DispatchDevice) -> QuantizedTensor<Self> {
        B::q_from_data(data, device)
    }

    fn quantize(
        tensor: FloatTensor<Self>,
        scheme: &QuantScheme,
        qparams: QuantizationParametersPrimitive<Self>,
    ) -> QuantizedTensor<Self> {
        B::quantize(tensor, scheme, qparams)
    }

    fn quantize_dynamic(tensor: FloatTensor<Self>, scheme: &QuantScheme) -> QuantizedTensor<Self> {
        B::quantize_dynamic(tensor, scheme)
    }

    fn dequantize(tensor: QuantizedTensor<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        B::dequantize(tensor, dtype)
    }

    #[backend_dispatch(skip)]
    fn q_to_device(
        tensor: QuantizedTensor<Self>,
        device: &DispatchDevice,
    ) -> QuantizedTensor<Self> {
        to_device!(
            Quantized,
            quantized,
            tensor,
            device,
            q_to_device(),
            |inner, device| {
                let data =
                    burn_backend::read_sync(B1::q_into_data(inner)).expect("Should read data");
                B2::q_from_data(data, device)
            }
        )
    }

    fn q_reshape(tensor: QuantizedTensor<Self>, shape: Shape) -> QuantizedTensor<Self> {
        B::q_reshape(tensor, shape)
    }

    // A concrete type, so that a build with no backend, whose body is never reached, still has one.
    #[allow(refining_impl_trait)]
    fn q_into_data(tensor: QuantizedTensor<Self>) -> crate::backend::BoxedRead<TensorData> {
        alloc::boxed::Box::pin(B::q_into_data(tensor))
    }

    fn q_expand(tensor: QuantizedTensor<Self>, shape: Shape) -> QuantizedTensor<Self> {
        B::q_expand(tensor, shape)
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

    fn q_select(
        tensor: QuantizedTensor<Self>,
        dim: usize,
        indices: IntTensor<Self>,
    ) -> QuantizedTensor<Self> {
        B::q_select(tensor, dim, indices)
    }

    fn q_slice(tensor: QuantizedTensor<Self>, slices: &[Slice]) -> QuantizedTensor<Self> {
        B::q_slice(tensor, slices)
    }

    fn q_gather(
        dim: usize,
        tensor: QuantizedTensor<Self>,
        indices: IntTensor<Self>,
    ) -> QuantizedTensor<Self> {
        B::q_gather(dim, tensor, indices)
    }

    fn q_argmax(tensor: QuantizedTensor<Self>, dim: usize, out_dtype: IntDType) -> IntTensor<Self> {
        B::q_argmax(tensor, dim, out_dtype)
    }

    fn q_argmin(tensor: QuantizedTensor<Self>, dim: usize, out_dtype: IntDType) -> IntTensor<Self> {
        B::q_argmin(tensor, dim, out_dtype)
    }

    #[backend_dispatch(skip)]
    fn q_matmul(
        lhs: TensorPrimitive<Self>,
        rhs: TensorPrimitive<Self>,
        out_dtype: DType,
    ) -> TensorPrimitive<Self> {
        match (lhs, rhs) {
            (TensorPrimitive::QFloat(lhs), TensorPrimitive::QFloat(rhs)) => {
                let autodiff = lhs.autodiff.merge(rhs.autodiff);
                // With no float input, the first tensor is the routing tensor.
                backend_list!(q_matmul_qq_arms, lhs, rhs, autodiff, out_dtype)
            }
            (TensorPrimitive::Float(lhs), TensorPrimitive::QFloat(rhs)) => {
                let autodiff = lhs.autodiff.merge(rhs.autodiff);
                match autodiff {
                    DispatchAutodiffContext::Disabled => {
                        backend_list!(q_matmul_fq_arms, lhs, rhs, out_dtype)
                    }
                    #[cfg(feature = "autodiff")]
                    DispatchAutodiffContext::Enabled(strategy)
                    | DispatchAutodiffContext::Scoped(_, strategy) => {
                        with_autodiff_backend!(strategy, |AD| {
                            let lhs = lhs.into_autodiff_backend::<AD>().float();
                            let rhs = rhs.into_autodiff_backend::<AD>().quantized();
                            let output = AD::q_matmul(
                                TensorPrimitive::Float(lhs),
                                TensorPrimitive::QFloat(rhs),
                                out_dtype,
                            );
                            wrap_q_matmul_autodiff!(output, autodiff)
                        })
                    }
                    #[cfg(not(feature = "autodiff"))]
                    DispatchAutodiffContext::Enabled(_) | DispatchAutodiffContext::Scoped(_, _) => {
                        panic!("autodiff context requires the `autodiff` feature")
                    }
                }
            }
            (TensorPrimitive::QFloat(lhs), TensorPrimitive::Float(rhs)) => {
                let autodiff = lhs.autodiff.merge(rhs.autodiff);
                match autodiff {
                    DispatchAutodiffContext::Disabled => {
                        backend_list!(q_matmul_qf_arms, lhs, rhs, out_dtype)
                    }
                    #[cfg(feature = "autodiff")]
                    DispatchAutodiffContext::Enabled(strategy)
                    | DispatchAutodiffContext::Scoped(_, strategy) => {
                        with_autodiff_backend!(strategy, |AD| {
                            let rhs = rhs.into_autodiff_backend::<AD>().float();
                            let lhs = lhs.into_autodiff_backend::<AD>().quantized();
                            let output = AD::q_matmul(
                                TensorPrimitive::QFloat(lhs),
                                TensorPrimitive::Float(rhs),
                                out_dtype,
                            );
                            wrap_q_matmul_autodiff!(output, autodiff)
                        })
                    }
                    #[cfg(not(feature = "autodiff"))]
                    DispatchAutodiffContext::Enabled(_) | DispatchAutodiffContext::Scoped(_, _) => {
                        panic!("autodiff context requires the `autodiff` feature")
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}
