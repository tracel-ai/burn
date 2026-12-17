use burn_backend::ops::ReadFuture;
use burn_backend::{
    DType, FloatDType, Shape, Slice, TensorData, TensorPrimitive,
    ops::{FloatTensorOps, QTensorOps},
    quantization::{QuantScheme, QuantizationParametersPrimitive, compute_dynamic_q_params},
    tensor::{Device, FloatTensor, IntTensor, QuantizedTensor},
};
use burn_ir::{
    DequantizeOpIr, FloatOperationIr, MatmulOpIr, OperationIr, OperationOutput,
    QuantizationParametersIr, QuantizeOpIr, QuantizeParamsIr,
};

use crate::{BackendRouter, RouterChannel, RouterClient, RouterTensor};

impl<R: RouterChannel> BackendRouter<R> {
    fn register_quantize(
        tensor: FloatTensor<Self>,
        scheme: &QuantScheme,
        qparams: QuantizeParamsIr,
    ) -> QuantizedTensor<Self> {
        let client = tensor.client.clone();
        let desc = QuantizeOpIr::create(tensor.into_ir(), qparams, *scheme, || {
            client.create_empty_handle()
        });

        client
            .register(OperationIr::Float(
                desc.tensor.dtype,
                FloatOperationIr::Quantize(desc),
            ))
            .output()
    }
}

// A quantized tensor routes as a float one: its IR carries the `QFloat` dtype the server reads.
impl<R: RouterChannel> QTensorOps<Self> for BackendRouter<R> {
    fn q_from_data(data: TensorData, device: &Device<Self>) -> QuantizedTensor<Self> {
        Self::float_from_data(data, device)
    }

    fn quantize(
        tensor: FloatTensor<Self>,
        scheme: &QuantScheme,
        qparams: QuantizationParametersPrimitive<Self>,
    ) -> QuantizedTensor<Self> {
        let qparams = QuantizationParametersIr {
            scales: qparams.scales.into_ir(),
            coarser: qparams.coarser.map(RouterTensor::into_ir),
        };
        Self::register_quantize(tensor, scheme, QuantizeParamsIr::Explicit(qparams))
    }

    fn quantize_dynamic(tensor: FloatTensor<Self>, scheme: &QuantScheme) -> QuantizedTensor<Self> {
        if R::requires_shared_calibration(&tensor, scheme) {
            let params = compute_dynamic_q_params::<Self>(scheme, tensor.clone());
            return Self::quantize(tensor, scheme, params);
        }
        Self::register_quantize(tensor, scheme, QuantizeParamsIr::Dynamic)
    }

    fn dequantize(tensor: QuantizedTensor<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        let client = tensor.client.clone();
        let dtype = dtype.into();
        let desc = DequantizeOpIr::create(tensor.into_ir(), dtype, || client.create_empty_handle());

        client
            .register(OperationIr::Float(
                dtype,
                FloatOperationIr::Dequantize(desc),
            ))
            .output()
    }

    fn q_to_device(tensor: QuantizedTensor<Self>, device: &Device<Self>) -> QuantizedTensor<Self> {
        Self::float_to_device(tensor, device)
    }

    fn q_reshape(tensor: QuantizedTensor<Self>, shape: Shape) -> QuantizedTensor<Self> {
        Self::float_reshape(tensor, shape)
    }

    fn q_into_data(tensor: QuantizedTensor<Self>) -> impl ReadFuture<TensorData> {
        tensor.into_data()
    }

    fn q_swap_dims(
        tensor: QuantizedTensor<Self>,
        dim1: usize,
        dim2: usize,
    ) -> QuantizedTensor<Self> {
        Self::float_swap_dims(tensor, dim1, dim2)
    }

    fn q_permute(tensor: QuantizedTensor<Self>, axes: &[usize]) -> QuantizedTensor<Self> {
        Self::float_permute(tensor, axes)
    }

    fn q_flip(tensor: QuantizedTensor<Self>, axes: &[usize]) -> QuantizedTensor<Self> {
        Self::float_flip(tensor, axes)
    }

    fn q_gather(
        dim: usize,
        tensor: QuantizedTensor<Self>,
        indices: IntTensor<Self>,
    ) -> QuantizedTensor<Self> {
        Self::float_gather(dim, tensor, indices)
    }

    fn q_select(
        tensor: QuantizedTensor<Self>,
        dim: usize,
        indices: IntTensor<Self>,
    ) -> QuantizedTensor<Self> {
        Self::float_select(tensor, dim, indices)
    }

    fn q_slice(tensor: QuantizedTensor<Self>, slices: &[Slice]) -> QuantizedTensor<Self> {
        Self::float_slice(tensor, slices)
    }

    fn q_expand(tensor: QuantizedTensor<Self>, shape: Shape) -> QuantizedTensor<Self> {
        Self::float_expand(tensor, shape)
    }

    fn q_matmul(
        lhs: TensorPrimitive<Self>,
        rhs: TensorPrimitive<Self>,
        out_dtype: DType,
    ) -> TensorPrimitive<Self> {
        let [lhs, rhs] = [lhs, rhs].map(|operand| match operand {
            TensorPrimitive::Float(tensor) | TensorPrimitive::QFloat(tensor) => tensor,
        });

        let client = lhs.client.clone();
        let desc = MatmulOpIr::create_mixed(lhs.into_ir(), rhs.into_ir(), out_dtype, || {
            client.create_empty_handle()
        });

        let out = client
            .register(OperationIr::Float(
                out_dtype,
                FloatOperationIr::Matmul(desc),
            ))
            .output();
        match out_dtype {
            DType::QFloat(_) => TensorPrimitive::QFloat(out),
            _ => TensorPrimitive::Float(out),
        }
    }
}
