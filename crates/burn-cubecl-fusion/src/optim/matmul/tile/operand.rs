//! A fused product's operand as the trace holds it ([`TraceOperand`]).

use super::TileFusedMatmulError;
use crate::CubeFusionHandle;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_fusion::stream::Context;
use burn_ir::TensorIr;
use burn_std::{DType, quantization::QParamTensor};
use cubecl::{prelude::TensorBinding, tile::Dimension};
use cubek::matmul::StoredTensor;
use cubek::std::Hardware;
use cubek::std::tensor::PlainTensor;

/// One operand of a fused product: the tensor the trace names, and the handle it lies in.
pub struct TraceOperand<'a> {
    tensor: &'a TensorIr,
    handle: &'a CubeFusionHandle,
}

impl<'a> TraceOperand<'a> {
    /// The operand `tensor` names in `context`.
    pub fn new(context: &'a Context<CubeFusionHandle>, tensor: &TensorIr) -> Self {
        let tensor = context
            .tensors
            .get(&tensor.id)
            .expect("a fused product's operand tensor is registered in context");
        let handle = context
            .handles
            .get_handle_ref(&tensor.id)
            .expect("a fused product's operand has a handle");
        Self { tensor, handle }
    }

    /// It as one matrix over `dimensions`, bound as it is stored where its handle lies: plain, or,
    /// quantized, under its scales ([`StoredTensor::of_quantized`]).
    pub fn stored(
        &self,
        hw: &Hardware,
        dimensions: [Dimension; 2],
    ) -> Result<StoredTensor, TileFusedMatmulError> {
        let (tensor, handle) = (self.tensor, self.handle);
        let values = handle.clone().binding(tensor.shape.clone());
        let DType::QFloat(scheme) = tensor.dtype else {
            let elem = dtype_to_storage_type(tensor.dtype);
            return Ok(StoredTensor::plain(PlainTensor::new(values, elem)));
        };
        let qparams = handle
            .qparams
            .as_ref()
            .expect("a quantized operand holds its scales");
        let block_scales = self.param(&qparams.scales);
        let coarser_scales = qparams.coarser.as_ref().map(|scale| self.param(scale));
        StoredTensor::of_quantized(
            &handle.client,
            hw,
            values,
            scheme,
            block_scales,
            coarser_scales,
            dimensions,
        )
        .map_err(TileFusedMatmulError::Operand)
    }
}

impl<'a> TraceOperand<'a> {
    /// The quantization parameter `param` of this quantized operand, bound where it lies in the
    /// operand's buffer.
    fn param(&self, param: &QParamTensor) -> PlainTensor {
        let mut buffer = self.handle.handle.clone();
        buffer.offset_start = Some(param.offset_start as u64);
        buffer.offset_end = Some(param.offset_end as u64);
        let meta = &param.metadata;
        let binding = TensorBinding {
            handle: buffer.binding(),
            strides: meta.strides.clone(),
            shape: meta.shape.clone(),
            tiling: meta.tiling,
        };
        PlainTensor::new(binding, dtype_to_storage_type(param.dtype))
    }
}
