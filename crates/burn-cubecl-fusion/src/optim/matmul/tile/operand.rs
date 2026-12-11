//! A fused product's operand as the trace holds it ([`TraceOperand`]).

use super::TileFusedMatmulError;
use crate::CubeFusionHandle;
use burn_backend::cubecl::{dtype_to_storage_type, dtype_to_tile_storage_type};
use burn_fusion::stream::Context;
use burn_ir::TensorIr;
use burn_std::{DType, quantization::QParamTensor};
use cubecl::{ir::ElemType, prelude::TensorBinding, tile::Dimension, zspace::metadata::Metadata};
use cubek::matmul::kernels::{
    plan::MatmulCallInput,
    select::problem::OperandKind,
    tensor::{PlainTensor, StoredTensor},
};
use cubek::std::Hardware;

/// One operand of a fused product: the tensor the trace names, and the handle it lies in.
pub(super) struct TraceOperand<'a> {
    tensor: &'a TensorIr,
    handle: &'a CubeFusionHandle,
}

impl<'a> TraceOperand<'a> {
    /// The operand `tensor` names in `context`.
    pub(super) fn new(context: &'a Context<CubeFusionHandle>, tensor: &TensorIr) -> Self {
        let tensor = &context.tensors[&tensor.id];
        let handle = context
            .handles
            .get_handle_ref(&tensor.id)
            .expect("a fused product's operand has a handle");
        Self { tensor, handle }
    }

    /// Its metadata, kind, storage element, and start offset in bytes, as a matmul's autotune key
    /// reads them.
    pub(super) fn key(&self, fallback_elem: ElemType) -> (Metadata, OperandKind, ElemType, u64) {
        let (kind, elem) = match self.tensor.dtype {
            DType::QFloat(scheme) => (OperandKind::Quantized(scheme), fallback_elem),
            dtype => (OperandKind::Float, dtype_to_tile_storage_type(dtype)),
        };
        let start_bytes = self.handle.handle.offset_start.unwrap_or(0);
        (
            self.handle.metadata(self.tensor.shape.clone()),
            kind,
            elem,
            start_bytes,
        )
    }

    /// It as one matrix over `dimensions`, bound as it is stored where its handle lies: plain, or,
    /// quantized, under its scales ([`StoredTensor::of_quantized`]).
    pub(super) fn call_input(
        &self,
        hw: &Hardware,
        dimensions: [Dimension; 2],
    ) -> Result<MatmulCallInput, TileFusedMatmulError> {
        let (tensor, handle) = (self.tensor, self.handle);
        let meta = handle.metadata(tensor.shape.clone());
        let values = handle.clone().binding(tensor.shape.clone());
        let DType::QFloat(scheme) = tensor.dtype else {
            let elem = dtype_to_tile_storage_type(tensor.dtype);
            return Ok(MatmulCallInput::plain(PlainTensor::new(values, elem)));
        };
        let qparams = handle
            .qparams
            .as_ref()
            .expect("a quantized operand holds its scales");
        let block_scales = self.param(&qparams.scales);
        let coarser_scales = qparams.coarser.as_ref().map(|scale| self.param(scale));
        let stored = StoredTensor::of_quantized(
            &handle.client,
            hw,
            values,
            scheme,
            block_scales,
            coarser_scales,
            dimensions,
        )
        .map_err(TileFusedMatmulError::Operand)?;
        Ok(MatmulCallInput {
            tensor: stored,
            meta,
            framework_dequantize: None,
        })
    }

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
