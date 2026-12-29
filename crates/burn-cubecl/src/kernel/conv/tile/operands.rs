//! The operands of each pass as cubek's tile convolutions take them.

use super::elems;
use crate::tensor::CubeTensor;
use cubecl::tile::launch::Decline;
use cubek::convolution::{SpatialWindow, kernels::tiled::ConvTensors};

/// The forward convolution of `input` and `weight` over `windows` into `out`.
pub(crate) fn forward(
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: Option<&CubeTensor>,
    out: &CubeTensor,
    windows: &[SpatialWindow],
) -> Result<ConvTensors, Decline> {
    ConvTensors::forward(
        &input.client,
        input.clone().input_binding(),
        weight.clone().input_binding(),
        bias.cloned().map(CubeTensor::input_binding),
        out.clone().binding(),
        windows,
        elems(input.dtype, weight.dtype, input.dtype),
    )
}

/// The gradient of the weight over `windows` into `weight_grad`.
pub(crate) fn weight_grad(
    input: &CubeTensor,
    out_grad: &CubeTensor,
    weight_grad: &CubeTensor,
    windows: &[SpatialWindow],
) -> Result<ConvTensors, Decline> {
    ConvTensors::backward_weight(
        &input.client,
        input.clone().input_binding(),
        out_grad.clone().input_binding(),
        weight_grad.clone().binding(),
        windows,
        elems(input.dtype, out_grad.dtype, out_grad.dtype),
    )
}

/// The gradient of the input over `windows` into `in_grad`.
pub(crate) fn data_grad(
    out_grad: &CubeTensor,
    weights: &CubeTensor,
    in_grad: &CubeTensor,
    windows: &[SpatialWindow],
) -> Result<ConvTensors, Decline> {
    ConvTensors::backward_data(
        &in_grad.client,
        out_grad.clone().input_binding(),
        weights.clone().input_binding(),
        in_grad.clone().binding(),
        windows,
        elems(out_grad.dtype, weights.dtype, out_grad.dtype),
    )
}
