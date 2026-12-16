//! RMSNorm execution through `cubek::rms_norm::RmsNorm`.

use crate::tune::GroupPriority;
use cubecl::Device;
use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek::rms_norm::{RmsNorm, Strategy};
use cubek::std::tensor::PlainTensor;

/// Inputs to one RMSNorm call.
#[derive(Clone)]
pub struct RmsNormCall {
    /// Compute client owning the operand buffers.
    pub client: Client,
    /// Input activation rows.
    pub input: PlainTensor,
    /// Per-feature scale weights.
    pub weight: PlainTensor,
    /// Numerical stability epsilon added to the mean square.
    pub epsilon: f32,
}

/// Executes RMSNorm over `call`, allocating and returning the normalized output.
pub fn launch_tuned(call: RmsNormCall, _device: &Device, _tile: GroupPriority) -> TensorHandle {
    let shape = call.input.shape();
    if shape.contains(&0) {
        return PlainTensor::empty_contiguous(&call.client, shape, call.input.elem()).0;
    }
    RmsNorm::new(Strategy::Heuristic)
        .execute(&call.client, call.input, call.weight, call.epsilon)
        .unwrap_or_else(|why| panic!("RMSNorm execution failed: {why:?}"))
}

/// Executes RMSNorm over `call` directly into caller-allocated `out`.
///
/// # Errors
///
/// Returns [`Decline`] if shapes/dtypes mismatch or planning declines.
pub fn launch_into_tuned(
    call: &RmsNormCall,
    _device: &Device,
    _tile: GroupPriority,
    out: PlainTensor,
) -> Result<(), Decline> {
    if call.input.shape().contains(&0) {
        return Ok(());
    }
    RmsNorm::new(Strategy::Heuristic).execute_into(
        &call.client,
        call.input.clone(),
        call.weight.clone(),
        out,
        call.epsilon,
    )
}
