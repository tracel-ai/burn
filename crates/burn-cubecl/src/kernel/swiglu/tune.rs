//! SwiGLU execution through `cubek::swiglu::Swiglu`.

use crate::tune::GroupPriority;
use cubecl::Device;
use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek::std::tensor::PlainTensor;
use cubek::swiglu::{Strategy, Swiglu};

/// Inputs to one SwiGLU gate call.
#[derive(Clone)]
pub struct SwigluCall {
    /// Compute client owning the operand buffer.
    pub client: Client,
    /// Paired `[gate | up]` input rows of trailing width `2 * d`.
    pub both: PlainTensor,
}

/// Executes paired SwiGLU (`silu(gate) * up`) over `call`, allocating and returning the output.
pub fn launch_tuned(call: SwigluCall, _device: &Device, _tile: GroupPriority) -> TensorHandle {
    let shape = call.both.shape();
    if shape.contains(&0) {
        let mut out_shape = shape.clone();
        if let Some(last) = out_shape.last_mut() {
            *last /= 2;
        }
        return PlainTensor::empty_contiguous(&call.client, out_shape, call.both.elem()).0;
    }
    Swiglu::new(Strategy::Heuristic)
        .execute(&call.client, call.both)
        .unwrap_or_else(|why| panic!("SwiGLU execution failed: {why:?}"))
}

/// Executes paired SwiGLU over `call` directly into caller-allocated `out`.
///
/// # Errors
///
/// Returns [`Decline`] if `out` mismatches the gated shape/dtype or planning declines.
pub fn launch_into_tuned(
    call: &SwigluCall,
    _device: &Device,
    _tile: GroupPriority,
    out: PlainTensor,
) -> Result<(), Decline> {
    if call.both.shape().contains(&0) {
        return Ok(());
    }
    Swiglu::new(Strategy::Heuristic).execute_into(&call.client, call.both.clone(), out)
}
