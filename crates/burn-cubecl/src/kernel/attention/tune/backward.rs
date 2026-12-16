//! Backward attention execution facade over `cubek::attention_backward::AttentionBackward`.

use cubecl::Device;
use cubecl::client::Client;
use cubek::attention::AttentionScoring;
use cubek::attention_backward::{
    AttentionBackward, AttentionBackwardGradients, AttentionBackwardTensors, Strategy,
};

/// Launches compositional FlashAttention backward, writing `grads` on `client`.
pub(crate) fn launch_backward_tuned(
    client: &Client,
    _device: &Device,
    tensors: AttentionBackwardTensors,
    grads: AttentionBackwardGradients,
    scoring: AttentionScoring,
) {
    AttentionBackward::new(Strategy::Heuristic)
        .execute(client, tensors, grads, scoring)
        .unwrap_or_else(|why| panic!("cubek attention backward failed: {why:?}"));
}
