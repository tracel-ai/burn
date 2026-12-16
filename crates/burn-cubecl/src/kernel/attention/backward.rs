//! Attention's forward pass with each query's logsumexp, and its backward pass, through
//! `cubek::attention` and `cubek::attention_backward`.

use super::tile::TileAttentionPreparer;
use super::{AttentionAutotune, launch_backward_tuned};
use crate::{CubeBackend, CubeDevice, tensor::CubeTensor};
use burn_backend::DType;
use burn_backend::ops::{AttentionBackward, AttentionModuleOptions};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubek::attention::AttentionTensors;
use cubek::attention_backward::{AttentionBackwardGradients, AttentionBackwardTensors};
use cubek::std::tensor::PlainTensor;

/// Whether `cubek`'s forward-with-logsumexp and backward passes serve this attention.
pub fn backward_serves(
    query: &CubeTensor,
    key: &CubeTensor,
    value: &CubeTensor,
    options: &AttentionModuleOptions,
) -> bool {
    TileAttentionPreparer::routines_take(query, key, value)
        && query.meta.shape()[1] == key.meta.shape()[1]
        && options.softcap.is_none()
        && TileAttentionPreparer::visibility_serves(
            options,
            query.meta.shape()[2],
            key.meta.shape()[2],
        )
}

/// Forward attention returning `(output [b, h, q, dv], logsumexp [b, h, q] f32)`.
pub fn attention_with_logsumexp(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    options: AttentionModuleOptions,
) -> (CubeTensor, CubeTensor) {
    let (client, device, dtype) = (query.client.clone(), query.device.clone(), query.dtype);
    let [batch, heads, seq_q, head_dim] = query.meta.shape().dims::<4>();
    let seq_kv = key.meta.shape()[2];
    let value_dim = value.meta.shape()[3];
    let scoring = TileAttentionPreparer::scoring(&options, seq_q, seq_kv, head_dim);
    let (out, out_view) =
        TileAttentionPreparer::prepare_output(&client, [batch, heads, seq_q, value_dim], dtype);
    let (logsumexp, logsumexp_view) = PlainTensor::empty_contiguous(
        &client,
        [batch, heads, seq_q].into(),
        ElemType::Float(FloatKind::F32),
    );
    let tensors = AttentionTensors {
        query: query.plain(),
        key: key.plain(),
        value: value.plain(),
        out: out_view,
        logsumexp: Some(logsumexp_view),
    };
    AttentionAutotune::default().execute(&client, &device, tensors, scoring);
    let logsumexp = cube_tensor(logsumexp, &client, &device, DType::F32);
    (
        TileAttentionPreparer::into_cube_tensor(out, client, device, dtype),
        logsumexp,
    )
}

/// Backward pass computing `(query_grad, key_grad, value_grad)`.
pub fn attention_backward(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    out: CubeTensor,
    logsumexp: CubeTensor,
    out_grad: CubeTensor,
    options: AttentionModuleOptions,
) -> AttentionBackward<CubeBackend> {
    let (client, device, dtype) = (query.client.clone(), query.device.clone(), query.dtype);
    let [batch, heads, seq_q, head_dim] = query.meta.shape().dims::<4>();
    let seq_kv = key.meta.shape()[2];
    let value_dim = value.meta.shape()[3];
    let scoring = TileAttentionPreparer::scoring(&options, seq_q, seq_kv, head_dim);
    let (dq_handle, dq_view) =
        TileAttentionPreparer::prepare_output(&client, [batch, heads, seq_q, head_dim], dtype);
    let (dk_handle, dk_view) =
        TileAttentionPreparer::prepare_output(&client, [batch, heads, seq_kv, head_dim], dtype);
    let (dv_handle, dv_view) =
        TileAttentionPreparer::prepare_output(&client, [batch, heads, seq_kv, value_dim], dtype);
    let tensors = AttentionBackwardTensors {
        query: query.plain(),
        key: key.plain(),
        value: value.plain(),
        out: out.plain(),
        out_grad: out_grad.plain(),
        logsumexp: logsumexp.plain(),
    };
    let grads = AttentionBackwardGradients {
        query_grad: dq_view,
        key_grad: dk_view,
        value_grad: dv_view,
    };
    launch_backward_tuned(&client, &device, tensors, grads, scoring);
    AttentionBackward::new(
        cube_tensor(dq_handle, &client, &device, dtype),
        cube_tensor(dk_handle, &client, &device, dtype),
        cube_tensor(dv_handle, &client, &device, dtype),
    )
}

fn cube_tensor(
    handle: TensorHandle,
    client: &Client,
    device: &CubeDevice,
    dtype: DType,
) -> CubeTensor {
    CubeTensor::new(
        client.clone(),
        handle.handle,
        *handle.metadata,
        device.clone(),
        dtype,
    )
}
