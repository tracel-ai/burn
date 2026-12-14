//! Attention's forward pass with each query's logsumexp, and its backward pass, through cubek's
//! tile-DSL routines: what autodiff records instead of the decomposed attention, for the
//! attentions [`backward_serves`] admits.

use super::launch_backward_tuned;
use super::tile::{forward, routines_take, scoring, visibility_serves};
use crate::{
    CubeBackend, CubeDevice, ops::numeric::empty_device_contiguous_dtype, tensor::CubeTensor,
};
use burn_backend::ops::{AttentionBackward, AttentionModuleOptions};
use burn_backend::{DType, Shape};
use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubek::attention_backward::AttentionBackwardTensors;

/// Whether cubek's forward pass with logsumexp and its backward pass serve an attention of
/// `query` against `key` and `value` with `options`, no mask and no additive bias: operands of one
/// element the routines take and the device runs, query heads that split evenly over the key
/// heads, no softcap, and a visibility they can place: a causal edge at either corner, or a
/// bottom-right window, but not a top-left causal edge combined with a window over different
/// query and key lengths.
pub fn backward_serves(
    query: &CubeTensor,
    key: &CubeTensor,
    value: &CubeTensor,
    options: &AttentionModuleOptions,
) -> bool {
    routines_take(query, key, value)
        && options.softcap.is_none()
        && visibility_serves(options, query.meta.shape()[2], key.meta.shape()[2])
}

/// The attention of `query` over `key` and `value`, `[b, h, q, dv]`, and each query's logsumexp,
/// `[b, h, q]` in `f32`, through whichever tile routine autotune measures fastest.
///
/// # Panics
///
/// Operands no tile routine serves whatever the device: an element they do not take, or query heads
/// that do not split evenly over the key heads.
pub fn attention_with_logsumexp(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    options: AttentionModuleOptions,
) -> (CubeTensor, CubeTensor) {
    let [batch, heads, seq_q, _] = query.meta.shape().dims::<4>();
    let logsumexp = empty_device_contiguous_dtype(
        query.client.clone(),
        query.device.clone(),
        Shape::new([batch, heads, seq_q]),
        DType::F32,
    );
    let out = forward(
        query,
        key,
        value,
        None,
        None,
        options,
        Some(logsumexp.clone()),
    );
    (out, logsumexp)
}

/// The gradients of [`attention_with_logsumexp`]'s attention against its query, key and value,
/// from `out_grad`, through whichever routine of cubek's backward pass autotune measures fastest.
///
/// # Panics
///
/// As [`attention_with_logsumexp`].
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
    let scoring = scoring(&options);
    let scale = scoring.scale.value_for_head_dim(query.meta.shape()[3]);
    let tensors = AttentionBackwardTensors::new(
        &client,
        query.plain(),
        key.plain(),
        value.plain(),
        out.plain(),
        out_grad.plain(),
        logsumexp.plain(),
        scale,
        scoring.visibility,
    )
    .unwrap_or_else(|why| {
        panic!("cubek's attention backward pass declines these operands: {why:?}")
    });
    let gradients = launch_backward_tuned(&device, tensors);
    AttentionBackward::new(
        cube_tensor(gradients.query, &client, &device, dtype),
        cube_tensor(gradients.key, &client, &device, dtype),
        cube_tensor(gradients.value, &client, &device, dtype),
    )
}

/// `handle`, which cubek wrote, as a tensor of `dtype` on `client`'s `device`.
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
