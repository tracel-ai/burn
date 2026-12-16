//! Attention's forward pass through `cubek::attention::Attention` for the cases
//! [`forward_serves`] admits.

use super::AttentionAutotune;
use crate::{CubeBackend, CubeDevice, tensor::CubeTensor};
use burn_backend::ops::{AttentionCache, AttentionModuleOptions, CausalAlignment};
use burn_backend::{DType, cubecl::dtype_to_storage_type};
use cubecl::client::Client;
use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubek::attention::{AttentionMask, AttentionScoring, AttentionTensors};
use cubek::std::tensor::PlainTensor;

/// Prepares Burn tensors and module options for `cubek::attention::Attention`.
pub struct TileAttentionPreparer;

impl TileAttentionPreparer {
    /// Whether `cubek::attention` accepts `query`, `key` and `value`: matching floating-point
    /// types supported by the device, non-zero extents, and query heads divisible by key heads.
    pub fn routines_take(query: &CubeTensor, key: &CubeTensor, value: &CubeTensor) -> bool {
        let (q_shape, k_shape) = (query.meta.shape(), key.meta.shape());
        let element = dtype_to_storage_type(query.dtype);
        let float_ok = matches!(
            element,
            ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
        );
        let elements = float_ok
            && key.dtype == query.dtype
            && value.dtype == query.dtype
            && query
                .client
                .properties()
                .type_usage(element)
                .is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer);
        let grouped = k_shape[1] != 0 && q_shape[1].is_multiple_of(k_shape[1]);
        let nonempty = !q_shape.contains(&0) && !k_shape.contains(&0) && !value.meta.shape().contains(&0);
        elements && grouped && nonempty
    }

    /// Lower `options` into [`AttentionScoring`] for `(seq_q, seq_kv, head_dim)`.
    pub fn scoring(
        options: &AttentionModuleOptions,
        seq_q: usize,
        seq_kv: usize,
        head_dim: usize,
    ) -> AttentionScoring {
        let scale = match options.scale {
            Some(scale) => scale as f32,
            None => 1.0 / (head_dim as f32).sqrt(),
        };
        let offset = match options.causal_alignment {
            CausalAlignment::BottomRight => (seq_kv as i32) - (seq_q as i32),
            CausalAlignment::TopLeft => 0,
        };
        let mask = match options.sliding_window {
            Some(window) => AttentionMask::SlidingWindow {
                window,
                offset: (seq_kv as i32) - (seq_q as i32),
            },
            None if options.is_causal => AttentionMask::Causal { offset },
            None => AttentionMask::Full,
        };
        AttentionScoring {
            scale,
            mask,
            softcap: options.softcap.map(|c| c as f32),
        }
    }

    /// Whether `options`' visibility can be stated as a single placement.
    pub fn visibility_serves(options: &AttentionModuleOptions, seq_q: usize, seq_k: usize) -> bool {
        options.sliding_window.is_none()
            || !options.is_causal
            || options.causal_alignment == CausalAlignment::BottomRight
            || seq_q == seq_k
    }

    /// Allocates a contiguous `[batch, heads, seq_q, value_dim]` output buffer and its
    /// `PlainTensor` view.
    pub fn prepare_output(
        client: &Client,
        shape: [usize; 4],
        dtype: DType,
    ) -> (TensorHandle, PlainTensor) {
        PlainTensor::empty_contiguous(client, shape.into(), dtype_to_storage_type(dtype))
    }

    /// Wraps a `[batch, heads, seq_q, value_dim]` output handle as a [`CubeTensor`].
    pub fn into_cube_tensor(
        out: TensorHandle,
        client: Client,
        device: CubeDevice,
        dtype: DType,
    ) -> CubeTensor {
        CubeTensor::new(client, out.handle, *out.metadata, device, dtype)
    }
}

/// Whether `cubek::attention` serves the forward pass of `query`, `key`, `value` with `options`.
pub fn forward_serves(
    query: &CubeTensor,
    key: &CubeTensor,
    value: &CubeTensor,
    has_bias: bool,
    has_mask_or_cache: bool,
    options: &AttentionModuleOptions,
) -> bool {
    TileAttentionPreparer::routines_take(query, key, value)
        && !has_bias
        && !has_mask_or_cache
        && TileAttentionPreparer::visibility_serves(
            options,
            query.meta.shape()[2],
            key.meta.shape()[2],
        )
}

/// Executes forward attention through `cubek::attention::Attention`.
///
/// # Panics
///
/// Panics if called on an attention [`forward_serves`] does not admit.
pub fn attention_autotune(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    mask: Option<CubeTensor>,
    cache: Option<AttentionCache<CubeBackend>>,
    options: AttentionModuleOptions,
) -> CubeTensor {
    assert!(
        mask.is_none() && cache.is_none(),
        "attention_autotune expects unmasked uncached tensors admitted by forward_serves"
    );
    let (client, device, dtype) = (query.client.clone(), query.device.clone(), query.dtype);
    let [batch, heads, seq_q, head_dim] = query.meta.shape().dims::<4>();
    let seq_kv = key.meta.shape()[2];
    let value_dim = value.meta.shape()[3];
    let scoring = TileAttentionPreparer::scoring(&options, seq_q, seq_kv, head_dim);
    let (out, out_view) =
        TileAttentionPreparer::prepare_output(&client, [batch, heads, seq_q, value_dim], dtype);
    let tensors = AttentionTensors {
        query: query.plain(),
        key: key.plain(),
        value: value.plain(),
        out: out_view,
        logsumexp: None,
    };
    AttentionAutotune::default().execute(&client, &device, tensors, scoring);
    TileAttentionPreparer::into_cube_tensor(out, client, device, dtype)
}
