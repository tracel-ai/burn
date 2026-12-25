//! Attention's forward pass through the autotune over cubek's tile-DSL routines
//! ([`AttentionAutotune`]), for the attentions [`forward_serves`] admits.

use core::num::NonZeroUsize;

use super::AttentionAutotune;
use crate::{
    CubeBackend, CubeDevice,
    kernel::cast,
    ops::{expand, numeric::full_device_dtype, swap_dims},
    tensor::CubeTensor,
};
use burn_backend::ops::{AttentionCache, AttentionModuleOptions, CausalAlignment};
use burn_backend::{DType, Shape, cubecl::dtype_to_storage_type};
use cubecl::client::Client;
use cubecl::features::TypeUsage;
use cubecl::prelude::InputScalar;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek::attention::{
    AllowedScoreRounding, AttentionScoring, AttentionTensors, AttentionVisibility, QueryPlacement,
    ScoreScale,
};
use cubek::std::tensor::PlainTensor;

const ROUTINE_QUERIES_AXIS: usize = 1;
const ROUTINE_HEADS_AXIS: usize = 2;

/// Prepares Burn tensors and module options for cubek's tile-DSL attention routines.
pub struct TileAttentionPreparer;

impl TileAttentionPreparer {
    /// Whether the tile routines take `query`, `key` and `value` as operands: one element, which
    /// they are verified on and the device runs, and query heads that split evenly over the key
    /// heads.
    pub fn routines_take(query: &CubeTensor, key: &CubeTensor, value: &CubeTensor) -> bool {
        let (q_shape, k_shape) = (query.meta.shape(), key.meta.shape());
        let element = dtype_to_storage_type(query.dtype);
        let elements = key.dtype == query.dtype
            && value.dtype == query.dtype
            && AttentionTensors::VERIFIED.contains(&element)
            && query
                .client
                .properties()
                .type_usage(element)
                .is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer);
        let grouped = k_shape[1] != 0 && q_shape[1].is_multiple_of(k_shape[1]);
        elements && grouped
    }

    /// How `options` score an attention: the keys a query sees, placed by their window and causal
    /// alignment, and the scale, standard where they give none.
    pub fn scoring(options: &AttentionModuleOptions) -> AttentionScoring {
        AttentionScoring {
            visibility: visibility(options),
            scale: match options.scale {
                Some(scale) => ScoreScale::Custom(scale as f32),
                None => ScoreScale::Standard,
            },
            allowed_rounding: AllowedScoreRounding::None,
        }
    }

    /// Whether the tile routines can state `options`' visibility as one query placement: a window
    /// is always bottom-right aligned, so a top-left causal edge over different query and key
    /// lengths would need both edges at once, which a single placement cannot express.
    pub fn visibility_serves(options: &AttentionModuleOptions, seq_q: usize, seq_k: usize) -> bool {
        options.sliding_window.is_none()
            || !options.is_causal
            || options.causal_alignment == CausalAlignment::BottomRight
            || seq_q == seq_k
    }

    /// Allocates a contiguous `[batch, seq_q, heads, value_dim]` output buffer and its
    /// `PlainTensor` view for tile-DSL attention routines.
    pub fn prepare_output(
        client: &Client,
        shape: [usize; 4],
        dtype: DType,
    ) -> (TensorHandle, PlainTensor) {
        PlainTensor::empty_contiguous(client, shape.into(), dtype_to_storage_type(dtype))
    }

    /// Builds uncached `AttentionTensors` attending all `seq_kv` positions of `key` and `value`.
    pub fn prepare_uncached(
        client: &Client,
        device: &CubeDevice,
        (query, key, value): (PlainTensor, PlainTensor, PlainTensor),
        batch: usize,
        seq_kv: usize,
        scoring: AttentionScoring,
        out_view: PlainTensor,
    ) -> Result<AttentionTensors, Decline> {
        let lengths = full_device_dtype(
            client.clone(),
            Shape::new([batch]),
            device.clone(),
            InputScalar::new(seq_kv as u32, dtype_to_storage_type(DType::U32)),
            DType::U32,
        );
        AttentionTensors::new(
            client,
            query,
            key,
            value,
            lengths.plain(),
            scoring,
            out_view,
        )
    }

    /// Views a `[batch, seq_q, heads, value_dim]` routine output as Burn's `[batch, heads, seq_q,
    /// value_dim]` without copying.
    pub fn into_bhqd(
        out: TensorHandle,
        client: Client,
        device: CubeDevice,
        dtype: DType,
    ) -> CubeTensor {
        let out = CubeTensor::new(client, out.handle, *out.metadata, device, dtype);
        swap_dims(out, ROUTINE_QUERIES_AXIS, ROUTINE_HEADS_AXIS)
    }
}

/// Which keys `options` let a query see. A window is bottom-right aligned and owns both edges,
/// while a causal edge without one sits where
/// [`causal_alignment`](AttentionModuleOptions::causal_alignment) places it.
fn visibility(options: &AttentionModuleOptions) -> AttentionVisibility {
    match options.sliding_window {
        Some(window) => AttentionVisibility::Windowed {
            window: NonZeroUsize::new(window as usize)
                .expect("attention sliding_window must be at least one key"),
            queries: QueryPlacement::Last,
        },
        None => AttentionVisibility::new(
            options.is_causal,
            None,
            match options.causal_alignment {
                CausalAlignment::BottomRight => QueryPlacement::Last,
                CausalAlignment::TopLeft => QueryPlacement::First,
            },
        ),
    }
}

/// Whether the tile routines serve the forward pass of an attention of `query` against `key` and
/// `value` with `options`: operands they take (`TileAttentionPreparer::routines_take`), no
/// additive bias and no softcap. A mask, a custom scale, a causal mask anchored at either corner
/// and a sliding window they read, except a top-left causal edge combined with a window over
/// different query and key lengths, and a mask over a key/value cache (`masked_cache`).
pub fn forward_serves(
    query: &CubeTensor,
    key: &CubeTensor,
    value: &CubeTensor,
    has_bias: bool,
    masked_cache: bool,
    options: &AttentionModuleOptions,
) -> bool {
    TileAttentionPreparer::routines_take(query, key, value)
        && !has_bias
        && !masked_cache
        && options.softcap.is_none()
        && TileAttentionPreparer::visibility_serves(
            options,
            query.meta.shape()[2],
            key.meta.shape()[2],
        )
}

/// Executes attention through the autotune over cubek's tile-DSL routines, over a key/value
/// `cache` when one is given. Without one, every position of `key` and `value` is attended; with
/// one, each sequence attends its first `lengths[b]` positions.
///
/// # Panics
///
/// An attention [`forward_serves`] does not admit.
pub fn attention_autotune(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    mask: Option<CubeTensor>,
    cache: Option<AttentionCache<CubeBackend>>,
    options: AttentionModuleOptions,
) -> CubeTensor {
    assert!(
        options.softcap.is_none(),
        "the tile-DSL attention takes no softcap"
    );
    let (client, device, dtype) = (query.client.clone(), query.device.clone(), query.dtype);
    let [batch, heads, seq_q, _] = query.meta.shape().dims::<4>();
    let seq_kv = key.meta.shape()[2];
    let value_dim = value.meta.shape()[3];
    let scoring = TileAttentionPreparer::scoring(&options);
    let (out, out_view) =
        TileAttentionPreparer::prepare_output(&client, [batch, seq_q, heads, value_dim], dtype);
    let operands = (query.plain(), key.plain(), value.plain());
    let (tensors, depth) = match cache {
        Some(cache) => cached_tensors(&client, operands, cache, mask.is_some(), scoring, out_view),
        None => (
            TileAttentionPreparer::prepare_uncached(
                &client, &device, operands, batch, seq_kv, scoring, out_view,
            )
            .unwrap_or_else(|why| {
                panic!("no tile-DSL attention routine serves these operands: {why:?}")
            }),
            seq_kv,
        ),
    };
    // A mask broadcast over the batch or the heads is read at stride zero there, never copied.
    let tensors = match mask {
        Some(mask) => attach_mask(tensors, mask, Shape::new([batch, heads, seq_q, seq_kv])),
        None => tensors,
    };
    AttentionAutotune::default().execute(&device, tensors, depth);
    TileAttentionPreparer::into_bhqd(out, client, device, dtype)
}

fn cached_tensors(
    client: &Client,
    (query, key, value): (PlainTensor, PlainTensor, PlainTensor),
    cache: AttentionCache<CubeBackend>,
    has_mask: bool,
    scoring: AttentionScoring,
    out_view: PlainTensor,
) -> (AttentionTensors, usize) {
    assert!(
        !has_mask,
        "the tile-DSL attention takes no mask over a cache"
    );
    let lengths = cast(cache.lengths, DType::U32).plain();
    let tensors = match cache.pages {
        Some(pages) => AttentionTensors::paged(
            client,
            query,
            key,
            value,
            cast(pages, DType::U32).plain(),
            lengths,
            scoring,
            out_view,
        ),
        None => AttentionTensors::new(client, query, key, value, lengths, scoring, out_view),
    }
    .unwrap_or_else(|why| panic!("no tile-DSL attention routine serves this cache: {why:?}"));
    (tensors, cache.depth)
}

fn attach_mask(tensors: AttentionTensors, mask: CubeTensor, scores: Shape) -> AttentionTensors {
    tensors
        .with_mask(expand(mask, scores).plain())
        .unwrap_or_else(|why| panic!("no tile-DSL attention routine serves this mask: {why:?}"))
}
