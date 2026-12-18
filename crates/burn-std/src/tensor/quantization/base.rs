// Re-exported types
pub use cubecl_common::quant::scheme::{
    BlockExtent, BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};

/// Alignment (in bytes) for quantization parameters in serialized tensor data.
///
/// NOTE: This is currently f32-based since scales were originally always f32.
/// With `ScaleDtype` now supporting different precisions (F16, BF16, etc.),
/// this alignment may need to be revisited in the future.
pub const QPARAM_ALIGN: usize = core::mem::align_of::<f32>();

use alloc::vec::Vec;
use core::any::TypeId;
use cubecl_common::{e4m3, ue8m0};
use serde::{Deserialize, Serialize};

use super::packing::{PackedOrder, ValueLayout};
use crate::{DType, Metadata, Shape, bytes::Bytes};

/// Configuration for a device quantization behavior.
///
/// This configuration determines how tensors are quantized and how quantization rules
/// propagate through operations on a given device. It is applied once during device
/// initialization. See also the [device settings](crate::DeviceSettings).
#[derive(new, Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuantConfig {
    /// Defines how a tensor is quantized.
    pub scheme: QuantScheme,
    /// How quantization is propagated during computation.
    pub propagation: QuantPropagation,
    // NOTE: accumulation is currently unused, only scheme and propagation have an impact
    // /// The precision used for the accumulation in various kernels.
    // pub acc: QuantAcc,
}

#[derive(
    Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default,
)]
/// The precision of accumulating elements.
pub enum QuantAcc {
    /// Full precision.
    #[default]
    F32,
    /// Half precision.
    F16,
    /// bfloat16 precision.
    BF16,
}

/// Calibration method used to compute the quantization range mapping.
pub enum Calibration {
    /// Computes quantization range mapping based on the min and max values.
    MinMax,
    /// Absolute-mean calibration for BitNet b1.58-style `{-1, 0, +1}` weight quantization.
    ///
    /// The range is `[-γ, +γ]` where γ = `mean(|W|)` per tensor or per block (BitNet b1.58
    /// §3.1). Use with `QuantValue::Q2S` and `QuantStore::PackedU32` for 2-bit packed storage.
    AbsMean,
}

/// Specify if the output of an operation is quantized using the scheme of the input
/// or returned unquantized.
#[derive(
    Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default,
)]
pub enum QuantPropagation {
    /// The output is quantized using the scheme of the input.
    Propagate,
    /// The output is not quantized.
    #[default]
    Inhibit,
}

/// The quantization tensor data parameters.
#[derive(Clone, Debug)]
pub struct QParams<S> {
    /// The finest level's scales, one per block of its size.
    pub scales: S,
    /// The coarser level's scales [`scales`](Self::scales) are relative to, for a two-level
    /// scheme: a grid of its own, one scale per block of the coarser level's size.
    pub coarser: Option<S>,
}

/// Scales recovered from a quantized byte buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedScales {
    /// The finest level's scales: one per block, row-major over its grid, or a single entry for a
    /// per-tensor level.
    pub block: Vec<f32>,
    /// The coarser level's scales, row-major over its grid, for a two-level scheme.
    pub coarser: Option<Vec<f32>>,
}

/// A quantization parameter tensor descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QParamTensor {
    /// Start of the tensor in the buffer
    pub offset_start: usize,
    /// Offset of tensor end from the end of the buffer
    pub offset_end: usize,
    /// Metadata of the tensor
    pub metadata: Metadata,
    /// Data type of the tensor
    pub dtype: DType,
}

/// Whether a backend can quantize against this scheme's scales.
///
/// A backend answers `supports_dtype` with this, so an unsupported scheme is declined where it is
/// chosen rather than at the first quantize. Each condition is asserted again where it is relied
/// on, so bypassing this reports the specific rule rather than this general one.
pub fn quantizable(scheme: &QuantScheme) -> bool {
    // A quantized tensor holds codes under its scales: a whole float has nothing to quantize, and
    // an index names an entry of a table no quantized tensor carries.
    let codes = !scheme.value.is_index()
        && !matches!(
            scheme.value,
            QuantValue::F32 | QuantValue::F16 | QuantValue::BF16
        );
    // Burn holds an inner level and at most one coarser level over it ([`inner_level`]).
    let levels = (1..=2).contains(&scheme.levels().count());
    // A coarser scale is a magnitude divided out of every inner scale under it: stored narrower
    // than f32, its rounding becomes a mismatch applied to all of them.
    let coarser_f32 = scheme
        .levels()
        .skip(1)
        .all(|coarser| coarser.dtype == ScaleDtype::F32);
    codes && levels && coarser_f32
}

/// The innermost level of `scheme`, whose scales lie beside the values. A second level, where the
/// scheme has one, is the coarser one over it: burn holds at most these two.
///
/// # Panics
///
/// Where the scheme states no level, or more than two.
pub fn inner_level(scheme: &QuantScheme) -> BlockScale {
    assert!(
        scheme.levels().count() <= 2,
        "burn holds at most two scale levels, got {scheme:?}"
    );
    scheme
        .levels()
        .next()
        .expect("a quantized tensor's scheme should state a scale level")
}

/// Calculate the shape of the innermost scales for a given tensor and scheme: one element for a
/// per-tensor scale, and otherwise a grid with the tensor's rank, one scale per block.
///
/// A two-level scheme's coarser scales are not part of it ([`level_shape`]).
pub fn params_shape(data_shape: &Shape, scheme: &QuantScheme) -> Shape {
    level_shape(data_shape, &inner_level(scheme))
}

/// Calculate the shape of one level's scales over a tensor of `data_shape`: one element for a
/// scale for the whole tensor, and otherwise a grid with the tensor's rank, one scale per block.
pub fn level_shape(data_shape: &Shape, level: &BlockScale) -> Shape {
    match level.size {
        BlockSize::TENSOR => Shape::new([1]),
        block_size => Shape::from(block_size.num_blocks(data_shape.as_slice())),
    }
}

/// The shape of the coarser level's scales over a tensor of `data_shape`, for a two-level scheme.
pub fn coarser_shape(data_shape: &Shape, scheme: &QuantScheme) -> Option<Shape> {
    scheme
        .levels()
        .nth(1)
        .map(|coarser| level_shape(data_shape, &coarser))
}

/// Which block each element of a tensor falls in, for a block scheme. A block is a rectangle, so
/// its members are a run of the flat storage only when it spans the trailing dimension; anything
/// walking values against block scales asks here rather than chunking.
#[derive(Debug, Clone)]
pub struct BlockLayout {
    shape: Shape,
    block: Vec<usize>,
    blocks: Shape,
}

impl BlockLayout {
    /// How `block` tiles a tensor of `shape`.
    pub fn new(shape: &Shape, block: &BlockSize) -> Self {
        Self {
            shape: shape.clone(),
            block: block.values(shape.as_slice()),
            blocks: Shape::from(block.num_blocks(shape.as_slice())),
        }
    }

    /// How many blocks the tensor holds, which is how many block scales it has.
    pub fn num_blocks(&self) -> usize {
        self.blocks.num_elements()
    }

    /// Whether every dimension is a whole number of blocks.
    pub fn divides(&self) -> bool {
        self.shape
            .iter()
            .zip(&self.block)
            .all(|(&dim, &extent)| dim.is_multiple_of(extent))
    }

    /// The row-major index of the block holding row-major element `index`.
    pub fn block_of(&self, mut index: usize) -> usize {
        let mut block = 0;
        let mut stride = 1;
        for dim in (0..self.shape.num_dims()).rev() {
            let coordinate = index % self.shape[dim];
            index /= self.shape[dim];
            block += coordinate / self.block[dim] * stride;
            stride *= self.blocks[dim];
        }
        block
    }
}

/// Quantized data bytes representation.
///
/// # Notes
/// 1) The quantized values are laid out as the scheme's store says: a byte each for `Native`,
///    or packed into little-endian words along the packed axis as cubecl stores them, each line
///    padded to whole words.
/// 2) Quantization parameters are appended to the tensor data.
///    As such, the last bytes always correspond to the scale parameter.
///    If the quantization scheme includes an offset (zero-point) parameter, it is next to last.
pub struct QuantizedBytes {
    /// The quantized values and quantization parameters represented as bytes.
    pub bytes: Bytes,
    /// The quantization scheme.
    pub scheme: QuantScheme,
    /// The shape of the quantized tensor. The block count, and so the scale count, follows from
    /// it per axis: a block that does not span the trailing dimension is not a run of elements.
    pub shape: Shape,
}

impl QuantizedBytes {
    /// Creates a new quantized bytes representation.
    ///
    /// `value` holds one code per element and `scales` the block scales, both row-major; `coarser`
    /// holds the coarser level's scales, row-major over its grid, required by a two-level scheme
    /// and rejected by a one-level one.
    pub fn new<E: bytemuck::CheckedBitPattern + bytemuck::NoUninit>(
        value: Vec<E>,
        shape: impl Into<Shape>,
        scheme: QuantScheme,
        scales: &[f32],
        coarser: Option<&[f32]>,
    ) -> Self {
        let shape = shape.into();
        assert_eq!(
            value.len(),
            shape.num_elements(),
            "{} quantized values do not fill a tensor of shape {shape:?}",
            value.len()
        );
        if TypeId::of::<E>() != TypeId::of::<i8>() {
            panic!("Invalid quantized type");
        }

        let i8s: Vec<i8> = bytemuck::allocation::cast_vec(value);
        let codes = match ValueLayout::new(&scheme) {
            ValueLayout::Bytes => Bytes::from_elems(i8s),
            ValueLayout::Packed { packed_dim, word } => {
                Bytes::from_elems(PackedOrder::new(shape.as_slice(), packed_dim).pack(&i8s, &word))
            }
        };
        let inner = inner_level(&scheme);
        let scales = match inner.size {
            BlockSize::TENSOR => &scales[..1],
            _ => scales,
        };
        let scales = encode_scales(scales, inner.dtype);

        let coarser = match (scheme.levels().nth(1), coarser) {
            (Some(level), Some(coarser)) => {
                // Encoding a coarser scale narrower would round it, and the block scales were
                // normalized against the unrounded one.
                assert_eq!(
                    level.dtype,
                    ScaleDtype::F32,
                    "a two-level scheme stores its coarser scales as f32, got {scheme:?}"
                );
                let grid = level_shape(&shape, &level).num_elements();
                assert_eq!(
                    coarser.len(),
                    grid,
                    "{scheme:?} over {shape:?} takes {grid} coarser scales, not {}",
                    coarser.len()
                );
                Some(encode_scales(coarser, level.dtype))
            }
            (Some(_), None) => panic!("{scheme:?} requires coarser scales"),
            (None, Some(_)) => panic!("{scheme:?} does not take coarser scales"),
            (None, None) => None,
        };

        Self::from_parts(codes, &scales, coarser.as_deref(), shape, scheme)
            .unwrap_or_else(|err| panic!("{err}"))
    }

    /// Creates a quantized bytes representation from parts already in the encoding of `scheme`
    /// (unlike [`new`](Self::new) that takes values unpacked as plain Rust types). Codes are kept
    /// as given and the scales only reordered, for a store that packs them along an outer axis.
    ///
    /// `scales` holds the block scales and `coarser` the coarser level's scales of a two-level
    /// scheme, each row-major over its grid.
    ///
    /// # Errors
    ///
    /// [`QuantizedPartsError`] when a part's length disagrees with `shape` and `scheme`, or when
    /// `scheme` lays out no storage for `shape`.
    pub fn from_parts(
        codes: Bytes,
        scales: &[u8],
        coarser: Option<&[u8]>,
        shape: impl Into<Shape>,
        scheme: QuantScheme,
    ) -> Result<Self, QuantizedPartsError> {
        let shape = shape.into();
        check_quantized_parts(
            &shape,
            &scheme,
            [codes.len(), scales.len()],
            coarser.map(<[u8]>::len),
        )?;
        let layout = ValueLayout::new(&scheme);

        let mut bytes = codes;
        let levels = [Some(scales), coarser].into_iter().flatten();
        // The coarser scales go last, so a reader can peel them off the end before the block
        // scales they normalize.
        for (level, encoded) in scheme.levels().zip(levels) {
            let stored = match layout.level_order(&shape, &level) {
                Some(order) => {
                    let entries: Vec<&[u8]> = encoded.chunks(scale_size(level.dtype)).collect();
                    order.to_stored(&entries).concat()
                }
                None => encoded.to_vec(),
            };
            bytes.extend_from_byte_slice_aligned(&stored, QPARAM_ALIGN);
        }

        Ok(Self {
            bytes,
            scheme,
            shape,
        })
    }

    /// The number of quantized elements.
    pub fn num_elements(&self) -> usize {
        self.shape.num_elements()
    }

    /// The codes, one `i8` per element in row-major order, and the scales; a float code is its
    /// bits.
    pub fn into_vec_i8(self) -> (Vec<i8>, DecodedScales) {
        let scheme = self.scheme;
        let layout = ValueLayout::new(&scheme);
        let scale_order = layout.block_scale_order(&self.shape, &scheme);
        let coarser = scheme.levels().nth(1);
        let coarser_order = coarser.and_then(|level| layout.level_order(&self.shape, &level));
        let coarser_bytes = coarser_scales_size(&scheme, &self.shape);
        let (values, (qparams, num_params)) = self.split_values_off();

        // Laid out as `[block scale, ...]` optionally followed by the coarser scales.
        let block_end = qparams
            .len()
            .checked_sub(coarser_bytes)
            .expect("quantized parameter buffer is shorter than the scheme's coarser scales");
        let block_start = block_end
            .checked_sub(scale_size(inner_level(&scheme).dtype) * num_params)
            .expect("quantized parameter buffer is shorter than the scheme's block scales");

        let block = decode_scales(&qparams[block_start..block_end], inner_level(&scheme).dtype);
        let block = match scale_order {
            Some(order) => order.to_row_major(&block),
            None => block,
        };
        let coarser = coarser.map(|level| {
            let stored = decode_scales(&qparams[block_end..], level.dtype);
            match coarser_order {
                Some(order) => order.to_row_major(&stored),
                None => stored,
            }
        });

        (values, DecodedScales { block, coarser })
    }

    /// Splits the quantized values of the tensor from the quantization parameters.
    ///
    /// Returns the values in i8 and a newly allocated vector containing the
    /// quantization parameter bytes.
    fn split_values_off(self) -> (Vec<i8>, (Vec<u8>, usize)) {
        let num_params = params_shape(&self.shape, &self.scheme).num_elements();
        let scale_bytes = scale_size(inner_level(&self.scheme).dtype) * num_params
            + coarser_scales_size(&self.scheme, &self.shape);
        let (shape, scheme) = (self.shape, self.scheme);

        let mut stored = read_bytes_to_i8(self.bytes);
        let split_at = stored
            .len()
            .checked_sub(scale_bytes)
            .expect("quantized tensor data is shorter than its scheme's parameters");
        let qparams = bytemuck::cast_vec(stored.split_off(split_at));

        let layout = ValueLayout::new(&scheme);
        let expected = value_bytes(&scheme, &shape);
        assert_eq!(
            stored.len(),
            expected,
            "the values of a {shape:?} tensor under {scheme:?} take {expected} bytes, not {}",
            stored.len()
        );
        let values = match layout {
            ValueLayout::Bytes => stored,
            ValueLayout::Packed { packed_dim, word } => {
                PackedOrder::new(shape.as_slice(), packed_dim)
                    .unpack(bytemuck::cast_slice(&stored), &word)
            }
        };

        (values, (qparams, num_params))
    }
}

/// Whether the lengths of the codes, block scales and coarser scales are expected for a tensor of
/// `shape` under `scheme`, each in its stored encoding.
///
/// # Errors
///
/// [`QuantizedPartsError`] naming the first part whose length is wrong.
pub fn check_quantized_parts(
    shape: &Shape,
    scheme: &QuantScheme,
    lengths: [usize; 2],
    coarser: Option<usize>,
) -> Result<(), QuantizedPartsError> {
    let codes = storage_elements(scheme, shape).ok_or_else(|| QuantizedPartsError::Layout {
        shape: shape.clone(),
        scheme: *scheme,
    })? * scheme.size_bits_stored().div_ceil(8);
    let scales = params_shape(shape, scheme).num_elements() * scale_size(inner_level(scheme).dtype);
    let expected = [
        (QuantizedPart::Codes, codes, lengths[0]),
        (QuantizedPart::Scales, scales, lengths[1]),
        (
            QuantizedPart::Coarser,
            coarser_scales_size(scheme, shape),
            coarser.unwrap_or(0),
        ),
    ];
    if let Some(&(part, expected, actual)) = expected.iter().find(|(_, e, a)| e != a) {
        return Err(QuantizedPartsError::Length {
            part,
            expected,
            actual,
        });
    }
    Ok(())
}

/// A part of a quantized tensor's storage: the codes, the block scales, and the coarser scales of
/// a two-level scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizedPart {
    /// The quantized values.
    Codes,
    /// The block scales.
    Scales,
    /// The coarser scales of a two-level scheme.
    Coarser,
}

/// Why stored codes and scales cannot form a quantized tensor of a given shape and scheme.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuantizedPartsError {
    /// A part holds another number of bytes than the shape and scheme lay out for it.
    #[error("the {part:?} of a quantized tensor take {expected} bytes, not {actual}")]
    Length {
        /// The part whose length is wrong.
        part: QuantizedPart,
        /// The bytes the shape and scheme lay out for it.
        expected: usize,
        /// The bytes given.
        actual: usize,
    },
    /// The scheme lays out no storage for the shape, or its size overflows.
    #[error("{scheme:?} lays out no storage for shape {:?}", shape.as_slice())]
    Layout {
        /// The shape of the tensor.
        shape: Shape,
        /// The scheme it is quantized under.
        scheme: QuantScheme,
    },
}

/// Round a scale up to the smallest value representable by the scale dtype that is no smaller.
///
/// Backends that keep scales in `f32` must apply this when quantizing, so that the scale they
/// divide by is the one that will actually be stored. Otherwise a tensor dequantizes differently
/// after a save/load round trip.
///
/// Up rather than to nearest, because a scale is derived from the largest magnitude it has to
/// cover. Rounding down puts that value past the end of the quantized range, where it clips, which
/// measured several times worse than the coarser step rounding up costs.
pub fn scale_to_dtype(scale: f32, dtype: ScaleDtype) -> f32 {
    dtype.round_up(scale)
}

/// Bytes the coarser scales of a tensor of `shape` take, zero for a one-level scheme.
pub fn coarser_scales_size(scheme: &QuantScheme, shape: &Shape) -> usize {
    scheme.levels().nth(1).map_or(0, |level| {
        level_shape(shape, &level).num_elements() * scale_size(level.dtype)
    })
}

/// Number of storage elements a tensor of `shape` occupies under `scheme`.
///
/// A packed store divides only the packed dimension, rounding that extent up on its own and
/// leaving the others intact, so a non-divisible extent pads once per line rather than once
/// over the flattened tensor, as [`QuantizedBytes::new`] lays it out. Flattening first would
/// under-count: a `[3, 3]` Q4 `PackedU32` tensor occupies `3 * ceil(3 / 8) = 3` words, not
/// `ceil(9 / 8) = 2`.
fn storage_elements(scheme: &QuantScheme, shape: &Shape) -> Option<usize> {
    let num_quants = scheme.num_quants();
    if num_quants == 0 {
        return None;
    }

    match scheme.store {
        QuantStore::PackedU32(packed_dim) | QuantStore::PackedNative(packed_dim) => {
            // PackedOrder treats a scalar as one line containing one value.
            if shape.is_empty() {
                return (packed_dim == 0).then_some(1);
            }
            let packed_dim = shape.num_dims().checked_sub(packed_dim.checked_add(1)?)?;
            let mut storage = shape.clone();
            if num_quants > 1 {
                storage[packed_dim] = storage[packed_dim].div_ceil(num_quants);
            }
            storage
                .iter()
                .try_fold(1usize, |elements, &dim| elements.checked_mul(dim))
        }
        QuantStore::Native => shape
            .iter()
            .try_fold(1usize, |elements, &dim| elements.checked_mul(dim)),
    }
}

/// Total bytes a tensor of `shape` occupies under `scheme`, laid out as [`QuantizedBytes::new`]
/// writes it: values, then block scales, then (for a two-level scheme) the per-tensor scale.
pub fn quantized_data_len(scheme: &QuantScheme, shape: &Shape) -> usize {
    try_quantized_data_len(scheme, shape)
        .expect("quantized tensor layout is invalid or overflows usize")
}

/// Try to calculate the number of bytes required to store quantized data with this shape and scheme.
///
/// Returns `None` when the scheme is invalid for the shape or a size calculation overflows.
/// This is suitable for validating untrusted serialized metadata.
pub(crate) fn try_quantized_data_len(scheme: &QuantScheme, shape: &Shape) -> Option<usize> {
    let value_bytes_per_element = match scheme.store {
        QuantStore::Native => core::mem::size_of::<i8>(),
        _ => scheme.size_bits_stored().div_ceil(8),
    };
    let value_bytes = storage_elements(scheme, shape)?.checked_mul(value_bytes_per_element)?;

    let mut scale_bytes = 0usize;
    for level in scheme.levels() {
        let mut past_rank = level.size.extents.iter().skip(shape.num_dims());
        if past_rank.any(|extent| *extent != level.size.rest) {
            return None;
        }
        let num_params = level_shape(shape, &level)
            .iter()
            .try_fold(1usize, |params, &blocks| params.checked_mul(blocks))?;
        scale_bytes = scale_bytes.checked_add(num_params.checked_mul(scale_size(level.dtype))?)?;
    }

    value_bytes.checked_add(scale_bytes)
}

/// Bytes the values of a tensor of `shape` take under `scheme`, before its scales.
fn value_bytes(scheme: &QuantScheme, shape: &Shape) -> usize {
    storage_elements(scheme, shape).expect("quantized tensor layout is invalid or overflows usize")
        * scheme.size_bits_stored().div_ceil(8)
}

/// Bytes per stored scale entry for the given scale dtype.
pub fn scale_size(dtype: ScaleDtype) -> usize {
    match dtype {
        ScaleDtype::F32 => 4,
        ScaleDtype::F16 | ScaleDtype::BF16 => 2,
        ScaleDtype::UE8M0 | ScaleDtype::UE4M3 => 1,
    }
}

/// Decode stored scale entries into f32.
fn decode_scales(bytes: &[u8], dtype: ScaleDtype) -> Vec<f32> {
    match dtype {
        ScaleDtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        ScaleDtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| crate::f16::from_ne_bytes([c[0], c[1]]).to_f32())
            .collect(),
        ScaleDtype::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| crate::bf16::from_ne_bytes([c[0], c[1]]).to_f32())
            .collect(),
        ScaleDtype::UE4M3 => bytes.iter().map(|b| e4m3::from_bits(*b).to_f32()).collect(),
        ScaleDtype::UE8M0 => bytes
            .iter()
            .map(|b| ue8m0::from_bits(*b).to_f32())
            .collect(),
    }
}

/// Encode f32 scales at the scale dtype for serialization.
fn encode_scales(scales: &[f32], dtype: ScaleDtype) -> Vec<u8> {
    match dtype {
        ScaleDtype::F32 => scales.iter().flat_map(|s| s.to_ne_bytes()).collect(),
        ScaleDtype::F16 => scales
            .iter()
            .flat_map(|s| crate::f16::from_f32(*s).to_ne_bytes())
            .collect(),
        ScaleDtype::BF16 => scales
            .iter()
            .flat_map(|s| crate::bf16::from_f32(*s).to_ne_bytes())
            .collect(),
        ScaleDtype::UE4M3 => scales
            .iter()
            .map(|s| e4m3::from_f32(*s).to_bits())
            .collect(),
        // `ue8m0::from_f32` rounds up, which is the rule for a scale and matches `scale_to_dtype`;
        // a scale reaching here has already been rounded onto the grid anyway.
        ScaleDtype::UE8M0 => scales
            .iter()
            .map(|s| ue8m0::from_f32(*s).to_bits())
            .collect(),
    }
}

fn read_bytes_to_i8(bytes: Bytes) -> Vec<i8> {
    match bytes.try_into_vec::<i8>() {
        Ok(val) => val,
        // Safety,
        //
        // `Vec<u8>` can be Re-interpreted as `Vec<i8>` since they share the same alignment.
        Err(bytes) => unsafe { core::mem::transmute::<Vec<u8>, Vec<i8>>(bytes.to_vec()) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn should_pack_unpack_quantization_parameters_per_tensor_symmetric() {
        // Quantized [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
        let scale = 0.03937008;
        let values = vec![0i8, 25, 51, 76, 102, 127];

        let q_bytes = QuantizedBytes::new(
            values.clone(),
            [2, 3],
            QuantScheme::default()
                .with_value(QuantValue::Q8S)
                .with_store(QuantStore::Native),
            &[scale],
            None,
        );

        let (q_values, qparams) = q_bytes.into_vec_i8();

        assert_eq!(qparams.block, vec![scale]);

        assert_eq!(q_values, values);
    }

    #[test]
    fn a_tensors_scale_is_one_element() {
        let shape = params_shape(&Shape::new([2, 3]), &QuantScheme::default());
        assert_eq!(shape, Shape::new([1]));
    }

    #[test]
    fn a_scale_per_row_is_a_grid_of_rows() {
        let shape = params_shape(&Shape::new([2, 3, 64]), &QuantScheme::fp8_per_row());
        assert_eq!(shape, Shape::new([2, 3, 1]));
    }

    #[test]
    fn a_coarser_level_of_rows_is_quantizable() {
        assert!(quantizable(&QuantScheme::mxfp4_row_factored()));
    }

    #[test]
    fn a_coarser_level_of_rows_is_a_grid_of_rows() {
        let shape = coarser_shape(&Shape::new([3, 64]), &QuantScheme::mxfp4_row_factored());
        assert_eq!(shape, Some(Shape::new([3, 1])));
    }

    /// Backends divide by what `scale_to_dtype` returns and hand that same value to
    /// `encode_scales`. If encoding moved it, a tensor would dequantize differently after a
    /// save/load round trip, so the codec has to leave an already-rounded scale alone.
    #[test]
    fn scale_to_dtype_survives_the_codec() {
        // Includes values that saturate (500), land in e4m3's subnormals (1e-3), and underflow
        // it entirely (7.7e-4).
        let scales = [0.5f32, 0.3, 1.0 / 3.0, 500.0, 1e-3, 7.7e-4];

        for dtype in [
            ScaleDtype::F32,
            ScaleDtype::F16,
            ScaleDtype::BF16,
            ScaleDtype::UE4M3,
            ScaleDtype::UE8M0,
        ] {
            let rounded: Vec<f32> = scales.iter().map(|s| scale_to_dtype(*s, dtype)).collect();
            let via_codec = decode_scales(&encode_scales(&rounded, dtype), dtype);

            assert_eq!(
                rounded, via_codec,
                "the codec moves a scale {dtype:?} can already represent"
            );
            // 500 is past what e4m3 can hold, so it saturates rather than rounding up.
            for (scale, rounded) in scales.iter().zip(&rounded).filter(|(s, _)| **s < 500.0) {
                assert!(
                    rounded >= scale,
                    "{scale} rounded down to {rounded} for {dtype:?}"
                );
            }
        }
    }

    /// The two scale regions have different widths, and the length assertion pins the layout as
    /// dense: nothing is padded between them.
    #[test]
    fn should_pack_unpack_two_level_scales() {
        // Exactly representable, so this pins the layout rather than the formats' rounding.
        let block_scales = [0.5f32, 0.125];
        let coarser = [3.0f32];
        let values = vec![0i8, 25, 51, 76, 102, 127, -128, -1];

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([
                BlockScale::per_block([4], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);

        let q_bytes =
            QuantizedBytes::new(values.clone(), [8], scheme, &block_scales, Some(&coarser));

        // 8 values, one byte per UE4M3 block scale, a 4 byte f32 per-tensor scale.
        assert_eq!(q_bytes.bytes.len(), 8 + 2 + 4);

        let (q_values, scales) = q_bytes.into_vec_i8();

        assert_eq!(q_values, values);
        assert_eq!(scales.block, block_scales);
        assert_eq!(scales.coarser, Some(coarser.to_vec()));
    }

    /// One `f32` a row after the block scales, row-major: the bytes a row-factored weight
    /// carries, read back row by row.
    #[test]
    fn should_pack_unpack_a_coarser_scale_for_each_row() {
        let block_scales = [1.0f32, 0.5, 0.25, 1.0];
        let coarser = [3.0f32, 0.75];
        let values = vec![1i8; 16];
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([
                BlockScale::per_block([4], ScaleDtype::UE8M0),
                BlockScale::per_block(
                    BlockSize::with_rest(&[BlockExtent::WholeAxis], BlockExtent::VALUE),
                    ScaleDtype::F32,
                ),
            ]);

        let q_bytes = QuantizedBytes::new(
            values.clone(),
            [2, 8],
            scheme,
            &block_scales,
            Some(&coarser),
        );

        // 16 values, one byte per ue8m0 block scale, a 4 byte f32 a row.
        assert_eq!(q_bytes.bytes.len(), 16 + 4 + 2 * 4);

        let (q_values, scales) = q_bytes.into_vec_i8();

        assert_eq!(q_values, values);
        assert_eq!(scales.block, block_scales);
        assert_eq!(scales.coarser, Some(coarser.to_vec()));
    }

    /// MXFP4's scale level: one `ue8m0` byte per block, no per-tensor scale. Serialization has to
    /// carry it like any other, or a model in that format cannot be written or read back.
    ///
    /// The scales here are powers of two, which is every value `ue8m0` has — so the round trip is
    /// exact and a mismatch is a real defect rather than the format's own rounding.
    #[test]
    fn should_pack_unpack_ue8m0_block_scales() {
        let block_scales = [0.25f32, 8.0];
        let values = vec![0i8, 25, 51, 76, 102, 127, -128, -1];

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_block([4], ScaleDtype::UE8M0)]);

        let q_bytes = QuantizedBytes::new(values.clone(), [8], scheme, &block_scales, None);

        // 8 values and one byte per block scale; no per-tensor scale rides along.
        assert_eq!(q_bytes.bytes.len(), 8 + 2);

        let (q_values, scales) = q_bytes.into_vec_i8();

        assert_eq!(q_values, values);
        assert_eq!(scales.block, block_scales);
        assert_eq!(scales.coarser, None);
    }

    /// A part of the wrong length is refused, naming it.
    #[test]
    fn parts_of_the_wrong_length_are_refused() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_block([32, 32], ScaleDtype::UE8M0)]);

        let refused = QuantizedBytes::from_parts(
            Bytes::from_bytes_vec(alloc::vec![0; 64 * 64]),
            &[0; 3],
            None,
            [64, 64],
            scheme,
        );

        assert!(matches!(
            refused,
            Err(QuantizedPartsError::Length {
                part: QuantizedPart::Scales,
                expected: 4,
                actual: 3
            })
        ));
    }

    #[test]
    #[should_panic(expected = "requires coarser scales")]
    fn two_level_scheme_without_coarser_scales_is_rejected() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([
                BlockScale::per_block([4], ScaleDtype::F32),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);

        QuantizedBytes::new(vec![0i8; 8], [8], scheme, &[0.5, 0.125], None);
    }

    #[test]
    #[should_panic(expected = "stores its coarser scales as f32")]
    fn a_narrower_per_tensor_scale_is_rejected() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([
                BlockScale::per_block([4], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F16),
            ]);

        QuantizedBytes::new(vec![0i8; 8], [8], scheme, &[0.5, 0.125], Some(&[3.0]));
    }

    /// What a backend answers `supports_dtype` with, so a scheme it declines here is one no path
    /// reaches: each of these panics further in, where the rule is relied on.
    #[test]
    fn quantizable_declines_what_no_backend_can_store() {
        assert!(quantizable(&QuantScheme::default()));
        assert!(quantizable(
            &QuantScheme::default().with_levels([BlockScale::per_block([4], ScaleDtype::F16)])
        ));
        assert!(quantizable(&QuantScheme::default().with_levels([
            BlockScale::per_block([4], ScaleDtype::UE4M3),
            BlockScale::per_tensor(ScaleDtype::F32)
        ])));

        // `ue8m0` stores a bare exponent, so its round-up is to the next power of two.
        assert!(quantizable(
            &QuantScheme::default().with_levels([BlockScale::per_block([4], ScaleDtype::UE8M0)])
        ));
        assert!(quantizable(
            &QuantScheme::default().with_levels([BlockScale::per_tensor(ScaleDtype::UE8M0)])
        ));
        // MXFP4, whose whole definition is that pairing.
        assert!(quantizable(
            &QuantScheme::default()
                .with_value(QuantValue::E2M1)
                .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
        ));

        // Block scales reaching f32's range land their largest at one under the coarser scale.
        assert!(quantizable(&QuantScheme::default().with_levels([
            BlockScale::per_block([4], ScaleDtype::F32),
            BlockScale::per_tensor(ScaleDtype::F32)
        ])));
        // A narrower coarser scale rounds away precision every block was normalized against.
        assert!(!quantizable(&QuantScheme::default().with_levels([
            BlockScale::per_block([4], ScaleDtype::UE4M3),
            BlockScale::per_tensor(ScaleDtype::BF16)
        ])));
    }

    /// `scale_size` is what the readers use to locate the scales in the buffer, so an encoding
    /// wider or narrower than it claims silently misreads every scale.
    #[test]
    fn encoded_scale_width_matches_scale_size() {
        // Powers of two, so `ue8m0` carries them exactly like the wider dtypes do.
        let scales = [0.5f32, 0.25, 0.125];

        for dtype in [
            ScaleDtype::F32,
            ScaleDtype::F16,
            ScaleDtype::BF16,
            ScaleDtype::UE4M3,
            ScaleDtype::UE8M0,
        ] {
            assert_eq!(
                encode_scales(&scales, dtype).len(),
                scale_size(dtype) * scales.len(),
                "encoded width disagrees with scale_size for {dtype:?}"
            );
        }
    }

    #[test]
    fn should_pack_unpack_ue4m3_block_scales() {
        // Exactly representable in e4m3, so the round trip is lossless and the test pins the
        // layout rather than the format's rounding.
        let scales = [0.5f32, 0.125];
        let values = vec![0i8, 25, 51, 76, 102, 127, -128, -1];

        let q_bytes = QuantizedBytes::new(
            values.clone(),
            [8],
            QuantScheme::default()
                .with_value(QuantValue::Q8S)
                .with_store(QuantStore::Native)
                .with_levels([BlockScale::per_block([4], ScaleDtype::UE4M3)]),
            &scales,
            None,
        );

        let (q_values, qparams) = q_bytes.into_vec_i8();

        assert_eq!(qparams.block, scales);
        assert_eq!(q_values, values);
    }
}
