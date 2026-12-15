//! Quantized tensor operations for the Flex backend.

use alloc::vec::Vec;
use burn_std::quantization::inner_level;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use burn_backend::{
    DType, ExecutionError, FloatDType, TensorData, TensorMetadata,
    ops::{IntTensorOps, QTensorOps},
    quantization::{
        BlockLayout, BlockSize, QuantScheme, QuantizationParametersPrimitive, QuantizedBytes,
        ScaleDtype, coarser_shape, params_shape, scale_to_dtype,
    },
    tensor::{Device, FloatTensor, IntTensor, QuantizedTensor},
};
use burn_std::{Bytes, Shape, Slice, SmallVec, bf16, f16};

use super::float_storage_as_f32;
use crate::{
    Flex, FlexQTensor, FlexTensor, Layout, quant_codes::QuantCodes, strided_index::StridedIter,
};

/// The blocks over `shape`, which must be a whole number of blocks along every axis.
fn block_layout(shape: &Shape, block: &BlockSize) -> BlockLayout {
    let blocks = BlockLayout::new(shape, block);
    assert!(
        blocks.divides(),
        "tensor {shape:?} is not a whole number of {block:?} blocks"
    );
    blocks
}

/// The largest magnitude in each block of `values`, laid out as `blocks`.
fn block_max_abs(values: &[f32], blocks: &BlockLayout) -> Vec<f32> {
    let mut peaks = alloc::vec![0.0f32; blocks.num_blocks()];
    for (index, &x) in values.iter().enumerate() {
        let peak = &mut peaks[blocks.block_of(index)];
        *peak = peak.max(x.abs());
    }
    peaks
}

impl QTensorOps<Flex> for Flex {
    fn q_from_data(data: TensorData, _device: &Device<Flex>) -> QuantizedTensor<Flex> {
        let scheme = match data.dtype() {
            DType::QFloat(scheme) => scheme,
            _ => panic!("Expected quantized dtype, got {:?}", data.dtype()),
        };

        let shape = data.shape().clone();

        let q_bytes = QuantizedBytes {
            shape: shape.clone(),
            bytes: data.into_bytes(),
            scheme,
        };

        let (values, qparams) = q_bytes.into_vec_i8();
        let tensor_data = TensorData::new(values, shape);
        let tensor = FlexTensor::from_data(tensor_data);

        FlexQTensor::new(tensor, scheme, qparams.block, qparams.coarser)
    }

    fn quantize_dynamic(tensor: FloatTensor<Flex>, scheme: &QuantScheme) -> QuantizedTensor<Flex> {
        let shape = tensor.shape();
        let tensor = tensor.to_contiguous();
        let float_data = float_storage_as_f32(&tensor);
        let (min, max) = scheme.value.range();
        let range = max - min;

        let (quantized, scales, coarser) = match (inner_level(scheme).size, scheme.levels().nth(1))
        {
            (BlockSize::TENSOR, None) => quantize_per_tensor(&float_data, scheme, range),
            (block, Some(coarser)) => quantize_two_level(
                &float_data,
                [
                    &block_layout(&shape, &block),
                    &BlockLayout::new(&shape, &coarser.size),
                ],
                scheme,
                range,
                coarser.dtype,
            ),
            (block, None) => {
                quantize_per_block(&float_data, &block_layout(&shape, &block), scheme, range)
            }
        };

        let bytes = Bytes::from_elems(quantized);
        let layout = Layout::contiguous(shape);
        let qt = FlexTensor::new(bytes, layout, DType::I8);

        FlexQTensor::new(qt, *scheme, scales, coarser)
    }

    fn quantize(
        tensor: FloatTensor<Flex>,
        scheme: &QuantScheme,
        qparams: QuantizationParametersPrimitive<Flex>,
    ) -> QuantizedTensor<Flex> {
        let shape = tensor.shape();
        let tensor = tensor.to_contiguous();
        let float_data = float_storage_as_f32(&tensor);

        // Extract and validate scales from the qparams tensor. The scales tensor
        // shares its dtype with the float element type, which can be any of
        // f32/f64/f16/bf16, so we normalise via float_storage_as_f32 instead of
        // assuming f32 storage.
        let scales_tensor = qparams.scales.to_contiguous();
        let scales_data = float_storage_as_f32(&scales_tensor);
        let scales: Vec<f32> = scales_data
            .iter()
            .copied()
            .map(|s| validated_scale(s, inner_level(scheme).dtype))
            .collect();

        let coarser = qparams.coarser.map(|coarser| {
            let dtype = (scheme.levels().nth(1))
                .expect("coarser scales should come with a two-level scheme")
                .dtype;
            let coarser = coarser.to_contiguous();
            (float_storage_as_f32(&coarser).iter())
                .map(|&scale| validated_scale(scale, dtype))
                .collect::<Vec<f32>>()
        });

        let quantized = match inner_level(scheme).size {
            BlockSize::TENSOR if coarser.is_none() => {
                let scale = scales[0];
                scheme.value.encode_all(&float_data, move |_| scale)
            }
            block_size => {
                let blocks = block_layout(&shape, &block_size);
                let coarser_at = CoarserScales::new(&shape, scheme, coarser.as_deref());
                scheme.value.encode_all(&float_data, |index| {
                    coarser_at.of(index) * scales[blocks.block_of(index)]
                })
            }
        };

        let bytes = Bytes::from_elems(quantized);
        let layout = Layout::contiguous(shape);
        let qt = FlexTensor::new(bytes, layout, DType::I8);

        FlexQTensor::new(qt, *scheme, scales, coarser)
    }

    fn dequantize(tensor: QuantizedTensor<Flex>, dtype: FloatDType) -> FloatTensor<Flex> {
        let shape = tensor.tensor.shape();
        let qt = tensor.tensor.to_contiguous();
        let q_data: &[i8] = qt.storage();

        let dequantized = match inner_level(&tensor.scheme).size {
            BlockSize::TENSOR if tensor.coarser.is_none() => {
                let scale = tensor.scales[0];
                tensor.scheme.value.decode_all(q_data, move |_| scale)
            }
            block_size => {
                let blocks = BlockLayout::new(&shape, &block_size);
                let coarser_at =
                    CoarserScales::new(&shape, &tensor.scheme, tensor.coarser.as_deref());
                tensor.scheme.value.decode_all(q_data, |index| {
                    coarser_at.of(index) * tensor.scales[blocks.block_of(index)]
                })
            }
        };

        let layout = Layout::contiguous(shape);
        match dtype {
            FloatDType::F32 | FloatDType::Flex32 => {
                FlexTensor::new(Bytes::from_elems(dequantized), layout, DType::F32)
            }
            FloatDType::F64 => {
                let data: Vec<f64> = dequantized.iter().map(|&v| v as f64).collect();
                FlexTensor::new(Bytes::from_elems(data), layout, DType::F64)
            }
            FloatDType::F16 => {
                let data: Vec<f16> = dequantized.iter().map(|&v| f16::from_f32(v)).collect();
                FlexTensor::new(Bytes::from_elems(data), layout, DType::F16)
            }
            FloatDType::BF16 => {
                let data: Vec<bf16> = dequantized.iter().map(|&v| bf16::from_f32(v)).collect();
                FlexTensor::new(Bytes::from_elems(data), layout, DType::BF16)
            }
        }
    }

    fn q_to_device(tensor: QuantizedTensor<Flex>, _device: &Device<Flex>) -> QuantizedTensor<Flex> {
        tensor
    }

    fn q_reshape(tensor: QuantizedTensor<Flex>, shape: Shape) -> QuantizedTensor<Flex> {
        reshape(tensor, shape)
    }

    async fn q_into_data(tensor: QuantizedTensor<Flex>) -> Result<TensorData, ExecutionError> {
        let shape = tensor.tensor.shape();
        let scheme = tensor.scheme;
        let qt = tensor.tensor.to_contiguous();
        let values: Vec<i8> = qt.storage::<i8>().to_vec();

        Ok(TensorData::quantized(
            values,
            shape.to_vec(),
            scheme,
            &tensor.scales,
            tensor.coarser.as_deref(),
        ))
    }

    fn q_swap_dims(
        tensor: QuantizedTensor<Flex>,
        dim1: usize,
        dim2: usize,
    ) -> QuantizedTensor<Flex> {
        let mut axes: Vec<_> = (0..tensor.rank()).collect();
        axes.swap(dim1, dim2);
        Self::q_permute(tensor, &axes)
    }

    fn q_permute(tensor: QuantizedTensor<Flex>, axes: &[usize]) -> QuantizedTensor<Flex> {
        permute(tensor, axes)
    }

    fn q_flip(tensor: QuantizedTensor<Flex>, axes: &[usize]) -> QuantizedTensor<Flex> {
        let scheme = tensor.scheme;
        block_safe_layout_op(tensor, scheme, |t| crate::ops::flip::flip(t, axes))
    }

    fn q_expand(tensor: QuantizedTensor<Flex>, shape: Shape) -> QuantizedTensor<Flex> {
        let scheme = tensor.scheme;
        block_safe_layout_op(tensor, scheme, |t| crate::ops::expand::expand(t, shape))
    }

    fn q_select(
        tensor: QuantizedTensor<Flex>,
        dim: usize,
        indices: IntTensor<Flex>,
    ) -> QuantizedTensor<Flex> {
        match inner_level(&tensor.scheme).size {
            BlockSize::TENSOR => FlexQTensor::new(
                crate::ops::gather_scatter::select::<i8>(tensor.tensor, dim, indices),
                tensor.scheme,
                tensor.scales,
                tensor.coarser,
            ),
            _ => {
                let scheme = tensor.scheme;
                let float_tensor = Flex::dequantize(tensor, FloatDType::F32);
                let result = crate::ops::gather_scatter::select::<f32>(float_tensor, dim, indices);
                Flex::quantize_dynamic(result, &scheme)
            }
        }
    }

    fn q_slice(tensor: QuantizedTensor<Flex>, slices: &[Slice]) -> QuantizedTensor<Flex> {
        let scheme = tensor.scheme;
        block_safe_layout_op(tensor, scheme, |t| crate::ops::slice::slice(t, slices))
    }

    fn q_argmax(
        tensor: QuantizedTensor<Flex>,
        dim: usize,
        out_dtype: burn_std::IntDType,
    ) -> IntTensor<Flex> {
        let result = if codes_order_as_values(&tensor) {
            crate::ops::reduce::argmax(tensor.tensor, dim)
        } else {
            crate::ops::reduce::argmax(Flex::dequantize(tensor, FloatDType::F32), dim)
        };
        if result.dtype() != DType::from(out_dtype) {
            Flex::int_cast(result, out_dtype)
        } else {
            result
        }
    }

    fn q_argmin(
        tensor: QuantizedTensor<Flex>,
        dim: usize,
        out_dtype: burn_std::IntDType,
    ) -> IntTensor<Flex> {
        let result = if codes_order_as_values(&tensor) {
            crate::ops::reduce::argmin(tensor.tensor, dim)
        } else {
            crate::ops::reduce::argmin(Flex::dequantize(tensor, FloatDType::F32), dim)
        };
        if result.dtype() != DType::from(out_dtype) {
            Flex::int_cast(result, out_dtype)
        } else {
            result
        }
    }

    fn q_gather(
        dim: usize,
        tensor: QuantizedTensor<Flex>,
        indices: IntTensor<Flex>,
    ) -> QuantizedTensor<Flex> {
        match inner_level(&tensor.scheme).size {
            BlockSize::TENSOR => FlexQTensor::new(
                crate::ops::gather_scatter::gather::<i8>(tensor.tensor, dim, indices),
                tensor.scheme,
                tensor.scales,
                tensor.coarser,
            ),
            _ => {
                let scheme = tensor.scheme;
                let float_tensor = Flex::dequantize(tensor, FloatDType::F32);
                let result = crate::ops::gather_scatter::gather::<f32>(float_tensor, dim, indices);
                Flex::quantize_dynamic(result, &scheme)
            }
        }
    }
}

/// `values` encoded under one scale over the whole tensor, with that scale.
fn quantize_per_tensor(
    values: &[f32],
    scheme: &QuantScheme,
    range: f32,
) -> (Vec<i8>, Vec<f32>, Option<Vec<f32>>) {
    let scale = validated_scale(
        block_max_abs_scale(values, range),
        inner_level(scheme).dtype,
    );
    let quantized = scheme.value.encode_all(values, move |_| scale);

    (quantized, alloc::vec![scale], None)
}

/// `values` encoded under one scale per block of the finest layout, each stored as its share of
/// its coarser block's scale in `coarser_dtype`, with the block scales and the coarser ones.
/// Each coarser scale puts the largest block scale under it where the finest dtype has it
/// ([`ScaleDtype::largest_under_coarser`]).
fn quantize_two_level(
    values: &[f32],
    [finest, coarser]: [&BlockLayout; 2],
    scheme: &QuantScheme,
    range: f32,
    coarser_dtype: ScaleDtype,
) -> (Vec<i8>, Vec<f32>, Option<Vec<f32>>) {
    let raw: Vec<f32> = block_max_abs(values, finest)
        .into_iter()
        .map(|alpha| 2.0 * alpha / range)
        .collect();
    // Each finest block lies in one coarser block, which any of its values names.
    let mut coarser_of = alloc::vec![0usize; finest.num_blocks()];
    let mut peaks = alloc::vec![0.0f32; coarser.num_blocks()];
    for index in 0..values.len() {
        let (block, cell) = (finest.block_of(index), coarser.block_of(index));
        coarser_of[block] = cell;
        peaks[cell] = peaks[cell].max(raw[block]);
    }

    let landing = inner_level(scheme)
        .dtype
        .largest_under_coarser(scheme.value);
    let coarser_scales: Vec<f32> = peaks
        .iter()
        .map(|&peak| validated_scale(peak / landing, coarser_dtype))
        .collect();
    let scales: Vec<f32> = (raw.iter().zip(&coarser_of))
        .map(|(&raw, &cell)| validated_scale(raw / coarser_scales[cell], inner_level(scheme).dtype))
        .collect();
    let quantized = scheme.value.encode_all(values, |index| {
        coarser_scales[coarser.block_of(index)] * scales[finest.block_of(index)]
    });

    (quantized, scales, Some(coarser_scales))
}

/// `values` encoded under one scale per block of `blocks`, with those scales.
fn quantize_per_block(
    values: &[f32],
    blocks: &BlockLayout,
    scheme: &QuantScheme,
    range: f32,
) -> (Vec<i8>, Vec<f32>, Option<Vec<f32>>) {
    let scales: Vec<f32> = block_max_abs(values, blocks)
        .into_iter()
        .map(|alpha| validated_scale(2.0 * alpha / range, inner_level(scheme).dtype))
        .collect();
    let quantized = scheme
        .value
        .encode_all(values, |index| scales[blocks.block_of(index)]);

    (quantized, scales, None)
}

/// The coarser scale each value of a tensor is under: one per block of the scheme's coarser
/// level, row-major over its grid, or one for every value of a one-level scheme.
struct CoarserScales<'a> {
    blocks: Option<(BlockLayout, &'a [f32])>,
}

impl<'a> CoarserScales<'a> {
    fn new(shape: &Shape, scheme: &QuantScheme, scales: Option<&'a [f32]>) -> Self {
        let blocks = (scheme.levels().nth(1).zip(scales))
            .map(|(level, scales)| (BlockLayout::new(shape, &level.size), scales));
        Self { blocks }
    }

    /// The coarser scale of the value at row-major `index`.
    fn of(&self, index: usize) -> f32 {
        (self.blocks.as_ref()).map_or(1.0, |(blocks, scales)| scales[blocks.block_of(index)])
    }
}

/// `axes` must permute the axes of `tensor`. Both scale grids follow the original
/// block extents, so compute them before updating the scheme.
fn permute(tensor: FlexQTensor, axes: &[usize]) -> FlexQTensor {
    let shape = tensor.shape();
    let mut scheme = tensor.scheme;
    let scales = permute_scales(tensor.scales, params_shape(&shape, &scheme), axes);
    let coarser = tensor
        .coarser
        .zip(coarser_shape(&shape, &scheme))
        .map(|(scales, grid)| permute_scales(scales, grid, axes));

    scheme.permute_dims(axes);
    FlexQTensor::new(tensor.tensor.permute(axes), scheme, scales, coarser)
}

/// `scales` holds one entry per cell of the original `grid` in row-major order.
/// For multiple scales, `axes` must permute all grid axes. A single scale stays
/// in place even when its grid has a different rank from the tensor.
fn permute_scales(scales: Vec<f32>, grid: Shape, axes: &[usize]) -> Vec<f32> {
    if scales.len() == 1 {
        return scales;
    }
    let layout = Layout::contiguous(grid).permute(axes);
    if layout.is_contiguous() {
        return scales;
    }
    StridedIter::new(&layout)
        .map(|index| scales[index])
        .collect()
}

fn reshape(tensor: FlexQTensor, shape: Shape) -> FlexQTensor {
    let current = tensor.tensor.layout().shape();
    if current == &shape {
        return tensor;
    }
    let mut scheme = tensor.scheme;
    scheme.reshape_packing_dim(shape.num_dims());
    if scheme
        .levels()
        .all(|level| preserves_blocks(current, &shape, level.size))
    {
        return FlexQTensor::new(
            tensor.tensor.reshape(shape),
            scheme,
            tensor.scales,
            tensor.coarser,
        );
    }
    block_safe_layout_op(tensor, scheme, |t| t.reshape(shape))
}

/// The shapes must have the same element count. Reuse scales only if each flat
/// index still selects the same block in the row-major grid.
fn preserves_blocks(from: &Shape, to: &Shape, block: BlockSize) -> bool {
    if block == BlockSize::TENSOR {
        return true;
    }
    if from.contains(&0) {
        // An empty row still has a scale, even though it has no values.
        let count = |shape: &Shape| block.num_blocks(shape).into_iter().product::<usize>();
        return count(from) == count(to);
    }
    block_axes(from, &block) == block_axes(to, &block)
}

/// Reduce a nonempty shape to (axis length, block width) pairs. Adjacent axes
/// flatten together when the inner axis shares one scale, or when each outer
/// position starts a new block and the inner axis ends on a block boundary.
fn block_axes(shape: &Shape, block: &BlockSize) -> SmallVec<[(usize, usize); 5]> {
    let mut axes = SmallVec::new();
    for (&len, extent) in shape
        .iter()
        .zip(block.extents_in_rank(shape.num_dims()))
        .filter(|&(&len, _)| len > 1)
    {
        let width = extent.values_of_axis(len).min(len);
        if let Some((outer_len, outer_width)) = axes.last_mut()
            && (width == len || (*outer_width == 1 && len.is_multiple_of(width)))
        {
            (*outer_len, *outer_width) = (*outer_len * len, *outer_width * width);
        } else {
            axes.push((len, width));
        }
    }
    axes
}

/// Apply a layout operation to a quantized tensor, which takes `scheme`, already rewritten by the
/// caller to follow the move as every other backend does. A block-quantized tensor is dequantized,
/// moved and requantized, since its blocks would no longer line up with its scales.
fn block_safe_layout_op(
    qtensor: FlexQTensor,
    scheme: QuantScheme,
    op: impl FnOnce(FlexTensor) -> FlexTensor,
) -> FlexQTensor {
    match inner_level(&qtensor.scheme).size {
        BlockSize::TENSOR => {
            FlexQTensor::new(op(qtensor.tensor), scheme, qtensor.scales, qtensor.coarser)
        }
        _ => {
            let float_tensor = Flex::dequantize(qtensor, FloatDType::F32);
            let result = op(float_tensor);
            Flex::quantize_dynamic(result, &scheme)
        }
    }
}

/// Whether comparing `tensor`'s codes compares its values: one positive scale over integer codes.
fn codes_order_as_values(tensor: &FlexQTensor) -> bool {
    inner_level(&tensor.scheme).size == BlockSize::TENSOR && !tensor.scheme.value.is_float()
}

/// Unrounded; callers round separately.
fn block_max_abs_scale(block: &[f32], range: f32) -> f32 {
    let alpha = block.iter().fold(0.0f32, |alpha, &x| alpha.max(x.abs()));
    2.0 * alpha / range
}

/// Only an exactly zero scale is replaced: the dtype's subnormals carry real information for a
/// small tensor, and the replacement goes back through the dtype because `f32::MIN_POSITIVE`
/// would itself encode to zero in a narrow one.
fn validated_scale(scale: f32, dtype: ScaleDtype) -> f32 {
    let scale = scale_to_dtype(scale, dtype);
    if scale > 0.0 && scale.is_finite() {
        scale
    } else {
        scale_to_dtype(f32::MIN_POSITIVE, dtype)
    }
}

// Tests kept here exercise flex-specific behavior: quantization scheme
// roundtrips, per-block / dynamic quantization, block-quantized layout
// ops (swap_dims / permute / select / flip), and f16/f64 dequantize
// dtype paths. Plain layout-preservation / select / slice / argmax /
// argmin / gather tests are covered generically in
// crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/
// so they run on every backend.
#[cfg(test)]
mod tests {
    use super::*;
    use burn_backend::{
        TensorMetadata,
        quantization::{BlockScale, QuantStore, QuantValue},
    };

    fn data_of(tensor: QuantizedTensor<Flex>) -> TensorData {
        burn_std::reader::try_read_sync(Flex::q_into_data(tensor))
            .expect("flex reads synchronously")
            .unwrap()
    }

    fn packed_q4() -> QuantScheme {
        QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_store(QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([8], ScaleDtype::F32)])
    }

    fn ramp(shape: [usize; 2]) -> FlexTensor {
        let values = (0..shape[0] * shape[1])
            .map(|i| (i as f32 * 0.37).sin())
            .collect::<Vec<_>>();
        FlexTensor::from_data(TensorData::new(values, shape))
    }

    #[test]
    fn a_packed_tensor_keeps_its_scheme_through_its_data() {
        let scheme = packed_q4();
        let quantized = Flex::quantize_dynamic(ramp([4, 16]), &scheme);
        assert_eq!(quantized.scheme, scheme);

        let data = data_of(quantized.clone());
        assert_eq!(data.dtype(), DType::QFloat(scheme));

        let reloaded = Flex::q_from_data(data.clone(), &Default::default());
        assert_eq!(reloaded.scheme, scheme);
        assert_eq!(data_of(reloaded).as_bytes(), data.as_bytes());
    }

    #[test]
    fn swapping_the_packed_axis_moves_the_store_with_it() {
        let per_tensor = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_store(QuantStore::PackedU32(0));
        for scheme in [per_tensor, packed_q4()] {
            let quantized = Flex::quantize_dynamic(ramp([16, 8]), &scheme);

            let swapped = Flex::q_swap_dims(quantized, 0, 1);
            assert_eq!(swapped.scheme.store, QuantStore::PackedU32(1));

            let direct = Flex::dequantize(swapped.clone(), FloatDType::F32);
            let reloaded = Flex::q_from_data(data_of(swapped), &Default::default());
            let reloaded = Flex::dequantize(reloaded, FloatDType::F32);
            assert_eq!(
                reloaded.to_contiguous().storage::<f32>(),
                direct.to_contiguous().storage::<f32>(),
                "{scheme:?}"
            );
        }
    }

    #[test]
    fn reshape_preserves_explicit_block_scales() {
        // Recalibrating the first block changes the scale from 1 to 3/7.
        let data = TensorData::quantized(
            vec![2i8, 3, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0],
            [2, 8],
            packed_q4(),
            &[1., 4.],
            None,
        );
        let tensor = Flex::q_from_data(data.clone(), &Default::default());

        for shape in [Shape::new([2, 8]), Shape::new([1, 2, 8]), Shape::new([16])] {
            let reshaped = Flex::q_reshape(tensor.clone(), shape.clone());
            assert_eq!(reshaped.shape(), shape);
            assert_eq!(data_of(reshaped).as_bytes(), data.as_bytes());
        }
    }

    #[test]
    fn reshape_rebuilds_scales_when_the_number_of_empty_rows_changes() {
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native)
            .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)]);
        let data = TensorData::quantized(Vec::<i8>::new(), [2, 0], scheme, &[1., 2.], None);
        let tensor = Flex::q_from_data(data, &Default::default());

        let reshaped = Flex::q_reshape(tensor, Shape::new([3, 0]));

        let reloaded = Flex::q_from_data(data_of(reshaped), &Default::default());
        assert_eq!(reloaded.scales.len(), 3);
    }

    #[test]
    fn reshape_preserves_blocks_spanning_an_unchanged_outer_axis() {
        let scheme = packed_q4().with_levels([BlockScale::per_block([2, 1, 8], ScaleDtype::F32)]);
        let mut codes = vec![0i8; 32];
        codes[0] = 2;
        codes[1] = 3;
        codes[8] = 1;
        let data = TensorData::quantized(codes, [2, 2, 8], scheme, &[1., 4.], None);
        let tensor = Flex::q_from_data(data.clone(), &Default::default());

        let reshaped = Flex::q_reshape(tensor, Shape::new([2, 1, 16]));

        assert_eq!(data_of(reshaped).as_bytes(), data.as_bytes());
    }

    #[test]
    fn reshape_regroups_rectangular_blocks_even_when_their_count_is_unchanged() {
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native)
            .with_levels([BlockScale::per_block([2, 2], ScaleDtype::F32)]);
        let data = TensorData::quantized(
            vec![126i8, 0, 127, 0, 127, 0, 0, 0],
            [2, 4],
            scheme,
            &[1., 2.],
            None,
        );
        let tensor = Flex::q_from_data(data, &Default::default());

        let reshaped = Flex::q_reshape(tensor, Shape::new([4, 2]));

        let result = Flex::dequantize(reshaped, FloatDType::F32);
        assert_eq!(
            result.storage::<f32>(),
            &[126., 0., 254., 0., 127., 0., 0., 0.]
        );
    }

    #[test]
    fn reshape_regroups_row_scales_even_when_inner_blocks_still_fit() {
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native).with_levels([
            BlockScale::per_block([2], ScaleDtype::F32),
            BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
        ]);
        let data = TensorData::quantized(
            vec![1i8, 127, 2, 127, 3, 127, 4, 127],
            [2, 4],
            scheme,
            &[1., 2., 3., 4.],
            Some(&[2., 5.]),
        );
        let tensor = Flex::q_from_data(data, &Default::default());

        let reshaped = Flex::q_reshape(tensor, Shape::new([4, 2]));

        let result = Flex::dequantize(reshaped, FloatDType::F32);
        assert_eq!(
            result.storage::<f32>(),
            &[2., 254., 8., 508., 45., 1905., 80., 2540.]
        );
    }

    #[test]
    fn a_reshape_that_drops_the_packed_axis_packs_innermost() {
        let q8 = QuantScheme::default().with_value(QuantValue::Q8S);
        for (scheme, flattened) in [
            (
                q8.with_store(QuantStore::PackedU32(0)),
                QuantStore::PackedU32(0),
            ),
            (
                q8.with_value(QuantValue::E2M1)
                    .with_store(QuantStore::PackedNative(0)),
                QuantStore::PackedNative(0),
            ),
        ] {
            let swapped = Flex::q_swap_dims(Flex::quantize_dynamic(ramp([4, 8]), &scheme), 0, 1);
            let expected = Flex::dequantize(swapped.clone(), FloatDType::F32);

            let reshaped = Flex::q_reshape(swapped, Shape::new([32]));

            assert_eq!(reshaped.scheme.store, flattened);
            let reloaded = Flex::q_from_data(data_of(reshaped), &Default::default());
            assert_eq!(
                Flex::dequantize(reloaded, FloatDType::F32).storage::<f32>(),
                expected.to_contiguous().storage::<f32>(),
                "{scheme:?}"
            );
        }
    }

    #[test]
    fn global_reductions_follow_a_swap_of_the_packed_axis() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::PackedU32(0));
        let swapped = Flex::q_swap_dims(Flex::quantize_dynamic(ramp([4, 8]), &scheme), 0, 1);
        let values = Flex::dequantize(swapped.clone(), FloatDType::F32)
            .to_contiguous()
            .storage::<f32>()
            .to_vec();
        let reduced = |tensor: QuantizedTensor<Flex>| {
            Flex::dequantize(tensor, FloatDType::F32).storage::<f32>()[0]
        };

        assert_eq!(
            reduced(Flex::q_max(swapped.clone())),
            values.iter().copied().fold(f32::MIN, f32::max)
        );
        assert_eq!(
            reduced(Flex::q_min(swapped.clone())),
            values.iter().copied().fold(f32::MAX, f32::min)
        );
        assert_eq!(
            reduced(Flex::q_max_abs(swapped)).abs(),
            values.iter().map(|value| value.abs()).fold(0.0, f32::max)
        );
    }

    #[test]
    fn float_formats_reconstruct_values_on_their_grid() {
        for (value, values) in [
            (
                QuantValue::E2M1,
                [0.0, 0.5, -1.5, 6.0, -3.0, 2.0, 4.0, -6.0],
            ),
            (
                QuantValue::E4M3,
                [448.0, -2.5, 0.125, 1.0, -0.0, 3.5, -448.0, 64.0],
            ),
        ] {
            let scheme = QuantScheme::default()
                .with_value(value)
                .with_store(QuantStore::Native);
            let input = FlexTensor::from_data(TensorData::new(values.to_vec(), [8]));

            let output = Flex::dequantize(Flex::quantize_dynamic(input, &scheme), FloatDType::F32);

            assert_eq!(output.to_contiguous().storage::<f32>(), values, "{value:?}");
        }
    }

    #[test]
    fn argmax_over_float_codes_follows_the_values() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::Native);
        let input = FlexTensor::from_data(TensorData::new(vec![-6.0f32, -1.0, 0.5, -0.5], [1, 4]));
        let quantized = Flex::quantize_dynamic(input, &scheme);

        let argmax = Flex::q_argmax(quantized.clone(), 1, burn_std::IntDType::I64);
        let argmin = Flex::q_argmin(quantized, 1, burn_std::IntDType::I64);

        assert_eq!(argmax.to_contiguous().storage::<i64>(), [2]);
        assert_eq!(argmin.to_contiguous().storage::<i64>(), [0]);
    }

    #[test]
    fn float_schemes_keep_their_layout_through_their_data() {
        let mxfp4 = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)]);
        for scheme in [
            QuantScheme::default().with_value(QuantValue::E4M3),
            QuantScheme::default()
                .with_value(QuantValue::E5M2)
                .with_store(QuantStore::Native),
            mxfp4,
            mxfp4.with_store(QuantStore::PackedNative(0)),
        ] {
            let quantized = Flex::quantize_dynamic(ramp([4, 32]), &scheme);
            let data = data_of(quantized.clone());
            assert_eq!(data.dtype(), DType::QFloat(scheme));

            let reloaded = Flex::q_from_data(data.clone(), &Default::default());
            assert_eq!(
                data_of(reloaded.clone()).as_bytes(),
                data.as_bytes(),
                "{scheme:?}"
            );
            assert_eq!(
                Flex::dequantize(reloaded, FloatDType::F32)
                    .to_contiguous()
                    .storage::<f32>(),
                Flex::dequantize(quantized, FloatDType::F32)
                    .to_contiguous()
                    .storage::<f32>(),
                "{scheme:?}"
            );
        }
    }

    #[test]
    fn test_quantize_dequantize_roundtrip() {
        // Create a float tensor
        let values = vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [2, 3]));

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        // Compute scale: symmetric, so scale = 2 * max(|min|, |max|) / (b - a)
        // max_abs = 5.0, range = 127 - (-127) = 254
        // scale = 2 * 5.0 / 254 = 0.03937008
        let scale: f32 = 2.0 * 5.0 / 254.0;
        let scales_tensor = FlexTensor::from_data(TensorData::new(vec![scale], [1]));

        let qparams = QuantizationParametersPrimitive {
            scales: scales_tensor,
            coarser: None,
        };

        // Quantize
        let qtensor = Flex::quantize(tensor, &scheme, qparams);
        assert_eq!(qtensor.tensor.shape().to_vec(), vec![2, 3]);
        assert_eq!(qtensor.tensor.dtype(), DType::I8);

        // Check quantized values
        let q_vals: &[i8] = qtensor.tensor.storage();
        // 0 / 0.03937 = 0, 1 / 0.03937 = 25.4 -> 25, etc.
        assert_eq!(q_vals[0], 0);
        assert_eq!(q_vals[1], 25);
        assert_eq!(q_vals[5], 127);

        // Dequantize
        let result = Flex::dequantize(qtensor, FloatDType::F32);
        assert_eq!(result.shape().to_vec(), vec![2, 3]);
        assert_eq!(result.dtype(), DType::F32);

        let result_vals: &[f32] = result.storage();
        // Values should be approximately equal (quantization introduces small errors)
        for (orig, deq) in values.iter().zip(result_vals.iter()) {
            assert!((orig - deq).abs() < 0.05, "orig={orig}, dequantized={deq}");
        }
    }

    #[test]
    fn test_quantize_dequantize_negative_values() {
        let values = vec![-3.0f32, -1.5, 0.0, 1.5, 3.0];
        let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [5]));

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        let scale: f32 = 2.0 * 3.0 / 254.0;
        let scales_tensor = FlexTensor::from_data(TensorData::new(vec![scale], [1]));

        let qparams = QuantizationParametersPrimitive {
            scales: scales_tensor,
            coarser: None,
        };

        let qtensor = Flex::quantize(tensor, &scheme, qparams);
        let result = Flex::dequantize(qtensor, FloatDType::F32);
        let result_vals: &[f32] = result.storage();

        for (orig, deq) in values.iter().zip(result_vals.iter()) {
            assert!((orig - deq).abs() < 0.05, "orig={orig}, dequantized={deq}");
        }
    }

    #[test]
    fn test_q_from_data_into_data_roundtrip() {
        // Create quantized TensorData the standard way
        let values = vec![0i8, 25, 51, 76, 102, 127];
        let scale = 0.03937008f32;
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        let data = TensorData::quantized(values.clone(), [2, 3], scheme, &[scale], None);

        // Load into FlexQTensor
        let qtensor = Flex::q_from_data(data, &Default::default());
        assert_eq!(qtensor.tensor.shape().to_vec(), vec![2, 3]);
        assert_eq!(qtensor.scales, vec![scale]);

        // Dequantize and check values
        let float_tensor = Flex::dequantize(qtensor, FloatDType::F32);
        let result: &[f32] = float_tensor.storage();
        assert!((result[0]).abs() < 0.01); // 0 * scale ~ 0
        assert!((result[5] - 5.0).abs() < 0.05); // 127 * scale ~ 5.0
    }

    #[test]
    fn test_quantize_zero_tensor() {
        let values = vec![0.0f32; 4];
        let tensor = FlexTensor::from_data(TensorData::new(values, [4]));

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        // Scale of 0 should be handled gracefully
        let scales_tensor = FlexTensor::from_data(TensorData::new(vec![0.0f32], [1]));
        let qparams = QuantizationParametersPrimitive {
            scales: scales_tensor,
            coarser: None,
        };

        let qtensor = Flex::quantize(tensor, &scheme, qparams);
        let q_vals: &[i8] = qtensor.tensor.storage();
        assert_eq!(q_vals, &[0, 0, 0, 0]);
    }

    /// The scale a narrow dtype can represent is coarser than the exact one, so the stored scale
    /// must reflect the dtype rather than staying at full `f32` precision. Before scales were
    /// rounded, every scale dtype produced byte-identical results here.
    #[test]
    fn test_quantize_dynamic_honors_scale_dtype_precision() {
        // 4.5 / 127 is not representable in e4m3, so rounding is observable.
        let values = vec![-3.0f32, -1.5, 0.0, 1.5, 3.0, 4.5];
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        let quantize_with = |dtype| {
            let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [2, 3]));
            Flex::quantize_dynamic(tensor, &scheme.with_levels([BlockScale::per_tensor(dtype)]))
                .scales[0]
        };

        let exact = quantize_with(ScaleDtype::F32);
        let coarse = quantize_with(ScaleDtype::UE4M3);

        assert_ne!(
            exact, coarse,
            "UE4M3 scale should differ from the exact f32 scale"
        );
        assert_eq!(
            coarse,
            scale_to_dtype(exact, ScaleDtype::UE4M3),
            "stored scale should be the exact scale rounded to the scale dtype"
        );
    }

    #[test]
    fn test_quantize_dynamic_roundtrip() {
        let values = vec![-3.0f32, -1.5, 0.0, 1.5, 3.0, 4.5];
        let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [2, 3]));

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);
        assert_eq!(qtensor.tensor.shape().to_vec(), vec![2, 3]);
        assert_eq!(qtensor.scales.len(), 1);

        // Scale should be 2 * 4.5 / 254
        let expected_scale: f32 = 2.0 * 4.5 / 254.0;
        assert!(
            (qtensor.scales[0] - expected_scale).abs() < 1e-6,
            "scale={}, expected={}",
            qtensor.scales[0],
            expected_scale
        );

        let result = Flex::dequantize(qtensor, FloatDType::F32);
        let result_vals: &[f32] = result.storage();
        for (orig, deq) in values.iter().zip(result_vals.iter()) {
            assert!((orig - deq).abs() < 0.1, "orig={orig}, dequantized={deq}");
        }
    }

    #[test]
    fn test_per_block_quantize_dequantize() {
        use burn_std::quantization::BlockSize;

        let values = vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [8]));

        let block_size = BlockSize::new([4]);
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([BlockScale::per_block(block_size, ScaleDtype::F32)])
            .with_store(QuantStore::Native);

        // Block 1: [0, 1, 2, 3] -> max_abs=3, scale = 6/254
        // Block 2: [4, 5, 6, 7] -> max_abs=7, scale = 14/254
        let scale_1: f32 = 2.0 * 3.0 / 254.0;
        let scale_2: f32 = 2.0 * 7.0 / 254.0;
        let scales_tensor = FlexTensor::from_data(TensorData::new(vec![scale_1, scale_2], [2]));

        let qparams = QuantizationParametersPrimitive {
            scales: scales_tensor,
            coarser: None,
        };

        let qtensor = Flex::quantize(tensor, &scheme, qparams);
        assert_eq!(qtensor.scales.len(), 2);

        let result = Flex::dequantize(qtensor, FloatDType::F32);
        let result_vals: &[f32] = result.storage();

        for (orig, deq) in values.iter().zip(result_vals.iter()) {
            assert!((orig - deq).abs() < 0.1, "orig={orig}, dequantized={deq}");
        }
    }

    #[test]
    fn test_quantize_dynamic_takes_a_scale_per_row() {
        use burn_std::quantization::{BlockExtent, BlockSize};

        let values = vec![0.0f32, 1.0, 2.0, 3.0, 40.0, 50.0, 60.0, 70.0];
        let tensor = FlexTensor::from_data(TensorData::new(values, [2, 4]));
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([BlockScale::per_block(
                BlockSize::with_rest(&[BlockExtent::WholeAxis], BlockExtent::VALUE),
                ScaleDtype::F32,
            )])
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);
        assert_eq!(qtensor.scales, vec![3.0 / 127.0, 70.0 / 127.0]);
    }

    #[test]
    fn test_quantize_dynamic_block() {
        use burn_std::quantization::BlockSize;

        let values = vec![-2.0f32, -1.0, 0.0, 1.0, 4.0, 5.0, 6.0, 7.0];
        let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [8]));

        let block_size = BlockSize::new([4]);
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([BlockScale::per_block(block_size, ScaleDtype::F32)])
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);
        assert_eq!(qtensor.scales.len(), 2);

        // Block 1: [-2, -1, 0, 1] -> alpha=2, scale = 4/254
        // Block 2: [4, 5, 6, 7] -> alpha=7, scale = 14/254
        let expected_scale_1: f32 = 2.0 * 2.0 / 254.0;
        let expected_scale_2: f32 = 2.0 * 7.0 / 254.0;
        assert!((qtensor.scales[0] - expected_scale_1).abs() < 1e-6);
        assert!((qtensor.scales[1] - expected_scale_2).abs() < 1e-6);

        let result = Flex::dequantize(qtensor, FloatDType::F32);
        let result_vals: &[f32] = result.storage();
        for (orig, deq) in values.iter().zip(result_vals.iter()) {
            assert!((orig - deq).abs() < 0.1, "orig={orig}, dequantized={deq}");
        }
    }

    #[test]
    fn test_quantize_dynamic_q8f() {
        // Q8F uses asymmetric range [-128, 127]
        let values = vec![-5.0f32, -2.5, 0.0, 2.5, 5.0, 7.5];
        let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [6]));

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8F)
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);

        // Q8F range: [-128, 127], so range = 255
        // alpha = 7.5, scale = 2 * 7.5 / 255
        let expected_scale: f32 = 2.0 * 7.5 / 255.0;
        assert!(
            (qtensor.scales[0] - expected_scale).abs() < 1e-6,
            "scale={}, expected={}",
            qtensor.scales[0],
            expected_scale
        );

        let result = Flex::dequantize(qtensor, FloatDType::F32);
        let result_vals: &[f32] = result.storage();
        for (orig, deq) in values.iter().zip(result_vals.iter()) {
            assert!((orig - deq).abs() < 0.1, "orig={orig}, dequantized={deq}");
        }
    }

    #[test]
    fn swap_dims_preserves_explicit_block_scales() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([BlockScale::per_block([2], ScaleDtype::F32)])
            .with_store(QuantStore::Native);
        // Recalibrating the first block would change its scale from 1 to 100/127.
        let data = TensorData::quantized(
            vec![1i8, 100, 2, 3, 4, 5, 6, 7],
            [2, 4],
            scheme,
            &[1., 2., 3., 4.],
            None,
        );
        let tensor = Flex::q_from_data(data, &Default::default());

        let swapped = Flex::q_swap_dims(tensor, 0, 1);

        assert_eq!(swapped.scales, [1., 3., 2., 4.]);
        let result = Flex::dequantize(swapped, FloatDType::F32);
        assert_eq!(result.shape(), Shape::new([4, 2]));
        assert_eq!(
            result.storage::<f32>(),
            &[1., 12., 100., 15., 4., 24., 6., 28.]
        );
    }

    #[test]
    fn transpose_keeps_the_coarser_scale_when_one_block_covers_the_tensor() {
        use burn_std::quantization::BlockExtent::{self, WholeAxis};

        // On a matrix the batch axis is absent, so permuting this block yields TENSOR.
        let block = BlockSize::with_rest(&[BlockExtent::VALUE, WholeAxis, WholeAxis], WholeAxis);
        let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native).with_levels([
            BlockScale::per_block(block, ScaleDtype::F16),
            BlockScale::per_tensor(ScaleDtype::F32),
        ]);
        let data = TensorData::quantized(vec![1i8, 2, 3, 4], [2, 2], scheme, &[2.], Some(&[3.]));
        let tensor = Flex::q_from_data(data, &Default::default());

        let result = Flex::dequantize(Flex::q_transpose(tensor), FloatDType::F32);

        assert_eq!(result.storage::<f32>(), &[6., 18., 12., 24.]);
    }

    #[test]
    fn quantize_uses_both_per_tensor_scales() {
        let input = FlexTensor::from_data([6.0f32, -24.0].into());
        let params = QuantizationParametersPrimitive {
            scales: FlexTensor::from_data([2.0f32].into()),
            coarser: Some(FlexTensor::from_data([3.0f32].into())),
        };

        let quantized = Flex::quantize(input, &two_per_tensor_levels(), params);

        assert_eq!(quantized.tensor.storage::<i8>(), &[1, -4]);
    }

    #[test]
    fn quantize_dynamic_preserves_both_per_tensor_scales() {
        // A Q8S peak of 254 gives an effective scale of 2.
        let input = FlexTensor::from_data([254.0f32, -6.0].into());

        let quantized = Flex::quantize_dynamic(input, &two_per_tensor_levels());
        let result = Flex::dequantize(quantized, FloatDType::F32);

        assert_eq!(result.storage::<f32>(), &[254., -6.]);
    }

    fn two_per_tensor_levels() -> QuantScheme {
        QuantScheme::new(QuantValue::Q8S, QuantStore::Native).with_levels([
            BlockScale::per_tensor(ScaleDtype::F16),
            BlockScale::per_tensor(ScaleDtype::F32),
        ])
    }

    #[test]
    fn permute_moves_both_scale_grids_with_the_codes() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([
                BlockScale::per_block([2], ScaleDtype::F32),
                BlockScale::per_block([4], ScaleDtype::F32),
            ])
            .with_store(QuantStore::Native);
        let data = TensorData::quantized(
            (1i8..=16).collect(),
            [2, 2, 4],
            scheme,
            &[1., 2., 3., 4., 5., 6., 7., 8.],
            Some(&[2., 3., 5., 7.]),
        );
        let tensor = Flex::q_from_data(data, &Default::default());
        let expected = Flex::dequantize(tensor.clone(), FloatDType::F32).permute(&[1, 2, 0]);

        let permuted = Flex::q_permute(tensor, &[1, 2, 0]);

        assert_eq!(permuted.coarser, Some(vec![2., 5., 3., 7.]));
        let result = Flex::dequantize(permuted, FloatDType::F32);
        assert_eq!(
            result.storage::<f32>(),
            expected.to_contiguous().storage::<f32>()
        );
    }

    #[test]
    fn test_block_quantized_select() {
        use burn_std::quantization::BlockSize;

        // 2x4 tensor, 2 blocks of 4
        let values = vec![1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let tensor = FlexTensor::from_data(TensorData::new(values, [2, 4]));

        let block_size = BlockSize::new([4]);
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([BlockScale::per_block(block_size, ScaleDtype::F32)])
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);

        // Select row 1 -> [10, 20, 30, 40]
        let indices = FlexTensor::from_data(TensorData::new(vec![1i64], [1]));
        let selected = Flex::q_select(qtensor, 0, indices);
        assert_eq!(selected.tensor.shape().to_vec(), vec![1, 4]);

        let result = Flex::dequantize(selected, FloatDType::F32);
        let result_vals: &[f32] = result.storage();
        let expected = [10.0f32, 20.0, 30.0, 40.0];
        for (exp, deq) in expected.iter().zip(result_vals.iter()) {
            assert!((exp - deq).abs() < 0.5, "expected={exp}, dequantized={deq}");
        }
    }

    #[test]
    fn test_block_quantized_flip_dequantize() {
        use burn_std::quantization::BlockSize;

        let values = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let tensor = FlexTensor::from_data(TensorData::new(values, [2, 4]));

        let block_size = BlockSize::new([4]);
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([BlockScale::per_block(block_size, ScaleDtype::F32)])
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);

        // Flip along axis 0: [[5,6,7,8],[1,2,3,4]]
        let flipped = Flex::q_flip(qtensor, &[0]);
        assert_eq!(flipped.tensor.shape().to_vec(), vec![2, 4]);

        let result = Flex::dequantize(flipped, FloatDType::F32);
        let result_vals: &[f32] = result.storage();
        let expected = [5.0f32, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0];
        for (exp, deq) in expected.iter().zip(result_vals.iter()) {
            assert!(
                (exp - deq).abs() < 0.15,
                "expected={exp}, dequantized={deq}"
            );
        }
    }

    #[test]
    fn test_quantize_dynamic_f64_tensor() {
        use burn_backend::quantization::QuantValue;

        let values = vec![0.0f64, 1.0, 2.0, 3.0, 4.0, 5.0];
        let tensor = FlexTensor::new(
            Bytes::from_elems(values),
            Layout::contiguous([6].into()),
            DType::F64,
        );
        assert_eq!(tensor.dtype(), DType::F64);

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);
        assert_eq!(qtensor.tensor.dtype(), DType::I8);

        // Dequantize and verify round-trip accuracy
        let result = Flex::dequantize(qtensor, FloatDType::F32);
        let result_vals: &[f32] = result.storage();
        let expected = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        for (exp, deq) in expected.iter().zip(result_vals.iter()) {
            assert!(
                (exp - deq).abs() < 0.15,
                "expected={exp}, dequantized={deq}"
            );
        }
    }

    #[test]
    fn test_dequantize_f64() {
        let values = vec![0.0f32, 1.0, 2.0, 3.0];
        let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [4]));

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);
        let result = Flex::dequantize(qtensor, FloatDType::F64);
        assert_eq!(result.dtype(), DType::F64);
        let result_vals: &[f64] = result.storage();
        for (orig, deq) in values.iter().zip(result_vals.iter()) {
            assert!(
                (*orig as f64 - deq).abs() < 0.05,
                "orig={orig}, dequantized={deq}"
            );
        }
    }

    #[test]
    fn test_dequantize_f16() {
        let values = vec![0.0f32, 1.0, 2.0, 3.0];
        let tensor = FlexTensor::from_data(TensorData::new(values.clone(), [4]));

        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native);

        let qtensor = Flex::quantize_dynamic(tensor, &scheme);
        let result = Flex::dequantize(qtensor, FloatDType::F16);
        assert_eq!(result.dtype(), DType::F16);
        let result_vals: &[f16] = result.storage();
        for (orig, deq) in values.iter().zip(result_vals.iter()) {
            assert!(
                (*orig - f32::from(*deq)).abs() < 0.05,
                "orig={orig}, dequantized={deq}"
            );
        }
    }
}
