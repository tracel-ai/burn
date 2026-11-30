//! Moving a tensor that is already quantized to another scheme, and joining quantized tensors,
//! exactly wherever the schemes allow it.

use alloc::vec::Vec;
use burn_std::Shape;
use burn_std::quantization::{BlockLayout, QuantScheme, QuantizedBytes, ScaleDtype, inner_level};

/// How a tensor quantized under one scheme reaches another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantConversion {
    /// The same scheme: the tensor as it is.
    Copy,
    /// The same values under the same blocks of power-of-two scales, a coarser level added over
    /// them: each block scale becomes its offset from its coarser block's scale, computed from
    /// the exponents alone, so every value decodes as it did.
    Relevel,
    /// Every other pair: decoded, then quantized again, lossy where the target holds less.
    Requantize,
}

impl QuantConversion {
    /// How a tensor under `from` reaches `to`.
    pub fn between(from: &QuantScheme, to: &QuantScheme) -> Self {
        if from == to {
            return Self::Copy;
        }
        let from_levels = from.levels().count();
        let mut to_levels = to.levels();
        let (Some(to_inner), Some(to_coarser), None) =
            (to_levels.next(), to_levels.next(), to_levels.next())
        else {
            return Self::Requantize;
        };
        let from_inner = inner_level(from);
        let relevels = from.value == to.value
            && from_levels == 1
            && from_inner == to_inner
            && from_inner.dtype == ScaleDtype::UE8M0
            && to_coarser.dtype == ScaleDtype::F32;
        match relevels {
            true => Self::Relevel,
            false => Self::Requantize,
        }
    }
}

/// `bytes` moved to `to`, for a pair [`QuantConversion::between`] names
/// [`Relevel`](QuantConversion::Relevel). Each coarser scale is `2^r`, `r` being the largest
/// exponent of the blocks under it less where `to` lands its largest block
/// ([`largest_under_coarser`](ScaleDtype::largest_under_coarser)); each block scale is
/// `2^(e - r)`, held at `2^-127` more than 127 octaves below, which no 8-bit decode tells from
/// zero.
///
/// # Panics
///
/// When a block scale is NaN, which `ue8m0` stores as its 255.
pub fn relevel(bytes: QuantizedBytes, to: QuantScheme) -> QuantizedBytes {
    let shape = bytes.shape.clone();
    let (codes, scales) = bytes.into_vec_i8();
    let inner = inner_level(&to);
    let coarser = to
        .levels()
        .nth(1)
        .expect("a relevel adds a coarser level, so the target states two");
    let blocks = BlockLayout::new(&shape, &inner.size);
    let cells = BlockLayout::new(&shape, &coarser.size);
    let landing = exponent_of(inner.dtype.largest_under_coarser(to.value));

    let exponents: Vec<i32> = scales
        .block
        .iter()
        .map(|&scale| exponent_of(scale))
        .collect();
    let mut cell_of = alloc::vec![0usize; blocks.num_blocks()];
    let mut peaks = alloc::vec![i32::MIN; cells.num_blocks()];
    for index in 0..shape.num_elements() {
        let (block, cell) = (blocks.block_of(index), cells.block_of(index));
        cell_of[block] = cell;
        peaks[cell] = peaks[cell].max(exponents[block]);
    }
    let lifts: Vec<i32> = peaks.iter().map(|&peak| peak - landing).collect();
    let block_scales: Vec<f32> = (exponents.iter().zip(&cell_of))
        .map(|(&e, &cell)| power_of_two((e - lifts[cell]).max(-127)))
        .collect();
    let coarser_scales: Vec<f32> = lifts.iter().map(|&r| power_of_two(r)).collect();

    QuantizedBytes::new(codes, shape, to, &block_scales, Some(&coarser_scales))
}

/// How quantized tensors join along one dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantJoin {
    /// One scheme, and every part a whole number of each level's blocks along the dimension: the
    /// codes join, and so do each level's scales, so every value decodes as it did.
    Exact,
    /// Every other case: decoded, joined, then quantized again under the first part's scheme.
    Requantize,
}

impl QuantJoin {
    /// How parts of `shapes`, each under its scheme in `schemes`, join along `dim`. A level's
    /// block must reach as far along `dim` in each part as in the joined tensor, and divide each
    /// part: a block over the whole axis, or the whole tensor, spans every part once joined, and
    /// no part's scale is that block's.
    pub fn of(schemes: &[QuantScheme], shapes: &[Shape], dim: usize) -> Self {
        let Some(first) = schemes.first() else {
            return Self::Requantize;
        };
        let joined = joined_shape(shapes, dim);
        let whole_blocks = first.levels().all(|level| {
            let extent = level.size.values(joined.as_slice())[dim];
            shapes.iter().all(|shape| {
                level.size.values(shape.as_slice())[dim] == extent
                    && shape[dim].is_multiple_of(extent)
            })
        });
        match schemes.iter().all(|scheme| scheme == first) && whole_blocks {
            true => Self::Exact,
            false => Self::Requantize,
        }
    }
}

/// The shape of `shapes` joined along `dim`.
fn joined_shape(shapes: &[Shape], dim: usize) -> Shape {
    let mut joined: Vec<usize> = shapes[0].as_slice().to_vec();
    joined[dim] = shapes.iter().map(|shape| shape[dim]).sum();
    Shape::from(joined)
}

/// `parts` joined along `dim`, for parts [`QuantJoin::of`] names [`Exact`](QuantJoin::Exact).
pub fn join(parts: Vec<QuantizedBytes>, dim: usize) -> QuantizedBytes {
    let scheme = parts[0].scheme;
    let shapes: Vec<Shape> = parts.iter().map(|part| part.shape.clone()).collect();
    let inner = inner_level(&scheme);
    let coarser = scheme.levels().nth(1);
    let decoded: Vec<_> = parts.into_iter().map(QuantizedBytes::into_vec_i8).collect();

    let codes = join_row_major(
        decoded
            .iter()
            .zip(&shapes)
            .map(|((codes, _), shape)| (codes.as_slice(), shape.as_slice().to_vec())),
        dim,
    );
    let block = join_row_major(
        decoded.iter().zip(&shapes).map(|((_, scales), shape)| {
            (
                scales.block.as_slice(),
                inner.size.num_blocks(shape.as_slice()),
            )
        }),
        dim,
    );
    let coarser_scales = coarser.map(|level| {
        join_row_major(
            decoded.iter().zip(&shapes).map(|((_, scales), shape)| {
                let scales = scales
                    .coarser
                    .as_deref()
                    .expect("a two-level scheme decodes its coarser scales");
                (scales, level.size.num_blocks(shape.as_slice()))
            }),
            dim,
        )
    });

    QuantizedBytes::new(
        codes,
        joined_shape(&shapes, dim),
        scheme,
        &block,
        coarser_scales.as_deref(),
    )
}

/// Row-major grids, each with its extents, joined along `dim`; every other extent is the same.
fn join_row_major<'a, T: Copy + 'a>(
    parts: impl Iterator<Item = (&'a [T], Vec<usize>)>,
    dim: usize,
) -> Vec<T> {
    let parts: Vec<(&[T], Vec<usize>)> = parts.collect();
    let outer: usize = parts[0].1[..dim].iter().product();
    let inner: usize = parts[0].1[dim + 1..].iter().product();
    let mut joined = Vec::with_capacity(parts.iter().map(|(values, _)| values.len()).sum());
    for row in 0..outer {
        for (values, extents) in &parts {
            let run = extents[dim] * inner;
            joined.extend_from_slice(&values[row * run..(row + 1) * run]);
        }
    }
    joined
}

/// The exponent of `scale`, a power of two, normal or subnormal.
///
/// # Panics
///
/// When `scale` is NaN, which `ue8m0` stores as its 255.
fn exponent_of(scale: f32) -> i32 {
    assert!(!scale.is_nan(), "a power-of-two scale should not be NaN");
    let bits = scale.to_bits();
    let biased = (bits >> 23) as i32;
    match biased {
        0 => -127 - (bits.leading_zeros() as i32 - 9),
        _ => biased - 127,
    }
}

/// `2^e`, exactly, for `e` from -149 to 127.
fn power_of_two(e: i32) -> f32 {
    match e {
        -126..=127 => f32::from_bits(((e + 127) as u32) << 23),
        -149..=-127 => f32::from_bits(1 << (e + 149)),
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use burn_std::quantization::{BlockScale, QuantStore, QuantValue};

    /// MXFP4 as a release publishes it: `e2m1` under `ue8m0` blocks of 32.
    fn mxfp4() -> QuantScheme {
        QuantScheme::new(QuantValue::E2M1, QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
    }

    /// `rows` rows of 32 codes each, under one block scale `2^e` a row.
    fn published(exponents: &[i32]) -> QuantizedBytes {
        let rows = exponents.len();
        let codes: Vec<i8> = (0..rows * 32).map(|i| (i % 16) as i8).collect();
        let scales: Vec<f32> = exponents.iter().map(|&e| power_of_two(e)).collect();
        QuantizedBytes::new(codes, [rows, 32], mxfp4(), &scales, None)
    }

    trait CloneBytes {
        fn clone_bytes(&self) -> QuantizedBytes;
    }

    impl CloneBytes for QuantizedBytes {
        fn clone_bytes(&self) -> QuantizedBytes {
            QuantizedBytes {
                bytes: self.bytes.clone(),
                scheme: self.scheme,
                shape: self.shape.clone(),
            }
        }
    }

    /// Each row's value scale, the block scale times the coarser one where there is one.
    fn value_scales(bytes: QuantizedBytes) -> Vec<f32> {
        let (_, scales) = bytes.into_vec_i8();
        match scales.coarser {
            Some(coarser) => (scales.block.iter().zip(&coarser))
                .map(|(block, row)| block * row)
                .collect(),
            None => scales.block,
        }
    }

    #[test]
    fn the_same_scheme_is_a_copy() {
        assert_eq!(
            QuantConversion::between(&mxfp4(), &mxfp4()),
            QuantConversion::Copy
        );
    }

    #[test]
    fn a_row_level_over_the_same_byte_scales_relevels() {
        assert_eq!(
            QuantConversion::between(&mxfp4(), &QuantScheme::mxfp4_row_factored()),
            QuantConversion::Relevel
        );
    }

    #[test]
    fn another_block_format_is_requantized() {
        assert_eq!(
            QuantConversion::between(&mxfp4(), &QuantScheme::nvfp4()),
            QuantConversion::Requantize
        );
    }

    #[test]
    fn relevel_lands_each_rows_largest_block_at_six() {
        let bytes = relevel(published(&[0, -10]), QuantScheme::mxfp4_row_factored());
        let (_, scales) = bytes.into_vec_i8();
        assert_eq!(scales.block, vec![64.0, 64.0]);
        assert_eq!(
            scales.coarser,
            Some(vec![power_of_two(-6), power_of_two(-16)])
        );
    }

    #[test]
    fn relevel_keeps_every_code_and_value_scale() {
        let exponents = [3, -4, 127, -127];
        let (codes, _) = published(&exponents).into_vec_i8();
        let after = relevel(published(&exponents), QuantScheme::mxfp4_row_factored());
        assert_eq!(
            value_scales(after.clone_bytes()),
            value_scales(published(&exponents))
        );
        assert_eq!(after.into_vec_i8().0, codes);
    }

    #[test]
    #[should_panic(expected = "NaN")]
    fn relevel_refuses_a_nan_scale() {
        let codes = vec![0i8; 32];
        let bytes = QuantizedBytes::new(codes, [1, 32], mxfp4(), &[f32::NAN], None);
        relevel(bytes, QuantScheme::mxfp4_row_factored());
    }

    #[test]
    fn whole_blocks_of_rows_join_exactly() {
        let schemes = [QuantScheme::mxfp4_row_factored(); 2];
        let shapes = [Shape::new([3, 64]), Shape::new([5, 64])];
        assert_eq!(QuantJoin::of(&schemes, &shapes, 0), QuantJoin::Exact);
    }

    #[test]
    fn a_cut_through_a_block_is_requantized() {
        let schemes = [mxfp4(); 2];
        let shapes = [Shape::new([2, 48]), Shape::new([2, 16])];
        assert_eq!(QuantJoin::of(&schemes, &shapes, 1), QuantJoin::Requantize);
    }

    #[test]
    fn a_scale_over_the_whole_joined_axis_is_requantized() {
        let schemes = [QuantScheme::mxfp4_row_factored(); 2];
        let shapes = [Shape::new([2, 64]), Shape::new([2, 64])];
        assert_eq!(QuantJoin::of(&schemes, &shapes, 1), QuantJoin::Requantize);
    }

    #[test]
    fn two_schemes_are_requantized() {
        let schemes = [mxfp4(), QuantScheme::mxfp4_row_factored()];
        let shapes = [Shape::new([2, 64]), Shape::new([2, 64])];
        assert_eq!(QuantJoin::of(&schemes, &shapes, 0), QuantJoin::Requantize);
    }

    #[test]
    fn a_join_keeps_each_parts_codes_and_scales() {
        let to = QuantScheme::mxfp4_row_factored();
        let (top, bottom) = (published(&[2, -3]), published(&[7]));
        let (top_codes, _) = published(&[2, -3]).into_vec_i8();
        let (bottom_codes, _) = published(&[7]).into_vec_i8();
        let joined = join(vec![relevel(top, to), relevel(bottom, to)], 0);
        assert_eq!(joined.shape, Shape::new([3, 32]));
        let scales = value_scales(joined.clone_bytes());
        assert_eq!(
            scales,
            vec![power_of_two(2), power_of_two(-3), power_of_two(7)]
        );
        let (codes, _) = joined.into_vec_i8();
        assert_eq!(codes, [top_codes, bottom_codes].concat());
    }
}
