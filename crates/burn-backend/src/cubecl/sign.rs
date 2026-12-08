#![expect(missing_docs, reason = "#[cube] generates a public expansion module")]

use cubecl::{ir::FloatKind, prelude::*};

const F32_MAGNITUDE_MASK: u32 = 0x7fff_ffff;
const F32_INFINITY_BITS: u32 = f32::INFINITY.to_bits();

/// Returns ±1 for nonzero numbers and zero for either signed zero or NaN.
#[cube]
pub fn float_sign<F: Float, N: Size>(input: Vector<F, N>) -> Vector<F, N> {
    let zero = Vector::new(F::new(0.0));
    let one = Vector::new(F::new(1.0));
    let minus_one = Vector::new(F::new(-1.0));

    let dtype = elem_type_of::<F>().comptime();
    if comptime!(matches!(
        dtype,
        ElemType::Float(FloatKind::F32 | FloatKind::Flex32)
    )) {
        // Floating-point comparisons may flush subnormals to zero on WebGPU.
        let bits = Vector::<u32, N>::reinterpret(input);
        let magnitude = bits & Vector::new(F32_MAGNITUDE_MASK);
        let nonzero = magnitude.not_equal(&Vector::new(0u32));
        let non_nan = magnitude.less_equal(&Vector::new(F32_INFINITY_BITS));
        let negative = bits.greater_than(&Vector::new(F32_MAGNITUDE_MASK));
        select_many(
            nonzero.vec_and(non_nan),
            select_many(negative, minus_one, one),
            zero,
        )
    } else {
        let sign = select_many(input.less_than(&zero), minus_one, zero);
        select_many(input.greater_than(&zero), one, sign)
    }
}
