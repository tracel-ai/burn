#![expect(
    missing_docs,
    reason = "#[cube] generates an undocumented companion module"
)]

use cubecl::prelude::*;

/// Generates the vector at `pos` in a rank-one integer range.
///
/// `pos` counts vectors of width `N`. The caller supplies `start` and `step` in an
/// unsigned working type (`u32` or `u64`) so the arithmetic preserves the low bits of `E`.
#[cube]
pub fn arange_vector<E: Int, W: Int, N: Size>(pos: usize, start: W, step: W) -> Vector<E, N> {
    let first = pos * N::value();
    let mut values = Vector::<E, N>::empty();
    #[unroll]
    for lane in 0..N::value() {
        let index = W::cast_from(first + lane);
        values.insert(lane, E::cast_from(start + index * step));
    }
    values
}
