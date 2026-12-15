use cubecl::prelude::*;

/// The uncropped output bounds both the padded coordinate and the dilated kernel extent.
/// Tiny tensors can still need an extra word when padding removes most of the output.
pub fn needs_wide_coordinates(output: &[usize], padding: &[usize]) -> bool {
    output
        .iter()
        .zip(padding)
        .any(|(&size, &pad)| size as u128 + 2 * pad as u128 > u32::MAX as u128)
}

/// Input candidates for one output coordinate. A tap contributes exactly when
/// `i * stride + k * dilation == out_pos + padding`.
#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct TransposeAxis {
    pub start: usize,
    pub end: usize,
    position: usize,
    carry: usize,
    stride: usize,
    dilation: usize,
    kernel: usize,
    #[cube(comptime)]
    wide: bool,
}

#[cube]
impl TransposeAxis {
    /// The kernel, stride and dilation are positive. With narrow coordinates the uncropped
    /// output length fits in one word, including the exclusive upper bound.
    pub fn new(
        out_pos: usize,
        padding: usize,
        kernel: usize,
        dilation: usize,
        stride: usize,
        size: usize,
        #[comptime] wide: bool,
    ) -> Self {
        let position = out_pos + padding;
        let extent = (kernel - 1) * dilation;
        // The wrapped sum and product are the low words. Compare the high words first.
        let carry = usize::cast_from(position < padding);
        let (start, end) = if comptime!(wide) {
            let high = (kernel - 1).mul_hi(dilation);
            let start = if carry > high || (carry == high && position > extent) {
                let borrow = usize::cast_from(position < extent);
                lower_bound(carry - high - borrow, position - extent, stride, size)
            } else {
                0usize.runtime()
            };
            let next = position + 1;
            let end = lower_bound(carry + usize::cast_from(next == 0), next, stride, size);
            (start, end)
        } else {
            let start = if position > extent {
                // Avoid adding the stride to the numerator, which can overflow even for tiny outputs.
                (position - extent - 1) / stride + 1
            } else {
                0usize.runtime()
            };
            (start, clamp_max(position / stride + 1, size))
        };
        TransposeAxis {
            start,
            end,
            position,
            carry,
            stride,
            dilation,
            kernel,
            wide,
        }
    }

    /// For an input in `start..end`, return its kernel index and whether it lands on a tap.
    pub fn tap(&self, input: usize) -> (usize, bool) {
        let base = input * self.stride;
        let offset = self.position - base;
        if comptime!(self.wide) {
            let borrow = usize::cast_from(self.position < base);
            let high = self.carry - input.mul_hi(self.stride) - borrow;
            let k = lower_bound(high, offset, self.dilation, self.kernel);
            (
                k,
                k * self.dilation == offset && k.mul_hi(self.dilation) == high,
            )
        } else {
            (offset / self.dilation, offset.is_multiple_of(self.dilation))
        }
    }
}

/// First index whose product with `step` reaches the two-word target, or `size`.
/// Comparing both words avoids requiring 64-bit integer support on the device.
#[cube]
fn lower_bound(high: usize, low: usize, step: usize, size: usize) -> usize {
    let mut left = 0usize.runtime();
    let mut right = size;
    while left < right {
        let mid = left + (right - left) / 2;
        let upper = mid.mul_hi(step);
        if upper < high || (upper == high && mid * step < low) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    left
}
