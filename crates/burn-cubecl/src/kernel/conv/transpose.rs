use cubecl::prelude::*;

/// Candidate input positions along one axis for a positive kernel size, dilation and stride.
/// Within `start..end`, `out_pos + padding - i * stride` lies in the dilated kernel extent.
/// The caller still checks that this offset is divisible by `dilation`.
#[cube]
pub(super) fn contributing_range(
    out_pos: usize,
    padding: usize,
    kernel: usize,
    dilation: usize,
    stride: usize,
    size: usize,
) -> (usize, usize) {
    let numerator = out_pos + padding;
    let extent = (kernel - 1) * dilation;
    // `k <= kernel - 1` bounds `i` from below, `k >= 0` from above.
    let start = if numerator > extent {
        // CubeCL's div_ceil adds stride before dividing, which can overflow a 32-bit index.
        (numerator - extent - 1) / stride + 1
    } else {
        0usize.runtime()
    };
    (start, clamp_max(numerator / stride + 1, size))
}
