use super::base::ConvForwardCall;
use crate::kernel::conv::{ConvRaceKey, MOST_LOWERED_TAPS, conv_key, im2col_workspace_too_large};
use burn_backend::DType;

/// The key of the convolution `call` states.
pub fn create_key<const N: usize>(call: &ConvForwardCall<N>) -> ConvRaceKey {
    let ConvForwardCall {
        input,
        weight,
        bias,
        options,
        out,
    } = call;
    let dim_c = input.meta.shape().num_dims() - 1;
    let in_channels = input.meta.shape()[dim_c];
    let mut key = conv_key(
        input,
        weight,
        weight,
        in_channels,
        1,
        bias.is_some(),
        options,
    );
    let taps = weight.meta.shape()[1..dim_c]
        .iter()
        .try_fold(1usize, |taps, size| taps.checked_mul(*size));
    let rows = out.meta.shape()[..dim_c]
        .iter()
        .try_fold(1usize, |rows, size| rows.checked_mul(*size));
    let cols = taps.and_then(|taps| taps.checked_mul(in_channels));
    key.im2col_workspace_too_large =
        workspace_too_large(input.dtype, options.groups, taps, rows, cols);
    key
}

fn workspace_too_large(
    dtype: DType,
    groups: usize,
    taps: Option<usize>,
    rows: Option<usize>,
    cols: Option<usize>,
) -> bool {
    if dtype != DType::F32 || groups != 1 || !matches!(taps, Some(2..=MOST_LOWERED_TAPS)) {
        return false;
    }
    match (rows, cols) {
        (Some(rows), Some(cols)) => im2col_workspace_too_large(rows, cols, dtype.size()),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::workspace_too_large;
    use burn_backend::DType;

    #[test]
    fn forward_im2col_workspace_bucket_handles_boundary_and_overflow() {
        let rows = 128 * 1024 * 1024 / (9 * 4);
        assert!(!workspace_too_large(
            DType::F32,
            1,
            Some(9),
            Some(rows),
            Some(9)
        ));
        assert!(workspace_too_large(
            DType::F32,
            1,
            Some(9),
            Some(rows + 1),
            Some(9)
        ));
        assert!(workspace_too_large(DType::F32, 1, Some(9), None, Some(9)));
        assert!(workspace_too_large(DType::F32, 1, Some(9), Some(1), None));
        assert!(!workspace_too_large(DType::F32, 2, Some(9), None, None));
    }
}
