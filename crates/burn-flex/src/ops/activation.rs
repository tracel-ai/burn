//! Activation function operations for the Flex backend.
//!
//! Each activation is implemented as a single-pass unary operation,
//! replacing the default multi-op compositions from Burn's trait defaults.

use alloc::vec;
use alloc::vec::Vec;
use burn_backend::Scalar;
use burn_backend::ops::{ActivationOps, FloatTensorOps};
use burn_backend::tensor::FloatTensor;
use burn_backend::{DType, TensorMetadata};
use burn_std::{Bytes, bf16, f16};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use num_traits::ToPrimitive;

use crate::ops::binary::binary_op;
use crate::ops::unary::unary_op;
use crate::{Flex, FlexTensor, Layout};

impl ActivationOps<Flex> for Flex {
    fn relu(tensor: FloatTensor<Flex>) -> FloatTensor<Flex> {
        // `max` returns the non-NaN operand, which would map NaN to the bound.
        // Testing `is_nan` first lets NaN propagate, as PyTorch does. `!(x <= 0.0)` is
        // equivalent and compiles to the same code, but trips
        // `clippy::neg_cmp_op_on_partial_ord`.
        unary_op(
            tensor,
            |x: f32| if x.is_nan() || x > 0.0 { x } else { 0.0 },
            |x: f64| if x.is_nan() || x > 0.0 { x } else { 0.0 },
        )
    }

    fn relu_backward(output: FloatTensor<Flex>, grad: FloatTensor<Flex>) -> FloatTensor<Flex> {
        // Zero the gradient where the output was zero, but keep it for a NaN output:
        // the trait default masks with `float_lower_equal_elem(output, 0)`, which is
        // false for NaN.
        binary_op(
            output,
            grad,
            |out: f32, g| if out.is_nan() || out > 0.0 { g } else { 0.0 },
            |out: f64, g| if out.is_nan() || out > 0.0 { g } else { 0.0 },
            None,
        )
    }

    fn leaky_relu(tensor: FloatTensor<Flex>, negative_slope: Scalar) -> FloatTensor<Flex> {
        let ns32 = negative_slope.to_f32().unwrap();
        let ns64 = negative_slope.to_f64().unwrap();
        unary_op(
            tensor,
            move |x: f32| if x >= 0.0 { x } else { ns32 * x },
            move |x: f64| if x >= 0.0 { x } else { ns64 * x },
        )
    }

    fn prelu(tensor: FloatTensor<Flex>, alpha: FloatTensor<Flex>) -> FloatTensor<Flex> {
        // x if x >= 0, alpha * x otherwise
        binary_op(
            tensor,
            alpha,
            |x: f32, a| if x >= 0.0 { x } else { a * x },
            |x: f64, a| if x >= 0.0 { x } else { a * x },
            None,
        )
    }

    fn gelu(tensor: FloatTensor<Flex>) -> FloatTensor<Flex> {
        // 0.5 * x * (1 + erf(x / sqrt(2)))
        #[cfg(feature = "simd")]
        let tensor = match crate::ops::unary::simd_map::<f32, _>(tensor, crate::simd::Gelu) {
            Ok(out) => return out,
            Err(tensor) => *tensor,
        };
        use crate::ops::unary::{erf_f32, erf_f64};
        let sqrt2_f32: f32 = core::f32::consts::SQRT_2;
        let sqrt2_f64: f64 = core::f64::consts::SQRT_2;
        unary_op(
            tensor,
            move |x: f32| 0.5 * x * (1.0 + erf_f32(x / sqrt2_f32)),
            move |x: f64| 0.5 * x * (1.0 + erf_f64(x / sqrt2_f64)),
        )
    }

    fn gelu_backward(x: FloatTensor<Flex>, grad: FloatTensor<Flex>) -> FloatTensor<Flex> {
        // d/dx[gelu(x)] = 0.5 * (1 + erf(x/sqrt(2))) + x * (1/sqrt(2*pi)) * exp(-x^2/2)
        #[cfg(feature = "simd")]
        let (x, grad) =
            match crate::ops::binary::simd_zip_map::<f32, _>(x, grad, crate::simd::GeluBackward) {
                Ok(out) => return out,
                Err(operands) => operands,
            };
        // A strided or broadcast `grad` still lets a contiguous `x` take the
        // SIMD derivative, with the multiply taking any layout.
        #[cfg(feature = "simd")]
        let x = match crate::ops::unary::simd_map::<f32, _>(x, crate::simd::GeluGrad) {
            Ok(dx) => return Flex::float_mul(dx, grad),
            Err(x) => *x,
        };
        use crate::ops::unary::{erf_f32, erf_f64};
        let sqrt2_f32: f32 = core::f32::consts::SQRT_2;
        let sqrt2_f64: f64 = core::f64::consts::SQRT_2;
        let inv_sqrt_2pi_f32: f32 = 1.0 / (2.0 * core::f32::consts::PI).sqrt();
        let inv_sqrt_2pi_f64: f64 = 1.0 / (2.0 * core::f64::consts::PI).sqrt();
        binary_op(
            x,
            grad,
            move |x: f32, g| {
                let cdf = 0.5 * (1.0 + erf_f32(x / sqrt2_f32));
                let pdf = inv_sqrt_2pi_f32 * (-0.5 * x * x).exp();
                g * (cdf + x * pdf)
            },
            move |x: f64, g| {
                let cdf = 0.5 * (1.0 + erf_f64(x / sqrt2_f64));
                let pdf = inv_sqrt_2pi_f64 * (-0.5 * x * x).exp();
                g * (cdf + x * pdf)
            },
            None,
        )
    }

    fn sigmoid(tensor: FloatTensor<Flex>) -> FloatTensor<Flex> {
        #[cfg(feature = "simd")]
        let tensor = match crate::ops::unary::simd_map::<f32, _>(tensor, crate::simd::Sigmoid) {
            Ok(out) => return out,
            Err(tensor) => *tensor,
        };
        unary_op(tensor, sigmoid_f32, sigmoid_f64)
    }

    fn sigmoid_backward(output: FloatTensor<Flex>, grad: FloatTensor<Flex>) -> FloatTensor<Flex> {
        // grad * output * (1 - output)
        binary_op(
            output,
            grad,
            |s: f32, g| g * s * (1.0 - s),
            |s: f64, g| g * s * (1.0 - s),
            None,
        )
    }

    fn hard_sigmoid(tensor: FloatTensor<Flex>, alpha: Scalar, beta: Scalar) -> FloatTensor<Flex> {
        let alpha32 = alpha.to_f32().unwrap();
        let beta32 = beta.to_f32().unwrap();
        let alpha64 = alpha.to_f64().unwrap();
        let beta64 = beta.to_f64().unwrap();
        unary_op(
            tensor,
            move |x: f32| (alpha32 * x + beta32).clamp(0.0, 1.0),
            move |x: f64| (alpha64 * x + beta64).clamp(0.0, 1.0),
        )
    }

    fn log_sigmoid(tensor: FloatTensor<Flex>) -> FloatTensor<Flex> {
        // Numerically stable: -softplus(-x) = -log(1 + exp(-x))
        // For x >= 0: -log(1 + exp(-x))  (standard form, exp(-x) is small)
        // For x < 0: x - log(1 + exp(x))  (avoids exp of large positive)
        #[cfg(feature = "simd")]
        let tensor = match crate::ops::unary::simd_map::<f32, _>(tensor, crate::simd::LogSigmoid) {
            Ok(out) => return out,
            Err(tensor) => *tensor,
        };
        unary_op(
            tensor,
            |x: f32| {
                if x >= 0.0 {
                    -((-x).exp().ln_1p())
                } else {
                    x - x.exp().ln_1p()
                }
            },
            |x: f64| {
                if x >= 0.0 {
                    -((-x).exp().ln_1p())
                } else {
                    x - x.exp().ln_1p()
                }
            },
        )
    }

    fn log_sigmoid_backward(x: FloatTensor<Flex>, grad: FloatTensor<Flex>) -> FloatTensor<Flex> {
        // d/dx[log_sigmoid(x)] = sigmoid(-x) * (-1) * (-1) = 1 - sigmoid(x) = sigmoid(-x)
        // So: grad * sigmoid(-x)
        #[cfg(feature = "simd")]
        let (x, grad) = match crate::ops::binary::simd_zip_map::<f32, _>(
            x,
            grad,
            crate::simd::LogSigmoidBackward,
        ) {
            Ok(out) => return out,
            Err(operands) => operands,
        };
        // As in `gelu_backward`.
        #[cfg(feature = "simd")]
        let x = match crate::ops::unary::simd_map::<f32, _>(x, crate::simd::LogSigmoidGrad) {
            Ok(dx) => return Flex::float_mul(dx, grad),
            Err(x) => *x,
        };
        binary_op(
            x,
            grad,
            |x: f32, g| g * sigmoid_f32(-x),
            |x: f64, g| g * sigmoid_f64(-x),
            None,
        )
    }

    fn softmax(tensor: FloatTensor<Flex>, dim: usize) -> FloatTensor<Flex> {
        softmax(tensor, dim)
    }

    fn log_softmax(tensor: FloatTensor<Flex>, dim: usize) -> FloatTensor<Flex> {
        log_softmax(tensor, dim)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// ============================================================================
// Fused softmax and log_softmax
// ============================================================================
//
// Back the `ActivationOps::softmax` and `ActivationOps::log_softmax` hooks,
// replacing the default multi-op decompositions. Both use the argmax-excluding
// formulation so small probabilities are accumulated before adding `1.0` and
// `log_softmax` uses `ln_1p(sum_others)` without collapsing high-confidence
// log-probabilities to `0.0`.

/// Fused softmax along `dim`.
///
/// Three-pass row-wise algorithm (max+argmax, exp+sum_others, normalize)
/// keeping each row cache-hot. Rows are processed in parallel via rayon. For
/// axes other than the last, the tensor is permuted to put `dim` last, the
/// fused kernel runs, and the result is permuted back (both permutes are
/// metadata-only; the fused kernel's internal `to_contiguous` materializes
/// the permuted layout once).
///
/// # Panics
///
/// * If `dim` is out of range for `input`.
/// * If `input`'s dtype is not one of `f32`/`f64`/`f16`/`bf16`.
pub fn softmax(tensor: FloatTensor<Flex>, dim: usize) -> FloatTensor<Flex> {
    let rank = tensor.shape().num_dims();
    assert!(
        dim < rank,
        "softmax dim {} out of range for rank {}",
        dim,
        rank
    );

    if dim != rank - 1 {
        let swapped = Flex::float_swap_dims(tensor, dim, rank - 1);
        let normed = softmax_last(swapped);
        return Flex::float_swap_dims(normed, dim, rank - 1);
    }

    softmax_last(tensor)
}

/// Fused log-softmax along `dim`.
///
/// Three-pass row-wise algorithm (max+argmax, shifted+exp_others sum,
/// subtract `ln_1p(sum_others)`) keeping each row cache-hot.
///
/// # Panics
///
/// * If `dim` is out of range for `input`.
/// * If `input`'s dtype is not one of `f32`/`f64`/`f16`/`bf16`.
pub fn log_softmax(tensor: FloatTensor<Flex>, dim: usize) -> FloatTensor<Flex> {
    let rank = tensor.shape().num_dims();
    assert!(
        dim < rank,
        "log_softmax dim {} out of range for rank {}",
        dim,
        rank
    );

    if dim != rank - 1 {
        let swapped = Flex::float_swap_dims(tensor, dim, rank - 1);
        let normed = log_softmax_last(swapped);
        return Flex::float_swap_dims(normed, dim, rank - 1);
    }

    log_softmax_last(tensor)
}

fn softmax_last(tensor: FloatTensor<Flex>) -> FloatTensor<Flex> {
    let tensor = tensor.to_contiguous();
    match tensor.dtype() {
        DType::F32 => softmax_last_f32(tensor),
        DType::F64 => softmax_last_f64(tensor),
        DType::F16 => softmax_last_f16(tensor),
        DType::BF16 => softmax_last_bf16(tensor),
        dtype => panic!("softmax: unsupported dtype {:?}", dtype),
    }
}

fn log_softmax_last(tensor: FloatTensor<Flex>) -> FloatTensor<Flex> {
    let tensor = tensor.to_contiguous();
    match tensor.dtype() {
        DType::F32 => log_softmax_last_f32(tensor),
        DType::F64 => log_softmax_last_f64(tensor),
        DType::F16 => log_softmax_last_f16(tensor),
        DType::BF16 => log_softmax_last_bf16(tensor),
        dtype => panic!("log_softmax: unsupported dtype {:?}", dtype),
    }
}

fn softmax_last_f32(tensor: FlexTensor) -> FlexTensor {
    let shape = tensor.layout().shape().clone();
    let last = *shape.last().expect("softmax: empty shape");
    let input: &[f32] = tensor.storage();
    let n = input.len();
    if last == 0 || n == 0 {
        return tensor;
    }

    // Zero-initialize the output. The previous implementation used
    // `Vec::with_capacity` + `spare_capacity_mut` + a raw-pointer cast to
    // `&mut [f32]` to skip the memset, but forming a `&mut [f32]` over
    // uninitialized memory violates Rust's validity invariant (references
    // must point to initialized values of the correct type) even if every
    // element is written before it is read. The sound zero-memset
    // alternative would require threading `&mut [MaybeUninit<f32>]` through
    // the row kernel, which does not compose with macerator's `#[with_simd]`
    // signature. The memset is a streaming write on a bandwidth-bound
    // kernel, so the overhead is small (~10% at the largest bench shape)
    // and the fused path remains well ahead of decomposed and candle.
    let mut output: Vec<f32> = vec![0.0; n];
    let out_slice = output.as_mut_slice();

    // Row-parallel via rayon: one macerator dispatch per chunk of rows,
    // amortized over all rows in the chunk.
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        const ROWS_PER_TASK: usize = 64;
        let chunk_elems = ROWS_PER_TASK * last;
        out_slice
            .par_chunks_mut(chunk_elems)
            .zip(input.par_chunks(chunk_elems))
            .for_each(|(o, i)| softmax_rows_f32(i, o, last));
    }
    #[cfg(not(feature = "rayon"))]
    {
        softmax_rows_f32(input, out_slice, last);
    }

    FlexTensor::new(
        Bytes::from_elems(output),
        Layout::contiguous(shape),
        DType::F32,
    )
}

fn log_softmax_last_f32(tensor: FlexTensor) -> FlexTensor {
    let shape = tensor.layout().shape().clone();
    let last = *shape.last().expect("log_softmax: empty shape");
    let input: &[f32] = tensor.storage();
    let n = input.len();
    if last == 0 || n == 0 {
        return tensor;
    }

    let mut output: Vec<f32> = vec![0.0; n];
    let out_slice = output.as_mut_slice();

    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        const ROWS_PER_TASK: usize = 64;
        let chunk_elems = ROWS_PER_TASK * last;
        out_slice
            .par_chunks_mut(chunk_elems)
            .zip(input.par_chunks(chunk_elems))
            .for_each(|(o, i)| log_softmax_rows_f32(i, o, last));
    }
    #[cfg(not(feature = "rayon"))]
    {
        log_softmax_rows_f32(input, out_slice, last);
    }

    FlexTensor::new(
        Bytes::from_elems(output),
        Layout::contiguous(shape),
        DType::F32,
    )
}

/// Row sweep for f32 softmax. With the `simd` feature, delegates to the
/// `#[macerator::with_simd]` SIMD kernel (one dispatch per chunk of rows,
/// amortized over all rows in the chunk). Without `simd`, uses a scalar
/// row kernel.
#[inline]
fn softmax_rows_f32(input: &[f32], output: &mut [f32], row_len: usize) {
    // Release-mode invariant checks. These run once per chunk of rows
    // (dozens of times per call, not per-element), so the overhead is
    // unmeasurable against the kernel work. A debug-only check would
    // silently pass a short final chunk to the row kernel on release
    // builds if a future refactor broke the row alignment at the call
    // site, yielding wrong softmax output with no panic.
    assert_eq!(input.len(), output.len());
    assert_eq!(input.len() % row_len, 0);
    #[cfg(feature = "simd")]
    softmax_rows_f32_simd(input, output, row_len);
    #[cfg(not(feature = "simd"))]
    {
        for (in_row, out_row) in input.chunks(row_len).zip(output.chunks_mut(row_len)) {
            softmax_row_f32_scalar(in_row, out_row);
        }
    }
}

/// Row sweep for f32 log-softmax.
#[inline]
fn log_softmax_rows_f32(input: &[f32], output: &mut [f32], row_len: usize) {
    assert_eq!(input.len(), output.len());
    assert_eq!(input.len() % row_len, 0);
    #[cfg(feature = "simd")]
    log_softmax_rows_f32_simd(input, output, row_len);
    #[cfg(not(feature = "simd"))]
    {
        for (in_row, out_row) in input.chunks(row_len).zip(output.chunks_mut(row_len)) {
            log_softmax_row_f32_scalar(in_row, out_row);
        }
    }
}

#[cfg(feature = "simd")]
#[macerator::with_simd]
fn softmax_rows_f32_simd<S: macerator::Simd>(input: &[f32], output: &mut [f32], row_len: usize) {
    debug_assert_eq!(input.len(), output.len());
    debug_assert_eq!(input.len() % row_len, 0);
    for (in_row, out_row) in input.chunks(row_len).zip(output.chunks_mut(row_len)) {
        softmax_row_f32_simd::<S>(in_row, out_row);
    }
}

#[cfg(feature = "simd")]
#[macerator::with_simd]
fn log_softmax_rows_f32_simd<S: macerator::Simd>(
    input: &[f32],
    output: &mut [f32],
    row_len: usize,
) {
    debug_assert_eq!(input.len(), output.len());
    debug_assert_eq!(input.len() % row_len, 0);
    for (in_row, out_row) in input.chunks(row_len).zip(output.chunks_mut(row_len)) {
        log_softmax_row_f32_simd::<S>(in_row, out_row);
    }
}

/// Scalar fallback row kernel for f32 softmax when the `simd` feature is
/// disabled. Excludes one argmax entry from the sum before adding `1.0`.
#[cfg(not(feature = "simd"))]
#[inline]
fn softmax_row_f32_scalar(input: &[f32], output: &mut [f32]) {
    if input.len() == 1 {
        output[0] = if input[0].is_finite() { 1.0 } else { f32::NAN };
        return;
    }
    let mut max_val = input[0];
    let mut argmax = 0usize;
    for (i, &x) in input.iter().enumerate().skip(1) {
        if x > max_val {
            max_val = x;
            argmax = i;
        }
    }
    if !max_val.is_finite() {
        output.fill(f32::NAN);
        return;
    }
    let mut sum_others = 0.0f32;
    for (i, &x) in input.iter().enumerate() {
        if i == argmax {
            output[i] = 1.0;
        } else {
            let e = (x - max_val).exp();
            output[i] = e;
            sum_others += e;
        }
    }
    let inv = 1.0f32 / (1.0f32 + sum_others);
    for x in output.iter_mut() {
        *x *= inv;
    }
}

/// Scalar fallback row kernel for f32 log-softmax when the `simd` feature is
/// disabled.
#[cfg(not(feature = "simd"))]
#[inline]
fn log_softmax_row_f32_scalar(input: &[f32], output: &mut [f32]) {
    if input.len() == 1 {
        output[0] = if input[0].is_finite() { 0.0 } else { f32::NAN };
        return;
    }
    let mut max_val = input[0];
    let mut argmax = 0usize;
    for (i, &x) in input.iter().enumerate().skip(1) {
        if x > max_val {
            max_val = x;
            argmax = i;
        }
    }
    if !max_val.is_finite() {
        output.fill(f32::NAN);
        return;
    }
    let mut sum_others = 0.0f32;
    for (i, &x) in input.iter().enumerate() {
        if i == argmax {
            output[i] = 0.0;
        } else {
            let s = x - max_val;
            output[i] = s;
            sum_others += s.exp();
        }
    }
    let log_z = sum_others.ln_1p();
    for x in output.iter_mut() {
        *x -= log_z;
    }
}

/// Finds `(max_val, argmax)` for a non-empty f32 row using SIMD max-reduction
/// and a SIMD chunk scan for the first argmax index.
#[cfg(feature = "simd")]
#[inline(always)]
fn find_max_and_argmax_f32_simd<S: macerator::Simd>(input: &[f32]) -> (f32, usize) {
    use macerator::{Scalar, vload_unaligned};
    let lanes = <f32 as Scalar>::lanes::<S>();
    let len = input.len();
    let simd_len = len / lanes * lanes;

    let (mut max_val, tail_start) = if simd_len >= lanes {
        let mut max_vec = unsafe { vload_unaligned::<S, _>(input.as_ptr()) };
        let mut j = lanes;
        while j < simd_len {
            let v = unsafe { vload_unaligned::<S, _>(input.as_ptr().add(j)) };
            max_vec = max_vec.max(v);
            j += lanes;
        }
        (max_vec.reduce_max(), simd_len)
    } else {
        (f32::NEG_INFINITY, 0)
    };
    for &x in &input[tail_start..] {
        if x > max_val {
            max_val = x;
        }
    }

    if !max_val.is_finite() {
        return (max_val, 0);
    }

    let max_vec = max_val.splat::<S>();
    let mut j = 0;
    while j < simd_len {
        let v = unsafe { vload_unaligned::<S, _>(input.as_ptr().add(j)) };
        if v.ge(max_vec).any() {
            for (k, &x) in input[j..j + lanes].iter().enumerate() {
                if x == max_val {
                    return (max_val, j + k);
                }
            }
        }
        j += lanes;
    }
    for (k, &x) in input[simd_len..].iter().enumerate() {
        if x == max_val {
            return (max_val, simd_len + k);
        }
    }
    (max_val, 0)
}

/// Inner row kernel for a single softmax row. `#[inline(always)]` so it
/// inlines into `softmax_rows_f32_simd`'s loop body for each monomorphized S,
/// avoiding a per-row call boundary.
#[cfg(feature = "simd")]
#[inline(always)]
fn softmax_row_f32_simd<S: macerator::Simd>(input: &[f32], output: &mut [f32]) {
    use macerator::{Scalar, vload_partial, vload_unaligned, vstore_partial, vstore_unaligned};
    debug_assert_eq!(input.len(), output.len());
    let len = input.len();
    if len == 1 {
        output[0] = if input[0].is_finite() { 1.0 } else { f32::NAN };
        return;
    }
    let lanes = <f32 as Scalar>::lanes::<S>();
    let simd_len = len / lanes * lanes;

    // Pass 1: row max and single argmax position.
    let (max_val, argmax) = find_max_and_argmax_f32_simd::<S>(input);
    if !max_val.is_finite() {
        output.fill(f32::NAN);
        return;
    }

    // Pass 2: compute exp(x - max), store in output, accumulate sum_others
    // excluding the single argmax entry so small probabilities are not absorbed
    // into 1.0 during summation. Split around `argmax_chunk` so both SIMD loops
    // are branchless.
    let max_vec = max_val.splat::<S>();
    let mut sum_vec = 0.0f32.splat::<S>();
    let mut sum_others_scalar = 0.0f32;
    let argmax_chunk = (argmax / lanes) * lanes;

    let phase1_end = argmax_chunk.min(simd_len);
    let mut i = 0;
    while i < phase1_end {
        unsafe {
            let x = vload_unaligned::<S, _>(input.as_ptr().add(i));
            let e = crate::simd::exp_f32::<S>(x - max_vec);
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(i), e);
            sum_vec += e;
        }
        i += lanes;
    }
    if argmax_chunk < simd_len {
        unsafe {
            let x = vload_unaligned::<S, _>(input.as_ptr().add(argmax_chunk));
            let e = crate::simd::exp_f32::<S>(x - max_vec);
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(argmax_chunk), e);
        }
        output[argmax] = 1.0;
        for (k, &v) in output[argmax_chunk..argmax_chunk + lanes]
            .iter()
            .enumerate()
        {
            if argmax_chunk + k != argmax {
                sum_others_scalar += v;
            }
        }
        i = argmax_chunk + lanes;
    }
    while i < simd_len {
        unsafe {
            let x = vload_unaligned::<S, _>(input.as_ptr().add(i));
            let e = crate::simd::exp_f32::<S>(x - max_vec);
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(i), e);
            sum_vec += e;
        }
        i += lanes;
    }
    let tail = len - simd_len;
    if tail > 0 {
        // SAFETY: the tail is in bounds of `input` and `output`.
        unsafe {
            let x = vload_partial::<S, _>(input.as_ptr().add(simd_len), tail);
            let e = crate::simd::exp_f32::<S>(x - max_vec);
            vstore_partial::<S, _>(output.as_mut_ptr().add(simd_len), e, tail);
        }
        if argmax >= simd_len {
            output[argmax] = 1.0;
        }
        for (k, &v) in output[simd_len..].iter().enumerate() {
            if simd_len + k != argmax {
                sum_others_scalar += v;
            }
        }
    }
    let sum_others = sum_vec.reduce_add() + sum_others_scalar;

    // Pass 3: normalize by `1 + sum_others`.
    let inv = 1.0f32 / (1.0f32 + sum_others);
    let inv_vec = inv.splat::<S>();
    let mut i = 0;
    while i < simd_len {
        unsafe {
            let v = vload_unaligned::<S, _>(output.as_ptr().add(i));
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(i), v * inv_vec);
        }
        i += lanes;
    }
    for x in &mut output[i..] {
        *x *= inv;
    }
}

/// Inner row kernel for a single log-softmax row.
#[cfg(feature = "simd")]
#[inline(always)]
fn log_softmax_row_f32_simd<S: macerator::Simd>(input: &[f32], output: &mut [f32]) {
    use macerator::{Scalar, vload_unaligned, vstore_unaligned};
    debug_assert_eq!(input.len(), output.len());
    let len = input.len();
    if len == 1 {
        output[0] = if input[0].is_finite() { 0.0 } else { f32::NAN };
        return;
    }
    let lanes = <f32 as Scalar>::lanes::<S>();
    let simd_len = len / lanes * lanes;

    // Pass 1: row max and single argmax position.
    let (max_val, argmax) = find_max_and_argmax_f32_simd::<S>(input);
    if !max_val.is_finite() {
        output.fill(f32::NAN);
        return;
    }

    // Pass 2: store shifted = x - max (exact 0 at argmax) and accumulate
    // sum_{j != argmax} exp(shifted_j). Split around `argmax_chunk` so both
    // SIMD loops are branchless.
    let max_vec = max_val.splat::<S>();
    let mut sum_vec = 0.0f32.splat::<S>();
    let mut sum_others_scalar = 0.0f32;
    let argmax_chunk = (argmax / lanes) * lanes;

    let phase1_end = argmax_chunk.min(simd_len);
    let mut i = 0;
    while i < phase1_end {
        unsafe {
            let x = vload_unaligned::<S, _>(input.as_ptr().add(i));
            let s = x - max_vec;
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(i), s);
            sum_vec += crate::simd::exp_f32::<S>(s);
        }
        i += lanes;
    }
    if argmax_chunk < simd_len {
        unsafe {
            let x = vload_unaligned::<S, _>(input.as_ptr().add(argmax_chunk));
            let s = x - max_vec;
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(argmax_chunk), s);
        }
        output[argmax] = 0.0;
        for (k, &v) in output[argmax_chunk..argmax_chunk + lanes]
            .iter()
            .enumerate()
        {
            if argmax_chunk + k != argmax {
                sum_others_scalar += v.exp();
            }
        }
        i = argmax_chunk + lanes;
    }
    while i < simd_len {
        unsafe {
            let x = vload_unaligned::<S, _>(input.as_ptr().add(i));
            let s = x - max_vec;
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(i), s);
            sum_vec += crate::simd::exp_f32::<S>(s);
        }
        i += lanes;
    }
    for k in simd_len..len {
        if k == argmax {
            output[k] = 0.0;
        } else {
            let s = input[k] - max_val;
            output[k] = s;
            sum_others_scalar += s.exp();
        }
    }
    let sum_others = sum_vec.reduce_add() + sum_others_scalar;
    let log_z = sum_others.ln_1p();

    // Pass 3: subtract `ln_1p(sum_others)`.
    let log_z_vec = log_z.splat::<S>();
    let mut i = 0;
    while i < simd_len {
        unsafe {
            let v = vload_unaligned::<S, _>(output.as_ptr().add(i));
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(i), v - log_z_vec);
        }
        i += lanes;
    }
    for x in &mut output[i..] {
        *x -= log_z;
    }
}

// f64, f16, bf16 softmax and log_softmax share the same row-parallel dispatcher
// shell. Half-precision paths reuse a single f32 scratch buffer per chunk so
// exponentials are computed once without double-rounding across passes.

macro_rules! softmax_last_native {
    ($fn_name:ident, $T:ty, $zero:expr, $dtype:expr, $row_fn:ident) => {
        fn $fn_name(tensor: FlexTensor) -> FlexTensor {
            let shape = tensor.layout().shape().clone();
            let last = *shape.last().expect("softmax: empty shape");
            let input: &[$T] = tensor.storage();
            if last == 0 || input.is_empty() {
                return tensor;
            }
            let mut output: Vec<$T> = vec![$zero; input.len()];

            #[cfg(feature = "rayon")]
            {
                use rayon::prelude::*;
                const ROWS_PER_TASK: usize = 64;
                let chunk_elems = ROWS_PER_TASK * last;
                output
                    .par_chunks_mut(chunk_elems)
                    .zip(input.par_chunks(chunk_elems))
                    .for_each(|(o_chunk, i_chunk)| {
                        for (i, o) in i_chunk
                            .chunks_exact(last)
                            .zip(o_chunk.chunks_exact_mut(last))
                        {
                            $row_fn(i, o);
                        }
                    });
            }
            #[cfg(not(feature = "rayon"))]
            {
                for (i, o) in input.chunks_exact(last).zip(output.chunks_exact_mut(last)) {
                    $row_fn(i, o);
                }
            }

            FlexTensor::new(Bytes::from_elems(output), Layout::contiguous(shape), $dtype)
        }
    };
}

macro_rules! softmax_last_half {
    ($fn_name:ident, $T:ty, $zero:expr, $dtype:expr, $row_fn:ident) => {
        fn $fn_name(tensor: FlexTensor) -> FlexTensor {
            let shape = tensor.layout().shape().clone();
            let last = *shape.last().expect("softmax: empty shape");
            let input: &[$T] = tensor.storage();
            if last == 0 || input.is_empty() {
                return tensor;
            }
            let mut output: Vec<$T> = vec![$zero; input.len()];

            #[cfg(feature = "rayon")]
            {
                use rayon::prelude::*;
                const ROWS_PER_TASK: usize = 64;
                let chunk_elems = ROWS_PER_TASK * last;
                output
                    .par_chunks_mut(chunk_elems)
                    .zip(input.par_chunks(chunk_elems))
                    .for_each(|(o_chunk, i_chunk)| {
                        let mut scratch = vec![0.0f32; last];
                        for (i, o) in i_chunk
                            .chunks_exact(last)
                            .zip(o_chunk.chunks_exact_mut(last))
                        {
                            $row_fn(i, o, &mut scratch);
                        }
                    });
            }
            #[cfg(not(feature = "rayon"))]
            {
                let mut scratch = vec![0.0f32; last];
                for (i, o) in input.chunks_exact(last).zip(output.chunks_exact_mut(last)) {
                    $row_fn(i, o, &mut scratch);
                }
            }

            FlexTensor::new(Bytes::from_elems(output), Layout::contiguous(shape), $dtype)
        }
    };
}

/// Half-precision softmax row kernel. Keeps shifted exponentials and the
/// argmax-excluding sum in an `f32` scratch buffer so normalization rounds once
/// at the final cast (preserving exact normalization over wide BF16/F16 axes).
macro_rules! softmax_row_half {
    ($fn_name:ident, $T:ty) => {
        #[inline]
        fn $fn_name(input: &[$T], output: &mut [$T], scratch: &mut [f32]) {
            if input.len() == 1 {
                let x = input[0].to_f32();
                output[0] = <$T>::from_f32(if x.is_finite() { 1.0 } else { f32::NAN });
                return;
            }
            let mut max_val = input[0].to_f32();
            let mut argmax = 0usize;
            for (i, &x) in input.iter().enumerate().skip(1) {
                let xf = x.to_f32();
                if xf > max_val {
                    max_val = xf;
                    argmax = i;
                }
            }
            if !max_val.is_finite() {
                output.fill(<$T>::from_f32(f32::NAN));
                return;
            }
            let mut sum_others = 0.0f32;
            for (i, &x) in input.iter().enumerate() {
                if i == argmax {
                    scratch[i] = 1.0;
                } else {
                    let e = (x.to_f32() - max_val).exp();
                    scratch[i] = e;
                    sum_others += e;
                }
            }
            let inv = 1.0f32 / (1.0f32 + sum_others);
            for (o, &s) in output.iter_mut().zip(scratch.iter()) {
                *o = <$T>::from_f32(s * inv);
            }
        }
    };
}

/// Half-precision log-softmax row kernel. Accumulates in `f32` and applies
/// `ln_1p(sum_others)` before casting once to the target dtype.
macro_rules! log_softmax_row_half {
    ($fn_name:ident, $T:ty) => {
        #[inline]
        fn $fn_name(input: &[$T], output: &mut [$T], scratch: &mut [f32]) {
            if input.len() == 1 {
                let x = input[0].to_f32();
                output[0] = <$T>::from_f32(if x.is_finite() { 0.0 } else { f32::NAN });
                return;
            }
            let mut max_val = input[0].to_f32();
            let mut argmax = 0usize;
            for (i, &x) in input.iter().enumerate().skip(1) {
                let xf = x.to_f32();
                if xf > max_val {
                    max_val = xf;
                    argmax = i;
                }
            }
            if !max_val.is_finite() {
                output.fill(<$T>::from_f32(f32::NAN));
                return;
            }
            let mut sum_others = 0.0f32;
            for (i, &x) in input.iter().enumerate() {
                if i == argmax {
                    scratch[i] = 0.0;
                } else {
                    let s = x.to_f32() - max_val;
                    scratch[i] = s;
                    sum_others += s.exp();
                }
            }
            let log_z = sum_others.ln_1p();
            for (o, &s) in output.iter_mut().zip(scratch.iter()) {
                *o = <$T>::from_f32(s - log_z);
            }
        }
    };
}

#[inline]
fn softmax_row_f64(input: &[f64], output: &mut [f64]) {
    if input.len() == 1 {
        output[0] = if input[0].is_finite() { 1.0 } else { f64::NAN };
        return;
    }
    let mut max_val = input[0];
    let mut argmax = 0usize;
    for (i, &x) in input.iter().enumerate().skip(1) {
        if x > max_val {
            max_val = x;
            argmax = i;
        }
    }
    if !max_val.is_finite() {
        output.fill(f64::NAN);
        return;
    }
    let mut sum_others = 0.0f64;
    for (i, &x) in input.iter().enumerate() {
        if i == argmax {
            output[i] = 1.0;
        } else {
            let e = (x - max_val).exp();
            output[i] = e;
            sum_others += e;
        }
    }
    let inv = 1.0f64 / (1.0f64 + sum_others);
    for x in output.iter_mut() {
        *x *= inv;
    }
}

#[inline]
fn log_softmax_row_f64(input: &[f64], output: &mut [f64]) {
    if input.len() == 1 {
        output[0] = if input[0].is_finite() { 0.0 } else { f64::NAN };
        return;
    }
    let mut max_val = input[0];
    let mut argmax = 0usize;
    for (i, &x) in input.iter().enumerate().skip(1) {
        if x > max_val {
            max_val = x;
            argmax = i;
        }
    }
    if !max_val.is_finite() {
        output.fill(f64::NAN);
        return;
    }
    let mut sum_others = 0.0f64;
    for (i, &x) in input.iter().enumerate() {
        if i == argmax {
            output[i] = 0.0;
        } else {
            let s = x - max_val;
            output[i] = s;
            sum_others += s.exp();
        }
    }
    let log_z = sum_others.ln_1p();
    for x in output.iter_mut() {
        *x -= log_z;
    }
}

softmax_row_half!(softmax_row_f16, f16);
softmax_row_half!(softmax_row_bf16, bf16);
log_softmax_row_half!(log_softmax_row_f16, f16);
log_softmax_row_half!(log_softmax_row_bf16, bf16);

softmax_last_native!(softmax_last_f64, f64, 0.0f64, DType::F64, softmax_row_f64);
softmax_last_half!(
    softmax_last_f16,
    f16,
    f16::from_f32(0.0),
    DType::F16,
    softmax_row_f16
);
softmax_last_half!(
    softmax_last_bf16,
    bf16,
    bf16::from_f32(0.0),
    DType::BF16,
    softmax_row_bf16
);

softmax_last_native!(
    log_softmax_last_f64,
    f64,
    0.0f64,
    DType::F64,
    log_softmax_row_f64
);
softmax_last_half!(
    log_softmax_last_f16,
    f16,
    f16::from_f32(0.0),
    DType::F16,
    log_softmax_row_f16
);
softmax_last_half!(
    log_softmax_last_bf16,
    bf16,
    bf16::from_f32(0.0),
    DType::BF16,
    log_softmax_row_bf16
);

// ============================================================================
// Fused layer_norm
// ============================================================================
//
// Backs the `ModuleOps::layer_norm` hook, replacing the default decomposition
// into ~6 primitive tensor ops with intermediate allocations. The f32 SIMD
// row kernel makes three passes (mean, centered variance, normalize+affine)
// via macerator; the scalar fallback and f64 paths use Welford.

/// Fused layer normalization along the last axis.
///
/// Applies `y = ((x - mean) / sqrt(var + eps)) * gamma + beta`, where
/// `mean` and `var` are computed per row along the last axis of `input`.
/// `gamma` and `beta` are 1-D tensors of length `input.shape()[-1]`;
/// `beta` is optional (set to `None` for a bias-free layer norm).
///
/// The f32 SIMD row kernel makes three passes (mean, centered variance,
/// normalize+affine) via macerator; each row stays cache-hot across them.
/// With the `simd` feature off, the scalar fallback uses Welford.
///
/// Supports `f32` (SIMD-vectorized), `f64` (scalar + LLVM autovec), and
/// `f16`/`bf16` (via an f32 cast-fuse-cast shell; the f32 row kernel
/// already accumulates in f32, so this matches the precision a
/// half-precision-native kernel would produce).
///
/// # Panics
///
/// * If `input`'s dtype is not one of `f32`/`f64`/`f16`/`bf16`.
/// * If `input` has rank 0.
/// * If `gamma` (or `beta`, when present) is not a 1-D tensor of length
///   equal to the last dim of `input`.
pub fn layer_norm(
    input: FloatTensor<Flex>,
    gamma: FloatTensor<Flex>,
    beta: Option<FloatTensor<Flex>>,
    epsilon: f64,
) -> FloatTensor<Flex> {
    let rank = input.shape().num_dims();
    assert!(rank >= 1, "layer_norm: input must have at least one dim");
    // Keep gamma/beta dtypes aligned with the input. The half-precision path
    // (see `layer_norm_via_f32`) ultimately accesses storage using the input's
    // element type, and a mismatch would panic there; reject it up front with
    // a clearer layer_norm-specific error message.
    assert_eq!(
        gamma.dtype(),
        input.dtype(),
        "layer_norm: gamma dtype {:?} does not match input dtype {:?}",
        gamma.dtype(),
        input.dtype(),
    );
    if let Some(ref b) = beta {
        assert_eq!(
            b.dtype(),
            input.dtype(),
            "layer_norm: beta dtype {:?} does not match input dtype {:?}",
            b.dtype(),
            input.dtype(),
        );
    }
    let input = input.to_contiguous();
    let gamma = gamma.to_contiguous();
    let beta = beta.map(|b| b.to_contiguous());

    let d_model = *input
        .layout()
        .shape()
        .last()
        .expect("layer_norm: empty shape");
    // Validate rank + length explicitly rather than just last-dim == d_model.
    // A gamma shaped like `[2, d_model]` would pass a last-dim check but
    // has 2*d_model elements, which would index the wrong data in the row
    // kernel (caught by an inner assert, but with a confusing message).
    let gamma_shape = gamma.layout().shape();
    assert!(
        gamma_shape.len() == 1 && gamma_shape[0] == d_model,
        "layer_norm: gamma must be a 1-D tensor of length equal to last dim of input \
         (got shape {:?}, expected [{}])",
        gamma_shape,
        d_model,
    );
    if let Some(ref b) = beta {
        let beta_shape = b.layout().shape();
        assert!(
            beta_shape.len() == 1 && beta_shape[0] == d_model,
            "layer_norm: beta must be a 1-D tensor of length equal to last dim of input \
             (got shape {:?}, expected [{}])",
            beta_shape,
            d_model,
        );
    }

    match input.dtype() {
        DType::F32 => layer_norm_f32(input, gamma, beta, epsilon as f32),
        DType::F64 => layer_norm_f64(input, gamma, beta, epsilon),
        DType::F16 => {
            layer_norm_via_f32::<f16>(input, gamma, beta, epsilon, f16::to_f32, f16::from_f32)
        }
        DType::BF16 => {
            layer_norm_via_f32::<bf16>(input, gamma, beta, epsilon, bf16::to_f32, bf16::from_f32)
        }
        dtype => panic!("burn_flex::layer_norm: unsupported dtype {:?}", dtype),
    }
}

fn layer_norm_via_f32<E: burn_backend::Element + bytemuck::Pod + Copy>(
    input: FlexTensor,
    gamma: FlexTensor,
    beta: Option<FlexTensor>,
    epsilon: f64,
    to_f32: fn(E) -> f32,
    from_f32: fn(f32) -> E,
) -> FlexTensor {
    let input_f32 = crate::ops::module::cast_to_f32::<E>(input, to_f32);
    let gamma_f32 = crate::ops::module::cast_to_f32::<E>(gamma, to_f32);
    let beta_f32 = beta.map(|b| crate::ops::module::cast_to_f32::<E>(b, to_f32));
    let out = layer_norm_f32(input_f32, gamma_f32, beta_f32, epsilon as f32);
    crate::ops::module::cast_from_f32::<E>(out, from_f32)
}

/// Fused f64 layer_norm. The Welford mean/variance pass is serial (the
/// mean update on iteration `k` depends on iteration `k-1`); the
/// normalize+affine pass autovectorizes on targets with f64 SIMD. A
/// macerator f64 path can be added if profiling shows it matters.
fn layer_norm_f64(
    input: FlexTensor,
    gamma: FlexTensor,
    beta: Option<FlexTensor>,
    epsilon: f64,
) -> FlexTensor {
    let shape = input.layout().shape().clone();
    let d_model = *shape.last().expect("layer_norm: empty shape");
    if d_model == 0 {
        return input;
    }
    let input_data: &[f64] = input.storage();
    let gamma_data: &[f64] = gamma.storage();
    let beta_data: Option<&[f64]> = beta.as_ref().map(|b| b.storage());
    let mut output: Vec<f64> = vec![0.0; input_data.len()];

    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        const ROWS_PER_TASK: usize = 64;
        let chunk_elems = ROWS_PER_TASK * d_model;
        match beta_data {
            Some(beta_slice) => {
                output
                    .par_chunks_mut(chunk_elems)
                    .zip(input_data.par_chunks(chunk_elems))
                    .for_each(|(o, i)| {
                        layer_norm_rows_f64_with_beta(
                            i, o, gamma_data, beta_slice, d_model, epsilon,
                        );
                    });
            }
            None => {
                output
                    .par_chunks_mut(chunk_elems)
                    .zip(input_data.par_chunks(chunk_elems))
                    .for_each(|(o, i)| {
                        layer_norm_rows_f64_no_beta(i, o, gamma_data, d_model, epsilon);
                    });
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        match beta_data {
            Some(beta_slice) => layer_norm_rows_f64_with_beta(
                input_data,
                output.as_mut_slice(),
                gamma_data,
                beta_slice,
                d_model,
                epsilon,
            ),
            None => layer_norm_rows_f64_no_beta(
                input_data,
                output.as_mut_slice(),
                gamma_data,
                d_model,
                epsilon,
            ),
        }
    }

    FlexTensor::new(
        Bytes::from_elems(output),
        Layout::contiguous(shape),
        DType::F64,
    )
}

#[inline]
fn layer_norm_rows_f64_with_beta(
    input: &[f64],
    output: &mut [f64],
    gamma: &[f64],
    beta: &[f64],
    d_model: usize,
    epsilon: f64,
) {
    for (in_row, out_row) in input.chunks(d_model).zip(output.chunks_mut(d_model)) {
        let (mean, inv_std) = welford_f64(in_row, epsilon);
        for (i, &x) in in_row.iter().enumerate() {
            out_row[i] = (x - mean) * (inv_std * gamma[i]) + beta[i];
        }
    }
}

#[inline]
fn layer_norm_rows_f64_no_beta(
    input: &[f64],
    output: &mut [f64],
    gamma: &[f64],
    d_model: usize,
    epsilon: f64,
) {
    for (in_row, out_row) in input.chunks(d_model).zip(output.chunks_mut(d_model)) {
        let (mean, inv_std) = welford_f64(in_row, epsilon);
        for (i, &x) in in_row.iter().enumerate() {
            out_row[i] = (x - mean) * (inv_std * gamma[i]);
        }
    }
}

#[inline]
fn welford_f64(row: &[f64], epsilon: f64) -> (f64, f64) {
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    for (k, &x) in row.iter().enumerate() {
        let n_k = (k + 1) as f64;
        let delta = x - mean;
        mean += delta / n_k;
        m2 += delta * (x - mean);
    }
    let var = m2 / row.len() as f64;
    (mean, 1.0f64 / (var + epsilon).sqrt())
}

fn layer_norm_f32(
    input: FlexTensor,
    gamma: FlexTensor,
    beta: Option<FlexTensor>,
    epsilon: f32,
) -> FlexTensor {
    let shape = input.layout().shape().clone();
    let d_model = *shape.last().expect("layer_norm: empty shape");
    if d_model == 0 {
        return input;
    }

    let input_data: &[f32] = input.storage();
    let gamma_data: &[f32] = gamma.storage();
    let beta_data: Option<&[f32]> = beta.as_ref().map(|b| b.storage());

    let n = input_data.len();
    // See softmax_last_f32 for the rationale on zero-init instead of
    // `spare_capacity_mut` + `&mut [f32]` cast: the latter creates a
    // reference to uninitialized f32 values, which is UB under Rust's
    // aliasing model even with no intervening read.
    let mut output: Vec<f32> = vec![0.0; n];
    let out_slice = output.as_mut_slice();

    // `#[macerator::with_simd]` can't auto-lifetime through
    // `Option<&[T]>`, so we dispatch two separate monomorphized
    // versions, one with beta and one without. Both call into the
    // same shared row kernel.
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        const ROWS_PER_TASK: usize = 64;
        let chunk_elems = ROWS_PER_TASK * d_model;
        match beta_data {
            Some(beta_slice) => {
                out_slice
                    .par_chunks_mut(chunk_elems)
                    .zip(input_data.par_chunks(chunk_elems))
                    .for_each(|(o, i)| {
                        layer_norm_rows_f32_with_beta(
                            i, o, gamma_data, beta_slice, d_model, epsilon,
                        );
                    });
            }
            None => {
                out_slice
                    .par_chunks_mut(chunk_elems)
                    .zip(input_data.par_chunks(chunk_elems))
                    .for_each(|(o, i)| {
                        layer_norm_rows_f32_no_beta(i, o, gamma_data, d_model, epsilon);
                    });
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        match beta_data {
            Some(beta_slice) => layer_norm_rows_f32_with_beta(
                input_data, out_slice, gamma_data, beta_slice, d_model, epsilon,
            ),
            None => {
                layer_norm_rows_f32_no_beta(input_data, out_slice, gamma_data, d_model, epsilon)
            }
        }
    }

    FlexTensor::new(
        Bytes::from_elems(output),
        Layout::contiguous(shape),
        DType::F32,
    )
}

/// Row sweep for f32 layer_norm with bias. Delegates to the SIMD kernel
/// when the `simd` feature is enabled; otherwise uses a scalar row loop.
#[inline]
fn layer_norm_rows_f32_with_beta(
    input: &[f32],
    output: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    d_model: usize,
    epsilon: f32,
) {
    // Release-mode invariant checks; see softmax_rows_f32 for rationale.
    assert_eq!(input.len(), output.len());
    assert_eq!(input.len() % d_model, 0);
    assert_eq!(gamma.len(), d_model);
    assert_eq!(beta.len(), d_model);
    #[cfg(feature = "simd")]
    layer_norm_rows_f32_with_beta_simd(input, output, gamma, beta, d_model, epsilon);
    #[cfg(not(feature = "simd"))]
    {
        for (in_row, out_row) in input.chunks(d_model).zip(output.chunks_mut(d_model)) {
            layer_norm_row_f32_scalar(in_row, out_row, gamma, Some(beta), epsilon);
        }
    }
}

/// Row sweep for f32 layer_norm without bias.
#[inline]
fn layer_norm_rows_f32_no_beta(
    input: &[f32],
    output: &mut [f32],
    gamma: &[f32],
    d_model: usize,
    epsilon: f32,
) {
    // Release-mode invariant checks; see softmax_rows_f32 for rationale.
    assert_eq!(input.len(), output.len());
    assert_eq!(input.len() % d_model, 0);
    assert_eq!(gamma.len(), d_model);
    #[cfg(feature = "simd")]
    layer_norm_rows_f32_no_beta_simd(input, output, gamma, d_model, epsilon);
    #[cfg(not(feature = "simd"))]
    {
        for (in_row, out_row) in input.chunks(d_model).zip(output.chunks_mut(d_model)) {
            layer_norm_row_f32_scalar(in_row, out_row, gamma, None, epsilon);
        }
    }
}

/// Scalar fallback row kernel for layer_norm when the `simd` feature is
/// disabled. Welford mean/variance, then normalize+affine.
#[cfg(not(feature = "simd"))]
#[inline]
fn layer_norm_row_f32_scalar(
    input: &[f32],
    output: &mut [f32],
    gamma: &[f32],
    beta: Option<&[f32]>,
    epsilon: f32,
) {
    // Welford's online algorithm tracks a running mean instead of a raw
    // sum, so it avoids the E[x^2] - E[x]^2 cancellation and the mean stays
    // finite for inputs whose raw sum would overflow f32.
    let len = input.len();
    let mut mean = 0.0f32;
    let mut m2 = 0.0f32;
    for (k, &x) in input.iter().enumerate() {
        let n_k = (k + 1) as f32;
        let delta = x - mean;
        mean += delta / n_k;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    let var = m2 / len as f32;
    let inv_std = 1.0f32 / (var + epsilon).sqrt();
    for (i, &x) in input.iter().enumerate() {
        let scale = inv_std * gamma[i];
        let normed = (x - mean) * scale;
        output[i] = match beta {
            Some(b) => normed + b[i],
            None => normed,
        };
    }
}

/// SIMD-dispatched row sweep for f32 layer_norm with bias (beta). One
/// macerator dispatch per chunk of rows, amortized over the whole chunk.
#[cfg(feature = "simd")]
#[macerator::with_simd]
fn layer_norm_rows_f32_with_beta_simd<S: macerator::Simd>(
    input: &[f32],
    output: &mut [f32],
    gamma: &[f32],
    beta: &[f32],
    d_model: usize,
    epsilon: f32,
) {
    debug_assert_eq!(input.len(), output.len());
    debug_assert_eq!(input.len() % d_model, 0);
    debug_assert_eq!(gamma.len(), d_model);
    debug_assert_eq!(beta.len(), d_model);
    for (in_row, out_row) in input.chunks(d_model).zip(output.chunks_mut(d_model)) {
        layer_norm_row_f32_simd::<S>(in_row, out_row, gamma, Some(beta), epsilon);
    }
}

/// SIMD-dispatched row sweep for f32 layer_norm without bias.
#[cfg(feature = "simd")]
#[macerator::with_simd]
fn layer_norm_rows_f32_no_beta_simd<S: macerator::Simd>(
    input: &[f32],
    output: &mut [f32],
    gamma: &[f32],
    d_model: usize,
    epsilon: f32,
) {
    debug_assert_eq!(input.len(), output.len());
    debug_assert_eq!(input.len() % d_model, 0);
    debug_assert_eq!(gamma.len(), d_model);
    for (in_row, out_row) in input.chunks(d_model).zip(output.chunks_mut(d_model)) {
        layer_norm_row_f32_simd::<S>(in_row, out_row, gamma, None, epsilon);
    }
}

/// Single-row layer_norm kernel. Three vectorized passes: mean, centered
/// variance, normalize+affine. The row stays cache-hot across all three.
#[cfg(feature = "simd")]
#[inline(always)]
fn layer_norm_row_f32_simd<S: macerator::Simd>(
    input: &[f32],
    output: &mut [f32],
    gamma: &[f32],
    beta: Option<&[f32]>,
    epsilon: f32,
) {
    use macerator::{Scalar, vload_unaligned, vstore_unaligned};
    let lanes = <f32 as Scalar>::lanes::<S>();
    let len = input.len();
    let simd_len = len / lanes * lanes;
    let n = len as f32;

    // Pass 1: mean.
    let mut acc = 0.0f32.splat::<S>();
    let mut i = 0;
    while i < simd_len {
        unsafe {
            acc += vload_unaligned::<S, _>(input.as_ptr().add(i));
        }
        i += lanes;
    }
    let mut sum = acc.reduce_add();
    for &x in &input[simd_len..] {
        sum += x;
    }
    let mean = sum / n;
    let mean_vec = mean.splat::<S>();

    // Pass 2: biased variance, centered to avoid the E[x^2] - E[x]^2
    // cancellation (#5607). Matches burn::nn::LayerNorm (var_mean_bias).
    let mut acc = 0.0f32.splat::<S>();
    let mut i = 0;
    while i < simd_len {
        unsafe {
            let d = vload_unaligned::<S, _>(input.as_ptr().add(i)) - mean_vec;
            // Vector::mul_add(self, a, b) = self*a + b, so d*d + acc.
            acc = d.mul_add(d, acc);
        }
        i += lanes;
    }
    let mut sumsq = acc.reduce_add();
    for &x in &input[simd_len..] {
        let d = x - mean;
        sumsq += d * d;
    }
    let var = sumsq / n;
    let inv_std = 1.0f32 / (var + epsilon).sqrt();

    // Pass 3: normalize and affine transform.
    //   out[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i]
    // mean_vec and inv_std_vec are splatted once per row. gamma and beta
    // are read once per element; both fit in L1 and are shared across all
    // rows within a rayon chunk.
    let inv_std_vec = inv_std.splat::<S>();
    let mut i = 0;
    while i < simd_len {
        unsafe {
            let x = vload_unaligned::<S, _>(input.as_ptr().add(i));
            let g = vload_unaligned::<S, _>(gamma.as_ptr().add(i));
            // scale = inv_std * g
            let scale = inv_std_vec * g;
            // centered = x - mean
            let centered = x - mean_vec;
            // out = centered * scale  (+ beta if present)
            let normed = centered * scale;
            let out = if let Some(b) = beta {
                let b_vec = vload_unaligned::<S, _>(b.as_ptr().add(i));
                normed + b_vec
            } else {
                normed
            };
            vstore_unaligned::<S, _>(output.as_mut_ptr().add(i), out);
        }
        i += lanes;
    }
    // Scalar tail
    while i < len {
        let centered = input[i] - mean;
        let normed = centered * inv_std * gamma[i];
        output[i] = match beta {
            Some(b) => normed + b[i],
            None => normed,
        };
        i += 1;
    }
}

// Tests kept here exercise flex-specific behavior: SIMD boundaries, rayon
// chunk boundaries, non-contiguous input handling, the flex-internal
// layer_norm op (no public API yet), and dtype-specific fused softmax
// paths (f16/bf16/f64). Plain activation/softmax smoke tests have been
// migrated to burn-backend-tests so they cover every backend. When adding
// new tests, keep them here only if they probe flex internals; otherwise
// add them to crates/burn-backend-tests/tests/tensor/float/activation/.
#[cfg(test)]
mod tests {
    use alloc::vec;
    use burn_backend::{DType, TensorData, TensorMetadata, Tolerance};
    use burn_std::{bf16, f16};
    use num_traits::Float;

    use crate::FlexTensor;

    // ============================================================================
    // Reference implementations (per-row, last-axis).
    //
    // These mirror the contract the fused kernel commits to: stable softmax via
    // (x - max), layer_norm via (x - mean) * inv(sqrt(var + eps)) with optional
    // affine. Written in plain Rust over f32/f64 slices so the tests avoid any
    // tensor-library dependency.
    // ============================================================================

    fn softmax_row<T: Float>(row_in: &[T], row_out: &mut [T]) {
        let max = row_in
            .iter()
            .copied()
            .fold(T::neg_infinity(), |a, b| if a > b { a } else { b });
        let mut sum = T::zero();
        for (i, &x) in row_in.iter().enumerate() {
            let e = (x - max).exp();
            row_out[i] = e;
            sum = sum + e;
        }
        for v in row_out.iter_mut() {
            *v = *v / sum;
        }
    }

    fn softmax_last_ref<T: Float>(data: &[T], row_len: usize) -> Vec<T> {
        let mut out = vec![T::zero(); data.len()];
        for (i, o) in data.chunks(row_len).zip(out.chunks_mut(row_len)) {
            softmax_row(i, o);
        }
        out
    }

    fn layer_norm_row<T: Float>(
        row_in: &[T],
        gamma: &[T],
        beta: Option<&[T]>,
        eps: T,
        row_out: &mut [T],
    ) {
        let n = T::from(row_in.len()).unwrap();
        let mean = row_in.iter().copied().fold(T::zero(), |a, b| a + b) / n;
        let var = row_in
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .fold(T::zero(), |a, b| a + b)
            / n;
        let inv_std = T::one() / (var + eps).sqrt();
        for (i, &x) in row_in.iter().enumerate() {
            let normed = (x - mean) * inv_std;
            let scaled = normed * gamma[i];
            row_out[i] = match beta {
                Some(b) => scaled + b[i],
                None => scaled,
            };
        }
    }

    fn layer_norm_last_ref<T: Float>(
        data: &[T],
        gamma: &[T],
        beta: Option<&[T]>,
        eps: T,
        row_len: usize,
    ) -> Vec<T> {
        let mut out = vec![T::zero(); data.len()];
        for (i, o) in data.chunks(row_len).zip(out.chunks_mut(row_len)) {
            layer_norm_row(i, gamma, beta, eps, o);
        }
        out
    }

    // ============================================================================
    // Helpers: FlexTensor constructors for typed inputs.
    // ============================================================================

    fn flex_f32(data: Vec<f32>, shape: &[usize]) -> FlexTensor {
        FlexTensor::from_data(TensorData::new(data, shape.to_vec()))
    }

    fn flex_f64(data: Vec<f64>, shape: &[usize]) -> FlexTensor {
        FlexTensor::from_data(TensorData::new(data, shape.to_vec()))
    }

    fn flex_half<T: burn_backend::Element>(data: Vec<T>, shape: &[usize]) -> FlexTensor {
        FlexTensor::from_data(TensorData::new(data, shape.to_vec()))
    }

    // ============================================================================
    // layer_norm tests
    // ============================================================================

    #[test]
    fn test_layer_norm_2d_with_beta() {
        let t = flex_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);
        let gamma = flex_f32(vec![1.0; 4], &[4]);
        let beta = flex_f32(vec![0.0; 4], &[4]);
        let out = crate::ops::activation::layer_norm(t, gamma, Some(beta), 1e-5);

        let expected: Vec<f32> = vec![
            -1.3416408, -0.4472136, 0.4472136, 1.3416408, -1.3416408, -0.4472136, 0.4472136,
            1.3416408,
        ];
        out.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, vec![2, 4]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn test_layer_norm_with_affine() {
        let t = flex_f32(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);
        let gamma = flex_f32(vec![2.0, 0.5, 1.0, 3.0], &[4]);
        let beta = flex_f32(vec![1.0, -1.0, 0.0, 2.0], &[4]);
        let out = crate::ops::activation::layer_norm(t, gamma, Some(beta), 1e-5);

        // normalized = [-1.3416, -0.4472, 0.4472, 1.3416]
        // affine: [-1.6833, -1.2236, 0.4472, 6.0249]
        out.into_data().assert_approx_eq::<f32>(
            &TensorData::new(vec![-1.6833, -1.2236, 0.4472, 6.0249], vec![1, 4]),
            Tolerance::absolute(1e-3),
        );
    }

    #[test]
    fn test_layer_norm_no_beta() {
        let t = flex_f32(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);
        let gamma = flex_f32(vec![1.0; 4], &[4]);
        let out = crate::ops::activation::layer_norm(t, gamma, None, 1e-5);

        out.into_data().assert_approx_eq::<f32>(
            &TensorData::new(
                vec![-1.3416408, -0.4472136, 0.4472136, 1.3416408],
                vec![1, 4],
            ),
            Tolerance::absolute(1e-4),
        );
    }

    // ============================================================================
    // softmax SIMD / rayon boundary tests
    // ============================================================================

    #[test]
    fn test_softmax_simd_body_row() {
        // Row length 32 ensures the SIMD body runs on every supported target:
        // NEON (lanes=4), AVX2 (lanes=8), AVX-512 (lanes=16), SIMD128 (lanes=4).
        let data: Vec<f32> = (0..32).map(|i| i as f32 * 0.1).collect();
        let expected = softmax_last_ref(&data, 32);
        let fused = crate::ops::activation::softmax(flex_f32(data, &[1, 32]), 1);
        fused.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, vec![1, 32]),
            Tolerance::absolute(1e-5),
        );
    }

    #[test]
    fn test_softmax_multi_chunk_rayon() {
        // 100 rows > ROWS_PER_TASK (64) triggers the rayon par_chunks path.
        let data: Vec<f32> = (0..100 * 16).map(|i| ((i % 17) as f32) * 0.05).collect();
        let expected = softmax_last_ref(&data, 16);
        let fused = crate::ops::activation::softmax(flex_f32(data, &[100, 16]), 1);
        fused.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, vec![100, 16]),
            Tolerance::absolute(1e-5),
        );
    }

    #[test]
    fn test_softmax_f64() {
        // Exercises softmax_last_dtype! + softmax_row_native f64 path.
        let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let expected = softmax_last_ref(&data, 4);
        let fused = crate::ops::activation::softmax(flex_f64(data, &[2, 4]), 1);
        fused.into_data().assert_approx_eq::<f64>(
            &TensorData::new(expected, vec![2, 4]),
            Tolerance::absolute(1e-10),
        );
    }

    #[test]
    fn test_softmax_f16() {
        // Exercises softmax_last_dtype! + softmax_row_half f16 path.
        let source: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5];
        let data: Vec<f16> = source.iter().map(|&x| f16::from_f32(x)).collect();
        let expected = softmax_last_ref(&data, 4);
        let fused = crate::ops::activation::softmax(flex_half(data, &[2, 4]), 1);
        fused.into_data().assert_approx_eq::<f16>(
            &TensorData::new(expected, vec![2, 4]),
            Tolerance::absolute(1e-2),
        );
    }

    #[test]
    fn test_softmax_bf16() {
        // Exercises softmax_last_dtype! + softmax_row_half bf16 path.
        let source: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5];
        let data: Vec<bf16> = source.iter().map(|&x| bf16::from_f32(x)).collect();
        let expected = softmax_last_ref(&data, 4);
        let fused = crate::ops::activation::softmax(flex_half(data, &[2, 4]), 1);
        fused.into_data().assert_approx_eq::<bf16>(
            &TensorData::new(expected, vec![2, 4]),
            Tolerance::absolute(5e-2),
        );
    }

    #[test]
    fn test_softmax_multi_chunk_f64() {
        // 150 rows > 64 triggers the multi-chunk rayon path for f64
        let n_rows = 150;
        let d_cols = 8;
        let data: Vec<f64> = (0..n_rows * d_cols)
            .map(|i| ((i % 11) as f64) * 0.1 - 0.5)
            .collect();
        let expected = softmax_last_ref(&data, d_cols);
        let fused = crate::ops::activation::softmax(flex_f64(data, &[n_rows, d_cols]), 1);
        fused.into_data().assert_approx_eq::<f64>(
            &TensorData::new(expected, vec![n_rows, d_cols]),
            Tolerance::absolute(1e-10),
        );
    }

    #[test]
    fn test_softmax_multi_chunk_f16() {
        // 150 rows > 64 triggers the multi-chunk rayon path for f16
        let n_rows = 150;
        let d_cols = 8;
        let source: Vec<f32> = (0..n_rows * d_cols)
            .map(|i| ((i % 11) as f32) * 0.1 - 0.5)
            .collect();
        let data: Vec<f16> = source.iter().map(|&x| f16::from_f32(x)).collect();
        let expected = softmax_last_ref(&data, d_cols);
        let fused = crate::ops::activation::softmax(flex_half(data, &[n_rows, d_cols]), 1);
        fused.into_data().assert_approx_eq::<f16>(
            &TensorData::new(expected, vec![n_rows, d_cols]),
            Tolerance::absolute(1e-2),
        );
    }

    #[test]
    fn test_softmax_multi_chunk_bf16() {
        // 150 rows > 64 triggers the multi-chunk rayon path for bf16
        let n_rows = 150;
        let d_cols = 8;
        let source: Vec<f32> = (0..n_rows * d_cols)
            .map(|i| ((i % 11) as f32) * 0.1 - 0.5)
            .collect();
        let data: Vec<bf16> = source.iter().map(|&x| bf16::from_f32(x)).collect();
        let expected = softmax_last_ref(&data, d_cols);
        let fused = crate::ops::activation::softmax(flex_half(data, &[n_rows, d_cols]), 1);
        fused.into_data().assert_approx_eq::<bf16>(
            &TensorData::new(expected, vec![n_rows, d_cols]),
            Tolerance::absolute(5e-2),
        );
    }

    #[test]
    fn test_layer_norm_large_mean_small_spread() {
        // Row mean far larger than row spread. A one-pass E[x^2] - E[x]^2
        // variance cancels catastrophically here and is off by ~1.0 (issue
        // #5607). Odd length also covers the SIMD tail. Larger means are
        // omitted: f32 rounding of the mean itself then exceeds the tolerance.
        let data: Vec<f32> = (0..17).map(|i| 100.0 + i as f32 * 1e-3).collect();
        let data_f64: Vec<f64> = data.iter().map(|&x| x as f64).collect();
        let expected: Vec<f32> = layer_norm_last_ref(&data_f64, &[1.0; 17], None, 1e-5, 17)
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let out = crate::ops::activation::layer_norm(
            flex_f32(data, &[1, 17]),
            flex_f32(vec![1.0; 17], &[17]),
            None,
            1e-5,
        );
        out.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, vec![1, 17]),
            Tolerance::absolute(1e-2),
        );
    }

    #[test]
    fn test_layer_norm_multi_chunk_rayon() {
        // 128 rows > ROWS_PER_TASK (64) triggers the rayon path.
        let data: Vec<f32> = (0..128 * 16).map(|i| ((i % 19) as f32) * 0.03).collect();
        let gamma_data: Vec<f32> = vec![1.0; 16];
        let beta_data: Vec<f32> = vec![0.0; 16];
        let expected = layer_norm_last_ref(&data, &gamma_data, Some(&beta_data), 1e-5f32, 16);
        let fused = crate::ops::activation::layer_norm(
            flex_f32(data, &[128, 16]),
            flex_f32(gamma_data, &[16]),
            Some(flex_f32(beta_data, &[16])),
            1e-5,
        );
        fused.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, vec![128, 16]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn test_softmax_empty_last_dim_returns_input() {
        // shape [2, 0]: empty last dim should round-trip unchanged instead
        // of producing NaN via 0/0.
        let t = flex_f32(Vec::<f32>::new(), &[2, 0]);
        let result = crate::ops::activation::softmax(t, 1);
        assert_eq!(result.shape().as_slice(), &[2, 0]);
    }

    #[test]
    fn test_layer_norm_empty_last_dim_returns_input() {
        let t = flex_f32(Vec::<f32>::new(), &[3, 0]);
        let gamma = flex_f32(Vec::<f32>::new(), &[0]);
        let beta = flex_f32(Vec::<f32>::new(), &[0]);
        let result = crate::ops::activation::layer_norm(t, gamma, Some(beta), 1e-5);
        assert_eq!(result.shape().as_slice(), &[3, 0]);
    }

    #[test]
    #[should_panic(expected = "gamma must be a 1-D tensor")]
    fn test_layer_norm_gamma_length_mismatch_panics() {
        let t = flex_f32(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);
        let gamma = flex_f32(vec![1.0, 1.0, 1.0], &[3]);
        let _ = crate::ops::activation::layer_norm(t, gamma, None, 1e-5);
    }

    #[test]
    #[should_panic(expected = "beta must be a 1-D tensor")]
    fn test_layer_norm_beta_length_mismatch_panics() {
        let t = flex_f32(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);
        let gamma = flex_f32(vec![1.0, 1.0, 1.0, 1.0], &[4]);
        let beta = flex_f32(vec![0.0, 0.0, 0.0], &[3]);
        let _ = crate::ops::activation::layer_norm(t, gamma, Some(beta), 1e-5);
    }

    #[test]
    #[should_panic(expected = "gamma must be a 1-D tensor")]
    fn test_layer_norm_gamma_rank_mismatch_panics() {
        // gamma [2, 4] has matching last-dim but rank 2, so the old last-dim
        // check alone would have accepted it and then indexed wrong storage.
        let t = flex_f32(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);
        let gamma = flex_f32(vec![1.0; 8], &[2, 4]);
        let _ = crate::ops::activation::layer_norm(t, gamma, None, 1e-5);
    }

    // Row length 17 leaves exactly one scalar-tail element after every common
    // SIMD width (NEON/SSE f32x4: body=16, tail=1; AVX2 f32x8: body=16, tail=1;
    // AVX-512 f32x16: body=16, tail=1). Row lengths that divide evenly by the
    // SIMD width skip the tail branch entirely, so a bug in the scalar tail
    // kernel would sail past CI without a test like this.
    #[test]
    fn test_softmax_simd_body_plus_scalar_tail() {
        let data: Vec<f32> = (0..34).map(|i| (i as f32 * 0.137) - 2.3).collect();
        let expected = softmax_last_ref(&data, 17);
        let fused = crate::ops::activation::softmax(flex_f32(data, &[2, 17]), 1);
        fused.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, vec![2, 17]),
            Tolerance::absolute(1e-5),
        );
    }

    #[test]
    fn test_layer_norm_simd_body_plus_scalar_tail() {
        let data: Vec<f32> = (0..34).map(|i| (i as f32 * 0.137) - 2.3).collect();
        let gamma_data: Vec<f32> = (0..17).map(|i| 1.0 + i as f32 * 0.05).collect();
        let beta_data: Vec<f32> = (0..17).map(|i| i as f32 * 0.01).collect();
        let expected = layer_norm_last_ref(&data, &gamma_data, Some(&beta_data), 1e-5f32, 17);
        let fused = crate::ops::activation::layer_norm(
            flex_f32(data, &[2, 17]),
            flex_f32(gamma_data, &[17]),
            Some(flex_f32(beta_data, &[17])),
            1e-5,
        );
        fused.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected, vec![2, 17]),
            Tolerance::absolute(1e-5),
        );
    }

    #[test]
    fn test_layer_norm_f64_with_beta_multi_chunk() {
        // 80 rows > ROWS_PER_TASK (64) exercises the rayon multi-chunk f64 path.
        let d_model = 16;
        let n_rows = 80;
        let data: Vec<f64> = (0..n_rows * d_model)
            .map(|i| ((i % 13) as f64) * 0.07 - 0.3)
            .collect();
        let gamma_data: Vec<f64> = vec![0.9; d_model];
        let beta_data: Vec<f64> = vec![0.05; d_model];
        let eps = 1e-5f64;
        let expected = layer_norm_last_ref(&data, &gamma_data, Some(&beta_data), eps, d_model);
        let fused = crate::ops::activation::layer_norm(
            flex_f64(data, &[n_rows, d_model]),
            flex_f64(gamma_data, &[d_model]),
            Some(flex_f64(beta_data, &[d_model])),
            eps,
        );
        fused.into_data().assert_approx_eq::<f64>(
            &TensorData::new(expected, vec![n_rows, d_model]),
            Tolerance::absolute(1e-10),
        );
    }

    #[test]
    fn test_layer_norm_f64_no_beta() {
        let data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 1.5, -0.5];
        let gamma_data: Vec<f64> = vec![1.0; 4];
        let eps = 1e-5f64;
        let expected = layer_norm_last_ref(&data, &gamma_data, None, eps, 4);
        let fused = crate::ops::activation::layer_norm(
            flex_f64(data, &[2, 4]),
            flex_f64(gamma_data, &[4]),
            None,
            eps,
        );
        fused.into_data().assert_approx_eq::<f64>(
            &TensorData::new(expected, vec![2, 4]),
            Tolerance::absolute(1e-10),
        );
    }

    // Shared body for f16/bf16 layer_norm tests. The fused half-precision
    // kernel casts to f32 internally, so the reference is computed in f32
    // and compared back against the half output with an f32 tolerance.
    fn check_layer_norm_half_precision<E>(from_f32: fn(f32) -> E, dtype: DType)
    where
        E: burn_backend::Element + Float,
    {
        let rows_f32: [f32; 12] = [
            1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0, 0.5, -0.5, 1.5, -1.5,
        ];
        let gamma_f32: [f32; 4] = [1.0, 0.5, 1.5, 1.0];
        let beta_f32: [f32; 4] = [0.1, -0.1, 0.0, 0.2];
        let eps = 1e-5f32;

        let expected_f32 = layer_norm_last_ref(&rows_f32, &gamma_f32, Some(&beta_f32), eps, 4);

        let data: Vec<E> = rows_f32.iter().map(|&x| from_f32(x)).collect();
        let gamma_data: Vec<E> = gamma_f32.iter().map(|&x| from_f32(x)).collect();
        let beta_data: Vec<E> = beta_f32.iter().map(|&x| from_f32(x)).collect();
        assert_eq!(E::dtype(), dtype);

        let fused = crate::ops::activation::layer_norm(
            flex_half(data, &[3, 4]),
            flex_half(gamma_data, &[4]),
            Some(flex_half(beta_data, &[4])),
            eps as f64,
        );
        fused.into_data().assert_approx_eq::<f32>(
            &TensorData::new(expected_f32, vec![3, 4]),
            Tolerance::absolute(3e-2),
        );
    }

    #[test]
    fn test_layer_norm_f16_via_f32_cast() {
        check_layer_norm_half_precision::<f16>(f16::from_f32, DType::F16);
    }

    #[test]
    fn test_layer_norm_bf16_via_f32_cast() {
        check_layer_norm_half_precision::<bf16>(bf16::from_f32, DType::BF16);
    }

    #[test]
    #[should_panic(expected = "softmax dim")]
    fn test_softmax_dim_out_of_range_panics() {
        let t = flex_f32(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let _ = crate::ops::activation::softmax(t, 2);
    }

    #[test]
    #[should_panic(expected = "gamma dtype")]
    fn test_layer_norm_gamma_dtype_mismatch_panics() {
        // Input f32, gamma f64: layer_norm rejects the mismatch up front
        // rather than panicking later inside the storage-typed access.
        let t = flex_f32(vec![1.0, 2.0, 3.0, 4.0], &[1, 4]);
        let gamma = flex_f64(vec![1.0; 4], &[4]);
        let _ = crate::ops::activation::layer_norm(t, gamma, None, 1e-5);
    }

    // ========================================================================
    // Softmax collapse & fused log_softmax tests
    // ========================================================================

    #[test]
    fn test_log_softmax_high_confidence_f32() {
        let out = crate::ops::activation::log_softmax(flex_f32(vec![9.0, -9.0, -9.0], &[1, 3]), 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected0 = -(2.0 * (-18.0f64).exp()).ln_1p() as f32;
        assert!((out[0] - expected0).abs() < 1e-11, "got {out:?}");
        assert!((out[1] - (-18.0)).abs() < 1e-5);
        assert!((out[2] - (-18.0)).abs() < 1e-5);
    }

    #[test]
    fn test_log_softmax_high_confidence_f64_f16_bf16() {
        // f64 past its ~36.7 cliff (margin 40)
        let out_f64 =
            crate::ops::activation::log_softmax(flex_f64(vec![20.0, -20.0, -20.0], &[1, 3]), 1)
                .into_data()
                .try_to_vec::<f64>()
                .unwrap();
        let exp_f64 = -(2.0 * (-40.0f64).exp()).ln_1p();
        assert!((out_f64[0] - exp_f64).abs() < 1e-24, "got {out_f64:?}");

        // bf16 past its ~5.5 cliff (margin 8)
        let bf16_in: Vec<bf16> = [4.0f32, -4.0, -4.0]
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let out_bf16 = crate::ops::activation::log_softmax(flex_half(bf16_in, &[1, 3]), 1)
            .into_data()
            .try_to_vec::<bf16>()
            .unwrap();
        let exp_half = -(2.0 * (-8.0f64).exp()).ln_1p() as f32;
        assert!(
            (out_bf16[0].to_f32() - exp_half).abs() < 1e-5,
            "got {out_bf16:?}"
        );

        // f16 past its ~7.6 cliff (margin 8)
        let f16_in: Vec<f16> = [4.0f32, -4.0, -4.0]
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let out_f16 = crate::ops::activation::log_softmax(flex_half(f16_in, &[1, 3]), 1)
            .into_data()
            .try_to_vec::<f16>()
            .unwrap();
        assert!(
            (out_f16[0].to_f32() - exp_half).abs() < 1e-5,
            "got {out_f16:?}"
        );
    }

    #[test]
    fn test_log_softmax_simd_tail_and_rayon() {
        // 100 rows x 19 cols exercises SIMD body + scalar tail + multi-chunk rayon.
        let rows = 100;
        let cols = 19;
        let mut data = vec![-9.0f32; rows * cols];
        for r in 0..rows {
            data[r * cols + (r % cols)] = 9.0;
        }
        let out = crate::ops::activation::log_softmax(flex_f32(data, &[rows, cols]), 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_max = -(((cols - 1) as f64) * (-18.0f64).exp()).ln_1p() as f32;
        for r in 0..rows {
            let max_col = r % cols;
            let got = out[r * cols + max_col];
            assert!(
                (got - expected_max).abs() < 1e-10,
                "row {r} col {max_col}: got {got:e}, expected {expected_max:e}"
            );
        }
    }

    #[test]
    fn test_softmax_accumulated_small_probabilities_f32() {
        // 100_000 copies of -9.0 alongside a single 9.0 at index 0.
        // Adding exp(-18) ≈ 1.523e-8 into a running sum starting at 1.0 would
        // absorb every tail entry and yield softmax[0] == 1.0 instead of ~0.99848.
        let n_others = 100_000usize;
        let mut data = vec![-9.0f32; n_others + 1];
        data[0] = 9.0;
        let out = crate::ops::activation::softmax(flex_f32(data, &[1, n_others + 1]), 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let exact_p0 = (1.0f64 / (1.0 + (n_others as f64) * (-18.0f64).exp())) as f32;
        assert!(
            (out[0] - exact_p0).abs() < 1e-5,
            "softmax[0] absorbed tail mass: got {}, expected {}",
            out[0],
            exact_p0
        );
    }

    #[test]
    fn test_softmax_bf16_wide_uniform_normalization() {
        // 32,768 zero logits in bf16: 1 / 32768 = 2^-15 is exact in bf16, so
        // probabilities must sum to exactly 1.0 (unlike exp(bf16(log_softmax))).
        let n = 32_768usize;
        let data = vec![bf16::from_f32(0.0); n];
        let out = crate::ops::activation::softmax(flex_half(data, &[1, n]), 1)
            .into_data()
            .try_to_vec::<bf16>()
            .unwrap();
        let sum: f32 = out.iter().map(|v| v.to_f32()).sum();
        assert_eq!(sum, 1.0f32, "bf16 uniform softmax sum drifted: {sum}");
    }

    #[test]
    fn test_log_softmax_ties_masked_and_edge_cases() {
        // Tied maxima: exclude exactly one argmax.
        let tied = crate::ops::activation::log_softmax(flex_f32(vec![9.0, 9.0, -9.0], &[1, 3]), 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_tied = -(2.0 + (-18.0f64).exp()).ln() as f32;
        assert!((tied[0] - expected_tied).abs() < 1e-6);
        assert!((tied[1] - expected_tied).abs() < 1e-6);

        // All non-max masked to -inf.
        let masked = crate::ops::activation::log_softmax(
            flex_f32(vec![5.0, f32::NEG_INFINITY, f32::NEG_INFINITY], &[1, 3]),
            1,
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        assert_eq!(masked[0], 0.0);
        assert!(masked[1].is_infinite() && masked[1].is_sign_negative());
        assert!(masked[2].is_infinite() && masked[2].is_sign_negative());

        // All -inf produces NaN.
        let all_neg_inf =
            crate::ops::activation::log_softmax(flex_f32(vec![f32::NEG_INFINITY; 3], &[1, 3]), 1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
        assert!(all_neg_inf.iter().all(|v| v.is_nan()));

        // NaN propagates across the row.
        let with_nan =
            crate::ops::activation::log_softmax(flex_f32(vec![f32::NAN, 1.0, 2.0], &[1, 3]), 1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
        assert!(with_nan.iter().all(|v| v.is_nan()));

        // Single-element axis: finite -> 0.0, NaN -> NaN.
        let single = crate::ops::activation::log_softmax(flex_f32(vec![5.0, f32::NAN], &[2, 1]), 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(single[0], 0.0);
        assert!(single[1].is_nan());

        // Empty last dim round-trips unchanged.
        let empty = crate::ops::activation::log_softmax(flex_f32(Vec::new(), &[2, 0]), 1);
        assert_eq!(empty.shape().as_slice(), &[2, 0]);
    }

    #[test]
    fn test_softmax_and_log_softmax_simd_width_nan_propagation() {
        // Length 17 exercises full SIMD lanes (4/8/16) plus scalar tail.
        // Place NaN at index 0 (first lane), index 5 (mid SIMD body), and index 16 (tail).
        for nan_idx in [0usize, 5, 16] {
            let mut data: Vec<f32> = (0..17).map(|i| i as f32 * 0.25).collect();
            data[nan_idx] = f32::NAN;

            let sm = crate::ops::activation::softmax(flex_f32(data.clone(), &[1, 17]), 1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                sm.iter().all(|v| v.is_nan()),
                "softmax failed to propagate NaN at idx {nan_idx}: {sm:?}"
            );

            let lsm = crate::ops::activation::log_softmax(flex_f32(data, &[1, 17]), 1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                lsm.iter().all(|v| v.is_nan()),
                "log_softmax failed to propagate NaN at idx {nan_idx}: {lsm:?}"
            );
        }
    }

    #[test]
    fn test_softmax_and_log_softmax_pos_inf_returns_nan() {
        // +inf in any position makes (+inf - +inf) = NaN, so the whole row must be NaN
        // across short rows, SIMD-width rows, and all supported dtypes.
        for row in [
            vec![f32::INFINITY],
            vec![f32::INFINITY, 1.0],
            vec![1.0, f32::INFINITY],
            vec![f32::INFINITY, f32::INFINITY],
            vec![f32::NEG_INFINITY, f32::NEG_INFINITY],
        ] {
            let cols = row.len();
            let sm = crate::ops::activation::softmax(flex_f32(row.clone(), &[1, cols]), 1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                sm.iter().all(|v| v.is_nan()),
                "f32 softmax {row:?} -> {sm:?}"
            );

            let lsm = crate::ops::activation::log_softmax(flex_f32(row.clone(), &[1, cols]), 1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                lsm.iter().all(|v| v.is_nan()),
                "f32 log_softmax {row:?} -> {lsm:?}"
            );
        }

        // SIMD-width (17) +inf in first lane, mid body, and tail.
        for inf_idx in [0usize, 5, 16] {
            let mut data: Vec<f32> = (0..17).map(|i| i as f32 * 0.25).collect();
            data[inf_idx] = f32::INFINITY;
            let sm = crate::ops::activation::softmax(flex_f32(data.clone(), &[1, 17]), 1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                sm.iter().all(|v| v.is_nan()),
                "simd softmax idx {inf_idx}: {sm:?}"
            );
            let lsm = crate::ops::activation::log_softmax(flex_f32(data, &[1, 17]), 1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                lsm.iter().all(|v| v.is_nan()),
                "simd log_softmax idx {inf_idx}: {lsm:?}"
            );
        }

        // f64, f16, bf16 with [+inf, 1.0]
        let sm_f64 =
            crate::ops::activation::softmax(flex_f64(vec![f64::INFINITY, 1.0], &[1, 2]), 1)
                .into_data()
                .try_to_vec::<f64>()
                .unwrap();
        assert!(sm_f64.iter().all(|v| v.is_nan()));
        let lsm_f64 =
            crate::ops::activation::log_softmax(flex_f64(vec![f64::INFINITY, 1.0], &[1, 2]), 1)
                .into_data()
                .try_to_vec::<f64>()
                .unwrap();
        assert!(lsm_f64.iter().all(|v| v.is_nan()));

        let f16_row = vec![f16::from_f32(f32::INFINITY), f16::from_f32(1.0)];
        let sm_f16 = crate::ops::activation::softmax(flex_half(f16_row.clone(), &[1, 2]), 1)
            .into_data()
            .try_to_vec::<f16>()
            .unwrap();
        assert!(sm_f16.iter().all(|v| v.is_nan()));
        let lsm_f16 = crate::ops::activation::log_softmax(flex_half(f16_row, &[1, 2]), 1)
            .into_data()
            .try_to_vec::<f16>()
            .unwrap();
        assert!(lsm_f16.iter().all(|v| v.is_nan()));

        let bf16_row = vec![bf16::from_f32(f32::INFINITY), bf16::from_f32(1.0)];
        let sm_bf16 = crate::ops::activation::softmax(flex_half(bf16_row.clone(), &[1, 2]), 1)
            .into_data()
            .try_to_vec::<bf16>()
            .unwrap();
        assert!(sm_bf16.iter().all(|v| v.is_nan()));
        let lsm_bf16 = crate::ops::activation::log_softmax(flex_half(bf16_row, &[1, 2]), 1)
            .into_data()
            .try_to_vec::<bf16>()
            .unwrap();
        assert!(lsm_bf16.iter().all(|v| v.is_nan()));

        // Large finite values must still succeed without collapsing to NaN.
        let big_sm = crate::ops::activation::softmax(flex_f32(vec![1e38, 1e38], &[1, 2]), 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!((big_sm[0] - 0.5).abs() < 1e-6 && (big_sm[1] - 0.5).abs() < 1e-6);
    }
}
