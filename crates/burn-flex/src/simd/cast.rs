//! SIMD-accelerated floating-point slice casts (`f32 <-> f16`, `f32 <-> bf16`,
//! `f16 <-> bf16`, and `f32 <-> f64`).
//!
//! Dispatches to the widest supported x86_64 instruction set at runtime when `std`
//! is enabled (AVX-512F+BW -> AVX2+F16C / AVX2 -> scalar), with compile-time feature
//! selection under `no_std` and Rayon chunking for large memory-bound tensors.
//!
//! All conversions preserve IEEE-754 round-to-nearest-even and NaN/Inf/subnormal
//! semantics matching `half::f16` and `half::bf16`.

use alloc::vec::Vec;
use burn_std::{bf16, f16};
use core::mem::MaybeUninit;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Element threshold above which Rayon parallelism amortizes thread-pool overhead
/// and parallelizes memory bandwidth + page faults on newly allocated buffers.
#[cfg(feature = "rayon")]
const PARALLEL_THRESHOLD: usize = 4 * 1024 * 1024;

#[cfg(feature = "rayon")]
const PARALLEL_CHUNK: usize = 64 * 1024;

/// Allocate an uninitialized `Vec<T>` of length `len`, fill it via `fill`, and
/// return the initialized `Vec<T>`.
#[inline]
fn alloc_and_fill<S: Sync, T: Send>(
    src: &[S],
    seq_fill: fn(&[S], &mut [MaybeUninit<T>]),
) -> Vec<T> {
    let len = src.len();
    let mut out: Vec<T> = Vec::with_capacity(len);
    let dst = &mut out.spare_capacity_mut()[..len];

    #[cfg(feature = "rayon")]
    if len >= PARALLEL_THRESHOLD {
        src.par_chunks(PARALLEL_CHUNK)
            .zip(dst.par_chunks_mut(PARALLEL_CHUNK))
            .for_each(|(s, d)| seq_fill(s, d));
        // SAFETY: `seq_fill` initializes every element of each disjoint chunk.
        unsafe { out.set_len(len) };
        return out;
    }

    seq_fill(src, dst);
    // SAFETY: `seq_fill` initializes all `len` elements.
    unsafe { out.set_len(len) };
    out
}

pub fn f32_to_f16(src: &[f32]) -> Vec<f16> {
    alloc_and_fill(src, f32_to_f16_into)
}

pub fn f16_to_f32(src: &[f16]) -> Vec<f32> {
    alloc_and_fill(src, f16_to_f32_into)
}

pub fn f32_to_bf16(src: &[f32]) -> Vec<bf16> {
    alloc_and_fill(src, f32_to_bf16_into)
}

pub fn bf16_to_f32(src: &[bf16]) -> Vec<f32> {
    alloc_and_fill(src, bf16_to_f32_into)
}

pub fn f16_to_bf16(src: &[f16]) -> Vec<bf16> {
    alloc_and_fill(src, f16_to_bf16_into)
}

pub fn bf16_to_f16(src: &[bf16]) -> Vec<f16> {
    alloc_and_fill(src, bf16_to_f16_into)
}

pub fn f32_to_f64(src: &[f32]) -> Vec<f64> {
    alloc_and_fill(src, f32_to_f64_into)
}

pub fn f64_to_f32(src: &[f64]) -> Vec<f32> {
    alloc_and_fill(src, f64_to_f32_into)
}

#[inline]
fn f32_to_f16_scalar(src: &[f32], dst: &mut [MaybeUninit<f16>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(f16::from_f32(s));
    }
}

#[inline]
fn f16_to_f32_scalar(src: &[f16], dst: &mut [MaybeUninit<f32>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(s.to_f32());
    }
}

#[inline]
fn f32_to_bf16_scalar(src: &[f32], dst: &mut [MaybeUninit<bf16>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(bf16::from_f32(s));
    }
}

#[inline]
fn bf16_to_f32_scalar(src: &[bf16], dst: &mut [MaybeUninit<f32>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(s.to_f32());
    }
}

#[inline]
fn f16_to_bf16_scalar(src: &[f16], dst: &mut [MaybeUninit<bf16>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(bf16::from_f32(s.to_f32()));
    }
}

#[inline]
fn bf16_to_f16_scalar(src: &[bf16], dst: &mut [MaybeUninit<f16>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(f16::from_f32(s.to_f32()));
    }
}

#[inline]
fn f32_to_f64_scalar(src: &[f32], dst: &mut [MaybeUninit<f64>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(s as f64);
    }
}

#[inline]
fn f64_to_f32_scalar(src: &[f64], dst: &mut [MaybeUninit<f32>]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        d.write(s as f32);
    }
}

fn f32_to_f16_into(src: &[f32], dst: &mut [MaybeUninit<f16>]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: `avx512f` detected at runtime.
                unsafe { x86::f32_to_f16_avx512(src, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("f16c")
                && std::arch::is_x86_feature_detected!("avx")
            {
                // SAFETY: `f16c` and `avx` detected at runtime.
                unsafe { x86::f32_to_f16_f16c(src, dst) };
                return;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(target_feature = "avx512f")]
            {
                unsafe { x86::f32_to_f16_avx512(src, dst) };
                return;
            }
            #[cfg(all(
                not(target_feature = "avx512f"),
                target_feature = "f16c",
                target_feature = "avx"
            ))]
            {
                unsafe { x86::f32_to_f16_f16c(src, dst) };
                return;
            }
        }
    }
    f32_to_f16_scalar(src, dst);
}

fn f16_to_f32_into(src: &[f16], dst: &mut [MaybeUninit<f32>]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: `avx512f` detected at runtime.
                unsafe { x86::f16_to_f32_avx512(src, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("f16c")
                && std::arch::is_x86_feature_detected!("avx")
            {
                // SAFETY: `f16c` and `avx` detected at runtime.
                unsafe { x86::f16_to_f32_f16c(src, dst) };
                return;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(target_feature = "avx512f")]
            {
                unsafe { x86::f16_to_f32_avx512(src, dst) };
                return;
            }
            #[cfg(all(
                not(target_feature = "avx512f"),
                target_feature = "f16c",
                target_feature = "avx"
            ))]
            {
                unsafe { x86::f16_to_f32_f16c(src, dst) };
                return;
            }
        }
    }
    f16_to_f32_scalar(src, dst);
}

fn f32_to_bf16_into(src: &[f32], dst: &mut [MaybeUninit<bf16>]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                // SAFETY: `avx512f` and `avx512bw` detected at runtime.
                unsafe { x86::f32_to_bf16_avx512(src, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` detected at runtime.
                unsafe { x86::f32_to_bf16_avx2(src, dst) };
                return;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
            {
                unsafe { x86::f32_to_bf16_avx512(src, dst) };
                return;
            }
            #[cfg(all(
                not(all(target_feature = "avx512f", target_feature = "avx512bw")),
                target_feature = "avx2"
            ))]
            {
                unsafe { x86::f32_to_bf16_avx2(src, dst) };
                return;
            }
        }
    }
    f32_to_bf16_scalar(src, dst);
}

fn bf16_to_f32_into(src: &[bf16], dst: &mut [MaybeUninit<f32>]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: `avx512f` detected at runtime.
                unsafe { x86::bf16_to_f32_avx512(src, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` detected at runtime.
                unsafe { x86::bf16_to_f32_avx2(src, dst) };
                return;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(target_feature = "avx512f")]
            {
                unsafe { x86::bf16_to_f32_avx512(src, dst) };
                return;
            }
            #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
            {
                unsafe { x86::bf16_to_f32_avx2(src, dst) };
                return;
            }
        }
    }
    bf16_to_f32_scalar(src, dst);
}

fn f16_to_bf16_into(src: &[f16], dst: &mut [MaybeUninit<bf16>]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                // SAFETY: `avx512f` and `avx512bw` detected at runtime.
                unsafe { x86::f16_to_bf16_avx512(src, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                // SAFETY: `avx2` and `f16c` detected at runtime.
                unsafe { x86::f16_to_bf16_avx2_f16c(src, dst) };
                return;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
            {
                unsafe { x86::f16_to_bf16_avx512(src, dst) };
                return;
            }
            #[cfg(all(
                not(all(target_feature = "avx512f", target_feature = "avx512bw")),
                target_feature = "avx2",
                target_feature = "f16c"
            ))]
            {
                unsafe { x86::f16_to_bf16_avx2_f16c(src, dst) };
                return;
            }
        }
    }
    f16_to_bf16_scalar(src, dst);
}

fn bf16_to_f16_into(src: &[bf16], dst: &mut [MaybeUninit<f16>]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: `avx512f` detected at runtime.
                unsafe { x86::bf16_to_f16_avx512(src, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                // SAFETY: `avx2` and `f16c` detected at runtime.
                unsafe { x86::bf16_to_f16_avx2_f16c(src, dst) };
                return;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(target_feature = "avx512f")]
            {
                unsafe { x86::bf16_to_f16_avx512(src, dst) };
                return;
            }
            #[cfg(all(
                not(target_feature = "avx512f"),
                target_feature = "avx2",
                target_feature = "f16c"
            ))]
            {
                unsafe { x86::bf16_to_f16_avx2_f16c(src, dst) };
                return;
            }
        }
    }
    bf16_to_f16_scalar(src, dst);
}

fn f32_to_f64_into(src: &[f32], dst: &mut [MaybeUninit<f64>]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: `avx512f` detected at runtime.
                unsafe { x86::f32_to_f64_avx512(src, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx") {
                // SAFETY: `avx` detected at runtime.
                unsafe { x86::f32_to_f64_avx(src, dst) };
                return;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(target_feature = "avx512f")]
            {
                unsafe { x86::f32_to_f64_avx512(src, dst) };
                return;
            }
            #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx"))]
            {
                unsafe { x86::f32_to_f64_avx(src, dst) };
                return;
            }
        }
    }
    f32_to_f64_scalar(src, dst);
}

fn f64_to_f32_into(src: &[f64], dst: &mut [MaybeUninit<f32>]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: `avx512f` detected at runtime.
                unsafe { x86::f64_to_f32_avx512(src, dst) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx") {
                // SAFETY: `avx` detected at runtime.
                unsafe { x86::f64_to_f32_avx(src, dst) };
                return;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(target_feature = "avx512f")]
            {
                unsafe { x86::f64_to_f32_avx512(src, dst) };
                return;
            }
            #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx"))]
            {
                unsafe { x86::f64_to_f32_avx(src, dst) };
                return;
            }
        }
    }
    f64_to_f32_scalar(src, dst);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use burn_std::{bf16, f16};
    use core::arch::x86_64::*;
    use core::mem::MaybeUninit;

    use super::{
        bf16_to_f16_scalar, bf16_to_f32_scalar, f16_to_bf16_scalar, f16_to_f32_scalar,
        f32_to_bf16_scalar, f32_to_f16_scalar, f32_to_f64_scalar, f64_to_f32_scalar,
    };

    /// Bit-exact `16 x f32 -> 16 x bf16` (round-to-nearest-even, quietens NaNs).
    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    #[inline]
    unsafe fn f32x16_to_bf16_bits(
        u: __m512i,
        ones: __m512i,
        bias_7fff: __m512i,
        abs_mask: __m512i,
        exp_mask: __m512i,
        qnan_bit: __m512i,
    ) -> __m256i {
        let shifted = _mm512_srli_epi32(u, 16);
        let lsb = _mm512_and_si512(shifted, ones);
        let bias = _mm512_add_epi32(bias_7fff, lsb);
        let rounded = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
        let is_nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, abs_mask), exp_mask);
        let qnan = _mm512_or_si512(shifted, qnan_bit);
        let res32 = _mm512_mask_mov_epi32(rounded, is_nan, qnan);
        _mm512_cvtepi32_epi16(res32)
    }

    /// Bit-exact `8 x f32 -> 8 x u32` (low 16 bits hold bf16, round-to-nearest-even, quietens NaNs).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn f32x8_to_bf16_u32(
        u: __m256i,
        ones: __m256i,
        bias_7fff: __m256i,
        abs_mask: __m256i,
        exp_mask: __m256i,
        qnan_bit: __m256i,
    ) -> __m256i {
        let shifted = _mm256_srli_epi32(u, 16);
        let lsb = _mm256_and_si256(shifted, ones);
        let bias = _mm256_add_epi32(bias_7fff, lsb);
        let rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
        // `abs(u)` is non-negative (`<= 0x7FFF_FFFF`), so signed `cmpgt_epi32` is exact.
        let is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, abs_mask), exp_mask);
        let qnan = _mm256_or_si256(shifted, qnan_bit);
        _mm256_blendv_epi8(rounded, qnan, is_nan)
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f32_to_f16_avx512(src: &[f32], dst: &mut [MaybeUninit<f16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut u16;
        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let v0 = _mm512_loadu_ps(sp.add(i));
                let v1 = _mm512_loadu_ps(sp.add(i + 16));
                let h0 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v0);
                let h1 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v1);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, h0);
                _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, h1);
            }
            i += 32;
        }
        while i + 16 <= len {
            unsafe {
                let v = _mm512_loadu_ps(sp.add(i));
                let h = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, h);
            }
            i += 16;
        }
        if i < len {
            f32_to_f16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx", enable = "f16c")]
    pub(super) unsafe fn f32_to_f16_f16c(src: &[f32], dst: &mut [MaybeUninit<f16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut u16;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let v0 = _mm256_loadu_ps(sp.add(i));
                let v1 = _mm256_loadu_ps(sp.add(i + 8));
                let h0 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v0);
                let h1 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v1);
                _mm_storeu_si128(dp.add(i) as *mut __m128i, h0);
                _mm_storeu_si128(dp.add(i + 8) as *mut __m128i, h1);
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                let v = _mm256_loadu_ps(sp.add(i));
                let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                _mm_storeu_si128(dp.add(i) as *mut __m128i, h);
            }
            i += 8;
        }
        if i < len {
            f32_to_f16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f16_to_f32_avx512(src: &[f16], dst: &mut [MaybeUninit<f32>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut f32;
        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let h0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let h1 = _mm256_loadu_si256(sp.add(i + 16) as *const __m256i);
                _mm512_storeu_ps(dp.add(i), _mm512_cvtph_ps(h0));
                _mm512_storeu_ps(dp.add(i + 16), _mm512_cvtph_ps(h1));
            }
            i += 32;
        }
        while i + 16 <= len {
            unsafe {
                let h = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                _mm512_storeu_ps(dp.add(i), _mm512_cvtph_ps(h));
            }
            i += 16;
        }
        if i < len {
            f16_to_f32_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx", enable = "f16c")]
    pub(super) unsafe fn f16_to_f32_f16c(src: &[f16], dst: &mut [MaybeUninit<f32>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut f32;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let h0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let h1 = _mm_loadu_si128(sp.add(i + 8) as *const __m128i);
                _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(h0));
                _mm256_storeu_ps(dp.add(i + 8), _mm256_cvtph_ps(h1));
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                let h = _mm_loadu_si128(sp.add(i) as *const __m128i);
                _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(h));
            }
            i += 8;
        }
        if i < len {
            f16_to_f32_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    pub(super) unsafe fn f32_to_bf16_avx512(src: &[f32], dst: &mut [MaybeUninit<bf16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const i32;
        let dp = dst.as_mut_ptr() as *mut u16;
        let ones = _mm512_set1_epi32(1);
        let bias_7fff = _mm512_set1_epi32(0x7FFF);
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
        let exp_mask = _mm512_set1_epi32(0x7F80_0000);
        let qnan_bit = _mm512_set1_epi32(0x0040);
        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let u0 = _mm512_loadu_si512(sp.add(i) as *const __m512i);
                let u1 = _mm512_loadu_si512(sp.add(i + 16) as *const __m512i);
                let b0 = f32x16_to_bf16_bits(u0, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                let b1 = f32x16_to_bf16_bits(u1, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, b0);
                _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, b1);
            }
            i += 32;
        }
        while i + 16 <= len {
            unsafe {
                let u = _mm512_loadu_si512(sp.add(i) as *const __m512i);
                let b = f32x16_to_bf16_bits(u, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, b);
            }
            i += 16;
        }
        if i < len {
            f32_to_bf16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn f32_to_bf16_avx2(src: &[f32], dst: &mut [MaybeUninit<bf16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const i32;
        let dp = dst.as_mut_ptr() as *mut u16;
        let ones = _mm256_set1_epi32(1);
        let bias_7fff = _mm256_set1_epi32(0x7FFF);
        let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
        let exp_mask = _mm256_set1_epi32(0x7F80_0000);
        let qnan_bit = _mm256_set1_epi32(0x0040);
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let u0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let u1 = _mm256_loadu_si256(sp.add(i + 8) as *const __m256i);
                let r0 = f32x8_to_bf16_u32(u0, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                let r1 = f32x8_to_bf16_u32(u1, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(r0, r1));
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, packed);
            }
            i += 16;
        }
        if i < len {
            f32_to_bf16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn bf16_to_f32_avx512(src: &[bf16], dst: &mut [MaybeUninit<f32>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut i32;
        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let b0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let b1 = _mm256_loadu_si256(sp.add(i + 16) as *const __m256i);
                let f0 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16);
                let f1 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16);
                _mm512_storeu_si512(dp.add(i) as *mut __m512i, f0);
                _mm512_storeu_si512(dp.add(i + 16) as *mut __m512i, f1);
            }
            i += 32;
        }
        while i + 16 <= len {
            unsafe {
                let b = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let f = _mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16);
                _mm512_storeu_si512(dp.add(i) as *mut __m512i, f);
            }
            i += 16;
        }
        if i < len {
            bf16_to_f32_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn bf16_to_f32_avx2(src: &[bf16], dst: &mut [MaybeUninit<f32>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut i32;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let b0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let b1 = _mm_loadu_si128(sp.add(i + 8) as *const __m128i);
                let f0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16);
                let f1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, f0);
                _mm256_storeu_si256(dp.add(i + 8) as *mut __m256i, f1);
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                let b = _mm_loadu_si128(sp.add(i) as *const __m128i);
                let f = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, f);
            }
            i += 8;
        }
        if i < len {
            bf16_to_f32_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    /// Fused `f16 -> bf16` in AVX-512 registers without an intermediate `f32` buffer.
    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    pub(super) unsafe fn f16_to_bf16_avx512(src: &[f16], dst: &mut [MaybeUninit<bf16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut u16;
        let ones = _mm512_set1_epi32(1);
        let bias_7fff = _mm512_set1_epi32(0x7FFF);
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
        let exp_mask = _mm512_set1_epi32(0x7F80_0000);
        let qnan_bit = _mm512_set1_epi32(0x0040);
        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let f0 = _mm512_castps_si512(_mm512_cvtph_ps(_mm256_loadu_si256(
                    sp.add(i) as *const __m256i
                )));
                let f1 = _mm512_castps_si512(_mm512_cvtph_ps(_mm256_loadu_si256(
                    sp.add(i + 16) as *const __m256i
                )));
                let b0 = f32x16_to_bf16_bits(f0, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                let b1 = f32x16_to_bf16_bits(f1, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, b0);
                _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, b1);
            }
            i += 32;
        }
        while i + 16 <= len {
            unsafe {
                let f = _mm512_castps_si512(_mm512_cvtph_ps(_mm256_loadu_si256(
                    sp.add(i) as *const __m256i
                )));
                let b = f32x16_to_bf16_bits(f, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, b);
            }
            i += 16;
        }
        if i < len {
            f16_to_bf16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx2", enable = "f16c")]
    pub(super) unsafe fn f16_to_bf16_avx2_f16c(src: &[f16], dst: &mut [MaybeUninit<bf16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut u16;
        let ones = _mm256_set1_epi32(1);
        let bias_7fff = _mm256_set1_epi32(0x7FFF);
        let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
        let exp_mask = _mm256_set1_epi32(0x7F80_0000);
        let qnan_bit = _mm256_set1_epi32(0x0040);
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let f0 = _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(
                    sp.add(i) as *const __m128i
                )));
                let f1 = _mm256_castps_si256(_mm256_cvtph_ps(_mm_loadu_si128(
                    sp.add(i + 8) as *const __m128i
                )));
                let r0 = f32x8_to_bf16_u32(f0, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                let r1 = f32x8_to_bf16_u32(f1, ones, bias_7fff, abs_mask, exp_mask, qnan_bit);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(r0, r1));
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, packed);
            }
            i += 16;
        }
        if i < len {
            f16_to_bf16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    /// Fused `bf16 -> f16` in AVX-512 registers without an intermediate `f32` buffer.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn bf16_to_f16_avx512(src: &[bf16], dst: &mut [MaybeUninit<f16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut u16;
        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let f0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(sp.add(i) as *const __m256i)),
                    16,
                ));
                let f1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(sp.add(i + 16) as *const __m256i)),
                    16,
                ));
                let h0 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(f0);
                let h1 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(f1);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, h0);
                _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, h1);
            }
            i += 32;
        }
        while i + 16 <= len {
            unsafe {
                let f = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(sp.add(i) as *const __m256i)),
                    16,
                ));
                let h = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(f);
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, h);
            }
            i += 16;
        }
        if i < len {
            bf16_to_f16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx2", enable = "f16c")]
    pub(super) unsafe fn bf16_to_f16_avx2_f16c(src: &[bf16], dst: &mut [MaybeUninit<f16>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr() as *const u16;
        let dp = dst.as_mut_ptr() as *mut u16;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i) as *const __m128i)),
                    16,
                ));
                let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i + 8) as *const __m128i)),
                    16,
                ));
                let h0 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(f0);
                let h1 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(f1);
                _mm_storeu_si128(dp.add(i) as *mut __m128i, h0);
                _mm_storeu_si128(dp.add(i + 8) as *mut __m128i, h1);
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                let f = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i) as *const __m128i)),
                    16,
                ));
                let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(f);
                _mm_storeu_si128(dp.add(i) as *mut __m128i, h);
            }
            i += 8;
        }
        if i < len {
            bf16_to_f16_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f32_to_f64_avx512(src: &[f32], dst: &mut [MaybeUninit<f64>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut f64;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let d0 = _mm512_cvtps_pd(_mm256_loadu_ps(sp.add(i)));
                let d1 = _mm512_cvtps_pd(_mm256_loadu_ps(sp.add(i + 8)));
                _mm512_storeu_pd(dp.add(i), d0);
                _mm512_storeu_pd(dp.add(i + 8), d1);
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                _mm512_storeu_pd(dp.add(i), _mm512_cvtps_pd(_mm256_loadu_ps(sp.add(i))));
            }
            i += 8;
        }
        if i < len {
            f32_to_f64_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn f32_to_f64_avx(src: &[f32], dst: &mut [MaybeUninit<f64>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut f64;
        let mut i = 0usize;
        while i + 8 <= len {
            unsafe {
                let d0 = _mm256_cvtps_pd(_mm_loadu_ps(sp.add(i)));
                let d1 = _mm256_cvtps_pd(_mm_loadu_ps(sp.add(i + 4)));
                _mm256_storeu_pd(dp.add(i), d0);
                _mm256_storeu_pd(dp.add(i + 4), d1);
            }
            i += 8;
        }
        while i + 4 <= len {
            unsafe {
                _mm256_storeu_pd(dp.add(i), _mm256_cvtps_pd(_mm_loadu_ps(sp.add(i))));
            }
            i += 4;
        }
        if i < len {
            f32_to_f64_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f64_to_f32_avx512(src: &[f64], dst: &mut [MaybeUninit<f32>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut f32;
        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let f0 = _mm512_cvtpd_ps(_mm512_loadu_pd(sp.add(i)));
                let f1 = _mm512_cvtpd_ps(_mm512_loadu_pd(sp.add(i + 8)));
                _mm256_storeu_ps(dp.add(i), f0);
                _mm256_storeu_ps(dp.add(i + 8), f1);
            }
            i += 16;
        }
        while i + 8 <= len {
            unsafe {
                _mm256_storeu_ps(dp.add(i), _mm512_cvtpd_ps(_mm512_loadu_pd(sp.add(i))));
            }
            i += 8;
        }
        if i < len {
            f64_to_f32_scalar(&src[i..len], &mut dst[i..len]);
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn f64_to_f32_avx(src: &[f64], dst: &mut [MaybeUninit<f32>]) {
        let len = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr() as *mut f32;
        let mut i = 0usize;
        while i + 8 <= len {
            unsafe {
                let f0 = _mm256_cvtpd_ps(_mm256_loadu_pd(sp.add(i)));
                let f1 = _mm256_cvtpd_ps(_mm256_loadu_pd(sp.add(i + 4)));
                _mm_storeu_ps(dp.add(i), f0);
                _mm_storeu_ps(dp.add(i + 4), f1);
            }
            i += 8;
        }
        while i + 4 <= len {
            unsafe {
                _mm_storeu_ps(dp.add(i), _mm256_cvtpd_ps(_mm256_loadu_pd(sp.add(i))));
            }
            i += 4;
        }
        if i < len {
            f64_to_f32_scalar(&src[i..len], &mut dst[i..len]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f32_eq_or_both_nan(got: f32, want: f32, ctx: &str) {
        if want.is_nan() {
            assert!(
                got.is_nan(),
                "{ctx}: expected NaN, got {got} ({:#x})",
                got.to_bits()
            );
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{ctx}: got {got} ({:#x}) != want {want} ({:#x})",
                got.to_bits(),
                want.to_bits()
            );
        }
    }

    fn assert_f16_eq_or_both_nan(got: f16, want: f16, ctx: &str) {
        if want.is_nan() {
            assert!(
                got.is_nan(),
                "{ctx}: expected NaN, got {got:?} ({:#x})",
                got.to_bits()
            );
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{ctx}: got {:#x} != want {:#x}",
                got.to_bits(),
                want.to_bits()
            );
        }
    }

    fn assert_bf16_eq_or_both_nan(got: bf16, want: bf16, ctx: &str) {
        if want.is_nan() {
            assert!(
                got.is_nan(),
                "{ctx}: expected NaN, got {got:?} ({:#x})",
                got.to_bits()
            );
        } else {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{ctx}: got {:#x} != want {:#x}",
                got.to_bits(),
                want.to_bits()
            );
        }
    }

    #[test]
    fn exhaustive_all_65536_f16_and_bf16_patterns() {
        let all_f16: Vec<f16> = (0u16..=u16::MAX).map(f16::from_bits).collect();
        let all_bf16: Vec<bf16> = (0u16..=u16::MAX).map(bf16::from_bits).collect();

        // f16 -> f32 and f16 -> bf16 across all 65,536 bit patterns (plus odd tail slice)
        for offset in [0usize, 1, 7] {
            let src_f16 = &all_f16[offset..];
            let got_f32 = f16_to_f32(src_f16);
            for (i, (&g, &s)) in got_f32.iter().zip(src_f16.iter()).enumerate() {
                assert_f32_eq_or_both_nan(g, s.to_f32(), &format!("f16->f32 off={offset} i={i}"));
            }

            let got_bf16 = f16_to_bf16(src_f16);
            for (i, (&g, &s)) in got_bf16.iter().zip(src_f16.iter()).enumerate() {
                assert_bf16_eq_or_both_nan(
                    g,
                    bf16::from_f32(s.to_f32()),
                    &format!("f16->bf16 off={offset} i={i}"),
                );
            }

            let src_bf16 = &all_bf16[offset..];
            let got_f32 = bf16_to_f32(src_bf16);
            for (i, (&g, &s)) in got_f32.iter().zip(src_bf16.iter()).enumerate() {
                assert_f32_eq_or_both_nan(g, s.to_f32(), &format!("bf16->f32 off={offset} i={i}"));
            }

            let got_f16 = bf16_to_f16(src_bf16);
            for (i, (&g, &s)) in got_f16.iter().zip(src_bf16.iter()).enumerate() {
                assert_f16_eq_or_both_nan(
                    g,
                    f16::from_f32(s.to_f32()),
                    &format!("bf16->f16 off={offset} i={i}"),
                );
            }
        }
    }

    #[test]
    fn f32_to_half_rounding_ties_subnormals_nans_and_tails() {
        let mut vals: Vec<f32> = vec![
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7F80_0001), // sNaN
            f32::from_bits(0xFF80_0001), // -sNaN
            f32::from_bits(0x7FC0_1234), // qNaN with payload
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(0x0000_0001), // smallest f32 subnormal
            // Exact bf16 tie-to-even boundaries
            f32::from_bits(0x3F80_8000), // tie, even LSB -> round down
            f32::from_bits(0x3F81_8000), // tie, odd LSB -> round up
            f32::from_bits(0x3F80_8001), // just above tie -> round up
            f32::from_bits(0x3F80_7FFF), // just below tie -> round down
            f32::from_bits(0xBF80_8000), // negative tie, even LSB
            f32::from_bits(0xBF81_8000), // negative tie, odd LSB
            f32::from_bits(0x0000_8000), // subnormal tie, even
            f32::from_bits(0x0001_8000), // subnormal tie, odd
            f32::from_bits(0x7F7F_FFFF), // overflow to +Inf in bf16
            f32::from_bits(0xFF7F_FFFF), // overflow to -Inf in bf16
            // f16 boundaries (max normal 65504, overflow 65520, subnormal min 2^-24)
            65504.0,
            65519.0,
            65520.0,
            -65520.0,
            6.103_515_6e-5, // f16 min normal
            5.960_464_5e-8, // f16 min subnormal
            2.980_232_2e-8, // half of f16 min subnormal (tie to 0)
            8.940_697e-8,   // 1.5 * min subnormal (tie to 2)
        ];
        // Add 2000 varied values spanning subnormals, normals, and negatives
        for i in 0..2000u32 {
            let bits = i.wrapping_mul(2_654_435_761);
            vals.push(f32::from_bits(bits));
        }

        // Exercise every remainder length 0..=35
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, vals.len()] {
            let slice = &vals[..len];
            let got_f16 = f32_to_f16(slice);
            let got_bf16 = f32_to_bf16(slice);
            let got_f64 = f32_to_f64(slice);
            let round_f32 = f64_to_f32(&got_f64);
            for (i, &s) in slice.iter().enumerate() {
                assert_f16_eq_or_both_nan(
                    got_f16[i],
                    f16::from_f32(s),
                    &format!("f32->f16 len={len} i={i}"),
                );
                assert_bf16_eq_or_both_nan(
                    got_bf16[i],
                    bf16::from_f32(s),
                    &format!("f32->bf16 len={len} i={i}"),
                );
                if s.is_nan() {
                    assert!(got_f64[i].is_nan());
                    assert!(round_f32[i].is_nan());
                } else {
                    assert_eq!(got_f64[i].to_bits(), (s as f64).to_bits());
                    assert_eq!(round_f32[i].to_bits(), ((s as f64) as f32).to_bits());
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    #[test]
    fn x86_all_tiers_match_scalar() {
        let all_f16: Vec<f16> = (0u16..=4095)
            .map(|i| f16::from_bits(i.wrapping_mul(17)))
            .collect();
        let all_bf16: Vec<bf16> = (0u16..=4095)
            .map(|i| bf16::from_bits(i.wrapping_mul(17)))
            .collect();
        let f32s: Vec<f32> = all_f16.iter().map(|&x| x.to_f32()).collect();
        let f64s: Vec<f64> = f32s.iter().map(|&x| x as f64).collect();
        let len = f32s.len();

        let run_and_check = || {
            if std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                let mut out_f16 = vec![MaybeUninit::uninit(); len];
                let mut out_f32 = vec![MaybeUninit::uninit(); len];
                unsafe {
                    x86::f32_to_f16_f16c(&f32s, &mut out_f16);
                    x86::f16_to_f32_f16c(&all_f16, &mut out_f32);
                }
                for i in 0..len {
                    assert_f16_eq_or_both_nan(
                        unsafe { out_f16[i].assume_init() },
                        f16::from_f32(f32s[i]),
                        "f16c f32->f16",
                    );
                    assert_f32_eq_or_both_nan(
                        unsafe { out_f32[i].assume_init() },
                        all_f16[i].to_f32(),
                        "f16c f16->f32",
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut out_bf16 = vec![MaybeUninit::uninit(); len];
                let mut out_f32 = vec![MaybeUninit::uninit(); len];
                unsafe {
                    x86::f32_to_bf16_avx2(&f32s, &mut out_bf16);
                    x86::bf16_to_f32_avx2(&all_bf16, &mut out_f32);
                }
                for i in 0..len {
                    assert_bf16_eq_or_both_nan(
                        unsafe { out_bf16[i].assume_init() },
                        bf16::from_f32(f32s[i]),
                        "avx2 f32->bf16",
                    );
                    assert_f32_eq_or_both_nan(
                        unsafe { out_f32[i].assume_init() },
                        all_bf16[i].to_f32(),
                        "avx2 bf16->f32",
                    );
                }
                if std::arch::is_x86_feature_detected!("f16c") {
                    let mut out_bf = vec![MaybeUninit::uninit(); len];
                    let mut out_f = vec![MaybeUninit::uninit(); len];
                    unsafe {
                        x86::f16_to_bf16_avx2_f16c(&all_f16, &mut out_bf);
                        x86::bf16_to_f16_avx2_f16c(&all_bf16, &mut out_f);
                    }
                    for i in 0..len {
                        assert_bf16_eq_or_both_nan(
                            unsafe { out_bf[i].assume_init() },
                            bf16::from_f32(all_f16[i].to_f32()),
                            "avx2+f16c f16->bf16",
                        );
                        assert_f16_eq_or_both_nan(
                            unsafe { out_f[i].assume_init() },
                            f16::from_f32(all_bf16[i].to_f32()),
                            "avx2+f16c bf16->f16",
                        );
                    }
                }
            }
            if std::arch::is_x86_feature_detected!("avx") {
                let mut out_f64 = vec![MaybeUninit::uninit(); len];
                let mut out_f32 = vec![MaybeUninit::uninit(); len];
                unsafe {
                    x86::f32_to_f64_avx(&f32s, &mut out_f64);
                    x86::f64_to_f32_avx(&f64s, &mut out_f32);
                }
                for i in 0..len {
                    assert_f32_eq_or_both_nan(
                        unsafe { out_f32[i].assume_init() },
                        f64s[i] as f32,
                        "avx f64->f32",
                    );
                    let g64 = unsafe { out_f64[i].assume_init() };
                    if f32s[i].is_nan() {
                        assert!(g64.is_nan());
                    } else {
                        assert_eq!(g64.to_bits(), (f32s[i] as f64).to_bits());
                    }
                }
            }
        };
        run_and_check();
    }
}
