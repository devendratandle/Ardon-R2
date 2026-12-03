//! The Sum2 kernels behind `rsum`: eight lanes (element i of each block of
//! eight goes to lane i mod 8, the tail to lanes 0..), each lane a plain
//! running sum `h` plus the running sum `l` of its exact rounding errors;
//! the lanes are merged exactly at the end. Every element contributes a
//! value `v` (Sum2 step) and an exact extra error `x` (added to `l` after
//! the step's own error). The AVX loops and the scalar fallback do the same
//! operations in the same order, so they give the same bits.

use super::{two_sum, Acc};

#[inline(always)]
fn step(h: &mut f64, l: &mut f64, v: f64, x: f64) {
    let (s, e) = two_sum(*h, v);
    *h = s;
    *l = (*l + e) + x;
}

/// Run the blocks from `start` (lanes already holding the AVX part), then
/// the tail, then merge.
fn finish(mut hs: [f64; 8], mut ls: [f64; 8], start: usize, n: usize, elem: impl Fn(usize) -> (f64, f64)) -> Acc {
    let n8 = n / 8 * 8;
    for b in (start..n8).step_by(8) {
        for k in 0..8 {
            let (v, x) = elem(b + k);
            step(&mut hs[k], &mut ls[k], v, x);
        }
    }
    for j in n8..n {
        let (v, x) = elem(j);
        step(&mut hs[j - n8], &mut ls[j - n8], v, x);
    }
    let mut a = Acc::part(hs[0], ls[0]);
    for k in 1..8 { a.merge(Acc::part(hs[k], ls[k])); }
    a
}

#[cfg(target_arch = "x86_64")]
fn has_avx() -> bool { std::is_x86_feature_detected!("avx") }

/// Σ x.
pub(super) fn sum2(xs: &[f64]) -> Acc {
    let (hs, ls, done) = {
        #[cfg(target_arch = "x86_64")]
        { if has_avx() { unsafe { avx::sum(xs) } } else { ([0.0; 8], [0.0; 8], 0) } }
        #[cfg(not(target_arch = "x86_64"))]
        { ([0.0; 8], [0.0; 8], 0) }
    };
    finish(hs, ls, done, xs.len(), |i| (xs[i], 0.0))
}

/// Σ (x - s), each difference taken exactly: its rounded value and error.
pub(super) fn correction(xs: &[f64], s: f64) -> Acc {
    let (hs, ls, done) = {
        #[cfg(target_arch = "x86_64")]
        { if has_avx() { unsafe { avx::shifted(xs, s) } } else { ([0.0; 8], [0.0; 8], 0) } }
        #[cfg(not(target_arch = "x86_64"))]
        { ([0.0; 8], [0.0; 8], 0) }
    };
    finish(hs, ls, done, xs.len(), |i| two_sum(xs[i], -s))
}

/// Σ fl((x - mx)(y - my)), each product rounded to double.
pub(super) fn cross(x: &[f64], y: &[f64], mx: f64, my: f64) -> Acc {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    let (hs, ls, done) = {
        #[cfg(target_arch = "x86_64")]
        { if has_avx() { unsafe { avx::cross(x, y, mx, my) } } else { ([0.0; 8], [0.0; 8], 0) } }
        #[cfg(not(target_arch = "x86_64"))]
        { ([0.0; 8], [0.0; 8], 0) }
    };
    finish(hs, ls, done, n, |i| ((x[i] - mx) * (y[i] - my), 0.0))
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    type Lanes = ([f64; 8], [f64; 8], usize);

    /// One Sum2 step on four lanes: h += v exactly, l = (l + e) + x.
    #[inline(always)]
    unsafe fn step(h: &mut __m256d, l: &mut __m256d, v: __m256d, x: __m256d) {
        let s = _mm256_add_pd(*h, v);
        let bb = _mm256_sub_pd(s, *h);
        let e = _mm256_add_pd(_mm256_sub_pd(*h, _mm256_sub_pd(s, bb)), _mm256_sub_pd(v, bb));
        *h = s;
        *l = _mm256_add_pd(_mm256_add_pd(*l, e), x);
    }

    #[inline(always)]
    unsafe fn out(h0: __m256d, h1: __m256d, l0: __m256d, l1: __m256d, done: usize) -> Lanes {
        let (mut hs, mut ls) = ([0.0; 8], [0.0; 8]);
        _mm256_storeu_pd(hs.as_mut_ptr(), h0);
        _mm256_storeu_pd(hs.as_mut_ptr().add(4), h1);
        _mm256_storeu_pd(ls.as_mut_ptr(), l0);
        _mm256_storeu_pd(ls.as_mut_ptr().add(4), l1);
        (hs, ls, done)
    }

    /// [`sum`] continuing from given lanes (xs a multiple of eight long).
    #[target_feature(enable = "avx")]
    pub(super) unsafe fn sum_into(hs: &mut [f64; 8], ls: &mut [f64; 8], xs: &[f64]) {
        let p = xs.as_ptr();
        let z = _mm256_setzero_pd();
        let (mut h0, mut h1) = (_mm256_loadu_pd(hs.as_ptr()), _mm256_loadu_pd(hs.as_ptr().add(4)));
        let (mut l0, mut l1) = (_mm256_loadu_pd(ls.as_ptr()), _mm256_loadu_pd(ls.as_ptr().add(4)));
        let mut i = 0;
        while i < xs.len() {
            step(&mut h0, &mut l0, _mm256_loadu_pd(p.add(i)), z);
            step(&mut h1, &mut l1, _mm256_loadu_pd(p.add(i + 4)), z);
            i += 8;
        }
        _mm256_storeu_pd(hs.as_mut_ptr(), h0);
        _mm256_storeu_pd(hs.as_mut_ptr().add(4), h1);
        _mm256_storeu_pd(ls.as_mut_ptr(), l0);
        _mm256_storeu_pd(ls.as_mut_ptr().add(4), l1);
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn sum(xs: &[f64]) -> Lanes {
        let n8 = xs.len() / 8 * 8;
        let p = xs.as_ptr();
        let z = _mm256_setzero_pd();
        let (mut h0, mut h1, mut l0, mut l1) = (z, z, z, z);
        let mut i = 0;
        while i < n8 {
            step(&mut h0, &mut l0, _mm256_loadu_pd(p.add(i)), z);
            step(&mut h1, &mut l1, _mm256_loadu_pd(p.add(i + 4)), z);
            i += 8;
        }
        out(h0, h1, l0, l1, n8)
    }

    /// Exact x - s: the rounded difference d and TwoSum's error.
    #[inline(always)]
    unsafe fn diff(x: __m256d, ns: __m256d) -> (__m256d, __m256d) {
        let d = _mm256_add_pd(x, ns);
        let bb = _mm256_sub_pd(d, x);
        let e = _mm256_add_pd(_mm256_sub_pd(x, _mm256_sub_pd(d, bb)), _mm256_sub_pd(ns, bb));
        (d, e)
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn shifted(xs: &[f64], s: f64) -> Lanes {
        let n8 = xs.len() / 8 * 8;
        let p = xs.as_ptr();
        let ns = _mm256_set1_pd(-s);
        let z = _mm256_setzero_pd();
        let (mut h0, mut h1, mut l0, mut l1) = (z, z, z, z);
        let mut i = 0;
        while i < n8 {
            let (d0, e0) = diff(_mm256_loadu_pd(p.add(i)), ns);
            let (d1, e1) = diff(_mm256_loadu_pd(p.add(i + 4)), ns);
            step(&mut h0, &mut l0, d0, e0);
            step(&mut h1, &mut l1, d1, e1);
            i += 8;
        }
        out(h0, h1, l0, l1, n8)
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn cross(x: &[f64], y: &[f64], mx: f64, my: f64) -> Lanes {
        let n8 = x.len() / 8 * 8;
        let (px, py) = (x.as_ptr(), y.as_ptr());
        let (vmx, vmy) = (_mm256_set1_pd(mx), _mm256_set1_pd(my));
        let z = _mm256_setzero_pd();
        let (mut h0, mut h1, mut l0, mut l1) = (z, z, z, z);
        let mut i = 0;
        while i < n8 {
            let a0 = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(px.add(i)), vmx), _mm256_sub_pd(_mm256_loadu_pd(py.add(i)), vmy));
            let a1 = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(px.add(i + 4)), vmx), _mm256_sub_pd(_mm256_loadu_pd(py.add(i + 4)), vmy));
            step(&mut h0, &mut l0, a0, z);
            step(&mut h1, &mut l1, a1, z);
            i += 8;
        }
        out(h0, h1, l0, l1, n8)
    }
}

/// The scalar path alone, for tests that check it gives the AVX bits.
#[cfg(test)]
pub(super) fn scalar_parts(xs: &[f64], s: f64, ys: &[f64]) -> (f64, f64, f64) {
    let a = finish([0.0; 8], [0.0; 8], 0, xs.len(), |i| (xs[i], 0.0)).value();
    let b = finish([0.0; 8], [0.0; 8], 0, xs.len(), |i| two_sum(xs[i], -s)).value();
    let c = finish([0.0; 8], [0.0; 8], 0, xs.len(), |i| ((xs[i] - s) * (ys[i] - s), 0.0)).value();
    (a, b, c)
}

/// Σ of the present values: `bits` is Arrow validity (bit i of byte i/8).
/// Runs of fully present bytes go through the eight lanes as in [`sum2`]
/// (element j of a run to lane j mod 8, runs start on byte boundaries);
/// a byte with an NA steps only its present lanes. No copy of the data.
pub(super) fn sum2_masked(xs: &[f64], bits: &[u8]) -> Acc {
    let n = xs.len();
    let (mut hs, mut ls) = ([0.0_f64; 8], [0.0_f64; 8]);
    let nb = n / 8;
    let mut b = 0;
    while b < nb {
        if bits[b] == 0xff {
            let start = b;
            while b < nb && bits[b] == 0xff { b += 1; }
            run_into(&mut hs, &mut ls, &xs[start * 8..b * 8]);
        } else {
            let byte = bits[b];
            for k in 0..8 { if (byte >> k) & 1 == 1 { step(&mut hs[k], &mut ls[k], xs[b * 8 + k], 0.0); } }
            b += 1;
        }
    }
    for i in nb * 8..n {
        if (bits[i / 8] >> (i % 8)) & 1 == 1 { step(&mut hs[i - nb * 8], &mut ls[i - nb * 8], xs[i], 0.0); }
    }
    let mut a = Acc::part(hs[0], ls[0]);
    for k in 1..8 { a.merge(Acc::part(hs[k], ls[k])); }
    a
}

/// Continue the eight lanes over `xs` (a multiple of eight long).
fn run_into(hs: &mut [f64; 8], ls: &mut [f64; 8], xs: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx() {
        // SAFETY: AVX is present (checked above).
        unsafe { avx::sum_into(hs, ls, xs) };
        return;
    }
    for c in xs.chunks_exact(8) { for k in 0..8 { step(&mut hs[k], &mut ls[k], c[k], 0.0); } }
}
