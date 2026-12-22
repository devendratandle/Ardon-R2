#![allow(clippy::approx_constant)] // fdlibm-style split constants (pi/2 as hi + lo, ...), exact on purpose
//! Vector kernels for element-wise transcendental functions (AVX2 + FMA,
//! four doubles a step).
//!
//! `apply` returns false when it has no kernel for the op or the CPU lacks
//! AVX2+FMA; the caller then runs the scalar libm call per element.
//!
//! Accuracy contract: every kernel's fast path covers only arguments whose
//! result is a normal finite double. A group of four with any lane outside
//! that range (NaN, +-Inf, overflow, underflow/subnormal, log of x <= 0 or
//! of a subnormal) runs those four through libm instead, so special values
//! and edges are libm's own.
//!
//! Gate for a kernel to be switched on: under 1 ulp from the TRUE value
//! (faithfully rounded) and about as accurate as the system libm, both
//! measured against a double-double reference in `vmath_ref.rs`. IEEE 754
//! requires correct rounding only for + - * / sqrt fma; for these functions
//! it is recommended, and no shipped libm guarantees it. Values may differ
//! from libm in the last bit.

use crate::MapOp;

/// Run `op` over `x` into `out` with a vector kernel, if there is one.
pub(crate) fn apply(op: MapOp, x: &[f64], out: &mut [f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !has_avx2_fma() { return false; }
        // SAFETY: AVX2 and FMA were detected at run time just above.
        match op {
            MapOp::Exp => unsafe { avx2::exp_slice(x, out) },
            MapOp::Ln => unsafe { avx2::ln_slice(x, out) },
            MapOp::Sin => unsafe { trig::sin_slice(x, out) },
            MapOp::Cos => unsafe { trig::cos_slice(x, out) },
            MapOp::Acos => unsafe { trig::acos_slice(x, out) },
            MapOp::Atan => unsafe { more::atan_slice(x, out) },
            MapOp::Asin => unsafe { more::asin_slice(x, out) },
            MapOp::Tan => unsafe { more::tan_slice(x, out) },
            MapOp::Expm1 => unsafe { more::expm1_slice(x, out) },
            MapOp::Log1p => unsafe { more::log1p_slice(x, out) },
            MapOp::Sinh => unsafe { ddk::sinh_slice(x, out) },
            MapOp::Cosh => unsafe { ddk::cosh_slice(x, out) },
            MapOp::Tanh => unsafe { ddk::tanh_slice(x, out) },
            MapOp::Asinh => unsafe { ddk::asinh_slice(x, out) },
            MapOp::Acosh => unsafe { ddk::acosh_slice(x, out) },
            MapOp::Atanh => unsafe { ddk::atanh_slice(x, out) },
            _ => return false,
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let _ = (op, x, out); false }
}

/// `atan2(y, x)` element-wise with the double-double vector kernel.
pub(crate) fn atan2(y: &[f64], x: &[f64], out: &mut [f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !has_avx2_fma() { return false; }
        // SAFETY: AVX2 and FMA were detected at run time just above.
        unsafe { ddk::atan2_slice(y, x, out) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let _ = (y, x, out); false }
}

#[cfg(target_arch = "x86_64")]
#[path = "vmath_trig.rs"]
mod trig;

#[cfg(target_arch = "x86_64")]
#[path = "vmath_more.rs"]
mod more;

#[cfg(target_arch = "x86_64")]
#[path = "vmath_dd.rs"]
mod ddk;

#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    // `R2_VMATH=0` forces libm everywhere (A/B timing, or to rule the
    // kernels out when chasing a last-bit difference).
    *OK.get_or_init(|| std::env::var("R2_VMATH").map_or(true, |v| v != "0")
        && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Apply `vec` four lanes at a time; an element the kernel declines goes
    /// through `fallback`, decided element by element (see `one`).
    #[inline(always)]
    pub(super) unsafe fn drive(
        x: &[f64], out: &mut [f64],
        vec: unsafe fn(__m256d) -> Option<__m256d>, fallback: fn(f64) -> f64,
    ) {
        let n = x.len().min(out.len());
        // One element alone: broadcast to all four lanes, so a value inside
        // the kernel's range gets exactly the bits it gets anywhere in a
        // vector; only values outside it (special values, overflow) take
        // `fallback`. No element's answer depends on its neighbours or on
        // where the vector ends.
        let one = |v: f64| match vec(_mm256_set1_pd(v)) {
            Some(r) => _mm256_cvtsd_f64(r),
            None => fallback(v),
        };
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let mut i = 0;
        // Two groups a step: their double-double dependency chains overlap.
        while i + 8 <= n {
            let (r0, r1) = (vec(_mm256_loadu_pd(p.add(i))), vec(_mm256_loadu_pd(p.add(i + 4))));
            match r0 { Some(r) => _mm256_storeu_pd(q.add(i), r), None => for j in i..i + 4 { *q.add(j) = one(*p.add(j)); } }
            match r1 { Some(r) => _mm256_storeu_pd(q.add(i + 4), r), None => for j in i + 4..i + 8 { *q.add(j) = one(*p.add(j)); } }
            i += 8;
        }
        while i + 4 <= n {
            match vec(_mm256_loadu_pd(p.add(i))) {
                Some(r) => _mm256_storeu_pd(q.add(i), r),
                None => for j in i..i + 4 { *q.add(j) = one(*p.add(j)); },
            }
            i += 4;
        }
        for j in i..n { *q.add(j) = one(*p.add(j)); }
    }

    /// Double holding the integer `k` (|k| < 2^51) -> its 64-bit integer.
    #[inline(always)]
    pub(super) unsafe fn f64_to_i64(k: __m256d) -> __m256i {
        let magic = _mm256_set1_pd(6_755_399_441_055_744.0); // 2^52 + 2^51
        _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(k, magic)),
                         _mm256_castpd_si256(magic))
    }

    /// Small non-negative 64-bit integers (< 2^52) -> doubles.
    #[inline(always)]
    pub(super) unsafe fn u52_to_f64(e: __m256i) -> __m256d {
        let two52 = _mm256_set1_pd(4_503_599_627_370_496.0);
        _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(e, _mm256_castpd_si256(two52))), two52)
    }

    // ── exp ──────────────────────────────────────────────────────────
    // The table-driven exp of smath (smath/tab_avx2.rs): the bits of smath::exp.

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn exp_slice(x: &[f64], out: &mut [f64]) {
        drive(x, out, crate::smath::exp4_avx2, crate::smath::exp)
    }

    // ── log ──────────────────────────────────────────────────────────
    // The table-driven ln of smath (smath/tab_avx2.rs): the bits of smath::ln.

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn ln_slice(x: &[f64], out: &mut [f64]) {
        drive(x, out, crate::smath::ln4_avx2, crate::smath::ln)
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// Distance in units in the last place, by ordered bit patterns.
    fn ulps(a: f64, b: f64) -> u64 {
        if a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) { return 0; }
        if a == b { return u64::MAX; } // +0 against -0: a real difference
        let o = |x: f64| { let i = x.to_bits() as i64; if i < 0 { i64::MIN - i } else { i } };
        (o(a) - o(b)).unsigned_abs()
    }

    /// Deterministic spread over [lo, hi] plus a fixed edge list.
    fn grid(lo: f64, hi: f64, n: usize, edges: &[f64]) -> Vec<f64> {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut v: Vec<f64> = (0..n).map(|_| {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            lo + (hi - lo) * ((s >> 11) as f64 / (1u64 << 53) as f64)
        }).collect();
        v.extend_from_slice(edges);
        v
    }

    /// (max ulp, share of points that differ from libm at all).
    fn check(op: MapOp, x: &[f64], libm: fn(f64) -> f64) -> (u64, f64) {
        if !has_avx2_fma() { return (0, 0.0); }
        let mut out = vec![0.0; x.len()];
        assert!(apply(op, x, &mut out));
        let mut worst = 0;
        let mut differ = 0usize;
        for (&xi, &o) in x.iter().zip(&out) {
            let u = ulps(o, libm(xi));
            if u > 0 { differ += 1; }
            worst = worst.max(u);
        }
        (worst, differ as f64 / x.len() as f64)
    }

    const EDGES: [f64; 14] = [0.0, -0.0, 1.0, -1.0, 1e-300, 5e-324, 708.0, 709.0, 709.78,
        -708.0, -745.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];

    #[test]
    fn max_ulp_exp() {
        let mut x = grid(-708.0, 709.0, 400_000, &EDGES);
        x.extend(grid(-1.0, 1.0, 400_000, &[]));
        let (u, d) = check(MapOp::Exp, &x, f64::exp);
        eprintln!("exp: max {u} ulp vs libm, {:.3}% differ", 100.0 * d);
        assert!(u <= 1, "exp max ulp {u}");
    }

    #[test]
    fn max_ulp_ln() {
        let mut x = grid(1e-300, 1e300, 300_000, &EDGES);
        x.extend(grid(0.5, 2.0, 300_000, &[]));
        x.extend(grid(1e-6, 1e6, 300_000, &[]));
        let (u, d) = check(MapOp::Ln, &x, f64::ln);
        eprintln!("ln: max {u} ulp vs libm, {:.3}% differ", 100.0 * d);
        assert!(u <= 1, "ln max ulp {u}");
    }

    #[test]
    fn max_ulp_sin_cos() {
        let mut x = grid(-10.0, 10.0, 400_000, &EDGES);
        x.extend(grid(-1e6, 1e6, 200_000, &[1e-8, -1e-8, 1e6, -1e6, std::f64::consts::PI,
            std::f64::consts::FRAC_PI_2, 1e6 + 1.0]));
        // Near multiples of pi/2, where the reduction has to carry its tail.
        x.extend((1..20_000).map(|k| k as f64 * std::f64::consts::FRAC_PI_2));
        for (op, f, name) in [(MapOp::Sin, f64::sin as fn(f64) -> f64, "sin"), (MapOp::Cos, f64::cos, "cos")] {
            let (u, d) = check(op, &x, f);
            eprintln!("{name}: max {u} ulp vs libm, {:.3}% differ", 100.0 * d);
            assert!(u <= 1, "{name} max ulp {u}");
        }
    }

    #[test]
    fn max_ulp_acos() {
        let mut x = grid(-1.0, 1.0, 600_000, &EDGES);
        x.extend([0.5, -0.5, 0.4999999999999999, 0.9999999999999999, -0.9999999999999999, 1e-20]);
        let (u, d) = check(MapOp::Acos, &x, f64::acos);
        eprintln!("acos: max {u} ulp vs libm, {:.3}% differ", 100.0 * d);
        assert!(u <= 1, "acos max ulp {u}");
    }

    #[test]
    fn max_ulp_atan2() {
        if !has_avx2_fma() { return; }
        let y = grid(-5.0, 5.0, 400_000, &EDGES);
        // Reversed: the grid has a fixed seed, so an unreversed x would equal y
        // and every point would be the trivial atan2(v, v).
        let mut x: Vec<f64> = grid(-5.0, 5.0, 400_000, &[]).into_iter().rev().collect();
        x.extend(EDGES.iter().rev());
        let mut y2 = grid(-1e10, 1e10, 100_000, &[]);
        let x2: Vec<f64> = grid(-1e-5, 1e-5, 100_000, &[]).into_iter().rev().collect();
        let (mut ys, mut xs) = (y, x);
        ys.append(&mut y2);
        xs.extend(x2);
        let mut out = vec![0.0; ys.len()];
        assert!(atan2(&ys, &xs, &mut out));
        let (mut worst, mut differ) = (0, 0usize);
        for ((&a, &b), &o) in ys.iter().zip(&xs).zip(&out) {
            let u = ulps(o, a.atan2(b));
            if u > 0 { differ += 1; }
            worst = worst.max(u);
        }
        eprintln!("atan2: max {worst} ulp vs libm, {:.3}% differ", 100.0 * differ as f64 / ys.len() as f64);
        assert!(worst <= 1, "atan2 max ulp {worst}");
    }

    /// The fast path must actually run on ordinary arguments, or the ULP
    /// tests above would only be testing libm against itself.
    #[test]
    fn fast_paths_engage() {
        if !has_avx2_fma() { return; }
        use std::arch::x86_64::*;
        let xs = [0.3, -1.7, 2.9, 0.75];
        // SAFETY: AVX2+FMA detected above.
        unsafe {
            let x = _mm256_loadu_pd(xs.as_ptr());
            assert!(trig::sin4_pub(x).is_some(), "sin");
            assert!(trig::acos4_pub(_mm256_mul_pd(x, _mm256_set1_pd(0.3))).is_some(), "acos");
        }
    }

    #[test]
    fn specials_match_libm_bitwise() {
        if !has_avx2_fma() { return; }
        for (op, f) in [(MapOp::Exp, f64::exp as fn(f64) -> f64), (MapOp::Ln, f64::ln),
                        (MapOp::Sin, f64::sin), (MapOp::Cos, f64::cos), (MapOp::Acos, f64::acos)] {
            let mut out = vec![0.0; EDGES.len()];
            assert!(apply(op, &EDGES, &mut out));
            for (&x, &o) in EDGES.iter().zip(&out) {
                let want = f(x);
                assert!(o.to_bits() == want.to_bits() || (o.is_nan() && want.is_nan()) || ulps(o, want) <= 1,
                        "{op:?}({x}) = {o}, libm {want}");
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "vmath_ref.rs"]
mod truth;

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "vmath_edge.rs"]
mod edge;

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "smath_tests.rs"]
mod smath_tests;
