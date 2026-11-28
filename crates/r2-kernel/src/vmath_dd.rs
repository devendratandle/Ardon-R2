//! Double-double kernels on four lanes (AVX2 + FMA): the algorithms of
//! dd.rs and scalar_hyper.rs, where an exact product is two instructions
//! instead of Dekker's seventeen. sinh, cosh, tanh, asinh, acosh, atanh and
//! atan2 each form their result as hi + lo and round once (~0.5 ulp). A
//! group with a lane outside the fast range runs the in-house scalar
//! versions, which give the same answers more slowly.

use super::avx2::{drive, f64_to_i64, u52_to_f64};
use super::trig::{abs4, all_abs_in, c};
use crate::dd::{INV_FACT, INV_ODD, LN2};
use crate::scalar_hyper as sh;
use crate::scalar_math as sm;
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
struct V2 { hi: __m256d, lo: __m256d }

#[inline(always)] unsafe fn v(x: __m256d) -> V2 { V2 { hi: x, lo: _mm256_setzero_pd() } }
#[inline(always)] unsafe fn vc(x: f64) -> V2 { v(c(x)) }

#[inline(always)]
unsafe fn two_sum(a: __m256d, b: __m256d) -> V2 {
    let s = _mm256_add_pd(a, b);
    let bb = _mm256_sub_pd(s, a);
    V2 { hi: s, lo: _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(s, bb)), _mm256_sub_pd(b, bb)) }
}
#[inline(always)]
unsafe fn quick(a: __m256d, b: __m256d) -> V2 {
    let s = _mm256_add_pd(a, b);
    V2 { hi: s, lo: _mm256_sub_pd(b, _mm256_sub_pd(s, a)) }
}
#[inline(always)]
unsafe fn two_prod(a: __m256d, b: __m256d) -> V2 {
    let p = _mm256_mul_pd(a, b);
    V2 { hi: p, lo: _mm256_fmsub_pd(a, b, p) }
}
#[inline(always)]
unsafe fn add(x: V2, y: V2) -> V2 {
    let s = two_sum(x.hi, y.hi);
    let t = two_sum(x.lo, y.lo);
    let s = quick(s.hi, _mm256_add_pd(s.lo, t.hi));
    quick(s.hi, _mm256_add_pd(s.lo, t.lo))
}
#[inline(always)] unsafe fn neg(x: V2) -> V2 { V2 { hi: _mm256_xor_pd(x.hi, c(-0.0)), lo: _mm256_xor_pd(x.lo, c(-0.0)) } }
#[inline(always)] unsafe fn sub(x: V2, y: V2) -> V2 { add(x, neg(y)) }
/// One correction step on the double quotient: ~104 bits.
#[inline(always)]
unsafe fn div(x: V2, y: V2) -> V2 {
    let q1 = _mm256_div_pd(x.hi, y.hi);
    let p = two_prod(q1, y.hi);
    let r = add(x, V2 { hi: _mm256_xor_pd(p.hi, c(-0.0)),
                        lo: _mm256_fnmadd_pd(q1, y.lo, _mm256_xor_pd(p.lo, c(-0.0))) });
    quick(q1, _mm256_div_pd(r.hi, y.hi))
}
#[inline(always)]
unsafe fn sqrt(x: V2) -> V2 {
    let s = _mm256_sqrt_pd(x.hi);
    let p = two_prod(s, s);
    let r = add(x, V2 { hi: _mm256_xor_pd(p.hi, c(-0.0)), lo: _mm256_xor_pd(p.lo, c(-0.0)) });
    quick(s, _mm256_div_pd(r.hi, _mm256_add_pd(s, s)))
}
#[inline(always)] unsafe fn scale(x: V2, f: __m256d) -> V2 { V2 { hi: _mm256_mul_pd(x.hi, f), lo: _mm256_mul_pd(x.lo, f) } }
#[inline(always)] unsafe fn round(x: V2) -> __m256d { _mm256_add_pd(x.hi, x.lo) }
#[inline(always)]
unsafe fn blend(a: V2, b: V2, m: __m256d) -> V2 {
    V2 { hi: _mm256_blendv_pd(a.hi, b.hi, m), lo: _mm256_blendv_pd(a.lo, b.lo, m) }
}
/// 2^k for integer-valued k in [-1022, 1023].
#[inline(always)]
unsafe fn pow2(k: __m256d) -> __m256d {
    _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(f64_to_i64(k), _mm256_set1_epi64x(1023)), 52))
}

/// (e^r - 1, k) with x = k ln2 + r, as dd::expm1_reduced.
#[inline(always)]
unsafe fn expm1_reduced(x: __m256d) -> (V2, __m256d) {
    let k = _mm256_round_pd(_mm256_mul_pd(x, c(std::f64::consts::LOG2_E)),
                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = sub(sub(v(x), two_prod(k, c(LN2.hi))), v(_mm256_mul_pd(k, c(LN2.lo))));
    let half_r2 = scale(two_prod(r.hi, r.hi), c(0.5));
    let mut p = c(INV_FACT[17]);
    for n in (3..=16).rev() { p = _mm256_fmadd_pd(p, r.hi, c(INV_FACT[n])); }
    let r3 = _mm256_mul_pd(_mm256_mul_pd(r.hi, r.hi), r.hi);
    let tail = _mm256_fmadd_pd(r3, p, _mm256_mul_pd(r.hi, r.lo));
    (add(add(r, half_r2), v(tail)), k)
}

#[inline(always)]
unsafe fn exp_v(x: __m256d) -> V2 {
    let (m, k) = expm1_reduced(x);
    scale(add(vc(1.0), m), pow2(k))
}

#[inline(always)]
unsafe fn expm1_v(x: __m256d) -> V2 {
    let (m, k) = expm1_reduced(x);
    let full = sub(scale(add(vc(1.0), m), pow2(k)), vc(1.0));
    blend(full, m, _mm256_cmp_pd(k, c(0.0), _CMP_EQ_OQ))
}

/// ln(1 + u), u > -1 and 1 + u normal, as dd::log1p.
#[inline(always)]
unsafe fn log1p_v(u: V2) -> V2 {
    let w = add(vc(1.0), u);
    let e = u52_to_f64(_mm256_srli_epi64(_mm256_castpd_si256(w.hi), 52));
    let mut k = _mm256_sub_pd(e, c(1023.0));
    let mut m = scale(w, pow2(_mm256_sub_pd(c(0.0), k)));
    let up = _mm256_cmp_pd(m.hi, c(std::f64::consts::SQRT_2), _CMP_GT_OQ);
    m = blend(m, scale(m, c(0.5)), up);
    k = _mm256_add_pd(k, _mm256_and_pd(up, c(1.0)));
    let f = add(m, vc(-1.0));
    let s = div(f, add(vc(2.0), f));
    let z = _mm256_mul_pd(s.hi, s.hi);
    let mut p = c(INV_ODD[13]);
    for n in (3..=25).rev().step_by(2) { p = _mm256_fmadd_pd(p, z, c(INV_ODD[(n - 1) / 2])); }
    let tail = _mm256_mul_pd(_mm256_mul_pd(s.hi, z), p);
    let l = add(scale(s, c(2.0)), v(_mm256_add_pd(tail, tail)));
    let kl = add(two_prod(k, c(LN2.hi)), v(_mm256_mul_pd(k, c(LN2.lo))));
    add(kl, l)
}

#[inline(always)]
unsafe fn with_sign(r: __m256d, x: __m256d) -> __m256d { _mm256_or_pd(abs4(r), _mm256_and_pd(x, c(-0.0))) }

const TWO_M28: f64 = 3.725_290_298_461_914e-9;
const TWO_28: f64 = 268_435_456.0;

#[target_feature(enable = "avx2,fma")]
unsafe fn sinh4(x: __m256d) -> Option<__m256d> {
    if !all_abs_in(x, TWO_M28, 22.0) { return None; }
    let a = abs4(x);
    let m = expm1_v(a);
    let s = add(m, div(m, add(m, vc(1.0))));
    Some(with_sign(_mm256_mul_pd(round(s), c(0.5)), x))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn cosh4(x: __m256d) -> Option<__m256d> {
    if !all_abs_in(x, 0.0, 22.0) { return None; }
    let e = exp_v(abs4(x));
    Some(_mm256_mul_pd(round(add(e, div(vc(1.0), e))), c(0.5)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tanh4(x: __m256d) -> Option<__m256d> {
    if !all_abs_in(x, TWO_M28, 21.999) { return None; }
    let a = abs4(x);
    let m = expm1_v(_mm256_add_pd(a, a));
    Some(with_sign(round(div(m, add(m, vc(2.0)))), x))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn asinh4(x: __m256d) -> Option<__m256d> {
    if !all_abs_in(x, TWO_M28, TWO_28) { return None; }
    let a = abs4(x);
    let q = two_prod(a, a);
    let r = sqrt(add(vc(1.0), q));
    let u = add(v(a), div(q, add(vc(1.0), r)));
    Some(with_sign(round(log1p_v(u)), x))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn acosh4(x: __m256d) -> Option<__m256d> {
    let ok = _mm256_and_pd(_mm256_cmp_pd(x, c(1.0), _CMP_GT_OQ), _mm256_cmp_pd(x, c(TWO_28), _CMP_LE_OQ));
    if _mm256_movemask_pd(ok) != 0xF { return None; }
    let t = _mm256_sub_pd(x, c(1.0)); // exact
    let inner = add(two_prod(t, t), v(_mm256_add_pd(t, t)));
    let u = add(v(t), sqrt(inner));
    Some(round(log1p_v(u)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn atanh4(x: __m256d) -> Option<__m256d> {
    let a = abs4(x);
    let ok = _mm256_and_pd(_mm256_cmp_pd(a, c(TWO_M28), _CMP_GE_OQ), _mm256_cmp_pd(a, c(1.0), _CMP_LT_OQ));
    if _mm256_movemask_pd(ok) != 0xF { return None; }
    let u = div(v(_mm256_add_pd(a, a)), two_sum(c(1.0), _mm256_xor_pd(a, c(-0.0))));
    Some(with_sign(_mm256_mul_pd(round(log1p_v(u)), c(0.5)), x))
}

// ── atan2 ────────────────────────────────────────────────────────────

const ATAN_HI: [(f64, f64); 4] = [
    (4.636_476_090_008_060_935_15e-01, 2.269_877_745_296_168_709_24e-17),
    (7.853_981_633_974_482_789_99e-01, 3.061_616_997_868_383_017_93e-17),
    (9.827_937_232_473_290_540_82e-01, 1.390_331_103_123_099_845_16e-17),
    (1.570_796_326_794_896_558_00e+00, 6.123_233_995_736_766_035_87e-17),
];
const PI_DD: (f64, f64) = (3.141_592_653_589_793_116_00e+00, 1.224_646_799_147_353_177_2e-16);

/// atan(t), t > 0, as scalar_hyper's atan_dd: operands blended per lane
/// before one double-double division.
#[inline(always)]
unsafe fn atan_v(t: V2) -> V2 {
    let lt = |b: f64| _mm256_cmp_pd(t.hi, c(b), _CMP_LT_OQ);
    let (c0, c1, c2, c3) = (lt(0.4375), lt(0.6875), lt(1.1875), lt(2.4375));
    let dd = |p: (f64, f64)| V2 { hi: c(p.0), lo: c(p.1) };
    // id 3, then overwrite downwards.
    let mut num = vc(-1.0);
    let mut den = t;
    let mut base = dd(ATAN_HI[3]);
    let one = vc(1.0);
    let t15 = add(two_prod(t.hi, c(1.5)), v(_mm256_mul_pd(t.lo, c(1.5))));
    num = blend(num, add(t, vc(-1.5)), c3); den = blend(den, add(one, t15), c3); base = blend(base, dd(ATAN_HI[2]), c3);
    num = blend(num, add(t, vc(-1.0)), c2); den = blend(den, add(t, one), c2); base = blend(base, dd(ATAN_HI[1]), c2);
    num = blend(num, add(scale(t, c(2.0)), vc(-1.0)), c1); den = blend(den, add(vc(2.0), t), c1);
    base = blend(base, dd(ATAN_HI[0]), c1);
    num = blend(num, t, c0); den = blend(den, one, c0); base = blend(base, vc(0.0), c0);
    let u = div(num, den);
    let z = _mm256_mul_pd(u.hi, u.hi);
    let mut q = c(0.0);
    for n in (1..=30).rev() {
        let k = if n % 2 == 1 { -INV_ODD[n] } else { INV_ODD[n] };
        q = _mm256_fmadd_pd(q, z, c(k));
    }
    let at = add(u, v(_mm256_mul_pd(_mm256_mul_pd(u.hi, z), q)));
    add(base, at)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn atan2_4(y: __m256d, x: __m256d) -> Option<__m256d> {
    // Finite, nonzero, unscaled magnitudes, |y/x| within 2^-60 .. 2^60.
    if !all_abs_in(y, 1e-150, 1e150) || !all_abs_in(x, 1e-150, 1e150) { return None; }
    let (ay, ax) = (abs4(y), abs4(x));
    let ratio = _mm256_div_pd(ay, ax);
    if !all_abs_in(ratio, 8.673_617_379_884_035e-19, 1.152_921_504_606_847e18) { return None; }
    let z = atan_v(div(v(ay), v(ax)));
    let left = _mm256_cmp_pd(x, c(0.0), _CMP_LT_OQ);
    let pi = V2 { hi: c(PI_DD.0), lo: c(PI_DD.1) };
    let r = blend(z, sub(pi, z), left);
    Some(with_sign(round(r), y))
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn atan2_slice(y: &[f64], x: &[f64], out: &mut [f64]) {
    let n = y.len().min(x.len()).min(out.len());
    // Element by element when the kernel declines a group, as in `drive`:
    // the same pair gives the same bits wherever it sits.
    let one = |a: f64, b: f64| match atan2_4(_mm256_set1_pd(a), _mm256_set1_pd(b)) {
        Some(r) => _mm256_cvtsd_f64(r),
        None => sh::atan2(a, b),
    };
    let mut i = 0;
    while i + 8 <= n {
        let r0 = atan2_4(_mm256_loadu_pd(y.as_ptr().add(i)), _mm256_loadu_pd(x.as_ptr().add(i)));
        let r1 = atan2_4(_mm256_loadu_pd(y.as_ptr().add(i + 4)), _mm256_loadu_pd(x.as_ptr().add(i + 4)));
        match r0 { Some(r) => _mm256_storeu_pd(out.as_mut_ptr().add(i), r), None => for j in i..i + 4 { out[j] = one(y[j], x[j]); } }
        match r1 { Some(r) => _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), r), None => for j in i + 4..i + 8 { out[j] = one(y[j], x[j]); } }
        i += 8;
    }
    while i + 4 <= n {
        match atan2_4(_mm256_loadu_pd(y.as_ptr().add(i)), _mm256_loadu_pd(x.as_ptr().add(i))) {
            Some(r) => _mm256_storeu_pd(out.as_mut_ptr().add(i), r),
            None => for j in i..i + 4 { out[j] = one(y[j], x[j]); },
        }
        i += 4;
    }
    for j in i..n { out[j] = one(y[j], x[j]); }
}

macro_rules! slice_fn {
    ($name:ident, $k:ident, $f:expr) => {
        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn $name(x: &[f64], out: &mut [f64]) { drive(x, out, $k, $f) }
    };
}
slice_fn!(sinh_slice, sinh4, sh::sinh);
slice_fn!(cosh_slice, cosh4, sh::cosh);
slice_fn!(tanh_slice, tanh4, sh::tanh);
slice_fn!(asinh_slice, asinh4, sm::asinh);
slice_fn!(acosh_slice, acosh4, sm::acosh);
slice_fn!(atanh_slice, atanh4, sm::atanh);
