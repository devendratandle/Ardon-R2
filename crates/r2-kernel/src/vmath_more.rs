//! atan, asin, tan, expm1 and log1p on four doubles a step
//! (AVX2 + FMA): ports of fdlibm's s_atan, e_asin, k_tan, s_expm1 and
//! s_log1p. Same contract as the parent: a group
//! with any lane outside the fast range goes to libm.

use super::avx2::{drive, f64_to_i64, u52_to_f64};
use super::trig::{abs4, acos_r, all_abs_in, atan_pos, c, reduce, PIO2_HI, PIO2_LO};
use std::arch::x86_64::*;

const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;

#[inline(always)]
unsafe fn sign_of(x: __m256d) -> __m256d { _mm256_and_pd(x, c(-0.0)) }

/// High 32 bits kept, low word zeroed (fdlibm's SET_LOW_WORD(x, 0)).
#[inline(always)]
unsafe fn hi_word(x: __m256d) -> __m256d {
    _mm256_and_pd(x, _mm256_castsi256_pd(_mm256_set1_epi64x(0xFFFF_FFFF_0000_0000u64 as i64)))
}

/// 2^k for integer-valued k in the normal exponent range.
#[inline(always)]
unsafe fn pow2(k: __m256d) -> __m256d {
    _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(f64_to_i64(k), _mm256_set1_epi64x(1023)), 52))
}

// ── atan ─────────────────────────────────────────────────────────────

#[target_feature(enable = "avx2,fma")]
unsafe fn atan4(x: __m256d) -> Option<__m256d> {
    if !all_abs_in(x, 1e-18, 1e18) { return None; }
    Some(_mm256_or_pd(atan_pos(abs4(x), c(0.0)), sign_of(x)))
}

// ── asin (e_asin.c) ──────────────────────────────────────────────────

const PIO4_HI: f64 = 7.853_981_633_974_482_789_99e-01;

#[target_feature(enable = "avx2,fma")]
unsafe fn asin4(x: __m256d) -> Option<__m256d> {
    let a = abs4(x);
    let ok = _mm256_and_pd(_mm256_cmp_pd(a, c(1e-8), _CMP_GE_OQ), _mm256_cmp_pd(a, c(1.0), _CMP_LT_OQ));
    if _mm256_movemask_pd(ok) != 0xF { return None; }
    let small = _mm256_cmp_pd(a, c(0.5), _CMP_LT_OQ);
    let t = _mm256_blendv_pd(_mm256_mul_pd(_mm256_sub_pd(c(1.0), a), c(0.5)), _mm256_mul_pd(x, x), small);
    let r = acos_r(t);
    let res_small = _mm256_fmadd_pd(x, r, x);
    let s = _mm256_sqrt_pd(t);
    let two = c(2.0);
    let near1 = _mm256_sub_pd(c(PIO2_HI),
        _mm256_sub_pd(_mm256_mul_pd(two, _mm256_add_pd(s, _mm256_mul_pd(s, r))), c(PIO2_LO)));
    let df = hi_word(s);
    let cc = _mm256_div_pd(_mm256_sub_pd(t, _mm256_mul_pd(df, df)), _mm256_add_pd(s, df));
    let p = _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(two, s), r),
                          _mm256_sub_pd(c(PIO2_LO), _mm256_mul_pd(two, cc)));
    let q = _mm256_sub_pd(c(PIO4_HI), _mm256_mul_pd(two, df));
    let mid = _mm256_sub_pd(c(PIO4_HI), _mm256_sub_pd(p, q));
    let big = _mm256_blendv_pd(mid, near1, _mm256_cmp_pd(a, c(0.975), _CMP_GE_OQ));
    let big = _mm256_or_pd(big, sign_of(x));
    Some(_mm256_blendv_pd(big, res_small, small))
}

// ── tan (k_tan.c on the shared pi/2 reduction) ──────────────────────

const T: [f64; 13] = [3.333_333_333_333_340_919_86e-01, 1.333_333_333_332_012_426_99e-01,
    5.396_825_397_622_605_213_77e-02, 2.186_948_829_485_954_245_99e-02, 8.863_239_823_599_300_057_37e-03,
    3.592_079_107_591_312_353_56e-03, 1.456_209_454_325_290_255_16e-03, 5.880_412_408_202_640_968_74e-04,
    2.464_631_348_184_699_068_12e-04, 7.817_944_429_395_570_923_00e-05, 7.140_724_913_826_081_903_05e-05,
    -1.855_863_748_552_754_566_54e-05, 2.590_730_518_636_337_128_84e-05];
const PIO4: f64 = 7.853_981_633_974_482_789_99e-01;
const PIO4LO: f64 = 3.061_616_997_868_383_017_93e-17;

#[target_feature(enable = "avx2,fma")]
unsafe fn tan4(x: __m256d) -> Option<__m256d> {
    if !all_abs_in(x, 1e-8, 1e6) { return None; }
    let (y, yt, q) = reduce(x);
    let one_i = _mm256_set1_epi64x(1);
    let odd = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(q, one_i), one_i));
    let iy = _mm256_blendv_pd(c(1.0), c(-1.0), odd);
    // |y| >= 0.6744: tan(pi/4 - y') form on the absolute value.
    let big = _mm256_cmp_pd(abs4(y), c(f64::from_bits(0x3FE5_9428_0000_0000)), _CMP_GE_OQ);
    let ysg = sign_of(y);
    let (ya, yta) = (abs4(y), _mm256_xor_pd(yt, ysg));
    let xb = _mm256_add_pd(_mm256_sub_pd(c(PIO4), ya), _mm256_sub_pd(c(PIO4LO), yta));
    let xx = _mm256_blendv_pd(y, xb, big);
    let yy = _mm256_blendv_pd(yt, c(0.0), big);
    let z = _mm256_mul_pd(xx, xx);
    let w = _mm256_mul_pd(z, z);
    let r = _mm256_fmadd_pd(w, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w,
        _mm256_fmadd_pd(w, c(T[11]), c(T[9])), c(T[7])), c(T[5])), c(T[3])), c(T[1]));
    let v = _mm256_mul_pd(z, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w,
        _mm256_fmadd_pd(w, c(T[12]), c(T[10])), c(T[8])), c(T[6])), c(T[4])), c(T[2])));
    let s = _mm256_mul_pd(z, xx);
    let r = _mm256_add_pd(yy, _mm256_mul_pd(z, _mm256_add_pd(_mm256_mul_pd(s, _mm256_add_pd(r, v)), yy)));
    let r = _mm256_fmadd_pd(c(T[0]), s, r);
    let ww = _mm256_add_pd(xx, r);
    // Big: sign * (iy - 2 (x - (w^2/(w + iy) - r))).
    let frac = _mm256_sub_pd(_mm256_div_pd(_mm256_mul_pd(ww, ww), _mm256_add_pd(ww, iy)), r);
    let mag = _mm256_sub_pd(iy, _mm256_mul_pd(c(2.0), _mm256_sub_pd(xx, frac)));
    let res_big = _mm256_xor_pd(mag, ysg); // times the sign of y
    // Odd, small: -1/(x + r) carried in two pieces.
    let zz = hi_word(ww);
    let vv = _mm256_sub_pd(r, _mm256_sub_pd(zz, xx));
    let a = _mm256_div_pd(c(-1.0), ww);
    let t = hi_word(a);
    let ss = _mm256_fmadd_pd(t, zz, c(1.0));
    let res_odd = _mm256_fmadd_pd(a, _mm256_fmadd_pd(t, vv, ss), t);
    let small = _mm256_blendv_pd(ww, res_odd, odd);
    Some(_mm256_blendv_pd(small, res_big, big))
}

// ── expm1 (s_expm1.c) ────────────────────────────────────────────────

/// expm1 for |x| <= 700, no range check (callers check).
#[inline(always)]
unsafe fn expm1_core(x: __m256d) -> __m256d {
    let k = _mm256_round_pd(_mm256_mul_pd(x, c(1.442_695_040_888_963_387_00e+00)),
                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let hi = _mm256_fnmadd_pd(k, c(LN2_HI), x);
    let lo = _mm256_mul_pd(k, c(LN2_LO));
    let xr = _mm256_sub_pd(hi, lo);
    let cc = _mm256_sub_pd(_mm256_sub_pd(hi, xr), lo);
    let hfx = _mm256_mul_pd(c(0.5), xr);
    let hxs = _mm256_mul_pd(xr, hfx);
    let r1 = _mm256_fmadd_pd(hxs, _mm256_fmadd_pd(hxs, _mm256_fmadd_pd(hxs, _mm256_fmadd_pd(hxs,
        _mm256_fmadd_pd(hxs, c(-2.010_992_181_836_243_713_26e-07), c(4.008_217_827_329_362_395_52e-06)),
        c(-7.936_507_578_674_879_424_73e-05)), c(1.587_301_587_254_814_601_65e-03)),
        c(-3.333_333_333_333_313_164_28e-02)), c(1.0));
    let t = _mm256_fnmadd_pd(r1, hfx, c(3.0));
    let e = _mm256_mul_pd(hxs, _mm256_div_pd(_mm256_sub_pd(r1, t), _mm256_fnmadd_pd(xr, t, c(6.0))));
    let res_k0 = _mm256_sub_pd(xr, _mm256_fmsub_pd(xr, e, hxs));
    let e2 = _mm256_sub_pd(_mm256_fmsub_pd(xr, _mm256_sub_pd(e, cc), cc), hxs);
    let res_km1 = _mm256_sub_pd(_mm256_mul_pd(c(0.5), _mm256_sub_pd(xr, e2)), c(0.5));
    let k1_neg = _mm256_mul_pd(c(-2.0), _mm256_sub_pd(e2, _mm256_add_pd(xr, c(0.5))));
    let k1_pos = _mm256_fmadd_pd(c(2.0), _mm256_sub_pd(xr, e2), c(1.0));
    let res_k1 = _mm256_blendv_pd(k1_pos, k1_neg, _mm256_cmp_pd(xr, c(-0.25), _CMP_LT_OQ));
    let twok = pow2(k);
    let twomk = pow2(_mm256_sub_pd(c(0.0), k));
    let res_far = _mm256_sub_pd(_mm256_mul_pd(_mm256_sub_pd(c(1.0), _mm256_sub_pd(e2, xr)), twok), c(1.0));
    let res_mid = _mm256_mul_pd(_mm256_sub_pd(_mm256_sub_pd(c(1.0), twomk), _mm256_sub_pd(e2, xr)), twok);
    let res_hi = _mm256_mul_pd(_mm256_add_pd(_mm256_sub_pd(xr, _mm256_add_pd(e2, twomk)), c(1.0)), twok);
    let eq = |v: f64| _mm256_cmp_pd(k, c(v), _CMP_EQ_OQ);
    // Far first, then overwrite with the narrower cases.
    let mut r = res_far;
    let mid = _mm256_and_pd(_mm256_cmp_pd(k, c(2.0), _CMP_GE_OQ), _mm256_cmp_pd(k, c(20.0), _CMP_LT_OQ));
    let hik = _mm256_and_pd(_mm256_cmp_pd(k, c(20.0), _CMP_GE_OQ), _mm256_cmp_pd(k, c(56.0), _CMP_LE_OQ));
    r = _mm256_blendv_pd(r, res_mid, mid);
    r = _mm256_blendv_pd(r, res_hi, hik);
    r = _mm256_blendv_pd(r, res_k1, eq(1.0));
    r = _mm256_blendv_pd(r, res_km1, eq(-1.0));
    _mm256_blendv_pd(r, res_k0, eq(0.0))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn expm1_4(x: __m256d) -> Option<__m256d> {
    if !all_abs_in(x, 1e-12, 700.0) { return None; }
    Some(expm1_core(x))
}

// ── log1p (s_log1p.c) ────────────────────────────────────────────────

#[target_feature(enable = "avx2,fma")]
unsafe fn log1p4(x: __m256d) -> Option<__m256d> {
    let ok = _mm256_and_pd(_mm256_cmp_pd(x, c(-1.0), _CMP_GT_OQ), _mm256_cmp_pd(x, c(9.0e15), _CMP_LT_OQ));
    if _mm256_movemask_pd(ok) != 0xF || !all_abs_in(x, 1e-12, 1e16) { return None; }
    let small = _mm256_and_pd(
        _mm256_cmp_pd(x, c(f64::from_bits(0x3FDA_827A_0000_0000)), _CMP_LT_OQ),
        _mm256_cmp_pd(x, c(-f64::from_bits(0x3FD2_BEC4_0000_0000)), _CMP_GT_OQ));
    // Large lanes: u = 1 + x, its rounding c/u, u = 2^k m with m in [sqrt(1/2), sqrt 2).
    let u = _mm256_add_pd(c(1.0), x);
    let bits = _mm256_castpd_si256(u);
    let e = u52_to_f64(_mm256_srli_epi64(bits, 52));
    let k0 = _mm256_sub_pd(e, c(1023.0));
    let cpos = _mm256_sub_pd(c(1.0), _mm256_sub_pd(u, x));
    let cneg = _mm256_sub_pd(x, _mm256_sub_pd(u, c(1.0)));
    let cc = _mm256_div_pd(_mm256_blendv_pd(cneg, cpos, _mm256_cmp_pd(k0, c(0.0), _CMP_GT_OQ)), u);
    let m = _mm256_castsi256_pd(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi64x(0x000F_FFFF_FFFF_FFFF)),
        _mm256_set1_epi64x(0x3FF0_0000_0000_0000)));
    let up = _mm256_cmp_pd(m, c(std::f64::consts::SQRT_2), _CMP_GT_OQ);
    let m = _mm256_blendv_pd(m, _mm256_mul_pd(m, c(0.5)), up);
    let k0 = _mm256_add_pd(k0, _mm256_and_pd(up, c(1.0)));
    let f = _mm256_blendv_pd(_mm256_sub_pd(m, c(1.0)), x, small);
    let k = _mm256_blendv_pd(k0, c(0.0), small);
    let cc = _mm256_blendv_pd(cc, c(0.0), small);
    let hfsq = _mm256_mul_pd(_mm256_mul_pd(c(0.5), f), f);
    let s = _mm256_div_pd(f, _mm256_add_pd(c(2.0), f));
    let z = _mm256_mul_pd(s, s);
    let r = _mm256_mul_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z,
        _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, c(1.479_819_860_511_658_591e-01), c(1.531_383_769_920_937_332e-01)),
        c(1.818_357_216_161_805_012e-01)), c(2.222_219_843_214_978_396e-01)),
        c(2.857_142_874_366_239_149e-01)), c(3.999_999_999_940_941_908e-01)), c(6.666_666_666_666_735_130e-01)));
    let inner = _mm256_add_pd(_mm256_mul_pd(s, _mm256_add_pd(hfsq, r)), _mm256_fmadd_pd(k, c(LN2_LO), cc));
    let v = _mm256_sub_pd(_mm256_sub_pd(hfsq, inner), f);
    Some(_mm256_fmsub_pd(k, c(LN2_HI), v))
}

macro_rules! slice_fn {
    ($name:ident, $k:ident, $f:expr) => {
        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn $name(x: &[f64], out: &mut [f64]) { drive(x, out, $k, $f) }
    };
}
slice_fn!(atan_slice, atan4, f64::atan);
slice_fn!(asin_slice, asin4, f64::asin);
slice_fn!(tan_slice, tan4, f64::tan);
slice_fn!(expm1_slice, expm1_4, f64::exp_m1);
slice_fn!(log1p_slice, log1p4, f64::ln_1p);
