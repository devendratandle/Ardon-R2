//! sin, cos, acos and the atan core on four doubles a step (AVX2 + FMA): ports of
//! fdlibm's k_sin/k_cos (with its three-part pi/2 reduction), e_acos,
//! s_atan (atan_pos, shared with vmath_more). Same contract as the parent: any group of
//! four with a lane outside the fast range goes to libm.

use super::avx2::{drive, f64_to_i64};
use std::arch::x86_64::*;

#[inline(always)]
pub(super) unsafe fn c(v: f64) -> __m256d { _mm256_set1_pd(v) }

#[inline(always)]
pub(super) unsafe fn abs4(x: __m256d) -> __m256d { _mm256_andnot_pd(c(-0.0), x) }

/// Bits set in every lane where `mask` (an integer-compare result) holds.
#[inline(always)]
unsafe fn as_pd(mask: __m256i) -> __m256d { _mm256_castsi256_pd(mask) }

/// Lanes inside lo <= |x| <= hi (ordered: NaN fails).
#[inline(always)]
pub(super) unsafe fn all_abs_in(x: __m256d, lo: f64, hi: f64) -> bool {
    let a = abs4(x);
    let m = _mm256_and_pd(_mm256_cmp_pd(a, c(lo), _CMP_GE_OQ), _mm256_cmp_pd(a, c(hi), _CMP_LE_OQ));
    _mm256_movemask_pd(m) == 0xF
}

// ── sin / cos ────────────────────────────────────────────────────────
// x = n pi/2 + (y + yt): pi/2 = P1 + P2 + P3 + P3T, each P1..P3 33 bits,
// so n*Pk is exact for |n| < 2^20 (fast range |x| <= 1e6). TwoSum keeps
// the rounding of t - n*P2 in the tail. Then fdlibm's kernels with the
// tail, picked and signed by n mod 4. |x| < 1e-8 goes to libm (keeps
// sin(-0) = -0 and tiny arguments exact).

const INVPIO2: f64 = 6.366_197_723_675_813_824_33e-01;
const P1: f64 = 1.570_796_326_734_125_614_17e+00;
const P2: f64 = 6.077_100_506_303_965_976_60e-11;
const P3: f64 = 2.022_266_248_711_166_455_80e-21;
const P3T: f64 = 8.478_427_660_368_899_569_97e-32;

/// (y, yt, n mod 4) with x - n pi/2 = y + yt.
#[inline(always)]
pub(super) unsafe fn reduce(x: __m256d) -> (__m256d, __m256d, __m256i) {
    let n = _mm256_round_pd(_mm256_mul_pd(x, c(INVPIO2)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let t = _mm256_fnmadd_pd(n, c(P1), x); // exact
    let w = _mm256_mul_pd(n, c(P2));       // exact
    // TwoSum(t, -w): hi + e == t - w exactly.
    let hi = _mm256_sub_pd(t, w);
    let bb = _mm256_sub_pd(hi, t);
    let e = _mm256_add_pd(_mm256_sub_pd(t, _mm256_sub_pd(hi, bb)), _mm256_sub_pd(_mm256_sub_pd(c(0.0), w), bb));
    let lo = _mm256_sub_pd(_mm256_sub_pd(e, _mm256_mul_pd(n, c(P3))), _mm256_mul_pd(n, c(P3T)));
    let y = _mm256_add_pd(hi, lo);
    let yt = _mm256_add_pd(_mm256_sub_pd(hi, y), lo);
    let q = _mm256_and_si256(f64_to_i64(n), _mm256_set1_epi64x(3));
    (y, yt, q)
}

#[inline(always)]
unsafe fn ksin(y: __m256d, yt: __m256d) -> __m256d {
    let z = _mm256_mul_pd(y, y);
    let v = _mm256_mul_pd(z, y);
    let r = _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z,
        c(1.589_690_995_211_550_102_21e-10), c(-2.505_076_025_340_686_341_95e-08)),
        c(2.755_731_370_707_006_767_89e-06)), c(-1.984_126_982_985_794_931_34e-04)),
        c(8.333_333_333_322_489_461_24e-03));
    // y - ((z (yt/2 - v r) - yt) - v S1)
    let a = _mm256_sub_pd(_mm256_mul_pd(c(0.5), yt), _mm256_mul_pd(v, r));
    let b = _mm256_sub_pd(_mm256_mul_pd(z, a), yt);
    _mm256_sub_pd(y, _mm256_sub_pd(b, _mm256_mul_pd(v, c(-1.666_666_666_666_663_243_48e-01))))
}

#[inline(always)]
unsafe fn kcos(y: __m256d, yt: __m256d) -> __m256d {
    let z = _mm256_mul_pd(y, y);
    let r = _mm256_mul_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z,
        _mm256_fmadd_pd(z, c(-1.135_964_755_778_819_482_65e-11), c(2.087_572_321_298_174_827_90e-09)),
        c(-2.755_731_435_139_066_330_35e-07)), c(2.480_158_728_947_672_941_78e-05)),
        c(-1.388_888_888_887_410_957_49e-03)), c(4.166_666_666_666_660_190_37e-02)));
    // qx: 0 below 0.3, 0.28125 above 0.78125, else |y|/4 with the low word cleared.
    let ay = abs4(y);
    let trunc = _mm256_and_pd(ay, _mm256_castsi256_pd(_mm256_set1_epi64x(0xFFFF_FFFF_0000_0000u64 as i64)));
    let mid = _mm256_mul_pd(trunc, c(0.25));
    let qx = _mm256_blendv_pd(mid, c(0.281_25), _mm256_cmp_pd(ay, c(0.781_25), _CMP_GT_OQ));
    let qx = _mm256_blendv_pd(qx, c(0.0), _mm256_cmp_pd(ay, c(0.3), _CMP_LT_OQ));
    let hz = _mm256_sub_pd(_mm256_mul_pd(c(0.5), z), qx);
    let a = _mm256_sub_pd(c(1.0), qx);
    _mm256_sub_pd(a, _mm256_sub_pd(hz, _mm256_sub_pd(_mm256_mul_pd(z, r), _mm256_mul_pd(y, yt))))
}

/// sin when `cos_shift` is 0, cos when it is 1 (cos x = sin(x + pi/2)).
#[inline(always)]
unsafe fn sincos4(x: __m256d, cos_shift: i64) -> Option<__m256d> {
    if !all_abs_in(x, 1e-8, 1e6) { return None; }
    let (y, yt, q) = reduce(x);
    let q = _mm256_and_si256(_mm256_add_epi64(q, _mm256_set1_epi64x(cos_shift)), _mm256_set1_epi64x(3));
    let s = ksin(y, yt);
    let co = kcos(y, yt);
    let one = _mm256_set1_epi64x(1);
    let swap = as_pd(_mm256_cmpeq_epi64(_mm256_and_si256(q, one), one));
    let two = _mm256_set1_epi64x(2);
    let neg = as_pd(_mm256_cmpeq_epi64(_mm256_and_si256(q, two), two));
    let v = _mm256_blendv_pd(s, co, swap);
    Some(_mm256_xor_pd(v, _mm256_and_pd(neg, c(-0.0))))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn sin4(x: __m256d) -> Option<__m256d> { sincos4(x, 0) }
#[target_feature(enable = "avx2,fma")]
unsafe fn cos4(x: __m256d) -> Option<__m256d> { sincos4(x, 1) }

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sin_slice(x: &[f64], out: &mut [f64]) { drive(x, out, sin4, crate::smath::sin) }
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn cos_slice(x: &[f64], out: &mut [f64]) { drive(x, out, cos4, crate::smath::cos) }

// ── acos ─────────────────────────────────────────────────────────────
// fdlibm e_acos.c: |x| < 0.5, x <= -0.5 and x >= 0.5 computed together,
// blended. |x| >= 1 and NaN go to libm.

pub(super) const PIO2_HI: f64 = 1.570_796_326_794_896_558_00e+00;
pub(super) const PIO2_LO: f64 = 6.123_233_995_736_766_035_87e-17;
const PI: f64 = 3.141_592_653_589_793_116_00e+00;

#[inline(always)]
pub(super) unsafe fn acos_r(z: __m256d) -> __m256d {
    let p = _mm256_mul_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z,
        _mm256_fmadd_pd(z, c(3.479_331_075_960_211_675_70e-05), c(7.915_349_942_898_145_321_76e-04)),
        c(-4.005_553_450_067_941_140_27e-02)), c(2.012_125_321_348_629_258_81e-01)),
        c(-3.255_658_186_224_009_154_05e-01)), c(1.666_666_666_666_666_574_15e-01)));
    let q = _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z, _mm256_fmadd_pd(z,
        c(7.703_815_055_590_193_527_91e-02), c(-6.882_839_716_054_532_930_30e-01)),
        c(2.020_945_760_233_505_694_71e+00)), c(-2.403_394_911_734_414_218_78e+00)), c(1.0));
    _mm256_div_pd(p, q)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn acos4(x: __m256d) -> Option<__m256d> {
    let a = abs4(x);
    if _mm256_movemask_pd(_mm256_cmp_pd(a, c(1.0), _CMP_LT_OQ)) != 0xF { return None; }
    let small = _mm256_cmp_pd(a, c(0.5), _CMP_LT_OQ);
    let z = _mm256_blendv_pd(_mm256_mul_pd(_mm256_sub_pd(c(1.0), a), c(0.5)), _mm256_mul_pd(x, x), small);
    let r = acos_r(z);
    let s = _mm256_sqrt_pd(z);
    let res_a = _mm256_sub_pd(c(PIO2_HI), _mm256_sub_pd(x, _mm256_sub_pd(c(PIO2_LO), _mm256_mul_pd(x, r))));
    let w_b = _mm256_sub_pd(_mm256_mul_pd(r, s), c(PIO2_LO));
    let res_b = _mm256_sub_pd(c(PI), _mm256_mul_pd(c(2.0), _mm256_add_pd(s, w_b)));
    let df = _mm256_and_pd(s, _mm256_castsi256_pd(_mm256_set1_epi64x(0xFFFF_FFFF_0000_0000u64 as i64)));
    let cc = _mm256_div_pd(_mm256_sub_pd(z, _mm256_mul_pd(df, df)), _mm256_add_pd(s, df));
    let w_c = _mm256_add_pd(_mm256_mul_pd(r, s), cc);
    let res_c = _mm256_mul_pd(c(2.0), _mm256_add_pd(df, w_c));
    let neg = _mm256_cmp_pd(x, c(0.0), _CMP_LT_OQ);
    let big = _mm256_blendv_pd(res_c, res_b, neg);
    Some(_mm256_blendv_pd(big, res_a, small))
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn acos_slice(x: &[f64], out: &mut [f64]) { drive(x, out, acos4, crate::smath::acos) }

// ── atan core ────────────────────────────────────────────────────────
// fdlibm s_atan.c on t > 0 (four breakpoints, one division after the
// operands are blended). atan2 itself is the double-double kernel in
// vmath_dd.rs.

const ATAN_HI: [f64; 4] = [4.636_476_090_008_060_935_15e-01, 7.853_981_633_974_482_789_99e-01,
    9.827_937_232_473_290_540_82e-01, 1.570_796_326_794_896_558_00e+00];
const ATAN_LO: [f64; 4] = [2.269_877_745_296_168_709_24e-17, 3.061_616_997_868_383_017_93e-17,
    1.390_331_103_123_099_845_16e-17, 6.123_233_995_736_766_035_87e-17];
const AT: [f64; 11] = [3.333_333_333_333_293_180_27e-01, -1.999_999_999_987_648_324_76e-01,
    1.428_571_427_250_346_637_11e-01, -1.111_111_040_546_235_578_80e-01,
    9.090_887_133_436_506_561_96e-02, -7.691_876_205_044_829_994_95e-02,
    6.661_073_137_387_531_206_69e-02, -5.833_570_133_790_573_486_45e-02,
    4.976_877_994_615_932_360_17e-02, -3.653_157_274_421_691_552_70e-02,
    1.628_582_011_536_578_236_23e-02];

/// atan(t) for t > 0 (fdlibm s_atan.c).
#[inline(always)]
pub(super) unsafe fn atan_pos(t: __m256d, corr: __m256d) -> __m256d {
    let lt = |b: f64| _mm256_cmp_pd(t, c(b), _CMP_LT_OQ);
    let (c0, c1, c2, c3) = (lt(0.4375), lt(0.6875), lt(1.1875), lt(2.4375));
    let one = c(1.0);
    // id 3 first, then overwrite downwards.
    let mut num = c(-1.0);
    let mut den = t;
    let mut hi = c(ATAN_HI[3]);
    let mut lo = c(ATAN_LO[3]);
    let pick = |m: __m256d, a: &mut __m256d, v: __m256d| *a = _mm256_blendv_pd(*a, v, m);
    pick(c3, &mut num, _mm256_sub_pd(t, c(1.5)));
    pick(c3, &mut den, _mm256_add_pd(one, _mm256_mul_pd(c(1.5), t)));
    pick(c3, &mut hi, c(ATAN_HI[2])); pick(c3, &mut lo, c(ATAN_LO[2]));
    pick(c2, &mut num, _mm256_sub_pd(t, one));
    pick(c2, &mut den, _mm256_add_pd(t, one));
    pick(c2, &mut hi, c(ATAN_HI[1])); pick(c2, &mut lo, c(ATAN_LO[1]));
    pick(c1, &mut num, _mm256_sub_pd(_mm256_mul_pd(c(2.0), t), one));
    pick(c1, &mut den, _mm256_add_pd(c(2.0), t));
    pick(c1, &mut hi, c(ATAN_HI[0])); pick(c1, &mut lo, c(ATAN_LO[0]));
    pick(c0, &mut num, t);
    pick(c0, &mut den, one);
    pick(c0, &mut hi, c(0.0)); pick(c0, &mut lo, c(0.0));
    let x = _mm256_div_pd(num, den);
    let z = _mm256_mul_pd(x, x);
    let w = _mm256_mul_pd(z, z);
    let s1 = _mm256_mul_pd(z, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w,
        _mm256_fmadd_pd(w, c(AT[10]), c(AT[8])), c(AT[6])), c(AT[4])), c(AT[2])), c(AT[0])));
    let s2 = _mm256_mul_pd(w, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w, _mm256_fmadd_pd(w,
        _mm256_fmadd_pd(w, c(AT[9]), c(AT[7])), c(AT[5])), c(AT[3])), c(AT[1])));
    // hi - (((x (s1 + s2) - lo) - corr) - x); corr carries what the caller
    // knows t is off by, times atan'(t). With hi = lo = corr = 0: x - x (s1 + s2).
    let xs = _mm256_sub_pd(_mm256_sub_pd(_mm256_mul_pd(x, _mm256_add_pd(s1, s2)), lo), corr);
    _mm256_sub_pd(hi, _mm256_sub_pd(xs, x))
}


#[cfg(test)]
pub(super) unsafe fn sin4_pub(x: __m256d) -> Option<__m256d> { sin4(x) }
#[cfg(test)]
pub(super) unsafe fn acos4_pub(x: __m256d) -> Option<__m256d> { acos4(x) }
