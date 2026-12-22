#![allow(clippy::approx_constant, clippy::excessive_precision)] // fdlibm split constants, exact on purpose
//! exp, ln, log2, log10. exp and ln are the vector kernels' algorithms
//! (vmath.rs exp4 / ln4) one lane wide; log2 and log10 are FreeBSD's
//! e_log2.c / e_log10.c on the same reduction.

use super::Madd;

const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
const LOG2E: f64 = std::f64::consts::LOG2_E;
/// Above this exp overflows; below `U_THRESHOLD` it rounds to 0.
const O_THRESHOLD: f64 = 7.097_827_128_933_839_730_96e+02;
const U_THRESHOLD: f64 = -7.451_332_191_019_411_084_20e+02;
const TWO54: f64 = 18_014_398_509_481_984.0;

/// Nearest integer, ties to even, |t| < 2^51 (no library call).
#[inline(always)]
fn nearest(t: f64) -> f64 { const M: f64 = 6_755_399_441_055_744.0; (t + M) - M }

/// 2^k, k in the normal exponent range.
#[inline(always)]
fn pow2(k: i64) -> f64 { f64::from_bits(((k + 1023) as u64) << 52) }

// ── exp ──────────────────────────────────────────────────────────────

/// exp(r) for x = k ln2 + r, and k (|x| <= ~746).
#[inline(always)]
fn exp_reduced<M: Madd>(x: f64) -> (f64, i64) {
    let k = nearest(x * LOG2E);
    let r = M::fma(-k, LN2_HI, x);
    let r = M::fma(-k, LN2_LO, r);
    // 1/n! for n = 13 down to 2.
    const C: [f64; 12] = [
        1.0 / 6_227_020_800.0, 1.0 / 479_001_600.0, 1.0 / 39_916_800.0,
        1.0 / 3_628_800.0, 1.0 / 362_880.0, 1.0 / 40_320.0, 1.0 / 5_040.0,
        1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5,
    ];
    let mut p = C[0];
    for &c in &C[1..] { p = M::fma(p, r, c); }
    let y = M::fma(p, r * r, r);
    (1.0 + y, k as i64)
}

#[inline(always)]
pub(crate) fn exp<M: Madd>(x: f64) -> f64 {
    if (-708.0..=709.0).contains(&x) {
        let (er, k) = exp_reduced::<M>(x);
        return er * pow2(k);
    }
    if x.is_nan() { return x + x; }
    if x > O_THRESHOLD { return f64::INFINITY; }
    if x < U_THRESHOLD { return 0.0; }
    let (er, k) = exp_reduced::<M>(x);
    if k > 0 {
        er * pow2(k - 1) * 2.0
    } else {
        // Subnormal result: er 2^(k+1000) is exact, the last product rounds once.
        er * pow2(k + 1000) * pow2(-1000)
    }
}

// ── logarithms ───────────────────────────────────────────────────────

const LG: [f64; 7] = [
    6.666_666_666_666_735_130e-01, 3.999_999_999_940_941_908e-01, 2.857_142_874_366_239_149e-01,
    2.222_219_843_214_978_396e-01, 1.818_357_216_161_805_012e-01, 1.531_383_769_920_937_332e-01,
    1.479_819_860_511_658_591e-01,
];

/// The answer for x outside the positive normal range, or None.
#[inline(always)]
fn log_special(x: f64) -> Option<f64> {
    if x.is_nan() { return Some(x + x); }
    if x == 0.0 { return Some(f64::NEG_INFINITY); }
    if x < 0.0 { return Some(f64::NAN); }
    if x == f64::INFINITY { return Some(x); }
    None
}

/// x = 2^k m, m in [sqrt(1/2), sqrt 2): (f = m - 1, k). x positive, finite.
#[inline(always)]
fn split(x: f64) -> (f64, f64) {
    let (x, k0) = if x < f64::MIN_POSITIVE { (x * TWO54, -54.0) } else { (x, 0.0) };
    let bits = x.to_bits();
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    let mut k = ((bits >> 52) as f64 - 1023.0) + k0;
    let m = if m > std::f64::consts::SQRT_2 { k += 1.0; m * 0.5 } else { m };
    (m - 1.0, k)
}

/// (s, hfsq, R): s = f/(2+f), hfsq = f^2/2, R the fdlibm polynomial in s^2.
#[inline(always)]
fn log_poly<M: Madd>(f: f64) -> (f64, f64, f64) {
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * M::fma(w, M::fma(w, LG[5], LG[3]), LG[1]);
    let t2 = z * M::fma(w, M::fma(w, M::fma(w, LG[6], LG[4]), LG[2]), LG[0]);
    (s, (0.5 * f) * f, t2 + t1)
}

#[inline(always)]
pub(crate) fn ln<M: Madd>(x: f64) -> f64 {
    if let Some(v) = log_special(x) { return v; }
    let (f, k) = split(x);
    let (s, hfsq, r) = log_poly::<M>(f);
    let inner = M::fma(k, LN2_LO, s * (hfsq + r));
    let v = (hfsq - inner) - f;
    M::fma(k, LN2_HI, -v)
}

/// log(1 + f) as hi + lo with hi's low 32 bits zero (e_log2.c).
#[inline(always)]
fn log1p_hi_lo<M: Madd>(f: f64) -> (f64, f64) {
    let (s, hfsq, r) = log_poly::<M>(f);
    let r = s * (hfsq + r);
    let hi = f64::from_bits((f - hfsq).to_bits() & 0xFFFF_FFFF_0000_0000);
    (hi, (f - hi) - hfsq + r)
}

#[inline(always)]
pub(crate) fn log2<M: Madd>(x: f64) -> f64 {
    const IVLN2HI: f64 = 1.442_695_040_721_446_275_71e+00;
    const IVLN2LO: f64 = 1.675_171_316_488_651_183_53e-10;
    if let Some(v) = log_special(x) { return v; }
    let (f, y) = split(x);
    let (hi, lo) = log1p_hi_lo::<M>(f);
    let val_hi = hi * IVLN2HI;
    let mut val_lo = (lo + hi) * IVLN2LO + lo * IVLN2HI;
    let w = y + val_hi;
    val_lo += (y - w) + val_hi;
    val_lo + w
}

#[inline(always)]
pub(crate) fn log10<M: Madd>(x: f64) -> f64 {
    const IVLN10HI: f64 = 4.342_944_818_781_688_809_39e-01;
    const IVLN10LO: f64 = 2.508_294_671_164_527_522_98e-11;
    const LOG10_2HI: f64 = 3.010_299_956_636_117_713_06e-01;
    const LOG10_2LO: f64 = 3.694_239_077_158_930_786_16e-13;
    if let Some(v) = log_special(x) { return v; }
    let (f, y) = split(x);
    let (hi, lo) = log1p_hi_lo::<M>(f);
    let val_hi = hi * IVLN10HI;
    let y2 = y * LOG10_2HI;
    let mut val_lo = y * LOG10_2LO + (lo + hi) * IVLN10LO + lo * IVLN10HI;
    let w = y2 + val_hi;
    val_lo += (y2 - w) + val_hi;
    val_lo + w
}
