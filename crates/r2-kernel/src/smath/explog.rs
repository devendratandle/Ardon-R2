#![allow(clippy::approx_constant, clippy::excessive_precision)] // fdlibm split constants, exact on purpose
//! exp, log2, log10, expm1 (ln and log1p: logtab.rs). exp is table-driven,
//! the scalar form of tab_avx2.rs exp4; log2 and log10 are FreeBSD's
//! e_log2.c / e_log10.c on the same reduction.

use super::pow::{exp_finish, exp_parts, tables};
use super::Madd;

const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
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
// x = (128 e + j) ln2/128 + r, |r| <= ln2/256: e^x = 2^e 2^(j/128) e^r, the
// middle factor from the table (pow.rs), e^r - 1 by its series to r^5
// (truncation below 2^-60). The scale enters as an integer add on the
// table's bits. tab_avx2.rs exp4 is the same steps four lanes wide.

#[inline(always)]
pub(crate) fn exp<M: Madd>(x: f64) -> f64 {
    let normal = (-708.0..=709.0).contains(&x); // 2^e stays normal and finite
    if !normal {
        if x.is_nan() { return x + x; }
        if x > O_THRESHOLD { return f64::INFINITY; }
        if x < U_THRESHOLD { return 0.0; }
    }
    let (sb, tmp, k) = exp_parts::<M, false>(x, 0.0, tables());
    exp_finish::<M>(sb, tmp, k, normal)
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

// ── expm1 (s_expm1.c): vmath_more.rs one lane wide ─────────────────────

#[inline(always)]
pub(crate) fn expm1<M: Madd>(x: f64) -> f64 {
    let ax = x.abs();
    if !(ax >= f64::EPSILON * f64::EPSILON / 4.0) { return if x.is_nan() { x + x } else { x }; } // |x| < 2^-54, ±0
    if x > 700.0 { return exp::<M>(x); } // e^x - 1 rounds to e^x there (Inf above 709.78)
    if x < -40.0 { return -1.0; } // e^x below half an ulp of 1
    let k = nearest(x * 1.442_695_040_888_963_387_00e+00);
    let hi = M::fma(-k, LN2_HI, x);
    let lo = k * LN2_LO;
    let xr = hi - lo;
    let cc = (hi - xr) - lo;
    let hfx = 0.5 * xr;
    let hxs = xr * hfx;
    let r1 = M::fma(hxs, M::fma(hxs, M::fma(hxs, M::fma(hxs,
        M::fma(hxs, -2.010_992_181_836_243_713_26e-07, 4.008_217_827_329_362_395_52e-06),
        -7.936_507_578_674_879_424_73e-05), 1.587_301_587_254_814_601_65e-03),
        -3.333_333_333_333_313_164_28e-02), 1.0);
    let t = M::fma(-r1, hfx, 3.0);
    let e = hxs * ((r1 - t) / M::fma(-xr, t, 6.0));
    if k == 0.0 { return xr - M::fma(xr, e, -hxs); }
    let e2 = M::fma(xr, e - cc, -cc) - hxs;
    if k == -1.0 { return 0.5 * (xr - e2) - 0.5; }
    if k == 1.0 {
        return if xr < -0.25 { -2.0 * (e2 - (xr + 0.5)) } else { M::fma(2.0, xr - e2, 1.0) };
    }
    let ki = k as i64;
    let twok = pow2(ki);
    if (2..20).contains(&ki) { return ((1.0 - pow2(-ki)) - (e2 - xr)) * twok; }
    if (20..=56).contains(&ki) { return ((xr - (e2 + pow2(-ki))) + 1.0) * twok; }
    (1.0 - (e2 - xr)) * twok - 1.0
}

