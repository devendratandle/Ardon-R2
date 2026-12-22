#![allow(clippy::approx_constant)] // fdlibm-style split constants (pi/2 as hi + lo, ...), exact on purpose
//! Scalar Math-group functions the system libm does not give R directly:
//! inverse hyperbolics (double-double argument + log1p, see below), R's exact
//! `cospi`/`sinpi`/`tanpi` (nmath/cospi.c), and `digamma`/`trigamma`
//! (recurrence up to x >= 10, then the asymptotic series; reflection for
//! negative x).

use std::f64::consts::PI;

#[cfg(test)]
const LN2: f64 = 6.931_471_805_599_452_862_27e-01;

// Inverse hyperbolics, built here: the argument is formed exactly in
// double-double and passed to a double-double log1p (dd.rs), so only the
// final rounding is inexact. Never use Rust std's `f64::acosh` /
// `f64::atanh`: their naive formulas measured 598,322 and 139 ulp near 1.

const TWO28: f64 = 268_435_456.0;

use crate::dd::{self, d, Dd};
use crate::smath;

/// ln(x) + ln 2 for large x, rounded once.
fn ln_plus_ln2(x: f64) -> f64 {
    // ln x = log1p(x - 1) is fine in double-double for any positive x.
    dd::round(dd::add(dd::log1p(dd::add(d(x), d(-1.0))), dd::LN2))
}

pub fn asinh(x: f64) -> f64 {
    if !x.is_finite() { return x + x; }
    let a = x.abs();
    if a < 1.0 / TWO28 { return x; }
    let w = if a > TWO28 {
        ln_plus_ln2(a)
    } else {
        // asinh a = log1p(a + a^2 / (1 + sqrt(1 + a^2)))
        let q = dd::two_prod(a, a);
        let r = dd::sqrt(dd::add(d(1.0), q));
        let u = dd::add(d(a), dd::div(q, dd::add(d(1.0), r)));
        dd::round(dd::log1p(u))
    };
    w.copysign(x)
}

pub fn acosh(x: f64) -> f64 {
    if x.is_nan() { return x; }
    if x < 1.0 { return f64::NAN; }
    if x == 1.0 { return 0.0; }
    if x.is_infinite() { return x; }
    if x > TWO28 { return ln_plus_ln2(x); }
    // acosh x = log1p(t + sqrt(2t + t^2)), t = x - 1 (exact below 2^53).
    let t = x - 1.0;
    let inner = dd::add(dd::two_prod(t, t), d(2.0 * t));
    let u = dd::add(d(t), dd::sqrt(inner));
    dd::round(dd::log1p(u))
}

pub fn atanh(x: f64) -> f64 {
    if x.is_nan() { return x; }
    let a = x.abs();
    if a > 1.0 { return f64::NAN; }
    if a == 1.0 { return f64::INFINITY.copysign(x); }
    if a < 1.0 / TWO28 { return x; }
    // atanh a = log1p(2a / (1 - a)) / 2, with 1 - a held exactly.
    let u: Dd = dd::div(d(2.0 * a), dd::two_sum(1.0, -a));
    (0.5 * dd::round(dd::log1p(u))).copysign(x)
}

/// cos(pi x), exact at multiples of 1/2 (R's nmath/cospi.c).
pub fn cospi(x: f64) -> f64 {
    if x.is_nan() { return x; }
    if !x.is_finite() { return f64::NAN; }
    let x = x.abs() % 2.0;
    if x % 1.0 == 0.5 { return 0.0; }
    if x == 1.0 { return -1.0; }
    if x == 0.0 { return 1.0; }
    smath::cos(PI * x)
}

/// sin(pi x), exact at multiples of 1/2.
pub fn sinpi(x: f64) -> f64 {
    if x.is_nan() { return x; }
    if !x.is_finite() { return f64::NAN; }
    let mut x = x % 2.0;
    if x <= -1.0 { x += 2.0; } else if x > 1.0 { x -= 2.0; }
    if x == 0.0 || x == 1.0 { return 0.0; }
    if x == 0.5 { return 1.0; }
    if x == -0.5 { return -1.0; }
    smath::sin(PI * x)
}

/// tan(pi x), exact at multiples of 1/4; NaN at odd multiples of 1/2.
pub fn tanpi(x: f64) -> f64 {
    if x.is_nan() { return x; }
    if !x.is_finite() { return f64::NAN; }
    let mut x = x % 1.0;
    if x <= -0.5 { x += 1.0; } else if x > 0.5 { x -= 1.0; }
    if x == 0.0 { 0.0 } else if x == 0.5 { f64::NAN } else if x == 0.25 { 1.0 }
    else if x == -0.25 { -1.0 } else { smath::tan(PI * x) }
}

/// psi(x) = d/dx log Gamma(x). NaN at the poles 0, -1, -2, ...
pub fn digamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY { return x; }
    if x == f64::NEG_INFINITY || (x <= 0.0 && x == x.floor()) { return f64::NAN; }
    if x < 0.0 {
        // psi(x) = psi(1 - x) - pi cot(pi x)
        // cot via cospi/sinpi: tanpi is NaN at odd halves, where cot is 0.
        return digamma(1.0 - x) - PI * cospi(x) / sinpi(x);
    }
    let (mut x, mut r) = (x, 0.0);
    while x < 10.0 { r -= 1.0 / x; x += 1.0; }
    let x2 = 1.0 / (x * x);
    let tail = x2 * (1.0 / 12.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 252.0 - x2 * (1.0 / 240.0
        - x2 * (1.0 / 132.0 - x2 * (691.0 / 32_760.0 - x2 / 12.0))))));
    r + (smath::ln(x) - 0.5 / x - tail)
}

/// psi'(x). +Inf at the poles 0, -1, -2, ...
pub fn trigamma(x: f64) -> f64 {
    if x.is_nan() { return x; }
    if x == f64::INFINITY { return 0.0; }
    if x == f64::NEG_INFINITY { return f64::NAN; }
    if x <= 0.0 && x == x.floor() { return f64::INFINITY; }
    if x < 0.0 {
        // psi'(x) = -psi'(1 - x) + pi^2 / sin^2(pi x)
        let s = sinpi(x);
        return -trigamma(1.0 - x) + PI * PI / (s * s);
    }
    let (mut x, mut r) = (x, 0.0);
    while x < 10.0 { r += 1.0 / (x * x); x += 1.0; }
    let ix = 1.0 / x;
    let x2 = ix * ix;
    let series = ix * x2 * (1.0 / 6.0 - x2 * (1.0 / 30.0 - x2 * (1.0 / 42.0 - x2 * (1.0 / 30.0
        - x2 * (5.0 / 66.0 - x2 * (691.0 / 2730.0 - x2 * 7.0 / 6.0))))));
    r + (ix + 0.5 * x2 + series)
}

/// R's `round(x, digits)` (nmath/fround.c, R >= 4.0.0): of the two decimal
/// candidates floor(x 10^d)/10^d and ceil(x 10^d)/10^d, the one nearer to
/// the DOUBLE x, ties to the even last digit. So round(2.675, 2) is 2.67:
/// the double 2.675 is 2.67499999999999982..., and multiplying by 100 and
/// rounding (the old way) rounds the product, not x.
pub fn fround(x: f64, digits: f64) -> f64 {
    const MAX_DIGITS: f64 = 308.0;
    if x.is_nan() || digits.is_nan() { return x + digits; }
    if !x.is_finite() || digits > MAX_DIGITS + 15.0 || x == 0.0 { return x; }
    if digits < -MAX_DIGITS { return 0.0; }
    if digits == 0.0 { return x.round_ties_even(); }
    let dig = (digits + 0.5).floor() as i32;
    let (sgn, x) = if x < 0.0 { (-1.0, -x) } else { (1.0, x) };
    // logb(x): the binary exponent; M_LOG10_2 = log10(2)
    let logb = smath::log2(x).floor();
    if dig as f64 + (logb + 0.5) * std::f64::consts::LOG10_2 > 15.0 { return sgn * x; }
    let (i10, xd, xu) = if dig as f64 <= MAX_DIGITS {
        let pow10 = powi10(dig);
        let x10 = pow10 * x;
        let i10 = x10.floor();
        (i10, i10 / pow10, x10.ceil() / pow10)
    } else {
        let p10 = powi10(dig - MAX_DIGITS as i32);
        let pow10 = powi10(MAX_DIGITS as i32);
        let x10 = (pow10 * x) * p10;
        let i10 = x10.floor();
        (i10, i10 / pow10 / p10, x10.ceil() / pow10 / p10)
    };
    let (du, dd) = (xu - x, x - xd);
    sgn * if du < dd || (du == dd && i10 % 2.0 == 1.0) { xu } else { xd }
}

/// R_pow_di(10, n): repeated squaring, as R does (exact for |n| <= 22).
fn powi10(n: i32) -> f64 {
    let (mut x, mut k, mut r) = (10.0_f64, n.unsigned_abs(), 1.0_f64);
    while k > 0 {
        if k & 1 == 1 { r *= x; }
        k >>= 1;
        if k > 0 { x *= x; }
    }
    if n < 0 { 1.0 / r } else { r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fround_is_r4() {
        assert_eq!(fround(2.675, 2.0), 2.67);
        assert_eq!(fround(0.15, 1.0), 0.1);   // 0.1499999999999999944...
        assert_eq!(fround(0.25, 1.0), 0.2);   // exact tie: even
        assert_eq!(fround(0.35, 1.0), 0.3);   // 0.34999999999999997779...
        assert_eq!(fround(-2.5, 0.0), -2.0);
        assert_eq!(fround(1234.5678, -2.0), 1200.0);
        assert_eq!(fround(1e300, 2.0), 1e300);
        assert!(fround(f64::NAN, 1.0).is_nan());
    }

    #[test]
    fn exact_points() {
        assert_eq!(cospi(0.5), 0.0);
        assert_eq!(cospi(1.0), -1.0);
        assert_eq!(cospi(-3.0), -1.0);
        assert_eq!(sinpi(1.0), 0.0);
        assert_eq!(sinpi(-0.5), -1.0);
        assert_eq!(sinpi(2.5), 1.0);
        assert_eq!(tanpi(0.25), 1.0);
        assert!(tanpi(0.5).is_nan());
        assert_eq!(acosh(1.0), 0.0);
        assert_eq!(atanh(1.0), f64::INFINITY);
        assert!(atanh(1.5).is_nan());
        assert!(cospi(f64::INFINITY).is_nan());
    }

    #[test]
    fn digamma_known_values() {
        // psi(1) = -gamma (Euler-Mascheroni); psi(1/2) = -gamma - 2 ln 2.
        let g = 0.577_215_664_901_532_860_6;
        assert!((digamma(1.0) + g).abs() < 1e-15);
        assert!((digamma(0.5) + g + 2.0 * LN2).abs() < 1e-15);
        // psi'(1) = pi^2/6; psi'(1/2) = pi^2/2.
        assert!((trigamma(1.0) - PI * PI / 6.0).abs() < 1e-14);
        assert!((trigamma(0.5) - PI * PI / 2.0).abs() < 1e-14);
        assert!(digamma(0.0).is_nan() && digamma(-2.0).is_nan());
        assert_eq!(trigamma(-1.0), f64::INFINITY);
        // Reflection agrees with the recurrence: psi(x+1) = psi(x) + 1/x.
        for &x in &[-2.5, -0.3, 0.2, 3.7] {
            assert!((digamma(x + 1.0) - digamma(x) - 1.0 / x).abs() < 1e-12, "x = {x}");
        }
    }
}
