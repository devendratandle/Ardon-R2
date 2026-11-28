#![allow(clippy::approx_constant)] // fdlibm-style split constants (pi/2 as hi + lo, ...), exact on purpose
//! sinh, cosh, tanh and atan2 built here instead of called from the system
//! maths library: each forms its result in double-double (dd.rs) and rounds
//! once, so results are near the correctly rounded double and the same on
//! every platform. Special values follow C99 Annex F (what R gets from libm).

use crate::dd::{self, d, Dd};
use std::f64::consts::FRAC_PI_2;

const TWO_M28: f64 = 3.725_290_298_461_914e-9; // 2^-28
/// Largest x with cosh(x) and |sinh(x)| finite.
const HYP_MAX: f64 = 710.475_860_073_943_9;
const TWO_60: f64 = 1_152_921_504_606_846_976.0;
const TWO_M60: f64 = 1.0 / TWO_60;
const TWO_600: f64 = f64::from_bits((1023 + 600) << 52);
const TWO_M600: f64 = f64::from_bits((1023 - 600) << 52);

/// exp(a) / 2 for 0 <= a <= HYP_MAX, rounded once; e^(a/2) squared keeps
/// the intermediate finite past 709.78.
fn half_exp(a: f64) -> f64 {
    if a <= 709.0 { return dd::round(dd::scale(dd::exp(a), -1)); }
    let e = dd::exp(0.5 * a);
    // (e/2)^2 * 2: the exact-product split of e itself overflows near the
    // top of the range; doubling the rounded quarter is exact (or Inf).
    let h = dd::scale(e, -1);
    dd::round(dd::mul(h, h)) * 2.0
}

pub fn sinh(x: f64) -> f64 {
    if !x.is_finite() { return x; }
    let a = x.abs();
    if a < TWO_M28 { return x; }
    let v = if a <= 22.0 {
        // (e^a - e^-a)/2 = (m + m/(m+1))/2 with m = e^a - 1: no cancellation.
        let m = dd::expm1(a);
        dd::round(dd::scale(dd::add(m, dd::div(m, dd::add(m, d(1.0)))), -1))
    } else if a <= HYP_MAX {
        half_exp(a)
    } else {
        f64::INFINITY
    };
    v.copysign(x)
}

pub fn cosh(x: f64) -> f64 {
    if x.is_nan() { return x; }
    let a = x.abs();
    if a.is_infinite() || a > HYP_MAX { return f64::INFINITY; }
    if a <= 22.0 {
        let e = dd::exp(a);
        return dd::round(dd::scale(dd::add(e, dd::div(d(1.0), e)), -1));
    }
    half_exp(a)
}

pub fn tanh(x: f64) -> f64 {
    if x.is_nan() { return x; }
    let a = x.abs();
    if a < TWO_M28 { return x; }
    if a >= 22.0 { return 1.0f64.copysign(x); } // 1 - 2e^-44 rounds to 1
    // tanh a = m / (m + 2), m = e^(2a) - 1.
    let m = dd::expm1(2.0 * a);
    dd::round(dd::div(m, dd::add(m, d(2.0)))).copysign(x)
}

const PI: Dd = Dd { hi: 3.141_592_653_589_793_116_00e+00, lo: 1.224_646_799_147_353_177_2e-16 };
const ATAN_HI: [Dd; 4] = [
    Dd { hi: 4.636_476_090_008_060_935_15e-01, lo: 2.269_877_745_296_168_709_24e-17 },
    Dd { hi: 7.853_981_633_974_482_789_99e-01, lo: 3.061_616_997_868_383_017_93e-17 },
    Dd { hi: 9.827_937_232_473_290_540_82e-01, lo: 1.390_331_103_123_099_845_16e-17 },
    Dd { hi: 1.570_796_326_794_896_558_00e+00, lo: 6.123_233_995_736_766_035_87e-17 },
];

/// atan(t), t >= 0, as a double-double: fdlibm's four breakpoints reduce t
/// to |u| < 0.44, then atan(u) = u + u z Q(z), z = u^2, with u in
/// double-double and the series tail (under 7% of u) in double.
fn atan_dd(t: Dd) -> Dd {
    let th = t.hi;
    let (base, u) = if th < 0.4375 {
        (None, t)
    } else if th < 0.6875 {
        (Some(0), dd::div(dd::sub(dd::scale(t, 1), d(1.0)), dd::add(d(2.0), t)))
    } else if th < 1.1875 {
        (Some(1), dd::div(dd::sub(t, d(1.0)), dd::add(t, d(1.0))))
    } else if th < 2.4375 {
        (Some(2), dd::div(dd::sub(t, d(1.5)), dd::add(d(1.0), dd::mul(d(1.5), t))))
    } else {
        (Some(3), dd::div(d(-1.0), t))
    };
    let z = u.hi * u.hi;
    // Q(z) = -1/3 + z/5 - z^2/7 + ...: z <= 0.19, 30 terms reach 1e-21.
    let mut q = 0.0;
    for n in (1..=30).rev() {
        let c = dd::INV_ODD[n];
        q = q * z + if n % 2 == 1 { -c } else { c };
    }
    let at = dd::add(u, d(u.hi * z * q));
    match base { Some(i) => dd::add(ATAN_HI[i], at), None => at }
}

pub fn atan2(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() { return y + x; }
    let (ax, ay) = (x.abs(), y.abs());
    let left = x.is_sign_negative();
    // Zeros and infinities, C99 Annex F.
    if ay == 0.0 { return if left { std::f64::consts::PI.copysign(y) } else { y }; }
    if ax == 0.0 { return FRAC_PI_2.copysign(y); }
    if ax.is_infinite() {
        let v = if ay.is_infinite() {
            if left { 3.0 * std::f64::consts::FRAC_PI_4 } else { std::f64::consts::FRAC_PI_4 }
        } else if left { std::f64::consts::PI } else { 0.0 };
        return v.copysign(y);
    }
    if ay.is_infinite() { return FRAC_PI_2.copysign(y); }
    // Scale both so the double-double division cannot overflow.
    let (mut sx, mut sy) = (ax, ay);
    if sx > 1e150 || sy > 1e150 { sx *= TWO_M600; sy *= TWO_M600; }
    if sx < 1e-150 && sy < 1e-150 { sx *= TWO_600; sy *= TWO_600; }
    let ratio = sy / sx;
    let z = if ratio > TWO_60 {
        ATAN_HI[3]
    } else if ratio < TWO_M60 {
        // atan t = t to far below an ulp; a right-half answer is y/x itself.
        if !left { return y / x; }
        d(ratio)
    } else {
        atan_dd(dd::div(d(sy), d(sx)))
    };
    let v = if left { dd::sub(PI, z) } else { z };
    dd::round(v).copysign(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_values() {
        assert_eq!(sinh(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(sinh(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(cosh(0.0), 1.0);
        assert_eq!(tanh(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(tanh(f64::INFINITY), 1.0);
        assert_eq!(sinh(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(cosh(800.0), f64::INFINITY);
        assert!(sinh(710.0).is_finite() && sinh(711.0).is_infinite());
        for (y, x) in [(0.0, -1.0), (-0.0, -1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, -0.0),
                       (f64::INFINITY, f64::INFINITY), (f64::INFINITY, f64::NEG_INFINITY),
                       (1.0, f64::NEG_INFINITY), (-1.0, f64::INFINITY), (0.0, -0.0), (-0.0, 0.0)] {
            assert_eq!(atan2(y, x).to_bits(), y.atan2(x).to_bits(), "atan2({y}, {x})");
        }
        assert_eq!(atan2(1e-300, 1e300), 1e-300 / 1e300);
        assert!((atan2(1e300, 1e-300) - FRAC_PI_2).abs() < 1e-16);
    }
}
