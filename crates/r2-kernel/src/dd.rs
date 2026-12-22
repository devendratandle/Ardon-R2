#![allow(clippy::approx_constant)] // fdlibm-style split constants (pi/2 as hi + lo, ...), exact on purpose
//! Double-double arithmetic (a value as an unevaluated sum hi + lo, ~106
//! significant bits) and a double-double `log1p`, for scalar functions that
//! must form an argument exactly before one final rounding.
//!
//! Products use Dekker's split, so nothing here needs a hardware FMA.

#[derive(Clone, Copy, Debug)]
#[repr(C)] // hi then lo: the AVX2 pow gathers each half from a table
pub(crate) struct Dd { pub hi: f64, pub lo: f64 }

#[inline] pub(crate) fn d(x: f64) -> Dd { Dd { hi: x, lo: 0.0 } }

#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    Dd { hi: s, lo: (a - (s - bb)) + (b - bb) }
}

#[inline]
fn quick(a: f64, b: f64) -> Dd { let s = a + b; Dd { hi: s, lo: b - (s - a) } }

#[inline]
fn split(a: f64) -> (f64, f64) {
    let c = 134_217_729.0 * a; // 2^27 + 1
    let hi = c - (c - a);
    (hi, a - hi)
}

/// a * b exactly, as hi + lo (Dekker). |a|, |b| well below 1e300.
#[inline]
pub(crate) fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    Dd { hi: p, lo: ((ah * bh - p) + ah * bl + al * bh) + al * bl }
}

#[inline]
pub(crate) fn add(x: Dd, y: Dd) -> Dd {
    let s = two_sum(x.hi, y.hi);
    let t = two_sum(x.lo, y.lo);
    let s = quick(s.hi, s.lo + t.hi);
    quick(s.hi, s.lo + t.lo)
}

/// x / y to ~104 bits: one correction step on the double quotient.
pub(crate) fn div(x: Dd, y: Dd) -> Dd {
    let q1 = x.hi / y.hi;
    let p = two_prod(q1, y.hi);
    let r = add(x, Dd { hi: -p.hi, lo: -p.lo - q1 * y.lo });
    quick(q1, r.hi / y.hi)
}

pub(crate) fn sqrt(x: Dd) -> Dd {
    let s = x.hi.sqrt();
    let p = two_prod(s, s);
    let r = add(x, Dd { hi: -p.hi, lo: -p.lo });
    add(d(s), d(r.hi / (2.0 * s)))
}

#[inline]
pub(crate) fn scale(x: Dd, k: i32) -> Dd { let f = pow2(k); Dd { hi: x.hi * f, lo: x.lo * f } }

/// 2^k from its exponent bits, any k: past the normal range by one exact
/// extra factor (0 below 2^-1075, Inf above 2^1023). Never `powi`: LLVM
/// turns that into a call to the system `pow`, hoisted out of the branch.
#[inline]
pub(crate) fn pow2(k: i32) -> f64 {
    let bits = |e: i32| f64::from_bits(((e + 1023) as u64) << 52);
    if (-1022..=1023).contains(&k) { return bits(k); }
    let k = k.clamp(-1100, 1100);
    if k > 0 { bits(k - 1023) * bits(1023) } else { bits(k + 1022) * bits(-1022) }
}

/// x rounded to the nearest integer (ties to even), |x| < 2^51, without
/// `f64::round` (a library call where the build has no SSE4.1).
#[inline]
pub(crate) fn nearest(x: f64) -> f64 { const M: f64 = 6_755_399_441_055_744.0; (x + M) - M }

/// The double nearest hi + lo.
#[inline]
pub(crate) fn round(x: Dd) -> f64 { x.hi + x.lo }

pub(crate) const LN2: Dd = Dd { hi: 6.931_471_805_599_452_862_268e-01, lo: 2.319_046_813_846_299_558_417e-17 };

/// 1/n! for n = 0..=17 (n! is exact in a double up to 18!).
pub(crate) const INV_FACT: [f64; 18] = {
    let mut a = [1.0; 18];
    let (mut f, mut n) = (1.0, 1);
    while n < 18 { f *= n as f64; a[n] = 1.0 / f; n += 1; }
    a
};

/// 1/(2i + 1) for i = 0..32.
pub(crate) const INV_ODD: [f64; 32] = {
    let mut a = [0.0; 32];
    let mut i = 0;
    while i < 32 { a[i] = 1.0 / (2 * i + 1) as f64; i += 1; }
    a
};

/// ln(1 + u) for u > -1, to ~1e-18 relative: 1 + u = 2^k m with m in
/// [sqrt(1/2), sqrt 2), f = m - 1, s = f / (2 + f), and
/// ln(1 + f) = 2 atanh(s) = 2 (s + s^3/3 + s^5/5 + ...): `s` carried as a
/// double-double, the tail (under 1% of s) in plain double.
pub(crate) fn log1p(u: Dd) -> Dd {
    let v = add(d(1.0), u);
    let mut k = ((v.hi.to_bits() >> 52) & 0x7FF) as i32 - 1023;
    let mut m = scale(v, -k);
    if m.hi > std::f64::consts::SQRT_2 { k += 1; m = scale(m, -1); }
    let f = add(m, d(-1.0));
    let s = div(f, add(d(2.0), f));
    let z = s.hi * s.hi;
    let mut p = INV_ODD[13]; // 1/27
    for n in (3..=25).rev().step_by(2) { p = p * z + INV_ODD[(n - 1) / 2]; }
    let tail = s.hi * z * p;
    let l = add(scale(s, 1), d(2.0 * tail));
    let kf = k as f64;
    let kl = add(two_prod(kf, LN2.hi), d(kf * LN2.lo));
    add(kl, l)
}

#[inline] pub(crate) fn neg(x: Dd) -> Dd { Dd { hi: -x.hi, lo: -x.lo } }
#[inline] pub(crate) fn sub(x: Dd, y: Dd) -> Dd { add(x, neg(y)) }

#[inline]
pub(crate) fn mul(x: Dd, y: Dd) -> Dd {
    let p = two_prod(x.hi, y.hi);
    quick(p.hi, p.lo + (x.hi * y.lo + x.lo * y.hi))
}

/// (exp(x) / 2^k - 1, k) for |x| <= 709: x = k ln2 + r, |r| <= ln2/2, and
/// e^r - 1 = r + r^2/2 + r^3 P(r) with r and r^2/2 in double-double and the
/// cubic tail (under 1% of the sum) in double. Returning e^r - 1 rather than
/// e^r keeps expm1 near 0 free of cancellation.
pub(crate) fn expm1_reduced(x: f64) -> (Dd, i32) {
    let k = nearest(x * std::f64::consts::LOG2_E);
    let r = sub(sub(d(x), two_prod(k, LN2.hi)), d(k * LN2.lo));
    let half_r2 = scale(two_prod(r.hi, r.hi), -1);
    // P(r) = 1/3! + r/4! + ... + r^14/17!: truncation below 1e-19 of r^3/6.
    let mut p = INV_FACT[17];
    for n in (3..=16).rev() { p = p * r.hi + INV_FACT[n]; }
    let tail = r.hi * r.hi * r.hi * p + r.hi * r.lo; // + the r*lo part of r^2/2
    (add(add(r, half_r2), d(tail)), k as i32)
}

/// exp(x) as a double-double, |x| <= 709.
pub(crate) fn exp(x: f64) -> Dd {
    let (em1, k) = expm1_reduced(x);
    scale(add(d(1.0), em1), k)
}

/// expm1(x) as a double-double, |x| <= 709.
pub(crate) fn expm1(x: f64) -> Dd {
    let (em1, k) = expm1_reduced(x);
    if k == 0 { return em1; }
    sub(scale(add(d(1.0), em1), k), d(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log1p_known_values() {
        // ln 2 itself, and ln(1 + 1e-10) = 1e-10 - 5e-21 + ...
        let l2 = log1p(d(1.0));
        assert!(((l2.hi - LN2.hi) + (l2.lo - LN2.lo)).abs() < 1e-30);
        let t = log1p(d(1e-10));
        assert!((round(t) - (1e-10 - 5e-21)).abs() < 1e-30);
        // e - 1 -> 1
        let e_m1 = Dd { hi: 1.718_281_828_459_045_090_8, lo: 1.445_646_891_729_250_157_8e-16 };
        assert!((round(log1p(e_m1)) - 1.0).abs() < 1e-17);
    }
}
