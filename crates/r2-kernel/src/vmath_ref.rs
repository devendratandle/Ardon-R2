//! True-value accuracy of the vector kernels AND of the system libm.
//!
//! The reference is double-double arithmetic (~106 significant bits, an
//! error near 1e-31 relative), so the error of a double result measured
//! against it is the error against the exact mathematical value to about
//! 1e-15 ulp. Each function's reference is checked first against known
//! constants (e, pi, ln 2, sin(pi_double)).
//!
//! Reported per function: the largest error in ulps from the true value,
//! and the share of results that are correctly rounded (the nearest double
//! to the true value, error <= 0.5 ulp), for the kernel and for libm.
//!
//! Run: cargo test --release -p r2-kernel truth -- --nocapture

#![allow(clippy::excessive_precision)]
#![allow(clippy::disallowed_methods)] // measures std on purpose

use super::{apply, atan2, has_avx2_fma};
use crate::MapOp;

#[derive(Clone, Copy, Debug)]
pub(super) struct Dd { pub(super) hi: f64, pub(super) lo: f64 }

pub(super) fn d(x: f64) -> Dd { Dd { hi: x, lo: 0.0 } }

pub(super) fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    Dd { hi: s, lo: (a - (s - bb)) + (b - bb) }
}
pub(super) fn quick(a: f64, b: f64) -> Dd { let s = a + b; Dd { hi: s, lo: b - (s - a) } }
pub(super) fn two_prod(a: f64, b: f64) -> Dd { let p = a * b; Dd { hi: p, lo: a.mul_add(b, -p) } }

pub(super) fn add(x: Dd, y: Dd) -> Dd {
    let s = two_sum(x.hi, y.hi);
    let t = two_sum(x.lo, y.lo);
    let s = quick(s.hi, s.lo + t.hi);
    quick(s.hi, s.lo + t.lo)
}
pub(super) fn neg(x: Dd) -> Dd { Dd { hi: -x.hi, lo: -x.lo } }
pub(super) fn sub(x: Dd, y: Dd) -> Dd { add(x, neg(y)) }
pub(super) fn mul(x: Dd, y: Dd) -> Dd {
    let p = two_prod(x.hi, y.hi);
    quick(p.hi, p.lo + (x.hi * y.lo + x.lo * y.hi))
}
pub(super) fn div(x: Dd, y: Dd) -> Dd {
    let q1 = x.hi / y.hi;
    let r = sub(x, mul(y, d(q1)));
    let q2 = r.hi / y.hi;
    let r = sub(r, mul(y, d(q2)));
    let q3 = r.hi / y.hi;
    add(quick(q1, q2), d(q3))
}
pub(super) fn sqrt(x: Dd) -> Dd {
    let s = x.hi.sqrt();
    let r = sub(x, two_prod(s, s));
    add(d(s), d(r.hi / (2.0 * s)))
}
pub(super) fn scale(x: Dd, k: i32) -> Dd { let f = 2f64.powi(k); Dd { hi: x.hi * f, lo: x.lo * f } }

const LN2: Dd = Dd { hi: 6.931_471_805_599_452_862_268e-01, lo: 2.319_046_813_846_299_558_417e-17 };
// pi/2 as fdlibm's 33-bit pieces plus tail: ~150 bits, exact products with n.
const PIO2_PARTS: [f64; 4] = [1.570_796_326_734_125_614_17e+00, 6.077_100_506_303_965_976_60e-11,
    2.022_266_248_711_166_455_80e-21, 8.478_427_660_368_899_569_97e-32];

pub(super) fn pio2() -> Dd { PIO2_PARTS.iter().fold(d(0.0), |a, &p| add(a, d(p))) }
pub(super) fn pi() -> Dd { scale(pio2(), 1) }

/// exp of a double-double: x = k ln2 + r, r / 1024 through Taylor, squared 10 times.
pub(super) fn exp_dd(x: Dd) -> Dd { exp_dd_shift(x, 0) }

/// exp(x) 2^extra: lets a subnormal result be measured without rounding it.
pub(super) fn exp_dd_shift(x: Dd, extra: i32) -> Dd {
    let k = (x.hi / LN2.hi).round();
    let r = sub(x, add(two_prod(LN2.hi, k), d(LN2.lo * k)));
    let r = scale(r, -10);
    let (mut sum, mut term) = (d(1.0), d(1.0));
    for i in 1..=22 {
        term = div(mul(term, r), d(i as f64));
        sum = add(sum, term);
    }
    for _ in 0..10 { sum = mul(sum, sum); }
    let e = k as i32 + extra; // in two halves: 2^e alone may not be a double
    scale(scale(sum, e / 2), e - e / 2)
}

/// ln by Newton on exp: y <- y + (x exp(-y) - 1), twice from libm's value.
/// ln(1 + u) for |u| <= 0.01 by 2 atanh(u / (2 + u)), every term in
/// double-double: Newton on exp loses the low bits right next to 1, where
/// x e^-y - 1 cancels to the size of the answer.
pub(super) fn log1p_series(u: Dd) -> Dd {
    let s = div(u, add(d(2.0), u));
    let s2 = mul(s, s);
    let (mut sum, mut p) = (s, s);
    for k in 1..12 {
        p = mul(p, s2);
        sum = add(sum, div(p, d((2 * k + 1) as f64)));
    }
    scale(sum, 1)
}

pub(super) fn ln_dd(x: f64) -> Dd {
    // Near the ends of the range the Newton step's exp(-y) is subnormal and
    // loses its digits (the reference came out ln 2 off at f64::MAX):
    // ln x = ln(x / 2^512) + 512 ln 2, both scalings exact.
    let s = 2f64.powi(512);
    if x > s { return add(ln_dd(x / s), mul(d(512.0), ln_dd(2.0))); }
    if x < 1.0 / s { return sub(ln_dd(x * s), mul(d(512.0), ln_dd(2.0))); }
    if (x - 1.0).abs() < 0.01 { return log1p_series(d(x - 1.0)); } // x - 1 exact here
    // Near f64::MAX, exp(-y) needs 2^-1024, which `powi` gives as 0: take
    // out 2^64 (exact) and add 64 ln 2 back.
    if x > 1e300 { return add(ln_dd(x * 2f64.powi(-64)), mul(LN2, d(64.0))); }
    let mut y = d(x.ln());
    for _ in 0..2 { y = add(y, sub(mul(d(x), exp_dd(neg(y))), d(1.0))); }
    y
}

/// (sin r, cos r) by Taylor, for |r| <= pi/2 + a little.
pub(super) fn sincos_taylor(r: Dd) -> (Dd, Dd) {
    let r2 = mul(r, r);
    let (mut s, mut ts) = (r, r);
    let (mut c, mut tc) = (d(1.0), d(1.0));
    for i in 1..=30 {
        let (a, b) = ((2 * i) as f64, (2 * i + 1) as f64);
        ts = neg(div(mul(ts, r2), d(a * b)));
        tc = neg(div(mul(tc, r2), d((a - 1.0) * a)));
        s = add(s, ts);
        c = add(c, tc);
    }
    (s, c)
}

/// sin and cos of a double, reduced by n pi/2 with ~150-bit pi/2.
pub(super) fn sincos_dd(x: f64) -> (Dd, Dd) {
    let n = (x / std::f64::consts::FRAC_PI_2).round();
    let mut r = d(x);
    for &p in &PIO2_PARTS { r = sub(r, two_prod(n, p)); }
    let (s, c) = sincos_taylor(r);
    match (n as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, neg(s)),
        2 => (neg(s), neg(c)),
        _ => (neg(c), s),
    }
}

/// atan of a positive double-double, by Newton on sin y - q cos y = 0.
pub(super) fn atan_pos_dd(q: Dd) -> Dd {
    let mut y = d(q.hi.atan());
    for _ in 0..3 {
        let (s, c) = sincos_taylor(y);
        let f = sub(s, mul(q, c));
        let fp = add(c, mul(q, s));
        y = sub(y, div(f, fp));
    }
    y
}

pub(super) fn atan2_dd(y: f64, x: f64) -> Dd {
    let a = atan_pos_dd(div(d(y.abs()), d(x.abs())));
    match (x > 0.0, y > 0.0) {
        (true, true) => a,
        (true, false) => neg(a),
        (false, true) => sub(pi(), a),
        (false, false) => sub(a, pi()),
    }
}

pub(super) fn acos_dd(x: f64) -> Dd {
    if x == 0.0 { return pio2(); }
    let s = sqrt(sub(d(1.0), two_prod(x, x)));
    let a = atan_pos_dd(div(s, d(x.abs())));
    if x > 0.0 { a } else { sub(pi(), a) }
}

pub(super) fn with_sign(v: Dd, x: f64) -> Dd { if x < 0.0 { neg(v) } else { v } }

pub(super) fn atan_dd(x: f64) -> Dd { with_sign(atan_pos_dd(d(x.abs())), x) }

pub(super) fn asin_dd(x: f64) -> Dd {
    let s = sqrt(sub(d(1.0), two_prod(x, x)));
    with_sign(atan_pos_dd(div(d(x.abs()), s)), x)
}

pub(super) fn tan_dd(x: f64) -> Dd { let (s, c) = sincos_dd(x); div(s, c) }

pub(super) fn expm1_dd(x: f64) -> Dd { sub(exp_dd(d(x)), d(1.0)) }

/// ln(1 + x) with 1 + x held exactly as a double-double.
pub(super) fn log1p_dd(x: f64) -> Dd {
    if x.abs() < 0.01 { return log1p_series(d(x)); }
    let big = two_sum(1.0, x);
    let mut y = d(x.ln_1p());
    for _ in 0..2 { y = add(y, sub(mul(big, exp_dd(neg(y))), d(1.0))); }
    y
}

pub(super) fn sinh_dd(x: f64) -> Dd {
    let e = exp_dd(d(x.abs()));
    with_sign(scale(sub(e, div(d(1.0), e)), -1), x)
}

pub(super) fn cosh_dd(x: f64) -> Dd {
    let e = exp_dd(d(x.abs()));
    scale(add(e, div(d(1.0), e)), -1)
}

pub(super) fn tanh_dd(x: f64) -> Dd {
    let e2 = exp_dd(d(2.0 * x.abs()));
    with_sign(div(sub(e2, d(1.0)), add(e2, d(1.0))), x)
}

/// Error of `v` from the true value `t`, in ulps of the nearest double.
pub(super) fn err_ulps(v: f64, t: Dd) -> f64 {
    let a = t.hi.abs();
    let ulp = f64::from_bits(a.to_bits() + 1) - a;
    ((v - t.hi) - t.lo) / ulp
}

/// Max |error| (ulps) and share correctly rounded, over `pts`.
pub(super) fn stats(vals: &[f64], truth: &[Dd]) -> (f64, f64) {
    let mut worst = 0.0f64;
    let mut cr = 0usize;
    for (&v, &t) in vals.iter().zip(truth) {
        let e = err_ulps(v, t).abs();
        worst = worst.max(e);
        if e <= 0.5 { cr += 1; }
    }
    (worst, cr as f64 / vals.len() as f64)
}

pub(super) fn grid(lo: f64, hi: f64, n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        lo + (hi - lo) * ((s >> 11) as f64 / (1u64 << 53) as f64)
    }).collect()
}

pub(super) fn report(name: &str, kernel: &[f64], libm: &[f64], truth: &[Dd]) -> (f64, f64) {
    let (kw, kc) = stats(kernel, truth);
    let (lw, lc) = stats(libm, truth);
    eprintln!("TRUTH {name:6} kernel: max {kw:.3} ulp, {:6.2}% correctly rounded | \
               libm: max {lw:.3} ulp, {:6.2}% correctly rounded  (n = {})",
              100.0 * kc, 100.0 * lc, truth.len());
    (kw, lw)
}

pub(super) fn close(a: Dd, b: Dd) -> bool { (sub(a, b).hi / b.hi).abs() < 1e-29 }

#[test]
fn truth_reference_is_itself_correct() {
    let e = Dd { hi: 2.718_281_828_459_045_090_796e+00, lo: 1.445_646_891_729_250_157_8e-16 };
    let p = Dd { hi: 3.141_592_653_589_793_115_998e+00, lo: 1.224_646_799_147_353_177_2e-16 };
    assert!(close(exp_dd(d(1.0)), e), "exp(1)");
    assert!(close(ln_dd(2.0), LN2), "ln 2");
    assert!(close(pi(), p), "pi from the pi/2 pieces");
    assert!(close(scale(atan_pos_dd(d(1.0)), 2), p), "4 atan(1)");
    assert!(close(acos_dd(-0.5), div(scale(p, 1), d(3.0))), "acos(-1/2) = 2pi/3");
    // sin(pi_double) = pi - pi_double to first order.
    let (s, _) = sincos_dd(p.hi);
    assert!(((s.hi - p.lo) / p.lo).abs() < 1e-15, "sin(pi_double) {:e}", s.hi);
    let (s, c) = sincos_dd(0.7);
    assert!(close(add(mul(s, s), mul(c, c)), d(1.0)), "sin^2 + cos^2");
}

#[test]
fn truth_unary() {
    if !has_avx2_fma() { return; }
    type Case = (&'static str, MapOp, Vec<f64>, fn(f64) -> f64, fn(f64) -> Dd);
    let cases: Vec<Case> = vec![
        ("exp", MapOp::Exp, [grid(-700.0, 700.0, 60_000, 1), grid(-1.0, 1.0, 60_000, 2)].concat(),
         f64::exp, |x| exp_dd(d(x))),
        ("log", MapOp::Ln, [grid(0.5, 2.0, 60_000, 3), grid(1e-6, 1e6, 60_000, 4),
         grid(1e-300, 1e-200, 20_000, 5)].concat(), f64::ln, ln_dd),
        ("sin", MapOp::Sin, [grid(-10.0, 10.0, 60_000, 6), grid(-1e5, 1e5, 40_000, 7)].concat(),
         f64::sin, |x| sincos_dd(x).0),
        ("cos", MapOp::Cos, [grid(-10.0, 10.0, 60_000, 8), grid(-1e5, 1e5, 40_000, 9)].concat(),
         f64::cos, |x| sincos_dd(x).1),
        ("acos", MapOp::Acos, [grid(-1.0, 1.0, 60_000, 10), grid(0.99, 1.0, 20_000, 11)].concat(),
         f64::acos, acos_dd),
        ("atan", MapOp::Atan, [grid(-10.0, 10.0, 60_000, 16), grid(-1e6, 1e6, 20_000, 17),
         grid(-1e-3, 1e-3, 20_000, 18)].concat(), f64::atan, atan_dd),
        ("asin", MapOp::Asin, [grid(-1.0, 1.0, 60_000, 19), grid(0.97, 1.0, 20_000, 20)].concat(),
         f64::asin, asin_dd),
        ("tan", MapOp::Tan, [grid(-10.0, 10.0, 60_000, 21), grid(-1e5, 1e5, 20_000, 22)].concat(),
         f64::tan, tan_dd),
        ("expm1", MapOp::Expm1, [grid(-1.0, 1.0, 60_000, 23), grid(-1e-6, 1e-6, 20_000, 24),
         grid(-700.0, 700.0, 20_000, 25)].concat(), f64::exp_m1, expm1_dd),
        ("log1p", MapOp::Log1p, [grid(-0.9, 1.0, 60_000, 26), grid(-1e-6, 1e-6, 20_000, 27),
         grid(1.0, 1e10, 20_000, 28)].concat(), f64::ln_1p, log1p_dd),
        ("sinh", MapOp::Sinh, [grid(-21.9, 21.9, 60_000, 29), grid(-1.0, 1.0, 40_000, 30)].concat(),
         f64::sinh, sinh_dd),
        ("cosh", MapOp::Cosh, [grid(-21.9, 21.9, 60_000, 31), grid(-1.0, 1.0, 40_000, 32)].concat(),
         f64::cosh, cosh_dd),
        ("tanh", MapOp::Tanh, [grid(-21.9, 21.9, 60_000, 33), grid(-1.0, 1.0, 40_000, 34)].concat(),
         f64::tanh, tanh_dd),
        ("asinh", MapOp::Asinh, [grid(-5.0, 5.0, 60_000, 35), grid(2.0, 1e8, 20_000, 36)].concat(), f64::asinh,
         |x| with_sign(ln_of(add(d(x.abs()), sqrt(add(two_prod(x, x), d(1.0))))), x)),
        ("acosh", MapOp::Acosh, [grid(1.0, 2.0, 60_000, 37), grid(1.0, 1.000001, 20_000, 38), grid(2.0, 1e8, 20_000, 39)].concat(),
         f64::acosh, |x| ln_of(add(d(x), sqrt(sub(two_prod(x, x), d(1.0)))))),
        ("atanh", MapOp::Atanh, [grid(-0.999, 0.999, 60_000, 48), grid(-1e-6, 1e-6, 20_000, 49)].concat(), f64::atanh,
         |x| scale(ln_of(div(two_sum(1.0, x), two_sum(1.0, -x))), -1)),
    ];
    let mut over = Vec::new();
    for (name, op, x, libm, truth) in cases {
        let mut k = vec![0.0; x.len()];
        // Kernels that are off are measured too, but not gated.
        let on = apply(op, &x, &mut k);
        assert!(on, "{name}: no kernel");
        let l: Vec<f64> = x.iter().map(|&v| libm(v)).collect();
        let t: Vec<Dd> = x.iter().map(|&v| truth(v)).collect();
        let (kw, _) = report(name, &k, &l, &t);
        if on && kw >= 1.0 { over.push(format!("{name} {kw:.3}")); }
    }
    assert!(over.is_empty(), "over the 1-ulp gate: {over:?}");
}

/// ln of a double-double, by Newton on exp from libm's value.
pub(super) fn ln_of(x: Dd) -> Dd {
    let u = sub(x, d(1.0));
    if u.hi.abs() < 0.01 { return log1p_series(u); }
    let mut y = d(x.hi.ln());
    for _ in 0..2 { y = add(y, sub(mul(x, exp_dd(neg(y))), d(1.0))); }
    y
}

/// The scalar inverse hyperbolics in `scalar_math` (fdlibm forms) and Rust
/// std's own, against the true value. Gate: ours under 1 ulp.
#[test]
fn truth_inverse_hyperbolic() {
    use crate::scalar_math as sm;
    type F = fn(f64) -> f64;
    let asinh_t = |x: f64| with_sign(ln_of(add(d(x.abs()), sqrt(add(two_prod(x, x), d(1.0))))), x);
    let acosh_t = |x: f64| ln_of(add(d(x), sqrt(sub(two_prod(x, x), d(1.0)))));
    let atanh_t = |x: f64| scale(ln_of(div(two_sum(1.0, x), two_sum(1.0, -x))), -1);
    let cases: Vec<(&str, Vec<f64>, F, F, fn(f64) -> Dd)> = vec![
        ("asinh", [grid(-5.0, 5.0, 60_000, 40), grid(-1e-6, 1e-6, 20_000, 41), grid(2.0, 1e8, 20_000, 42)].concat(),
         sm::asinh, f64::asinh, asinh_t),
        ("acosh", [grid(1.0, 2.0, 60_000, 43), grid(1.0, 1.000001, 20_000, 44), grid(2.0, 1e8, 20_000, 45)].concat(),
         sm::acosh, f64::acosh, acosh_t),
        ("atanh", [grid(-0.999, 0.999, 60_000, 46), grid(-1e-6, 1e-6, 20_000, 47)].concat(),
         sm::atanh, f64::atanh, atanh_t),
    ];
    for (name, x, ours, std_f, truth) in cases {
        let x: Vec<f64> = x.into_iter().filter(|&v| v != 1.0 && v != 0.0).collect();
        let t: Vec<Dd> = x.iter().map(|&v| truth(v)).collect();
        let a: Vec<f64> = x.iter().map(|&v| ours(v)).collect();
        let b: Vec<f64> = x.iter().map(|&v| std_f(v)).collect();
        let (aw, ac) = stats(&a, &t);
        let (bw, bc) = stats(&b, &t);
        eprintln!("TRUTH {name:6} ours: max {aw:.3} ulp, {:6.2}% correctly rounded | \
                   Rust std: max {bw:.3} ulp, {:6.2}% correctly rounded", 100.0 * ac, 100.0 * bc);
        assert!(aw < 1.0, "{name}: {aw:.3} ulp from the true value");
    }
}

#[test]
pub(super) fn truth_atan2() {
    if !has_avx2_fma() { return; }
    let y = [grid(-5.0, 5.0, 60_000, 12), grid(-1e6, 1e6, 20_000, 13)].concat();
    let x = [grid(-5.0, 5.0, 60_000, 14), grid(-1e-3, 1e-3, 20_000, 15)].concat();
    let mut k = vec![0.0; y.len()];
    assert!(atan2(&y, &x, &mut k));
    let l: Vec<f64> = y.iter().zip(&x).map(|(&a, &b)| a.atan2(b)).collect();
    let t: Vec<Dd> = y.iter().zip(&x).map(|(&a, &b)| atan2_dd(a, b)).collect();
    let (kw, _) = report("atan2", &k, &l, &t);
    assert!(kw < 1.0, "atan2 kernel {kw:.3} ulp");
}

/// The in-house scalar sinh, cosh, tanh and atan2 (scalar_hyper.rs) against
/// the true value, next to the system library. Gate: under 1 ulp.
#[test]
fn truth_scalar_hyper() {
    use crate::scalar_hyper as h;
    type F = fn(f64) -> f64;
    let cases: Vec<(&str, Vec<f64>, F, F, fn(f64) -> Dd)> = vec![
        ("sinh", [grid(-21.9, 21.9, 60_000, 70), grid(-1e-3, 1e-3, 20_000, 71), grid(22.0, 709.0, 10_000, 72)].concat(),
         h::sinh, f64::sinh, sinh_dd),
        ("cosh", [grid(-21.9, 21.9, 60_000, 73), grid(-1e-3, 1e-3, 20_000, 74), grid(22.0, 709.0, 10_000, 75)].concat(),
         h::cosh, f64::cosh, cosh_dd),
        ("tanh", [grid(-21.9, 21.9, 60_000, 76), grid(-1e-3, 1e-3, 20_000, 77), grid(-2.0, 2.0, 20_000, 78)].concat(),
         h::tanh, f64::tanh, tanh_dd),
    ];
    for (name, x, ours, sys, truth) in cases {
        let t: Vec<Dd> = x.iter().map(|&v| truth(v)).collect();
        let a: Vec<f64> = x.iter().map(|&v| ours(v)).collect();
        let b: Vec<f64> = x.iter().map(|&v| sys(v)).collect();
        let ((aw, ac), (bw, bc)) = (stats(&a, &t), stats(&b, &t));
        eprintln!("TRUTH {name:6} ours: max {aw:.3} ulp, {:6.2}% CR | system: max {bw:.3} ulp, {:6.2}% CR",
                  100.0 * ac, 100.0 * bc);
        assert!(aw < 1.0, "{name}: {aw:.3} ulp");
    }
    let y = [grid(-5.0, 5.0, 60_000, 79), grid(-1e6, 1e6, 20_000, 80)].concat();
    let x: Vec<f64> = [grid(-5.0, 5.0, 60_000, 81), grid(-1e-3, 1e-3, 20_000, 82)].concat();
    let t: Vec<Dd> = y.iter().zip(&x).map(|(&a, &b)| atan2_dd(a, b)).collect();
    let a: Vec<f64> = y.iter().zip(&x).map(|(&a, &b)| h::atan2(a, b)).collect();
    let b: Vec<f64> = y.iter().zip(&x).map(|(&a, &b)| a.atan2(b)).collect();
    let ((aw, ac), (bw, bc)) = (stats(&a, &t), stats(&b, &t));
    eprintln!("TRUTH atan2  ours: max {aw:.3} ulp, {:6.2}% CR | system: max {bw:.3} ulp, {:6.2}% CR",
              100.0 * ac, 100.0 * bc);
    assert!(aw < 1.0, "atan2: {aw:.3} ulp");
}

/// Kernel cost per element on one thread, against the system library and
/// the scalar in-house version. Timing only: run with --ignored --nocapture.
#[test]
#[ignore]
fn bench_per_element() {
    use std::time::Instant;
    let x = grid(-5.0, 5.0, 4096, 99);
    let mut out = vec![0.0; x.len()];
    let reps = 2000;
    let time = |f: &mut dyn FnMut()| { let t = Instant::now(); for _ in 0..reps { f(); } t.elapsed().as_secs_f64() * 1e9 / (reps * 4096) as f64 };
    for (name, op, sys) in [("exp", MapOp::Exp, f64::exp as fn(f64) -> f64), ("sinh", MapOp::Sinh, f64::sinh),
                            ("tanh", MapOp::Tanh, f64::tanh), ("asinh", MapOp::Asinh, f64::asinh)] {
        let k = time(&mut || { apply(op, &x, &mut out); std::hint::black_box(&out); });
        let s = time(&mut || { for (o, &v) in out.iter_mut().zip(&x) { *o = sys(v); } std::hint::black_box(&out); });
        eprintln!("BENCH {name:6} kernel {k:6.2} ns/elem | system/std {s:6.2} ns/elem");
    }
    let sc = time(&mut || { for (o, &v) in out.iter_mut().zip(&x) { *o = crate::scalar_hyper::sinh(v); } std::hint::black_box(&out); });
    eprintln!("BENCH sinh   scalar in-house {sc:6.2} ns/elem");
}

/// ln(f64::MAX) = 1024 ln 2 + ln(1 - 2^-53). Needs no vector unit, so the
/// reference itself is checked on every machine.
#[test]
fn ln_reference_holds_at_f64_max() {
    let want = sub(mul(LN2, d(1024.0)), d(2f64.powi(-53)));
    let e = sub(ln_dd(f64::MAX), want);
    assert!(e.hi.abs() < 1e-26, "ln_dd(f64::MAX) is off by {:e}", e.hi);
}
