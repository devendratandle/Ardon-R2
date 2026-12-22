#![allow(clippy::disallowed_methods)] // measures std on purpose
//! Edge cases for every vector kernel and in-house scalar function.
//!
//! Points: signed zeros, subnormals, the smallest normal, +-1 and their
//! neighbours, every fast-range boundary and its neighbours, overflow and
//! underflow thresholds, multiples of pi/2, huge values, +-Inf, NaN.
//!
//! Checks, per point:
//!  * against the true value (double-double reference) where one can be
//!    formed: under 1 ulp, subnormal results included;
//!  * otherwise against the C99 Annex F / IEEE 754 result (NaN, +-Inf,
//!    signed zero) bit for bit, or for large finite results within 1 ulp of
//!    the system library;
//!  * the same value alone, broadcast, at every lane of a group and at the
//!    tail of a vector gives the same bits: no answer depends on neighbours.

use super::truth::*;
use super::{apply, atan2, has_avx2_fma};
use crate::MapOp;
use crate::{scalar_hyper as sh, scalar_math as sm};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

fn points() -> Vec<f64> {
    let base = [0.0, f64::MIN_POSITIVE, 5e-324, 1e-310, 1e-300, 1e-20, 3.725_290_298_461_914e-9, 1e-12,
        1e-8, 0.3, 0.5, 0.78125, 0.975, 1.0, 2.0, FRAC_PI_4, FRAC_PI_2, PI, 0.4375, 0.6875, 1.1875, 2.4375,
        21.999, 22.0, 700.0, 708.0, 709.0, 709.78, 709.782_712_893_384, 710.475_860_073_943_9, 745.0, 745.2,
        1e5, 1e6, 268_435_456.0, 1e10, 9e15, 1e16, 1e150, 1e300, f64::MAX];
    let mut v = Vec::new();
    for &b in &base {
        for s in [b, -b] {
            v.push(s);
            if s.is_finite() { v.push(s.next_up()); v.push(s.next_down()); }
        }
    }
    for k in 1..=12 {
        let m = k as f64 * FRAC_PI_2;
        v.extend([m, m.next_up(), m.next_down(), -m]);
    }
    v.extend([f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN]);
    v
}

/// Same value: alone, broadcast, at each lane among in-range neighbours,
/// and as the tail of a 9-long vector. Returns the common answer, or None
/// if any layout disagreed.
fn layouts(op: MapOp, x: f64, nb: [f64; 3]) -> Option<f64> {
    let run = |v: &[f64]| { let mut o = vec![0.0; v.len()]; assert!(apply(op, v, &mut o)); o };
    let mut got = vec![run(&[x])[0], run(&[x; 4])[0], run(&[x; 8])[5]];
    for lane in 0..4 {
        let mut g = vec![nb[0], nb[1], nb[2], nb[0]];
        g[lane] = x;
        got.push(run(&g)[lane]);
    }
    let mut t = vec![nb[1]; 9];
    t[8] = x;
    got.push(run(&t)[8]);
    let first = got[0];
    got.iter().all(|g| g.to_bits() == first.to_bits() || (g.is_nan() && first.is_nan())).then_some(first)
}

/// `got` against the true value if it is a finite double (< 1 ulp), else
/// against `spec` (bitwise, or within 1 ulp for a large finite `spec`).
fn verdict(got: f64, truth: Option<Dd>, spec: f64) -> Result<f64, String> {
    if let Some(t) = truth {
        if t.hi.is_finite() && !t.hi.is_nan() && t.hi != 0.0 {
            let e = err_ulps(got, t).abs();
            return if e < 1.0 { Ok(e) } else { Err(format!("{got:e}: {e:.3} ulp from the true value")) };
        }
    }
    if got.is_nan() && spec.is_nan() { return Ok(0.0); }
    if got.to_bits() == spec.to_bits() { return Ok(0.0); }
    if got.is_finite() && spec.is_finite() && spec != 0.0 {
        let u = (got - spec).abs() / (f64::from_bits(spec.abs().to_bits() + 1) - spec.abs());
        if u <= 1.0 { return Ok(u); }
    }
    Err(format!("{got:e}, expected {spec:e}"))
}

type Truth = fn(f64) -> Option<Dd>;

/// For the odd functions f(x) = x (1 + O(x^2)): below 1e-150 the true value
/// rounds to x itself, where the reference's own steps would underflow.
fn truth_at(name: &str, truth: Truth, x: f64) -> Option<Dd> {
    const ODD: [&str; 10] = ["sin", "tan", "asin", "atan", "expm1", "log1p", "sinh", "tanh", "asinh", "atanh"];
    if x != 0.0 && x.abs() < 1e-150 && ODD.contains(&name) { Some(d(x)) } else { truth(x) }
}

fn ok_if(cond: bool, t: impl FnOnce() -> Dd) -> Option<Dd> { if cond { Some(t()) } else { None } }

/// Above 1e300, ln|x| + ln 2 (to far below an ulp): std's formulas overflow
/// to Inf there (|x| + |x| > MAX), so they cannot be the expectation.
fn big_log2x(x: f64) -> f64 { (x.abs().ln() + std::f64::consts::LN_2).copysign(x) }
fn asinh_spec(x: f64) -> f64 { if x.is_nan() || x.is_infinite() || x == 0.0 { x } else if x.abs() > 1e300 { big_log2x(x) } else { x.asinh() } }
fn acosh_spec(x: f64) -> f64 { if x.is_nan() || x < 1.0 { f64::NAN } else if x == 1.0 { 0.0 } else if x.is_infinite() { x } else if x > 1e300 { big_log2x(x) } else { x.acosh() } }
fn atanh_spec(x: f64) -> f64 {
    if x.is_nan() || x.abs() > 1.0 { f64::NAN } else if x.abs() == 1.0 { f64::INFINITY.copysign(x) } else if x == 0.0 { x } else { f64::NAN }
}

fn cases() -> Vec<(&'static str, MapOp, Truth, fn(f64) -> f64, [f64; 3])> {
    let nb = [0.3, 0.7, -0.45];
    vec![
        ("exp", MapOp::Exp, |x| ok_if(x >= -700.0 && x <= 709.0, || exp_dd(d(x))), f64::exp, nb),
        ("log", MapOp::Ln, |x| ok_if(x > 0.0 && x.is_finite(), || ln_dd(x)), f64::ln, [0.3, 0.7, 2.5]),
        ("sin", MapOp::Sin, |x| ok_if(x != 0.0 && x.abs() <= 1e6, || sincos_dd(x).0), f64::sin, nb),
        ("cos", MapOp::Cos, |x| ok_if(x.abs() <= 1e6, || sincos_dd(x).1), f64::cos, nb),
        ("tan", MapOp::Tan, |x| ok_if(x != 0.0 && x.abs() <= 1e6, || tan_dd(x)), f64::tan, nb),
        ("asin", MapOp::Asin, |x| ok_if(x != 0.0 && x.abs() < 1.0, || asin_dd(x)), f64::asin, nb),
        ("acos", MapOp::Acos, |x| ok_if(x.abs() < 1.0, || acos_dd(x)), f64::acos, nb),
        ("atan", MapOp::Atan, |x| ok_if(x != 0.0 && x.is_finite() && x.abs() < 1e300, || atan_dd(x)), f64::atan, nb),
        ("expm1", MapOp::Expm1, |x| ok_if(x != 0.0 && x.abs() <= 709.0, || expm1_dd(x)), f64::exp_m1, nb),
        ("log1p", MapOp::Log1p, |x| ok_if(x != 0.0 && x > -1.0 && x < 1e300, || log1p_dd(x)), f64::ln_1p, nb),
        ("sinh", MapOp::Sinh, |x| ok_if(x != 0.0 && x.abs() <= 709.0, || sinh_dd(x)), f64::sinh, nb),
        ("cosh", MapOp::Cosh, |x| ok_if(x.abs() <= 709.0, || cosh_dd(x)), f64::cosh, nb),
        ("tanh", MapOp::Tanh, |x| ok_if(x != 0.0 && x.abs() <= 300.0, || tanh_dd(x)), f64::tanh, nb),
        ("asinh", MapOp::Asinh, |x| ok_if(x != 0.0 && x.abs() < 1e150,
            || with_sign(ln_of(add(d(x.abs()), sqrt(add(two_prod(x, x), d(1.0))))), x)), asinh_spec, nb),
        ("acosh", MapOp::Acosh, |x| ok_if(x > 1.0 && x < 1e150,
            || ln_of(add(d(x), sqrt(sub(two_prod(x, x), d(1.0)))))), acosh_spec, [1.3, 1.7, 2.5]),
        ("atanh", MapOp::Atanh, |x| ok_if(x != 0.0 && x.abs() < 1.0,
            || scale(ln_of(div(two_sum(1.0, x), two_sum(1.0, -x))), -1)), atanh_spec, nb),
    ]
}

#[test]
fn edge_cases_vector_kernels() {
    if !has_avx2_fma() { return; }
    let pts = points();
    let mut fails = Vec::new();
    for (name, op, truth, spec, nb) in cases() {
        let mut worst = 0.0f64;
        for &x in &pts {
            let Some(got) = layouts(op, x, nb) else {
                fails.push(format!("{name}({x:e}): answer depends on its neighbours"));
                continue;
            };
            match verdict(got, truth_at(name, truth, x), spec(x)) {
                Ok(e) => worst = worst.max(e),
                Err(m) => fails.push(format!("{name}({x:e}) = {m}")),
            }
        }
        eprintln!("EDGE {name:6} {} points, worst {worst:.3} ulp", pts.len());
    }
    assert!(fails.is_empty(), "{} edge failures:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn edge_cases_in_house_scalar() {
    let pts = points();
    let mut fails = Vec::new();
    type S = (&'static str, fn(f64) -> f64, Truth, fn(f64) -> f64);
    let all = cases();
    let find = |n: &str| all.iter().find(|c| c.0 == n).map(|c| (c.2, c.3)).unwrap();
    let scalars: Vec<S> = ["sinh", "cosh", "tanh", "asinh", "acosh", "atanh"].iter().map(|&n| {
        let f: fn(f64) -> f64 = match n { "sinh" => sh::sinh, "cosh" => sh::cosh, "tanh" => sh::tanh,
            "asinh" => sm::asinh, "acosh" => sm::acosh, _ => sm::atanh };
        let (t, s) = find(n);
        (n, f, t, s)
    }).collect();
    for (name, f, truth, spec) in scalars {
        let mut worst = 0.0f64;
        for &x in &pts {
            match verdict(f(x), truth_at(name, truth, x), spec(x)) {
                Ok(e) => worst = worst.max(e),
                Err(m) => fails.push(format!("scalar {name}({x:e}) = {m}")),
            }
        }
        eprintln!("EDGE scalar {name:6} worst {worst:.3} ulp");
    }
    assert!(fails.is_empty(), "{} edge failures:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn edge_cases_atan2() {
    let pts: Vec<f64> = points().into_iter().step_by(3).chain([0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]).collect();
    let mut fails = Vec::new();
    let mut worst = 0.0f64;
    for &y in &pts {
        for &x in &pts {
            let ratio = (y / x).abs();
            let truth = (y != 0.0 && x != 0.0 && y.is_finite() && x.is_finite() && (1e-200..1e200).contains(&ratio))
                .then(|| atan2_dd(y, x));
            let spec = y.atan2(x);
            let mut outs = Vec::new();
            for f in [|a: f64, b: f64| sh::atan2(a, b), |a: f64, b: f64| {
                let mut o = [0.0; 5];
                atan2(&[a, 0.3, a, -1.2, a], &[b, 0.7, b, 0.4, b], &mut o);
                // the same bits in a group and at the tail; a NaN's sign is not
                // specified (IEEE 754), and the compiler may swap the operands
                // that decide it
                if has_avx2_fma() { assert!(o[0].to_bits() == o[4].to_bits() || (o[0].is_nan() && o[4].is_nan()), "atan2({a:e}, {b:e})"); }
                if has_avx2_fma() { o[2] } else { sh::atan2(a, b) }
            }] { outs.push(f(y, x)); }
            for got in outs {
                match verdict(got, truth, spec) {
                    Ok(e) => worst = worst.max(e),
                    Err(m) => fails.push(format!("atan2({y:e}, {x:e}) = {m}")),
                }
            }
        }
    }
    eprintln!("EDGE atan2  {} pairs, worst {worst:.3} ulp", pts.len() * pts.len());
    assert!(fails.is_empty(), "{} edge failures:\n{}", fails.len(), fails[..fails.len().min(40)].join("\n"));
}

/// exp from -745.2 to -700, where results reach the subnormal range and a
/// plain double-double reference rounds its own low part. The reference is
/// exp(x/2)^2 with both factors scaled by 2^256, the error measured in the
/// result's own ulps (2^-1074 once subnormal).
#[test]
fn edge_exp_near_underflow() {
    if !has_avx2_fma() { return; }
    let s256 = 2f64.powi(256);
    let mut xs: Vec<f64> = (0..4000).map(|i| -745.2 + 45.2 * i as f64 / 4000.0).collect();
    xs.extend([-708.0, -708.0f64.next_up(), -708.0f64.next_down(), -708.396_418_532_264_1, -745.133_219_101_941_1]);
    let mut out = vec![0.0; xs.len()];
    assert!(apply(MapOp::Exp, &xs, &mut out));
    let mut worst = 0.0f64;
    for (&x, &v) in xs.iter().zip(&out) {
        let h = scale(exp_dd(d(0.5 * x)), 256);
        let t = mul(h, h); // exp(x) * 2^512
        let ulp_scaled = if t.hi / s256 / s256 >= f64::MIN_POSITIVE {
            let a = t.hi.abs();
            f64::from_bits(a.to_bits() + 1) - a
        } else {
            2f64.powi(-1074 + 512)
        };
        let e = (((v * s256 * s256) - t.hi) - t.lo).abs() / ulp_scaled;
        worst = worst.max(e);
        assert!(e < 1.0, "exp({x}) = {v:e}: {e:.3} ulp");
    }
    eprintln!("EDGE exp near underflow: {} points, worst {worst:.3} ulp", xs.len());
}

/// Where Rust std's own asinh / acosh / atanh formulas go wrong, beside
/// R2's, against the true value. Print-only: run with --nocapture.
#[test]
fn std_inverse_hyperbolic_failure_points() {
    let ulp = |v: f64, t: Dd| err_ulps(v, t).abs();
    let acosh_t = |x: f64| ln_of(add(d(x), sqrt(sub(two_prod(x, x), d(1.0)))));
    let atanh_t = |x: f64| scale(ln_of(div(two_sum(1.0, x), two_sum(1.0, -x))), -1);
    eprintln!("STD  function      x                      std error      R2 error");
    for x in [1.0f64 + 1e-15, 1.0 + 1e-12, 1.0 + 1e-9, 1.000001, 1.5] {
        eprintln!("STD  acosh  {x:>22.17}  {:>12.1} ulp  {:>8.3} ulp", ulp(x.acosh(), acosh_t(x)), ulp(sm::acosh(x), acosh_t(x)));
    }
    for x in [-0.999_999_999f64, -0.999, -0.9, 0.9, 0.999_999_999] {
        eprintln!("STD  atanh  {x:>22.17}  {:>12.1} ulp  {:>8.3} ulp", ulp(x.atanh(), atanh_t(x)), ulp(sm::atanh(x), atanh_t(x)));
    }
    for x in [1e308, f64::MAX] {
        eprintln!("STD  asinh  {x:>22.6e}  std = {:e}  R2 = {:.6}  (true {:.6})", x.asinh(), sm::asinh(x), big_log2x(x));
        eprintln!("STD  acosh  {x:>22.6e}  std = {:e}  R2 = {:.6}  (true {:.6})", x.acosh(), sm::acosh(x), big_log2x(x));
    }
}

/// The vector double-double kernels and the scalar in-house functions run
/// the same algorithm (FMA products in one, Dekker's in the other): count
/// how often their bits differ.
#[test]
fn vector_and_scalar_agree() {
    if !has_avx2_fma() { return; }
    let mut s: u64 = 0x2545_F491_4F6C_DD1D;
    let mut rnd = |lo: f64, hi: f64| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; lo + (hi - lo) * ((s >> 11) as f64 / (1u64 << 53) as f64) };
    type C = (&'static str, MapOp, fn(f64) -> f64, f64, f64);
    let cases: [C; 6] = [("asinh", MapOp::Asinh, sm::asinh, -50.0, 50.0), ("acosh", MapOp::Acosh, sm::acosh, 1.0, 50.0),
        ("atanh", MapOp::Atanh, sm::atanh, -0.999, 0.999), ("sinh", MapOp::Sinh, sh::sinh, -21.0, 21.0),
        ("cosh", MapOp::Cosh, sh::cosh, -21.0, 21.0), ("tanh", MapOp::Tanh, sh::tanh, -21.0, 21.0)];
    for (name, op, scalar, lo, hi) in cases {
        let x: Vec<f64> = (0..200_000).map(|_| rnd(lo, hi)).collect();
        let mut v = vec![0.0; x.len()];
        assert!(apply(op, &x, &mut v));
        let diff = x.iter().zip(&v).filter(|(&a, &b)| scalar(a).to_bits() != b.to_bits()).count();
        eprintln!("AGREE {name:6} vector vs scalar: {diff} of {} differ", x.len());
    }
}
