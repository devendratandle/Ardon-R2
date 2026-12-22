#![allow(clippy::disallowed_methods)] // the reference starts from std's ln on purpose
//! smath against the true value (double-double, vmath_ref.rs), on both the
//! fused and the plain path, and against the vector kernels bit for bit.
use super::truth::*;
use super::{apply, has_avx2_fma};
use crate::smath::{self, Fused, Plain};
use crate::MapOp;

/// Positive finite doubles spread over every binade, subnormals included.
fn every_binade(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        let v = f64::from_bits(s & 0x7FFF_FFFF_FFFF_FFFF);
        if v.is_finite() && v > 0.0 { v } else { 1.5 }
    }).collect()
}

/// Error in ulps; a subnormal exp result is measured in units of the
/// smallest subnormal (the reference scaled by 2^1074, never rounded).
fn err(name: &str, x: f64, v: f64, t: &dyn Fn(f64) -> Dd) -> f64 {
    if name == "exp" && v < f64::MIN_POSITIVE {
        let u = exp_dd_shift(d(x), 1074);
        return ((v * 2f64.powi(1000) * 2f64.powi(74) - u.hi) - u.lo).abs();
    }
    err_ulps(v, t(x)).abs()
}

fn worst(name: &str, xs: &[f64], f: impl Fn(f64) -> f64, t: &dyn Fn(f64) -> Dd) -> (f64, f64) {
    xs.iter().map(|&x| (err(name, x, f(x), t), x))
        .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
}

#[test]
fn explog_under_one_ulp_on_both_paths() {
    let mut ex = grid(-745.1, 709.78, 40_000, 11);
    ex.extend(grid(-1.0, 1.0, 20_000, 12));
    let lx = every_binade(60_000, 13);
    let mut near1 = grid(0.7, 1.4, 20_000, 14);
    near1.extend(lx.iter().copied());
    let l2 = ln_dd(2.0);
    let l10 = ln_dd(10.0);
    let cases: [(&str, &[f64], fn(f64) -> f64, fn(f64) -> f64, Box<dyn Fn(f64) -> Dd>); 4] = [
        ("exp", &ex, smath::exp, smath::exp_g::<Plain>, Box::new(|x| exp_dd(d(x)))),
        ("ln", &near1, smath::ln, smath::ln_g::<Plain>, Box::new(ln_dd)),
        ("log2", &near1, smath::log2, smath::log2_g::<Plain>, Box::new(move |x| div(ln_dd(x), l2))),
        ("log10", &near1, smath::log10, smath::log10_g::<Plain>, Box::new(move |x| div(ln_dd(x), l10))),
    ];
    for (name, xs, fused, plain, t) in cases {
        let xs: Vec<f64> = xs.iter().copied().filter(|&x| fused(x) != 0.0).collect();
        let (wf, xf) = worst(name, &xs, fused, &*t);
        let (wp, xp) = worst(name, &xs, plain, &*t);
        eprintln!("smath {name:5}: fused max {wf:.3} ulp at {xf:e}, plain max {wp:.3} ulp at {xp:e}");
        assert!(wf < 1.0, "{name} fused {wf} ulp at {xf:e}");
        assert!(wp < 1.0, "{name} plain {wp} ulp at {xp:e}");
    }
}

#[test]
fn explog_special_values_and_exact_cases() {
    let e = smath::exp;
    assert_eq!(e(0.0), 1.0);
    assert_eq!(e(-0.0), 1.0);
    assert_eq!(e(f64::INFINITY), f64::INFINITY);
    assert_eq!(e(f64::NEG_INFINITY).to_bits(), 0);
    assert!(e(f64::NAN).is_nan());
    assert_eq!(e(709.79), f64::INFINITY);
    assert_eq!(e(-745.2).to_bits(), 0);
    assert_eq!(e(-745.13).to_bits(), 1, "smallest subnormal");
    for f in [smath::ln, smath::log2, smath::log10] {
        assert_eq!(f(1.0).to_bits(), 0);
        assert_eq!(f(0.0), f64::NEG_INFINITY);
        assert_eq!(f(-0.0), f64::NEG_INFINITY);
        assert!(f(-1.0).is_nan() && f(f64::NEG_INFINITY).is_nan() && f(f64::NAN).is_nan());
        assert_eq!(f(f64::INFINITY), f64::INFINITY);
    }
    for k in -1074..=1023 {
        assert_eq!(smath::log2(2f64.powi(k)), k as f64, "log2(2^{k})");
        assert_eq!(crate::smath::log2_g::<Plain>(2f64.powi(k)), k as f64);
    }
    for n in 0..=22 {
        let x = format!("1e{n}").parse::<f64>().unwrap();
        assert_eq!(smath::log10(x), n as f64, "log10(1e{n}) fused");
        assert_eq!(crate::smath::log10_g::<Plain>(x), n as f64, "log10(1e{n}) plain");
    }
}

/// On an AVX2+FMA machine a value gets the same bits from smath and from
/// the vector kernel, inside the kernel's range and outside it.
#[test]
fn explog_scalar_equals_vector_bits() {
    if !has_avx2_fma() { return; }
    let mut xs = grid(-750.0, 712.0, 40_000, 21);
    xs.extend(every_binade(40_000, 22));
    for (op, f) in [(MapOp::Exp, smath::exp as fn(f64) -> f64), (MapOp::Ln, smath::ln)] {
        let mut out = vec![0.0; xs.len()];
        assert!(apply(op, &xs, &mut out));
        for (&x, &o) in xs.iter().zip(&out) {
            let s = f(x);
            assert!(s.to_bits() == o.to_bits() || (s.is_nan() && o.is_nan()), "{op:?}({x:e}): smath {s:e}, vector {o:e}");
        }
    }
    let _ = smath::exp_g::<Fused>; // the fused path is what `smath::exp` runs here
}
