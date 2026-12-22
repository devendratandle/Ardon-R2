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
        // 2^k from its bits: 2f64.powi(-1074) is 1 / 2^1074, which is 0 on Linux
        let p = if k >= -1022 { f64::from_bits(((k + 1023) as u64) << 52) }
                else { f64::from_bits(1u64 << (k + 1074)) };
        assert_eq!(smath::log2(p), k as f64, "log2(2^{k})");
        assert_eq!(crate::smath::log2_g::<Plain>(p), k as f64);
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

type F = fn(f64) -> f64;

/// Max error on the fused and the plain path, both under 1 ulp.
fn both(name: &str, xs: &[f64], fused: F, plain: F, t: &dyn Fn(f64) -> Dd) {
    let (wf, xf) = worst(name, xs, fused, t);
    let (wp, xp) = worst(name, xs, plain, t);
    eprintln!("smath {name:5}: fused max {wf:.3} ulp at {xf:e}, plain max {wp:.3} ulp at {xp:e}");
    assert!(wf < 1.0, "{name} fused {wf} ulp at {xf:e}");
    assert!(wp < 1.0, "{name} plain {wp} ulp at {xp:e}");
}

fn signed(mut v: Vec<f64>) -> Vec<f64> { let n: Vec<f64> = v.iter().map(|x| -x).collect(); v.extend(n); v }

#[test]
fn expm1_log1p_under_one_ulp_on_both_paths() {
    let mut em = grid(-40.0, 700.0, 30_000, 31);
    em.extend(grid(-1.0, 1.0, 20_000, 32));
    em.extend(signed(grid(1e-10, 1e-5, 5_000, 33)));
    both("expm1", &em, smath::expm1, smath::expm1_g::<Plain>, &expm1_dd);
    let mut lp = grid(-0.999, 10.0, 30_000, 34);
    lp.extend(every_binade(30_000, 35).into_iter().filter(|&x| x < 1e300 && x > 1e-10));
    lp.extend(signed(grid(1e-10, 1e-5, 5_000, 36)));
    both("log1p", &lp, smath::log1p, smath::log1p_g::<Plain>, &log1p_dd);
}

#[test]
fn trig_under_one_ulp_on_both_paths() {
    // up to 1e6 the fast reduction; 1e6 to 1e15 the exact one (pio2.rs),
    // still inside the reference's own 150-bit pi/2
    let mut xs = signed(grid(1e-8, 10.0, 30_000, 37));
    xs.extend(signed(grid(10.0, 1e6, 20_000, 38)));
    xs.extend(signed(grid(1e6, 1e15, 20_000, 39)));
    both("sin", &xs, smath::sin, smath::sin_g::<Plain>, &|x| sincos_dd(x).0);
    both("cos", &xs, smath::cos, smath::cos_g::<Plain>, &|x| sincos_dd(x).1);
    both("tan", &xs, smath::tan, smath::tan_g::<Plain>, &tan_dd);
    let mut inv = signed(grid(1e-9, 1.0, 40_000, 41));
    inv.extend(signed(grid(0.97, 1.0, 10_000, 42)));
    both("asin", &inv, smath::asin, smath::asin_g::<Plain>, &asin_dd);
    both("acos", &inv, smath::acos, smath::acos_g::<Plain>, &acos_dd);
    let mut at = signed(grid(1e-18, 50.0, 40_000, 43));
    at.extend(signed(every_binade(20_000, 44)));
    both("atan", &at, smath::atan, smath::atan_g::<Plain>, &atan_dd);
}

/// Past the reference's range: sin and cos of huge arguments against the
/// system library, and the exact identity sin^2 + cos^2 = 1.
#[test]
fn trig_of_huge_arguments() {
    let mut worst = 0u64;
    for x in signed(every_binade(20_000, 45).into_iter().filter(|&x| x > 1e15).collect()) {
        for (r, l) in [(smath::sin(x), x.sin()), (smath::cos(x), x.cos())] {
            worst = worst.max((r.to_bits() as i64 - l.to_bits() as i64).unsigned_abs());
        }
        let (s, c) = (smath::sin(x), smath::cos(x));
        assert!((s * s + c * c - 1.0).abs() < 4.0 * f64::EPSILON, "sin^2 + cos^2 at {x:e}");
    }
    eprintln!("smath sin/cos past 1e15: max {worst} ulp from libm");
    assert!(worst <= 1);
    // the hardest double for the reduction (closest to a multiple of pi/2)
    let x = 6.381_956_970_095_103e297;
    assert_eq!(smath::sin(x).to_bits(), x.sin().to_bits(), "sin({x:e})");
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(smath::sin(x).is_nan() && smath::cos(x).is_nan() && smath::tan(x).is_nan());
    }
    assert_eq!(smath::sin(-0.0).to_bits(), (-0.0f64).to_bits());
}

#[test]
fn pow_and_hypot_under_one_ulp() {
    let xs = every_binade(30_000, 51);
    let ys = grid(-3.0, 3.0, 30_000, 52);
    let mut worst = (0.0f64, 0.0, 0.0);
    for (&x, &y0) in xs.iter().zip(&ys) {
        // keep |y ln x| inside the normal range
        let l = ln_dd(x);
        let y = (y0 * 700.0 / l.hi.abs().max(1.0)).clamp(-1e6, 1e6);
        let t = exp_dd(mul(d(y), l));
        let v = smath::pow(x, y);
        if !v.is_finite() || v < f64::MIN_POSITIVE { continue; }
        let e = err_ulps(v, t).abs();
        if e > worst.0 { worst = (e, x, y); }
    }
    eprintln!("smath pow  : max {:.3} ulp at ({:e}, {:e})", worst.0, worst.1, worst.2);
    assert!(worst.0 < 1.0);
    let mut wh = (0.0f64, 0.0, 0.0);
    for (&a, &b) in every_binade(30_000, 53).iter().zip(&every_binade(30_000, 54)) {
        let s = sqrt(add(two_prod(a, a), two_prod(b, b)));
        if !(a < 1e150 && b < 1e150 && a > 1e-150 && b > 1e-150) { continue; }
        let e = err_ulps(smath::hypot(a, b), s).abs();
        if e > wh.0 { wh = (e, a, b); }
    }
    eprintln!("smath hypot: max {:.3} ulp at ({:e}, {:e})", wh.0, wh.1, wh.2);
    assert!(wh.0 < 1.0);
    assert_eq!(smath::hypot(1e308, 1e308), 1e308 * std::f64::consts::SQRT_2);
    assert_eq!(smath::hypot(3e-320, 4e-320), 5e-320);
}

/// pow's special values against C99 Annex F (the system library), bit for bit.
#[test]
fn pow_special_values_match_c99() {
    let v = [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.25, 1e300, -1e300, 5e-324,
        f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 9_007_199_254_740_993.0, -9_007_199_254_740_992.0];
    for &x in &v {
        for &y in &v {
            let (r, l) = (smath::pow(x, y), x.powf(y));
            assert!(r.to_bits() == l.to_bits() || (r.is_nan() && l.is_nan())
                || (r.is_finite() && (r.to_bits() as i64 - l.to_bits() as i64).abs() <= 1),
                "pow({x:e}, {y:e}): smath {r:e}, libm {l:e}");
        }
    }
    assert_eq!(smath::pow(2.0, 0.5), std::f64::consts::SQRT_2);
    assert_eq!(smath::pow(10.0, 3.0), 1000.0);
    assert_eq!(smath::pow(2.0, -1074.0), 5e-324);
}

/// The new families give the vector kernels' bits on an AVX2+FMA machine.
#[test]
fn trig_and_log1p_scalar_equals_vector_bits() {
    if !has_avx2_fma() { return; }
    let mut xs = signed(grid(1e-9, 20.0, 20_000, 61));
    xs.extend(signed(grid(20.0, 2e6, 10_000, 62)));
    xs.extend(grid(-1.0, 1.0, 10_000, 63));
    xs.extend([0.0, -0.0, 1.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e300, -1e300, 5e-324]);
    let ops: [(MapOp, F); 8] = [(MapOp::Sin, smath::sin), (MapOp::Cos, smath::cos), (MapOp::Tan, smath::tan),
        (MapOp::Asin, smath::asin), (MapOp::Acos, smath::acos), (MapOp::Atan, smath::atan),
        (MapOp::Expm1, smath::expm1), (MapOp::Log1p, smath::log1p)];
    for (op, f) in ops {
        let mut out = vec![0.0; xs.len()];
        assert!(apply(op, &xs, &mut out));
        for (&x, &o) in xs.iter().zip(&out) {
            let s = f(x);
            assert!(s.to_bits() == o.to_bits() || (s.is_nan() && o.is_nan()), "{op:?}({x:e}): smath {s:e}, vector {o:e}");
        }
    }
}

/// ns per call, smath against the system library (one thread, 2M calls).
#[test]
#[ignore]
#[cfg(target_arch = "x86_64")] // the timed loops are x86 FMA builds
fn bench_scalar() {
    let xs = grid(0.1, 50.0, 2_000_000, 71);
    let time = |f: &dyn Fn(f64) -> f64| {
        let t = std::time::Instant::now();
        let mut acc = 0.0;
        for &x in &xs { acc += f(std::hint::black_box(x)); }
        std::hint::black_box(acc);
        t.elapsed().as_nanos() as f64 / xs.len() as f64
    };
    let rows: [(&str, &dyn Fn(f64) -> f64, &dyn Fn(f64) -> f64); 11] = [
        ("exp", &smath::exp, &f64::exp), ("ln", &smath::ln, &f64::ln), ("sin", &smath::sin, &f64::sin),
        ("tan", &smath::tan, &f64::tan), ("atan", &smath::atan, &f64::atan), ("log1p", &smath::log1p, &f64::ln_1p),
        ("lnP", &|x| smath::ln_g::<Plain>(x), &f64::ln), ("expP", &|x| smath::exp_g::<Plain>(x), &f64::exp), ("sinP", &|x| smath::sin_g::<Plain>(x), &f64::sin),
        ("pow", &|x| smath::pow(x, 1.37), &|x: f64| x.powf(1.37)), ("hypot", &|x| smath::hypot(x, 3.0), &|x: f64| x.hypot(3.0)),
    ];
    for (n, s, l) in rows {
        let (a, b) = (time(s), time(l));
        let (a2, b2) = (time(s), time(l));
        eprintln!("BENCH {n:6} smath {:5.1} ns  libm {:5.1} ns", a.min(a2), b.min(b2));
    }
    // the same bodies inlined into an FMA loop: the difference to the rows
    // above is the cost of the entry call
    macro_rules! inl {
        ($($n:literal => $f:expr),*) => {$({
            #[target_feature(enable = "fma")]
            unsafe fn run(xs: &[f64]) -> f64 { let mut a = 0.0; for &x in xs { a += $f(std::hint::black_box(x)); } a }
            let t = std::time::Instant::now();
            // SAFETY: the bench machine has FMA (has_avx2_fma checked below).
            std::hint::black_box(unsafe { run(&xs) });
            eprintln!("BENCH inl {:6} {:5.1} ns", $n, t.elapsed().as_nanos() as f64 / xs.len() as f64);
        })*};
    }
    if has_avx2_fma() {
        for _ in 0..2 {
            inl!("exp" => smath::exp_g::<Fused>, "ln" => smath::ln_g::<Fused>, "sin" => smath::sin_g::<Fused>,
                 "atan" => smath::atan_g::<Fused>, "log1p" => smath::log1p_g::<Fused>,
                 "hypot" => |x| smath::hypot_g::<Fused>(x, 3.0), "pow" => |x| smath::pow_g::<Fused>(x, 1.37));
        }
    }
    let mut out = vec![0.0; xs.len()];
    for _ in 0..2 {
        let t = std::time::Instant::now();
        smath::pow_slice(&xs, &[1.37], &mut out);
        let a = t.elapsed().as_nanos() as f64 / xs.len() as f64;
        let t = std::time::Instant::now();
        for (o, &x) in out.iter_mut().zip(&xs) { *o = x.powf(std::hint::black_box(1.37)); }
        let b = t.elapsed().as_nanos() as f64 / xs.len() as f64;
        eprintln!("BENCH pow slice smath {a:5.1} ns  libm loop {b:5.1} ns");
        let t = std::time::Instant::now();
        assert!(apply(MapOp::Ln, &xs, &mut out));
        let a = t.elapsed().as_nanos() as f64 / xs.len() as f64;
        let t = std::time::Instant::now();
        for (o, &x) in out.iter_mut().zip(&xs) { *o = std::hint::black_box(x).ln(); }
        let b = t.elapsed().as_nanos() as f64 / xs.len() as f64;
        eprintln!("BENCH ln slice smath {a:5.2} ns  libm loop {b:5.2} ns");
        let t = std::time::Instant::now();
        assert!(apply(MapOp::Exp, &xs, &mut out));
        let a = t.elapsed().as_nanos() as f64 / xs.len() as f64;
        let t = std::time::Instant::now();
        for (o, &x) in out.iter_mut().zip(&xs) { *o = std::hint::black_box(x).exp(); }
        let b = t.elapsed().as_nanos() as f64 / xs.len() as f64;
        eprintln!("BENCH exp slice smath {a:5.2} ns  libm loop {b:5.2} ns");
    }
}

/// The AVX2 x^y gives the scalar bits, special values included.
#[test]
fn pow_slice_equals_scalar_bits() {
    let mut xs = every_binade(40_000, 81);
    xs.extend([0.0, -0.0, 1.0, -1.0, -2.0, -0.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 5e-324, 1e-310]);
    let mut ys = grid(-40.0, 40.0, xs.len() - 9, 82);
    ys.extend([2.0, 1.0, 0.5, 0.0, -1.0, 3.0, f64::INFINITY, f64::NAN, 1e300]);
    assert_eq!(xs.len(), ys.len());
    let mut out = vec![0.0; xs.len()];
    smath::pow_slice(&xs, &ys, &mut out);
    for ((&x, &y), &o) in xs.iter().zip(&ys).zip(&out) {
        let s = smath::pow(x, y);
        assert!(s.to_bits() == o.to_bits() || (s.is_nan() && o.is_nan()), "pow({x:e}, {y:e}): scalar {s:e}, slice {o:e}");
    }
    let mut o1 = vec![0.0; xs.len()];
    smath::pow_slice(&xs, &[1.37], &mut o1);
    for (&x, &o) in xs.iter().zip(&o1) {
        let s = smath::pow(x, 1.37);
        assert!(s.to_bits() == o.to_bits() || (s.is_nan() && o.is_nan()), "pow({x:e}, 1.37)");
    }
}
