//! R Math functions R2 lacked: inverse hyperbolics, `cospi`/`sinpi`/`tanpi`,
//! `digamma`/`trigamma`, and the log-scale combinatorics `lbeta`,
//! `lchoose`, `lfactorial`. Also `lgamma` for negative arguments.

use r2_kernel::smath;
use super::core::math1;
use crate::{gv, Engine};
use r2_kernel::MapOp;
use r2_types::{Attrs, EnvRef, EvalArg, R2Err, RVal};

macro_rules! unary {
    ($($name:ident => $op:ident),* $(,)?) => {$(
        pub(crate) fn $name(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
            math1(e, a, MapOp::$op)
        }
    )*};
}
unary!(bi_asinh => Asinh, bi_acosh => Acosh, bi_atanh => Atanh,
       bi_cospi => Cospi, bi_sinpi => Sinpi, bi_tanpi => Tanpi,
       bi_digamma => Digamma, bi_trigamma => Trigamma);

/// ln |Gamma(x)| for every real x, as R's `lgamma`: +Inf at 0, -1, -2, ...;
/// negative non-integers by reflection, |Gamma(x)| = pi / |sin(pi x) Gamma(1-x)|.
pub(crate) fn lgamma_r(x: f64) -> f64 {
    if x.is_nan() { return x; }
    if x.is_infinite() { return f64::INFINITY; }
    if x == 1.0 || x == 2.0 { return 0.0; } // exact, as R; Lanczos gives ~1e-15
    if x > 0.0 { return r2_stats::htest::ln_gamma(x); }
    if x == x.floor() { return f64::INFINITY; }
    let s = r2_kernel::scalar_math::sinpi(x).abs();
    smath::ln(std::f64::consts::PI / s) - r2_stats::htest::ln_gamma(1.0 - x)
}

/// Element-wise two-argument function with R's recycling; NA in, NA out.
fn map2(e: &mut Engine, a: &[EvalArg], f: impl Fn(f64, f64) -> f64) -> Result<RVal, R2Err> {
    let x = e.as_reals(&gv(a, 0))?;
    let y = e.as_reals(&gv(a, 1))?;
    if x.is_empty() || y.is_empty() { return Ok(RVal::Numeric(Vec::<Option<f64>>::new().into(), Attrs::default())); }
    let n = x.len().max(y.len());
    let out: Vec<Option<f64>> = (0..n).map(|i| match (x[i % x.len()], y[i % y.len()]) {
        (Some(p), Some(q)) => Some(f(p, q)),
        _ => None,
    }).collect();
    Ok(RVal::Numeric(out.into(), Attrs::default()))
}

/// R's `lbeta(a, b)`: ln B(a, b), cancellation-free for large shapes.
pub(crate) fn bi_lbeta(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    map2(e, a, |p, q| {
        if p < 0.0 || q < 0.0 { f64::NAN }
        else if p == 0.0 || q == 0.0 { f64::INFINITY }
        else if p.is_infinite() || q.is_infinite() { f64::NEG_INFINITY }
        else { r2_stats::betagamma::lbeta(p, q) }
    })
}

fn ln_fast_choose(n: f64, k: f64) -> f64 { -smath::ln(n + 1.0) - r2_stats::betagamma::lbeta(n - k + 1.0, k + 1.0) }

/// R's `choose(n, k)` (nmath/choose.c): a product for small k, else by lbeta.
fn choose(n: f64, k: f64) -> f64 {
    const SMALL: f64 = 30.0;
    if n.is_nan() || k.is_nan() { return n + k; }
    let whole = (n - n.round()).abs() <= 1e-9 * n.abs().max(1.0);
    let mut k = k.round();
    if k < SMALL {
        if n - k < k && n >= 0.0 && whole { k = (n - k).round(); }
        if k < 0.0 { return 0.0; }
        if k == 0.0 { return 1.0; }
        let r = (2..=k as i64).fold(n, |r, j| { let j = j as f64; r * ((n - j + 1.0) / j) });
        return if whole { r.round() } else { r };
    }
    if n < 0.0 {
        let r = choose(-n + k - 1.0, k);
        return if k % 2.0 != 0.0 { -r } else { r };
    }
    if whole {
        let n = n.round();
        if n < k { return 0.0; }
        if n - k < SMALL { return choose(n, n - k); }
        return smath::exp(ln_fast_choose(n, k)).round();
    }
    if n < k - 1.0 {
        let at = n - k + 1.0;
        let sign = if at < 0.0 && (-at).floor() % 2.0 == 0.0 { -1.0 } else { 1.0 };
        return sign * smath::exp(lgamma_r(n + 1.0) - lgamma_r(k + 1.0) - lgamma_r(at));
    }
    smath::exp(ln_fast_choose(n, k))
}

pub(crate) fn bi_choose(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { map2(e, a, choose) }

/// R's `lchoose(n, k)` (nmath/choose.c): ln |choose(n, k)|, k rounded.
fn lchoose(n: f64, k: f64) -> f64 {
    if n.is_nan() || k.is_nan() { return n + k; }
    let k = k.round();
    if k < 2.0 {
        if k < 0.0 { return f64::NEG_INFINITY; }
        if k == 0.0 { return 0.0; }
        return smath::ln(n.abs());
    }
    let fast = ln_fast_choose;
    if n < 0.0 { return lchoose(-n + k - 1.0, k); }
    if n == n.round() {
        if n < k { return f64::NEG_INFINITY; }
        if n - k < 2.0 { return lchoose(n, n - k); }
        return fast(n, k);
    }
    if n < k - 1.0 {
        return lgamma_r(n + 1.0) - lgamma_r(k + 1.0) - lgamma_r(n - k + 1.0);
    }
    fast(n, k)
}

pub(crate) fn bi_lchoose(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    map2(e, a, lchoose)
}

/// `lfactorial(x)` = lgamma(x + 1).
pub(crate) fn bi_lfactorial(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    super::special_maths::map1(e, a, |x| lgamma_r(x + 1.0))
}
