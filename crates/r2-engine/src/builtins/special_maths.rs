//! gamma, beta, choose and factorial.

use r2_kernel::smath;
use r2_stats::htest::ln_gamma;
use r2_types::*;
use super::core::*;
use crate::{gv, Engine};

// ── Tier-2 math / special functions ────────────────────────────────

/// Γ(x) via lgamma, with Euler reflection for x ≤ 0.
pub(crate) fn gamma_fn(x: f64) -> f64 {
    if x == f64::INFINITY { x }
    else if x > 0.0 { smath::exp(ln_gamma(x)) }
    else {
        let s = smath::sin(std::f64::consts::PI * x);
        if s == 0.0 { f64::NAN } else { std::f64::consts::PI / (s * smath::exp(ln_gamma(1.0 - x))) }
    }
}
pub(crate) fn choose_fn(n: f64, k: f64) -> f64 {
    let k = k.round();
    if k < 0.0 { return 0.0; }
    if n >= 0.0 && (n - n.round()).abs() < 1e-9 && k <= n {
        smath::exp(ln_gamma(n + 1.0) - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0)).round()
    } else {
        let mut r = 1.0;
        for i in 0..(k as i64) { r *= (n - i as f64) / ((i + 1) as f64); }
        r
    }
}
pub(crate) fn map1(e: &mut Engine, a: &[EvalArg], f: impl Fn(f64) -> f64) -> Result<RVal, R2Err> {
    let xs = e.as_reals(&gv(a,0))?;
    let out: Vec<Option<f64>> = xs.into_iter().map(|o| o.map(&f)).collect();
    Ok(math1_wrap(&gv(a,0), out))
}
pub(crate) fn bi_gamma(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { map1(e, a, gamma_fn) }
pub(crate) fn bi_lgamma(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { map1(e, a, super::math_extra::lgamma_r) }
pub(crate) fn bi_factorial(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { map1(e, a, |x| gamma_fn(x + 1.0)) }
pub(crate) fn bi_beta(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let aa = e.as_reals(&gv(a,0))?; let bb = e.as_reals(&gv(a,1))?;
    let m = aa.len().max(bb.len());
    if aa.is_empty() || bb.is_empty() { return Ok(RVal::Numeric(vec![].into(), Attrs::default())); }
    let out: Vec<Option<f64>> = (0..m).map(|i| match (aa[i % aa.len()], bb[i % bb.len()]) {
        (Some(x), Some(y)) => Some(smath::exp(ln_gamma(x) + ln_gamma(y) - ln_gamma(x + y))),
        _ => None,
    }).collect();
    Ok(RVal::Numeric(out.into(), Attrs::default()))
}
pub(crate) fn bi_choose(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let ns = e.as_reals(&gv(a,0))?; let ks = e.as_reals(&gv(a,1))?;
    if ns.is_empty() || ks.is_empty() { return Ok(RVal::Numeric(vec![].into(), Attrs::default())); }
    let m = ns.len().max(ks.len());
    let out: Vec<Option<f64>> = (0..m).map(|i| match (ns[i % ns.len()], ks[i % ks.len()]) {
        (Some(n), Some(k)) => Some(choose_fn(n, k)),
        _ => None,
    }).collect();
    Ok(RVal::Numeric(out.into(), Attrs::default()))
}

