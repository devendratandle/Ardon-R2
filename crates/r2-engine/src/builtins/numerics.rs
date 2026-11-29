//! `uniroot` and `optimize` on the layer-4 blocks (r2-numerics) and the
//! layer-6 argument matcher, with R's signatures, defaults and results:
//! Brent's zeroin and fmin, `...` passed on to `f`.

use super::args::match_args;
use crate::Engine;
use r2_types::{rnum, EnvRef, ErrKind, EvalArg, R2Err, RVal};
use std::sync::Arc;

/// R's default tolerance for both: .Machine$double.eps^0.25.
const TOL: f64 = 1.220_703_125e-4;

fn num(m: &super::args::Matched, k: &str) -> Result<Option<f64>, R2Err> {
    m.get(k).map(|v| v.scalar_f64()).transpose().map(Option::flatten)
}

/// `lower`/`upper` from themselves or from `interval` (min, max), as R.
fn bounds(fname: &str, m: &super::args::Matched) -> Result<(f64, f64), R2Err> {
    let iv: Vec<f64> = match m.get("interval") {
        Some(v) => v.as_reals()?.into_iter().flatten().collect(),
        None => Vec::new(),
    };
    let lo = num(m, "lower")?.or_else(|| iv.iter().copied().reduce(f64::min));
    let hi = num(m, "upper")?.or_else(|| iv.iter().copied().reduce(f64::max));
    match (lo, hi) {
        (Some(l), Some(h)) if l < h => Ok((l, h)),
        (Some(_), Some(_)) => Err(R2Err { msg: "lower < upper  is not fulfilled".into(), kind: ErrKind::Runtime }),
        _ => Err(R2Err { msg: format!("{fname}: argument \"interval\" is missing, with no default"), kind: ErrKind::Runtime }),
    }
}

/// f(x, ...) as a double.
fn call(e: &mut Engine, f: &RVal, x: f64, dots: &[EvalArg], env: &EnvRef) -> Result<f64, R2Err> {
    let mut args = vec![EvalArg { name: None, value: rnum(x) }];
    args.extend(dots.iter().filter(|d| d.name.as_deref() != Some("_call")).cloned());
    let v = e.call_fn(f, &args, env)?;
    Ok(v.scalar_f64()?.unwrap_or(f64::NAN))
}

fn named(items: Vec<(&str, RVal)>) -> RVal {
    RVal::list(items.into_iter().map(|(k, v)| (Some(Arc::from(k)), v)).collect())
}

pub(crate) fn bi_uniroot(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("uniroot", a, &["f", "interval", "...", "lower", "upper", "f.lower", "f.upper",
        "extendInt", "check.conv", "tol", "maxiter", "trace"])?;
    let f = m.get("f").cloned().ok_or_else(|| R2Err { msg: "uniroot: argument \"f\" is missing".into(), kind: ErrKind::Runtime })?;
    let (lo, hi) = bounds("uniroot", &m)?;
    let tol = num(&m, "tol")?.unwrap_or(TOL);
    let maxit = num(&m, "maxiter")?.unwrap_or(1000.0).max(1.0) as usize;
    let dots = m.dots.clone();
    let flo = match num(&m, "f.lower")? { Some(v) => v, None => call(e, &f, lo, &dots, env)? };
    let fhi = match num(&m, "f.upper")? { Some(v) => v, None => call(e, &f, hi, &dots, env)? };
    if flo.is_nan() || fhi.is_nan() {
        return Err(R2Err { msg: format!("f.{} = f({}) is NA", if flo.is_nan() { "lower" } else { "upper" },
            if flo.is_nan() { "lower" } else { "upper" }), kind: ErrKind::Runtime });
    }
    if flo * fhi > 0.0 {
        return Err(R2Err { msg: "f() values at end points not of opposite sign".into(), kind: ErrKind::Runtime });
    }
    let z = r2_numerics::zeroin(|x| call(e, &f, x, &dots, env), lo, hi, flo, fhi, tol, maxit)?;
    if z.prec < 0.0 { e.warnings.push(format!("Warning: _NOT_ converged in {maxit} iterations")); }
    let froot = call(e, &f, z.root, &dots, env)?;
    Ok(named(vec![
        ("root", rnum(z.root)), ("f.root", rnum(froot)), ("iter", RVal::Integer(vec![Some(z.iter as i32)].into(), Default::default())),
        ("init.it", RVal::Integer(vec![None].into(), Default::default())),
        ("estim.prec", if z.prec < 0.0 { RVal::Numeric(vec![None].into(), Default::default()) } else { rnum(z.prec) }),
    ]))
}

pub(crate) fn bi_optimize(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("optimize", a, &["f", "interval", "...", "lower", "upper", "maximum", "tol"])?;
    let f = m.get("f").cloned().ok_or_else(|| R2Err { msg: "optimize: argument \"f\" is missing".into(), kind: ErrKind::Runtime })?;
    let (lo, hi) = bounds("optimize", &m)?;
    let tol = num(&m, "tol")?.unwrap_or(TOL);
    let maximum = match m.get("maximum") {
        Some(RVal::Logical(l, _)) => l.first().copied().flatten().unwrap_or(false),
        Some(v) => v.scalar_f64()?.map(|x| x != 0.0).unwrap_or(false),
        None => false,
    };
    let dots = m.dots.clone();
    let sign = if maximum { -1.0 } else { 1.0 };
    let x = r2_numerics::fmin(|x| call(e, &f, x, &dots, env).map(|v| sign * v), lo, hi, tol)?;
    let obj = call(e, &f, x, &dots, env)?;
    Ok(named(vec![(if maximum { "maximum" } else { "minimum" }, rnum(x)), ("objective", rnum(obj))]))
}
