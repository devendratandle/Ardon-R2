//! `optim` and `optimHess` on the layer-4 block (r2-numerics::optim), with
//! R's signature, control list, checks, messages and result shape.
//! Methods: "Nelder-Mead" (default), "BFGS", "CG", "L-BFGS-B" (bounds),
//! "Brent" (R's 1-D path, `optimize` on Brent's fmin) and "SANN" (on R's RNG
//! stream, so set.seed gives R's path).

use super::args::match_args;
use crate::Engine;
use r2_numerics::optim::{Control, Method, Problem};
use r2_types::{rnum, Attrs, EnvRef, ErrKind, EvalArg, R2Err, RVal};
use std::sync::Arc;

fn rt(msg: impl Into<String>) -> R2Err { R2Err { msg: msg.into(), kind: ErrKind::Runtime } }

/// fn and gr as R functions of (par, ...), par carrying the names of the
/// starting vector.
struct RProblem<'a> {
    e: &'a mut Engine,
    f: RVal,
    gr: Option<RVal>,
    dots: Vec<EvalArg>,
    names: Option<Vec<Arc<str>>>,
    env: &'a EnvRef,
}

impl RProblem<'_> {
    fn call(&mut self, func: &RVal, x: &[f64]) -> Result<RVal, R2Err> {
        let attrs = Attrs { names: self.names.clone(), ..Default::default() };
        let mut args = vec![EvalArg { name: None, value: RVal::Numeric(x.iter().map(|&v| Some(v)).collect::<Vec<_>>().into(), attrs) }];
        args.extend(self.dots.iter().filter(|d| d.name.as_deref() != Some("_call")).cloned());
        self.e.call_fn(func, &args, self.env)
    }
}

impl Problem for RProblem<'_> {
    type Error = R2Err;
    fn value(&mut self, x: &[f64]) -> Result<f64, R2Err> {
        let f = self.f.clone();
        let v = self.call(&f, x)?.as_reals()?;
        if v.len() != 1 { return Err(rt(format!("objective function in optim evaluates to length {} not 1", v.len()))); }
        Ok(v[0].unwrap_or(f64::NAN))
    }
    fn gradient(&mut self, x: &[f64]) -> Option<Result<Vec<f64>, R2Err>> {
        let g = self.gr.clone()?;
        Some(self.call(&g, x).and_then(|v| v.as_reals()).map(|v| v.into_iter().map(|z| z.unwrap_or(f64::NAN)).collect()))
    }
    fn error(&self, msg: String) -> R2Err { rt(msg) }
    fn norm_rand(&mut self) -> f64 { r2_stats::mt::c_norm() }
    fn unif_rand(&mut self) -> f64 { r2_stats::mt::c_unif() }
    fn has_gradient(&self) -> bool { self.gr.is_some() }
}

fn reals(v: &RVal) -> Result<Vec<f64>, R2Err> { Ok(v.as_reals()?.into_iter().map(|z| z.unwrap_or(f64::NAN)).collect()) }

/// `control = list(...)` onto R's defaults; unknown names warn, as in R.
/// Also returns `warn.1d.NelderMead`.
fn read_control(e: &mut Engine, ctl: Option<&RVal>, n: usize, method: Method) -> Result<(Control, bool), R2Err> {
    let mut c = Control::new(n, method);
    let mut warn1d = true;
    let Some(RVal::List(items, _)) = ctl else { return Ok((c, warn1d)) };
    let mut unknown = Vec::new();
    let mut tol_named = false;
    for (k, v) in items {
        let Some(k) = k.as_deref() else { continue };
        let one = || -> Result<f64, R2Err> { v.scalar_f64()?.ok_or_else(|| rt(format!("control${k} is NA"))) };
        let vec_n = |what: &str| -> Result<Vec<f64>, R2Err> {
            let x = reals(v)?;
            if x.len() != n { return Err(rt(format!("'{what}' is of the wrong length"))); }
            Ok(x)
        };
        match k {
            "fnscale" => c.fnscale = one()?,
            "parscale" => c.parscale = vec_n("parscale")?,
            "ndeps" => c.ndeps = vec_n("ndeps")?,
            "maxit" => c.maxit = one()?.max(0.0) as usize,
            "abstol" => { c.abstol = one()?; tol_named = true; }
            "reltol" => { c.reltol = one()?; tol_named = true; }
            "alpha" => c.alpha = one()?,
            "beta" => c.beta = one()?,
            "gamma" => c.gamma = one()?,
            "type" => c.cg_type = one()? as i32,
            "lmm" => c.lmm = one()?.max(0.0) as usize,
            "factr" => c.factr = one()?,
            "pgtol" => c.pgtol = one()?,
            "warn.1d.NelderMead" => warn1d = one()? != 0.0,
            "tmax" => c.tmax = one()?.max(0.0) as usize,
            "temp" => c.temp = one()?,
            "trace" | "REPORT" => {}
            other => unknown.push(other.to_string()),
        }
    }
    if !unknown.is_empty() { e.warnings.push(format!("Warning: unknown names in control: {}", unknown.join(", "))); }
    if method == Method::Lbfgsb && tol_named {
        e.warnings.push("Warning: method L-BFGS-B uses 'factr' (and 'pgtol') instead of 'reltol' and 'abstol'".into());
    }
    Ok((c, warn1d))
}

fn method_of(m: &super::args::Matched) -> Result<String, R2Err> {
    Ok(match m.get("method") {
        Some(RVal::Character(v, _)) => v.first().cloned().flatten().map(|s| s.to_string()).unwrap_or_else(|| "Nelder-Mead".into()),
        Some(_) => return Err(rt("'method' must be a character string")),
        None => "Nelder-Mead".into(),
    })
}

fn named_par(x: &[f64], names: &Option<Vec<Arc<str>>>) -> RVal {
    RVal::Numeric(x.iter().map(|&v| Some(v)).collect::<Vec<_>>().into(), Attrs { names: names.clone(), ..Default::default() })
}

fn hessian_matrix(h: Vec<f64>, n: usize, names: &Option<Vec<Arc<str>>>) -> RVal {
    let mut m = r2_types::Matrix::new(h, n, n);
    m.row_names = names.clone();
    m.col_names = names.clone();
    RVal::Matrix(m)
}

pub(crate) fn bi_optim(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("optim", a, &["par", "fn", "gr", "...", "method", "lower", "upper", "control", "hessian"])?;
    let par_v = m.get("par").cloned().ok_or_else(|| rt("argument \"par\" is missing, with no default"))?;
    let names = match &par_v { RVal::Numeric(_, at) | RVal::Integer(_, at) => at.names.clone(), _ => None };
    let par = reals(&par_v)?;
    let n = par.len();
    let f = m.get("fn").cloned().ok_or_else(|| rt("argument \"fn\" is missing, with no default"))?;
    let gr = m.get("gr").filter(|g| !matches!(g, RVal::Null)).cloned();
    let method_name = method_of(&m)?;
    let hessian = match m.get("hessian") {
        Some(RVal::Logical(l, _)) => l.first().copied().flatten().unwrap_or(false),
        Some(v) => v.scalar_f64()?.is_some_and(|x| x != 0.0),
        None => false,
    };
    let mut method = match method_name.as_str() {
        "Nelder-Mead" => Some(Method::NelderMead),
        "BFGS" => Some(Method::Bfgs),
        "CG" => Some(Method::Cg),
        "L-BFGS-B" => Some(Method::Lbfgsb),
        "Brent" => None,
        "SANN" => Some(Method::Sann),
        other => return Err(rt(format!("'arg' should be one of \"Nelder-Mead\", \"BFGS\", \"CG\", \"L-BFGS-B\", \"SANN\", \"Brent\" (got \"{other}\")"))),
    };
    // lower/upper recycled to length(par), as.double(rep_len(...)).
    let bound = |k: &str, dflt: f64| -> Result<Vec<f64>, R2Err> {
        let v = match m.get(k) { Some(x) => reals(x)?, None => vec![dflt] };
        if v.is_empty() { return Ok(vec![f64::NAN; n]); }
        Ok((0..n).map(|i| v[i % v.len()]).collect())
    };
    let (lower, upper) = (bound("lower", f64::NEG_INFINITY)?, bound("upper", f64::INFINITY)?);
    // R: bounds with another method warn and switch to L-BFGS-B.
    if lower.iter().any(|&b| b > f64::NEG_INFINITY) || upper.iter().any(|&b| b < f64::INFINITY) {
        if matches!(method, Some(Method::NelderMead | Method::Bfgs | Method::Cg | Method::Sann)) {
            e.warnings.push("Warning: bounds can only be used with method L-BFGS-B (or Brent)".into());
            method = Some(Method::Lbfgsb);
        }
    }
    let (mut ctl, warn1d) = read_control(e, m.get("control"), n, method.unwrap_or(Method::Bfgs))?;
    ctl.lower = lower.clone();
    ctl.upper = upper.clone();
    let dots = m.dots.clone();
    if method == Some(Method::NelderMead) && n == 1 && warn1d {
        e.warnings.push("Warning: one-dimensional optimization by Nelder-Mead is unreliable:\nuse \"Brent\" or optimize() directly".into());
    }
    let mut prob = RProblem { e, f, gr, dots, names: names.clone(), env };
    let (par_out, value, counts, conv, message) = match method {
        Some(meth) => {
            // SANN draws in a compiled section: R's GetRNGstate ... PutRNGstate
            if meth == Method::Sann { r2_stats::mt::c_begin(); }
            let r = r2_numerics::optim::optim(&mut prob, &par, meth, &ctl);
            if meth == Method::Sann { if r.is_ok() { r2_stats::mt::c_end() } else { r2_stats::mt::c_abort() } }
            let r = r?;
            (r.par, r.value, [Some(r.fncount as i32), r.grcount.map(|g| g as i32)], r.fail, r.message)
        }
        None => {
            // R: optimize(function(par) fn(par, ...)/fnscale, lower, upper, tol = reltol)
            if n != 1 { return Err(rt("method = \"Brent\" is only available for one-dimensional optimization")); }
            let (lo, hi) = (lower.first().copied().unwrap_or(f64::NEG_INFINITY), upper.first().copied().unwrap_or(f64::INFINITY));
            if !lo.is_finite() || !hi.is_finite() { return Err(rt("'lower' and 'upper' must be finite values")); }
            let fs = ctl.fnscale;
            let x = r2_numerics::fmin(|x| prob.value(&[x]).map(|v| v / fs), lo, hi, ctl.reltol)?;
            let v = prob.value(&[x])?;
            (vec![x], v / fs * fs, [None, None], 0, None)
        }
    };
    let counts_names = Some(vec![Arc::from("function"), Arc::from("gradient")]);
    let mut items: Vec<(Option<Arc<str>>, RVal)> = vec![
        (Some(Arc::from("par")), named_par(&par_out, &names)),
        (Some(Arc::from("value")), rnum(value)),
        (Some(Arc::from("counts")), RVal::Integer(counts.to_vec().into(), Attrs { names: counts_names, ..Default::default() })),
        (Some(Arc::from("convergence")), RVal::Integer(vec![Some(conv)].into(), Attrs::default())),
        (Some(Arc::from("message")), match message { Some(s) => RVal::Character(vec![Some(Arc::from(s.as_str()))], Attrs::default()), None => RVal::Null }),
    ];
    if hessian {
        let h = r2_numerics::optim::optimhess(&mut prob, &par_out, &ctl)?;
        items.push((Some(Arc::from("hessian")), hessian_matrix(h, n, &names)));
    }
    Ok(RVal::list(items))
}

/// `optimHess(par, fn, gr = NULL, ..., control = list())`.
pub(crate) fn bi_optim_hess(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("optimHess", a, &["par", "fn", "gr", "...", "control"])?;
    let par_v = m.get("par").cloned().ok_or_else(|| rt("argument \"par\" is missing, with no default"))?;
    let names = match &par_v { RVal::Numeric(_, at) | RVal::Integer(_, at) => at.names.clone(), _ => None };
    let par = reals(&par_v)?;
    let n = par.len();
    let f = m.get("fn").cloned().ok_or_else(|| rt("argument \"fn\" is missing, with no default"))?;
    let gr = m.get("gr").filter(|g| !matches!(g, RVal::Null)).cloned();
    let (ctl, _) = read_control(e, m.get("control"), n, Method::Bfgs)?;
    let dots = m.dots.clone();
    let mut prob = RProblem { e, f, gr, dots, names: names.clone(), env };
    let h = r2_numerics::optim::optimhess(&mut prob, &par, &ctl)?;
    Ok(hessian_matrix(h, n, &names))
}
