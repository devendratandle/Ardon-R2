//! `nlminb` on the PORT block (r2-numerics::port), with R's signature,
//! control list (partial names), checks, messages, trace and result shape.

use super::args::match_args;
use crate::Engine;
use r2_numerics::port::{Control, Message, Objective, CONTROL_POS};
use r2_types::{rnum, Attrs, EnvRef, ErrKind, EvalArg, R2Err, RVal};
use std::sync::Arc;

fn rt(msg: impl Into<String>) -> R2Err { R2Err { msg: msg.into(), kind: ErrKind::Runtime } }

fn reals(v: &RVal) -> Result<Vec<f64>, R2Err> { Ok(v.as_reals()?.into_iter().map(|z| z.unwrap_or(r2_types::na::NA_CELL)).collect()) }

/// C's `%g`/`%#g` with printf's non-finite spellings (R's Rprintf).
fn c_g(v: f64, prec: Option<usize>, alt: bool) -> String {
    if v.is_nan() { return "nan".into(); }
    if v.is_infinite() { return if v > 0.0 { "inf".into() } else { "-inf".into() }; }
    r2_strings::c_format_g(v, prec, alt)
}

/// R's `sprintf("%g")`: as C's for finite values, R's spellings otherwise.
fn r_g(v: f64) -> String {
    if v.is_nan() { return "NaN".into(); }
    if v.is_infinite() { return if v > 0.0 { "Inf".into() } else { "-Inf".into() }; }
    r2_strings::c_format_g(v, None, false)
}

/// objective/gradient/hessian as R functions of (.par, ...), .par named as `start`.
struct PortProblem<'a> {
    e: &'a mut Engine,
    f: RVal,
    gr: Option<RVal>,
    hs: Option<RVal>,
    dots: Vec<EvalArg>,
    names: Option<Vec<Arc<str>>>,
    env: &'a EnvRef,
}

impl PortProblem<'_> {
    fn call(&mut self, func: &RVal, x: &[f64]) -> Result<RVal, R2Err> {
        let attrs = Attrs { names: self.names.clone(), ..Default::default() };
        let mut args = vec![EvalArg { name: None, value: RVal::Numeric(x.iter().map(|&v| Some(v)).collect::<Vec<_>>().into(), attrs) }];
        args.extend(self.dots.iter().filter(|d| d.name.as_deref() != Some("_call")).cloned());
        self.e.call_fn(func, &args, self.env)
    }
}

impl Objective for PortProblem<'_> {
    type Error = R2Err;
    // asReal(): the first element, NA when there is none
    fn value(&mut self, x: &[f64]) -> Result<f64, R2Err> {
        let f = self.f.clone();
        Ok(reals(&self.call(&f, x)?)?.first().copied().unwrap_or(r2_types::na::NA_CELL))
    }
    fn gradient(&mut self, x: &[f64]) -> Result<Vec<f64>, R2Err> {
        let g = self.gr.clone().expect("gradient");
        reals(&self.call(&g, x)?)
    }
    fn hessian(&mut self, x: &[f64]) -> Result<Vec<f64>, R2Err> {
        let h = self.hs.clone().expect("hessian");
        let n = x.len();
        match self.call(&h, x)? {
            RVal::Matrix(m) if m.nrow == n && m.ncol == n => Ok(m.data.to_vec()),
            _ => Err(rt(format!("Hessian function must return a square numeric matrix of order {n}"))),
        }
    }
    fn has_gradient(&self) -> bool { self.gr.is_some() }
    fn has_hessian(&self) -> bool { self.hs.is_some() }
    fn error(&self, msg: String) -> R2Err { rt(msg) }
    fn warning(&mut self, msg: &str) { self.e.warnings.push(format!("Warning: {msg}")); }
    // port.c DITSUM: "%3d:%#14.8g:" then " %#8g" per parameter
    fn trace(&mut self, niter: i32, f: f64, x: &[f64]) {
        let mut line = format!("{niter:>3}:{:>14}:", c_g(f, Some(8), true));
        for &v in x { line.push_str(&format!(" {:>8}", c_g(v, None, true))); }
        soutln!("{line}");
    }
}

/// `control = list(...)`: names partially matched against port_cpos, the
/// rest warned about and dropped, as R's nlminb.
fn read_control(e: &mut Engine, ctl: Option<&RVal>) -> Result<Control, R2Err> {
    let mut c = Control::default();
    let items = match ctl {
        None | Some(RVal::Null) => return Ok(c),
        Some(RVal::List(items, _)) if items.is_empty() => return Ok(c),
        Some(RVal::List(items, _)) if items.iter().all(|(k, _)| k.is_some()) => items,
        Some(_) => return Err(rt("'control' argument must be a named list")),
    };
    let mut bad = Vec::new();
    for (k, v) in items {
        let k = k.as_deref().unwrap_or("");
        // pmatch: an exact match, else one unique prefix match
        let pos = CONTROL_POS.iter().position(|(n, _)| *n == k).or_else(|| {
            let hits: Vec<usize> = (0..CONTROL_POS.len()).filter(|&i| !k.is_empty() && CONTROL_POS[i].0.starts_with(k)).collect();
            if hits.len() == 1 { Some(hits[0]) } else { None }
        });
        let Some(pos) = pos else { bad.push(format!("'{k}'")); continue };
        let val = reals(v)?.first().copied().unwrap_or(r2_types::na::NA_CELL);
        let as_int = || -> i32 { if val.is_finite() { val.trunc() as i32 } else { i32::MIN } };
        match CONTROL_POS[pos].0 {
            "eval.max" => c.eval_max = Some(as_int()),
            "iter.max" | "maxiter" => c.iter_max = Some(as_int()),
            "trace" => c.trace = Some(as_int()),
            "abs.tol" => c.abs_tol = Some(val),
            "rel.tol" => c.rel_tol = Some(val),
            "x.tol" => c.x_tol = Some(val),
            "xf.tol" => c.xf_tol = Some(val),
            "step.min" => c.step_min = Some(val),
            "step.max" => c.step_max = Some(val),
            "sing.tol" => c.sing_tol = Some(val),
            "scale.init" => c.scale_init = Some(val),
            _ => c.diff_g = Some(val),
        }
    }
    if !bad.is_empty() {
        // R: ngettext(length(nap), ...) counts every control name, not the bad ones
        let what = if items.len() == 1 { "element" } else { "elements" };
        e.warnings.push(format!("Warning: unrecognized control {what} named {} ignored", bad.join(", ")));
    }
    Ok(c)
}

/// `nlminb(start, objective, gradient = NULL, hessian = NULL, ..., scale = 1,
/// control = list(), lower = -Inf, upper = Inf)`.
pub(crate) fn bi_nlminb(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("nlminb", a, &["start", "objective", "gradient", "hessian", "...", "scale", "control", "lower", "upper"])?;
    let start_v = m.get("start").cloned().ok_or_else(|| rt("argument \"start\" is missing, with no default"))?;
    let names = match &start_v { RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) => at.names.clone(), _ => None };
    let start = reals(&start_v)?;
    let n = start.len();
    let ctl = read_control(e, m.get("control"))?;
    let f = m.get("objective").cloned().ok_or_else(|| rt("argument \"objective\" is missing, with no default"))?;
    let gr = m.get("gradient").filter(|g| !matches!(g, RVal::Null)).cloned();
    let mut hs = None;
    if gr.is_some() {
        if let Some(h) = m.get("hessian").filter(|h| !matches!(h, RVal::Null)) {
            if matches!(h, RVal::Logical(..)) { return Err(rt("logical 'hessian' argument not allowed.  See documentation.")); }
            hs = Some(h.clone());
        }
    }
    let rep = |k: &str, dflt: f64| -> Result<Vec<f64>, R2Err> {
        let v = match m.get(k) { Some(x) => reals(x)?, None => vec![dflt] };
        Ok(if v.is_empty() { Vec::new() } else { (0..n).map(|i| v[i % v.len()]).collect() })
    };
    let raw = |k: &str, dflt: f64| -> Result<Vec<f64>, R2Err> { m.get(k).map(reals).unwrap_or(Ok(vec![dflt])) };
    let (lo_raw, up_raw) = (raw("lower", f64::NEG_INFINITY)?, raw("upper", f64::INFINITY)?);
    // any(lower != -Inf) || any(upper != Inf); NA compares as a bound
    let bounded = lo_raw.iter().any(|&b| b != f64::NEG_INFINITY) || up_raw.iter().any(|&b| b != f64::INFINITY);
    let (lower, upper) = (rep("lower", f64::NEG_INFINITY)?, rep("upper", f64::INFINITY)?);
    let scale = rep("scale", 1.0)?;
    if n == 0 || scale.len() != n { return Err(rt("'d' must be a nonempty numeric (double) vector")); }
    let bounds = if bounded && lower.len() == n && upper.len() == n { Some((lower.as_slice(), upper.as_slice())) } else { None };
    let dots = m.dots.clone();
    let mut prob = PortProblem { e, f, gr, hs, dots, names: names.clone(), env };
    let r = r2_numerics::port::nlminb(&mut prob, &start, &scale, &ctl, bounds)?;
    let message = match r.message() {
        Message::Text(s) => s,
        Message::Control(k, v) => format!("'control' component '{k}' = {}, is out of range", r_g(v)),
        Message::Port(i, v) => format!("V[IV[1]] = V[{i}] = {} is out of range (see PORT docu.)", r_g(v)),
    };
    let int = |k: i32| RVal::Integer(vec![Some(k)].into(), Attrs::default());
    let evals_names = Some(vec![Arc::from("function"), Arc::from("gradient")]);
    Ok(RVal::list(vec![
        (Some(Arc::from("par")), RVal::Numeric(r.par.iter().map(|&v| Some(v)).collect::<Vec<_>>().into(), Attrs { names, ..Default::default() })),
        (Some(Arc::from("objective")), rnum(r.objective)),
        (Some(Arc::from("convergence")), int(r.convergence())),
        (Some(Arc::from("iterations")), int(r.iterations)),
        (Some(Arc::from("evaluations")), RVal::Integer(vec![Some(r.f_evals), Some(r.g_evals)].into(), Attrs { names: evals_names, ..Default::default() })),
        (Some(Arc::from("message")), RVal::Character(vec![Some(Arc::from(message.as_str()))].into(), Attrs::default())),
    ]))
}
