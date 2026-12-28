//! Small builtins of the session and thin adapters to the domain crates:
//! `source()`, `system.time()`, dates and time series, `any`/`all`, `stop`,
//! `warning`, `message`, `ls`, `rm`, `glm()` and `confint()`.

#![allow(clippy::needless_pass_by_value)]
#![allow(clippy::all)]

use std::sync::Arc;

use r2_stats::dist::qnorm_approx;
use r2_types::*;

use crate::{gv, gn, val_to_str, Engine};
use crate::err;

pub(crate) fn bi_source(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let path = match &gv(a,0) { RVal::Character(v,_) => v[0].as_ref().map(|s| s.to_string()).ok_or(R2Err{msg:"NA path".into(),kind:ErrKind::Runtime})?, _ => return err!(Runtime, "source() needs file path") };
    let content = r2_io::read_text_file(&path, r2_io::encoding_arg(a).as_deref())?;
    let stmts = r2_parser::Parser::parse(&content).map_err(|pe| R2Err{msg:format!("parse error in '{}': {}", path, pe),kind:ErrKind::Runtime})?;
    let mut last = RVal::Null;
    for stmt in &stmts {
        last = e.eval_in(stmt, env)?;
    }
    Ok(last)
}

// ═══════════════════════════════════════════════════════════════════════
// system.time() — measure execution time
// ═══════════════════════════════════════════════════════════════════════

pub(crate) fn bi_system_time(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let func = gv(a,0);
    let start = std::time::Instant::now();
    let _ = e.call_fn(&func, &[], env)?;
    let elapsed = start.elapsed();
    soutln!("   user  system elapsed");
    soutln!("  {:.3}   0.000   {:.3}", elapsed.as_secs_f64(), elapsed.as_secs_f64());
    Ok(RVal::Null)
}

// ═══════════════════════════════════════════════════════════════════════
// t.test() — Student's t-test
// ═══════════════════════════════════════════════════════════════════════


// Phase R.10: t_cdf, incomplete_beta, gamma_approx live in r2_stats.
// All engine call sites migrated; imports retired.

// ═══════════════════════════════════════════════════════════════════════
// chisq.test() — Chi-squared test for independence
// ═══════════════════════════════════════════════════════════════════════


// Phase R.S.2 — Hotelling T² (one-sample / two-sample / paired)
pub(crate) fn bi_hotelling_test(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::multivariate::bi_hotelling_test(a)
}
// Phase R.S.2 — MANOVA (multivariate analysis of variance)
pub(crate) fn bi_manova(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::multivariate::bi_manova(a)
}
// Phase R.S.3 — linear mixed-effects model (random intercept)
pub(crate) fn bi_lmer(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::mixed::bi_lmer(&super::contrasts::coded(e, a, "contrasts", env)?)
}

// ═══════════════════════════════════════════════════════════════════════
// ═══════════════════════════════════════════════════════════════════════
// Phase R.T.1 — Date / POSIXct builtins (thin engine adapters)
// ═══════════════════════════════════════════════════════════════════════

pub(crate) fn bi_as_date(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::time::bi_as_date(a)
}
pub(crate) fn bi_as_posixct(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::time::bi_as_posixct(a)
}
pub(crate) fn bi_format_time(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::time::bi_format_time(a)
}
pub(crate) fn bi_sys_date(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::time::bi_sys_date(a)
}
pub(crate) fn bi_sys_time(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::time::bi_sys_time(a)
}
pub(crate) fn bi_difftime(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::time::bi_difftime(a)
}
// ── Phase R.T.2 — ts() class adapters ─────────────────────────────────
pub(crate) fn bi_tsp(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_tsp(a) }
pub(crate) fn bi_ts_start(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_start(a) }
pub(crate) fn bi_ts_end(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_end(a) }
pub(crate) fn bi_frequency(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_frequency(a) }
pub(crate) fn bi_deltat(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_deltat(a) }
pub(crate) fn bi_time_idx(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_time(a) }
pub(crate) fn bi_cycle(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_cycle(a) }
pub(crate) fn bi_window(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_window(a) }
pub(crate) fn bi_is_ts(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_is_ts(a) }
// ── Phase R.T.3 — xts adapters ────────────────────────────────────────
pub(crate) fn bi_xts(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_xts(a) }
pub(crate) fn bi_index(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_index(a) }
pub(crate) fn bi_coredata(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_coredata(a) }
pub(crate) fn bi_is_xts(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_is_xts(a) }
pub(crate) fn bi_xts_subset(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_xts_subset(a) }
pub(crate) fn bi_first(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_first(a) }
pub(crate) fn bi_last(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_last(a) }
pub(crate) fn bi_na_locf(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_na_locf(a) }
pub(crate) fn bi_merge_xts(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_merge_xts(a) }
// ── Phase R.T.4 — TS analytics ─────────────────────────────────────────
pub(crate) fn bi_acf(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_acf(a) }
pub(crate) fn bi_pacf(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_pacf(a) }
pub(crate) fn bi_decompose(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_decompose(a) }
pub(crate) fn bi_is_regular(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_is_regular(a) }
pub(crate) fn bi_periodicity(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_periodicity(a) }
pub(crate) fn bi_lag(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_lag(a) }
pub(crate) fn bi_diff_ts(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_diff_ts(a) }
// ── Phase R.T.5 — period aggregation ────────────────────────────────
pub(crate) fn bi_to_daily(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_to_daily(a) }
pub(crate) fn bi_to_weekly(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_to_weekly(a) }
pub(crate) fn bi_to_monthly(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_to_monthly(a) }
pub(crate) fn bi_to_quarterly(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_to_quarterly(a) }
pub(crate) fn bi_to_yearly(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_to_yearly(a) }
pub(crate) fn bi_apply_daily(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_apply_daily(a) }
pub(crate) fn bi_apply_weekly(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_apply_weekly(a) }
pub(crate) fn bi_apply_monthly(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_apply_monthly(a) }
pub(crate) fn bi_apply_quarterly(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_apply_quarterly(a) }
pub(crate) fn bi_apply_yearly(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_apply_yearly(a) }
// ── Phase R.T.5b — Hindu calendar ───────────────────────────────────
pub(crate) fn bi_tithi(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_tithi(a) }
pub(crate) fn bi_hindu_date(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_hindu_date(a) }
pub(crate) fn bi_hnc_date(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::time::bi_hnc_date(a) }
// which.min(), which.max(), range(), prod(), any(), all()
// ═══════════════════════════════════════════════════════════════════════

pub(crate) fn bi_which_min(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::summary::bi_which_min(a) }

pub(crate) fn bi_which_max(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::summary::bi_which_max(a) }

pub(crate) fn bi_range(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(v) = a.first() { if let Some(r) = super::on_disk::mmap_reduce(&v.value, "range") { return r; } }
    if let Some(r) = super::stats::char_range(a) { return r; }
    r2_stats::summary::bi_range(a)
}


fn any_all(a: &[EvalArg], decides: bool) -> Result<RVal, R2Err> {
    Ok(RVal::Logical(vec![r2_types::na::any_all(a, decides)?].into(), Attrs::default()))
}

pub(crate) fn bi_any(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { any_all(a, true) }

pub(crate) fn bi_all(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { any_all(a, false) }

// ═══════════════════════════════════════════════════════════════════════
// sprintf(), trimws(), startsWith(), endsWith(), nrow/ncol for matrix
// ═══════════════════════════════════════════════════════════════════════



pub(crate) fn bi_starts_with(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let x = match &gv(a,0) { RVal::Character(v,_) => v.clone(), _ => return err!(Type, "startsWith needs character") };
    let prefix = match &gv(a,1) { RVal::Character(v,_) => v[0].as_ref().map(|s| s.to_string()).unwrap_or_default(), _ => return err!(Type, "startsWith needs prefix") };
    let result: Vec<Logical> = x.iter().map(|s| s.as_ref().map(|s| s.starts_with(&prefix.as_str()))).collect();
    Ok(RVal::Logical(result.into(), Attrs::default()))
}

pub(crate) fn bi_ends_with(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let x = match &gv(a,0) { RVal::Character(v,_) => v.clone(), _ => return err!(Type, "endsWith needs character") };
    let suffix = match &gv(a,1) { RVal::Character(v,_) => v[0].as_ref().map(|s| s.to_string()).unwrap_or_default(), _ => return err!(Type, "endsWith needs suffix") };
    let result: Vec<Logical> = x.iter().map(|s| s.as_ref().map(|s| s.ends_with(&suffix.as_str()))).collect();
    Ok(RVal::Logical(result.into(), Attrs::default()))
}

pub(crate) fn bi_stop(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let msg = val_to_str(&gv(a,0));
    err!(Runtime, "{}", msg)
}

pub(crate) fn bi_warning(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let msg = val_to_str(&gv(a,0));
    e.warnings.push(format!("Warning: {}", msg));
    Ok(RVal::Null)
}

pub(crate) fn bi_message(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if e.quiet_messages > 0 { return Ok(RVal::Null); }
    let msg = val_to_str(&gv(a,0));
    eprintln!("{}", msg);
    Ok(RVal::Null)
}

pub(crate) fn bi_ls(e: &mut Engine, _a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    // The user's objects only (built-ins live in the parent `base` env),
    // sorted as R sorts `ls()`, hidden `.names` left out as R does.
    let mut names: Vec<Arc<str>> = e.global_env.bindings.read().unwrap().keys()
        .filter(|k| !k.starts_with('.')).cloned().collect();
    names.sort_by_cached_key(|k| r2_types::collation_key(k));
    Ok(RVal::Character(names.into_iter().map(Some).collect(), Attrs::default()))
}

pub(crate) fn bi_rm(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let name = match &gv(a,0) { RVal::Character(v,_) => v[0].as_ref().map(|s| s.to_string()).unwrap_or_default(), _ => return err!(Runtime, "rm needs name") };
    e.global_env.remove(&name);
    Ok(RVal::Null)
}

pub(crate) fn bi_exists(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let name = match &gv(a,0) { RVal::Character(v,_) => v[0].as_ref().map(|s| s.to_string()).unwrap_or_default(), _ => return err!(Runtime, "exists needs name") };
    Ok(rbool(e.global_env.lookup(&name).is_some() || e.registry.resolve(&name).is_some()))
}

// ═══════════════════════════════════════════════════════════════════════
// glm() — Generalized Linear Model (logistic regression via IRLS)
// ═══════════════════════════════════════════════════════════════════════

pub(crate) fn bi_glm(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let mut fit = r2_stats::models::bi_glm(&super::contrasts::coded(e, a, "contrasts", env)?)?;
    // glm.fit's warnings travel on the fit; they belong on the warning list.
    if let RVal::TypeInstance(inst) = &mut fit {
        if let Some(RVal::Character(w, _)) = inst.fields.remove(".warnings") {
            for m in w.into_iter().flatten() { e.warnings.push(format!("Warning: {m}")); }
        }
    }
    Ok(fit)
}

// ═══════════════════════════════════════════════════════════════════════
// confint() — confidence intervals for model coefficients
// ═══════════════════════════════════════════════════════════════════════

/// `confint(fit, level = 0.95)` — Wald intervals `coef ± q · SE` from the
/// standard errors the fit already carries. For `lm` the quantile is
/// Student-t on the residual df (R's `confint.lm`); for `glm` it is the
/// normal quantile (R's `confint.default`; R's own `confint.glm` profiles
/// the likelihood, which is not implemented here). Returns the p×2 matrix
/// R returns, with the coefficient names as row names.
///
/// This replaces a stub that used ONE standard error (`sigma/√df`) for
/// every coefficient and returned NULL — so `confint(fit)[2, 1]` failed
/// and the printed `hp` interval for `lm(mpg ~ wt + hp, mtcars)` was
/// `[-0.98, 0.91]` against R's `[-0.050, -0.013]`.
pub(crate) fn bi_confint(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let level = gn(a, "level").and_then(|v| e.scalar_f64(&v).ok().flatten()).unwrap_or(0.95);
    match &gv(a,0) {
        RVal::TypeInstance(inst) if inst.type_name.as_ref() == "lm" || inst.type_name.as_ref() == "glm" => {
            let coeffs_val = inst.fields.get("coefficients").ok_or(R2Err{msg:"no coefficients".into(),kind:ErrKind::Runtime})?;
            let coeffs = e.as_reals(coeffs_val)?.into_iter().filter_map(|x| x).collect::<Vec<f64>>();
            let se_val = inst.fields.get("std.errors").ok_or(R2Err{msg:"confint(): fit carries no standard errors".into(),kind:ErrKind::Runtime})?;
            let se = e.as_reals(se_val)?.into_iter().filter_map(|x| x).collect::<Vec<f64>>();
            if se.len() != coeffs.len() {
                return err!(Runtime, "confint(): {} coefficients but {} standard errors", coeffs.len(), se.len());
            }
            let alpha = 1.0 - level;
            let q = if inst.type_name.as_ref() == "lm" {
                let df = inst.fields.get("df").and_then(|v| e.scalar_f64(v).ok().flatten()).unwrap_or(f64::INFINITY);
                r2_stats::htest::qt(1.0 - alpha / 2.0, df)
            } else {
                qnorm_approx(1.0 - alpha / 2.0)
            };
            let names: Vec<Arc<str>> = match coeffs_val {
                RVal::Numeric(_, attrs) => attrs.names.clone()
                    .unwrap_or_else(|| (0..coeffs.len()).map(|i| Arc::from(format!("x{}", i).as_str())).collect()),
                _ => (0..coeffs.len()).map(|i| Arc::from(format!("x{}", i).as_str())).collect(),
            };
            let p = coeffs.len();
            let mut data = Vec::with_capacity(2 * p);
            for i in 0..p { data.push(coeffs[i] - q * se[i]); }
            for i in 0..p { data.push(coeffs[i] + q * se[i]); }
            let pct = |x: f64| Arc::from(format!("{} %", fmt_num(x * 100.0)).as_str());
            let mut m = Matrix::new(data, p, 2);
            m.row_names = Some(names);
            m.col_names = Some(vec![pct(alpha / 2.0), pct(1.0 - alpha / 2.0)]);
            Ok(RVal::Matrix(m))
        }
        _ => err!(Runtime, "confint() needs lm or glm object"),
    }
}


/// `conditionCall(c)` — the call that raised the condition: NULL, as R2 keeps none.
pub(crate) fn bi_condition_call(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(match gv(a, 0) {
        RVal::List(items, _) => items.into_iter().find(|(n, _)| n.as_deref() == Some("call")).map(|(_, v)| v).unwrap_or(RVal::Null),
        _ => RVal::Null,
    })
}
