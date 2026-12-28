//! Engine-side builtins for statistics. Most are one-line delegators into
//! `r2_stats::bi_*` or `r2_stats::<submod>::bi_*`; row/column summaries and
//! `confusion.matrix()` are implemented here. Complex stats fns that use
//! Engine helpers (`bi_median`, `bi_summary`, etc.) remain in `lib.rs`.

#![allow(clippy::all)]
use std::collections::HashMap;
use std::sync::Arc;
use r2_types::*;
use crate::{gv, err};

use crate::Engine;

// ─── summary stats ──────────────────────────────────────────────────
pub(crate) fn bi_sum(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(v) = a.first() { if let Some(r) = super::on_disk::mmap_reduce(&v.value, "sum") { return r; } }
    if let Some(r) = sum_integer(a) { return Ok(r); }
    r2_stats::bi_sum(a)
}

/// R's `sum` of integers and logicals only: exact (64-bit), an integer
/// result, or (R 4.6) the exact double when it leaves the integer range.
fn sum_integer(a: &[EvalArg]) -> Option<RVal> {
    let vals: Vec<&RVal> = a.iter().filter(|x| x.name.is_none()).map(|x| &x.value).collect();
    let int_like = |v: &RVal| match v {
        RVal::Integer(_, at) | RVal::Logical(_, at) => at.class.is_none(),
        _ => false,
    };
    if vals.is_empty() || !vals.iter().all(|v| int_like(v)) { return None; }
    let na_rm = r2_types::na::na_rm(a).ok()? == r2_types::na::Na::Remove;
    let mut s: i64 = 0;
    for v in vals {
        match v {
            RVal::Integer(x, _) => {
                let c = x.columnar();
                if c.is_dense() { s += c.values().iter().map(|&i| i as i64).sum::<i64>(); continue; }
                for z in x.iter() {
                    match z { Some(i) => s += *i as i64, None if na_rm => {}, None => return Some(RVal::Integer(vec![None].into(), Attrs::default())) }
                }
            }
            RVal::Logical(x, _) => for z in x.iter() {
                match z { Some(b) => s += *b as i64, None if na_rm => {}, None => return Some(RVal::Integer(vec![None].into(), Attrs::default())) }
            },
            _ => unreachable!(),
        }
    }
    if s.abs() > i32::MAX as i64 { return Some(RVal::Numeric(vec![Some(s as f64)].into(), Attrs::default())); }
    Some(RVal::Integer(vec![Some(s as i32)].into(), Attrs::default()))
}
pub(crate) fn bi_mean(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(v) = a.first() { if let Some(r) = super::on_disk::mmap_reduce(&v.value, "mean") { return r; } }
    r2_stats::bi_mean(a)
}
pub(crate) fn bi_sd(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(v) = a.first() { if let Some(r) = super::on_disk::mmap_reduce(&v.value, "sd") { return r; } }
    r2_stats::bi_sd(a)
}
pub(crate) fn bi_var(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(v) = a.first() { if let Some(r) = super::on_disk::mmap_reduce(&v.value, "var") { return r; } }
    r2_stats::bi_var(a)
}
pub(crate) fn bi_max(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(v) = a.first() { if let Some(r) = super::on_disk::mmap_reduce(&v.value, "max") { return r; } }
    if let Some(r) = char_max(a) { return r; }
    r2_stats::bi_max(a)
}
pub(crate) fn bi_min(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(v) = a.first() { if let Some(r) = super::on_disk::mmap_reduce(&v.value, "min") { return r; } }
    if let Some(r) = char_min(a) { return r; }
    r2_stats::bi_min(a)
}
pub(crate) fn bi_prod(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(v) = a.first() { if let Some(r) = super::on_disk::mmap_reduce(&v.value, "prod") { return r; } }
    r2_stats::bi_prod(a)
}
pub(crate) fn bi_cor(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_cor(a)
}
pub(crate) fn bi_cov(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_cov(a)
}

// ─── cumulative / rolling ───────────────────────────────────────────
pub(crate) fn bi_cumsum(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_cumsum(a)
}
pub(crate) fn bi_cumprod(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_cumprod(a)
}
pub(crate) fn bi_diff(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let class = match a.first().map(|x| &x.value) { Some(RVal::Numeric(_, at)) => at.class.clone(), _ => None };
    let out = r2_stats::summary::bi_diff(a)?;
    let RVal::Numeric(d, _) = &out else { return Ok(out) };
    Ok(match class.as_deref() {
        Some("Date") => crate::ops_attrs::difftime_in(d.iter().map(|x| x.map(|v| v * 86400.0)).collect(), "days"),
        Some("POSIXct") => crate::ops_attrs::difftime_auto(d.iter().copied().collect()),
        _ => out,
    })
}
pub(crate) fn bi_rollsum(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_rollsum(a)
}
pub(crate) fn bi_rollmean(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_rollmean(a)
}
pub(crate) fn bi_rollmax(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_rollmax(a)
}
pub(crate) fn bi_rollmin(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_rollmin(a)
}
pub(crate) fn bi_rollsd(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::summary::bi_rollsd(a)
}
pub(crate) fn bi_quantile(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    // Out-of-core column: streaming approximate quantiles over the mmap.
    if let Some(arg) = a.first() {
        if matches!(&arg.value, RVal::TypeInstance(i) if i.type_name.as_ref() == "mmapcol") {
            // probs from `probs=` or a positional 2nd arg, else R's default.
            let pv = a.iter().find(|x| x.name.as_deref() == Some("probs")).map(|x| &x.value)
                .or_else(|| a.get(1).filter(|x| x.name.is_none()).map(|x| &x.value));
            let probs: Vec<f64> = match pv {
                Some(RVal::Numeric(v, _)) => v.as_vec().iter().filter_map(|o| *o).collect(),
                _ => vec![0.0, 0.25, 0.5, 0.75, 1.0],
            };
            if let Some(r) = super::on_disk::mmap_quantile(&arg.value, &probs) {
                return r.map(|q| {
                    let names: Vec<std::sync::Arc<str>> =
                        probs.iter().map(|p| std::sync::Arc::from(format!("{}%", p * 100.0).as_str())).collect();
                    let mut attrs = r2_types::Attrs::default();
                    attrs.names = Some(names);
                    RVal::Numeric(q.iter().map(|x| Some(*x)).collect::<Vec<_>>().into(), attrs)
                });
            }
        }
    }
    r2_stats::summary::bi_quantile(a)
}

// ─── distributions / RNG ────────────────────────────────────────────
pub(crate) fn bi_rnorm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::rng::bi_rnorm(a)
}
pub(crate) fn bi_dnorm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::dist::bi_dnorm(a)
}
pub(crate) fn bi_pnorm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::dist::bi_pnorm(a)
}
pub(crate) fn bi_qnorm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::dist::bi_qnorm(a)
}
pub(crate) fn bi_runif(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::rng::bi_runif(a)
}
pub(crate) fn bi_sample(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::rng::bi_sample(a)
}
pub(crate) fn bi_rbinom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::rng::bi_rbinom(a)
}
pub(crate) fn bi_rpois(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::rng::bi_rpois(a)
}
// Tier-2 distributions (d/p/q) — delegators into r2_stats::dist.
pub(crate) fn bi_dexp(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_dexp(a) }
pub(crate) fn bi_pexp(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_pexp(a) }
pub(crate) fn bi_qexp(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_qexp(a) }
pub(crate) fn bi_dbinom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_dbinom(a) }
pub(crate) fn bi_pbinom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_pbinom(a) }
pub(crate) fn bi_dpois(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_dpois(a) }
pub(crate) fn bi_ppois(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_ppois(a) }
pub(crate) fn bi_dt(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_dt(a) }
pub(crate) fn bi_pt(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_pt(a) }
pub(crate) fn bi_dchisq(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_dchisq(a) }
pub(crate) fn bi_pchisq(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_pchisq(a) }
pub(crate) fn bi_pf(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_pf(a) }
pub(crate) fn bi_rexp(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rng::bi_rexp(a) }
pub(crate) fn bi_qt(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_qt(a) }
pub(crate) fn bi_qchisq(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_qchisq(a) }
pub(crate) fn bi_df_density(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_df(a) }
pub(crate) fn bi_rhyper(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rhyper(a) }
pub(crate) fn bi_rnbinom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rnbinom(a) }
pub(crate) fn bi_rgeom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rgeom(a) }
pub(crate) fn bi_rlogis(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rlogis(a) }
pub(crate) fn bi_rcauchy(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rcauchy(a) }
pub(crate) fn bi_rlnorm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rlnorm(a) }
pub(crate) fn bi_rweibull(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rweibull(a) }
pub(crate) fn bi_rt(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rt(a) }
pub(crate) fn bi_rchisq(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rchisq(a) }
pub(crate) fn bi_qhyper(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qhyper(a) }
pub(crate) fn bi_phyper(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_phyper(a) }
pub(crate) fn bi_dhyper(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_dhyper(a) }
pub(crate) fn bi_qnbinom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qnbinom(a) }
pub(crate) fn bi_pnbinom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_pnbinom(a) }
pub(crate) fn bi_dnbinom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_dnbinom(a) }
pub(crate) fn bi_qgeom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qgeom(a) }
pub(crate) fn bi_pgeom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_pgeom(a) }
pub(crate) fn bi_dgeom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_dgeom(a) }
pub(crate) fn bi_qlogis(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qlogis(a) }
pub(crate) fn bi_plogis(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_plogis(a) }
pub(crate) fn bi_dlogis(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_dlogis(a) }
pub(crate) fn bi_qcauchy(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qcauchy(a) }
pub(crate) fn bi_pcauchy(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_pcauchy(a) }
pub(crate) fn bi_dcauchy(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_dcauchy(a) }
pub(crate) fn bi_qlnorm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qlnorm(a) }
pub(crate) fn bi_plnorm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_plnorm(a) }
pub(crate) fn bi_dlnorm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_dlnorm(a) }
pub(crate) fn bi_qweibull(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qweibull(a) }
pub(crate) fn bi_pweibull(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_pweibull(a) }
pub(crate) fn bi_dweibull(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_dweibull(a) }
pub(crate) fn bi_qunif(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qunif(a) }
pub(crate) fn bi_punif(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_punif(a) }
pub(crate) fn bi_dunif(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_dunif(a) }
pub(crate) fn bi_rbeta(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rbeta(a) }
pub(crate) fn bi_rgamma(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rfamilies::bi_rgamma(a) }
pub(crate) fn bi_qbeta(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::betagamma::bi_qbeta(a) }
pub(crate) fn bi_pbeta(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::betagamma::bi_pbeta(a) }
pub(crate) fn bi_dbeta(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::betagamma::bi_dbeta(a) }
pub(crate) fn bi_qgamma(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::betagamma::bi_qgamma(a) }
pub(crate) fn bi_pgamma(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::betagamma::bi_pgamma(a) }
pub(crate) fn bi_dgamma(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::betagamma::bi_dgamma(a) }
pub(crate) fn bi_qf(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::families::bi_qf(a) }
pub(crate) fn bi_qbinom(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_qbinom(a) }
pub(crate) fn bi_qpois(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_qpois(a) }
pub(crate) fn bi_density(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::dist::bi_density(a) }

// ─── models / hypothesis tests / time series ────────────────────────
pub(crate) fn bi_lm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::models::bi_lm(a)
}
pub(crate) fn bi_plssem(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::plssem::bi_plssem(a)
}
pub(crate) fn bi_t_test(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::htest::bi_t_test(a)
}
pub(crate) fn bi_chisq_test(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::htest::bi_chisq_test(a)
}
pub(crate) fn bi_ts(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_stats::time::bi_ts(a)
}

// ── set.seed() — RNG primitives live in r2_stats::rng ──────────────────

pub(crate) fn bi_set_seed(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::rng::bi_set_seed(a) }

// ── rowSums(), colSums(), rowMeans(), colMeans() ─────────────────────
//
// R's do_colsum: the sums held in long double (here the L1 block,
// r2_arrow::rsum), means divided before rounding, NA propagating unless
// na.rm = TRUE (which drops NA and NaN), names from the dimnames.

/// The columns of a numeric matrix or data frame, NA as None, with the
/// row and column names R would put on the result.
#[allow(clippy::type_complexity)]
fn numeric_columns(e: &mut Engine, v: &RVal) -> Result<(usize, Vec<Vec<Option<f64>>>, Option<Vec<Arc<str>>>, Option<Vec<Arc<str>>>), R2Err> {
    match v {
        RVal::Matrix(m) => {
            let cols = (0..m.ncol).map(|j| r2_types::na::from_cells(&m.data[j * m.nrow..(j + 1) * m.nrow])).collect();
            Ok((m.nrow, cols, m.row_names.clone(), m.col_names.clone()))
        }
        RVal::DataFrame(df) => {
            let mut cols = Vec::with_capacity(df.ncol());
            for (_, col) in &df.columns {
                if !matches!(col, RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..)) {
                    return err!(Runtime, "'x' must be numeric");
                }
                cols.push(e.as_reals(col)?);
            }
            let n = df.nrow();
            let rn = df.row_names.clone().unwrap_or_else(|| (1..=n).map(|i| Arc::from(i.to_string().as_str())).collect());
            Ok((n, cols, Some(rn), Some(df.columns.iter().map(|(k, _)| k.clone()).collect())))
        }
        other => match shape_of(other) {
            Some(s) if !matches!(other, RVal::Character(..)) => {
                let v = e.as_reals(other)?;
                Ok((s.nrow, (0..s.ncol).map(|j| v[j * s.nrow..(j + 1) * s.nrow].to_vec()).collect(), s.rows, s.cols))
            }
            _ => err!(Runtime, "'x' must be an array of at least two dimensions"),
        },
    }
}

fn na_rm_arg(a: &[EvalArg]) -> bool {
    r2_types::na::na_rm(a).is_ok_and(|m| m == r2_types::na::Na::Remove)
}

/// R's sum (mean = true: the mean) of one run of values.
fn r_total(vals: impl Iterator<Item = Option<f64>>, na_rm: bool, mean: bool) -> Option<f64> {
    // data-frame rows and columns (matrices take r2_arrow::rsum::{col,row}_sums)
    let mut acc = r2_arrow::rsum::Acc::default();
    let mut count = 0usize;
    for v in vals {
        match v {
            // r2_types::na rules: na.rm drops NaN too; NA wins over NaN.
            Some(x) if na_rm && x.is_nan() => {}
            Some(x) => { acc.add(x); count += 1; }
            None if na_rm => {}
            None => return None,
        }
    }
    Some(if mean { acc.div(count as f64) } else { acc.value() })
}

fn named_reals(v: Vec<Option<f64>>, names: Option<Vec<Arc<str>>>) -> RVal {
    RVal::Numeric(v.into(), Attrs { names, ..Default::default() })
}

fn col_reduce(e: &mut Engine, a: &[EvalArg], mean: bool) -> Result<RVal, R2Err> {
    if let Some(RVal::Matrix(m)) = a.first().map(|x| &x.value) {
        let mut out = r2_arrow::rsum::col_sums(&m.data, m.nrow, m.ncol, na_rm_arg(a), mean);
        for (j, v) in out.iter_mut().enumerate() { if v.is_none() { *v = r2_types::na::missing_cells(m.data[j * m.nrow..(j + 1) * m.nrow].iter().copied()); } }
        return Ok(named_reals(out, m.col_names.clone()));
    }
    let (_, cols, _, cn) = numeric_columns(e, &gv(a, 0))?;
    let na_rm = na_rm_arg(a);
    Ok(named_reals(cols.iter().map(|c| r_total(c.iter().copied(), na_rm, mean)).collect(), cn))
}

fn row_reduce(e: &mut Engine, a: &[EvalArg], mean: bool) -> Result<RVal, R2Err> {
    if let Some(RVal::Matrix(m)) = a.first().map(|x| &x.value) {
        let mut out = r2_arrow::rsum::row_sums(&m.data, m.nrow, m.ncol, na_rm_arg(a), mean);
        for (i, v) in out.iter_mut().enumerate() { if v.is_none() { *v = r2_types::na::missing_cells((0..m.ncol).map(|j| m.data[j * m.nrow + i])); } }
        return Ok(named_reals(out, m.row_names.clone()));
    }
    let (n, cols, rn, _) = numeric_columns(e, &gv(a, 0))?;
    let na_rm = na_rm_arg(a);
    Ok(named_reals((0..n).map(|i| r_total(cols.iter().map(|c| c[i]), na_rm, mean)).collect(), rn))
}

pub(crate) fn bi_rowSums(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { row_reduce(e, a, false) }
pub(crate) fn bi_colSums(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { col_reduce(e, a, false) }
pub(crate) fn bi_rowMeans(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { row_reduce(e, a, true) }
pub(crate) fn bi_colMeans(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { col_reduce(e, a, true) }

// ── confusion.matrix() — classification evaluation ───────────────────

pub(crate) fn bi_confusion_matrix(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    // confusion.matrix(predicted, actual) or confusion.matrix(model)
    let (pred, actual) = (e.as_reals(&gv(a,0))?, e.as_reals(&gv(a,1))?);
    if pred.len() != actual.len() { return err!(Runtime, "confusion.matrix: lengths must match"); }
    // a case with either label missing leaves whole
    let (pred, actual): (Vec<f64>, Vec<f64>) = pred.into_iter().zip(actual)
        .filter_map(|(p, a)| Some((p?, a?))).filter(|(p, a)| !p.is_nan() && !a.is_nan()).unzip();

    // Find unique classes
    let mut classes: Vec<i64> = Vec::new();
    for v in pred.iter().chain(actual.iter()) {
        let c = *v as i64;
        if !classes.contains(&c) { classes.push(c); }
    }
    classes.sort();
    let k = classes.len();

    // Build confusion matrix
    let mut cm = vec![0i32; k * k];
    for i in 0..pred.len() {
        let pi = classes.iter().position(|&c| c == pred[i] as i64).unwrap_or(0);
        let ai = classes.iter().position(|&c| c == actual[i] as i64).unwrap_or(0);
        cm[ai * k + pi] += 1; // row = actual, col = predicted
    }

    // Print
    soutln!("\nConfusion Matrix:");
    sout!("{:>12}", "Predicted→");
    for c in &classes { sout!("{:>8}", c); }
    soutln!("{:>10}", "Total");
    

    let n = pred.len();
    let mut correct = 0;
    for (ai, ac) in classes.iter().enumerate() {
        sout!("Actual {:>4} ", ac);
        let mut row_total = 0;
        for pi in 0..k {
            sout!("{:>8}", cm[ai * k + pi]);
            row_total += cm[ai * k + pi];
            if ai == pi { correct += cm[ai * k + pi]; }
        }
        soutln!("{:>10}", row_total);
    }

    
    let accuracy = correct as f64 / n as f64;
    soutln!("Accuracy: {}/{} ({}%)", correct, n, fmt_num(accuracy * 100.0));

    // Per-class precision and recall
    soutln!("\n{:>8} {:>10} {:>10} {:>10}", "Class", "Precision", "Recall", "F1");
    for (ci, c) in classes.iter().enumerate() {
        let tp = cm[ci * k + ci] as f64;
        let pred_total: f64 = (0..k).map(|ai| cm[ai * k + ci] as f64).sum();
        let actual_total: f64 = (0..k).map(|pi| cm[ci * k + pi] as f64).sum();
        let precision = if pred_total > 0.0 { tp / pred_total } else { 0.0 };
        let recall = if actual_total > 0.0 { tp / actual_total } else { 0.0 };
        let f1 = if precision + recall > 0.0 { 2.0 * precision * recall / (precision + recall) } else { 0.0 };
        soutln!("{:>8} {:>10} {:>10} {:>10}", c, fmt_num(precision), fmt_num(recall), fmt_num(f1));
    }

    let mut fields = HashMap::new();
    fields.insert(Arc::from("accuracy"), rnum(accuracy));
    fields.insert(Arc::from("matrix"), RVal::Matrix(Matrix::new(cm.iter().map(|&x| x as f64).collect(), k, k)));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("confusion"), fields }))
}

// ── aov() / anova() and the hypothesis tests ─────────────────────────

pub(crate) fn bi_aov(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::models::bi_aov(a) }

pub(crate) fn bi_anova(_e: &mut Engine, a: &[EvalArg], _env: &EnvRef) -> Result<RVal, R2Err> { r2_stats::anova::bi_anova(a) }

// ═══════════════════════════════════════════════════════════════════════
// Additional Statistical Tests
// ═══════════════════════════════════════════════════════════════════════

// ── cor.test() — test if correlation is significant ──────────────────

pub(crate) fn bi_cor_test(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::htest::bi_cor_test(a) }

// ── shapiro.test() — test for normality ──────────────────────────────

pub(crate) fn bi_shapiro_test(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::htest::bi_shapiro_test(a) }

// ── wilcox.test() — Wilcoxon rank-sum / signed-rank test ─────────────

pub(crate) fn bi_wilcox_test(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::htest::bi_wilcox_test(a) }

// ── fisher.test() — Fisher's exact test for 2×2 tables ──────────────

pub(crate) fn bi_fisher_test(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::htest::bi_fisher_test(a) }

// ── the other tests: their code is in r2_stats::htest ────────────────

macro_rules! tests {
    ($($name:ident)*) => { $(pub(crate) fn $name(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::htest::$name(a) })* };
}
tests! {
    bi_ansari_test bi_bartlett_test bi_binom_test bi_box_test bi_fligner_test bi_friedman_test bi_kruskal_test
    bi_mantelhaen_test bi_mcnemar_test bi_mood_test bi_oneway_test bi_p_adjust bi_pairwise_prop_test
    bi_pairwise_t_test bi_pairwise_wilcox_test bi_poisson_test bi_power_anova_test bi_power_prop_test
    bi_power_t_test bi_pp_test bi_prop_test bi_prop_trend_test bi_quade_test bi_var_test
}

/// `ks.test(x, y)`, or `ks.test(x, "pnorm", mean, sd)`: a distribution to
/// test against is a function, called here on the sorted sample.
pub(crate) fn bi_ks_test(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let Some((f, x, dots)) = r2_stats::htest::ks_one_sample(a)? else { return r2_stats::htest::bi_ks_test(a) };
    let f = match &f {
        RVal::Character(s, _) => {
            let name = s.first().cloned().flatten().unwrap_or_default();
            e.eval_in(&Expr::Symbol(name), env)?
        }
        _ => f,
    };
    let n = x.len();
    let mut args = vec![EvalArg { name: None, value: rnums(&x) }];
    args.extend(dots);
    let cdf: Vec<f64> = e.call_fn(&f, &args, env)?.as_reals()?.into_iter().map(r2_types::na::to_cell).collect();
    if cdf.len() != n { return Err(R2Err { msg: "'y' must be numeric or a function or a string naming a valid function".into(), kind: ErrKind::Runtime }); }
    r2_stats::htest::ks_test_one(a, &cdf)
}

// ── weighted.mean(), IQR(), mad(), fivenum() ─────────────────────────

pub(crate) fn bi_weighted_mean(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::robust::bi_weighted_mean(a) }
pub(crate) fn bi_iqr(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::robust::bi_iqr(a) }
pub(crate) fn bi_mad(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::robust::bi_mad(a) }
pub(crate) fn bi_fivenum(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::robust::bi_fivenum(a) }


/// Move warnings the shared NA module queued (r2_types::na::warn) into the
/// engine's list, right after the builtin that raised them.
pub(crate) fn flush_na_warnings(e: &mut Engine) {
    for w in r2_types::na::take_warnings() { e.warnings.push(format!("Warning: {w}")); }
}

/// `min`/`max`/`range` when an argument is text: R compares as strings in
/// the collation `sort` uses, after turning every argument into text.
/// `None` when no argument is character (the numeric path applies).
pub(crate) fn char_extremes(a: &[EvalArg], name: &str) -> Option<Result<(Option<Arc<str>>, Option<Arc<str>>), R2Err>> {
    let data = r2_types::na::data_args(a);
    if !data.iter().any(|x| matches!(x.value, RVal::Character(..))) { return None; }
    let na_mode = match r2_types::na::na_rm(a) { Ok(m) => m, Err(e) => return Some(Err(e)) };
    let mut vals: Vec<Arc<str>> = Vec::new();
    for x in &data {
        for s in super::core::str_vec(&x.value) {
            match s {
                Some(s) => vals.push(s),
                None if na_mode == r2_types::na::Na::Remove => {}
                None => return Some(Ok((None, None))),
            }
        }
    }
    if vals.is_empty() {
        let inf = if name == "min" { "Inf" } else { "-Inf" };
        return Some(Err(R2Err { msg: format!("no non-missing arguments to {name}; returning {inf}"), kind: ErrKind::Runtime }));
    }
    let lo = vals.iter().min_by(|x, y| r2_types::str_collate(x, y)).cloned();
    let hi = vals.iter().max_by(|x, y| r2_types::str_collate(x, y)).cloned();
    Some(Ok((lo, hi)))
}

fn chr(v: Vec<Option<Arc<str>>>) -> RVal { RVal::Character(v.into(), Attrs::default()) }
pub(crate) fn char_min(a: &[EvalArg]) -> Option<Result<RVal, R2Err>> { char_extremes(a, "min").map(|r| r.map(|(lo, _)| chr(vec![lo]))) }
pub(crate) fn char_max(a: &[EvalArg]) -> Option<Result<RVal, R2Err>> { char_extremes(a, "max").map(|r| r.map(|(_, hi)| chr(vec![hi]))) }
pub(crate) fn char_range(a: &[EvalArg]) -> Option<Result<RVal, R2Err>> { char_extremes(a, "min").map(|r| r.map(|(lo, hi)| chr(vec![lo, hi]))) }
