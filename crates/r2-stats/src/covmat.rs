//! `cov`, `cor` and `var` on matrices and data frames: every pair of
//! columns, R's `use =` rules for missing values, `method =`, and the
//! column names on both sides of the result (R's cov.c, by pairs).

use crate::summary::{avg_ranks, kendall_tau_b};
use r2_types::na::{na_rm, Na};
use r2_types::{ErrKind, EvalArg, Matrix, R2Err, RVal, Real};
use std::sync::Arc;

type Cols = (Vec<Vec<Real>>, Vec<Option<Arc<str>>>);

fn fail<T>(msg: &str) -> Result<T, R2Err> { Err(R2Err { msg: msg.into(), kind: ErrKind::Runtime }) }

/// The columns of a matrix, a data frame or a plain vector (one column).
fn columns(v: &RVal) -> Result<Cols, R2Err> {
    Ok(match v {
        RVal::Matrix(m) => (
            (0..m.ncol).map(|j| r2_types::na::from_cells(&m.data[j * m.nrow..(j + 1) * m.nrow])).collect(),
            (0..m.ncol).map(|j| m.col_names.as_ref().map(|n| n[j].clone())).collect(),
        ),
        RVal::DataFrame(df) => {
            let mut cols = Vec::new();
            for (_, c) in &df.columns {
                if !matches!(c, RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..)) { return fail("'x' must be numeric"); }
                cols.push(c.as_reals()?);
            }
            (cols, df.columns.iter().map(|(n, _)| Some(n.clone())).collect())
        }
        v => (vec![v.as_reals()?], vec![None]),
    })
}

fn text(a: &[EvalArg], name: &str) -> Option<String> {
    match &a.iter().find(|e| e.name.as_deref() == Some(name))?.value {
        RVal::Character(v, _) => v.first().cloned().flatten().map(|s| s.to_string()),
        _ => None,
    }
}

/// The matrix answer when `x` or `y` is a matrix or data frame; None for
/// two plain vectors (the scalar path in summary.rs).
pub fn pairwise(a: &[EvalArg], cor: bool) -> Option<Result<RVal, R2Err>> {
    let x = &a.first()?.value;
    // `y` is the second unnamed argument or `y =`; `use =` and `method =`
    // are never `y`.
    let y = a.iter().skip(1).find(|e| e.name.is_none() || e.name.as_deref() == Some("y"))
        .map(|e| &e.value).filter(|v| !matches!(v, RVal::Null));
    let tabular = |v: &RVal| matches!(v, RVal::Matrix(_) | RVal::DataFrame(_));
    if !tabular(x) && !y.is_some_and(tabular) { return None; }
    Some(run(a, x, y, cor))
}

fn run(a: &[EvalArg], x: &RVal, y: Option<&RVal>, cor: bool) -> Result<RVal, R2Err> {
    let (xc, xn) = columns(x)?;
    let (yc, yn) = match y { Some(y) => columns(y)?, None => (xc.clone(), xn.clone()) };
    let n = xc.first().map_or(0, |c| c.len());
    if xc.iter().chain(&yc).any(|c| c.len() != n) { return fail("incompatible dimensions"); }
    let na_rm = na_rm(a)? == Na::Remove;
    let use_ = text(a, "use").unwrap_or_else(|| if na_rm { "na.or.complete" } else { "everything" }.into());
    let method = text(a, "method").unwrap_or_else(|| "pearson".into());
    if !matches!(method.as_str(), "pearson" | "spearman" | "kendall") {
        return fail(&format!("cor: method must be \"pearson\", \"kendall\" or \"spearman\", not \"{method}\""));
    }
    let miss = |v: &Real| v.is_none_or(|x| x.is_nan());
    let any_missing = xc.iter().chain(&yc).any(|c| c.iter().any(miss));
    let rows: Vec<usize> = match use_.as_str() {
        "everything" | "pairwise.complete.obs" => (0..n).collect(),
        "all.obs" if any_missing => return fail("missing observations in cov/cor"),
        "all.obs" => (0..n).collect(),
        "complete.obs" | "na.or.complete" => (0..n).filter(|&i| !xc.iter().chain(&yc).any(|c| miss(&c[i]))).collect(),
        _ => return fail("invalid 'use' argument"),
    };
    if rows.is_empty() && use_ == "complete.obs" { return fail("no complete element pairs"); }
    let (p, q) = (xc.len(), yc.len());
    let mut out = vec![r2_types::na::NA_CELL; p * q];
    let constant = |x: &[f64]| x.len() > 1 && x.iter().all(|v| *v == x[0]);
    let mut no_spread = false;
    for j in 0..q {
        for i in 0..p {
            let pairwise = use_ == "pairwise.complete.obs";
            let (u, v): (Vec<f64>, Vec<f64>) = rows.iter()
                .filter(|&&r| !pairwise || !(miss(&xc[i][r]) || miss(&yc[j][r])))
                .map(|&r| (xc[i][r].unwrap_or(r2_types::na::NA_CELL), yc[j][r].unwrap_or(r2_types::na::NA_CELL))).unzip();
            let s = stat(&u, &v, &method, cor);
            no_spread |= cor && s.is_nan() && (constant(&u) || constant(&v));
            // R's cor(x) has exactly 1 on its diagonal, even for a column
            // with missing values or no spread
            out[j * p + i] = if cor && y.is_none() && i == j && u.len() > 1 { 1.0 } else { s };
        }
    }
    if no_spread { r2_types::na::warn("the standard deviation is zero"); }
    let mut m = Matrix::new(out, p, q);
    m.row_names = xn.into_iter().collect();
    m.col_names = yn.into_iter().collect();
    Ok(RVal::Matrix(m))
}

/// One pair of columns: NA with a value missing, one row or no spread, and
/// NaN from an infinity, as R.
fn stat(u: &[f64], v: &[f64], method: &str, cor: bool) -> f64 {
    if u.len() < 2 || u.iter().chain(v).any(|x| x.is_nan()) { return r2_types::na::NA_CELL; }
    let moments = |u: &[f64], v: &[f64]| {
        let c = crate::moments::centred2_dense(u, v);
        let r = if cor { c.cor() } else { c.cov() };
        if r.is_nan() && u.iter().chain(v).all(|x| x.is_finite()) { r2_types::na::NA_CELL } else { r }
    };
    match method {
        "spearman" => moments(&avg_ranks(u), &avg_ranks(v)),
        "kendall" if cor => kendall_tau_b(u, v),
        // R's Kendall covariance: sign products over all ordered pairs
        "kendall" => (0..u.len()).flat_map(|i| (0..u.len()).map(move |j| (i, j)))
            .map(|(i, j)| sgn(u[i] - u[j]) * sgn(v[i] - v[j])).sum(),
        _ => moments(u, v),
    }
}

fn sgn(d: f64) -> f64 { if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 } }
