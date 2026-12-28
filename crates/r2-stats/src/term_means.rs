//! The fitted means behind each factor term of an analysis of variance, as
//! R's `model.tables(fit, "means")` gives them: every observation's fit from
//! the term and the terms within it, averaged over the term's cells. In a
//! balanced design these are the plain cell means; in an unbalanced one they
//! are adjusted for the terms before.

use crate::moments;
use crate::terms::{design, least_squares, response_name};
use r2_types::{Factor, R2Err, RVal};
use std::sync::Arc;

pub struct TermMeans {
    pub term: String,
    pub labels: Vec<String>,
    pub means: Vec<f64>,
    pub n: Vec<f64>,
}

pub struct FittedMeans {
    pub terms: Vec<TermMeans>,
    pub resid_ss: f64,
    pub resid_df: f64,
}

type Item = (Option<Arc<str>>, RVal);

/// The entries of a right side, each by its variables.
pub(crate) fn entries(rhs: &RVal) -> Vec<Vec<(String, RVal)>> {
    match rhs {
        RVal::List(v, _) => v.iter().filter(|(name, _)| !name.as_deref().is_some_and(|s| s.starts_with('~')))
            .map(|(name, v)| variables(name.as_deref().unwrap_or("x"), v)).collect(),
        RVal::Null => Vec::new(),
        v => vec![variables("x1", v)],
    }
}

/// The variables of a right-side entry: one, or those of an interaction.
fn variables(name: &str, v: &RVal) -> Vec<(String, RVal)> {
    let one = |(n, v): &Item| (n.as_deref().unwrap_or(name).to_string(), v.clone());
    match v {
        RVal::List(inner, _) if inner.first().and_then(|x| x.0.as_deref()) == Some("~interaction") => inner.iter().skip(1).map(one).collect(),
        RVal::List(inner, _) if !inner.is_empty() => vec![one(&inner[0])],
        v => vec![(name.to_string(), v.clone())],
    }
}

/// The cells of a term's factors, the first varying fastest: each row's cell
/// and the cells' names. `None` when a variable is a number, not a factor.
fn cells(vars: &[(String, RVal)], rows: usize) -> Option<(Vec<usize>, Vec<String>)> {
    let (mut cell, mut labels, mut size) = (vec![0usize; rows], vec![String::new()], 1);
    for (_, v) in vars {
        if !matches!(v, RVal::Factor(_) | RVal::Character(..)) { return None; }
        let f = Factor::from_values(v)?.drop_unused();
        if f.codes.len() != rows { return None; }
        for (c, code) in cell.iter_mut().zip(&f.codes) { *c += size * code.as_ref().map(|k| *k as usize)?; }
        labels = f.levels.iter().flat_map(|l| labels.iter().map(move |s| if s.is_empty() { l.to_string() } else { format!("{s}:{l}") })).collect();
        size *= f.levels.len();
    }
    Some((cell, labels))
}

/// The means of every factor term of `formula` (the engine's form of one,
/// with its columns, rows with a missing value already left out).
pub fn fitted_means(formula: &RVal) -> Result<FittedMeans, R2Err> {
    let bad = |msg: &str| R2Err { msg: msg.into(), kind: r2_types::ErrKind::Runtime };
    let RVal::List(items, _) = formula else { return Err(bad("the fit has no formula")) };
    let get = |k: &str| items.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| v.clone());
    let y = match get("~lhs") { Some(RVal::List(v, _)) if !v.is_empty() => v[0].1.clone(), Some(v) => v, None => return Err(bad("the fit has no response")) };
    let y: Vec<f64> = y.as_reals()?.into_iter().map(r2_types::na::to_cell).collect();
    let rhs = get("~rhs").unwrap_or(RVal::Null);
    let (d, n) = (design(&rhs)?, y.len());
    if d.cols.iter().any(|c| c.len() != n) { return Err(bad(&format!("the terms and {} have different lengths", response_name(items)))); }

    let off = d.intercept as usize;
    let fit = least_squares(&y, &d.cols, d.intercept);
    let kept = fit.kept();

    let entries = entries(&rhs);
    let within = |a: usize, b: usize| entries[a].iter().all(|(v, _)| entries[b].iter().any(|(w, _)| v == w));
    let mut terms = Vec::new();
    for (t, vars) in entries.iter().enumerate() {
        let Some((cell, labels)) = cells(vars, n) else { continue };
        // the effects of the mean, this term and the terms within it
        let mut part = vec![0.0; n];
        for (k, &j) in kept.iter().enumerate() {
            if j < off || within(d.assign[j - off], t) { part[k] = fit.effects[k]; }
        }
        r2_linalg::linpack::qy(&fit.qr, n, fit.rank, &fit.qraux, &mut part);
        let mut by = vec![Vec::new(); labels.len()];
        for (c, v) in cell.iter().zip(&part) { by[*c].push(*v); }
        let mut m = TermMeans { term: d.terms[t].clone(), labels: Vec::new(), means: Vec::new(), n: Vec::new() };
        // a combination that was never observed has no mean to compare
        for (label, v) in labels.into_iter().zip(&by).filter(|(_, v)| !v.is_empty()) {
            m.labels.push(label);
            m.means.push(moments::mean(v));
            m.n.push(v.len() as f64);
        }
        terms.push(m);
    }
    Ok(FittedMeans { terms, resid_ss: fit.effects[fit.rank..].iter().map(|v| v * v).sum(), resid_df: (n - fit.rank) as f64 })
}
