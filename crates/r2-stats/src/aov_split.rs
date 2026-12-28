//! `summary(aov, split = list(f = list(name = 1, other = 2:3)))`: a term's
//! sum of squares divided among its contrasts. The effect of each column of
//! the model matrix is already a one-degree-of-freedom sum of squares, so a
//! part of a term is the sum over the columns it names.

use crate::htest::input::refuse;
use crate::terms::{formula_frame, sequential_ss, table, Design, Sequential};
use r2_types::{EvalArg, R2Err, RVal};
use std::sync::Arc;

/// The parts of one term: their names and the columns (from 0) of each.
type Parts = Vec<(String, Vec<usize>)>;

fn parts_of(term: &str, v: &RVal, columns: usize) -> Result<Parts, R2Err> {
    let items: Vec<(Option<Arc<str>>, RVal)> = match v {
        RVal::List(items, _) => items.clone(),
        v => {
            let names = match v { RVal::Numeric(_, at) | RVal::Integer(_, at) => at.names.clone(), _ => None };
            v.as_reals()?.into_iter().enumerate().map(|(i, x)| (names.as_ref().map(|n| n[i].clone()), RVal::Numeric(vec![x].into(), Default::default()))).collect()
        }
    };
    items.iter().enumerate().map(|(i, (name, at))| {
        let at: Vec<usize> = at.as_reals()?.into_iter().map(|x| x.unwrap_or(0.0) as usize).collect();
        if let Some(bad) = at.iter().find(|&&k| k == 0 || k > columns) { return refuse(format!("split: '{term}' has {columns} contrasts, so there is no contrast {bad}")); }
        Ok((name.as_deref().filter(|n| !n.is_empty()).map_or_else(|| format!("C{}", i + 1), str::to_string), at.into_iter().map(|k| k - 1).collect()))
    }).collect()
}

/// The parts an interaction gets from those of its factors, `a.b` for the
/// contrasts `a` of the first and `b` of the second.
fn interaction_parts(d: &Design, t: usize, columns: &[Vec<usize>], split: &[Option<Parts>]) -> Option<Parts> {
    let of = |v: &String| d.vars.iter().position(|u| u.len() == 1 && &u[0] == v).filter(|&m| split[m].is_some());
    let marks: Vec<(usize, usize)> = d.vars[t].iter().enumerate().filter_map(|(i, v)| Some((i, of(v)?))).collect();
    if marks.is_empty() { return None; }
    let mut parts: Parts = vec![(String::new(), (0..columns[t].len()).collect())];
    // the first factor's parts vary fastest
    for &(i, m) in marks.iter().rev() {
        let own = split[m].as_ref()?;
        parts = parts.iter().flat_map(|(name, at)| own.iter().map(move |(n, cols)| {
            let named = |k: &usize| cols.iter().any(|&c| d.parts[columns[m][c]][0] == d.parts[columns[t][*k]][i]);
            (if name.is_empty() { n.clone() } else { format!("{n}.{name}") }, at.iter().copied().filter(named).collect::<Vec<_>>())
        })).collect();
    }
    if marks.len() > 1 { parts.retain(|(_, at)| !at.is_empty()); }
    Some(parts)
}

/// The analysis of variance of a fit's formula with the terms in `split`
/// divided, and those of their interactions when `expand`.
pub fn split_table(formula: &RVal, split: &RVal, expand: bool) -> Result<Vec<(Arc<str>, RVal)>, R2Err> {
    let RVal::List(asked, _) = split else { return refuse("the 'split' argument must be a list") };
    let Some((_, y, d)) = formula_frame(&[EvalArg { name: None, value: formula.clone() }])? else { return refuse("split: the fit has no formula") };
    let s = sequential_ss(&y, &d.cols, &d.assign, d.terms.len(), d.intercept);
    let columns: Vec<Vec<usize>> = (0..d.terms.len()).map(|t| s.column_ss.iter().filter(|c| c.0 == t).map(|c| c.1).collect()).collect();
    let ss: Vec<Vec<f64>> = (0..d.terms.len()).map(|t| s.column_ss.iter().filter(|c| c.0 == t).map(|c| c.2).collect()).collect();

    let mut parts: Vec<Option<Parts>> = vec![None; d.terms.len()];
    for (name, v) in asked {
        let name = name.as_deref().unwrap_or("");
        let Some(t) = d.terms.iter().position(|t| t == name) else { return refuse(format!("unknown name '{name}' in the 'split' list")) };
        parts[t] = Some(parts_of(name, v, columns[t].len())?);
    }
    if expand {
        let given = parts.clone();
        for t in 0..parts.len() { if parts[t].is_none() && d.vars[t].len() > 1 { parts[t] = interaction_parts(&d, t, &columns, &given); } }
    }

    let (mut terms, mut all) = (Vec::new(), Sequential { term_df: Vec::new(), term_ss: Vec::new(), column_ss: Vec::new(), resid_df: s.resid_df, resid_ss: s.resid_ss });
    let mut row = |name: String, df: usize, ss: f64| { terms.push(name); all.term_df.push(df); all.term_ss.push(ss); };
    for t in 0..d.terms.len() {
        row(d.terms[t].clone(), s.term_df[t], s.term_ss[t]);
        for (name, at) in parts[t].iter().flatten() { row(format!("  {}: {name}", d.terms[t]), at.len(), at.iter().map(|&k| ss[t][k]).sum()); }
    }
    Ok(table(&terms, &all))
}
