//! Multi-stratum ANOVA, `aov(y ~ W * B + Error(subject/B))`, as R's `aov`
//! computes it with an Error() term (split-plot and repeated-measures
//! designs).
//!
//! The error design [1, subject, subject:B, ...] is triangularised by
//! Householder reflections with R's aliasing rule; each kept direction
//! labels one rotated row with the error term it came from (the intercept,
//! `subject`, `subject:B`, ...), and the rows past its rank are `Within`.
//! y and the treatment model matrix are rotated by the same reflections.
//! In each stratum the treatment columns whose squared length there is over
//! 1e-5 are kept (R's rule) and the terms' sequential sums of squares are
//! taken on those rows, which gives one ANOVA table per stratum.

use crate::terms::{design, print_table, sequential_ss, table};
use r2_types::{ErrKind, EvalArg, R2Err, RVal, TypeInstance};
use std::collections::HashMap;
use std::sync::Arc;

/// Householder reflections built column by column; aliased columns
/// (remainder under 1e-7 of their norm) are skipped, as dqrdc2 skips them.
struct Qr { n: usize, refl: Vec<Vec<f64>> }

impl Qr {
    fn apply(&self, x: &mut [f64]) {
        for (k, v) in self.refl.iter().enumerate() {
            let d: f64 = v.iter().zip(&x[k..]).map(|(a, b)| a * b).sum();
            for (xi, vi) in x[k..].iter_mut().zip(v) { *xi -= 2.0 * d * vi; }
        }
    }

    /// Add a column; true if it was kept (not aliased).
    fn push(&mut self, col: &[f64]) -> bool {
        let mut x = col.to_vec();
        let norm0 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        self.apply(&mut x);
        let k = self.refl.len();
        if k >= self.n { return false; }
        let rest = x[k..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm0 == 0.0 || rest < 1e-7 * norm0 { return false; }
        let mut v = x[k..].to_vec();
        v[0] += if v[0] >= 0.0 { rest } else { -rest };
        let vn = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        for a in v.iter_mut() { *a /= vn; }
        self.refl.push(v);
        true
    }
}

fn find<'a>(items: &'a [(Option<Arc<str>>, RVal)], k: &str) -> Option<&'a RVal> {
    items.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| v)
}

pub fn aov_strata(items: &[(Option<Arc<str>>, RVal)], a: &[EvalArg]) -> Result<RVal, R2Err> {
    let err = |m: &str| R2Err { msg: format!("aov: {m}"), kind: ErrKind::Runtime };
    let lhs = find(items, "~lhs").ok_or_else(|| err("no response"))?;
    let ycol = match lhs { RVal::List(v, _) if !v.is_empty() => v[0].1.clone(), v => v.clone() };
    let y: Vec<f64> = ycol.as_reals()?.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    if y.iter().any(|v| v.is_nan()) { return Err(err("Error() strata with missing responses are not supported")); }
    let n = y.len();
    let treat = design(find(items, "~rhs").unwrap_or(&RVal::Null))?;
    let errd = design(find(items, "~error_terms").ok_or_else(|| err("no Error() terms"))?)?;

    // Error design: intercept, then each error term's columns.
    let mut qr = Qr { n, refl: Vec::new() };
    let mut row_stratum: Vec<usize> = Vec::new(); // 0 = intercept, t + 1 = error term t
    if qr.push(&vec![1.0; n]) { row_stratum.push(0); }
    for (c, &t) in errd.cols.iter().zip(&errd.assign) {
        if qr.push(c) { row_stratum.push(t + 1); }
    }
    let within = errd.terms.len() + 1;
    row_stratum.resize(n, within);

    // Rotated response and treatment columns ([1, X]; the intercept is the
    // last pseudo-term, dropped from the tables).
    let mut qy = y.clone();
    qr.apply(&mut qy);
    let nt = treat.terms.len();
    let mut tcols: Vec<(Vec<f64>, usize)> = vec![(vec![1.0; n], nt)];
    tcols.extend(treat.cols.iter().cloned().zip(treat.assign.iter().copied()));
    for (c, _) in tcols.iter_mut() { qr.apply(c); }

    let mut names: Vec<String> = errd.terms.clone();
    names.insert(0, "(Intercept)".into());
    names.push("Within".into());
    let mut fields: HashMap<Arc<str>, RVal> = HashMap::new();
    let mut order: Vec<Option<Arc<str>>> = Vec::new();
    for (s, sname) in names.iter().enumerate() {
        let rows: Vec<usize> = (0..n).filter(|&i| row_stratum[i] == s).collect();
        if rows.is_empty() { continue; }
        let ys: Vec<f64> = rows.iter().map(|&i| qy[i]).collect();
        let mut cols = Vec::new();
        let mut assign = Vec::new();
        for (c, t) in &tcols {
            let cs: Vec<f64> = rows.iter().map(|&i| c[i]).collect();
            if cs.iter().map(|v| v * v).sum::<f64>() > 1e-5 { cols.push(cs); assign.push(*t); }
        }
        let seq = sequential_ss(&ys, &cols, &assign, nt + 1, false);
        let mut terms = treat.terms.clone();
        terms.push("(Intercept)".into());
        let mut seq = seq;
        seq.term_df[nt] = 0; // the intercept is not a row of R's tables
        let t = table(&terms, &seq);
        let has_rows = seq.term_df.iter().any(|&d| d > 0) || seq.resid_df > 0;
        if !has_rows { continue; }
        r2_types_print_header(sname);
        print_table(&t, 4);
        let key: Arc<str> = Arc::from(format!("Error: {sname}").as_str());
        order.push(Some(key.clone()));
        // As R's summary.aovlist: each stratum a list whose first element is
        // its table, so s$`Error: subject`[[1]]$`Sum Sq` reads the same.
        let tab = RVal::list(t.into_iter().map(|(k, v)| (Some(k), v)).collect());
        fields.insert(key, RVal::list(vec![(None, tab)]));
    }
    fields.insert(Arc::from("strata"), RVal::Character(order, Default::default()));
    if let Some(c) = a.iter().find(|x| x.name.as_deref() == Some("_call")) { fields.insert(Arc::from("call"), c.value.clone()); }
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("aovlist"), fields }))
}

fn r2_types_print_header(stratum: &str) { soutln!("\nError: {stratum}"); }
