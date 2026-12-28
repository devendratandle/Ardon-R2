//! Model terms and the sequential (Type I) ANOVA, as R's `model.matrix`,
//! `qr` and `anova.lm` compute them.
//!
//! The formula code hands each term over as one right-side entry; an
//! interaction `a:b` is an entry whose value lists `~interaction` and then
//! its variables. `design` expands every term to its columns (a factor by
//! its contrasts, `contrasts.rs`; an interaction is the product of its variables' columns, the
//! first varying fastest, as `model.matrix` orders them) and records which
//! term each column belongs to (R's `assign`).
//!
//! `sequential_ss` fits [1, X] with the shared QR block (`dqrls`, column
//! pivoting: it drops a column whose remainder is under 1e-7 of its norm,
//! R's `dqrdc2` rule, so an aliased column costs no degree of freedom)
//! and gives Q'y, the effects. Each term's sum of squares is the
//! sum of its columns' squared effects, the residual sum the rest.

use crate::htest::{fmt_pval, signif_stars};
use crate::models::model_matrix_expand;
use r2_types::{BinOp, EvalArg, Expr, R2Err, RVal};
use std::sync::Arc;

pub struct Design {
    pub cols: Vec<Vec<f64>>,
    pub names: Vec<String>,
    /// For each column, the index of its term in `terms` (0-based).
    pub assign: Vec<usize>,
    pub terms: Vec<String>,
    /// The variables of each term.
    pub vars: Vec<Vec<String>>,
    /// For each column, the coefficient of each of its term's variables.
    pub parts: Vec<Vec<String>>,
    /// False for `y ~ x - 1` or `y ~ 0 + x`.
    pub intercept: bool,
}

/// The columns of one variable: a matrix's columns, or its expansion.
fn variable_columns(name: &str, v: &RVal) -> Result<(Vec<Vec<f64>>, Vec<String>), R2Err> {
    if let RVal::Matrix(m) = v {
        let cols = (0..m.ncol).map(|c| (0..m.nrow).map(|r| m.get(r, c)).collect()).collect();
        let names = (0..m.ncol).map(|c| m.col_names.as_ref().and_then(|cn| cn.get(c))
            .map(|s| s.to_string()).unwrap_or(format!("{name}{}", c + 1))).collect();
        return Ok((cols, names));
    }
    model_matrix_expand(name, v)
}

/// A factor (or character) column: coded by contrasts or by indicators.
fn is_factor(v: &RVal) -> bool { matches!(v, RVal::Factor(_) | RVal::Character(..)) }

/// Every level's indicator column, `{name}{level}` (no reference level).
fn indicator_columns(name: &str, v: &RVal) -> Result<(Vec<Vec<f64>>, Vec<String>), R2Err> {
    let f = match v {
        RVal::Factor(f) => f.clone(),
        RVal::Character(..) => {
            let (labels, levels) = r2_types::factor_labels(v).unwrap_or_default();
            r2_types::Factor::with_levels(&labels, levels, false)
        }
        other => return variable_columns(name, other),
    };
    let cols = (0..f.levels.len()).map(|li| f.codes.iter().map(|c| match c {
        Some(c) if *c as usize == li => 1.0, Some(_) => 0.0, None => r2_types::na::NA_CELL }).collect()).collect();
    let names = f.levels.iter().map(|l| format!("{name}{l}")).collect();
    Ok((cols, names))
}

/// A term's key: its variables' names, sorted.
fn key(names: &[&str]) -> Vec<String> { let mut k: Vec<String> = names.iter().map(|s| s.to_string()).collect(); k.sort(); k }

/// An interaction's columns: products over its variables, the first
/// varying fastest, named `a2:b3`. A factor is coded by contrasts when the
/// term without it is in the model (or, for the last factor, when there is
/// an intercept), else by indicators: R's marginality rule, which gives
/// `subject:B` 12 columns in `Error(subject/B)` where contrasts alone give 10.
fn interaction_columns(parts: &[(Option<Arc<str>>, RVal)], keys: &[Vec<String>], intercept: bool)
    -> Result<(Vec<Vec<f64>>, Vec<Vec<String>>), R2Err>
{
    let vars: Vec<(&str, &RVal)> = parts.iter().filter(|(n, _)| n.as_deref() != Some("~interaction"))
        .map(|(n, v)| (n.as_deref().unwrap_or("x"), v)).collect();
    let mut cols: Vec<Vec<f64>> = Vec::new();
    let mut names: Vec<Vec<String>> = Vec::new();
    for (i, (n, v)) in vars.iter().enumerate() {
        let others: Vec<&str> = vars.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, (m, _))| *m).collect();
        let margin_present = if others.is_empty() { intercept } else { keys.contains(&key(&others)) };
        let (vc, vn) = if is_factor(v) && !margin_present { indicator_columns(n, v)? } else { variable_columns(n, v)? };
        if cols.is_empty() { cols = vc; names = vn.into_iter().map(|n| vec![n]).collect(); continue; }
        let (mut nc, mut nn) = (Vec::new(), Vec::new());
        for (b, bn) in vc.iter().zip(&vn) {
            for (a, an) in cols.iter().zip(&names) {
                nc.push(a.iter().zip(b).map(|(x, y)| x * y).collect());
                nn.push(an.iter().chain([bn]).cloned().collect());
            }
        }
        cols = nc;
        names = nn;
    }
    Ok((cols, names))
}

/// The design of a formula's right side (without the intercept column).
pub fn design(rhs: &RVal) -> Result<Design, R2Err> {
    let mut d = Design { cols: Vec::new(), names: Vec::new(), assign: Vec::new(), terms: Vec::new(), vars: Vec::new(), parts: Vec::new(), intercept: true };
    let add = |d: &mut Design, term: String, vars: Vec<String>, (cols, parts): (Vec<Vec<f64>>, Vec<Vec<String>>)| {
        let t = d.terms.len();
        d.terms.push(term);
        d.vars.push(vars);
        for (c, p) in cols.into_iter().zip(parts) { d.cols.push(c); d.names.push(p.join(":")); d.parts.push(p); d.assign.push(t); }
    };
    let single = |(cols, names): (Vec<Vec<f64>>, Vec<String>)| (cols, names.into_iter().map(|n| vec![n]).collect());
    match rhs {
        RVal::List(items, _) => {
            // First pass: the intercept and every term's variables, for the
            // marginality rule.
            let mut keys: Vec<Vec<String>> = Vec::new();
            for (name, val) in items {
                if name.as_deref() == Some("~intercept") { d.intercept = !matches!(val, RVal::Logical(v, _) if v.first() == Some(&Some(false))); continue; }
                if name.as_deref().map(|s| s.starts_with('~')).unwrap_or(false) { continue; }
                match val {
                    RVal::List(inner, _) if inner.first().and_then(|x| x.0.as_deref()) == Some("~interaction") => {
                        let vs: Vec<&str> = inner.iter().skip(1).filter_map(|(n, _)| n.as_deref()).collect();
                        keys.push(key(&vs));
                    }
                    _ => keys.push(vec![name.as_deref().unwrap_or("").to_string()]),
                }
            }
            let mut factor_seen = false;
            for (i, (name, val)) in items.iter().enumerate() {
                if name.as_deref().map(|s| s.starts_with('~')).unwrap_or(false) { continue; }
                let term = name.as_deref().map(str::to_string).unwrap_or(format!("x{}", i + 1));
                let (vars, cols) = match val {
                    RVal::List(inner, _) if inner.first().and_then(|x| x.0.as_deref()) == Some("~interaction") =>
                        (inner.iter().skip(1).map(|(n, _)| n.as_deref().unwrap_or("x").to_string()).collect(), interaction_columns(inner, &keys, d.intercept)?),
                    other => {
                        let (n, v) = match other {
                            RVal::List(inner, _) if !inner.is_empty() =>
                                (inner[0].0.as_deref().map(str::to_string).unwrap_or(term.clone()), &inner[0].1),
                            v => (term.clone(), v),
                        };
                        // Without an intercept R codes the first factor by
                        // indicators (all its levels).
                        let full = is_factor(v) && !d.intercept && !factor_seen;
                        if is_factor(v) { factor_seen = true; }
                        let cols = single(if full { indicator_columns(&n, v)? } else { variable_columns(&n, v)? });
                        (vec![n], cols)
                    }
                };
                add(&mut d, term, vars, cols);
            }
        }
        RVal::Null => {}
        v => { let c = single(variable_columns("x1", v)?); add(&mut d, "x1".into(), vec!["x1".into()], c); }
    }
    Ok(d)
}

pub struct Sequential {
    pub term_df: Vec<usize>,
    pub term_ss: Vec<f64>,
    /// Each kept column's term and its effect squared, in the fit's order.
    pub column_ss: Vec<(usize, usize, f64)>,
    pub resid_df: usize,
    pub resid_ss: f64,
}

/// The fit of `y` on [1, cols], as R's `lm.fit` makes it.
pub fn least_squares(y: &[f64], cols: &[Vec<f64>], intercept: bool) -> r2_linalg::linpack::LeastSquares {
    let n = y.len();
    let mut x = if intercept { vec![1.0; n] } else { Vec::with_capacity(n * cols.len()) };
    for c in cols { x.extend_from_slice(c); }
    r2_linalg::linpack::dqrls(&x, n, cols.len() + intercept as usize, y, 1e-7)
}

/// Type I sums of squares of `y` on [1, cols], terms in order.
pub fn sequential_ss(y: &[f64], cols: &[Vec<f64>], assign: &[usize], nterms: usize, intercept: bool) -> Sequential {
    // One dqrls fit, as R's anova.lm reads `fit$effects`: the kept columns'
    // effects squared, summed by term, are the sequential sums of squares.
    let n = y.len();
    let off = intercept as usize;
    let fit = least_squares(y, cols, intercept);
    let mut column_ss = Vec::new();
    let mut term_df = vec![0usize; nterms];
    let mut term_ss = vec![0.0; nterms];
    for (k, j) in fit.kept().into_iter().enumerate() {
        if j < off { continue; }
        let t = assign[j - off];
        term_df[t] += 1;
        term_ss[t] += fit.effects[k] * fit.effects[k];
        column_ss.push((t, j - off, fit.effects[k] * fit.effects[k]));
    }
    let resid_ss = fit.effects[fit.rank..].iter().map(|v| v * v).sum();
    Sequential { term_df, term_ss, column_ss, resid_df: n - fit.rank, resid_ss }
}

/// The table as R's columns: rows are the terms (a term whose columns were
/// all aliased is left out, as R leaves it out) and `Residuals`.
pub fn table(terms: &[String], s: &Sequential) -> Vec<(Arc<str>, RVal)> {
    let ms_r = s.resid_ss / s.resid_df as f64;
    let keep: Vec<usize> = (0..terms.len()).filter(|&t| s.term_df[t] > 0).collect();
    let mut rows: Vec<Option<Arc<str>>> = keep.iter().map(|&t| Some(Arc::from(terms[t].as_str()))).collect();
    rows.push(Some(Arc::from("Residuals")));
    let num = |v: Vec<Option<f64>>| RVal::Numeric(v.into(), Default::default());
    let df: Vec<Option<f64>> = keep.iter().map(|&t| Some(s.term_df[t] as f64)).chain([Some(s.resid_df as f64)]).collect();
    let ss: Vec<Option<f64>> = keep.iter().map(|&t| Some(s.term_ss[t])).chain([Some(s.resid_ss)]).collect();
    let ms: Vec<Option<f64>> = keep.iter().map(|&t| Some(s.term_ss[t] / s.term_df[t] as f64)).chain([Some(ms_r)]).collect();
    let f: Vec<Option<f64>> = keep.iter().map(|&t| Some(s.term_ss[t] / s.term_df[t] as f64 / ms_r)).chain([None]).collect();
    let p: Vec<Option<f64>> = f.iter().zip(&df).map(|(f, d)| f.map(|f|
        if s.resid_df > 0 { crate::htest::f_sf(f, d.unwrap(), s.resid_df as f64) } else { f64::NAN })).collect();
    vec![
        (Arc::from("Df"), num(df)), (Arc::from("Sum Sq"), num(ss)), (Arc::from("Mean Sq"), num(ms)),
        (Arc::from("F value"), num(f)), (Arc::from("Pr(>F)"), num(p)),
        (Arc::from("row.names"), RVal::Character(rows.into(), Default::default())),
    ]
}

/// Print a table built by `table`: `digits` significant digits per column
/// (R: 4 for summary(aov), 5 for anova), p-values by format.pval.
pub fn print_table(fields: &[(Arc<str>, RVal)], digits: usize) {
    let rows: Vec<String> = match fields.iter().find(|(n, _)| n.as_ref() == "row.names") {
        Some((_, RVal::Character(v, _))) => v.iter().map(|s| s.as_deref().unwrap_or("").to_string()).collect(),
        _ => Vec::new(),
    };
    let cols: Vec<(&str, Vec<Option<f64>>)> = fields.iter().filter(|(n, _)| matches!(n.as_ref(), "Df" | "Sum Sq" | "Mean Sq" | "F value" | "Pr(>F)"))
        .map(|(n, v)| (n.as_ref(), v.as_reals().unwrap_or_default())).collect();
    print_columns(&rows, &cols, digits);
}

/// Print columns under their names, right-aligned, a missing cell blank: df
/// columns whole, `Pr(...)` by format.pval, the rest to `digits` significant
/// digits. Stars and their key appear when a p-value is under 0.1, as in R.
pub fn print_columns(rows: &[String], cols: &[(&str, Vec<Option<f64>>)], digits: usize) {
    let is_p = |n: &str| n.starts_with("Pr(");
    let cells: Vec<Vec<String>> = cols.iter().map(|(name, v)| {
        if name.ends_with("Df") { return v.iter().map(|x| x.map(|d| format!("{}", d as i64)).unwrap_or_default()).collect(); }
        if is_p(name) { return v.iter().map(|p| p.map(fmt_pval).unwrap_or_default()).collect(); }
        let present: Vec<Option<f64>> = v.iter().copied().filter(|x| x.is_some()).collect();
        let mut it = r2_types::format_reals(&present, digits, 0).into_iter();
        v.iter().map(|x| if x.is_some() { it.next().unwrap_or_default().trim().to_string() } else { String::new() }).collect()
    }).collect();
    let p = cols.iter().find(|(n, _)| is_p(n)).map(|(_, v)| v.as_slice()).unwrap_or(&[]);
    let starred = p.iter().flatten().any(|p| *p < 0.1);
    let label = rows.iter().map(|s| s.len()).max().unwrap_or(0);
    let width: Vec<usize> = cols.iter().zip(&cells).map(|((n, _), c)| c.iter().map(|s| s.len()).max().unwrap_or(0).max(n.len())).collect();
    let mut head = format!("{:label$}", "");
    for ((n, _), w) in cols.iter().zip(&width) { head.push_str(&format!(" {n:>w$}")); }
    soutln!("{head}");
    for (i, row) in rows.iter().enumerate() {
        let mut line = format!("{row:<label$}");
        for (c, w) in cells.iter().zip(&width) { line.push_str(&format!(" {:>w$}", c.get(i).map(String::as_str).unwrap_or(""))); }
        if starred { line.push_str(&format!(" {}", p.get(i).copied().flatten().map(signif_stars).unwrap_or(""))); }
        soutln!("{line}");
    }
    if starred { soutln!("---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1"); }
}

/// The response as the formula writes it: a column's name, or `log(y)`.
pub fn response_name(formula: &[(Option<Arc<str>>, RVal)]) -> String {
    let get = |k: &str| formula.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| v);
    if let Some(RVal::List(v, _)) = get("~lhs") {
        if let Some((Some(n), _)) = v.first() { return n.to_string(); }
    }
    match get("~expr") {
        Some(RVal::Lang(e)) => match e.as_ref() { Expr::Binary { op: BinOp::Tilde, lhs, .. } => r2_types::deparse(lhs), _ => "y".into() },
        _ => "y".into(),
    }
}

/// The response and design of a model formula, rows with an NA dropped.
pub fn formula_frame(a: &[EvalArg]) -> Result<Option<(String, Vec<f64>, Design)>, R2Err> {
    let Some(RVal::List(items, _)) = a.first().map(|x| &x.value) else { return Ok(None) };
    let get = |k: &str| items.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| v.clone());
    let (Some(lhs), Some(rhs)) = (get("~lhs"), get("~rhs")) else { return Ok(None) };
    let yname = response_name(items);
    let ycol = match lhs { RVal::List(v, _) if !v.is_empty() => v[0].1.clone(), v => v };
    let y = ycol.as_reals()?;
    let mut d = design(&rhs)?;
    let keep: Vec<bool> = (0..y.len()).map(|i| y[i].is_some() && d.cols.iter().all(|c| c.get(i).is_some_and(|v| !v.is_nan()))).collect();
    let yk: Vec<f64> = y.iter().zip(&keep).filter(|(_, k)| **k).map(|(v, _)| v.unwrap()).collect();
    for c in d.cols.iter_mut() { *c = c.iter().zip(&keep).filter(|(_, k)| **k).map(|(v, _)| *v).collect(); }
    Ok(Some((yname, yk, d)))
}

/// `aov(y ~ a + b + a:b, data)`: R's summary(aov) table, one sequential
/// row per term.
pub fn aov_multi(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (_, y, d) = formula_frame(a)?.ok_or_else(|| R2Err {
        msg: "aov: needs a formula and data".into(), kind: r2_types::ErrKind::Runtime })?;
    let s = sequential_ss(&y, &d.cols, &d.assign, d.terms.len(), d.intercept);
    let t = table(&d.terms, &s);
    print_table(&t, 4);
    let mut fields: std::collections::HashMap<Arc<str>, RVal> = t.into_iter().collect();
    // one term: the names a one-way analysis is known by
    if let ([ss], [df]) = (&s.term_ss[..], &s.term_df[..]) {
        let (df, rdf) = (*df as f64, s.resid_df as f64);
        let f = (ss / df) / (s.resid_ss / rdf);
        for (k, v) in [
            ("f.statistic", f), ("p.value", crate::htest::f_sf(f, df, rdf)),
            ("ss.between", *ss), ("ss.within", s.resid_ss), ("ss.total", ss + s.resid_ss),
            ("df.between", df), ("df.within", rdf), ("ms.between", ss / df), ("ms.within", s.resid_ss / rdf),
        ] { fields.insert(Arc::from(k), RVal::Numeric(vec![Some(v)].into(), Default::default())); }
    }
    if let Some(c) = a.iter().find(|x| x.name.as_deref() == Some("_call")) { fields.insert(Arc::from("call"), c.value.clone()); }
    // the comparisons of means (`TukeyHSD`) refit from the formula's columns
    if let Some(f) = a.first() { fields.insert(Arc::from(".formula"), f.value.clone()); }
    Ok(RVal::TypeInstance(r2_types::TypeInstance { type_name: Arc::from("aov"), fields }))
}

/// The model matrix's columns for any right side, as every model function
/// takes them: the predictor columns (no intercept column), their names
/// with `(Intercept)` first when the model has one, and whether it does.
pub fn model_columns(rhs: &RVal) -> Result<(Vec<Vec<f64>>, Vec<String>, bool), R2Err> {
    let d = design(rhs)?;
    let intercept = d.intercept;
    let (cols, names) = d.into_columns();
    Ok((cols, names, intercept))
}

impl Design {
    /// The predictor columns, and every column's name, `(Intercept)` first
    /// when the model has one.
    pub fn into_columns(self) -> (Vec<Vec<f64>>, Vec<String>) {
        let mut names = Vec::with_capacity(self.names.len() + 1);
        if self.intercept { names.push("(Intercept)".to_string()); }
        names.extend(self.names);
        (self.cols, names)
    }
}
