//! Planned comparisons: weighted sums of a factor's means whose weights add
//! to nothing. The t test of two means is the contrast (1, -1).
//!
//! `contrast()` reads the means off the model: a mean of a level is the
//! fit's prediction there, every other factor averaged over its levels and
//! every covariate at its mean. So each contrast is a sum of coefficients
//! l'b with standard error sqrt(s2 l'(X'X)^-1 l), in unbalanced designs too.

use super::input::{refuse, Input};
use super::posthoc::Judge;
use super::report::{format_one, object};
use super::*;
use crate::term_means::entries;
use crate::terms::{design, formula_frame, least_squares, print_columns};
use r2_types::{numeric_matrix, EvalArg, Factor, Matrix, R2Err, RVal};

/// Contrasts by name, each with a weight for every mean.
pub(super) type Weights = Vec<(String, Vec<f64>)>;

/// The weights in `v`: a vector, a matrix with a column for each contrast, or
/// a list of vectors. A contrast without a name is called by the means it
/// sets against each other, `B,C-A`.
pub(super) fn weights(v: &RVal, labels: &[String]) -> Result<Weights, R2Err> {
    let columns: Vec<(Option<Arc<str>>, Vec<f64>)> = match v {
        RVal::List(items, _) => items.iter().map(|(n, v)| Ok((n.clone(), numeric_matrix(v)?.data.to_vec()))).collect::<Result<_, R2Err>>()?,
        v => {
            let m = numeric_matrix(v)?;
            (0..m.ncol).map(|j| (m.col_names.as_ref().map(|n| n[j].clone()), (0..m.nrow).map(|i| m.get(i, j)).collect())).collect()
        }
    };
    if columns.is_empty() { return refuse("no contrasts were given"); }
    columns.into_iter().map(|(name, w)| {
        if w.len() != labels.len() { return refuse(format!("a contrast has {} weights, but there are {} means: {}", w.len(), labels.len(), labels.join(", "))); }
        if w.iter().any(|x| !x.is_finite()) || w.iter().all(|x| *x == 0.0) { return refuse("the weights of a contrast must be numbers, not all of them 0"); }
        let size: f64 = w.iter().map(|x| x.abs()).sum();
        if w.iter().sum::<f64>().abs() > 1e-8 * size { return refuse("the weights of a contrast must add to 0"); }
        let side = |up: bool| labels.iter().zip(&w).filter(|(_, x)| if up { **x > 0.0 } else { **x < 0.0 }).map(|(l, _)| l.as_str()).collect::<Vec<_>>().join(",");
        Ok((name.filter(|n| !n.is_empty()).map_or_else(|| format!("{}-{}", side(true), side(false)), |n| n.to_string()), w))
    }).collect()
}

/// The means of a model's cells as sums of its coefficients.
struct Means { labels: Vec<String>, rows: Vec<Vec<f64>>, coef: Vec<f64>, cov: Vec<f64>, s2: f64, df: f64 }

/// `rhs` with every variable's values replaced.
fn with_values(rhs: &RVal, value: &dyn Fn(&str) -> Option<RVal>) -> RVal {
    match rhs {
        RVal::List(items, at) => RVal::List(items.iter().map(|(n, v)| (n.clone(), match v {
            RVal::List(..) => with_values(v, value),
            v => n.as_deref().and_then(value).unwrap_or_else(|| v.clone()),
        })).collect(), at.clone()),
        v => value("x1").unwrap_or_else(|| v.clone()),
    }
}

/// `n` rows of a covariate at its mean.
fn at_mean(v: &RVal, n: usize) -> Result<RVal, R2Err> {
    let m = numeric_matrix(v)?;
    let means: Vec<f64> = (0..m.ncol).map(|j| crate::moments::mean(&m.data[j * m.nrow..(j + 1) * m.nrow])).collect();
    Ok(match (v, &means[..]) {
        (RVal::Matrix(_), _) => { let mut out = Matrix::new(means.iter().flat_map(|x| vec![*x; n]).collect(), n, m.ncol); out.col_names = m.col_names.clone(); RVal::Matrix(out) }
        (_, [x, ..]) => rnums(&vec![*x; n]),
        _ => RVal::Null,
    })
}

fn means_of(formula: &RVal, which: Option<&str>) -> Result<(String, Means), R2Err> {
    let RVal::List(items, _) = formula else { return refuse("contrast: the fit has no formula") };
    let Some((_, y, d)) = formula_frame(&[EvalArg { name: None, value: formula.clone() }])? else { return refuse("contrast: the fit has no formula") };
    let rhs = items.iter().find(|(n, _)| n.as_deref() == Some("~rhs")).map_or(RVal::Null, |(_, v)| v.clone());
    let mut vars: Vec<(String, RVal)> = Vec::new();
    for (n, v) in entries(&rhs).into_iter().flatten() { if !vars.iter().any(|(m, _)| *m == n) { vars.push((n, v)); } }
    let (factors, covariates): (Vec<_>, Vec<_>) = vars.into_iter().partition(|(_, v)| matches!(v, RVal::Factor(_) | RVal::Character(..)));
    let mut factors: Vec<(String, Factor)> = factors.into_iter().filter_map(|(n, v)| Factor::from_values(&v).map(|f| (n, f))).collect();

    // the factors asked about come first, so their cells are the first runs
    let names: Vec<String> = match which {
        Some(w) if factors.iter().any(|(n, _)| n == w) => vec![w.to_string()],
        Some(w) => w.split(':').map(str::to_string).collect(),
        None => match &factors[..] {
            [(n, _)] => vec![n.clone()],
            [] => return refuse("contrast: no factors in the fitted model"),
            _ => return refuse(format!("contrast: say which factor with 'which': {}", factors.iter().map(|f| f.0.as_str()).collect::<Vec<_>>().join(", "))),
        },
    };
    for (i, n) in names.iter().enumerate() {
        match factors.iter().position(|(m, _)| m == n) {
            Some(at) if at >= i => { let f = factors.remove(at); factors.insert(i, f); }
            _ => return refuse(format!("contrast: the fit has no factor '{n}'")),
        }
    }
    let size = |f: &[(String, Factor)]| f.iter().map(|(_, f)| f.levels.len()).product::<usize>();
    let (cells, total) = (size(&factors[..names.len()]), size(&factors));
    if total > 1_000_000 { return refuse("contrast: the factors have too many combinations"); }
    let mut labels = vec![String::new()];
    for (_, f) in &factors[..names.len()] {
        labels = f.levels.iter().flat_map(|l| labels.iter().map(move |s| if s.is_empty() { l.to_string() } else { format!("{s}:{l}") })).collect();
    }
    let mut each = 1;
    let mut grid: Vec<(String, RVal)> = Vec::new();
    for (n, f) in factors {
        let k = f.levels.len();
        grid.push((n, RVal::Factor(Factor { codes: (0..total).map(|i| Some((i / each % k) as u32)).collect(), ..f })));
        each *= k;
    }
    for (n, v) in covariates { let v = at_mean(&v, total)?; grid.push((n, v)); }
    let g = design(&with_values(&rhs, &|n| grid.iter().find(|(m, _)| m == n).map(|(_, v)| v.clone())))?;
    let off = d.intercept as usize;
    let p = d.cols.len() + off;
    if g.cols.len() != d.cols.len() { return refuse("contrast: the model's columns cannot be made for its means"); }
    let rows: Vec<Vec<f64>> = (0..cells).map(|c| (0..p).map(|j| if j < off { 1.0 } else {
        (c..total).step_by(cells).map(|i| g.cols[j - off][i]).sum::<f64>() / (total / cells) as f64
    }).collect()).collect();

    let fit = least_squares(&y, &d.cols, d.intercept);
    let kept = fit.kept();
    let df = (y.len() - fit.rank) as f64;
    if df < 1.0 { return refuse("contrast: no residual degrees of freedom"); }
    // a column the fit left out is a sum of the kept ones; a mean that does
    // not agree with that sum depends on cells that were never observed
    let mut found = Vec::new();
    let column = |j: usize| if j < off { vec![1.0; y.len()] } else { d.cols[j - off].clone() };
    for j in (0..p).filter(|j| !kept.contains(j)) {
        let own = least_squares(&column(j), &kept.iter().map(|&k| column(k)).collect::<Vec<_>>(), false);
        found.push((j, own.coef));
    }
    let mut lost = vec![Vec::new(); cells];
    for (row, lost) in rows.iter().zip(&mut lost) {
        for (j, sum) in &found { lost.push(row[*j] - kept.iter().zip(sum).map(|(&k, b)| row[k] * b).sum::<f64>()); }
    }
    let coef = kept.iter().map(|&j| fit.coef[j]).collect();
    let cov = r2_linalg::chol2inv(fit.rank, &fit.r_factor()).map_err(|_| runtime_err("contrast: the fit is singular".into()))?;
    // what a mean loses rides at the end of its row, for `estimate` to check
    let rows = rows.iter().zip(lost).map(|(r, l)| kept.iter().map(|&j| r[j]).chain(l).collect()).collect();
    let s2 = fit.residuals.iter().map(|r| r * r).sum::<f64>() / df;
    Ok((names.join(":"), Means { labels, rows, coef, cov, s2, df }))
}

impl Means {
    /// The contrast with weights `w`: its estimate and standard error.
    fn estimate(&self, name: &str, w: &[f64]) -> Result<(f64, f64), R2Err> {
        let l: Vec<f64> = (0..self.rows[0].len()).map(|j| self.rows.iter().zip(w).map(|(r, w)| w * r[j]).sum()).collect();
        let (l, lost) = l.split_at(self.coef.len());
        if lost.iter().any(|x| x.abs() > 1e-6) { return refuse(format!("contrast: '{name}' cannot be estimated, as some combinations of the factors were not observed")); }
        let p = l.len();
        let var: f64 = (0..p).map(|i| l[i] * (0..p).map(|j| self.cov[i * p + j] * l[j]).sum::<f64>()).sum();
        Ok((l.iter().zip(&self.coef).map(|(l, b)| l * b).sum(), (self.s2 * var).sqrt()))
    }
    fn mean(&self, i: usize) -> f64 {
        let (row, lost) = self.rows[i].split_at(self.coef.len());
        if lost.iter().any(|x| x.abs() > 1e-6) { return f64::NAN; }
        row.iter().zip(&self.coef).map(|(l, b)| l * b).sum()
    }
}

const COLUMNS: [&str; 7] = ["Estimate", "Std. Error", "Df", "lwr.ci", "upr.ci", "t value", "Pr(>|t|)"];

/// `contrast(fit, which, coef, adjust = "none", conf.level = 0.95)`: planned
/// comparisons of the means of a factor, or of the cells `a:b` of several.
/// `coef` is a vector of weights, a matrix with a column for each contrast or
/// a named list; without it every pair is compared.
pub fn bi_contrast(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("contrast", a, &["fit", "which", "coef", "adjust", "conf.level"])?;
    let conf = q.conf()?;
    let adjust = q.choice("adjust", &["none", "bonferroni", "scheffe"])?;
    let formula = match q.value("fit") {
        Some(RVal::TypeInstance(i)) => match i.type_name.as_ref() { "lm" => i.fields.get(".model"), "aov" => i.fields.get(".formula"), _ => None },
        _ => None,
    };
    let Some(formula) = formula else { return refuse("contrast: 'fit' must be a fit made by lm() or aov() from a formula, without an Error() term") };
    let which = match q.value("which") { Some(RVal::Character(s, _)) => s.first().cloned().flatten(), None => None, _ => return refuse("contrast: 'which' must name a factor, or several as a:b") };
    let (term, m) = means_of(formula, which.as_deref())?;
    let k = m.labels.len();
    let asked = match q.value("coef") {
        Some(v) => weights(v, &m.labels)?,
        None => super::posthoc::every_pair(k).into_iter().map(|(i, j)| (format!("{}-{}", m.labels[i], m.labels[j]), (0..k).map(|l| f64::from(l == i) - f64::from(l == j)).collect())).collect(),
    };
    let judge = match adjust { "bonferroni" => Judge::Bonferroni(asked.len() as f64), "scheffe" => Judge::Scheffe(k as f64), _ => Judge::Alone };
    let critical = judge.critical(1.0 - conf, m.df);
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); COLUMNS.len()];
    for (name, w) in &asked {
        let (diff, se) = m.estimate(name, w)?;
        let c = judge.pair(diff, se, m.df, critical);
        for (col, v) in cols.iter_mut().zip([diff, se, m.df, c.lo, c.hi, diff / se, c.p]) { col.push(v); }
    }
    let rows: Vec<String> = asked.iter().map(|c| c.0.clone()).collect();
    soutln!("\n  Contrasts of the means of {term}");
    soutln!("    {}% confidence level{}\n", format_one(100.0 * conf, 7), match adjust { "none" => "", "scheffe" => ", Scheffe's adjustment", _ => ", Bonferroni's adjustment" });
    let shown: Vec<(&str, Vec<Option<f64>>)> = COLUMNS.iter().zip(&cols).map(|(n, c)| (*n, c.iter().map(|v| Some(*v)).collect())).collect();
    print_columns(&rows, &shown, 5);
    let mut table = Matrix::new(cols.concat(), rows.len(), COLUMNS.len());
    table.row_names = Some(rows.iter().map(|r| Arc::from(r.as_str())).collect());
    table.col_names = Some(COLUMNS.iter().map(|c| Arc::from(*c)).collect());
    let mut used = Matrix::new(asked.iter().flat_map(|c| c.1.clone()).collect(), k, rows.len());
    used.row_names = Some(m.labels.iter().map(|l| Arc::from(l.as_str())).collect());
    used.col_names = table.row_names.clone();
    let labels: Vec<&str> = m.labels.iter().map(String::as_str).collect();
    let means: Vec<f64> = (0..k).map(|i| m.mean(i)).collect();
    Ok(object("contrast", vec![("table", RVal::Matrix(table)), ("means", named(&means, &labels)), ("coef", RVal::Matrix(used)), ("adjust", rstr(adjust))]))
}
