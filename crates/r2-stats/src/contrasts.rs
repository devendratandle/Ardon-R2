//! How a factor enters a model: the coding matrix, one row for each level
//! and one column for each coefficient. Every model takes its columns from
//! [`columns`]; R's `contr.*` functions and `contrasts(f) <- ` give the
//! matrix, and without one it is `contr.treatment`, or `contr.poly` for an
//! ordered factor.

use crate::htest::input::{refuse, Input};
use r2_linalg::linpack::{dqrdc2, qy};
use r2_types::{numeric_matrix, Coding, EvalArg, Factor, Matrix, R2Err, RVal};
use std::sync::Arc;

type Labels = [Arc<str>];

/// `f` of every level (row) and column; `cols` names the columns.
fn table(levels: &Labels, ncol: usize, cols: Option<Vec<Arc<str>>>, f: impl Fn(usize, usize) -> f64) -> Matrix {
    let n = levels.len();
    let mut m = Matrix::new((0..ncol).flat_map(|j| (0..n).map(move |i| (i, j))).map(|(i, j)| f(i, j)).collect(), n, ncol);
    m.row_names = Some(levels.to_vec());
    m.col_names = cols;
    m
}

/// A column for every level: no contrasts.
pub fn indicators(levels: &Labels) -> Matrix { table(levels, levels.len(), Some(levels.to_vec()), |i, j| f64::from(i == j)) }

/// Each level against level `base`.
fn treatment(levels: &Labels, base: usize) -> Matrix {
    let others: Vec<usize> = (0..levels.len()).filter(|&l| l != base).collect();
    table(levels, others.len(), Some(others.iter().map(|&l| levels[l].clone()).collect()), |i, j| f64::from(others[j] == i))
}

/// Each level but the last against the mean of all.
fn sum(levels: &Labels) -> Matrix {
    let k = levels.len();
    table(levels, k - 1, None, |i, j| if i == k - 1 { -1.0 } else { f64::from(i == j) })
}

/// Each level against the mean of those before it.
fn helmert(levels: &Labels) -> Matrix {
    table(levels, levels.len() - 1, None, |i, j| if i <= j { -1.0 } else if i == j + 1 { j as f64 + 1.0 } else { 0.0 })
}

/// Orthonormal polynomials in the levels' `scores`, by the three-term
/// recurrence, each made orthogonal to those before it once more.
fn poly(levels: &Labels, scores: &[f64]) -> Matrix {
    let k = levels.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let centre = crate::moments::mean(scores);
    let y: Vec<f64> = scores.iter().map(|s| s - centre).collect();
    let mut p: Vec<Vec<f64>> = vec![vec![1.0 / (k as f64).sqrt(); k]];
    for j in 1..k {
        let mut next: Vec<f64> = p[j - 1].iter().zip(&y).map(|(p, y)| p * y).collect();
        for _ in 0..2 {
            for q in &p { let d = dot(q, &next); for (n, q) in next.iter_mut().zip(q) { *n -= d * q; } }
        }
        let size = dot(&next, &next).sqrt();
        p.push(next.into_iter().map(|v| v / size).collect());
    }
    let names = (1..k).map(|j| match j { 1 => ".L".into(), 2 => ".Q".into(), 3 => ".C".into(), j => Arc::from(format!("^{j}")) }).collect();
    table(levels, k - 1, Some(names), |i, j| p[j + 1][i])
}

/// The names of R's coding functions.
pub const NAMES: [&str; 5] = ["contr.treatment", "contr.sum", "contr.helmert", "contr.poly", "contr.SAS"];

/// The matrix the function `name` gives for `levels`.
pub fn by_name(name: &str, levels: &Labels) -> Result<Matrix, R2Err> {
    let k = levels.len();
    if k < 2 { return refuse(format!("contrasts not defined for {} degrees of freedom", k as i64 - 1)); }
    Ok(match name {
        "contr.treatment" => treatment(levels, 0),
        "contr.SAS" => treatment(levels, k - 1),
        "contr.sum" => sum(levels),
        "contr.helmert" => helmert(levels),
        "contr.poly" if k > 95 => return refuse(format!("orthogonal polynomials cannot be represented accurately enough for {} degrees of freedom", k - 1)),
        "contr.poly" => Matrix { row_names: None, ..poly(levels, &(1..=k).map(|i| i as f64).collect::<Vec<_>>()) },
        _ => return refuse(format!("'{name}' is not a contrast function")),
    })
}

/// The coding matrix of a factor: its own, or the default of its kind.
pub fn coding(f: &Factor) -> Result<Matrix, R2Err> {
    match &f.contrasts {
        Some(Coding::Matrix(m)) => Ok(m.as_ref().clone()),
        Some(Coding::Named(name)) => by_name(name, &f.levels),
        None => by_name(if f.ordered { "contr.poly" } else { "contr.treatment" }, &f.levels),
    }
}

/// The columns of a factor in a model matrix, named `{base}{column}`, or
/// `{base}1`, `{base}2` when the coding matrix has no names.
pub fn columns(base: &str, f: &Factor) -> Result<(Vec<Vec<f64>>, Vec<String>), R2Err> {
    if f.levels.len() < 2 { return refuse(format!("contrasts can be applied only to factors with 2 or more levels (got '{base}')")); }
    let m = coding(f)?;
    let cols = (0..m.ncol).map(|j| f.codes.iter().map(|c| c.map_or(r2_types::na::NA_CELL, |c| m.get(c as usize, j))).collect()).collect();
    let names = (0..m.ncol).map(|j| m.col_names.as_ref().map_or_else(|| format!("{base}{}", j + 1), |n| format!("{base}{}", n[j]))).collect();
    Ok((cols, names))
}

/// `contrasts(f, how.many) <- value`: columns that are missing are made
/// orthogonal to the given ones; none may repeat what the others say.
pub fn assign(f: &mut Factor, value: &RVal, how_many: Option<usize>) -> Result<(), R2Err> {
    let k = f.levels.len();
    if k < 2 { return refuse("contrasts can be applied only to factors with 2 or more levels"); }
    let mut m = numeric_matrix(value)?;
    if m.nrow != k { return refuse("wrong number of contrast matrix rows"); }
    if m.data.iter().any(|v| !v.is_finite()) { return refuse("a contrast matrix cannot have missing values"); }
    let want = how_many.unwrap_or(k - 1).clamp(1, k - 1);
    let given = m.ncol.min(want);
    m.data.truncate(given * k);
    if m.ncol < want {
        let mut qr = vec![1.0; k];
        qr.extend_from_slice(&m.data);
        let d = dqrdc2(&mut qr, k, given + 1, 1e-7);
        if d.rank != given + 1 { return refuse("singular contrast matrix"); }
        for j in given + 1..=want {
            let mut unit = vec![0.0; k];
            unit[j] = 1.0;
            qy(&qr, k, d.rank, &d.qraux, &mut unit);
            m.data.extend(unit);
        }
    }
    let names = m.col_names.take().map(|n| n.into_iter().take(given).chain(std::iter::repeat_n(Arc::from(""), want - given)).collect());
    let mut full = Matrix::new(m.data.to_vec(), k, want);
    full.row_names = Some(f.levels.clone());
    full.col_names = names;
    f.contrasts = Some(Coding::Matrix(Arc::new(full)));
    Ok(())
}

/// The levels `n` stands for: 1 to n, or the values themselves.
fn levels(n: Option<&RVal>) -> Result<Vec<Arc<str>>, R2Err> {
    let Some(v) = n else { return refuse("argument \"n\" is missing, with no default") };
    if let (false, Ok(x)) = (matches!(v, RVal::Character(..) | RVal::Factor(_)), v.as_reals()) {
        if let [Some(n)] = x[..] {
            if n > 1e4 { return refuse("contrasts: more than 10000 levels"); }
            if n.is_nan() || n <= 1.0 { return refuse("not enough degrees of freedom to define contrasts"); }
            return Ok((1..=n as usize).map(|i| Arc::from(i.to_string())).collect());
        }
    }
    Ok(r2_types::factor_labels(v).map(|(l, _)| l).unwrap_or_default().into_iter().map(|l| l.unwrap_or_else(|| Arc::from("NA"))).collect())
}

fn contr(name: &'static str, a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read(name, a, match name {
        "contr.treatment" => &["n", "base", "contrasts", "sparse"][..],
        "contr.poly" => &["n", "scores", "contrasts", "sparse"],
        _ => &["n", "contrasts", "sparse"],
    })?;
    let levels = levels(q.value("n"))?;
    let k = levels.len();
    let all = !q.flag("contrasts", true);
    let m = by_name(name, &levels)?;
    let m = match (q.number("base").ok().flatten().filter(|_| name == "contr.treatment"), q.value("scores").filter(|_| name == "contr.poly")) {
        (Some(b), _) => {
            if !(b >= 1.0 && b <= k as f64) { return refuse("baseline group number out of range"); }
            treatment(&levels, b as usize - 1)
        }
        (_, Some(_)) => {
            let s: Vec<f64> = q.reals("scores")?.into_iter().map(r2_types::na::to_cell).collect();
            if s.len() != k { return refuse("'scores' argument is of the wrong length"); }
            if (0..k).any(|i| !s[i].is_finite() || s[..i].contains(&s[i])) { return refuse("'scores' must all be different numbers"); }
            Matrix { row_names: None, ..poly(&levels, &s) }
        }
        _ => m,
    };
    if !all { return Ok(RVal::Matrix(m)); }
    if name != "contr.poly" { return Ok(RVal::Matrix(indicators(&levels))); }
    let mut full = Matrix::new([vec![1.0; k], m.data.to_vec()].concat(), k, k);
    full.col_names = m.col_names.map(|n| std::iter::once(Arc::from("^0")).chain(n).collect());
    Ok(RVal::Matrix(full))
}

pub fn bi_contr_treatment(a: &[EvalArg]) -> Result<RVal, R2Err> { contr("contr.treatment", a) }
pub fn bi_contr_sum(a: &[EvalArg]) -> Result<RVal, R2Err> { contr("contr.sum", a) }
pub fn bi_contr_helmert(a: &[EvalArg]) -> Result<RVal, R2Err> { contr("contr.helmert", a) }
pub fn bi_contr_poly(a: &[EvalArg]) -> Result<RVal, R2Err> { contr("contr.poly", a) }
pub fn bi_contr_sas(a: &[EvalArg]) -> Result<RVal, R2Err> { contr("contr.SAS", a) }

/// `contrasts(x, contrasts = TRUE)`: the coding matrix of a factor.
pub fn bi_contrasts(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("contrasts", a, &["x", "contrasts", "sparse"])?;
    let f = match q.value("x") {
        Some(RVal::Factor(f)) => f.clone(),
        Some(v @ RVal::Logical(..)) => Factor::from_values(v).unwrap_or_else(|| Factor::with_levels(&[], Vec::new(), false)),
        _ => return refuse("contrasts apply only to factors"),
    };
    Ok(RVal::Matrix(if q.flag("contrasts", true) { coding(&f)? } else { indicators(&f.levels) }))
}

/// `relevel(x, ref)`: the same factor with level `ref` first.
pub fn bi_relevel(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("relevel", a, &["x", "ref", "..."])?;
    let Some(RVal::Factor(f)) = q.value("x") else { return refuse("'relevel' only for (unordered) factors") };
    if f.ordered { return refuse("'relevel' only for (unordered) factors"); }
    let at = match q.value("ref") {
        Some(RVal::Character(s, _)) if s.len() == 1 => s[0].as_ref().and_then(|s| f.levels.iter().position(|l| l == s)),
        Some(v @ (RVal::Numeric(..) | RVal::Integer(..))) if r2_types::rval_length(v) == 1 =>
            v.scalar_f64()?.filter(|r| *r >= 1.0 && *r <= f.levels.len() as f64).map(|r| r as usize - 1),
        _ => return refuse("'ref' must be of length one"),
    };
    let Some(at) = at else { return refuse("'ref' must be an existing level") };
    let place = |c: u32| if c as usize == at { 0 } else if (c as usize) < at { c + 1 } else { c };
    let mut levels = f.levels.clone();
    levels[..=at].rotate_right(1);
    Ok(RVal::Factor(Factor { codes: f.codes.iter().map(|c| c.map(place)).collect(), levels, ordered: false, contrasts: None }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(k: usize) -> Vec<Arc<str>> { (1..=k).map(|i| Arc::from(i.to_string())).collect() }

    #[test]
    fn polynomials_stay_orthonormal() {
        let m = by_name("contr.poly", &labels(60)).unwrap();
        for a in 0..m.ncol {
            assert!((0..60).map(|i| m.get(i, a)).sum::<f64>().abs() < 1e-13);
            for b in 0..=a {
                let d: f64 = (0..60).map(|i| m.get(i, a) * m.get(i, b)).sum();
                assert!((d - f64::from(a == b)).abs() < 1e-13, "{a} {b} {d}");
            }
        }
    }

    #[test]
    fn missing_contrasts_are_orthogonal_to_the_given_one() {
        let mut f = Factor::with_levels(&[], labels(4), false);
        let v = RVal::Numeric(vec![Some(3.0), Some(-1.0), Some(-1.0), Some(-1.0)].into(), Default::default());
        assign(&mut f, &v, None).unwrap();
        let m = coding(&f).unwrap();
        assert_eq!((m.nrow, m.ncol), (4, 3));
        for j in 1..3 {
            assert!((0..4).map(|i| m.get(i, j)).sum::<f64>().abs() < 1e-14);
            assert!((0..4).map(|i| m.get(i, j) * m.get(i, 0)).sum::<f64>().abs() < 1e-14);
        }
        let flat = RVal::Numeric(vec![Some(2.0); 4].into(), Default::default());
        assert!(assign(&mut f, &flat, None).is_err());
    }
}
