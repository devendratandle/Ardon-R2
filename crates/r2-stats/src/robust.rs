//! Summaries built on order statistics or weights: `mad`, `IQR`,
//! `fivenum`, `weighted.mean` and the trimmed mean.
//!
//! Missing values follow the shared rules (`r2_types::na`), with each
//! function's own R default: `fivenum` drops them unless told not to,
//! `IQR` refuses them (it is a quantile), the others return NA.

use r2_types::na::{self, Clean, Na};
use r2_types::{rnum, Attrs, ErrKind, EvalArg, R2Err, RVal, Real};

fn err(msg: &str) -> R2Err { R2Err { msg: msg.into(), kind: ErrKind::Runtime } }

fn num(x: Real) -> RVal { RVal::Numeric(vec![x].into(), Attrs::default()) }

/// The value of an argument by name, else by position among the unnamed.
fn arg(a: &[EvalArg], name: &str, pos: usize) -> Option<RVal> {
    a.iter().find(|e| e.name.as_deref() == Some(name))
        .or_else(|| a.iter().filter(|e| e.name.is_none()).nth(pos))
        .map(|e| e.value.clone())
        .filter(|v| !matches!(v, RVal::Null))
}

fn scalar(a: &[EvalArg], name: &str, pos: usize) -> Result<Option<f64>, R2Err> {
    Ok(match arg(a, name, pos) { Some(v) => v.scalar_f64()?, None => None })
}

/// Median of values without NaN; sorts in place. NaN when empty.
fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() { return f64::NAN; }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// `mad(x, center = median(x), constant = 1.4826, na.rm = FALSE)`.
pub fn bi_mad(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let x = arg(a, "x", 0).unwrap_or(RVal::Null).as_reals()?;
    let Clean::Values(xs) = na::clean_reals(&x, na::na_rm(a)?) else { return Ok(num(None)) };
    if xs.is_empty() { return Ok(num(None)); }
    let mut v = xs.into_owned();
    let center = match arg(a, "center", 1) { Some(c) => c.scalar_f64()?, None => Some(median(&mut v)) };
    let Some(center) = center else { return Ok(num(None)) };
    let constant = scalar(a, "constant", 2)?.unwrap_or(1.4826);
    for x in v.iter_mut() { *x = (*x - center).abs(); }
    Ok(rnum(constant * median(&mut v)))
}

/// `IQR(x, na.rm = FALSE, type = 7)`: the distance between the quartiles
/// `quantile` gives, with its error for missing values.
pub fn bi_iqr(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let mut q = vec![
        EvalArg { name: None, value: arg(a, "x", 0).unwrap_or(RVal::Null) },
        EvalArg { name: Some("probs".into()), value: r2_types::rnums(&[0.25, 0.75]) },
    ];
    if let Some(v) = arg(a, na::NA_RM, 1) { q.push(EvalArg { name: Some(na::NA_RM.into()), value: v }); }
    if let Some(v) = arg(a, "type", 2) { q.push(EvalArg { name: Some("type".into()), value: v }); }
    let quartiles = crate::summary::bi_quantile(&q)?.as_reals()?;
    Ok(num(match quartiles[..] { [Some(lo), Some(hi)] => Some(hi - lo), _ => None }))
}

/// `fivenum(x, na.rm = TRUE)`: Tukey's five numbers.
pub fn bi_fivenum(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let x = arg(a, "x", 0).unwrap_or(RVal::Null).as_reals()?;
    let mode = arg(a, na::NA_RM, 1).map_or(Ok(Na::Remove), |v| na::na_rm_value(&v))?;
    let mut v = match na::clean_reals(&x, mode) { Clean::Values(v) => v.into_owned(), Clean::Missing(_) => Vec::new() };
    if v.is_empty() { return Ok(RVal::Numeric(vec![None; 5].into(), Attrs::default())); }
    v.sort_by(f64::total_cmp);
    let n = v.len() as f64;
    let n4 = ((n + 3.0) / 2.0).floor() / 2.0;
    let at = |d: f64| 0.5 * (v[d.floor() as usize - 1] + v[d.ceil() as usize - 1]);
    Ok(r2_types::rnums(&[1.0, n4, (n + 1.0) / 2.0, n + 1.0 - n4, n].map(at)))
}

/// `weighted.mean(x, w, na.rm = FALSE)`. `na.rm` drops the pairs whose `x`
/// is missing; a missing weight stays and makes the result missing. An
/// element of weight zero does not count, even when it is missing.
pub fn bi_weighted_mean(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let mode = na::na_rm(a)?;
    let x = arg(a, "x", 0).unwrap_or(RVal::Null);
    let Some(w) = arg(a, "w", 1) else {
        let mut m = vec![EvalArg { name: None, value: x }];
        m.extend(a.iter().filter(|e| e.name.as_deref() == Some(na::NA_RM)).cloned());
        return crate::bi_mean(&m);
    };
    let (x, w) = (x.as_reals()?, w.as_reals()?);
    if x.len() != w.len() { return Err(err("'x' and 'w' must have the same length")); }
    let pairs: Vec<(Real, Real)> = x.into_iter().zip(w)
        .filter(|(x, _)| mode == Na::Keep || x.is_some_and(|v| !v.is_nan())).collect();
    if pairs.is_empty() { return Ok(rnum(f64::NAN)); } // 0 / 0, as the mean of nothing
    let weights: Vec<Real> = pairs.iter().map(|p| p.1).collect();
    let total = match na::clean_reals(&weights, Na::Keep) {
        Clean::Values(w) => r2_arrow::rsum::sum(&w),
        Clean::Missing(m) => return Ok(num(m)),
    };
    let terms: Vec<Real> = pairs.iter()
        .filter_map(|(x, w)| { let w = w.unwrap_or(r2_types::na::NA_CELL) / total; (w != 0.0).then(|| x.map(|x| x * w)) }).collect();
    Ok(num(match na::clean_reals(&terms, Na::Keep) {
        Clean::Values(t) => Some(r2_arrow::rsum::sum(&t)),
        Clean::Missing(m) => m,
    }))
}

/// The `trim` of `mean(x, trim = 0)`, when it asks for trimming.
pub(crate) fn trim_arg(a: &[EvalArg]) -> Result<Option<f64>, R2Err> {
    if a.len() < 2 { return Ok(None); }
    Ok(scalar(a, "trim", 1)?.filter(|t| *t > 0.0))
}

/// R's `mean.default(x, trim)`: drop `floor(n * trim)` values at each end;
/// half or more is the median. NA when a value is missing.
pub(crate) fn trimmed_mean(a: &[EvalArg], trim: f64) -> Result<RVal, R2Err> {
    let x = arg(a, "x", 0).unwrap_or(RVal::Null).as_reals()?;
    let Clean::Values(v) = na::clean_reals(&x, na::na_rm(a)?) else { return Ok(num(None)) };
    let mut v = v.into_owned();
    if v.is_empty() { return Ok(rnum(f64::NAN)); }
    if trim >= 0.5 { return Ok(rnum(median(&mut v))); }
    v.sort_by(f64::total_cmp);
    let lo = (v.len() as f64 * trim).floor() as usize;
    Ok(rnum(r2_arrow::rsum::mean(&v[lo..v.len() - lo])))
}

/// The six numbers of `summary(x)` for values without NaN: minimum, first
/// quartile, median, mean, third quartile, maximum (type-7 quantiles).
/// `None` when there is no value.
pub fn six_numbers(xs: &[f64]) -> Option<[f64; 6]> {
    if xs.is_empty() { return None; }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let at = |p: f64| {
        let h = (v.len() - 1) as f64 * p;
        let (lo, hi) = (v[h.floor() as usize], v[h.ceil() as usize]);
        if lo == hi { lo } else { lo + (h - h.floor()) * (hi - lo) }
    };
    Some([v[0], at(0.25), at(0.5), r2_arrow::rsum::mean(&v), at(0.75), v[v.len() - 1]])
}
