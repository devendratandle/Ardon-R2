//! Tests on k samples: equal variances (`bartlett.test`, `fligner.test`),
//! equal location by ranks (`kruskal.test`) and by means (`oneway.test`).

use super::input::{refuse, Input};
use super::report::{one, HTest};
use super::samples::{pooled, pooled_ranks, tie_sum, Sample};
use super::*;
use crate::moments::centred1_dense;
use r2_kernel::smath;
use r2_types::{EvalArg, R2Err, RVal};

/// A chi-squared statistic with its upper tail.
pub(super) fn chi_squared(name: &str, stat: f64, df: f64) -> HTest {
    HTest { statistic: one(name, stat), parameter: one("df", df), p: chi_sq_sf(stat, df), ..Default::default() }
}

/// n, mean and variance of each sample.
fn summaries(s: &[Vec<f64>]) -> Vec<(f64, f64, f64)> { Sample::all(s).iter().map(|s| (s.n, s.mean, s.var())).collect() }

/// `bartlett.test(x, g)`: equal variances of normal samples.
pub fn bi_bartlett_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (s, data) = Input::read("bartlett.test", a, &["x", "g", "..."])?.groups()?;
    if s.iter().any(|v| v.len() < 2) { return refuse("there must be at least 2 observations in each group"); }
    let all = Sample::all(&s);
    let each: Vec<(f64, f64)> = all.iter().map(|s| (s.n - 1.0, s.var())).collect();
    let k = s.len() as f64;
    let (shared, total) = pooled(&all);
    let spread = total * smath::ln(shared) - each.iter().map(|(n, v)| n * smath::ln(*v)).sum::<f64>();
    let scale = 1.0 + (each.iter().map(|x| 1.0 / x.0).sum::<f64>() - 1.0 / total) / (3.0 * (k - 1.0));
    let r = chi_squared("Bartlett's K-squared", spread / scale, k - 1.0);
    Ok(HTest { method: "Bartlett test of homogeneity of variances".into(), data, ..r }.finish())
}


/// `kruskal.test(x, g)`: Kruskal and Wallis's rank sum test.
pub fn bi_kruskal_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (s, data) = Input::read("kruskal.test", a, &["x", "g", "..."])?.groups()?;
    let (ranks, ties) = pooled_ranks(&s);
    let n: f64 = ranks.iter().map(|r| r.len() as f64).sum();
    let between: f64 = ranks.iter().map(|r| r.iter().sum::<f64>().powi(2) / r.len() as f64).sum();
    let tied = 1.0 - tie_sum(&ties) / (n * n * n - n);
    let stat = (12.0 * between / (n * (n + 1.0)) - 3.0 * (n + 1.0)) / tied;
    let r = chi_squared("Kruskal-Wallis chi-squared", stat, s.len() as f64 - 1.0);
    Ok(HTest { method: "Kruskal-Wallis rank sum test".into(), data, ..r }.finish())
}

/// `fligner.test(x, g)`: Fligner and Killeen's rank test of equal variances,
/// on distances from the medians.
pub fn bi_fligner_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (s, data) = Input::read("fligner.test", a, &["x", "g", "..."])?.groups()?;
    let far: Vec<Vec<f64>> = s.iter().map(|v| { let m = median_of(v); v.iter().map(|x| (x - m).abs()).collect() }).collect();
    let n = s.iter().map(Vec::len).sum::<usize>() as f64;
    let scores: Vec<Vec<f64>> = pooled_ranks(&far).0.into_iter()
        .map(|r| r.into_iter().map(|r| crate::dist::qnorm_approx((1.0 + r / (n + 1.0)) / 2.0)).collect()).collect();
    let (_, mean, ss) = centred1_dense(&scores.concat());
    let between: f64 = summaries(&scores).iter().map(|(n, m, _)| n * (m - mean) * (m - mean)).sum();
    let r = chi_squared("Fligner-Killeen:med chi-squared", between / (ss / (n - 1.0)), s.len() as f64 - 1.0);
    Ok(HTest { method: "Fligner-Killeen test of homogeneity of variances".into(), data, ..r }.finish())
}

pub(super) fn median_of(v: &[f64]) -> f64 {
    crate::median(&r2_types::na::from_cells(v)).unwrap_or(r2_types::na::NA_CELL)
}

/// `oneway.test(y ~ g, data, var.equal = FALSE)`: equal means, by Welch's F
/// unless the variances are taken as equal.
pub fn bi_oneway_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("oneway.test", a, &["x", "var.equal"])?;
    if q.formula_group().is_none() { return refuse("oneway.test: a two-sided formula is required, as in oneway.test(y ~ g)"); }
    let (s, data) = q.groups()?;
    if s.iter().any(|v| v.len() < 2) { return refuse("not enough observations"); }
    let each = summaries(&s);
    let k = s.len() as f64;
    let mut method = "One-way analysis of means".to_string();
    let (f, df) = if q.flag("var.equal", false) {
        let all = s.concat();
        let (n, mean, _) = centred1_dense(&all);
        let df = n as f64 - k;
        let between: f64 = each.iter().map(|(n, m, _)| n * (m - mean) * (m - mean)).sum();
        let within: f64 = each.iter().map(|(n, _, v)| (n - 1.0) * v).sum();
        ((between / (k - 1.0)) / (within / df), df)
    } else {
        method += " (not assuming equal variances)";
        let w: Vec<f64> = each.iter().map(|(n, _, v)| n / v).collect();
        let total: f64 = w.iter().sum();
        let mean = w.iter().zip(&each).map(|(w, e)| w * e.1).sum::<f64>() / total;
        let lack = w.iter().zip(&each).map(|(w, e)| (1.0 - w / total).powi(2) / (e.0 - 1.0)).sum::<f64>() / (k * k - 1.0);
        let between: f64 = w.iter().zip(&each).map(|(w, e)| w * (e.1 - mean) * (e.1 - mean)).sum();
        (between / ((k - 1.0) * (1.0 + 2.0 * (k - 2.0) * lack)), 1.0 / (3.0 * lack))
    };
    Ok(HTest {
        statistic: one("F", f), parameter: vec![("num df".into(), k - 1.0), ("denom df".into(), df)],
        p: f_sf(f, k - 1.0, df), method, data, ..Default::default()
    }.finish())
}
