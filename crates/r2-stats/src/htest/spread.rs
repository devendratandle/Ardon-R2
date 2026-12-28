//! Two samples compared in spread: `var.test`, `mood.test`, `ansari.test`.

use super::exact::Counted;
use super::input::{refuse, Input};
use super::options::Tail;
use super::report::{one, HTest, Interval};
use super::wilcox::midranks;
use super::*;
use crate::betagamma::qbeta_xy;
use crate::betatail::pbeta_log_tails;
use crate::dist::phi_upper;
use crate::moments::centred1_dense;
use r2_kernel::smath;
use r2_types::{na, EvalArg, R2Err, RVal};

/// P(F <= f)
fn f_cdf(f: f64, m: f64, n: f64) -> f64 {
    if f <= 0.0 { return 0.0; }
    smath::exp(pbeta_log_tails(m * f / (m * f + n), n / (m * f + n), m / 2.0, n / 2.0).0)
}
/// The f with P(F > f) = p.
pub(super) fn f_upper_quantile(p: f64, m: f64, n: f64) -> f64 {
    let (x, y) = qbeta_xy(smath::ln(p), n / 2.0, m / 2.0, true);
    (y / x) * (n / m)
}

/// The two-sided p-value of a statistic with these tails.
pub(super) fn p_of(tail: Tail, lower: f64, upper: f64) -> f64 {
    match tail { Tail::Less => lower, Tail::Greater => upper, Tail::Two => (2.0 * lower.min(upper)).min(1.0) }
}

/// `var.test(x, y, ratio = 1)`: the F test of two normal variances.
pub fn bi_var_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("var.test", a, &["x", "y", "ratio", "alternative", "conf.level", "..."])?;
    let ratio = q.number("ratio")?.unwrap_or(1.0);
    if !(ratio.is_finite() && ratio > 0.0) { return refuse("'ratio' must be a single positive number"); }
    let (tail, level) = (q.tail()?, q.conf()?);
    let (mut x, mut y) = q.two_samples()?;
    x.retain(|v| v.is_finite());
    y.retain(|v| v.is_finite());
    if x.len() < 2 { return refuse("not enough 'x' observations"); }
    if y.len() < 2 { return refuse("not enough 'y' observations"); }
    let (m, n) = (x.len() as f64 - 1.0, y.len() as f64 - 1.0);
    let estimate = (centred1_dense(&x).2 / m) / (centred1_dense(&y).2 / n);
    let f = estimate / ratio;
    // the lower limit divides by an upper quantile; the upper by a lower one,
    // which is 1 / the upper quantile of the reversed ratio
    let low = |p: f64| estimate / f_upper_quantile(p, m, n);
    let high = |p: f64| estimate * f_upper_quantile(p, n, m);
    let (lo, hi) = match tail {
        Tail::Two => (low((1.0 - level) / 2.0), high((1.0 - level) / 2.0)),
        Tail::Greater => (low(1.0 - level), f64::INFINITY),
        Tail::Less => (0.0, high(1.0 - level)),
    };
    Ok(HTest {
        statistic: one("F", f), parameter: vec![("num df".into(), m), ("denom df".into(), n)],
        p: p_of(tail, f_cdf(f, m, n), f_sf(f, m, n)), interval: Some(Interval { lo, hi, level }),
        estimate: one("ratio of variances", estimate), null: one("ratio of variances", ratio),
        alternative: Some(tail.name().into()), method: "F test to compare two variances".into(),
        data: q.pair_name("x", "y"), ..Default::default()
    }.finish())
}

/// `mood.test(x, y)`: Mood's test of scale, from squared distances of the
/// ranks to their middle; tied values share their average.
pub fn bi_mood_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("mood.test", a, &["x", "y", "alternative", "..."])?;
    let tail = q.tail()?;
    let (x, y) = q.two_samples()?;
    let (m, n) = (x.len() as f64, y.len() as f64);
    let total = m + n;
    if total < 3.0 { return refuse("not enough observations"); }
    let all = [x.as_slice(), &y].concat();
    let (ranks, ties) = midranks(&all);
    // the mean of (r - middle)^2 over the t ranks a tied value covers
    let size: std::collections::HashMap<u64, f64> = {
        let mut sorted = ranks.clone();
        sorted.sort_by(f64::total_cmp);
        sorted.dedup();
        sorted.iter().map(|r| r.to_bits()).zip(ties.iter().copied()).collect()
    };
    let score = |r: &f64| { let t = size[&r.to_bits()]; (r - (total + 1.0) / 2.0).powi(2) + (t * t - 1.0) / 12.0 };
    let stat: f64 = ranks[..x.len()].iter().map(score).sum();
    let mean = m * (total * total - 1.0) / 12.0;
    let mut var = m * n * (total + 1.0) * (total + 2.0) * (total - 2.0) / 180.0;
    let mut before = 0.0;
    let mut lost = 0.0;
    for t in &ties {
        before += t;
        lost += t * (t * t - 1.0) * (t * t - 4.0 + 15.0 * (total - 2.0 * before + t).powi(2));
    }
    var -= m * n / (180.0 * total * (total - 1.0)) * lost;
    let z = (stat - mean) / var.sqrt();
    Ok(HTest {
        statistic: one("Z", z), p: p_of(tail, phi_upper(-z), phi_upper(z)), alternative: Some(tail.name().into()),
        method: "Mood two-sample test of scale".into(), data: q.pair_name("x", "y"), ..Default::default()
    }.finish())
}

/// `ansari.test(x, y)`: Ansari and Bradley's test of scale. A small statistic
/// means `x` sits at the ends, so the tails are reversed.
pub fn bi_ansari_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("ansari.test", a, &["x", "y", "alternative", "exact", "conf.int", "conf.level", "..."])?;
    q.not_yet("ansari.test", "conf.int")?;
    let tail = q.tail()?;
    let (x, y) = q.two_samples()?;
    if x.is_empty() { return refuse("not enough 'x' observations"); }
    if y.is_empty() { return refuse("not enough 'y' observations"); }
    let (m, n) = (x.len() as f64, y.len() as f64);
    let total = m + n;
    let (ranks, ties) = midranks(&[x.as_slice(), &y].concat());
    let scores: Vec<f64> = ranks.iter().map(|r| r.min(total - r + 1.0)).collect();
    let stat: f64 = scores[..x.len()].iter().sum();
    let tied = ties.iter().any(|t| *t > 1.0);
    let exact = q.flag_if("exact").unwrap_or(m < 50.0 && n < 50.0);
    let (lower, upper) = if exact && !tied {
        let d = Counted::subset(&scores, x.len());
        (d.lower(stat), d.upper(stat))
    } else {
        if exact { na::warn("cannot compute exact p-value with ties"); }
        let (_, mean, ss) = centred1_dense(&scores);
        let z = (stat - m * mean) / (m * n * ss / (total - 1.0) / total).sqrt();
        (phi_upper(-z), phi_upper(z))
    };
    Ok(HTest {
        statistic: one("AB", stat), p: p_of(tail, upper, lower), null: one("ratio of scales", 1.0),
        alternative: Some(tail.name().into()), method: "Ansari-Bradley test".into(), data: q.pair_name("x", "y"), ..Default::default()
    }.finish())
}
