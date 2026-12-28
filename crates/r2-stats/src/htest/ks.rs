//! `ks.test`: Kolmogorov and Smirnov's test of one sample against a
//! distribution, or of two samples against each other.

use super::input::{refuse, Input};
use super::options::Tail;
use super::report::{one, HTest};
use super::*;
use r2_kernel::smath;
use r2_types::{na, EvalArg, R2Err, RVal};

const FORMALS: [&str; 6] = ["x", "y", "...", "alternative", "exact", "simulate.p.value"];

/// For a one-sample test, the sorted sample and the arguments of the
/// distribution named by `y`: the engine calls it and gives its values back
/// to `one_sample`. `None` when `y` is a second sample.
pub fn ks_one_sample(a: &[EvalArg]) -> Result<Option<(RVal, Vec<f64>, Vec<EvalArg>)>, R2Err> {
    let q = Input::read("ks.test", a, &FORMALS)?;
    if q.formula_group().is_some() { return Ok(None); }
    match q.value("y") {
        Some(f @ (RVal::Closure(_) | RVal::BuiltinFn(_) | RVal::Character(..))) => {
            let mut x = na::present(&q.reals("x")?);
            x.sort_by(f64::total_cmp);
            Ok(Some((f.clone(), x, q.dots().to_vec())))
        }
        _ => Ok(None),
    }
}

fn found(q: &Input, tail: Tail, d: f64, p: f64, exact: bool, about: [&str; 2], method: String, data: String) -> RVal {
    let name = match tail { Tail::Two => "D", Tail::Less => "D^-", Tail::Greater => "D^+" };
    let mut alternative = match tail { Tail::Two => "two-sided", Tail::Less => about[0], Tail::Greater => about[1] }.to_string();
    if let (Some(l), true) = (q.formula_levels(), tail != Tail::Two) {
        // the formula's groups by name
        let side = if tail == Tail::Less { "below" } else { "above" };
        alternative = format!("the CDF of {} lies {side} that of {}", l[0], l.get(1).map_or("", String::as_str));
    }
    HTest {
        statistic: one(name, d), p: p.clamp(0.0, 1.0), alternative: Some(alternative),
        method: format!("{} {method}", if exact { "Exact" } else { "Asymptotic" }), data,
        extra: vec![("exact", RVal::Logical(vec![Some(exact)].into(), Default::default()))], ..Default::default()
    }.finish()
}

/// The test of the sorted sample whose distribution function values are `cdf`.
pub fn ks_test_one(a: &[EvalArg], cdf: &[f64]) -> Result<RVal, R2Err> {
    let q = Input::read("ks.test", a, &FORMALS)?;
    q.not_yet("ks.test", "simulate.p.value")?;
    let (tail, n) = (q.tail()?, cdf.len());
    if n < 1 { return refuse("not enough 'x' data"); }
    let nf = n as f64;
    let mut x = na::present(&q.reals("x")?);
    x.sort_by(f64::total_cmp);
    let tied = x.windows(2).any(|w| w[0] == w[1]);
    if tied { na::warn("ties should not be present for the one-sample Kolmogorov-Smirnov test"); }
    let exact = q.flag_if("exact").unwrap_or(n < 100 && !tied);
    // how far the distribution lies above the sample's steps, and below them
    let above = cdf.iter().enumerate().map(|(i, c)| c - i as f64 / nf).fold(f64::NEG_INFINITY, f64::max);
    let below = cdf.iter().enumerate().map(|(i, c)| 1.0 / nf - (c - i as f64 / nf)).fold(f64::NEG_INFINITY, f64::max);
    let d = match tail { Tail::Two => above.max(below), Tail::Less => above, Tail::Greater => below };
    let p = match (tail == Tail::Two, exact) {
        (true, true) => 1.0 - two_sided_exact(d, n),
        (true, false) => limit_upper(nf.sqrt() * d),
        (false, true) => one_sided_exact(d, n),
        (false, false) => smath::exp(-2.0 * nf * d * d),
    };
    let about = ["the CDF of x lies below the null hypothesis", "the CDF of x lies above the null hypothesis"];
    Ok(found(&q, tail, d, p, exact, about, "one-sample Kolmogorov-Smirnov test".into(), q.data_name(|| q.text("x"))))
}

/// `ks.test(x, y)` with two samples.
pub fn bi_ks_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("ks.test", a, &FORMALS)?;
    q.not_yet("ks.test", "simulate.p.value")?;
    let tail = q.tail()?;
    let (mut x, mut y) = q.two_samples()?;
    if x.is_empty() { return refuse("not enough 'x' data"); }
    if y.is_empty() { return refuse("not enough 'y' data"); }
    x.sort_by(f64::total_cmp);
    y.sort_by(f64::total_cmp);
    let (m, n) = (x.len(), y.len());
    let exact = q.flag_if("exact").unwrap_or(m * n < 10000);
    // Walk the values in order. `(i, j)` counts those passed; the steps differ
    // by (i n - j m) / (m n), judged where a value ends (`ends[i + j]`).
    let (mut i, mut j) = (0, 0);
    let mut ends = vec![false; m + n + 1];
    let mut far = (0i64, 0i64);
    while i < m || j < n {
        let v = match (x.get(i), y.get(j)) { (Some(a), Some(b)) => a.min(*b), (Some(a), None) => *a, (None, Some(b)) => *b, _ => break };
        while i < m && x[i] == v { i += 1; }
        while j < n && y[j] == v { j += 1; }
        ends[i + j] = true;
        let gap = (i * n) as i64 - (j * m) as i64;
        far = (far.0.max(gap), far.1.min(gap));
    }
    let gap = match tail { Tail::Two => far.0.max(-far.1), Tail::Greater => far.0, Tail::Less => -far.1 };
    let d = gap as f64 / (m * n) as f64;
    let p = if gap <= 0 { 1.0 } else if exact {
        reaches(gap, m, n, &ends, tail)
    } else {
        if ends[1..].iter().any(|e| !e) { na::warn("p-value will be approximate in the presence of ties"); }
        let z = d * ((m * n) as f64 / (m + n) as f64).sqrt();
        if tail == Tail::Two { limit_upper(z) } else { smath::exp(-2.0 * z * z) }
    };
    let about = ["the CDF of x lies below that of y", "the CDF of x lies above that of y"];
    Ok(found(&q, tail, d, p, exact, about, "two-sample Kolmogorov-Smirnov test".into(), q.pair_name("x", "y")))
}

/// The probability that a random order of the two samples brings the steps
/// `gap` or more apart: a walk over (i, j) that is counted once it has.
fn reaches(gap: i64, m: usize, n: usize, ends: &[bool], tail: Tail) -> f64 {
    let apart = |i: usize, j: usize| {
        let g = (i * n) as i64 - (j * m) as i64;
        ends[i + j] && match tail { Tail::Two => g.abs() >= gap, Tail::Greater => g >= gap, Tail::Less => -g >= gap }
    };
    // still[j]: the chance of being at (i, j) without having reached it
    let mut still = vec![0.0f64; n + 1];
    let mut reached = 0.0;
    for i in 0..=m {
        for j in 0..=n {
            let left = (m + n - i - j) as f64;
            let mut p = if i == 0 && j == 0 { 1.0 } else { 0.0 };
            if i > 0 { p += still[j] * (m - i + 1) as f64 / (left + 1.0); }
            if j > 0 { p += still[j - 1] * (n - j + 1) as f64 / (left + 1.0); }
            if apart(i, j) { reached += p; p = 0.0; }
            still[j] = p;
        }
    }
    reached
}

/// P(K > z) for Kolmogorov's limit distribution.
fn limit_upper(z: f64) -> f64 {
    if z <= 0.0 { return 1.0; }
    if z < 1.0 {
        // the series in exp(-pi^2 / 8 z^2), which is quick here
        let w = std::f64::consts::PI * std::f64::consts::PI / (8.0 * z * z);
        let s: f64 = (0..).map(|k| smath::exp(-((2 * k + 1) as f64).powi(2) * w)).take_while(|t| *t > 1e-18).sum();
        return 1.0 - s * (2.0 * std::f64::consts::PI).sqrt() / z;
    }
    let term = |k: i32| smath::exp(-2.0 * (k as f64 * z).powi(2));
    2.0 * (1..).map(|k| if k % 2 == 1 { term(k) } else { -term(k) }).take_while(|t| t.abs() > 1e-20).sum::<f64>()
}

/// P(D+ >= d) for a sample of n (Birnbaum and Tingey).
fn one_sided_exact(d: f64, n: usize) -> f64 {
    if d <= 0.0 { return 1.0; }
    if d >= 1.0 { return 0.0; }
    let nf = n as f64;
    (0..=(nf * (1.0 - d)).floor() as usize).map(|j| {
        let at = d + j as f64 / nf;
        if at >= 1.0 && j < n { return 0.0; }
        smath::exp(ln_choose(nf, j as f64) + (nf - j as f64) * smath::ln(1.0 - at) + (j as f64 - 1.0) * smath::ln(at))
    }).sum::<f64>() * d
}

/// P(D < d) for a sample of n, by Marsaglia, Tsang and Wang's matrix power.
fn two_sided_exact(d: f64, n: usize) -> f64 {
    let nf = n as f64;
    let k = (nf * d).floor() as usize + 1;
    let m = 2 * k - 1;
    let h = k as f64 - nf * d;
    let mut a = vec![0.0f64; m * m];
    for i in 0..m { for j in 0..m { if i + 1 >= j { a[i * m + j] = 1.0; } } }
    for i in 0..m {
        a[i * m] -= h.powi(i as i32 + 1);
        a[(m - 1) * m + i] -= h.powi((m - i) as i32);
    }
    if 2.0 * h - 1.0 > 0.0 { a[(m - 1) * m] += (2.0 * h - 1.0).powi(m as i32); }
    for i in 0..m { for j in 0..m { for g in 1..=(i + 1).saturating_sub(j) { a[i * m + j] /= g as f64; } } }
    let (q, e) = power(&a, 0, m, n);
    let (mut s, mut e) = (q[(k - 1) * m + k - 1], e);
    for i in 1..=n {
        s = s * i as f64 / nf;
        if s < 1e-140 { s *= 1e140; e -= 140; }
    }
    s * 10f64.powi(e)
}

/// A^n as (matrix, power of ten).
fn power(a: &[f64], ea: i32, m: usize, n: usize) -> (Vec<f64>, i32) {
    if n == 1 { return (a.to_vec(), ea); }
    let times = |x: &[f64], y: &[f64]| {
        let mut z = vec![0.0; m * m];
        for i in 0..m { for k in 0..m { let v = x[i * m + k]; for j in 0..m { z[i * m + j] += v * y[k * m + j]; } } }
        z
    };
    let (half, eh) = power(a, ea, m, n / 2);
    let (mut v, mut e) = (times(&half, &half), 2 * eh);
    if n % 2 == 1 { v = times(a, &v); e += ea; }
    if v[(m / 2) * m + m / 2] > 1e140 { v.iter_mut().for_each(|x| *x *= 1e-140); e += 140; }
    (v, e)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Marsaglia, Tsang and Wang's own check: K(10, 0.274) = 0.6284796154565
    #[test]
    fn the_exact_distribution_is_the_published_one() {
        assert!((two_sided_exact(0.274, 10) - 0.628_479_615_456_5).abs() < 1e-12);
        // both series agree where they meet
        assert!((limit_upper(0.999_999_999) - limit_upper(1.0)).abs() < 1e-8);
    }
}
