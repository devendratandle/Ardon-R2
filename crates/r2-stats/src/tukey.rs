//! The distributions behind simultaneous comparisons of means: Tukey's
//! studentized range and Dunnett's largest contrast with a control.
//!
//! Both are a probability about normal means, averaged over the estimated
//! standard deviation. The integrands are smooth and fall off like a normal
//! density at both ends, where equal steps converge faster than any power of
//! the step, so one rule serves both integrals. The upper tail is integrated
//! as itself, not as 1 minus the lower, so small p-values keep their digits.

use crate::dist::{flag, param_vec, phi, phi_upper};
use r2_kernel::smath;
use r2_types::{na, EvalArg, R2Err, RVal, Real};

/// The sum over equal steps of `f` out from `start`, each way until the terms
/// no longer count and are falling.
fn outward(start: f64, h: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
    let mut sum = f(start);
    for dir in [h, -h] {
        let (mut last, mut k) = (f64::INFINITY, 1.0);
        while k < 4000.0 {
            let v = f(start + dir * k);
            sum += v;
            if v <= last && v <= 1e-18 * sum { break; }
            last = v;
            k += 1.0;
        }
    }
    sum
}

const STEP: f64 = 0.125;
const PEAK: f64 = 0.398_942_280_401_432_7; // 1 / sqrt(2 pi)

/// Lower and upper tail of the range of `k` standard normal values.
pub fn normal_range(w: f64, k: f64) -> (f64, f64) {
    if w <= 0.0 { return (0.0, 1.0); }
    if w == f64::INFINITY { return (1.0, 0.0); }
    // the largest value at z, the others within w below it
    let m = k - 1.0;
    let sum = |lower: bool| {
        let n = ((w + 18.0) / STEP).ceil() as usize;
        let mut s = 0.0;
        for i in 0..=n {
            let z = i as f64 * STEP - 9.0;
            let density = smath::exp(-0.5 * z * z);
            s += density * if lower {
                let inside = if z > w { phi_upper(z - w) - phi_upper(z) } else { phi(z) - phi(z - w) };
                smath::exp(m * smath::ln(inside.max(0.0)))
            } else {
                let below = phi(z);
                // a^m - (a - b)^m without losing a small b
                smath::exp(m * smath::ln(below)) * -smath::expm1(m * smath::log1p(-(phi(z - w) / below).min(1.0)))
            };
        }
        (s * k * STEP * PEAK).min(1.0)
    };
    let upper = sum(false);
    if upper < 0.5 { (1.0 - upper, upper) } else { let lower = sum(true); (lower, 1.0 - lower) }
}

/// The average of `tail(s)` over an estimated standard deviation `s` with
/// `df` degrees of freedom; `centre` is about where the product is largest.
fn over_sd(df: f64, centre: f64, tail: impl Fn(f64) -> f64) -> f64 {
    if df == f64::INFINITY { return tail(1.0); }
    // in t = log s the density is exp(df (t - (e^(2t) - 1) / 2)), up to a constant
    let density = |t: f64| smath::exp(df * (t - 0.5 * smath::expm1(2.0 * t)));
    let h = (0.5 / (2.0 * df).sqrt()).min(0.125);
    let total = outward(0.0, h, density);
    outward(centre, h, |t| { let d = density(t); if d == 0.0 { 0.0 } else { d * tail(smath::exp(t)) } }) / total
}

/// Lower and upper tail of a statistic `q` divided by an estimated standard
/// deviation, from its two tails for a known one.
fn studentized(q: f64, df: f64, known: impl Fn(f64) -> (f64, f64)) -> (f64, f64) {
    if q <= 0.0 { return (0.0, 1.0); }
    if q == f64::INFINITY { return (1.0, 0.0); }
    let centre = 0.5 * smath::ln(df / (df + 0.5 * q * q));
    let upper = over_sd(df, if centre.is_finite() { centre } else { 0.0 }, |s| known(q * s).1).min(1.0);
    if upper < 0.5 { return (1.0 - upper, upper); }
    let lower = over_sd(df, 0.0, |s| known(q * s).0).min(1.0);
    (lower, 1.0 - lower)
}

/// Lower and upper tail of the studentized range: `k` means, `df` degrees of
/// freedom, the largest of `ranges` independent ones.
pub fn studentized_range(q: f64, k: f64, df: f64, ranges: f64) -> (f64, f64) {
    if q.is_nan() || k.is_nan() || df.is_nan() || ranges.is_nan() { return (q + k + df + ranges, q + k + df + ranges); }
    if k < 2.0 || df < 2.0 || ranges < 1.0 { return (f64::NAN, f64::NAN); }
    studentized(q, df, |w| {
        let (l, u) = normal_range(w, k);
        if ranges == 1.0 { return (l, u); }
        let log = ranges * if u < 0.5 { smath::log1p(-u) } else { smath::ln(l) };
        (smath::exp(log), -smath::expm1(log))
    })
}

/// Lower and upper tail of the largest contrast of several means with one
/// control: |t| when `two`, else t. `lambda[i]` is sqrt(n_i / (n_i + n_0)).
pub fn largest_contrast(t: f64, lambda: &[f64], df: f64, two: bool) -> (f64, f64) {
    if t.is_nan() || df.is_nan() { return (t + df, t + df); }
    // a control much smaller than a group makes that contrast's curve steep
    let step = STEP * lambda.iter().map(|l| 3.0 * (1.0 - l * l).sqrt()).fold(1.0, f64::min);
    let known = |d: f64| {
        // given the control's own deviation z the contrasts are independent
        let log_inside = |z: f64| lambda.iter().map(|&l| {
            let sd = (1.0 - l * l).sqrt();
            let out = phi_upper((d - l * z) / sd) + if two { phi((-d - l * z) / sd) } else { 0.0 };
            if out < 0.5 { smath::log1p(-out) } else {
                smath::ln(if two { phi((d - l * z) / sd) - phi((-d - l * z) / sd) } else { phi((d - l * z) / sd) }.max(0.0))
            }
        }).sum::<f64>();
        let (mut lower, mut upper) = (0.0, 0.0);
        let half = d.abs() + 9.0;
        for i in 0..=(2.0 * half / step).ceil() as usize {
            let z = i as f64 * step - half;
            let (density, log) = (smath::exp(-0.5 * z * z), log_inside(z));
            lower += density * smath::exp(log);
            upper += density * -smath::expm1(log);
        }
        ((lower * step * PEAK).min(1.0), (upper * step * PEAK).min(1.0))
    };
    if two { return studentized(t, df, known); }
    // a one-sided contrast may be negative; its upper tail then is not small
    let centre = if t > 0.0 && df.is_finite() { 0.5 * smath::ln(df / (df + t * t)) } else { 0.0 };
    let (lower, upper) = (over_sd(df, 0.0, |s| known(t * s).0), over_sd(df, centre, |s| known(t * s).1));
    (lower.min(1.0), upper.min(1.0))
}

/// The value whose upper tail is `p` (a continuous falling function of q),
/// searched on the scale of log odds, where it is nearly straight.
pub(crate) fn upper_quantile(p: f64, lowest: f64, tails: impl Fn(f64) -> (f64, f64)) -> f64 {
    let odds = |l: f64, u: f64| smath::ln(l) - smath::ln(u);
    let target = odds(1.0 - p, p);
    let gap = |q: f64| { let (l, u) = tails(q); (odds(l, u) - target).clamp(-1e6, 1e6) };
    let (mut lo, mut hi) = (lowest, 4.0);
    while gap(hi) < 0.0 && hi < 1e12 { lo = hi; hi *= 2.0; }
    r2_numerics::zeroin(|q| Ok::<f64, ()>(gap(q)), lo, hi, gap(lo), gap(hi), 1e-13, 200).map(|r| r.root).map_or(f64::NAN, |q| q)
}

/// The studentized range's value with upper tail `p`.
pub fn range_quantile(p: f64, k: f64, df: f64, ranges: f64) -> f64 {
    if (p + k + df + ranges).is_nan() { return p + k + df + ranges; }
    if !(0.0..=1.0).contains(&p) || k < 2.0 || df < 2.0 || ranges < 1.0 { return f64::NAN; }
    if p == 0.0 { return f64::INFINITY; }
    if p == 1.0 { return 0.0; }
    upper_quantile(p, 0.0, |q| studentized_range(q, k, df, ranges))
}

fn parameters(a: &[EvalArg], fname: &str) -> Result<Vec<Vec<Real>>, R2Err> {
    let need = |name: &str, pos| param_vec(a, name, pos)?.ok_or_else(|| R2Err {
        msg: format!("{fname}: argument \"{name}\" is missing, with no default"), kind: r2_types::ErrKind::Runtime });
    Ok(vec![need("nmeans", 1)?, need("df", 2)?, param_vec(a, "nranges", 3)?.unwrap_or(vec![Some(1.0)])])
}

/// `ptukey(q, nmeans, df, nranges = 1, lower.tail = TRUE, log.p = FALSE)`.
pub fn bi_ptukey(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (lower, log) = (flag(a, "lower.tail", 4, true), flag(a, "log.p", 5, false));
    crate::betagamma::map_recycled(a, &parameters(a, "ptukey")?, |q, p| {
        let (l, u) = studentized_range(q, p[0], p[1], p[2]);
        let (this, other) = if lower { (l, u) } else { (u, l) };
        if !log { this } else if other < 0.5 { smath::log1p(-other) } else { smath::ln(this) }
    })
}

/// `qtukey(p, nmeans, df, nranges = 1, lower.tail = TRUE, log.p = FALSE)`.
pub fn bi_qtukey(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (lower, log) = (flag(a, "lower.tail", 4, true), flag(a, "log.p", 5, false));
    crate::betagamma::map_recycled(a, &parameters(a, "qtukey")?, |p, v| {
        if na::is_na_cell(p) { return p; }
        let upper = match (log, lower) { (false, false) => p, (false, true) => 1.0 - p, (true, false) => smath::exp(p), (true, true) => -smath::expm1(p) };
        range_quantile(upper, v[0], v[1], v[2])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn near(a: f64, b: f64, rel: f64) { assert!((a - b).abs() <= rel * b.abs(), "{a:e} is not {b:e}"); }

    #[test]
    fn two_means_are_a_t_test() {
        // the range of two studentized means is sqrt(2) |t|
        for (t, df) in [(0.1, 2.0), (2.0, 5.0), (3.5, 10.0), (12.0, 30.0), (40.0, 7.0), (6.0, 2000.0)] {
            near(studentized_range(t * std::f64::consts::SQRT_2, 2.0, df, 1.0).1, 2.0 * crate::htest::t_cdf(-t, df), 1e-12);
        }
    }

    #[test]
    fn the_quantile_undoes_the_tail() {
        for (p, k, df) in [(0.05, 3.0, 10.0), (0.01, 8.0, 4.0), (0.5, 20.0, 60.0), (0.999, 4.0, 9.0), (1e-9, 5.0, 12.0)] {
            near(studentized_range(range_quantile(p, k, df, 1.0), k, df, 1.0).1, p, 1e-9);
        }
    }

    #[test]
    fn one_contrast_is_a_t_test_and_tables_agree() {
        near(largest_contrast(2.5, &[0.6], 12.0, true).1, 2.0 * crate::htest::t_cdf(-2.5, 12.0), 1e-12);
        near(largest_contrast(-0.7, &[0.6], 12.0, false).1, crate::htest::t_cdf(0.7, 12.0), 1e-12);
        // Dunnett (1964), equal groups: 3 treatments, 20 df, 5 % two-sided: 2.54
        let l = [std::f64::consts::FRAC_1_SQRT_2; 3];
        let d = upper_quantile(0.05, 0.0, |t| largest_contrast(t, &l, 20.0, true));
        assert!((d - 2.54).abs() < 0.005, "{d}");
    }
}
