//! The interval and the estimate of a shift from a Wilcoxon test
//! (`wilcox.test(conf.int = TRUE)`): the shifts the test does not reject,
//! read from the sorted differences when the test is exact, and by finding
//! where the normal statistic crosses its limits otherwise.

use super::exact::Counted;
use super::k_samples::median_of;
use super::options::Tail;
use super::report::Interval;
use super::wilcox::{RankSum, RankSumLaw};
use crate::dist::qnorm_approx;
use r2_numerics::zeroin;
use r2_types::{na, R2Err};

#[derive(Clone, Copy)]
pub(super) struct Wanted { pub tail: Tail, pub level: f64, pub correct: bool, pub tol: f64 }

const SLACK: f64 = 10.0 * f64::EPSILON;
/// How many shifts before the limit are looked at again.
const RIPPLE: usize = 8;

/// The exact interval from the sorted differences `d`. Without ties the
/// statistic is the number of differences above the shift, and `lower` and
/// `quantile` its distribution.
fn counted(d: &[f64], w: Wanted, lower: impl Fn(f64) -> f64, quantile: impl Fn(f64) -> f64) -> Interval {
    let alpha = 1.0 - w.level;
    let sides = if w.tail == Tail::Two { 2.0 } else { 1.0 };
    let mut k = quantile(alpha / sides);
    if lower(k) <= alpha / sides + SLACK { k += 1.0; }
    let k = k as usize;
    if k == 0 { return Interval { lo: f64::NEG_INFINITY, hi: f64::INFINITY, level: 1.0 }; }
    Interval {
        lo: if w.tail == Tail::Less { f64::NEG_INFINITY } else { d[k - 1] },
        hi: if w.tail == Tail::Greater { f64::INFINITY } else { d[d.len() - k] },
        level: 1.0 - sides * lower(k as f64 - 1.0),
    }
}

/// The exact interval when values are tied: `tails` gives both p-values of a
/// shift, which change only at the differences `d`.
fn searched(d: &[f64], w: Wanted, tails: impl Fn(f64) -> Result<(f64, f64), R2Err>) -> Result<Interval, R2Err> {
    let alpha = (1.0 - w.level) / if w.tail == Tail::Two { 2.0 } else { 1.0 } + SLACK;
    let n = d.len();
    // from one end inwards: the first gap whose shift is not rejected
    let search = |up: bool| -> Result<(f64, f64), R2Err> {
        let at = |k: usize| if up { d[k] } else { d[n - 1 - k] };
        let out = if up { -1.0 } else { 1.0 };
        let p = |shift: f64| tails(shift).map(|(l, u)| if up { u } else { l });
        if p(at(0) + out)? > alpha { return Ok((out * f64::INFINITY, 0.0)); }
        // the shifts to try, equal ones once, each with the difference it
        // follows
        let mut steps: Vec<(f64, f64)> = (0..n - 1).map(|k| ((at(k) + at(k + 1)) / 2.0, at(k))).collect();
        steps.dedup_by_key(|s| s.0);
        // the p-value rises with the shift, but for ripples where ties regroup
        let (mut out, mut inside) = (0, steps.len());
        while out < inside {
            let mid = (out + inside) / 2;
            if p(steps[mid].0)? > alpha { inside = mid; } else { out = mid + 1; }
        }
        for k in (inside.saturating_sub(RIPPLE)..inside).rev() { if p(steps[k].0)? > alpha { inside = k; } }
        let spent = if inside == 0 { 0.0 } else { p(steps[inside - 1].0)? };
        Ok((steps.get(inside).map_or(at(n - 1), |s| s.1), spent))
    };
    let (lo, a) = if w.tail == Tail::Less { (f64::NEG_INFINITY, 0.0) } else { search(true)? };
    let (hi, b) = if w.tail == Tail::Greater { (f64::INFINITY, 0.0) } else { search(false)? };
    Ok(Interval { lo, hi, level: 1.0 - a - b })
}

fn crossing(z: impl Fn(f64) -> f64, lo: f64, hi: f64, tol: f64) -> f64 {
    zeroin(|d| Ok::<f64, ()>(z(d)), lo, hi, z(lo), z(hi), tol, 1000).map_or(f64::NAN, |r| r.root)
}

/// Two samples: the shift of `x` against `y`.
pub(super) fn two(x: &[f64], y: &[f64], exact: bool, w: Wanted) -> Result<(Interval, f64), R2Err> {
    if exact {
        let mut d: Vec<f64> = x.iter().flat_map(|x| y.iter().map(move |y| x - y)).collect();
        d.sort_by(f64::total_cmp);
        let (r, ranks) = RankSum::two(x, y, 0.0);
        let interval = if r.distinct {
            let law = RankSumLaw::new(&ranks, x.len())?;
            counted(&d, w, |q| law.tails(q).0, |p| law.quantile(p))
        } else {
            searched(&d, w, |shift| {
                let (r, ranks) = RankSum::two(x, y, shift);
                Ok(RankSumLaw::new(&ranks, x.len())?.tails(r.stat))
            })?
        };
        return Ok((interval, median_of(&d)));
    }
    let (least, most) = (|v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min), |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (lo, hi) = (least(x) - most(y), most(x) - least(y));
    let z = |d: f64, correct: bool| RankSum::two(x, y, d).0.z(w.tail, correct);
    let limit = |q: f64| {
        if z(lo, w.correct) - q <= 0.0 { lo } else if z(hi, w.correct) - q >= 0.0 { hi }
        else { crossing(|d| z(d, w.correct) - q, lo, hi, w.tol) }
    };
    Ok((ends(w.tail, w.level, limit), crossing(|d| z(d, false), lo, hi, w.tol)))
}

/// The limits where the statistic is as large, and as small, as the level
/// allows.
fn ends(tail: Tail, level: f64, limit: impl Fn(f64) -> f64) -> Interval {
    let q = qnorm_approx(if tail == Tail::Two { (1.0 + level) / 2.0 } else { level });
    Interval {
        lo: if tail == Tail::Less { f64::NEG_INFINITY } else { limit(q) },
        hi: if tail == Tail::Greater { f64::INFINITY } else { limit(-q) },
        level,
    }
}

/// One sample, or differences of pairs: their centre of symmetry.
pub(super) fn one(x: &[f64], exact: bool, w: Wanted) -> Result<(Interval, f64), R2Err> {
    if exact {
        // the mean of every pair, each value with itself included
        let mut d: Vec<f64> = (0..x.len()).flat_map(|i| (i..x.len()).map(move |j| (i, j))).map(|(i, j)| (x[i] + x[j]) / 2.0).collect();
        d.sort_by(f64::total_cmp);
        let (r, ranks) = RankSum::signed(x, 0.0, false);
        let interval = if r.distinct {
            let law = Counted::signs(&ranks);
            counted(&d, w, |q| law.lower(q), |p| law.quantile(p))
        } else {
            searched(&d, w, |shift| {
                let (r, counted) = RankSum::signed(x, shift, false);
                let law = Counted::signs(&counted);
                Ok((law.lower(r.stat), law.upper(r.stat)))
            })?
        };
        return Ok((interval, median_of(&d)));
    }
    let (lo, hi) = x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
    let z = |d: f64, correct: bool| RankSum::signed(x, d, true).0.z(w.tail, correct);
    let (zlo, zhi) = (z(lo, w.correct), z(hi, w.correct));
    if !zlo.is_finite() || !zhi.is_finite() {
        na::warn("cannot compute confidence interval when all observations are zero or tied");
        return Ok((Interval {
            lo: if w.tail == Tail::Less { f64::NEG_INFINITY } else { f64::NAN },
            hi: if w.tail == Tail::Greater { f64::INFINITY } else { f64::NAN }, level: 0.0 }, (lo + hi) / 2.0));
    }
    // a small sample may not reach the level: give up some of it
    let mut alpha = 1.0 - w.level;
    let reached = |alpha: f64| {
        let q = qnorm_approx(1.0 - if w.tail == Tail::Two { alpha / 2.0 } else { alpha });
        (w.tail == Tail::Less || zlo >= q) && (w.tail == Tail::Greater || zhi <= -q)
    };
    while alpha < 1.0 && !reached(alpha) { alpha *= 2.0; }
    let mut level = w.level;
    if alpha >= 1.0 || 1.0 - w.level < alpha * 0.75 {
        level = 1.0 - alpha.min(1.0);
        na::warn("requested conf.level not achievable");
    }
    let interval = if alpha < 1.0 {
        Interval { level, ..ends(w.tail, 1.0 - alpha, |q| crossing(|d| z(d, w.correct) - q, lo, hi, w.tol)) }
    } else {
        let m = median_of(x);
        Interval { lo: if w.tail == Tail::Less { f64::NEG_INFINITY } else { m }, hi: if w.tail == Tail::Greater { f64::INFINITY } else { m }, level }
    };
    Ok((interval, crossing(|d| z(d, false), lo, hi, w.tol)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bisection gives what trying every shift in turn gives.
    #[test]
    fn the_limits_are_those_of_a_full_scan() {
        let mut seed = 7u64;
        let mut draw = |most: u64| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) % most) as f64 / 2.0 };
        for case in 0..40 {
            let x: Vec<f64> = (0..6 + case % 7).map(|_| draw(12)).collect();
            let y: Vec<f64> = (0..5 + case % 5).map(|_| draw(14)).collect();
            let w = Wanted { tail: Tail::Two, level: 0.9, correct: true, tol: 1e-4 };
            let (got, _) = two(&x, &y, true, w).unwrap();
            if RankSum::two(&x, &y, 0.0).0.distinct { continue; }
            let mut d: Vec<f64> = x.iter().flat_map(|x| y.iter().map(move |y| x - y)).collect();
            d.sort_by(f64::total_cmp);
            let upper = |s: f64| { let (r, ranks) = RankSum::two(&x, &y, s); RankSumLaw::new(&ranks, x.len()).unwrap().tails(r.stat).1 };
            let lo = if upper(d[0] - 1.0) > 0.05 { f64::NEG_INFINITY } else {
                (0..d.len() - 1).find(|&k| upper((d[k] + d[k + 1]) / 2.0) > 0.05 + SLACK).map_or(d[d.len() - 1], |k| d[k])
            };
            assert_eq!(got.lo, lo, "case {case}");
        }
    }
}
