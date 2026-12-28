//! `wilcox.test` as R computes it: the rank sum test of two samples (`W`) and
//! the signed rank test of one sample or of pairs (`V`). With fewer than 50
//! values a side the p-value is exact, counted out from the ranks as they are,
//! ties included (as R since 4.6); otherwise it is the normal approximation
//! with the tie and continuity corrections. `conf.int = TRUE` adds the
//! interval and the estimate of the shift (`shift.rs`).

use super::exact::Counted;
use super::input::{refuse, Input};
use super::options::Tail;
use super::report::{one, HTest};
use super::shift;
use super::spread::p_of;
use crate::dist::phi_upper;
use r2_types::{na, EvalArg, R2Err, RVal};

/// Ranks with ties given their mean rank, and the sizes of the tied groups.
pub(super) fn midranks(v: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&i, &j| v[i].total_cmp(&v[j]));
    let mut ranks = vec![0.0; v.len()];
    let mut ties = Vec::new();
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] { j += 1; }
        let r = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j { ranks[idx[k]] = r; }
        ties.push((j - i + 1) as f64);
        i = j + 1;
    }
    (ranks, ties)
}

/// `exact =` and `correct =`.
#[derive(Clone, Copy)]
pub(super) struct Exactness { pub exact: Option<bool>, pub correct: bool }

/// A rank statistic with its centre, its spread by the normal approximation,
/// and whether every rank is its own.
pub(super) struct RankSum { pub stat: f64, pub centre: f64, pub sd: f64, pub distinct: bool }

impl RankSum {
    /// `W`: the rank sum of `x` among both samples, less its least value.
    pub(super) fn two(x: &[f64], y: &[f64], shift: f64) -> (RankSum, Vec<f64>) {
        let all: Vec<f64> = x.iter().map(|v| v - shift).chain(y.iter().copied()).collect();
        let (ranks, ties) = midranks(&all);
        let (n, m) = (x.len() as f64, y.len() as f64);
        let total = n + m;
        let tied: f64 = ties.iter().map(|t| t * t * t - t).sum::<f64>() / (total * (total - 1.0));
        (RankSum {
            stat: ranks[..x.len()].iter().sum::<f64>() - n * (n + 1.0) / 2.0,
            centre: n * m / 2.0, sd: (n * m / 12.0 * ((total + 1.0) - tied)).sqrt(), distinct: ties.iter().all(|t| *t == 1.0),
        }, ranks)
    }
    /// `V`: the sum of the ranks of |d| where d > 0. The ranks of the zeros
    /// are used up but count for neither side; `drop` leaves zeros out first.
    pub(super) fn signed(d: &[f64], shift: f64, drop: bool) -> (RankSum, Vec<f64>) {
        let d: Vec<f64> = d.iter().map(|v| v - shift).filter(|v| !drop || *v != 0.0).collect();
        let (ranks, ties) = midranks(&d.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let n = d.len() as f64;
        let tied: f64 = ties.iter().map(|t| t * t * t - t).sum::<f64>() / 48.0;
        let stat = ranks.iter().zip(&d).filter(|(_, d)| **d > 0.0).map(|(r, _)| r).sum();
        let distinct = ties.iter().all(|t| *t == 1.0) && d.iter().all(|v| *v != 0.0);
        let counted: Vec<f64> = ranks.iter().zip(&d).filter(|(_, d)| **d != 0.0).map(|(r, _)| *r).collect();
        (RankSum { stat, centre: n * (n + 1.0) / 4.0, sd: (n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tied).sqrt(), distinct }, counted)
    }
    /// The standardised statistic, half a step towards the centre when
    /// corrected.
    pub(super) fn z(&self, tail: Tail, correct: bool) -> f64 {
        let off = self.stat - self.centre;
        let half = match tail { _ if !correct || (tail == Tail::Two && off == 0.0) => 0.0, Tail::Two => off.signum() * 0.5, Tail::Greater => 0.5, Tail::Less => -0.5 };
        (off - half) / self.sd
    }
    fn normal_p(&self, tail: Tail, correct: bool) -> f64 {
        let z = self.z(tail, correct);
        p_of(tail, phi_upper(-z), phi_upper(z))
    }
}

/// The distribution of `W` given the pooled ranks: the subset sums of size `n`.
pub(super) struct RankSumLaw { law: Counted, least: f64 }

impl RankSumLaw {
    pub(super) fn new(ranks: &[f64], n: usize) -> Result<RankSumLaw, R2Err> {
        if (n * n) as f64 * ranks.len() as f64 > 3e8 { return refuse("the samples are too large for the exact test; use exact = FALSE"); }
        Ok(RankSumLaw { law: Counted::subset(ranks, n), least: (n * (n + 1)) as f64 / 2.0 })
    }
    pub(super) fn tails(&self, w: f64) -> (f64, f64) { (self.law.lower(w + self.least), self.law.upper(w + self.least)) }
    pub(super) fn quantile(&self, p: f64) -> f64 { self.law.quantile(p) - self.least }
}

/// A Wilcoxon test: what `wilcox.test` and `pairwise.wilcox.test` report.
pub(super) struct Wilcoxon { pub stat: f64, pub p: f64, pub method: String, pub exact: bool }

impl Wilcoxon {
    pub(super) fn two(x: &[f64], y: &[f64], mu: f64, tail: Tail, how: Exactness) -> Result<Wilcoxon, R2Err> {
        if x.is_empty() { return refuse("not enough (non-missing) 'x' observations"); }
        if y.is_empty() { return refuse("not enough 'y' observations"); }
        let exact = how.exact.unwrap_or(x.len() < 50 && y.len() < 50);
        let (w, ranks) = RankSum::two(x, y, mu);
        let p = if exact {
            let (lower, upper) = RankSumLaw::new(&ranks, x.len())?.tails(w.stat);
            p_of(tail, lower, upper)
        } else { w.normal_p(tail, how.correct) };
        Ok(Wilcoxon { stat: w.stat, p, method: method("rank sum", exact, how.correct), exact })
    }
    pub(super) fn signed(d: &[f64], mu: f64, tail: Tail, how: Exactness) -> Result<Wilcoxon, R2Err> {
        if d.is_empty() { return refuse("not enough (non-missing) 'x' observations"); }
        let exact = how.exact.unwrap_or(d.len() < 50);
        if exact && d.len() > 1000 { return refuse("the sample is too large for the exact test; use exact = FALSE"); }
        let (v, counted) = RankSum::signed(d, mu, !exact);
        let p = if exact {
            let law = Counted::signs(&counted);
            p_of(tail, law.lower(v.stat), law.upper(v.stat))
        } else { v.normal_p(tail, how.correct) };
        Ok(Wilcoxon { stat: v.stat, p, method: method("signed rank", exact, how.correct), exact })
    }
}

fn method(kind: &str, exact: bool, correct: bool) -> String {
    match (exact, correct) {
        (true, _) => format!("Wilcoxon {kind} exact test"),
        (_, true) => format!("Wilcoxon {kind} test with continuity correction"),
        _ => format!("Wilcoxon {kind} test"),
    }
}

const ORDER: [&str; 9] = ["statistic", "parameter", "p.value", "null.value", "alternative", "method", "data.name", "conf.int", "estimate"];

/// `wilcox.test(x, y, alternative, mu = 0, paired = FALSE, exact, correct =
/// TRUE, conf.int = FALSE, conf.level = 0.95, tol.root = 1e-4)`.
pub fn bi_wilcox_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("wilcox.test", a, &["x", "y", "alternative", "mu", "paired", "exact", "correct", "conf.int", "conf.level", "tol.root", "..."])?;
    let (tail, level) = (q.tail()?, q.conf()?);
    let mu = q.number("mu")?.unwrap_or(0.0);
    if !mu.is_finite() { return refuse("'mu' must be a single number"); }
    if matches!(q.value("correct"), Some(RVal::Numeric(..) | RVal::Integer(..))) && q.flag("correct", false) {
        return refuse("wilcox.test: the Edgeworth corrections (correct = 1, 2, 3) are not available yet; use TRUE or FALSE");
    }
    let how = Exactness { exact: q.flag_if("exact"), correct: q.flag("correct", true) };
    let wanted = q.flag("conf.int", false).then_some(shift::Wanted { tail, level, correct: how.correct, tol: q.number("tol.root")?.unwrap_or(1e-4) });
    let paired = q.flag("paired", false);
    let second = q.formula_group().is_some() || q.value("y").is_some();
    if paired && !second { return refuse("'y' is missing for paired test"); }

    let (t, found, letter, data) = if second && !paired {
        let (x, y) = q.two_samples()?;
        let t = Wilcoxon::two(&x, &y, mu, tail, how)?;
        let found = wanted.map(|w| shift::two(&x, &y, t.exact, w)).transpose()?;
        (t, found, "W", q.pair_name("x", "y"))
    } else {
        let d = if q.formula_group().is_some() {
            let (x, y) = q.two_samples()?;
            if x.len() != y.len() { return refuse("'x' and 'y' must have the same length"); }
            x.iter().zip(&y).map(|(x, y)| x - y).collect()
        } else if paired {
            let (x, y) = (q.reals("x")?, q.reals("y")?);
            if x.len() != y.len() { return refuse("'x' and 'y' must have the same length"); }
            let (x, y) = na::complete_pairs(&x, &y);
            x.iter().zip(&y).map(|(x, y)| x - y).collect()
        } else { na::present(&q.reals("x")?) };
        let t = Wilcoxon::signed(&d, mu, tail, how)?;
        let found = wanted.map(|w| shift::one(&d, t.exact, w)).transpose()?;
        (t, found, "V", if paired { q.pair_name("x", "y") } else { q.data_name(|| q.text("x")) })
    };
    let null = if second { "location shift" } else { "location" };
    let mut r = HTest {
        statistic: one(letter, t.stat), p: t.p, null: one(null, mu), alternative: Some(tail.name().into()),
        method: t.method, data, order: &ORDER, ..Default::default()
    };
    if let Some((interval, estimate)) = found {
        r.interval = Some(interval);
        r.estimate = one(if letter == "W" { "difference in location" } else { "(pseudo)median" }, estimate);
    }
    Ok(r.finish())
}
