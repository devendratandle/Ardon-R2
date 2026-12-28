//! Tests on counts: `binom.test`, `poisson.test`, `prop.test`,
//! `prop.trend.test`, `mcnemar.test`.

use super::input::{refuse, Input};
use super::k_samples::chi_squared;
use super::options::Tail;
use super::report::{one, HTest, Interval};
use super::tables::check_counts;
use super::*;
use crate::classics::{binom_tails, pois_tails};
use crate::dist::{phi_upper, qnorm_approx};
use crate::families::ln_db;
use r2_kernel::smath;
use r2_types::{na, EvalArg, Factor, R2Err, RVal};

/// Whole counts, within R's tolerance for one.
fn whole_counts(q: &Input, name: &str) -> Result<Vec<f64>, R2Err> {
    let v: Vec<f64> = q.reals(name)?.into_iter().map(na::to_cell).collect();
    if v.iter().any(|x| !x.is_finite() || *x < 0.0 || (x - x.round()).abs() > 1e-7) {
        return refuse(format!("'{name}' must be finite, nonnegative, and integer"));
    }
    Ok(v.into_iter().map(f64::round).collect())
}

/// The p-value of an exact count test: `density` and both `tails` of the
/// count, `mean` its expectation, `most` its largest value if it has one.
/// Two-sided, it adds the values of the other side no likelier than `x`.
fn exact_count(tail: Tail, x: f64, mean: f64, most: Option<f64>, density: &dyn Fn(f64) -> f64, tails: &dyn Fn(f64) -> (f64, f64)) -> f64 {
    let lower = |k: f64| smath::exp(tails(k).0);
    let upper = |k: f64| smath::exp(tails(k).1);     // P(X > k)
    match tail {
        Tail::Less => lower(x),
        Tail::Greater => upper(x - 1.0),
        Tail::Two if x == mean => 1.0,
        Tail::Two => {
            let limit = density(x) * (1.0 + 1e-7);
            // the first value of the other side that is no likelier than x;
            // the density only falls from the mean outwards, so bisect
            let p = if x < mean {
                let (mut near, mut far) = (mean.ceil() - 1.0, mean.ceil().max(1.0));
                while density(far) > limit && most.is_none_or(|m| far <= m) { near = far; far *= 2.0; }
                while far - near > 1.0 { let mid = ((near + far) / 2.0).floor(); if density(mid) > limit { near = mid } else { far = mid } }
                lower(x) + upper(far - 1.0)
            } else {
                let (mut near, mut far) = (mean.floor() + 1.0, -1.0);
                while near - far > 1.0 { let mid = ((near + far) / 2.0).floor(); if density(mid) > limit { near = mid } else { far = mid } }
                lower(far) + upper(x - 1.0)
            };
            p.min(1.0)
        }
    }
}

struct Binomial { p: f64, lo: f64, hi: f64 }

/// The exact binomial test and Clopper and Pearson's interval.
fn binomial(x: f64, n: f64, p0: f64, tail: Tail, level: f64) -> Binomial {
    let density = |k: f64| if k < 0.0 || k > n { 0.0 } else { smath::exp(ln_db(k, n - k, p0, 1.0 - p0)) };
    let p = match (tail, p0) {
        (Tail::Two, 0.0) => f64::from(u8::from(x == 0.0)),
        (Tail::Two, 1.0) => f64::from(u8::from(x == n)),
        _ => exact_count(tail, x, n * p0, Some(n), &density, &|k| binom_tails(k, n, p0)),
    };
    let quantile = |alpha: f64, a: f64, b: f64, lower: bool| crate::betagamma::qbeta_log(smath::ln(alpha), a, b, lower);
    let low = |alpha: f64| if x == 0.0 { 0.0 } else { quantile(alpha, x, n - x + 1.0, true) };
    let high = |alpha: f64| if x == n { 1.0 } else { quantile(alpha, x + 1.0, n - x, false) };
    let alpha = 1.0 - level;
    let (lo, hi) = match tail {
        Tail::Two => (low(alpha / 2.0), high(alpha / 2.0)),
        Tail::Less => (0.0, high(alpha)),
        Tail::Greater => (low(alpha), 1.0),
    };
    Binomial { p, lo, hi }
}

/// `binom.test(x, n, p = 0.5)`: the exact test of a proportion.
pub fn bi_binom_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("binom.test", a, &["x", "n", "p", "alternative", "conf.level"])?;
    let x = whole_counts(&q, "x")?;
    let (x, n, data) = match x[..] {
        [yes, no] => (yes, yes + no, q.text("x")),
        [x] => {
            let n = q.number("n")?.unwrap_or(r2_types::na::NA_CELL);
            if !n.is_finite() || n < 1.0 || (n - n.round()).abs() > 1e-7 || x > n.round() { return refuse("'n' must be a positive integer >= 'x'"); }
            (x, n.round(), q.pair_name("x", "n"))
        }
        _ => return refuse("incorrect length of 'x'"),
    };
    let p0 = q.number("p")?.unwrap_or(0.5);
    if !(0.0..=1.0).contains(&p0) { return refuse("'p' must be a single number between 0 and 1"); }
    let (tail, level) = (q.tail()?, q.conf()?);
    let r = binomial(x, n, p0, tail, level);
    Ok(HTest {
        statistic: one("number of successes", x), parameter: one("number of trials", n), p: r.p,
        interval: Some(Interval { lo: r.lo, hi: r.hi, level }), estimate: one("probability of success", x / n),
        null: one("probability of success", p0), alternative: Some(tail.name().into()),
        method: "Exact binomial test".into(), data, ..Default::default()
    }.finish())
}

/// `poisson.test(x, T = 1, r = 1)`: an exact test of a rate, or of the ratio
/// of two.
pub fn bi_poisson_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("poisson.test", a, &["x", "T", "r", "alternative", "conf.level"])?;
    let x = whole_counts(&q, "x")?;
    let mut time: Vec<f64> = if q.value("T").is_some() { q.reals("T")?.into_iter().map(na::to_cell).collect() } else { vec![1.0] };
    if time.len() == 1 { time = vec![time[0]; x.len()]; }
    if time.len() != x.len() { return refuse("'x' and 'T' have incompatible length"); }
    if time.iter().any(|t| t.is_nan() || *t < 0.0) { return refuse("'T' must be nonnegative"); }
    let r = q.number("r")?.unwrap_or(1.0);
    if r.is_nan() || r < 0.0 { return refuse("'r' must be a single positive number"); }
    let (tail, level) = (q.tail()?, q.conf()?);
    let base = if q.value("T").is_some() { q.text("T") } else { "1".into() };
    let data = format!("{} time base: {base}", q.text("x"));
    let common = HTest { alternative: Some(tail.name().into()), data, ..Default::default() };
    match x[..] {
        [x1, x2] => {
            let share = r * time[0] / (r * time[0] + time[1]);
            let b = binomial(x1, x1 + x2, share, tail, level);
            let ratio = |p: f64| p / (1.0 - p) * time[1] / time[0];
            Ok(HTest {
                statistic: one("count1", x1),
                parameter: one("expected count1", (x1 + x2) * share), p: b.p,
                interval: Some(Interval { lo: ratio(b.lo), hi: ratio(b.hi), level }),
                estimate: one("rate ratio", (x1 / time[0]) / (x2 / time[1])), null: one("rate ratio", r),
                method: "Comparison of Poisson rates".into(), ..common
            }.finish())
        }
        [x] => {
            let (t, mean) = (time[0], r * time[0]);
            let density = |k: f64| if k < 0.0 { 0.0 } else { smath::exp(ln_dpois_raw(k, mean)) };
            let p = if mean == 0.0 && tail == Tail::Two { f64::from(u8::from(x == 0.0)) }
                else { exact_count(tail, x, mean, None, &density, &|k| pois_tails(k, mean)) };
            // the gamma quantile is half a chi-squared one
            let low = |alpha: f64| if x == 0.0 { 0.0 } else { chi_sq_quantile(smath::ln(alpha), 2.0 * x, true) / 2.0 / t };
            let high = |alpha: f64| chi_sq_quantile(smath::ln(alpha), 2.0 * (x + 1.0), false) / 2.0 / t;
            let alpha = 1.0 - level;
            let (lo, hi) = match tail {
                Tail::Two => (low(alpha / 2.0), high(alpha / 2.0)),
                Tail::Less => (0.0, high(alpha)),
                Tail::Greater => (low(alpha), f64::INFINITY),
            };
            Ok(HTest {
                statistic: one("number of events", x), parameter: one("time base", t), p,
                interval: Some(Interval { lo, hi, level }), estimate: one("event rate", x / t), null: one("event rate", r),
                method: "Exact Poisson test".into(), ..common
            }.finish())
        }
        [] => refuse("not enough data"),
        _ => refuse("the case k > 2 is unimplemented"),
    }
}

/// Successes and trials: `x` with `n`, or a matrix of successes and failures.
/// Pairs with a missing value are left out; `kept` are the others' places.
pub(super) struct Trials { pub x: Vec<f64>, pub n: Vec<f64>, pub kept: Vec<usize>, pub given: usize, pub data: String }

pub(super) fn trials(q: &Input) -> Result<Trials, R2Err> {
    let two_columns = |cells: &[f64], rows: usize| (cells[..rows].to_vec(), (0..rows).map(|r| cells[r] + cells[rows + r]).collect::<Vec<_>>());
    let (x, n, data) = match q.value("x") {
        Some(RVal::Matrix(m)) => {
            if m.ncol != 2 { return refuse("'x' must have 2 columns"); }
            let (x, n) = two_columns(&m.data, m.nrow);
            (x, n, q.text("x"))
        }
        Some(v) if super::tables::two_way_counts(v).is_some() => {
            let (cells, rows, cols) = super::tables::two_way_counts(v).unwrap_or_default();
            if cols != 2 { return refuse("'x' must have 2 columns"); }
            let (x, n) = two_columns(&cells, rows);
            (x, n, q.text("x"))
        }
        // a one-way table of the two outcomes
        Some(RVal::Numeric(_, at) | RVal::Integer(_, at)) if at.dim.as_deref() == Some(&[2]) && q.value("n").is_none() => {
            let v: Vec<f64> = q.reals("x")?.into_iter().map(na::to_cell).collect();
            (vec![v[0]], vec![v[0] + v[1]], q.text("x"))
        }
        _ => {
            let (x, n) = (q.reals("x")?, q.reals("n")?);
            if x.len() != n.len() { return refuse("'x' and 'n' must have the same length"); }
            let cells = |v: Vec<r2_types::Real>| v.into_iter().map(na::to_cell).collect::<Vec<_>>();
            (cells(x), cells(n), format!("{} out of {}", q.text("x"), q.text("n")))
        }
    };
    let given = x.len();
    let kept: Vec<usize> = (0..given).filter(|&i| !x[i].is_nan() && !n[i].is_nan()).collect();
    let (x, n): (Vec<f64>, Vec<f64>) = kept.iter().map(|&i| (x[i], n[i])).unzip();
    if x.is_empty() { return refuse("not enough data"); }
    if n.iter().any(|n| *n <= 0.0) { return refuse("elements of 'n' must be positive"); }
    if x.iter().any(|x| *x < 0.0) { return refuse("elements of 'x' must be nonnegative"); }
    if x.iter().zip(&n).any(|(x, n)| x > n) { return refuse("elements of 'x' must not be greater than those of 'n'"); }
    Ok(Trials { x, n, kept, given, data })
}

/// `prop.test(x, n, p = NULL)`: equal or given proportions, by chi-squared.
pub fn bi_prop_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("prop.test", a, &["x", "n", "p", "alternative", "conf.level", "correct"])?;
    let t = trials(&q)?;
    let k = t.x.len();
    let given: Option<Vec<f64>> = match q.value("p") {
        Some(_) => Some(q.reals("p")?.into_iter().map(na::to_cell).collect()),
        None => (k == 1).then(|| vec![0.5]),
    };
    let mut data = t.data.clone();
    if given.is_some() {
        let written = if q.value("p").is_some() { q.text("p") } else { "0.5".into() };
        data += &format!(", null {} {written}", if k == 1 { "probability" } else { "probabilities" });
    }
    let given = match given {
        Some(p) if p.len() != t.given => return refuse("'p' must have the same length as 'x' and 'n'"),
        Some(p) => Some(t.kept.iter().map(|&i| p[i]).collect::<Vec<_>>()),
        None => None,
    };
    if given.iter().flatten().any(|p| !(*p > 0.0 && *p < 1.0)) { return refuse("elements of 'p' must be in (0,1)"); }
    let mut tail = q.tail()?;
    if k > 2 || (k == 2 && given.is_some()) { tail = Tail::Two; }
    let level = q.conf()?;
    prop_test(&t, given, tail, level, q.flag("correct", true), data).map(HTest::finish)
}

pub(super) fn prop_test(t: &Trials, given: Option<Vec<f64>>, tail: Tail, level: f64, correct: bool, data: String) -> Result<HTest, R2Err> {
    let (x, n, k) = (&t.x, &t.n, t.x.len());
    let share: Vec<f64> = x.iter().zip(n).map(|(x, n)| x / n).collect();
    let mut yates: f64 = if correct && k <= 2 { 0.5 } else { 0.0 };
    let z = qnorm_approx(if tail == Tail::Two { (1.0 + level) / 2.0 } else { level });
    let mut limits = None;
    if let (1, Some(p)) = (k, &given) {
        yates = yates.min((x[0] - n[0] * p[0]).abs());
        // Wilson's score interval
        let half = z * z / (2.0 * n[0]);
        let edge = |c: f64, sign: f64| (c + half + sign * z * (c * (1.0 - c) / n[0] + half / (2.0 * n[0])).sqrt()) / (1.0 + 2.0 * half);
        let (up, down) = (share[0] + yates / n[0], share[0] - yates / n[0]);
        limits = Some((if down <= 0.0 { 0.0 } else { edge(down, -1.0).max(0.0) }, if up >= 1.0 { 1.0 } else { edge(up, 1.0).min(1.0) }, 0.0));
    } else if let (2, None) = (k, &given) {
        let apart = share[0] - share[1];
        let inverse = 1.0 / n[0] + 1.0 / n[1];
        yates = yates.min(apart.abs() / inverse);
        let width = z * share.iter().zip(n).map(|(p, n)| p * (1.0 - p) / n).sum::<f64>().sqrt() + yates * inverse;
        limits = Some(((apart - width).max(-1.0), (apart + width).min(1.0), -1.0));
    }
    let interval = limits.map(|(lo, hi, least)| match tail {
        Tail::Two => Interval { lo, hi, level }, Tail::Greater => Interval { lo, hi: 1.0, level }, Tail::Less => Interval { lo: least, hi, level },
    });
    let method = format!("{} {} continuity correction",
        if k == 1 { "1-sample proportions test".to_string() }
        else { format!("{k}-sample test for {} proportions", if given.is_none() { "equality of" } else { "given" }) },
        if yates > 0.0 { "with" } else { "without" });
    let (p, df) = match &given {
        Some(p) => (p.clone(), k as f64),
        None => (vec![x.iter().sum::<f64>() / n.iter().sum::<f64>(); k], k as f64 - 1.0),
    };
    if n.iter().zip(&p).any(|(n, p)| n * p < 5.0 || n * (1.0 - p) < 5.0) { na::warn("Chi-squared approximation may be incorrect"); }
    let stat: f64 = x.iter().zip(n).zip(&p).map(|((x, n), p)| {
        let off = ((x - n * p).abs() - yates).powi(2);
        off / (n * p) + off / (n * (1.0 - p))
    }).sum();
    let toward = if k == 1 { share[0] - p[0] } else { share[0] - share.get(1).unwrap_or(&0.0) };
    let z = if toward == 0.0 { 0.0 } else { toward.signum() * stat.sqrt() };
    let names: Vec<String> = if k == 1 { vec!["p".into()] } else { t.kept.iter().map(|i| format!("prop {}", i + 1)).collect() };
    let label = |v: &[f64]| names.iter().cloned().zip(v.iter().copied()).collect::<Vec<_>>();
    Ok(HTest {
        p: match tail { Tail::Two => chi_sq_sf(stat, df), Tail::Less => phi_upper(-z), Tail::Greater => phi_upper(z) },
        interval, estimate: label(&share), null: given.as_deref().map(label).unwrap_or_default(),
        alternative: Some(tail.name().into()), method, data, ..chi_squared("X-squared", stat, df)
    })
}

/// `prop.trend.test(x, n, score)`: a linear trend in proportions.
pub fn bi_prop_trend_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("prop.trend.test", a, &["x", "n", "score"])?;
    let t = trials(&q)?;
    let score: Vec<f64> = match q.value("score") {
        Some(_) => q.reals("score")?.into_iter().map(na::to_cell).collect(),
        None => (1..=t.given).map(|i| i as f64).collect(),
    };
    if score.len() != t.given { return refuse("'score' must have the same length as 'x' and 'n'"); }
    let written: Vec<String> = score.iter().map(|s| r2_types::num_label(*s)).collect();
    let score: Vec<f64> = t.kept.iter().map(|&i| score[i]).collect();
    let total: f64 = t.n.iter().sum();
    let p = t.x.iter().sum::<f64>() / total;
    let centre = score.iter().zip(&t.n).map(|(s, n)| s * n).sum::<f64>() / total;
    let slope: f64 = score.iter().zip(&t.x).zip(&t.n).map(|((s, x), n)| (s - centre) * (x - n * p)).sum();
    let spread: f64 = score.iter().zip(&t.n).map(|(s, n)| n * (s - centre).powi(2)).sum();
    let r = chi_squared("X-squared", slope * slope / (spread * p * (1.0 - p)), 1.0);
    Ok(HTest { method: "Chi-squared Test for Trend in Proportions".into(),
        data: format!("{} ,\n using scores: {}", t.data, written.join(" ")), ..r }.finish())
}

/// `mcnemar.test(x, y)`: symmetry of a square table of paired answers.
pub fn bi_mcnemar_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("mcnemar.test", a, &["x", "y", "correct"])?;
    let Some(x) = q.value("x") else { return refuse("argument \"x\" is missing, with no default") };
    let (cells, r, data) = match (super::tables::two_way_counts(x), q.value("y")) {
        (Some((cells, nr, nc)), _) => {
            if nr != nc { return refuse("'x' must be square with at least two rows and columns"); }
            (cells, nr, q.text("x"))
        }
        (None, Some(y)) => {
            let (Some(f), Some(g)) = (Factor::from_values(x), Factor::from_values(y)) else { return refuse("'x' and 'y' must be vectors or factors") };
            if f.codes.len() != g.codes.len() { return refuse("'x' and 'y' must have the same length"); }
            let r = f.levels.len();
            if r < 2 || g.levels.len() != r { return refuse("'x' and 'y' must have the same number of levels (minimum 2)"); }
            let mut cells = vec![0.0; r * r];
            for pair in f.codes.iter().zip(&g.codes) { if let (Some(i), Some(j)) = pair { cells[*j as usize * r + *i as usize] += 1.0; } }
            (cells, r, q.pair_name("x", "y"))
        }
        _ => return refuse("if 'x' is not a matrix, 'y' must be given"),
    };
    check_counts(&cells)?;
    let pairs: Vec<(f64, f64)> = (0..r).flat_map(|i| (i + 1..r).map(move |j| (i, j))).map(|(i, j)| (cells[j * r + i], cells[i * r + j])).collect();
    let correct = q.flag("correct", true) && r == 2 && pairs.iter().any(|(u, l)| u != l);
    let stat: f64 = pairs.iter().map(|(u, l)| ((u - l).abs() - if correct { 1.0 } else { 0.0 }).powi(2) / (u + l)).sum();
    let t = chi_squared("McNemar's chi-squared", stat, (r * (r - 1)) as f64 / 2.0);
    let method = format!("McNemar's Chi-squared test{}", if correct { " with continuity correction" } else { "" });
    Ok(HTest { method, data, ..t }.finish())
}
