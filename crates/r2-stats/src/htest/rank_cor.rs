//! `cor.test(method = "spearman")` and `"kendall"`, as R computes them: the
//! statistic's own distribution without ties, its approximation with them.

use super::options::Tail;
use super::wilcox::midranks;
use super::*;
use crate::dist::phi_upper;
use r2_kernel::smath;
use r2_types::{R2Err, RVal, TypeInstance};
use std::collections::HashMap;

/// P(T <= q) for the number of concordant pairs among n: the permutations of
/// n by their number of inversions.
fn pkendall(q: f64, n: usize) -> f64 {
    let max = n * (n - 1) / 2;
    if q < 0.0 { return 0.0; }
    if q >= max as f64 { return 1.0; }
    let mut share = vec![0.0f64; max + 1];
    share[0] = 1.0;
    for i in 2..=n {
        let before = share.clone();
        for (k, s) in share.iter_mut().enumerate() { *s = before[k.saturating_sub(i - 1)..=k].iter().sum::<f64>() / i as f64; }
    }
    share[..=q as usize].iter().sum()
}

/// How many orders of 0..n have a sum of squared rank differences >= `s`,
/// and how many orders there are.
fn orders_at_least(n: usize, s: f64) -> (f64, f64) {
    fn place(i: usize, used: u32, sum: f64, n: usize, s: f64, hits: &mut f64) {
        if i == n { if sum >= s { *hits += 1.0; } return; }
        for j in (0..n).filter(|j| used & (1 << j) == 0) {
            let d = i as f64 - j as f64;
            place(i + 1, used | 1 << j, sum + d * d, n, s, hits);
        }
    }
    let mut hits = 0.0;
    place(0, 0, 0.0, n, s, &mut hits);
    (hits, (1..=n).map(|k| k as f64).product())
}

/// Spearman's S: P(S < s) or P(S >= s). Counted out to n = 9, then the
/// Edgeworth series of algorithm AS 89, as in R.
fn prho(s: f64, n: usize, lower: bool) -> f64 {
    let nf = n as f64;
    let at_zero = if lower { 0.0 } else { 1.0 };
    if s <= 0.0 { return at_zero; }
    if s > nf * (nf * nf - 1.0) / 3.0 { return 1.0 - at_zero; }
    if n <= 9 {
        let (hits, all) = orders_at_least(n, s);
        return if lower { (all - hits) / all } else { hits / all };
    }
    let b = 1.0 / nf;
    let x = (6.0 * (s - 1.0) * b / (nf * nf - 1.0) - 1.0) * (nf - 1.0).sqrt();
    let y = x * x;
    let u = x * b * (0.2274 + b * (0.2531 + 0.1745 * b)
        + y * (-0.0758 + b * (0.1033 + 0.3932 * b)
            - y * b * (0.0879 + 0.0151 * b - y * (0.0072 - 0.0831 * b + y * b * (0.0131 - 4.6e-4 * y)))));
    let u = u / smath::exp(y / 2.0);
    (if lower { phi_upper(-x) - u } else { phi_upper(x) + u }).clamp(0.0, 1.0)
}

/// Statistic name, statistic, p-value, estimate name, estimate, method.
type Parts = (&'static str, f64, f64, &'static str, f64, &'static str);

fn spearman(x: &[f64], y: &[f64], tail: Tail, exact: Option<bool>, correct: bool) -> Parts {
    let ((rx, tx), (ry, ty)) = (midranks(x), midranks(y));
    let r = crate::moments::centred2_dense(&rx, &ry).cor();
    let method = "Spearman's rank correlation rho";
    if r.is_nan() { let r = r2_types::na::NA_CELL; return ("S", r, r, "rho", r, method); }
    let (n, nf) = (x.len(), x.len() as f64);
    let ties = tx.iter().chain(&ty).any(|&t| t > 1.0);
    let mut exact = exact.unwrap_or(true);
    if ties && exact { exact = false; r2_types::na::warn("cannot compute exact p-value with ties"); }
    let p_of = |q: f64, lower: bool| {
        if n <= 1290 && exact { return prho((q + if lower { 2.0 } else { 0.0 }).round(), n, lower); }
        let r = 1.0 - q / (nf * (nf * nf - 1.0) / 6.0 + if correct { 1.0 } else { 0.0 });
        let t = r / ((1.0 - r * r) / (nf - 2.0)).sqrt();
        t_cdf(if lower { -t } else { t }, nf - 2.0)
    };
    let half = (nf * nf * nf - nf) / 6.0;
    let q = half * (1.0 - r);
    let p = match tail {
        Tail::Two => (2.0 * p_of(q, q <= half)).min(1.0),
        Tail::Greater => p_of(q, true),
        Tail::Less => p_of(q, false),
    };
    ("S", q, p, "rho", r, method)
}

fn kendall(x: &[f64], y: &[f64], tail: Tail, exact: Option<bool>, correct: bool) -> Parts {
    let (tx, ty) = (midranks(x).1, midranks(y).1);
    let r = crate::summary::kendall_tau_b(x, y);
    let method = "Kendall's rank correlation tau";
    if r.is_nan() { let r = r2_types::na::NA_CELL; return ("T", r, r, "tau", r, method); }
    let (n, nf) = (x.len(), x.len() as f64);
    let ties = tx.iter().chain(&ty).any(|&t| t > 1.0);
    let exact = exact.unwrap_or(n < 50);
    if exact && !ties {
        let q = ((r + 1.0) * nf * (nf - 1.0) / 4.0).round();
        let p = match tail {
            Tail::Two if q > nf * (nf - 1.0) / 4.0 => (2.0 * (1.0 - pkendall(q - 1.0, n))).min(1.0),
            Tail::Two => (2.0 * pkendall(q, n)).min(1.0),
            Tail::Greater => 1.0 - pkendall(q - 1.0, n),
            Tail::Less => pkendall(q, n),
        };
        return ("T", q, p, "tau", r, method);
    }
    if exact { r2_types::na::warn("cannot compute exact p-value with ties"); }
    let over = |t: &[f64], f: fn(f64) -> f64| t.iter().map(|&t| f(t)).sum::<f64>();
    let (two, three, five) = (|t: f64| t * (t - 1.0), |t: f64| t * (t - 1.0) * (t - 2.0), |t: f64| t * (t - 1.0) * (2.0 * t + 5.0));
    let t0 = nf * (nf - 1.0) / 2.0;
    let mut s = r * ((t0 - over(&tx, two) / 2.0) * (t0 - over(&ty, two) / 2.0)).sqrt();
    let var = (nf * (nf - 1.0) * (2.0 * nf + 5.0) - over(&tx, five) - over(&ty, five)) / 18.0
        + over(&tx, two) * over(&ty, two) / (2.0 * nf * (nf - 1.0))
        + over(&tx, three) * over(&ty, three) / (9.0 * nf * (nf - 1.0) * (nf - 2.0));
    if correct && s != 0.0 { s = s.signum() * (s.abs() - 1.0); }
    let z = s / var.sqrt();
    let p = match tail { Tail::Two => (2.0 * phi_upper(z.abs())).min(1.0), Tail::Greater => phi_upper(z), Tail::Less => phi_upper(-z) };
    ("z", z, p, "tau", r, method)
}

/// The test on complete pairs.
pub(super) fn rank_cor_test(x: &[f64], y: &[f64], is_kendall: bool, tail: Tail, exact: Option<bool>, correct: bool) -> Result<RVal, R2Err> {
    if x.len() < 2 { return Err(runtime_err("not enough finite observations".into())); }
    let (stat_name, stat, p, est_name, est, method) =
        if is_kendall { kendall(x, y, tail, exact, correct) } else { spearman(x, y, tail, exact, correct) };
    let known = |v: f64, n: &str| RVal::Numeric(vec![r2_types::na::from_cell(v)].into(),
        Attrs { names: Some(vec![Arc::from(n)]), ..Default::default() });
    soutln!("\n  {}\n", method);
    soutln!("{} = {}, p-value = {}", stat_name, fmt_n(stat), fmt_pval(p));
    soutln!("alternative hypothesis: true {} is {} 0", est_name, tail.words());
    soutln!("sample estimates:\n{:>9}\n{:>9}", est_name, fmt_n(est));
    let mut fields = HashMap::new();
    fields.insert(Arc::from("statistic"), known(stat, stat_name));
    fields.insert(Arc::from("parameter"), RVal::Null);
    fields.insert(Arc::from("p.value"), RVal::Numeric(vec![r2_types::na::from_cell(p)].into(), Attrs::default()));
    fields.insert(Arc::from("estimate"), known(est, est_name));
    fields.insert(Arc::from("null.value"), named(&[0.0], &[est_name]));
    fields.insert(Arc::from("alternative"), rstr(tail.name()));
    fields.insert(Arc::from("method"), rstr(method));
    fields.insert(Arc::from("data.name"), rstr("x and y"));
    let order = ["statistic", "parameter", "p.value", "estimate", "null.value", "alternative", "method", "data.name"];
    fields.insert(Arc::from(".order"), RVal::Character(order.iter().map(|s| Some(Arc::from(*s))).collect(), Attrs::default()));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("htest"), fields }))
}
