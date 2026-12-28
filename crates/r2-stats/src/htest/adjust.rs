//! `p.adjust`, and the tests of every pair of groups that report adjusted
//! p-values: `pairwise.t.test`, `pairwise.wilcox.test`, `pairwise.prop.test`.

use super::counts::{prop_test, trials, Trials};
use super::input::{refuse, Input};
use super::options::Tail;
use super::report::{format_pvals, object};
use super::wilcox::{Exactness, Wilcoxon};
use super::*;
use crate::moments::centred1_dense;
use r2_types::{na, Attrs, EvalArg, Factor, Matrix, R2Err, RVal, Real};

const METHODS: [&str; 8] = ["holm", "hochberg", "hommel", "bonferroni", "BH", "BY", "fdr", "none"];

/// The p-values adjusted for `n` comparisons by one of `METHODS`; a missing
/// one stays missing.
pub(super) fn adjust(p: &[f64], method: &str, n: f64) -> Vec<f64> {
    let place: Vec<usize> = (0..p.len()).filter(|&i| !p[i].is_nan()).collect();
    let mut out = p.to_vec();
    if n <= 1.0 { return out; }
    let mut order = place.clone();
    order.sort_by(|&i, &j| p[i].total_cmp(&p[j]));
    let lp = order.len();
    // from the smallest up, never falling; or from the largest down, never rising
    let mut up = |factor: &dyn Fn(f64) -> f64| {
        let mut m = 0.0f64;
        for (k, &i) in order.iter().enumerate() { m = m.max(factor((k + 1) as f64) * p[i]); out[i] = m.min(1.0); }
    };
    match method {
        "none" => {}
        "bonferroni" => for i in place { out[i] = (n * p[i]).min(1.0); },
        "holm" => up(&|k| n + 1.0 - k),
        "hommel" if n > 2.0 => {
            // p-values that were not given count as 1
            let sorted: Vec<f64> = order.iter().map(|&i| p[i]).chain(std::iter::repeat_n(1.0, n as usize - lp)).collect();
            let n = sorted.len();
            let start = sorted.iter().enumerate().map(|(i, p)| n as f64 * p / (i + 1) as f64).fold(f64::INFINITY, f64::min);
            let mut best = vec![start; n];
            let mut q = vec![start; n];
            for j in (2..n).rev() {
                let split = n - j + 1;
                let jf = j as f64;
                let q1 = (split..n).map(|i| jf * sorted[i] / (i - split + 2) as f64).fold(f64::INFINITY, f64::min);
                for i in 0..split { q[i] = (jf * sorted[i]).min(q1); }
                let last = q[split - 1];
                for v in &mut q[split..] { *v = last; }
                for (b, v) in best.iter_mut().zip(&q) { *b = b.max(*v); }
            }
            for (k, &i) in order.iter().enumerate() { out[i] = best[k].max(sorted[k]); }
        }
        _ => {
            let each = if method == "BY" { (1..=n as usize).map(|i| 1.0 / i as f64).sum() } else { 1.0 };
            let factor = |k: f64| if matches!(method, "hochberg" | "hommel") { n + 1.0 - k } else { each * n / k };
            let mut m = 1.0f64;
            for (k, &i) in order.iter().enumerate().rev() { m = m.min(factor((k + 1) as f64) * p[i]); out[i] = m; }
        }
    }
    out
}

/// `p.adjust(p, method = "holm", n = length(p))`.
pub fn bi_p_adjust(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("p.adjust", a, &["p", "method", "n"])?;
    let method = q.choice("method", &METHODS)?;
    let p: Vec<f64> = q.reals("p")?.into_iter().map(na::to_cell).collect();
    let known = p.iter().filter(|p| !p.is_nan()).count() as f64;
    // as R: `n` is every value, missing ones included, only when said so
    let n = match q.number("n")? { Some(n) if n < known => return refuse("n >= lp is not TRUE"), Some(n) => n, None => known };
    let names = match q.value("p") { Some(RVal::Numeric(_, at) | RVal::Integer(_, at)) => at.names.clone(), _ => None };
    Ok(RVal::Numeric(na::from_cells(&adjust(&p, method, n)).into(), Attrs { names, ..Default::default() }))
}

/// The table of a pairwise test: `test(i, j)` for each pair of groups i > j,
/// adjusted, and printed as R's `pairwise.htest`.
fn pairwise(levels: &[String], adjustment: &str, method: impl FnOnce() -> String, data: String, mut test: impl FnMut(usize, usize) -> Result<f64, R2Err>) -> Result<RVal, R2Err> {
    let k = levels.len();
    if k < 2 { return refuse("too few groups"); }
    let mut cells = vec![na::NA_CELL; (k - 1) * (k - 1)];
    let below: Vec<(usize, usize)> = (0..k - 1).flat_map(|c| (c..k - 1).map(move |r| (r, c))).collect();
    let p = below.iter().map(|&(r, c)| test(r + 1, c)).collect::<Result<Vec<_>, _>>()?;
    for (&(r, c), p) in below.iter().zip(adjust(&p, adjustment, p.iter().filter(|p| !p.is_nan()).count() as f64)) { cells[c * (k - 1) + r] = p; }
    let method = method();

    let text = format_pvals(&cells, 2, "-");
    let width = |c: usize| (0..k - 1).map(|r| text[c * (k - 1) + r].chars().count()).max().unwrap_or(0).max(levels[c].chars().count());
    let label = levels[1..].iter().map(|l| l.chars().count()).max().unwrap_or(0);
    soutln!("\n\tPairwise comparisons using {method} \n\ndata:  {data} \n");
    // text columns stand left, under their names
    let line = |first: &str, cell: &dyn Fn(usize) -> String| {
        (0..k - 1).fold(format!("{first:<label$}"), |s, c| s + &format!(" {:<w$}", cell(c), w = width(c)))
    };
    soutln!("{}", line("", &|c| levels[c].clone()));
    for r in 0..k - 1 { soutln!("{}", line(&levels[r + 1], &|c| text[c * (k - 1) + r].clone())); }
    soutln!("\nP value adjustment method: {adjustment} ");

    let names = |l: &[String]| Some(l.iter().map(|s| Arc::from(s.as_str())).collect());
    let mut m = Matrix::new(cells, k - 1, k - 1);
    m.row_names = names(&levels[1..]);
    m.col_names = names(&levels[..k - 1]);
    Ok(object("pairwise.htest", vec![("method", rstr(&method)), ("data.name", rstr(&data)), ("p.value", RVal::Matrix(m)), ("p.adjust.method", rstr(adjustment))]))
}

/// `x` by the levels of `g`, missing values kept in place for pairing.
fn grouped(q: &Input) -> Result<(Vec<String>, Vec<Vec<Real>>), R2Err> {
    let x = q.reals("x")?;
    let Some(f) = q.value("g").and_then(Factor::from_values).map(|f| f.drop_unused()) else { return refuse("argument \"g\" must be a vector or factor") };
    if f.codes.len() != x.len() { return refuse("'x' and 'g' must have the same length"); }
    let mut s = vec![Vec::new(); f.levels.len()];
    for (v, c) in x.into_iter().zip(&f.codes) { if let Some(c) = c { s[*c as usize].push(v); } }
    Ok((f.levels.iter().map(|l| l.to_string()).collect(), s))
}

/// `pairwise.t.test(x, g, p.adjust.method, pool.sd = !paired, paired)`.
pub fn bi_pairwise_t_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("pairwise.t.test", a, &["x", "g", "p.adjust.method", "pool.sd", "paired", "alternative", "...", "var.equal"])?;
    let (adjustment, paired, tail) = (q.choice("p.adjust.method", &METHODS)?, q.flag("paired", false), q.tail()?);
    let pool = q.flag("pool.sd", !paired);
    if paired && pool { return refuse("pooling of SD is incompatible with paired tests"); }
    let (levels, s) = grouped(&q)?;
    let of = |t: f64, df: f64| match tail { Tail::Two => 2.0 * t_cdf(-t.abs(), df), Tail::Less => t_cdf(t, df), Tail::Greater => t_cdf(-t, df) };
    let each: Vec<(f64, f64, f64)> = s.iter().map(|v| { let (n, m, ss) = centred1_dense(&na::present(v)); (n as f64, m, ss) }).collect();
    let df: f64 = each.iter().map(|e| e.0 - 1.0).sum();
    let sd = (each.iter().filter(|e| e.0 > 1.0).map(|e| e.2).sum::<f64>() / df).sqrt();
    let equal = q.flag("var.equal", false);
    let method = if pool { "t tests with pooled SD" } else if paired { "paired t tests" } else { "t tests with non-pooled SD" };
    pairwise(&levels, adjustment, || method.to_string(), q.pair_name("x", "g"), |i, j| {
        let ((n, m, a), (k, l, b)) = (each[i], each[j]);
        if pool { return Ok(of((m - l) / (sd * (1.0 / n + 1.0 / k).sqrt()), df)); }
        if paired {
            if s[i].len() != s[j].len() { return refuse("'x' and 'y' must have the same length"); }
            let (x, y) = na::complete_pairs(&s[i], &s[j]);
            let (n, m, ss) = centred1_dense(&x.iter().zip(&y).map(|(x, y)| x - y).collect::<Vec<_>>());
            let n = n as f64;
            return Ok(of(m / (ss / (n - 1.0) / n).sqrt(), n - 1.0));
        }
        if equal { let df = n + k - 2.0; return Ok(of((m - l) / ((a + b) / df * (1.0 / n + 1.0 / k)).sqrt(), df)); }
        let (u, v) = (a / (n - 1.0) / n, b / (k - 1.0) / k);
        Ok(of((m - l) / (u + v).sqrt(), (u + v).powi(2) / (u * u / (n - 1.0) + v * v / (k - 1.0))))
    })
}

/// `pairwise.wilcox.test(x, g, p.adjust.method, paired, ...)`.
pub fn bi_pairwise_wilcox_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("pairwise.wilcox.test", a, &["x", "g", "p.adjust.method", "paired", "...", "alternative", "exact", "correct"])?;
    let (adjustment, paired, tail) = (q.choice("p.adjust.method", &METHODS)?, q.flag("paired", false), q.tail()?);
    let how = Exactness { exact: q.flag_if("exact"), correct: q.flag("correct", true) };
    let (levels, s) = grouped(&q)?;
    let method = std::cell::RefCell::new(None);
    pairwise(&levels, adjustment, || method.borrow().clone().unwrap_or_default(), q.pair_name("x", "g"), |i, j| {
        let w = if paired {
            if s[i].len() != s[j].len() { return refuse("'x' and 'y' must have the same length"); }
            let (x, y) = na::complete_pairs(&s[i], &s[j]);
            Wilcoxon::signed(&x.iter().zip(&y).map(|(x, y)| x - y).collect::<Vec<_>>(), 0.0, tail, how)?
        } else {
            Wilcoxon::two(&na::present(&s[i]), &na::present(&s[j]), 0.0, tail, how)?
        };
        method.borrow_mut().get_or_insert(w.method);
        Ok(w.p)
    })
}

/// `pairwise.prop.test(x, n, p.adjust.method, ...)`.
pub fn bi_pairwise_prop_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("pairwise.prop.test", a, &["x", "n", "p.adjust.method", "...", "alternative", "correct"])?;
    let (adjustment, tail, correct) = (q.choice("p.adjust.method", &METHODS)?, q.tail()?, q.flag("correct", true));
    let t = trials(&q)?;
    let names = match q.value("x") {
        Some(RVal::Numeric(_, at) | RVal::Integer(_, at)) => at.names.clone(),
        Some(RVal::Matrix(m)) => m.row_names.clone(),
        _ => None,
    };
    let levels: Vec<String> = t.kept.iter().enumerate().map(|(k, &i)| names.as_ref().map_or_else(|| (k + 1).to_string(), |n| n[i].to_string())).collect();
    pairwise(&levels, adjustment, || "Pairwise comparison of proportions".into(), t.data.clone(), |i, j| {
        let pair = Trials { x: vec![t.x[i], t.x[j]], n: vec![t.n[i], t.n[j]], kept: vec![0, 1], given: 2, data: String::new() };
        Ok(prop_test(&pair, None, tail, 0.95, correct, String::new())?.p)
    })
}
