//! `mantelhaen.test`: Cochran, Mantel and Haenszel's test of two factors
//! within the strata of a third.

use super::input::{refuse, Input};
use super::k_samples::chi_squared;
use super::odds::Tilted;
use super::options::Tail;
use super::report::{one, HTest, Interval};
use super::tables::check_counts;
use super::*;
use crate::dist::{phi_upper, qnorm_approx};
use r2_kernel::smath;
use r2_types::{na, EvalArg, Factor, R2Err, RVal};

/// The counts, `rows` x `cols` for each stratum in turn.
struct Strata { cells: Vec<f64>, rows: usize, cols: usize }

impl Strata {
    fn each(&self) -> impl Iterator<Item = &[f64]> { self.cells.chunks(self.rows * self.cols) }
}

fn strata(q: &Input) -> Result<(Strata, String), R2Err> {
    let Some(x) = q.value("x") else { return refuse("argument \"x\" is missing, with no default") };
    let dim = match x { RVal::Numeric(_, at) | RVal::Integer(_, at) => at.dim.clone(), RVal::Matrix(m) => Some(vec![m.nrow, m.ncol]), _ => None };
    if let Some(d) = dim.filter(|d| d.len() > 1) {
        let [rows, cols, k] = d[..] else { return refuse("'x' must be a 3-dimensional array") };
        if rows < 2 || cols < 2 || k < 2 { return refuse("each dimension in table must be >= 2"); }
        return Ok((Strata { cells: q.reals("x")?.into_iter().map(na::to_cell).collect(), rows, cols }, q.text("x")));
    }
    let factor = |name: &str| match q.value(name) {
        Some(v) => Factor::from_values(v).ok_or_else(|| runtime_err(format!("'{name}' must be a vector or factor"))),
        None => refuse(format!("if 'x' is not an array, '{name}' must be given")),
    };
    let (f, g, h) = (factor("x")?, factor("y")?, factor("z")?);
    if f.codes.len() != g.codes.len() || f.codes.len() != h.codes.len() { return refuse("'x', 'y', and 'z' must have the same length"); }
    // the rows known in all three, then the levels they use
    let known: Vec<usize> = (0..f.codes.len()).filter(|&i| f.codes[i].is_some() && g.codes[i].is_some() && h.codes[i].is_some()).collect();
    let cut = |f: &Factor| Factor { codes: known.iter().map(|&i| f.codes[i]).collect(), levels: f.levels.clone(), ordered: false, contrasts: None }.drop_unused();
    let (f, g, h) = (cut(&f), cut(&g), cut(&h));
    let (rows, cols) = (f.levels.len(), g.levels.len());
    if rows < 2 || cols < 2 { return refuse("'x' and 'y' must have at least 2 levels"); }
    let mut cells = vec![0.0; rows * cols * h.levels.len()];
    for ((f, g), h) in f.codes.iter().zip(&g.codes).zip(&h.codes) {
        if let (Some(f), Some(g), Some(h)) = (f, g, h) { cells[(*h as usize * cols + *g as usize) * rows + *f as usize] += 1.0; }
    }
    Ok((Strata { cells, rows, cols }, format!("{} and {} and {}", q.text("x"), q.text("y"), q.text("z"))))
}

pub fn bi_mantelhaen_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("mantelhaen.test", a, &["x", "y", "z", "alternative", "correct", "exact", "conf.level"])?;
    let (s, data) = strata(&q)?;
    check_counts(&s.cells)?;
    if s.each().any(|t| t.iter().sum::<f64>() < 2.0) { return refuse("sample size in each stratum must be > 1"); }
    let t = if (s.rows, s.cols) != (2, 2) {
        general(&s)?
    } else {
        let (tail, level) = (q.tail()?, q.conf()?);
        if q.flag("exact", false) { exact(&s, tail, level) } else { common_ratio(&s, tail, level, q.flag("correct", true)) }
    };
    Ok(HTest { data, ..t }.finish())
}

/// The exact test of a common odds ratio.
fn exact(s: &Strata, tail: Tail, level: f64) -> HTest {
    let law = Tilted::sum(&s.each().map(|t| Tilted::table(t[0] + t[1], t[2] + t[3], t[0] + t[2])).collect::<Vec<_>>());
    let count: f64 = s.each().map(|t| t[0]).sum();
    let t = law.test(count, 1.0, tail, level);
    let named = |v: Vec<(String, f64)>| v.into_iter().map(|(_, v)| ("common odds ratio".to_string(), v)).collect();
    HTest {
        statistic: one("S", count), estimate: named(t.estimate), null: named(t.null),
        method: "Exact conditional test of independence in 2 x 2 x k tables".into(),
        p: t.p, interval: t.interval, alternative: t.alternative, ..Default::default()
    }
}

/// Mantel and Haenszel's chi-squared, their common odds ratio, and the
/// interval by Robins, Breslow and Greenland's variance.
fn common_ratio(s: &Strata, tail: Tail, level: f64, correct: bool) -> HTest {
    let (mut off, mut var) = (0.0, 0.0);
    let (mut same, mut cross, mut v) = (0.0, 0.0, [0.0; 3]);
    for t in s.each() {
        let (a, c, b, d) = (t[0], t[1], t[2], t[3]);
        let n = a + b + c + d;
        off += a - (a + b) * (a + c) / n;
        var += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1.0));
        same += a * d / n;
        cross += b * c / n;
        v[0] += (a + d) * a * d / (n * n);
        v[1] += ((a + d) * b * c + (b + c) * a * d) / (n * n);
        v[2] += (b + c) * b * c / (n * n);
    }
    let yates = if correct && off.abs() >= 0.5 { 0.5 } else { 0.0 };
    let stat = (off.abs() - yates).powi(2) / var;
    let z = if off == 0.0 { 0.0 } else { off.signum() * stat.sqrt() };
    let ratio = same / cross;
    let sd = (v[0] / (2.0 * same * same) + v[1] / (2.0 * same * cross) + v[2] / (2.0 * cross * cross)).sqrt();
    let far = |p: f64| smath::exp(qnorm_approx(p) * sd);
    let (lo, hi) = match tail {
        Tail::Two => (ratio / far((1.0 + level) / 2.0), ratio * far((1.0 + level) / 2.0)),
        Tail::Less => (0.0, ratio * far(level)),
        Tail::Greater => (ratio / far(level), f64::INFINITY),
    };
    let r = chi_squared("Mantel-Haenszel X-squared", stat, 1.0);
    HTest {
        p: match tail { Tail::Two => r.p, Tail::Less => phi_upper(-z), Tail::Greater => phi_upper(z) },
        interval: Some(Interval { lo, hi, level }), estimate: one("common odds ratio", ratio), null: one("common odds ratio", 1.0),
        alternative: Some(tail.name().into()),
        method: format!("Mantel-Haenszel chi-squared test {} continuity correction", if yates > 0.0 { "with" } else { "without" }), ..r
    }
}

/// The generalised test of tables larger than 2 x 2: the first rows and
/// columns against their expectations.
fn general(s: &Strata) -> Result<HTest, R2Err> {
    let (r, c) = (s.rows - 1, s.cols - 1);
    let df = r * c;
    let (mut off, mut var) = (vec![0.0; df], vec![0.0; df * df]);
    for t in s.each() {
        let n: f64 = t.iter().sum();
        let row: Vec<f64> = (0..r).map(|i| (0..s.cols).map(|j| t[j * s.rows + i]).sum()).collect();
        let col: Vec<f64> = (0..c).map(|j| t[j * s.rows..(j + 1) * s.rows].iter().sum()).collect();
        let part = |sums: &[f64], i: usize, k: usize| if i == k { n * sums[i] } else { 0.0 } - sums[i] * sums[k];
        for i in 0..df {
            let (ri, ci) = (i % r, i / r);
            off[i] += t[ci * s.rows + ri] - row[ri] * col[ci] / n;
            for k in 0..df { var[k * df + i] += part(&col, ci, k / r) * part(&row, ri, k % r) / (n * n * (n - 1.0)); }
        }
    }
    let mut solved = off.clone();
    r2_linalg::dgesv(df, &mut var, &mut solved).map_err(|_| runtime_err("singular matrix in mantelhaen.test".into()))?;
    let stat = r2_linalg::ddot(&off, &solved);
    Ok(HTest { method: "Cochran-Mantel-Haenszel test".into(), ..chi_squared("Cochran-Mantel-Haenszel M^2", stat, df as f64) })
}
