//! Tests on a series: `Box.test` for autocorrelation, `PP.test` for a unit
//! root.

use super::input::{refuse, Input};
use super::k_samples::chi_squared;
use super::report::{one, HTest};
use crate::time::{autocov, complete_series};
use r2_arrow::rsum;
use r2_types::{EvalArg, R2Err, RVal};

fn series(q: &Input) -> Result<Vec<f64>, R2Err> {
    match q.value("x") {
        Some(RVal::Matrix(m)) if m.ncol > 1 => refuse("x is not a vector or univariate time series"),
        Some(v) => complete_series(v),
        None => refuse("argument \"x\" is missing, with no default"),
    }
}

/// `Box.test(x, lag = 1, type, fitdf = 0)`.
pub fn bi_box_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("Box.test", a, &["x", "lag", "type", "fitdf"])?;
    let x = series(&q)?;
    let lag = q.number("lag")?.unwrap_or(1.0).trunc();
    if !(lag >= 1.0 && lag < x.len() as f64) { return refuse("'lag' must be at least 1 and less than the length of 'x'"); }
    let ljung = q.choice("type", &["Box-Pierce", "Ljung-Box"])? == "Ljung-Box";
    let n = x.len() as f64;
    let cov = autocov(&x, lag as usize);
    let stat: f64 = cov.iter().enumerate().skip(1).map(|(k, c)| {
        let r = c / cov[0];
        n * r * r * if ljung { (n + 2.0) / (n - k as f64) } else { 1.0 }
    }).sum();
    let r = chi_squared("X-squared", stat, lag - q.number("fitdf")?.unwrap_or(0.0));
    Ok(HTest { method: if ljung { "Box-Ljung test" } else { "Box-Pierce test" }.into(), data: q.text("x"), ..r }.finish())
}

/// Banerjee et al.'s table 4.2(c): the statistic by sample size (columns
/// `SIZES`) at the probabilities `PROBS`.
const TABLE: [[f64; 6]; 8] = [
    [-4.38, -4.15, -4.04, -3.99, -3.98, -3.96], [-3.95, -3.80, -3.73, -3.69, -3.68, -3.66],
    [-3.60, -3.50, -3.45, -3.43, -3.42, -3.41], [-3.24, -3.18, -3.15, -3.13, -3.13, -3.12],
    [-1.14, -1.19, -1.22, -1.23, -1.24, -1.25], [-0.80, -0.87, -0.90, -0.92, -0.93, -0.94],
    [-0.50, -0.58, -0.62, -0.64, -0.65, -0.66], [-0.15, -0.24, -0.28, -0.31, -0.32, -0.33],
];
const SIZES: [f64; 6] = [25.0, 50.0, 100.0, 250.0, 500.0, 1e5];
const PROBS: [f64; 8] = [0.01, 0.025, 0.05, 0.1, 0.9, 0.95, 0.975, 0.99];

/// Straight lines through the points, flat beyond the ends.
fn between(x: &[f64], y: &[f64], at: f64) -> f64 {
    let Some(i) = x.iter().position(|v| *v >= at) else { return y[y.len() - 1] };
    if i == 0 { return y[0]; }
    y[i - 1] + (y[i] - y[i - 1]) * (at - x[i - 1]) / (x[i] - x[i - 1])
}

/// `PP.test(x, lshort = TRUE)`: Phillips and Perron's unit root test, with a
/// trend.
pub fn bi_pp_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("PP.test", a, &["x", "lshort"])?;
    let x = series(&q)?;
    if x.len() < 6 { return refuse("not enough observations"); }
    let (now, before) = (&x[1..], &x[..x.len() - 1]);
    let n = now.len();
    let nf = n as f64;
    // now ~ 1 + trend + before
    let design: Vec<f64> = std::iter::repeat_n(1.0, n).chain((1..=n).map(|i| i as f64 - nf / 2.0)).chain(before.iter().copied()).collect();
    let fit = r2_linalg::linpack::dqrls(&design, n, 3, now, 1e-7);
    if fit.rank < 3 { return refuse("singularities in regression"); }
    let resid: Vec<f64> = (0..n).map(|i| now[i] - (0..3).map(|j| design[j * n + i] * fit.coef[j]).sum::<f64>()).collect();
    let rss = rsum::cross(&resid, &resid, 0.0, 0.0).value();
    // the last coefficient's standard error is s / |R_33|
    let t = (fit.coef[2] - 1.0) / ((rss / (nf - 3.0)).sqrt() / fit.qr[2 * n + 2].abs());
    let short = q.flag("lshort", true);
    let l = ((if short { 4.0 } else { 12.0 }) * (nf / 100.0).powf(0.25)).trunc();
    let var = rss / nf;
    // Newey and West's weights
    let long = var + 2.0 / nf * (1..=l as usize).map(|k| (1.0 - k as f64 / (l + 1.0)) * rsum::cross(&resid[k..], &resid[..n - k], 0.0, 0.0).value()).sum::<f64>();
    let sum: f64 = before.iter().sum();
    let squares: f64 = before.iter().map(|v| v * v).sum();
    let trend: f64 = before.iter().enumerate().map(|(i, v)| v * (i + 1) as f64).sum();
    let n2 = nf * nf;
    let d = n2 * (n2 - 1.0) * squares / 12.0 - nf * trend * trend + nf * (nf + 1.0) * trend * sum - nf * (nf + 1.0) * (2.0 * nf + 1.0) * sum * sum / 6.0;
    let stat = (var / long).sqrt() * t - nf.powi(3) / (4.0 * 3f64.sqrt() * d.sqrt() * long.sqrt()) * (long - var);
    let limits: Vec<f64> = TABLE.iter().map(|row| between(&SIZES, row, nf)).collect();
    Ok(HTest {
        statistic: one("Dickey-Fuller", stat), parameter: one("Truncation lag parameter", l), p: between(&limits, &PROBS, stat),
        method: "Phillips-Perron Unit Root Test".into(), data: q.text("x"), ..Default::default()
    }.finish())
}
