//! `cor.test`: Pearson's correlation here, Kendall's and Spearman's in
//! `rank_cor.rs`.

use super::input::{refuse, Input};
use super::options::Tail;
use super::rank_cor::rank_cor_test;
use super::report::{one, HTest, Interval};
use super::*;
use crate::dist::qnorm_approx;
use r2_kernel::smath;
use r2_types::{na, EvalArg, R2Err, RVal};

/// `cor.test(x, y, alternative, method, exact, conf.level = 0.95, continuity
/// = FALSE)`.
pub fn bi_cor_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("cor.test", a, &["x", "y", "alternative", "method", "exact", "conf.level", "continuity", "..."])?;
    let (tail, level) = (q.tail()?, q.conf()?);
    let (x, y) = (q.reals("x")?, q.reals("y")?);
    if x.len() != y.len() { return refuse("'x' and 'y' must have the same length"); }
    let method = q.choice("method", &["pearson", "kendall", "spearman"])?;
    // a pair goes when either value is missing
    let (x, y) = na::complete_pairs(&x, &y);
    let t = if method == "pearson" { pearson(&x, &y, tail, level)? } else {
        rank_cor_test(&x, &y, method == "kendall", tail, q.flag_if("exact"), q.flag("continuity", false))?
    };
    Ok(HTest { data: q.pair_name("x", "y"), alternative: Some(tail.name().into()), order: &ORDER, ..t }.finish())
}
const ORDER: [&str; 9] = ["statistic", "parameter", "p.value", "estimate", "null.value", "alternative", "method", "data.name", "conf.int"];

fn pearson(x: &[f64], y: &[f64], tail: Tail, level: f64) -> Result<HTest, R2Err> {
    let n = x.len();
    if n < 3 { return refuse("not enough finite observations"); }
    let r = crate::moments::centred2_dense(x, y).cor();
    let r = if r.is_nan() { na::warn("the standard deviation is zero"); na::NA_CELL } else { r };
    let df = (n - 2) as f64;
    let t = df.sqrt() * r / (1.0 - r * r).sqrt();   // infinite at r = 1 and -1
    // each p is the tail itself: 1 - cdf cancels a small one to 0
    let p = match tail { Tail::Two => 2.0 * t_cdf(-t.abs(), df), Tail::Less => t_cdf(t, df), Tail::Greater => t_cdf(-t, df) };
    // Fisher's z
    let interval = (n > 3).then(|| {
        let (z, se) = (smath::atanh(r), 1.0 / ((n - 3) as f64).sqrt());
        let far = |p: f64| qnorm_approx(p) * se;
        let (lo, hi) = match tail {
            Tail::Two => (smath::tanh(z - far((1.0 + level) / 2.0)), smath::tanh(z + far((1.0 + level) / 2.0))),
            Tail::Less => (-1.0, smath::tanh(z + far(level))),
            Tail::Greater => (smath::tanh(z - far(level)), 1.0),
        };
        Interval { lo: na::cell_result(r, r, lo), hi: na::cell_result(r, r, hi), level }
    });
    Ok(HTest {
        statistic: one("t", na::cell_result(r, r, t)), parameter: one("df", df), p: na::cell_result(r, r, p), interval, estimate: one("cor", r), null: one("correlation", 0.0),
        method: "Pearson's product-moment correlation".into(), ..Default::default()
    })
}
