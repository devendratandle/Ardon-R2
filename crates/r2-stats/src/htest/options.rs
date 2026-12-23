//! What the tests share: `alternative =`, and the t tests' p-value and
//! interval for it.

use super::*;
use r2_types::{EvalArg, R2Err, RVal};

/// R's `alternative =`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Tail { Two, Less, Greater }

impl Tail {
    /// Read `alternative =`, which R lets be shortened.
    pub(super) fn of(a: &[EvalArg]) -> Result<Tail, R2Err> {
        let Some(RVal::Character(s, _)) = arg_named(a, "alternative") else { return Ok(Tail::Two) };
        let given = s.first().cloned().flatten().unwrap_or_else(|| Arc::from(""));
        [Tail::Two, Tail::Less, Tail::Greater].into_iter()
            .find(|t| !given.is_empty() && t.name().starts_with(given.as_ref()))
            .ok_or_else(|| runtime_err("'arg' should be one of ‘two.sided’, ‘less’, ‘greater’".into()))
    }
    pub(super) fn name(self) -> &'static str {
        match self { Tail::Two => "two.sided", Tail::Less => "less", Tail::Greater => "greater" }
    }
    /// How a printed test says it.
    pub(super) fn words(self) -> &'static str {
        match self { Tail::Two => "not equal to", Tail::Less => "less than", Tail::Greater => "greater than" }
    }
}

pub(super) struct TOptions { pub mu: f64, pub conf: f64, pub tail: Tail }

pub(super) struct TResult { pub t: f64, pub p: f64, pub lo: f64, pub hi: f64 }

/// The t statistic of an estimate with its p-value and confidence interval.
/// `size` is the magnitude of the data: a standard error lost in its rounding
/// is no spread at all, which R refuses.
pub(super) fn t_result(estimate: f64, se: f64, df: f64, size: f64, o: &TOptions) -> Result<TResult, R2Err> {
    if se < 10.0 * f64::EPSILON * size || se == 0.0 { return Err(runtime_err("data are essentially constant".into())); }
    let t = (estimate - o.mu) / se;
    // each p is the tail itself: 1 - cdf cancels a small one to 0
    let (p, lo, hi) = match o.tail {
        Tail::Two => {
            let q = qt(1.0 - (1.0 - o.conf) / 2.0, df) * se;
            (2.0 * t_cdf(-t.abs(), df), estimate - q, estimate + q)
        }
        Tail::Less => (t_cdf(t, df), f64::NEG_INFINITY, estimate + qt(o.conf, df) * se),
        Tail::Greater => (t_cdf(-t, df), estimate - qt(o.conf, df) * se, f64::INFINITY),
    };
    Ok(TResult { t, p, lo, hi })
}
