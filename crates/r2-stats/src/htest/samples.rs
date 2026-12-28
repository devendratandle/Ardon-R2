//! What tests compute from samples before they compare them: size, mean and
//! sum of squares, a variance pooled over samples, Welch's standard error,
//! and the ranks of all samples together.

use super::wilcox::midranks;
use crate::moments::centred1_dense;

/// A sample's size, mean and sum of squares about the mean.
#[derive(Clone, Copy)]
pub(super) struct Sample { pub n: f64, pub mean: f64, pub ss: f64 }

impl Sample {
    pub(super) fn of(v: &[f64]) -> Sample { let (n, mean, ss) = centred1_dense(v); Sample { n: n as f64, mean, ss } }
    pub(super) fn all(s: &[Vec<f64>]) -> Vec<Sample> { s.iter().map(|v| Sample::of(v)).collect() }
    pub(super) fn var(&self) -> f64 { self.ss / (self.n - 1.0) }
    /// The variance of the mean.
    pub(super) fn var_mean(&self) -> f64 { self.var() / self.n }
}

/// The variance pooled over samples taken to share one, and its degrees of
/// freedom.
pub(super) fn pooled(s: &[Sample]) -> (f64, f64) {
    let df = s.iter().map(|s| s.n - 1.0).sum::<f64>();
    (s.iter().map(|s| s.ss).sum::<f64>() / df, df)
}

/// The standard error of a weighted sum of means with a shared variance.
/// Each `(w, n)` is a mean's weight and size.
pub(super) fn se_contrast(var: f64, means: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    (var * means.into_iter().map(|(w, n)| w * w / n).sum::<f64>()).sqrt()
}

/// The standard error of a difference of two means with a shared variance:
/// the contrast (1, -1).
pub(super) fn se_shared(var: f64, n: f64, m: f64) -> f64 { se_contrast(var, [(1.0, n), (-1.0, m)]) }

/// The standard error of a difference of two means whose variances differ,
/// and Welch's degrees of freedom.
pub(super) fn welch(a: &Sample, b: &Sample) -> (f64, f64) {
    welch_parts((a.var_mean(), a.n - 1.0), (b.var_mean(), b.n - 1.0))
}

/// [`welch`] from the variance of each estimate and its degrees of freedom.
pub(super) fn welch_parts((u, a): (f64, f64), (v, b): (f64, f64)) -> (f64, f64) {
    ((u + v).sqrt(), (u + v).powi(2) / (u * u / a + v * v / b))
}

/// What ties take from the spread of ranks: the sum of t^3 - t.
pub(super) fn tie_sum(ties: &[f64]) -> f64 { ties.iter().map(|t| t * t * t - t).sum() }

/// The variance of one of `n` ranks, less for ties; it is n (n + 1) / 12
/// when there are none.
pub(super) fn rank_variance(n: f64, ties: &[f64]) -> f64 { n * (n + 1.0) / 12.0 - tie_sum(ties) / (12.0 * (n - 1.0)) }

/// The ranks of all the values together, sample by sample, and the tie sizes.
pub(super) fn pooled_ranks(s: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let (r, ties) = midranks(&s.concat());
    let mut rest = &r[..];
    let by = s.iter().map(|v| { let (own, after) = rest.split_at(v.len()); rest = after; own.to_vec() }).collect();
    (by, ties)
}
