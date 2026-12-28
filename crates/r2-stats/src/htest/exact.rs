//! Exact distributions of rank statistics, counted out. A statistic that is
//! the sum of the scores of one sample is a random subset sum: the rank sum
//! (scores = ranks, ties or not) and the Ansari-Bradley statistic are the
//! same block with different scores. The signed rank statistic is the sum of
//! a random subset of any size.

/// A distribution over 0, 1/step, 2/step, ...
pub(super) struct Counted { prob: Vec<f64>, step: f64 }

impl Counted {
    fn new(ways: Vec<f64>, step: f64) -> Counted {
        let total: f64 = ways.iter().sum();
        Counted { prob: ways.into_iter().map(|w| w / total).collect(), step }
    }
    /// The score sum of a random `m`-subset. Scores are whole or half
    /// numbers, at least 0.
    pub(super) fn subset(scores: &[f64], m: usize) -> Counted {
        let (s, step) = whole(scores);
        let max: usize = { let mut v = s.clone(); v.sort_unstable(); v.iter().rev().take(m).sum() };
        // ways[k][u]: k scores chosen, u their sum. The counts are kept as
        // probabilities of a walk, so no sample size overflows them.
        let mut ways = vec![vec![0.0f64; max + 1]; m + 1];
        ways[0][0] = 1.0;
        let mut top = vec![0usize; m + 1];
        for (seen, &v) in s.iter().enumerate() {
            for k in (1..=m.min(seen + 1)).rev() {
                let (low, high) = ways.split_at_mut(k);
                let reach = top[k - 1].min(max.saturating_sub(v));
                if v > max { continue; }
                for u in 0..=reach { high[0][u + v] += low[k - 1][u]; }
                top[k] = top[k].max(reach + v);
            }
            // halve everything now and then: only ratios matter, per k
            if seen % 512 == 511 { for w in ways.iter_mut().flatten() { *w *= 2f64.powi(-400); } }
        }
        Counted::new(ways.swap_remove(m), step)
    }
    /// The sum of a random subset of the scores.
    pub(super) fn signs(scores: &[f64]) -> Counted {
        let (s, step) = whole(scores);
        let mut prob = vec![1.0f64];
        for v in s {
            let mut next = vec![0.0; prob.len() + v];
            for (u, p) in prob.iter().enumerate() { next[u] += p / 2.0; next[u + v] += p / 2.0; }
            prob = next;
        }
        Counted { prob, step }
    }
    /// P(S <= q)
    pub(super) fn lower(&self, q: f64) -> f64 { self.sum(|s| s <= q + 1e-8) }
    /// P(S >= q)
    pub(super) fn upper(&self, q: f64) -> f64 { self.sum(|s| s >= q - 1e-8) }
    fn sum(&self, keep: impl Fn(f64) -> bool) -> f64 {
        self.prob.iter().enumerate().filter(|(i, _)| keep(*i as f64 / self.step)).map(|(_, p)| p).sum::<f64>().min(1.0)
    }
    /// The smallest value with P(S <= value) >= p.
    pub(super) fn quantile(&self, p: f64) -> f64 {
        let mut below = 0.0;
        for (i, v) in self.prob.iter().enumerate() {
            below += v;
            if *v > 0.0 && below >= p * (1.0 - 64.0 * f64::EPSILON) { return i as f64 / self.step; }
        }
        (self.prob.len() - 1) as f64 / self.step
    }
}

/// Scores as whole numbers, and what they were multiplied by (1 or 2).
fn whole(scores: &[f64]) -> (Vec<usize>, f64) {
    let step = if scores.iter().all(|s| s.fract() == 0.0) { 1.0 } else { 2.0 };
    (scores.iter().map(|s| (s * step).round() as usize).collect(), step)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R: pwilcox(3, 4, 4) = 0.1, psignrank(5, 10) = 0.009765625
    #[test]
    fn the_distributions_are_r_s() {
        let ranks = |n: usize| (1..=n).map(|r| r as f64).collect::<Vec<_>>();
        // the rank sum of 4 less its least value, 10
        let w = Counted::subset(&ranks(8), 4);
        assert!((w.lower(13.0) - 0.1).abs() < 1e-15);
        assert!((w.lower(26.0) - 1.0).abs() < 1e-15 && (w.upper(23.0) - 0.1).abs() < 1e-15);
        assert!((Counted::signs(&ranks(10)).lower(5.0) - 0.009765625).abs() < 1e-15);
        // half ranks, from ties
        assert!((Counted::subset(&[1.5, 1.5, 3.0], 1).lower(1.5) - 2.0 / 3.0).abs() < 1e-15);
    }
}
