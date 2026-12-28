//! The odds ratio of 2 x 2 tables with their margins fixed: the count in the
//! first cell follows a hypergeometric law tilted by the ratio. The one table
//! of `fisher.test` and the k tables of `mantelhaen.test(exact = TRUE)` are
//! the same block; only the law at ratio 1 differs.

use super::options::Tail;
use super::report::{one, HTest, Interval};
use r2_kernel::smath;
use r2_numerics::zeroin;

/// The law of the count, `lo`, `lo + 1`, ..., on the log scale at ratio 1.
pub(super) struct Tilted { lo: f64, ln: Vec<f64> }

impl Tilted {
    /// The first cell of a table with first column `m`, second `n` and first
    /// row `k`.
    pub(super) fn table(m: f64, n: f64, k: f64) -> Tilted {
        let (lo, hi) = ((k - n).max(0.0), k.min(m));
        let c = super::ln_choose;
        let all = c(m + n, k);
        Tilted { lo, ln: (lo as i64..=hi as i64).map(|x| c(m, x as f64) + c(n, k - x as f64) - all).collect() }
    }
    /// The sum of the first cells of independent tables.
    pub(super) fn sum(tables: &[Tilted]) -> Tilted {
        let mut lo = 0.0;
        let mut p = vec![1.0f64];
        for t in tables {
            let q: Vec<f64> = t.ln.iter().map(|l| smath::exp(*l)).collect();
            let mut next = vec![0.0; p.len() + q.len() - 1];
            for (i, a) in p.iter().enumerate() { for (j, b) in q.iter().enumerate() { next[i + j] += a * b; } }
            p = next;
            lo += t.lo;
        }
        Tilted { lo, ln: p.into_iter().map(smath::ln).collect() }
    }
    fn hi(&self) -> f64 { self.lo + (self.ln.len() - 1) as f64 }
    /// The probabilities at odds ratio exp(`t`).
    fn at(&self, t: f64) -> Vec<f64> {
        let l: Vec<f64> = self.ln.iter().enumerate().map(|(i, l)| l + t * i as f64).collect();
        let top = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = l.iter().map(|l| smath::exp(l - top)).collect();
        let total: f64 = w.iter().sum();
        w.into_iter().map(|w| w / total).collect()
    }
    fn mean(&self, t: f64) -> f64 { self.lo + self.at(t).iter().enumerate().map(|(i, p)| i as f64 * p).sum::<f64>() }
    /// P(X <= x) and P(X >= x) at odds ratio exp(`t`).
    fn tails(&self, x: f64, t: f64) -> (f64, f64) {
        let (p, k) = (self.at(t), (x - self.lo) as usize);
        (p[..=k].iter().sum::<f64>().min(1.0), p[k..].iter().sum::<f64>().min(1.0))
    }
    /// The ratio where `f`, monotone in it, is 0: found on the log scale to
    /// full precision (R stops at four digits).
    fn ratio(f: impl Fn(f64) -> f64) -> f64 {
        let rising = f(1.0) > f(-1.0);
        let g = |t: f64| if rising { f(t) } else { -f(t) };
        let (mut a, mut b) = (-1.0, 1.0);
        while g(a) > 0.0 && a > -700.0 { a *= 2.0; }
        while g(b) < 0.0 && b < 700.0 { b *= 2.0; }
        let z = zeroin(|t| Ok::<f64, ()>(g(t)), a, b, g(a), g(b), 1e-14, 1000);
        smath::exp(z.map(|z| z.root).unwrap_or(r2_types::na::NA_CELL))
    }
    fn estimate(&self, x: f64) -> f64 {
        if x == self.lo { return 0.0; }
        if x == self.hi() { return f64::INFINITY; }
        Tilted::ratio(|t| self.mean(t) - x)
    }

    /// The exact test of the ratio `null` from the count `x`, with the
    /// conditional estimate and its interval.
    pub(super) fn test(&self, x: f64, null: f64, tail: Tail, level: f64) -> HTest {
        let at = smath::ln(null);
        let p = if null == 0.0 || null.is_infinite() {
            // all the mass at one end
            let end = if null == 0.0 { self.lo } else { self.hi() };
            f64::from(u8::from(match tail { Tail::Two => x == end, Tail::Less => x >= end, Tail::Greater => x <= end }))
        } else {
            match tail {
                Tail::Less => self.tails(x, at).0,
                Tail::Greater => self.tails(x, at).1,
                Tail::Two => {
                    let p = self.at(at);
                    let limit = p[(x - self.lo) as usize] * (1.0 + 1e-7);
                    p.iter().filter(|p| **p <= limit).sum::<f64>().min(1.0)
                }
            }
        };
        let low = |alpha: f64| if x == self.lo { 0.0 } else { Tilted::ratio(|t| self.tails(x, t).1 - alpha) };
        let high = |alpha: f64| if x == self.hi() { f64::INFINITY } else { Tilted::ratio(|t| self.tails(x, t).0 - alpha) };
        let alpha = 1.0 - level;
        let (lo, hi) = match tail {
            Tail::Two => (low(alpha / 2.0), high(alpha / 2.0)),
            Tail::Less => (0.0, high(alpha)),
            Tail::Greater => (low(alpha), f64::INFINITY),
        };
        HTest {
            p, interval: Some(Interval { lo, hi, level }), estimate: one("odds ratio", self.estimate(x)),
            null: one("odds ratio", null), alternative: Some(tail.name().into()), ..Default::default()
        }
    }
}
