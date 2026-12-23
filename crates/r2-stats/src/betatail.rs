//! The regularised incomplete beta function, which `pbeta`, `pt`, `pf`,
//! `pbinom` and `pnbinom` are all written in: both tails on the log scale, the
//! smaller one computed and the other its complement.
//!
//! What depends only on the shapes is worked out once, in [`BetaTails::new`],
//! so a vector of quantiles does not pay for it at every value.

use r2_kernel::smath;

use crate::betagamma::{ln1mexp, LN_2PI};
use crate::htest::{bd0, stirlerr};

/// `I_x(a, b)` for fixed, finite, positive shapes.
pub(crate) struct BetaTails {
    a: f64,
    b: f64,
    /// `ln(x^a y^b / B(a, b))` less the part that depends on `x`.
    scale: f64,
    /// `ln(a B(a, b))` where `a <= 1`, `ln(b B(a, b))` where `b <= 1`.
    small_a: f64,
    small_b: f64,
}

impl BetaTails {
    pub(crate) fn new(a: f64, b: f64) -> BetaTails {
        let n = a + b;
        // Loader's saddle-point form of the binomial density, as `ln_dbinom_raw`
        let scale = if a <= 1.0 && b <= 1.0 { 0.0 } else {
            stirlerr(n) - stirlerr(a) - stirlerr(b) - 0.5 * (LN_2PI + smath::ln(a) + smath::ln(b / n)) + smath::ln(a * b / n)
        };
        // ln(a B(a, b)) = ln Gamma(1 + a) + ln Gamma(b) - ln Gamma(a + b)
        let small = |a: f64, b: f64| if a <= 1.0 { lgamma_diff(1.0, a) - lgamma_diff(b, a) } else { 0.0 };
        BetaTails { a, b, scale, small_a: small(a, b), small_b: small(b, a) }
    }

    /// `(true, ln I)` or `(false, ln(1 - I))`, whichever is computed directly
    /// at `x`. `y = 1 - x` is given apart, so a caller who has it exactly (the
    /// t and F families) keeps its digits.
    fn computed(&self, x: f64, y: f64) -> (bool, f64) {
        let (a, b) = (self.a, self.b);
        if x <= 0.0 { return (true, f64::NEG_INFINITY); }
        if y <= 0.0 { return (false, f64::NEG_INFINITY); }
        let lower = x < (a + 1.0) / (a + b + 2.0);
        let l = match lower {
            true if a <= 1.0 => ln_small_shape(x, a, b, self.small_a),
            true => self.ln_prefactor(x, y) + smath::ln(fraction(a, b, x, y)),
            false if b <= 1.0 => ln_small_shape(y, b, a, self.small_b),
            false => self.ln_prefactor(x, y) + smath::ln(fraction(b, a, y, x)),
        };
        (lower, l.min(0.0))
    }

    /// `(ln I_x(a, b), ln(1 - I_x(a, b)))`.
    pub(crate) fn both(&self, x: f64, y: f64) -> (f64, f64) {
        let (lower, l) = self.computed(x, y);
        if lower { (l, ln1mexp(l)) } else { (ln1mexp(l), l) }
    }

    /// `ln I_x(a, b)`.
    pub(crate) fn lower(&self, x: f64, y: f64) -> f64 {
        let (lower, l) = self.computed(x, y);
        if lower { l } else { ln1mexp(l) }
    }

    /// `ln(1 - I_x(a, b))`.
    pub(crate) fn upper(&self, x: f64, y: f64) -> f64 {
        let (lower, l) = self.computed(x, y);
        if lower { ln1mexp(l) } else { l }
    }

    fn ln_prefactor(&self, x: f64, y: f64) -> f64 {
        let n = self.a + self.b;
        self.scale - bd0(self.a, n * x) - bd0(self.b, n * y)
    }
}

/// `(ln I_x(a, b), ln(1 - I_x(a, b)))` where the shapes change at every value.
pub fn pbeta_log_tails(x: f64, y: f64, a: f64, b: f64) -> (f64, f64) {
    BetaTails::new(a, b).both(x, y)
}

/// `ln Gamma(b + a) - ln Gamma(b)` for `0 < a <= 1`, without subtracting two
/// large numbers: `b` is raised past 15 by the recurrence, then the difference
/// is taken inside Stirling's formula, term by term.
pub(crate) fn lgamma_diff(b: f64, a: f64) -> f64 {
    let (mut bb, mut shift) = (b, 0.0);
    // apart, since a / b may be near the largest double
    if bb < 1.0 {
        shift = smath::log1p(a / bb);
        bb += 1.0;
    }
    // One logarithm of the product of the (1 + a / bb), kept as its excess
    // over 1. Every term is positive, so nothing cancels.
    let mut excess = 0.0;
    while bb < 15.0 {
        let r = a / bb;
        excess += r + excess * r;
        bb += 1.0;
    }
    if excess > 0.0 { shift += smath::log1p(excess); }
    (bb - 0.5) * smath::log1p(a / bb) + a * (smath::ln(bb + a) - 1.0) + stirlerr(bb + a) - stirlerr(bb) - shift
}

/// `ln I_x(a, b)` for `a <= 1` by the power series
/// `I_x = x^a / (a B(a, b)) * (1 + a sum_j (1-b)_j / j! x^j / (a + j))`,
/// with `ln_ab = ln(a B(a, b))`.
///
/// With a small shape `I_x` is close to 1 and its complement is the answer
/// wanted, so `ln I_x` needs its small value exactly. Every piece here is
/// itself small, where the continued fraction's prefactor reaches it by
/// cancelling terms near `ln(1/a)`.
fn ln_small_shape(x: f64, a: f64, b: f64, ln_ab: f64) -> f64 {
    let (mut c, mut sum) = (1.0f64, 0.0f64);
    for j in 1..1_000_000 {
        let j = j as f64;
        c *= (j - b) / j * x;
        let t = c / (a + j);
        sum += t;
        if t.abs() <= 1e-18 * sum.abs() { break; }
    }
    a * smath::ln(x) - ln_ab + smath::log1p(a * sum)
}

/// The continued fraction of the incomplete beta, `I_x(a, b) B(a, b) / (x^a y^b)`,
/// in the contracted form of Didonato and Morris (ACM TOMS 708), evaluated by
/// Lentz's method. The caller keeps `x` in the fast-converging region.
///
/// Each term stands for two of the textbook fraction. That one starts from
/// `1 - (a + b) x / (a + 1)`, which cancels when `x` is close to 1; here the
/// same quantity comes from whichever of `x` and `y` gives it exactly. It takes
/// O(sqrt(max(a, b))) terms near the mode; the cap is far past that.
fn fraction(a: f64, b: f64, x: f64, y: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let guard = |v: f64| if v.abs() < TINY { TINY } else { v };
    let n = a + b;
    let c0 = 1.0 + if a > b { n * y - b } else { a - n * x };
    let yp1 = y + 1.0;
    let mut inv = 1.0 / (a + 1.0);
    let mut c = guard(c0 * a * inv);
    let mut d = 0.0; // the fraction is 1 / h
    let mut h = c;
    for m in 1..2_000_000 {
        let m = m as f64;
        let next = 1.0 / (a + 2.0 * m + 1.0);
        let w = m * (b - m) * x * inv;
        let alpha = ((a + m - 1.0) * inv) * ((n + m - 1.0) * x) * w;
        let beta = m + w + (a + m) * next * (c0 + m * yp1);
        d = 1.0 / guard(beta + alpha * d);
        c = guard(beta + alpha / c);
        let del = c * d;
        h *= del;
        if (del - 1.0).abs() < 1e-16 { break; }
        inv = next;
    }
    1.0 / h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(got: f64, want: f64, tol: f64) {
        assert!(((got - want) / want).abs() < tol, "{got:e} not {want:e}");
    }

    /// `I_x(a, 1) = x^a` and `I_x(1, b) = 1 - (1 - x)^b` for any shape, and
    /// `I_x(a, b) + I_y(b, a) = 1` where the two sides use different branches.
    #[test]
    fn closed_forms() {
        for a in [1e-3, 0.4, 1.0, 1.7, 12.0, 300.0] {
            for x in [1e-8, 0.03, 0.4, 0.5, 0.83, 0.999] {
                let y = 1.0 - x;
                near(BetaTails::new(a, 1.0).lower(x, y), a * x.ln(), 1e-12);
                near(BetaTails::new(1.0, a).both(x, y).1, a * (-x).ln_1p(), 1e-12);
                for b in [0.2, 2.5, 40.0] {
                    let (p, q) = BetaTails::new(a, b).both(x, y);
                    let (r, s) = BetaTails::new(b, a).both(y, x);
                    assert!((p.exp() - s.exp()).abs() < 1e-13 && (q.exp() - r.exp()).abs() < 1e-13, "{a} {b} {x}");
                    assert!((p.exp() + r.exp() - 1.0).abs() < 1e-13, "{a} {b} {x}");
                }
            }
        }
    }

    /// Next to x = 1 with one large shape the textbook fraction lost three
    /// digits. `I_x(a, 1/2)` for integer `a` is the finite sum
    /// `1 - sqrt(y) sum_{k<a} (1/2)_k / k! x^k`.
    #[test]
    fn a_large_shape_beside_one_keeps_its_digits() {
        for (a, y) in [(5000.0, 3.03e-4), (5000.0, 6e-4), (500.0, 4e-3)] {
            let x = 1.0 - y;
            let (mut term, mut sum) = (1.0f64, 0.0f64);
            for k in 0..a as usize {
                sum += term;
                term *= (k as f64 + 0.5) / (k as f64 + 1.0) * x;
            }
            near(BetaTails::new(a, 0.5).lower(x, 1.0 - x).exp(), 1.0 - (1.0 - x).sqrt() * sum, 2e-13);
        }
    }
}
