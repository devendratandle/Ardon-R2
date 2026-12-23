//! The regularised incomplete gamma function, which `pgamma`, `pchisq` and
//! `ppois` are written in, and its inverse, `qgamma` and `qchisq`: both tails
//! on the log scale, the smaller one computed and the other its complement.
//!
//! What depends only on the shape is worked out once, in [`GammaTails::new`],
//! so a vector does not pay for it at every value.

use r2_kernel::smath;

use crate::betagamma::{ln1mexp, LN_2PI};
use crate::betatail::lgamma_diff;
use crate::dist::qnorm_approx;
use crate::htest::{bd0, ln_gamma, stirlerr};

const LN_2: f64 = std::f64::consts::LN_2;

/// Gamma(a, scale 1) for a fixed shape `a > 0`.
pub(crate) struct GammaTails {
    a: f64,
    /// ln Gamma(a + 1).
    ln_gamma1: f64,
    /// The part of the prefactor's logarithm that does not depend on `x`.
    fixed: f64,
}

/// What one evaluation at `x` gives.
struct At {
    /// ln(x^a e^-x / Gamma(a + 1)).
    pre: f64,
    /// ln P and ln Q; the one that was not computed directly is NaN.
    ln_p: f64,
    ln_q: f64,
    /// `x f(x)` over the tail computed directly (NaN where not at hand).
    slope: f64,
}

impl At {
    fn tail(&self, lower: bool) -> f64 {
        let (own, other) = if lower { (self.ln_p, self.ln_q) } else { (self.ln_q, self.ln_p) };
        if own.is_nan() { ln1mexp(other) } else { own }
    }
}

/// Whether `pr` is a probability, or the logarithm of one.
fn valid_p(pr: f64, logp: bool) -> bool {
    if logp { pr <= 0.0 } else { (0.0..=1.0).contains(&pr) }
}

/// The quantile at shape 0, where everything is at 0: R still gives Inf for
/// a probability of 1 below it.
pub(crate) fn point_quantile(pr: f64, lower: bool, logp: bool) -> f64 {
    if !valid_p(pr, logp) { return f64::NAN; }
    let all_below = if lower { if logp { 0.0 } else { 1.0 } } else if logp { f64::NEG_INFINITY } else { 0.0 };
    if pr == all_below { f64::INFINITY } else { 0.0 }
}

impl GammaTails {
    /// None where there is no such distribution, or (shape 0) it is a point.
    pub(crate) fn of(a: f64) -> Option<GammaTails> { (a > 0.0).then(|| GammaTails::new(a)) }

    pub(crate) fn new(a: f64) -> GammaTails {
        // near a = 0 these forms keep the digits ln_gamma(1 + a) loses
        let ln_gamma1 = if a < 1e-3 {
            // -gamma a + zeta(2) a^2 / 2 - zeta(3) a^3 / 3 + ...
            a * (-0.577_215_664_901_532_9 + a * (0.822_467_033_424_113_2 + a * (-0.400_685_634_386_531_43
                + a * (0.270_580_808_427_784_55 - a * 0.207_385_551_028_673_98))))
        } else if a <= 1.0 { lgamma_diff(1.0, a) } else { ln_gamma(a + 1.0) };
        GammaTails { a, ln_gamma1, fixed: -stirlerr(a) - 0.5 * (LN_2PI + smath::ln(a)) }
    }

    /// ln(x^a e^-x / Gamma(a + 1)): plainly for a small shape, else in
    /// Loader's form, whose terms do not cancel.
    fn ln_prefactor(&self, x: f64) -> f64 {
        let a = self.a;
        if a <= 1.0 || x < a * f64::MIN_POSITIVE { return a * smath::ln(x) - x - self.ln_gamma1; }
        self.fixed - bd0(a, x)
    }

    /// Both tails at a finite `x > 0`: the one that is at most about one half
    /// directly, so a probability of 1e-300 has all its digits.
    fn at(&self, x: f64) -> At {
        let a = self.a;
        let pre = self.ln_prefactor(x);
        let nan = f64::NAN;
        if a <= 1.0 && x < 1.0 {
            // P = x^a / Gamma(a + 1) (1 + s),  s = sum_{n>=1} a (-x)^n / (n! (a + n)):
            // both tails without a complement, however small the shape
            let (mut s, mut power) = (0.0, a);
            for n in 1..40 {
                power *= -x / n as f64;
                let term = power / (a + n as f64);
                s += term;
                if term.abs() <= s.abs() * 1e-17 { break; }
            }
            // not pre + x: a tiny w would not survive the x
            let w = a * smath::ln(x) - self.ln_gamma1;
            let ln_p = (w + smath::log1p(s)).min(0.0);
            let q = -(smath::expm1(w) + smath::exp(w) * s);
            return At { pre, ln_p, ln_q: if q > 0.5 { ln1mexp(ln_p) } else { smath::ln(q) }, slope: nan };
        }
        if x < a + 1.0 {
            // P = pre * sum_{n>=0} x^n / ((a+1)...(a+n))
            let (mut sum, mut term) = (1.0f64, 1.0f64);
            for n in 1..2_000_000 {
                term *= x / (a + n as f64);
                sum += term;
                if term < sum * 1e-17 { break; }
            }
            At { pre, ln_p: (pre + smath::ln(sum)).min(0.0), ln_q: nan, slope: a / sum }
        } else {
            let h = fraction(a, x);
            At { pre, ln_p: nan, ln_q: (pre + smath::ln(a * h)).min(0.0), slope: 1.0 / h }
        }
    }

    /// `(ln P(X <= x), ln P(X > x))`.
    pub(crate) fn both(&self, x: f64) -> (f64, f64) {
        if x <= 0.0 { return (f64::NEG_INFINITY, 0.0); }
        if x.is_infinite() { return (0.0, f64::NEG_INFINITY); }
        if self.a.is_infinite() { return (f64::NEG_INFINITY, 0.0); }
        let at = self.at(x);
        (at.tail(true), at.tail(false))
    }

    /// The logarithm of one tail at `x`.
    pub(crate) fn tail(&self, x: f64, lower: bool) -> f64 {
        if x > 0.0 && x.is_finite() && self.a.is_finite() { return self.at(x).tail(lower); }
        let (ln_p, ln_q) = self.both(x);
        if lower { ln_p } else { ln_q }
    }

    /// The quantile for a probability as R's `q` functions are given it.
    pub(crate) fn quantile(&self, pr: f64, lower: bool, logp: bool) -> f64 {
        if !valid_p(pr, logp) { return f64::NAN; }
        if logp {
            let (side, lp) = if pr < -LN_2 { (lower, pr) } else { (!lower, ln1mexp(pr)) };
            return self.invert(smath::exp(lp), lp, side);
        }
        // the smaller of the two sides, 1 - pr being exact
        let (side, p) = if pr <= 0.5 { (lower, pr) } else { (!lower, 1.0 - pr) };
        self.invert(p, smath::ln(p), side)
    }

    /// The `x` whose lower or upper tail is `p <= 1/2`, given with its logarithm
    /// `lp`, which still says how small it is when `p` has underflowed.
    ///
    /// Both ln P and ln Q are concave in ln x, so Newton's method in ln x on
    /// the logarithm converges from any start; near the answer the step is
    /// Halley's, third order.
    fn invert(&self, p: f64, lp: f64, lower: bool) -> f64 {
        let a = self.a;
        if lp == f64::NEG_INFINITY { return if lower { 0.0 } else { f64::INFINITY }; }
        if a.is_infinite() { return a; }
        // P = x^a / Gamma(a + 1) (1 - a x / (a + 1) + ...) near 0
        let ln_p = if lower { lp } else { ln1mexp(lp) };
        let near_0 = if lower && p >= 1e-300 && lp > -700.0 * a {
            // as a power of p: exp of a large number would lose the digits
            // the rounding of ln p took
            smath::pow(p, 1.0 / a) * smath::exp(self.ln_gamma1 / a)
        } else { smath::exp((ln_p + self.ln_gamma1) / a) };
        if near_0 < 1e-17 { return near_0; }
        let mut x = self.start(p, lp, lower, ln_p, near_0);
        for _ in 0..200 {
            let at = self.at(x);
            let l = at.tail(lower);
            let direct = if lower { !at.ln_p.is_nan() } else { !at.ln_q.is_nan() };
            // |d ln tail / d ln x|
            let r = if direct && !at.slope.is_nan() { at.slope } else { a * smath::exp(at.pre - l) };
            // the step in ln x, and the slope's own relative slope
            let (newton, bend) = if lower { ((lp - l) / r, a - x - r) } else { ((l - lp) / r, a - x + r) };
            let k = 0.5 * newton * bend;
            let s = if k.abs() < 0.2 { newton / (1.0 + k) } else { newton.clamp(-20.0, 20.0) };
            let next = x * smath::exp(s);
            // what is left after a third-order step is of the order of s k^2
            let done = s.abs() * (1.0 + bend.abs() + r) < 2e-5 || next == x;
            x = next;
            if done { break; }
        }
        x
    }

    /// A first guess: the leading term near 0, the cube of a normal quantile
    /// (Wilson and Hilferty) in the middle, the leading term far to the right.
    fn start(&self, p: f64, lp: f64, lower: bool, ln_p: f64, near_0: f64) -> f64 {
        let a = self.a;
        if a < -0.62 * ln_p || (a < 0.3 && near_0 < 0.5) { return near_0 * smath::exp((near_0 / (a + 1.0)).min(1.0)); }
        let z = if p > 0.0 { qnorm_approx(p) } else { -(-2.0 * lp).sqrt() };
        let v = 1.0 / (9.0 * a);
        let cube = 1.0 - v + if lower { z } else { -z } * v.sqrt();
        let x = a * cube * cube * cube;
        if !lower && (a < 0.3 || x > 2.2 * a + 3.0) {
            // Q ~ x^(a-1) e^-x / Gamma(a)
            let x = if x > 1.0 { x } else { 1.0 };
            let far = (a - 1.0) * smath::ln(x) - (self.ln_gamma1 - smath::ln(a)) - lp;
            return if far > 0.5 * x { far } else { x };
        }
        if x > 0.0 { x } else { near_0.min(a) }
    }
}

/// `Q(a, x) Gamma(a) / (x^a e^-x)`, for `x >= 1` and `x >= a + 1` or so: the
/// continued fraction 1/(x+1-a - 1(1-a)/(x+3-a - 2(2-a)/(x+5-a - ...))).
/// Its convergents are kept as numerator and denominator, so there is one
/// division in all instead of two a term.
fn fraction(a: f64, x: f64) -> f64 {
    const BIG: f64 = 1e150;
    let mut b = x + 1.0 - a;
    let (mut n0, mut d0, mut n1, mut d1) = (0.0f64, 1.0f64, 1.0f64, b);
    for i in 1..2_000_000 {
        let i = i as f64;
        let an = i * (a - i);
        b += 2.0;
        let (n2, d2) = (b * n1 + an * n0, b * d1 + an * d0);
        let done = (n2 * d1 - n1 * d2).abs() <= 1e-16 * (n2 * d1).abs();
        (n0, d0, n1, d1) = (n1, d1, n2, d2);
        if done || an == 0.0 { break; }
        if d1 > BIG || n1 > BIG {
            let s = 1.0 / d1;
            n0 *= s; d0 *= s; n1 *= s; d1 = 1.0;
        }
    }
    n1 / d1
}

/// `(ln P(a, x), ln Q(a, x))` for one shape used once.
pub fn pgamma_log_tails(a: f64, x: f64) -> (f64, f64) { GammaTails::new(a).both(x) }

/// χ² quantile: the `x` with the requested tail equal to `p` (`lp` is ln p).
pub fn chi_sq_quantile(lp: f64, df: f64, lower: bool) -> f64 {
    match GammaTails::of(df / 2.0) {
        Some(t) => 2.0 * t.quantile(lp, lower, true),
        None => if df == 0.0 { point_quantile(lp, lower, true) } else { f64::NAN },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(got: f64, want: f64) -> f64 { if got == want { 0.0 } else { ((got - want) / want).abs() } }

    const SHAPES: [f64; 14] = [0.001, 0.05, 0.2, 0.5, 0.9, 1.0, 1.3, 2.0, 5.5, 12.0, 80.0, 1e3, 1e5, 1e8];

    /// `a = 1` is the exponential, and `a = 2` has `Q = (1 + x) e^-x`.
    #[test]
    fn closed_forms() {
        let (one, two) = (GammaTails::new(1.0), GammaTails::new(2.0));
        for i in 0..300 {
            let x = smath::pow(10.0, -20.0 + i as f64 * 0.075);
            assert!(rel(smath::exp(one.tail(x, true)), -smath::expm1(-x)) < 1e-14, "exponential, lower, {x}");
            assert!((one.tail(x, false) + x).abs() <= 1e-14 * x.max(1e-2), "exponential, upper, {x}");
            assert!((two.tail(x, false) - (smath::log1p(x) - x)).abs() <= 1e-14 * x.max(1.0), "shape 2, upper, {x}");
        }
        for p in [1e-300, 1e-20, 1e-3, 0.3, 0.5, 0.8, 1.0 - 1e-9] {
            assert!(rel(one.quantile(p, false, false), -smath::ln(p)) < 4e-15, "p {p}");
            assert!(rel(one.quantile(p, true, false), -smath::log1p(-p)) < 4e-15, "p {p}");
        }
    }

    /// The quantile's tail is the probability asked for, at every shape and
    /// size, in both tails and on both scales.
    #[test]
    fn it_inverts_the_tail() {
        for a in SHAPES {
            let g = GammaTails::new(a);
            for lower in [true, false] {
                for p in [1e-300, 1e-100, 1e-20, 1e-5, 0.01, 0.2, 0.4999, 0.5, 0.5001, 0.7, 0.95, 0.999999] {
                    let x = g.quantile(p, lower, false);
                    assert_eq!(x.is_finite(), true, "a {a}, p {p}");
                    if x < 1e-290 { continue; }
                    // the step in ln x that the miss amounts to
                    let l = g.tail(x, lower);
                    let r = a * smath::exp(g.ln_prefactor(x) - l);
                    let miss = ((l - smath::ln(p)) / r).abs();
                    // ln p itself is known to one rounding, which counts 1/r times
                    let room = 2e-15 + 4e-16 * smath::ln(p).abs().max(1.0) / r;
                    assert!(miss < room, "a {a}, p {p}, lower {lower}: x {x}, off by {miss}, room {room}");
                    let from_log = g.quantile(smath::ln(p), lower, true);
                    assert!(rel(from_log, x) < 2.0 * room, "a {a}, p {p}, lower {lower}: {from_log} vs {x}");
                }
            }
        }
    }

    /// Both tails of a tiny shape: Q(a, x) ~ a E1(x), and E1(1/2) is known.
    #[test]
    fn a_tiny_shape_keeps_its_upper_tail() {
        let a = 1e-12;
        let e1 = 0.559_773_594_776_160_8;
        assert!(rel(smath::exp(GammaTails::new(a).tail(0.5, false)), a * e1) < 1e-11);
    }

    #[test]
    fn edges() {
        let g = GammaTails::new(3.0);
        assert_eq!(g.quantile(0.0, true, false), 0.0);
        assert_eq!(g.quantile(1.0, true, false), f64::INFINITY);
        assert_eq!(g.quantile(0.0, true, true), f64::INFINITY);
        assert_eq!(g.quantile(f64::NEG_INFINITY, false, true), f64::INFINITY);
        assert!(g.quantile(-0.1, true, false).is_nan() && g.quantile(0.1, true, true).is_nan());
        assert!(g.quantile(f64::NAN, true, false).is_nan());
        assert_eq!((point_quantile(0.5, true, false), point_quantile(1.0, true, false)), (0.0, f64::INFINITY));
        let far = GammaTails::new(f64::INFINITY);
        assert_eq!((far.tail(1.0, true), far.tail(1.0, false)), (f64::NEG_INFINITY, 0.0));
        assert_eq!(far.tail(f64::INFINITY, true), 0.0);
        // a probability far below the smallest double, given by its logarithm
        let x = g.quantile(-5000.0, false, true);
        assert!(rel(g.tail(x, false), -5000.0) < 1e-15);
    }
}
