//! The Student-t quantile. It starts from Hill's approximation (CACM
//! Algorithm 396), as R's `qt`, and corrects it against the exact tail
//! probability until a step no longer matters, usually once or twice.
//!
//! The answer does not depend on how good the start is: the corrections work
//! on the log scale in the tail, where Newton's method converges from anywhere,
//! and on the probability itself near the centre, so `p` close to 1/2 keeps
//! its digits.

use r2_kernel::smath;

use crate::betagamma::lbeta;
use crate::betatail::BetaTails;
use crate::dist::qnorm_approx;

const LN_2: f64 = std::f64::consts::LN_2;

/// What depends only on `df`, worked out once.
pub(crate) struct TQuantile {
    n: f64,
    beta: BetaTails,
    /// ln of the density at 0.
    ln_d0: f64,
    /// `ln t` in the far tail is `(far - ln p) / n`.
    far: f64,
    hill: Hill,
}

/// The constants of Hill's approximation.
struct Hill { a: f64, b: f64, c: f64, d: f64 }

impl TQuantile {
    /// `df` must be positive; past 1e20 the t distribution is the normal one.
    pub(crate) fn new(n: f64) -> Option<TQuantile> {
        if !(n > 0.0 && n <= 1e20) { return None; }
        let ln_d0 = -lbeta(0.5, n / 2.0) - 0.5 * smath::ln(n);
        let a = 1.0 / (n - 0.5);
        let b = 48.0 / (a * a);
        let c = ((20700.0 * a / b - 98.0) * a - 16.0) * a + 96.36;
        let d = ((94.5 / (b + c) - 3.0) / b + 1.0) * (a * std::f64::consts::FRAC_PI_2).sqrt() * n;
        Some(TQuantile {
            n, ln_d0, beta: BetaTails::new(0.5, n / 2.0),
            far: ln_d0 + 0.5 * (n - 1.0) * smath::ln(n),
            hill: Hill { a, b, c, d },
        })
    }

    /// `t >= 0` with `P(T > t) = p`, for `0 < p <= 1/2` given with its logarithm
    /// `lp`, which still says how small it is when `p` has underflowed.
    pub(crate) fn upper(&self, p: f64, lp: f64) -> f64 {
        let n = self.n;
        if p == 0.5 { return 0.0; }
        // t^n P(T > t) is constant once t^2 is far beyond n
        // (as a power of p where p has not underflowed: exp of a large number
        // would lose the digits the rounding of ln p took)
        let far = if p >= 1e-300 && lp > -700.0 * n { smath::pow(p, -1.0 / n) * smath::exp(self.far / n) } else { smath::exp((self.far - lp) / n) };
        if far * far > 1e17 * n * (n + 1.0) { return far; }
        let mut t = if n < 1.0 { far }
            else if p > 1e-300 { self.hill_start(p) }
            // p is of the order of (1 + t^2 / n)^(-n / 2), and below the far tail
            else { (n * smath::expm1(-2.0 * lp / n)).sqrt().min(far) };
        if !(t > 0.0 && t.is_finite()) { t = far; }
        for _ in 0..100 {
            let t2 = t * t;
            let (y, x) = (t2 / (n + t2), n / (n + t2));
            let ln_d = self.ln_d0 - 0.5 * (n + 1.0) * smath::log1p(t2 / n);
            // the density's own relative slope, for the third-order step
            let bend = -(n + 1.0) * t / (n + t2);
            let (next, step) = if t2 < 1.0 {
                let miss = 0.5 * smath::exp(self.beta.lower(y, x)) - (0.5 - p);
                let s = miss * smath::exp(-ln_d);
                let s = s / (1.0 - (0.5 * s * bend).clamp(-0.5, 0.5));
                (if s < t { t - s } else { 0.5 * t }, s / t)
            } else {
                let l = self.beta.upper(y, x) - LN_2;
                // -d ln P / d ln t
                let slope = t * smath::exp(ln_d - l);
                let s = (l - lp) / slope;
                let k = 0.5 * s * (1.0 + t * bend + slope);
                let s = if k.abs() < 0.1 { s / (1.0 + k) } else { s };
                (t * smath::exp(s), s)
            };
            t = next;
            if step.abs() < 1e-5 { break; }
        }
        t
    }

    fn hill_start(&self, p: f64) -> f64 {
        let n = self.n;
        let Hill { a, b, mut c, d } = self.hill;
        let two_p = 2.0 * p;
        let mut y = smath::pow(d * two_p, 2.0 / n);
        if y > 0.05 + a {
            let x = qnorm_approx(p);
            y = x * x;
            if n < 5.0 { c += 0.3 * (n - 4.5) * (x + 0.6); }
            c += (((0.05 * d * x - 5.0) * x - 7.0) * x - 2.0) * x + b;
            y = (((((0.4 * y + 6.3) * y + 36.0) * y + 94.5) / c - y - 3.0) / b + 1.0) * x;
            y = smath::expm1(a * y * y);
        } else {
            y = ((1.0 / (((n + 6.0) / (n * y) - 0.089 * d - 0.822) * (n + 2.0) * 3.0) + 0.5 / (n + 4.0)) * y - 1.0)
                * (n + 1.0) / (n + 2.0) + 1.0 / y;
        }
        (n * y).sqrt()
    }
}

/// `qt(p, df)`, the lower-tail quantile.
pub fn qt(p: f64, df: f64) -> f64 {
    if p.is_nan() || df.is_nan() || df <= 0.0 || !(0.0..=1.0).contains(&p) { return f64::NAN; }
    if p == 0.0 { return f64::NEG_INFINITY; }
    if p == 1.0 { return f64::INFINITY; }
    let Some(q) = TQuantile::new(df) else { return qnorm_approx(p) };
    if p <= 0.5 { -q.upper(p, smath::ln(p)) } else { q.upper(1.0 - p, smath::ln(1.0 - p)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(got: f64, want: f64) -> f64 { ((got - want) / want).abs() }

    /// `df = 1` is `tan(pi (p - 1/2))` and `df = 2` is algebraic.
    #[test]
    fn closed_forms() {
        for p in [1e-300, 1e-30, 1e-8, 0.003, 0.05, 0.2, 0.31, 0.4, 0.49, 0.4999999] {
            let cauchy = if p < 0.25 { -1.0 / (std::f64::consts::PI * p).tan() } else { -(std::f64::consts::PI * (0.5 - p)).tan() };
            assert!(rel(qt(p, 1.0), cauchy) < 2e-14, "df 1, p {p}: {} vs {cauchy}", qt(p, 1.0));
            let two = -(1.0 - 2.0 * p) / (2.0 * p * (1.0 - p)).sqrt();
            assert!(rel(qt(p, 2.0), two) < 2e-14, "df 2, p {p}: {} vs {two}", qt(p, 2.0));
        }
    }

    /// Back through the distribution function, over the whole range of `df`.
    #[test]
    fn it_inverts_the_tail() {
        for df in [0.02, 0.3, 0.99, 1.3, 4.5, 30.0, 1e3, 1e6, 1e12, 1e19] {
            let q = TQuantile::new(df).unwrap();
            for p in [1e-290, 1e-60, 1e-9, 0.01, 0.13, 0.158, 0.16, 0.24, 0.26, 0.45, 0.49999] {
                let t = q.upper(p, smath::ln(p));
                let t2 = t * t;
                if !t2.is_finite() || t2 / df > 1e30 { continue; }
                let back = 0.5 * smath::exp(q.beta.upper(t2 / (df + t2), df / (df + t2)));
                let tol = 1e-14 * (10.0 + smath::ln(p).abs());
                assert!(rel(back, p) < tol, "df {df} p {p}: t {t} gives {back}");
            }
        }
    }

    #[test]
    fn edges() {
        assert_eq!((qt(0.0, 3.0), qt(1.0, 3.0), qt(0.5, 3.0)), (f64::NEG_INFINITY, f64::INFINITY, 0.0));
        assert!(qt(0.3, 0.0).is_nan() && qt(0.3, -1.0).is_nan() && qt(1.1, 3.0).is_nan());
        assert_eq!(qt(0.975, f64::INFINITY), qnorm_approx(0.975));
        // near the largest double, where p^(-1/df) alone would overflow
        assert!(rel(qt(1e-31, 0.1), -1.604425705666e306) < 1e-11);
        // p underflows but its logarithm does not
        let q = TQuantile::new(50.0).unwrap();
        // so large a df is the normal distribution
        let big = TQuantile::new(1e18).unwrap();
        assert!(rel(big.upper(1e-300, smath::ln(1e-300)), 37.0470962993612) < 1e-14);
        assert!(q.upper(0.0, -2000.0) > q.upper(1e-300, smath::ln(1e-300)));
    }
}
