//! The non-central chi-squared, beta, F and t distribution functions. Each
//! is the central one averaged over a Poisson number of extra degrees of
//! freedom; the sum starts at the likeliest number and goes both ways until
//! nothing more can count. Both tails are summed, so a small one is not the
//! difference of two large ones.

use crate::betatail::BetaTails;
use crate::dist::phi_upper;
use crate::gammatail::pgamma_log_tails;
use crate::htest::ln_dpois_raw;
use r2_kernel::smath;

/// Sum `term(j)`, a (lower, upper) pair, over j = 0, 1, ..., weighted by the
/// Poisson probability of `j + part` at `mean`. A wide Poisson is as smooth
/// as a normal curve, so every k-th term, with 8 to its standard deviation,
/// gives the same sum to the last digit.
fn average(mean: f64, part: f64, term: impl Fn(f64) -> (f64, f64)) -> (f64, f64) {
    let (top, step) = (mean.floor(), (mean.sqrt() / 8.0).floor().max(1.0));
    let (mut lower, mut upper) = (0.0, 0.0);
    let mut add = |j: f64| {
        let w = step * smath::exp(ln_dpois_raw(j + part, mean));
        let (l, u) = term(j);
        lower += w * l;
        upper += w * u;
        // the rest of this side cannot change either tail
        w > 1e-20 * lower.min(upper).max(1e-280)
    };
    let mut j = top;
    while add(j) { j += step; }
    let mut j = top - step;
    while j >= 0.0 && add(j) { j -= step; }
    (lower.min(1.0), upper.min(1.0))
}

fn exp_pair((l, u): (f64, f64)) -> (f64, f64) { (smath::exp(l), smath::exp(u)) }

/// P(X <= x) and P(X > x), chi-squared with `df` and `ncp`.
pub(crate) fn chi_squared(x: f64, df: f64, ncp: f64) -> (f64, f64) {
    if x <= 0.0 { return (0.0, 1.0); }
    if x.is_infinite() { return (1.0, 0.0); }
    average(ncp / 2.0, 0.0, |j| {
        let shape = df / 2.0 + j;
        if shape == 0.0 { (1.0, 0.0) } else { exp_pair(pgamma_log_tails(shape, x / 2.0)) }
    })
}

/// P(X <= x) and P(X > x), beta with `ncp`; `y` is 1 - x.
pub(crate) fn beta(x: f64, y: f64, a: f64, b: f64, ncp: f64) -> (f64, f64) {
    if x <= 0.0 { return (0.0, 1.0); }
    if y <= 0.0 { return (1.0, 0.0); }
    average(ncp / 2.0, 0.0, |j| exp_pair(BetaTails::new(a + j, b).both(x, y)))
}

/// P(F <= f) and P(F > f), F with `m`, `n` and `ncp`.
pub(crate) fn f(q: f64, m: f64, n: f64, ncp: f64) -> (f64, f64) {
    if q <= 0.0 { return (0.0, 1.0); }
    if q.is_infinite() { return (1.0, 0.0); }
    if n > 1e8 { return chi_squared(q * m, m, ncp); }
    beta(m * q / (m * q + n), n / (m * q + n), m / 2.0, n / 2.0, ncp)
}

/// P(T <= t) and P(T > t), t with `df` and `ncp`.
pub(crate) fn t(t: f64, df: f64, ncp: f64) -> (f64, f64) {
    if t < 0.0 { let (l, u) = self::t(-t, df, -ncp); return (u, l); }
    if t.is_infinite() { return (1.0, 0.0); }
    if df > 1e10 { return (phi_upper(ncp - t), phi_upper(t - ncp)); }
    let below = phi_upper(ncp);      // P(T <= 0)
    if t == 0.0 { return (below, phi_upper(-ncp)); }
    let (x, y) = (t * t / (df + t * t), df / (df + t * t));
    let half = ncp * ncp / 2.0;
    // the even and the odd terms of the series in ncp
    let even = average(half, 0.0, |j| exp_pair(BetaTails::new(j + 0.5, df / 2.0).both(x, y)));
    if ncp == 0.0 { return (below + even.0 / 2.0, even.1 / 2.0); }
    let odd = average(half, 0.5, |j| exp_pair(BetaTails::new(j + 1.0, df / 2.0).both(x, y)));
    let s = ncp.signum();
    ((below + (even.0 + s * odd.0) / 2.0).clamp(0.0, 1.0), ((even.1 + s * odd.1) / 2.0).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sums over the Poisson weights and integrals over the chi density, both
    /// by R 4.6.2 to 15 digits (its pt and pf stop at about 9), and the
    /// identities between the four.
    #[test]
    fn agree_with_direct_sums() {
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-12 * b.max(1e-3), "{a} {b}");
        // symmetry and the two tails
        let (l, u) = t(2.0, 10.0, 1.5);
        near(l + u, 1.0);
        let (l2, u2) = t(-2.0, 10.0, -1.5);
        near(l, u2);
        near(u, l2);
        // F(1, n) is the square of t(n)
        let (_, fu) = f(4.0, 1.0, 10.0, 2.25);
        near(fu, u + t(-2.0, 10.0, 1.5).0);
        let (l, u) = chi_squared(5.0, 3.0, 2.0);
        near(l + u, 1.0);
        near(chi_squared(5.0, 3.0, 2.0).0, 0.593_405_180_083_156);
        near(chi_squared(150.0, 3.0, 200.0).0, 0.024_380_199_112_154_5);
        near(f(3.0, 3.0, 12.0, 4.0).1, 0.336_482_181_548_219);
        near(t(2.0, 10.0, 1.0).1, 0.192_388_437_469_625);
        assert!((t(40.0, 5.0, 2.5).1 / 8.315_764_242_842_47e-6 - 1.0).abs() < 1e-12);
        // a shift so large that the sum goes in strides, against the normal
        // limit of the t distribution
        assert!((t(1000.0, 1e9, 1000.0).1 - 0.5).abs() < 1e-3);
    }
}
