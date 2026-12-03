//! True values: every case has a closed form; the error estimate must
//! cover the true error, as QUADPACK promises.

use super::*;

type Never = std::convert::Infallible;

fn map(g: fn(f64) -> f64) -> impl FnMut(&mut [f64]) -> Result<(), Never> {
    move |x: &mut [f64]| { for v in x.iter_mut() { *v = g(*v); } Ok(()) }
}

const TOL: f64 = 1.220_703_125e-4;

fn check(r: Integral, truth: f64) {
    assert_eq!(r.ier, 0, "ier {} ({})", r.ier, message(r.ier));
    let err = (r.value - truth).abs();
    assert!(err <= r.abs_error.max(1e-15), "value {} truth {truth}: error {err} > estimate {}", r.value, r.abs_error);
}

#[test]
fn smooth_finite() {
    check(dqags(map(|x| x * x), 0.0, 1.0, TOL, TOL, 100).unwrap(), 1.0 / 3.0);
    check(dqags(map(f64::sin), 0.0, std::f64::consts::PI, TOL, TOL, 100).unwrap(), 2.0);
    // reversed limits give the negative
    check(dqags(map(f64::exp), 1.0, 0.0, TOL, TOL, 100).unwrap(), 1.0 - std::f64::consts::E);
}

/// End-point singularities need the epsilon extrapolation.
#[test]
fn singular_endpoints() {
    check(dqags(map(|x| 1.0 / x.sqrt()), 0.0, 1.0, TOL, TOL, 100).unwrap(), 2.0);
    check(dqags(map(f64::ln), 0.0, 1.0, TOL, TOL, 100).unwrap(), -1.0);
    let r = dqags(map(|x| x.powf(-0.9)), 0.0, 1.0, 1e-10, 1e-10, 100).unwrap();
    check(r, 10.0);
}

#[test]
fn infinite_ranges() {
    check(dqagi(map(|x| (-x).exp()), 0.0, 1, TOL, TOL, 100).unwrap(), 1.0);
    check(dqagi(map(|x| x.exp()), 0.0, -1, TOL, TOL, 100).unwrap(), 1.0);
    let dnorm = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    check(dqagi(map(dnorm), 0.0, 2, TOL, TOL, 100).unwrap(), 1.0);
    check(dqagi(map(|x| 1.0 / (1.0 + x * x)), 0.0, 2, 1e-12, 1e-12, 100).unwrap(), std::f64::consts::PI);
}

#[test]
fn failures_are_reported() {
    // 1/x on (0, 1] diverges
    let r = dqags(map(|x| 1.0 / x), 0.0, 1.0, TOL, TOL, 100).unwrap();
    assert_ne!(r.ier, 0);
    // too few subdivisions for an oscillating integrand
    let r = dqags(map(|x| (100.0 * x).sin()), 0.0, 50.0, 1e-12, 1e-12, 3).unwrap();
    assert_eq!(r.ier, 1);
    // invalid tolerances
    assert_eq!(dqags(map(|x| x), 0.0, 1.0, 0.0, 0.0, 100).unwrap().ier, 6);
}

/// An integrand error stops the integration with that error.
#[test]
fn integrand_error_propagates() {
    let r = dqags(|_: &mut [f64]| Err("boom"), 0.0, 1.0, TOL, TOL, 100);
    assert_eq!(r.unwrap_err(), "boom");
}
