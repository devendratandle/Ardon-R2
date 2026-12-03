//! True minima with and without active bounds.

use super::*;

fn run(f: fn(&[f64]) -> (f64, Vec<f64>), x0: &[f64], l: &[f64], u: &[f64], nbd: &[i32]) -> Bounded {
    lbfgsb::<()>(x0, l, u, nbd, 5, 1e7, 0.0, 100, &mut |x| Ok(f(x))).unwrap()
}

fn rosen(x: &[f64]) -> (f64, Vec<f64>) {
    let f = 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2);
    (f, vec![-400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] * x[0])])
}

#[test]
fn unconstrained_rosenbrock() {
    let r = run(rosen, &[-1.2, 1.0], &[0.0; 2], &[0.0; 2], &[0, 0]);
    assert_eq!(r.fail, 0, "{}", r.message);
    assert!((r.x[0] - 1.0).abs() < 1e-3 && (r.x[1] - 1.0).abs() < 1e-3, "{:?}", r.x);
}

/// With x1 <= 0.5 the minimum of Rosenbrock lies on the bound: (0.5, 0.25).
#[test]
fn active_upper_bound() {
    let r = run(rosen, &[-1.2, 1.0], &[0.0, 0.0], &[0.5, 0.0], &[3, 0]);
    assert_eq!(r.fail, 0, "{}", r.message);
    assert!((r.x[0] - 0.5).abs() < 1e-8 && (r.x[1] - 0.25).abs() < 1e-4, "{:?}", r.x);
}

/// A quadratic whose box minimum has two coordinates at bounds.
#[test]
fn box_quadratic() {
    fn q(x: &[f64]) -> (f64, Vec<f64>) {
        let c = [3.0, -2.0, 0.5];
        let f = (0..3).map(|i| (x[i] - c[i]).powi(2)).sum();
        (f, (0..3).map(|i| 2.0 * (x[i] - c[i])).collect())
    }
    let r = run(q, &[0.0, 0.0, 0.0], &[-1.0, -1.0, -1.0], &[1.0, 1.0, 1.0], &[2, 2, 2]);
    assert_eq!(r.fail, 0, "{}", r.message);
    for (got, want) in r.x.iter().zip([1.0, -1.0, 0.5]) { assert!((got - want).abs() < 1e-8, "{:?}", r.x); }
    // the start is projected into the box
    let r = run(q, &[5.0, -5.0, 0.0], &[-1.0, -1.0, -1.0], &[1.0, 1.0, 1.0], &[2, 2, 2]);
    assert_eq!(r.x[0], 1.0);
    assert_eq!(r.x[1], -1.0);
}

#[test]
fn infeasible_box_is_an_error() {
    let r = run(rosen, &[0.0, 0.0], &[1.0, 0.0], &[0.0, 0.0], &[2, 0]);
    assert_eq!((r.fail, r.message.as_str()), (52, "ERROR: NO FEASIBLE SOLUTION"));
}
