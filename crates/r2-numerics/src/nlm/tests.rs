//! True minima, R's codes, the analytic-gradient check.

use super::*;

struct F<V: FnMut(&[f64]) -> f64> { v: V, g: Option<fn(&[f64]) -> Vec<f64>> }

impl<V: FnMut(&[f64]) -> f64> Problem for F<V> {
    type Error = String;
    fn value(&mut self, x: &[f64]) -> Result<f64, String> { Ok((self.v)(x)) }
    fn gradient(&mut self, x: &[f64]) -> Option<Result<Vec<f64>, String>> { self.g.map(|g| Ok(g(x))) }
    fn error(&self, m: String) -> String { m }
}

fn rosen(x: &[f64]) -> f64 { 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2) }
fn rosen_gr(x: &[f64]) -> Vec<f64> { vec![-400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] * x[0])] }

#[test]
fn quadratic_and_rosenbrock() {
    let mut p = F { v: |x: &[f64]| (x[0] - 3.0).powi(2) + 2.0 * (x[1] + 1.0).powi(2), g: None };
    let (r, _) = nlm(&mut p, &[0.0, 0.0], &Settings::new(&[0.0, 0.0]), true).unwrap();
    assert!((r.estimate[0] - 3.0).abs() < 1e-5 && (r.estimate[1] + 1.0).abs() < 1e-5, "{:?}", r.estimate);
    assert!(r.code == 1 || r.code == 2, "code {}", r.code);
    let h = r.hessian.unwrap();
    assert!((h[0] - 2.0).abs() < 1e-3 && (h[3] - 4.0).abs() < 1e-3 && h[1].abs() < 1e-3, "{h:?}");
    let mut p = F { v: rosen, g: Some(rosen_gr) };
    let (r, _) = nlm(&mut p, &[-1.2, 1.0], &Settings::new(&[-1.2, 1.0]), false).unwrap();
    assert!((r.estimate[0] - 1.0).abs() < 1e-4 && (r.estimate[1] - 1.0).abs() < 1e-4, "{:?} {}", r.estimate, r.code);
}

#[test]
fn wrong_gradient_and_bad_values() {
    let mut p = F { v: rosen, g: Some(|_| vec![1.0, 1.0]) };
    let e = nlm(&mut p, &[-1.2, 1.0], &Settings::new(&[-1.2, 1.0]), false).unwrap_err();
    assert_eq!(e, "probable coding error in analytic gradient");
    // a non-finite value is replaced by DBL_MAX (R warns) and the search goes on
    let mut p = F { v: |x: &[f64]| if x[0] > 5.0 { f64::NAN } else { (x[0] - 1.0).powi(2) }, g: None };
    let (r, _) = nlm(&mut p, &[0.0], &Settings::new(&[0.0]), false).unwrap();
    assert!((r.estimate[0] - 1.0).abs() < 1e-5, "{:?}", r.estimate);
}
