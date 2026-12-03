//! True minima and exact Hessians.

use super::*;

/// f with an optional analytic gradient; errors are plain strings.
struct Fun<F: FnMut(&[f64]) -> f64, G: FnMut(&[f64]) -> Vec<f64>> { f: F, g: Option<G> }

impl<F: FnMut(&[f64]) -> f64, G: FnMut(&[f64]) -> Vec<f64>> Problem for Fun<F, G> {
    type Error = String;
    fn value(&mut self, x: &[f64]) -> Result<f64, String> { Ok((self.f)(x)) }
    fn gradient(&mut self, x: &[f64]) -> Option<Result<Vec<f64>, String>> { self.g.as_mut().map(|g| Ok(g(x))) }
    fn error(&self, msg: String) -> String { msg }
}

fn rosen(x: &[f64]) -> f64 { 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2) }
fn rosen_gr(x: &[f64]) -> Vec<f64> {
    vec![-400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] * x[0])]
}
type NoGr = fn(&[f64]) -> Vec<f64>;

#[test]
fn nelder_mead_finds_quadratic_minimum() {
    let mut p = Fun::<_, NoGr> { f: |x: &[f64]| (x[0] - 3.0).powi(2) + 2.0 * (x[1] + 1.0).powi(2) + 5.0, g: None };
    let r = optim(&mut p, &[0.0, 0.0], Method::NelderMead, &Control::new(2, Method::NelderMead)).unwrap();
    assert_eq!(r.fail, 0);
    assert!((r.par[0] - 3.0).abs() < 1e-3 && (r.par[1] + 1.0).abs() < 1e-3, "{:?}", r.par);
    assert!((r.value - 5.0).abs() < 1e-6);
    assert!(r.grcount.is_none());
}

#[test]
fn bfgs_rosenbrock_with_and_without_gradient() {
    let mut p = Fun { f: rosen, g: Some(rosen_gr) };
    let r = optim(&mut p, &[-1.2, 1.0], Method::Bfgs, &Control::new(2, Method::Bfgs)).unwrap();
    assert_eq!(r.fail, 0);
    assert!((r.par[0] - 1.0).abs() < 1e-6 && (r.par[1] - 1.0).abs() < 1e-6, "{:?}", r.par);
    let mut p = Fun::<_, NoGr> { f: rosen, g: None };
    let r = optim(&mut p, &[-1.2, 1.0], Method::Bfgs, &Control::new(2, Method::Bfgs)).unwrap();
    assert!((r.par[0] - 1.0).abs() < 1e-3 && (r.par[1] - 1.0).abs() < 1e-3, "{:?}", r.par);
}

/// fnscale = -1 maximises; parscale rescales without moving the optimum.
#[test]
fn scaling_controls() {
    let mut p = Fun::<_, NoGr> { f: |x: &[f64]| -(x[0] - 2.0).powi(2) - (x[1] - 500.0).powi(2) / 1e4, g: None };
    let mut ctl = Control::new(2, Method::Bfgs);
    ctl.fnscale = -1.0;
    ctl.parscale = vec![1.0, 100.0];
    let r = optim(&mut p, &[0.0, 0.0], Method::Bfgs, &ctl).unwrap();
    assert!((r.par[0] - 2.0).abs() < 1e-4 && (r.par[1] - 500.0).abs() < 1e-2, "{:?}", r.par);
    assert!(r.value.abs() < 1e-8);
}

/// Rosenbrock's Hessian at (1, 1) is [[802, -400], [-400, 200]]; R's optimHess is a
/// central difference even with an analytic gradient (802.0004 in R).
#[test]
fn hessian_exact_and_from_differences() {
    let ctl = Control::new(2, Method::Bfgs);
    let mut p = Fun { f: rosen, g: Some(rosen_gr) };
    let h = optimhess(&mut p, &[1.0, 1.0], &ctl).unwrap();
    for (got, want) in h.iter().zip([802.0, -400.0, -400.0, 200.0]) { assert!((got - want).abs() < 1e-3, "{h:?}"); } // truncation ~ 2400 h^2 / 6
    let mut p = Fun::<_, NoGr> { f: rosen, g: None };
    let h = optimhess(&mut p, &[1.0, 1.0], &ctl).unwrap();
    for (got, want) in h.iter().zip([802.0, -400.0, -400.0, 200.0]) { assert!((got - want).abs() < 1e-3 * want.abs(), "{h:?}"); }
}

#[test]
fn bad_start_and_maxit() {
    let mut p = Fun::<_, NoGr> { f: |_: &[f64]| f64::NAN, g: None };
    let e = optim(&mut p, &[1.0], Method::Bfgs, &Control::new(1, Method::Bfgs)).unwrap_err();
    assert_eq!(e, "initial value in 'vmmin' is not finite");
    let mut p = Fun::<_, NoGr> { f: rosen, g: None };
    let mut ctl = Control::new(2, Method::NelderMead);
    ctl.maxit = 20;
    assert_eq!(optim(&mut p, &[-1.2, 1.0], Method::NelderMead, &ctl).unwrap().fail, 1);
}

/// CG on a convex quadratic reaches the minimum; an unknown type is R's error.
#[test]
fn conjugate_gradients() {
    for t in 1..=3 {
        let mut p = Fun::<_, NoGr> { f: |x: &[f64]| (x[0] - 1.0).powi(2) + 4.0 * (x[1] + 2.0).powi(2), g: None };
        let mut ctl = Control::new(2, Method::Cg);
        ctl.cg_type = t;
        ctl.maxit = 500;
        let r = optim(&mut p, &[3.0, 3.0], Method::Cg, &ctl).unwrap();
        assert!((r.par[0] - 1.0).abs() < 1e-3 && (r.par[1] + 2.0).abs() < 1e-3, "type {t}: {:?}", r.par);
    }
    let mut p = Fun::<_, NoGr> { f: rosen, g: None };
    let mut ctl = Control::new(2, Method::Cg);
    ctl.cg_type = 4;
    assert_eq!(optim(&mut p, &[0.0, 0.0], Method::Cg, &ctl).unwrap_err(), "unknown 'type' in \"CG\" method of 'optim'");
}

/// SANN with a small deterministic generator: it must improve on the start
/// and report R's counts (maxit, NA).
#[test]
fn simulated_annealing() {
    struct Q { s: u64 }
    impl Q {
        fn u(&mut self) -> f64 { self.s = self.s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((self.s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 }
    }
    impl Problem for Q {
        type Error = String;
        fn value(&mut self, x: &[f64]) -> Result<f64, String> { Ok((x[0] - 3.0).powi(2) + (x[1] + 1.0).powi(2)) }
        fn gradient(&mut self, _: &[f64]) -> Option<Result<Vec<f64>, String>> { None }
        fn error(&self, msg: String) -> String { msg }
        fn random(&mut self) -> Option<&mut dyn crate::random::RandomSource> { Some(self) }
    }
    impl crate::random::RandomSource for Q {
        fn unif_rand(&mut self) -> f64 { self.u() }
        fn norm_rand(&mut self) -> f64 { let (a, b) = (self.u(), self.u()); (-2.0 * a.ln()).sqrt() * (6.283185307179586 * b).cos() }
        fn exp_rand(&mut self) -> f64 { -self.u().ln() }
    }
    let mut p = Q { s: 42 };
    let r = optim(&mut p, &[0.0, 0.0], Method::Sann, &Control::new(2, Method::Sann)).unwrap();
    assert!(r.value < 0.05, "{:?} {}", r.par, r.value);
    assert_eq!((r.fncount, r.grcount, r.fail), (10000, None, 0));
}
