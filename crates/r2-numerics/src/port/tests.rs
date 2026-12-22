//! nlminb against R 4.5.3: par, objective, iterations and evaluation counts
//! must be identical (values written by R with %.17g).

use super::*;

struct F<V: FnMut(&[f64]) -> f64, G: FnMut(&[f64]) -> Vec<f64>> { v: V, g: Option<G> }

impl<V: FnMut(&[f64]) -> f64, G: FnMut(&[f64]) -> Vec<f64>> Objective for F<V, G> {
    type Error = String;
    fn value(&mut self, x: &[f64]) -> Result<f64, String> { Ok((self.v)(x)) }
    fn gradient(&mut self, x: &[f64]) -> Result<Vec<f64>, String> { Ok((self.g.as_mut().unwrap())(x)) }
    fn has_gradient(&self) -> bool { self.g.is_some() }
    fn error(&self, msg: String) -> String { msg }
    fn warning(&mut self, _: &str) {}
}

type NoG = fn(&[f64]) -> Vec<f64>;

fn rosen(x: &[f64]) -> f64 { 100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2) }
fn rosg(x: &[f64]) -> Vec<f64> {
    vec![-400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] * x[0])]
}
fn quad3(x: &[f64]) -> f64 { (x[0] - 3.0).powi(2) * 1.0 + (x[1] + 1.0).powi(2) * 2.0 + (x[2] - 2.0).powi(2) * 5.0 + 7.0 }

#[track_caller]
fn check(r: &Outcome, par: &[f64], obj: f64, code: i32, iters: i32, evals: (i32, i32)) {
    assert_eq!(r.par, par, "par");
    assert_eq!(r.objective.to_bits(), obj.to_bits(), "objective {} vs {}", r.objective, obj);
    assert_eq!((r.code, r.iterations, r.f_evals, r.g_evals), (code, iters, evals.0, evals.1), "code/iterations/evaluations");
}

fn run<V: FnMut(&[f64]) -> f64>(v: V, g: Option<NoG>, start: &[f64], scale: &[f64], c: &Control) -> Outcome {
    let mut p = F { v, g };
    nlminb(&mut p, start, scale, c, None).unwrap()
}

#[test]
fn rosenbrock_finite_differences() {
    let r = run(rosen, None, &[-1.2, 1.0], &[1.0, 1.0], &Control::default());
    check(&r, &[0.99999999989047306, 0.99999999978265142], 1.2286956942501648e-20, 3, 35, (45, 74));
    assert_eq!(r.message(), Message::Text("X-convergence (3)".into()));
}

#[test]
fn rosenbrock_gradient() {
    let r = run(rosen, Some(rosg), &[-1.2, 1.0], &[1.0, 1.0], &Control::default());
    check(&r, &[0.99999999998645439, 0.99999999997134126], 4.2919663940879664e-22, 3, 35, (43, 36));
}

#[test]
fn quadratic_and_scale() {
    let r = run(quad3, None, &[0.0; 3], &[1.0; 3], &Control::default());
    check(&r, &[2.9999999846492651, -1.0000000179345305, 2.0000000093721888], 7.0000000000000009, 4, 10, (12, 40));
    let r = run(quad3, None, &[0.0; 3], &[1.0, 10.0, 0.1], &Control::default());
    check(&r, &[3.0000000297014142, -0.99999997393792917, 2.0000000195560874], 7.0000000000000044, 4, 13, (18, 50));
}

#[test]
fn limits() {
    let c = Control { iter_max: Some(5), ..Control::default() };
    let r = run(rosen, None, &[-1.2, 1.0], &[1.0, 1.0], &c);
    check(&r, &[-0.59653498760592183, 0.3121485003134824], 2.7399409620933457, 10, 5, (9, 12));
    let c = Control { eval_max: Some(10), ..Control::default() };
    let r = run(rosen, Some(rosg), &[-1.2, 1.0], &[1.0, 1.0], &c);
    check(&r, &[-0.51226659457324242, 0.21938315346058682], 2.4721419979677353, 9, 7, (10, 7));
}

#[test]
fn controls() {
    let c = Control { rel_tol: Some(1e-4), ..Control::default() };
    let r = run(rosen, None, &[-1.2, 1.0], &[1.0, 1.0], &c);
    check(&r, &[0.99999999989047306, 0.99999999978265142], 1.2286956942501648e-20, 3, 35, (45, 74));
    let c = Control { rel_tol: Some(2.0), ..Control::default() };
    let r = run(rosen, None, &[-1.2, 1.0], &[1.0, 1.0], &c);
    check(&r, &[-1.2, 1.0], 0.0, 32, 0, (0, 0));
    assert_eq!(r.convergence(), 1);
    assert_eq!(r.message(), Message::Control("rel.tol", 2.0));
}

#[test]
fn one_dimension() {
    let r = run(|x: &[f64]| x[0].exp() - 2.0 * x[0], None, &[2.0], &[1.0], &Control::default());
    check(&r, &[0.69314717697958339], 0.61370563888010943, 4, 7, (8, 10));
}

/// An objective with gradient and Hessian functions.
struct H<V: FnMut(&[f64]) -> f64> { v: V, g: fn(&[f64]) -> Vec<f64>, h: Option<fn(&[f64]) -> Vec<f64>> }

impl<V: FnMut(&[f64]) -> f64> Objective for H<V> {
    type Error = String;
    fn value(&mut self, x: &[f64]) -> Result<f64, String> { Ok((self.v)(x)) }
    fn gradient(&mut self, x: &[f64]) -> Result<Vec<f64>, String> { Ok((self.g)(x)) }
    fn hessian(&mut self, x: &[f64]) -> Result<Vec<f64>, String> { Ok((self.h.unwrap())(x)) }
    fn has_gradient(&self) -> bool { true }
    fn has_hessian(&self) -> bool { self.h.is_some() }
    fn error(&self, msg: String) -> String { msg }
    fn warning(&mut self, _: &str) {}
}

fn rosh(x: &[f64]) -> Vec<f64> {
    vec![1200.0 * x[0].powi(2) - 400.0 * x[1] + 2.0, -400.0 * x[0], -400.0 * x[0], 200.0]
}
fn indef(p: &[f64]) -> f64 { p[0] * p[0] * p[0] * p[0] - 3.0 * p[0].powi(2) + p[1].powi(2) + p[0] * p[1] }
fn indef_g(p: &[f64]) -> Vec<f64> { vec![4.0 * (p[0] * p[0] * p[0]) - 6.0 * p[0] + p[1], 2.0 * p[1] + p[0]] }
fn indef_h(p: &[f64]) -> Vec<f64> { vec![12.0 * p[0].powi(2) - 6.0, 1.0, 1.0, 2.0] }

fn run_h(v: fn(&[f64]) -> f64, g: fn(&[f64]) -> Vec<f64>, h: Option<fn(&[f64]) -> Vec<f64>>,
         start: &[f64], scale: &[f64]) -> Outcome {
    nlminb(&mut H { v, g, h }, start, scale, &Control::default(), None).unwrap()
}

#[test]
fn hessian_rosenbrock() {
    let r = run_h(rosen, rosg, Some(rosh), &[-1.2, 1.0], &[1.0, 1.0]);
    check(&r, &[1.0, 1.0], 0.0, 3, 25, (33, 26));
    let r = run_h(rosen, rosg, Some(rosh), &[3.0, -4.0], &[1.0, 1.0]);
    check(&r, &[1.0, 1.0], 0.0, 3, 7, (8, 8));
    let r = run_h(rosen, rosg, Some(rosh), &[-1.2, 1.0], &[2.0, 0.5]);
    check(&r, &[0.99999999999999545, 0.99999999999999056], 3.1813281193366117e-29, 3, 23, (27, 24));
}

#[test]
fn hessian_indefinite_start() {
    let r = run_h(indef, indef_g, Some(indef_h), &[0.1, 0.2], &[1.0, 1.0]);
    check(&r, &[1.2747548784007035, -0.63737743920035173], -2.640625, 4, 6, (8, 7));
    let r = run_h(indef, indef_g, None, &[0.1, 0.2], &[1.0, 1.0]);
    check(&r, &[1.2747548783728757, -0.63737743920476198], -2.640625, 4, 10, (14, 11));
}

fn qg(x: &[f64]) -> Vec<f64> { vec![2.0 * (x[0] - 3.0), 4.0 * (x[1] + 1.0), 10.0 * (x[2] - 2.0)] }
fn qh(_: &[f64]) -> Vec<f64> { vec![2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 10.0] }

/// Run with bounds: objective, optional gradient, optional Hessian.
fn run_b(v: fn(&[f64]) -> f64, g: Option<fn(&[f64]) -> Vec<f64>>, h: Option<fn(&[f64]) -> Vec<f64>>,
         start: &[f64], lo: &[f64], up: &[f64]) -> Outcome {
    let scale = vec![1.0; start.len()];
    match g {
        None => nlminb(&mut F { v, g: None::<NoG> }, start, &scale, &Control::default(), Some((lo, up))),
        Some(g) => nlminb(&mut H { v, g, h }, start, &scale, &Control::default(), Some((lo, up))),
    }.unwrap()
}

#[test]
fn bounds_active() {
    let (lo, up) = ([-2.0, 1.5], [0.5, 3.0]);
    let r = run_b(rosen, None, None, &[-1.2, 1.0], &lo, &up);
    check(&r, &[-1.2210262420587452, 1.5], 4.9412293179891851, 5, 4, (7, 12));
    let r = run_b(rosen, Some(rosg), None, &[-1.2, 1.0], &lo, &up);
    check(&r, &[-1.2210262421064997, 1.5], 4.9412293179891842, 5, 4, (7, 5));
    let r = run_b(rosen, Some(rosg), Some(rosh), &[-1.2, 1.0], &lo, &up);
    check(&r, &[-1.2210262421072933, 1.5], 4.9412293179891869, 4, 3, (4, 4));
}

#[test]
fn bounds_inactive() {
    let (lo, up) = ([-5.0, -5.0], [5.0, 5.0]);
    let r = run_b(rosen, None, None, &[-1.2, 1.0], &lo, &up);
    // R 4.6.2 (R <= 4.5 differs here: its build zeroed DRMNGB's H*step, PR#19086)
    check(&r, &[1.0000000001375855, 1.0000000002726261], 1.9577397200799544e-20, 3, 37, (45, 78));
    let r = run_b(rosen, Some(rosg), None, &[-1.2, 1.0], &lo, &up);
    check(&r, &[1.0000000000185751, 1.0000000000411859], 1.973691603082147e-21, 3, 35, (44, 36));
    let r = run_b(rosen, Some(rosg), Some(rosh), &[-1.2, 1.0], &lo, &up);
    check(&r, &[1.0, 1.0], 0.0, 3, 24, (30, 25));
}

#[test]
fn bounds_three_dimensions() {
    let inf = f64::INFINITY;
    let (lo, up) = ([-inf, 0.0, 0.0], [2.0, inf, 1.0]);
    let r = run_b(quad3, None, None, &[0.0; 3], &lo, &up);
    check(&r, &[2.0, 0.0, 1.0], 15.0, 5, 2, (4, 6));
    let r = run_b(quad3, Some(qg), None, &[0.0; 3], &lo, &up);
    check(&r, &[2.0, 0.0, 1.0], 15.0, 5, 2, (4, 2));
    let r = run_b(quad3, Some(qg), Some(qh), &[0.0; 3], &lo, &up);
    check(&r, &[2.0, 0.0, 0.99999999999999989], 15.0, 3, 2, (4, 2));
    let r = run_b(quad3, None, None, &[10.0, 0.0, 0.0], &lo, &up);
    check(&r, &[2.0, 0.0, 1.0], 15.0, 5, 2, (3, 6));
    let r = run_b(quad3, None, None, &[1.0, 0.5, 0.0], &[1.0, -inf, -inf], &[1.0, inf, inf]);
    check(&r, &[1.0, -1.0000009186597525, 2.0000003565539703], 11.000000000002323, 4, 5, (8, 10));
    let r = run_b(quad3, None, None, &[0.0; 3], &[1.0, 0.0, 0.0], &[0.0, 1.0, 1.0]);
    check(&r, &[0.0, 0.0, 0.0], 0.0, 82, 0, (1, 1));
    assert_eq!(r.message(), Message::Text("See PORT documentation.  Code (82)".into()));
}
