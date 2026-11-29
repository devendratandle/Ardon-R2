//! Brent's methods (R. P. Brent, *Algorithms for Minimization without
//! Derivatives*, 1973), in the form R uses: `zeroin` for a root
//! (bisection, secant and inverse quadratic interpolation; R's
//! `R_zeroin2`, behind `uniroot`) and `fmin` for a minimum (golden section
//! and parabolic interpolation; R's `Brent_fmin`, behind `optimize`).
//! The iteration and its tolerances follow R's so the results are R's.

/// The result of `zeroin`, as R's `uniroot` reports it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Zero {
    pub root: f64,
    /// Iterations used (`iter`).
    pub iter: usize,
    /// Estimated precision: the final bracket width (`estim.prec`);
    /// negative when `maxit` ran out first.
    pub prec: f64,
}

/// A root of `f` in [a, b], given f(a) and f(b) of opposite sign (or one
/// zero). `tol` is the absolute tolerance, `maxit` the iteration limit.
pub fn zeroin<E>(
    mut f: impl FnMut(f64) -> Result<f64, E>,
    ax: f64, bx: f64, fax: f64, fbx: f64, tol: f64, maxit: usize,
) -> Result<Zero, E> {
    let (mut a, mut b, mut fa, mut fb) = (ax, bx, fax, fbx);
    let (mut c, mut fc) = (a, fa);
    if fa == 0.0 { return Ok(Zero { root: a, iter: 0, prec: 0.0 }); }
    if fb == 0.0 { return Ok(Zero { root: b, iter: 0, prec: 0.0 }); }
    let mut left = maxit + 1;
    while left > 0 {
        left -= 1;
        let prev_step = b - a;
        if fc.abs() < fb.abs() {
            a = b; b = c; c = a;
            fa = fb; fb = fc; fc = fa;
        }
        let tol_act = 2.0 * f64::EPSILON * b.abs() + tol / 2.0;
        let mut new_step = (c - b) / 2.0;
        if new_step.abs() <= tol_act || fb == 0.0 {
            return Ok(Zero { root: b, iter: maxit + 1 - left - 1, prec: (c - b).abs() });
        }
        // Interpolate when the last step was large enough and helped.
        if prev_step.abs() >= tol_act && fa.abs() > fb.abs() {
            let cb = c - b;
            let (mut p, mut q);
            if a == c {
                // linear (secant)
                let t1 = fb / fa;
                p = cb * t1;
                q = 1.0 - t1;
            } else {
                // inverse quadratic
                let qq = fa / fc;
                let t1 = fb / fc;
                let t2 = fb / fa;
                p = t2 * (cb * qq * (qq - t1) - (b - a) * (t1 - 1.0));
                q = (qq - 1.0) * (t1 - 1.0) * (t2 - 1.0);
            }
            if p > 0.0 { q = -q; } else { p = -p; }
            if p < 0.75 * cb * q - (tol_act * q).abs() / 2.0 && p < (prev_step * q / 2.0).abs() {
                new_step = p / q;
            }
        }
        if new_step.abs() < tol_act { new_step = if new_step > 0.0 { tol_act } else { -tol_act }; }
        a = b;
        fa = fb;
        b += new_step;
        fb = f(b)?;
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
        }
    }
    Ok(Zero { root: b, iter: maxit, prec: -1.0 })
}

/// The x in [ax, bx] that minimises `f`, to tolerance `tol`.
pub fn fmin<E>(mut f: impl FnMut(f64) -> Result<f64, E>, ax: f64, bx: f64, tol: f64) -> Result<f64, E> {
    let c = (3.0 - 5f64.sqrt()) * 0.5; // squared inverse golden ratio
    let eps = f64::EPSILON.sqrt();
    let (mut a, mut b) = (ax, bx);
    let mut v = a + c * (b - a);
    let (mut w, mut x) = (v, v);
    let (mut d, mut e) = (0.0f64, 0.0f64);
    let mut fx = f(x)?;
    let (mut fv, mut fw) = (fx, fx);
    let tol3 = tol / 3.0;
    loop {
        let xm = (a + b) * 0.5;
        let tol1 = eps * x.abs() + tol3;
        let t2 = tol1 * 2.0;
        if (x - xm).abs() <= t2 - (b - a) * 0.5 { break; }
        let (mut p, mut q, mut r) = (0.0, 0.0, 0.0);
        if e.abs() > tol1 {
            // fit a parabola
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = (q - r) * 2.0;
            if q > 0.0 { p = -p; } else { q = -q; }
            r = e;
            e = d;
        }
        let u;
        if p.abs() >= (q * 0.5 * r).abs() || p <= q * (a - x) || p >= q * (b - x) {
            // golden-section step
            e = if x < xm { b - x } else { a - x };
            d = c * e;
        } else {
            // parabolic-interpolation step; f not evaluated too near a or b
            d = p / q;
            let uu = x + d;
            if uu - a < t2 || b - uu < t2 { d = if x >= xm { -tol1 } else { tol1 }; }
        }
        // f not evaluated too near x
        u = if d.abs() >= tol1 { x + d } else if d > 0.0 { x + tol1 } else { x - tol1 };
        let fu = f(u)?;
        if fu <= fx {
            if u < x { b = x; } else { a = x; }
            v = w; w = x; x = u;
            fv = fw; fw = fx; fx = fu;
        } else {
            if u < x { a = u; } else { b = u; }
            if fu <= fw || w == x {
                v = w; fv = fw;
                w = u; fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u; fv = fu;
            }
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    type R = Result<f64, ()>;

    #[test]
    fn zeroin_cube_root() {
        let f = |x: f64| -> R { Ok(x * x * x - 2.0) };
        let z = zeroin(f, 0.0, 2.0, -2.0, 6.0, 1e-12, 1000).unwrap();
        assert!((z.root - 2f64.cbrt()).abs() < 1e-11, "{z:?}");
        assert!(z.prec >= 0.0);
    }

    #[test]
    fn zeroin_endpoint_and_error() {
        let z = zeroin(|x: f64| -> R { Ok(x) }, 0.0, 1.0, 0.0, 1.0, 1e-8, 100).unwrap();
        assert_eq!((z.root, z.iter), (0.0, 0));
        let r: Result<Zero, &str> = zeroin(|_| Err("boom"), 0.0, 1.0, -1.0, 1.0, 1e-8, 100);
        assert_eq!(r, Err("boom"));
    }

    #[test]
    fn fmin_quadratic_and_cosine() {
        let x = fmin(|x: f64| -> R { Ok((x - 1.0 / 3.0).powi(2)) }, 0.0, 1.0, 1e-10).unwrap();
        assert!((x - 1.0 / 3.0).abs() < 1e-8);
        let x = fmin(|x: f64| -> R { Ok(x.cos()) }, 2.0, 5.0, 1e-10).unwrap();
        assert!((x - std::f64::consts::PI).abs() < 1e-8);
    }
}
