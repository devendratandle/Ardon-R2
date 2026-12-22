//! R's `nlm`: the Dennis–Schnabel UNCMIN driver (`src/appl/uncmin.c`,
//! `optif9`) in the configuration R calls it with — line search (method 1),
//! the Hessian held as its Cholesky factor L and updated by factored BFGS
//! steps (`secfac` + `qrupdt`), forward-difference gradients switching to
//! central differences when a step fails, `optstp`'s stopping codes, and
//! `fdhess` for `hessian = TRUE`.
//!
//! Matrices are n x n column-major with the factor in the lower triangle,
//! as uncmin.c keeps them; loops and their order follow the C.

use r2_kernel::smath;
use crate::optim::Problem;

/// `nlm`'s controls, R's defaults from [`Settings::new`].
#[derive(Debug, Clone)]
pub struct Settings {
    pub typsize: Vec<f64>,
    pub fscale: f64,
    pub ndigit: i32,
    pub gradtol: f64,
    pub stepmax: f64,
    pub steptol: f64,
    pub iterlim: usize,
    /// check.analyticals: compare an analytic gradient with differences.
    pub check: bool,
}

impl Settings {
    /// R's defaults for a start `p` (stepmax = max(1000 sqrt(sum((p/typsize)^2)), 1000)).
    pub fn new(p: &[f64]) -> Self {
        let s: f64 = p.iter().map(|v| v * v).sum::<f64>().sqrt();
        Settings { typsize: vec![1.0; p.len()], fscale: 1.0, ndigit: 12, gradtol: 1e-6,
                   stepmax: (1000.0 * s).max(1000.0), steptol: 1e-6, iterlim: 100, check: true }
    }
}

/// What `nlm` returns.
#[derive(Debug, Clone)]
pub struct Minimum {
    pub minimum: f64,
    pub estimate: Vec<f64>,
    pub gradient: Vec<f64>,
    /// n x n column-major when asked for.
    pub hessian: Option<Vec<f64>>,
    pub code: i32,
    pub iterations: usize,
}

/// R's messages for uncmin's negative `msg`.
pub fn error_message(msg: i32) -> &'static str {
    match msg {
        -1 => "non-positive number of parameters in nlm",
        -2 => "nlm is inefficient for 1-d problems",
        -3 => "invalid gradient tolerance in nlm",
        -4 => "invalid iteration limit in nlm",
        -5 => "minimization function has no good digits in nlm",
        -6 => "no analytic gradient to check in nlm!",
        -7 => "no analytic Hessian to check in nlm!",
        -21 => "probable coding error in analytic gradient",
        -22 => "probable coding error in analytic Hessian",
        _ => "*** unknown error message in nlm()",
    }
}

#[inline] fn ix(i: usize, j: usize, n: usize) -> usize { i + j * n }

fn ddot(a: &[f64], b: &[f64]) -> f64 { let mut s = 0.0; for k in 0..a.len() { s += a[k] * b[k]; } s }

/// Reference-BLAS dnrm2 (scaled sum of squares).
fn dnrm2(x: &[f64]) -> f64 {
    let (mut scale, mut ssq) = (0.0_f64, 1.0_f64);
    for &v in x {
        if v != 0.0 {
            let a = v.abs();
            if scale < a { ssq = 1.0 + ssq * (scale / a) * (scale / a); scale = a; } else { ssq += (a / scale) * (a / scale); }
        }
    }
    scale * ssq.sqrt()
}

/// lltslv: solve (L L') x = b with L in the lower triangle (LINPACK dtrsl
/// jobs 00 then 10).
fn lltslv(a: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    x[0] /= a[ix(0, 0, n)];
    for j in 1..n {
        let t = -x[j - 1];
        for i in j..n { x[i] += t * a[ix(i, j - 1, n)]; }
        x[j] /= a[ix(j, j, n)];
    }
    x[n - 1] /= a[ix(n - 1, n - 1, n)];
    for jj in 2..=n {
        let j = n - jj;
        let mut s = 0.0;
        for k in 1..jj { s += a[ix(j + k, j, n)] * x[j + k]; }
        x[j] = (x[j] - s) / a[ix(j, j, n)];
    }
    x
}

fn qraux1(a: &mut [f64], n: usize, i: usize) {
    for j in i..n { a.swap(ix(i, j, n), ix(i + 1, j, n)); }
}

fn qraux2(a: &mut [f64], n: usize, i: usize, aa: f64, bb: f64) {
    let den = smath::hypot(aa, bb);
    let (c, s) = (aa / den, bb / den);
    for j in i..n {
        let (y, z) = (a[ix(i, j, n)], a[ix(i + 1, j, n)]);
        a[ix(i, j, n)] = c * y - s * z;
        a[ix(i + 1, j, n)] = s * y + c * z;
    }
}

/// qrupdt: R + u v' back to upper triangular by Jacobi rotations (R in
/// the upper triangle of a).
fn qrupdt(a: &mut [f64], n: usize, u: &mut [f64], v: &[f64]) {
    let mut k = n - 1;
    while k > 0 && u[k] == 0.0 { k -= 1; }
    if k > 0 {
        for i in (0..k).rev() {
            if u[i] == 0.0 {
                qraux1(a, n, i);
                u[i] = u[i + 1];
            } else {
                qraux2(a, n, i, u[i], -u[i + 1]);
                u[i] = smath::hypot(u[i], u[i + 1]);
            }
        }
    }
    for j in 0..n { a[ix(0, j, n)] += u[0] * v[j]; }
    for i in 0..k {
        if a[ix(i, i, n)] == 0.0 {
            qraux1(a, n, i);
        } else {
            let (t1, t2) = (a[ix(i, i, n)], -a[ix(i + 1, i, n)]);
            qraux2(a, n, i, t1, t2);
        }
    }
}

/// The objective as uncmin sees it: values, R's NA/Inf -> DBL_MAX rule.
struct Fcn<'a, P: Problem> { p: &'a mut P, warned: bool }

impl<P: Problem> Fcn<'_, P> {
    fn f(&mut self, x: &[f64]) -> Result<f64, P::Error> {
        let v = self.p.value(x)?;
        if v.is_finite() { return Ok(v); }
        self.warned = true;
        Ok(f64::MAX)
    }

    /// fstofd: forward differences, step sqrt(rnf) max(|x|, 1/sx).
    fn fstofd(&mut self, x: &mut [f64], f: f64, sx: &[f64], rnf: f64) -> Result<Vec<f64>, P::Error> {
        let n = x.len();
        let mut g = vec![0.0; n];
        for j in 0..n {
            let stepsz = rnf.sqrt() * x[j].abs().max(1.0 / sx[j]);
            let xt = x[j];
            x[j] = xt + stepsz;
            let fh = self.f(x)?;
            x[j] = xt;
            g[j] = (fh - f) / stepsz;
        }
        Ok(g)
    }

    /// fstocd: central differences, step rnf^(1/3) max(|x|, 1/sx).
    fn fstocd(&mut self, x: &mut [f64], sx: &[f64], rnf: f64) -> Result<Vec<f64>, P::Error> {
        let n = x.len();
        let mut g = vec![0.0; n];
        for i in 0..n {
            let xt = x[i];
            let stepi = smath::pow(rnf, 1.0 / 3.0) * xt.abs().max(1.0 / sx[i]);
            x[i] = xt + stepi;
            let fp = self.f(x)?;
            x[i] = xt - stepi;
            let fm = self.f(x)?;
            x[i] = xt;
            g[i] = (fp - fm) / (stepi * 2.0);
        }
        Ok(g)
    }

    fn analytic(&mut self, x: &[f64]) -> Option<Result<Vec<f64>, P::Error>> { self.p.gradient(x) }
}

/// lnsrch: backtracking line search with quadratic then cubic fits.
/// Returns (xpls, fpls, iretcd, mxtake).
#[allow(clippy::too_many_arguments)]
fn lnsrch<P: Problem>(fc: &mut Fcn<P>, x: &[f64], f: f64, g: &[f64], p: &mut [f64], stepmx: f64, steptl: f64, sx: &[f64])
    -> Result<(Vec<f64>, f64, i32, bool), P::Error> {
    let n = x.len();
    let mut t = 0.0;
    for i in 0..n { t += sx[i] * sx[i] * p[i] * p[i]; }
    let mut sln = t.sqrt();
    if sln > stepmx {
        let scl = stepmx / sln;
        for v in p.iter_mut() { *v *= scl; }
        sln = stepmx;
    }
    let slp = ddot(g, p);
    let mut rln: f64 = 0.0;
    for i in 0..n {
        let t = p[i].abs() / x[i].abs().max(1.0 / sx[i]);
        if rln < t { rln = t; }
    }
    let rmnlmb = steptl / rln;
    let mut lambda = 1.0;
    let mut firstback = true;
    let (mut pfpls, mut plmbda) = (0.0, 0.0);
    let mut xpls = vec![0.0; n];
    loop {
        for i in 0..n { xpls[i] = x[i] + lambda * p[i]; }
        let fpls = fc.f(&xpls)?;
        if fpls <= f + slp * 1e-4 * lambda {
            let mxtake = lambda == 1.0 && sln > stepmx * 0.99;
            return Ok((xpls, fpls, 0, mxtake));
        }
        if lambda < rmnlmb { return Ok((xpls, fpls, 1, false)); }
        if !fpls.is_finite() {
            lambda *= 0.1;
            firstback = true;
        } else {
            let tlmbda;
            if firstback {
                tlmbda = -lambda * slp / ((fpls - f - slp) * 2.0);
                firstback = false;
            } else {
                let t1 = fpls - f - lambda * slp;
                let t2 = pfpls - f - plmbda * slp;
                let t3 = 1.0 / (lambda - plmbda);
                let a3 = t3 * (t1 / (lambda * lambda) - t2 / (plmbda * plmbda));
                let b = t3 * (t2 * lambda / (plmbda * plmbda) - t1 * plmbda / (lambda * lambda));
                let disc = b * b - a3 * 3.0 * slp;
                let mut tl = if disc > b * b {
                    (-b + if a3 < 0.0 { -disc.sqrt() } else { disc.sqrt() }) / (a3 * 3.0)
                } else {
                    (-b + if a3 < 0.0 { disc.sqrt() } else { -disc.sqrt() }) / (a3 * 3.0)
                };
                if tl > lambda * 0.5 { tl = lambda * 0.5; }
                tlmbda = tl;
            }
            plmbda = lambda;
            pfpls = fpls;
            if tlmbda < lambda * 0.1 { lambda *= 0.1; } else { lambda = tlmbda; }
        }
    }
}

/// optstp: the stopping test. Returns itrmcd (0 = go on).
#[allow(clippy::too_many_arguments)]
fn optstp(xpls: &[f64], fpls: f64, gpls: &[f64], x: &[f64], itncnt: usize, icscmx: &mut i32, gradtl: f64,
          steptl: f64, sx: &[f64], fscale: f64, itnlim: usize, iretcd: i32, mxtake: bool) -> i32 {
    if iretcd == 1 { return 3; }
    let n = xpls.len();
    let d = fpls.abs().max(fscale);
    let mut rgx: f64 = 0.0;
    for i in 0..n {
        let r = gpls[i].abs() * xpls[i].abs().max(1.0 / sx[i]) / d;
        if rgx < r { rgx = r; }
    }
    if rgx <= gradtl { return 1; }
    if itncnt == 0 { return 0; }
    let mut rsx: f64 = 0.0;
    for i in 0..n {
        let r = (xpls[i] - x[i]).abs() / xpls[i].abs().max(1.0 / sx[i]);
        if rsx < r { rsx = r; }
    }
    if rsx <= steptl { return 2; }
    if itncnt < itnlim {
        if !mxtake { *icscmx = 0; return 0; }
        *icscmx += 1;
        if *icscmx < 5 { return 0; }
        return 5;
    }
    4
}

/// secfac: BFGS update of the Cholesky factor L (lower triangle of a).
#[allow(clippy::too_many_arguments)]
fn secfac(a: &mut [f64], n: usize, x: &[f64], g: &[f64], xpls: &[f64], gpls: &[f64], epsm: f64, itncnt: usize,
          rnf: f64, iagflg: i32) {
    let mut noupdt = itncnt == 1;
    let s: Vec<f64> = (0..n).map(|i| xpls[i] - x[i]).collect();
    let y: Vec<f64> = (0..n).map(|i| gpls[i] - g[i]).collect();
    let den1 = ddot(&s, &y);
    let (snorm2, ynrm2) = (dnrm2(&s), dnrm2(&y));
    if den1 < epsm.sqrt() * snorm2 * ynrm2 { return; }
    // u = L' s
    let mut u: Vec<f64> = (0..n).map(|i| { let mut t = 0.0; for k in i..n { t += a[ix(k, i, n)] * s[k]; } t }).collect();
    let mut den2 = ddot(&u, &u);
    let mut alp = (den1 / den2).sqrt();
    if noupdt {
        for j in 0..n {
            u[j] *= alp;
            for i in j..n { a[ix(i, j, n)] *= alp; }
        }
        noupdt = false;
        den2 = den1;
        alp = 1.0;
    }
    let _ = (noupdt, den2);
    // w = L u
    let mut w: Vec<f64> = (0..n).map(|i| { let mut t = 0.0; for j in 0..=i { t += a[ix(i, j, n)] * u[j]; } t }).collect();
    let reltol = if iagflg == 0 { rnf.sqrt() } else { rnf };
    let mut skpupd = true;
    let mut i = 0;
    while i < n && skpupd {
        skpupd = (y[i] - w[i]).abs() < reltol * g[i].abs().max(gpls[i].abs());
        i += 1;
    }
    if skpupd { return; }
    for i in 0..n { w[i] = y[i] - alp * w[i]; }
    alp /= den1;
    for v in u.iter_mut() { *v *= alp; }
    for i in 1..n {
        for j in 0..i {
            a[ix(j, i, n)] = a[ix(i, j, n)];
            a[ix(i, j, n)] = 0.0;
        }
    }
    qrupdt(a, n, &mut u, &w);
    for i in 1..n { for j in 0..i { a[ix(i, j, n)] = a[ix(j, i, n)]; } }
}

/// fdhess: the finite-difference Hessian R's nlm reports (n x n, symmetric).
fn fdhess<P: Problem>(fc: &mut Fcn<P>, x: &mut [f64], fval: f64, ndigit: i32, typx: &[f64]) -> Result<Vec<f64>, P::Error> {
    let n = x.len();
    let mut h = vec![0.0; n * n];
    let mut step = vec![0.0; n];
    let mut f = vec![0.0; n];
    let eta = smath::pow(10f64, -(ndigit as f64) / 3.0);
    for i in 0..n {
        step[i] = eta * x[i].max(typx[i]);
        if typx[i] < 0.0 { step[i] = -step[i]; }
        let t = x[i];
        x[i] += step[i];
        step[i] = x[i] - t;
        f[i] = fc.f(x)?;
        x[i] = t;
    }
    for i in 0..n {
        let ti = x[i];
        x[i] += step[i] * 2.0;
        let fii = fc.f(x)?;
        h[ix(i, i, n)] = ((fval - f[i]) + (fii - f[i])) / (step[i] * step[i]);
        x[i] = ti + step[i];
        for j in i + 1..n {
            let tj = x[j];
            x[j] += step[j];
            let fij = fc.f(x)?;
            h[ix(i, j, n)] = ((fval - f[i]) + (fij - f[j])) / (step[i] * step[j]);
            x[j] = tj;
        }
        x[i] = ti;
    }
    for i in 0..n { for j in 0..i { h[ix(i, j, n)] = h[ix(j, i, n)]; } }
    Ok(h)
}

/// `nlm(f, p, ...)`. `Err` carries the objective's own error; R's input
/// errors come back through `Problem::error` with R's messages. The bool is
/// whether an NA/Inf value was replaced (R's warning).
pub fn nlm<P: Problem>(prob: &mut P, p: &[f64], st: &Settings, hessian: bool) -> Result<(Minimum, bool), P::Error> {
    let n = p.len();
    let mut x = p.to_vec();
    let epsm = f64::EPSILON;
    // optchk
    if n == 0 { return Err(prob.error(error_message(-1).into())); }
    let mut typsiz = st.typsize.clone();
    for t in typsiz.iter_mut() { if *t == 0.0 { *t = 1.0 } else if *t < 0.0 { *t = -*t } }
    let sx: Vec<f64> = typsiz.iter().map(|t| 1.0 / t).collect();
    let mut stepmx = st.stepmax;
    if stepmx <= 0.0 {
        let mut s = 0.0;
        for i in 0..n { s += x[i] * x[i] * sx[i] * sx[i]; }
        stepmx = (s.sqrt() * 1e3).max(1e3);
    }
    let fscale = if st.fscale == 0.0 { 1.0 } else { st.fscale.abs() };
    if st.gradtol < 0.0 { return Err(prob.error(error_message(-3).into())); }
    if st.iterlim == 0 { return Err(prob.error(error_message(-4).into())); }
    if st.ndigit == 0 { return Err(prob.error(error_message(-5).into())); }
    let ndigit = if st.ndigit < 0 { (-smath::log10(epsm)) as i32 } else { st.ndigit };
    let rnf = smath::powi(10.0, -ndigit).max(epsm);
    let analtl = 1e-2_f64.max(rnf.sqrt());

    let mut fc = Fcn { p: prob, warned: false };
    let mut f = fc.f(&x)?;
    let mut iagflg: i32 = 0;
    let mut g = match fc.analytic(&x) {
        Some(gr) => {
            iagflg = 1;
            let gr = gr?;
            if st.check {
                // grdchk
                let wrk = fc.fstofd(&mut x, f, &sx, rnf)?;
                for i in 0..n {
                    let gs = f.abs().max(fscale) / x[i].abs().max(typsiz[i]);
                    if (gr[i] - wrk[i]).abs() > gr[i].abs().max(gs) * analtl {
                        return Err(fc.p.error(error_message(-21).into()));
                    }
                }
            }
            gr
        }
        None => fc.fstofd(&mut x, f, &sx, rnf)?,
    };
    let mut itncnt = 0usize;
    let mut icscmx = 0i32;
    let mut xpls = x.clone();
    let mut fpls = f;
    let mut gpls = g.clone();
    let mut itrmcd = optstp(&x, f, &g, &x, itncnt, &mut icscmx, st.gradtol, st.steptol, &sx, fscale, st.iterlim, 0, false);
    if itrmcd == 0 {
        // hsnint: L = diag(sx)
        let mut a = vec![0.0; n * n];
        for j in 0..n { a[ix(j, j, n)] = sx[j]; }
        loop {
            itncnt += 1;
            let (mut xp, mut fp, mut iretcd, mut mxtake);
            loop {
                // L105: Newton step from L L' p = -g, then the line search
                let neg: Vec<f64> = g.iter().map(|v| -v).collect();
                let mut pstep = lltslv(&a, n, &neg);
                let r = lnsrch(&mut fc, &x, f, &g, &mut pstep, stepmx, st.steptol, &sx)?;
                xp = r.0; fp = r.1; iretcd = r.2; mxtake = r.3;
                if iretcd == 1 && iagflg == 0 {
                    // no step found with forward differences: central ones
                    iagflg = -1;
                    g = fc.fstocd(&mut x, &sx, rnf)?;
                    continue;
                }
                break;
            }
            let gp = match iagflg {
                -1 => fc.fstocd(&mut xp, &sx, rnf)?,
                0 => fc.fstofd(&mut xp, fp, &sx, rnf)?,
                _ => match fc.analytic(&xp) { Some(gr) => gr?, None => fc.fstofd(&mut xp, fp, &sx, rnf)? },
            };
            itrmcd = optstp(&xp, fp, &gp, &x, itncnt, &mut icscmx, st.gradtol, st.steptol, &sx, fscale, st.iterlim, iretcd, mxtake);
            if itrmcd != 0 {
                if itrmcd == 3 {
                    xpls = x.clone(); fpls = f; gpls = g.clone();
                } else {
                    xpls = xp; fpls = fp; gpls = gp;
                }
                break;
            }
            secfac(&mut a, n, &x, &g, &xp, &gp, epsm, itncnt, rnf, iagflg);
            f = fp;
            x = xp;
            g = gp;
        }
    }
    let h = if hessian { Some(fdhess(&mut fc, &mut xpls.clone(), fpls, ndigit, &typsiz)?) } else { None };
    let warned = fc.warned;
    Ok((Minimum { minimum: fpls, estimate: xpls, gradient: gpls, hessian: h, code: itrmcd, iterations: itncnt }, warned))
}

#[cfg(test)]
mod tests;
