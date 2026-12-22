//! R's general-purpose optimisers (`src/appl/optim.c`), the block behind
//! `optim()` and `optimHess()`: Nelder–Mead (`nmmin`), BFGS (`vmmin`), the
//! finite-difference gradient and Hessian R uses when no gradient is given,
//! and R's `parscale` / `fnscale` scaling around all of them.
//!
//! The code follows R's C line for line (same loop order, same tests), so
//! the iterates, counts and results are R's, not just near them.
use r2_kernel::smath;

/// The objective as the caller sees it: values at UNSCALED parameters.
pub trait Problem {
    type Error;
    /// fn(x).
    fn value(&mut self, x: &[f64]) -> Result<f64, Self::Error>;
    /// The analytic gradient at x, or `None` for R's finite differences.
    fn gradient(&mut self, x: &[f64]) -> Option<Result<Vec<f64>, Self::Error>>;
    /// Build the caller's error from one of R's messages.
    fn error(&self, msg: String) -> Self::Error;
    /// The random stream a drawing method (SANN) uses; None: it cannot run.
    fn random(&mut self) -> Option<&mut dyn crate::random::RandomSource> { None }
    /// Whether `gradient` gives Some (without calling it).
    fn has_gradient(&self) -> bool { false }
}

/// `optim`'s `control`, with R's defaults from [`Control::new`].
#[derive(Debug, Clone)]
pub struct Control {
    pub fnscale: f64,
    pub parscale: Vec<f64>,
    pub ndeps: Vec<f64>,
    pub maxit: usize,
    pub abstol: f64,
    pub reltol: f64,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    /// CG update: 1 Fletcher-Reeves, 2 Polak-Ribiere, 3 Beale-Sorenson.
    pub cg_type: i32,
    /// L-BFGS-B: memory, factr, pgtol, and the bounds (unscaled; +-Inf free).
    pub lmm: usize,
    pub factr: f64,
    pub pgtol: f64,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    /// SANN: evaluations per temperature and the starting temperature.
    pub tmax: usize,
    pub temp: f64,
}

impl Control {
    /// R's defaults for `n` parameters and the given method.
    pub fn new(n: usize, method: Method) -> Self {
        Control {
            fnscale: 1.0,
            parscale: vec![1.0; n],
            ndeps: vec![1e-3; n],
            maxit: match method { Method::NelderMead => 500, Method::Sann => 10000, _ => 100 },
            abstol: f64::NEG_INFINITY,
            reltol: f64::EPSILON.sqrt(),
            alpha: 1.0,
            beta: 0.5,
            gamma: 2.0,
            cg_type: 1,
            lmm: 5,
            factr: 1e7,
            pgtol: 0.0,
            lower: vec![f64::NEG_INFINITY; n],
            upper: vec![f64::INFINITY; n],
            tmax: 10,
            temp: 10.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method { NelderMead, Bfgs, Cg, Lbfgsb, Sann }

/// What `optim` returns: `par`, `value`, `counts` and `convergence`.
#[derive(Debug, Clone)]
pub struct Optimum {
    pub par: Vec<f64>,
    pub value: f64,
    pub fncount: usize,
    /// `None` is R's NA (Nelder–Mead counts no gradients).
    pub grcount: Option<usize>,
    /// 0 converged, 1 maxit reached, 10 Nelder–Mead degenerate.
    pub fail: i32,
    /// L-BFGS-B's message (R's `$message`); `None` is R's NULL.
    pub message: Option<String>,
}

/// R's `fminfn` / `fmingr`: the problem seen at scaled parameters
/// q = x / parscale, with values divided by fnscale.
struct Scaled<'a, P: Problem> {
    p: &'a mut P,
    ctl: &'a Control,
    /// R's OS->usebounds: only L-BFGS-B cuts difference steps at bounds.
    usebounds: bool,
}

impl<P: Problem> Scaled<'_, P> {
    fn unscale(&self, q: &[f64]) -> Vec<f64> { q.iter().zip(&self.ctl.parscale).map(|(a, s)| a * s).collect() }

    fn f(&mut self, q: &[f64]) -> Result<f64, P::Error> {
        let x = self.unscale(q);
        Ok(self.p.value(&x)? / self.ctl.fnscale)
    }

    fn gr(&mut self, q: &[f64], df: &mut [f64]) -> Result<(), P::Error> {
        let n = q.len();
        let mut x = self.unscale(q);
        if let Some(g) = self.p.gradient(&x) {
            let g = g?;
            if g.len() != n { return Err(self.p.error(format!("gradient in optim evaluated to length {} not {}", g.len(), n))); }
            for i in 0..n { df[i] = g[i] * self.ctl.parscale[i] / self.ctl.fnscale; }
            return Ok(());
        }
        // Central differences, step ndeps on the scaled parameter; under
        // L-BFGS-B a step is cut back to the (scaled) bound, as R does.
        for i in 0..n {
            let (mut eps, mut epsused) = (self.ctl.ndeps[i], self.ctl.ndeps[i]);
            let mut hi = q[i] + eps;
            let mut lo = q[i] - eps;
            if self.usebounds {
                let (lb, ub) = (self.ctl.lower[i] / self.ctl.parscale[i], self.ctl.upper[i] / self.ctl.parscale[i]);
                if hi > ub { hi = ub; epsused = hi - q[i]; }
                if lo < lb { lo = lb; eps = q[i] - lo; }
            }
            x[i] = hi * self.ctl.parscale[i];
            let val1 = self.p.value(&x)? / self.ctl.fnscale;
            x[i] = lo * self.ctl.parscale[i];
            let val2 = self.p.value(&x)? / self.ctl.fnscale;
            df[i] = (val1 - val2) / (epsused + eps);
            if !df[i].is_finite() { return Err(self.p.error(format!("non-finite finite-difference value [{}]", i + 1))); }
            x[i] = q[i] * self.ctl.parscale[i];
        }
        Ok(())
    }
}

/// Nelder–Mead's stand-in for a non-finite value.
const BIG: f64 = 1.0e35;

/// `nmmin`: returns (x, fmin, fail, fncount) on the scaled problem.
fn nmmin<P: Problem>(s: &mut Scaled<P>, bvec: &mut [f64], ctl: &Control) -> Result<(Vec<f64>, f64, i32, usize), P::Error> {
    let n = bvec.len();
    let (alpha, bet, gamm) = (ctl.alpha, ctl.beta, ctl.gamma);
    let maxit = ctl.maxit;
    if maxit == 0 { let f = s.f(bvec)?; return Ok((bvec.to_vec(), f, 0, 0)); }
    let n1 = n + 1;
    let c = n + 2;
    // P[i][j]: rows 0..n are coordinates, row n the value; columns are vertices.
    let mut p = vec![vec![0.0; n + 2]; n + 1];
    let mut f = s.f(bvec)?;
    if !f.is_finite() { return Err(s.p.error("function cannot be evaluated at initial parameters".into())); }
    let mut funcount = 1;
    let convtol = ctl.reltol * (f.abs() + ctl.reltol);
    p[n1 - 1][0] = f;
    for i in 0..n { p[i][0] = bvec[i]; }
    let mut l = 1;
    let mut size = 0.0;
    let mut step = 0.0;
    for &b in bvec.iter() { if 0.1 * b.abs() > step { step = 0.1 * b.abs(); } }
    if step == 0.0 { step = 0.1; }
    for j in 2..=n1 {
        for i in 0..n { p[i][j - 1] = bvec[i]; }
        let mut trystep = step;
        while p[j - 2][j - 1] == bvec[j - 2] {
            p[j - 2][j - 1] = bvec[j - 2] + trystep;
            trystep *= 10.0;
        }
        size += trystep;
    }
    let mut oldsize = size;
    let mut calcvert = true;
    let mut fail = 0;
    loop {
        if calcvert {
            for j in 0..n1 {
                if j + 1 != l {
                    for i in 0..n { bvec[i] = p[i][j]; }
                    f = s.f(bvec)?;
                    if !f.is_finite() { f = BIG; }
                    funcount += 1;
                    p[n1 - 1][j] = f;
                }
            }
            calcvert = false;
        }
        let mut vl = p[n1 - 1][l - 1];
        let mut vh = vl;
        let mut h = l;
        for j in 1..=n1 {
            if j != l {
                let f = p[n1 - 1][j - 1];
                if f < vl { l = j; vl = f; }
                if f > vh { h = j; vh = f; }
            }
        }
        if vh <= vl + convtol || vl <= ctl.abstol { break; }

        for i in 0..n {
            let mut temp = -p[i][h - 1];
            for j in 0..n1 { temp += p[i][j]; }
            p[i][c - 1] = temp / n as f64;
        }
        for i in 0..n { bvec[i] = (1.0 + alpha) * p[i][c - 1] - alpha * p[i][h - 1]; }
        f = s.f(bvec)?;
        if !f.is_finite() { f = BIG; }
        funcount += 1;
        let vr = f;
        if vr < vl {
            p[n1 - 1][c - 1] = f;
            for i in 0..n {
                let f = gamm * bvec[i] + (1.0 - gamm) * p[i][c - 1];
                p[i][c - 1] = bvec[i];
                bvec[i] = f;
            }
            f = s.f(bvec)?;
            if !f.is_finite() { f = BIG; }
            funcount += 1;
            if f < vr {
                for i in 0..n { p[i][h - 1] = bvec[i]; }
                p[n1 - 1][h - 1] = f;
            } else {
                for i in 0..n { p[i][h - 1] = p[i][c - 1]; }
                p[n1 - 1][h - 1] = vr;
            }
        } else {
            if vr < vh {
                for i in 0..n { p[i][h - 1] = bvec[i]; }
                p[n1 - 1][h - 1] = vr;
            }
            for i in 0..n { bvec[i] = (1.0 - bet) * p[i][h - 1] + bet * p[i][c - 1]; }
            f = s.f(bvec)?;
            if !f.is_finite() { f = BIG; }
            funcount += 1;
            if f < p[n1 - 1][h - 1] {
                for i in 0..n { p[i][h - 1] = bvec[i]; }
                p[n1 - 1][h - 1] = f;
            } else if vr >= vh {
                // shrink towards the lowest vertex
                calcvert = true;
                size = 0.0;
                for j in 0..n1 {
                    if j + 1 != l {
                        for i in 0..n {
                            p[i][j] = bet * (p[i][j] - p[i][l - 1]) + p[i][l - 1];
                            size += (p[i][j] - p[i][l - 1]).abs();
                        }
                    }
                }
                if size < oldsize {
                    oldsize = size;
                } else {
                    fail = 10;
                    break;
                }
            }
        }
        if funcount > maxit { break; }
    }
    let x: Vec<f64> = (0..n).map(|i| p[i][l - 1]).collect();
    if funcount > maxit { fail = 1; }
    Ok((x, p[n1 - 1][l - 1], fail, funcount))
}

const STEPREDN: f64 = 0.2;
const ACCTOL: f64 = 0.0001;
const RELTEST: f64 = 10.0;

/// `vmmin` (BFGS with R's backtracking): returns (fmin, fail, fncount,
/// grcount); `b` ends at the minimum.
fn vmmin<P: Problem>(s: &mut Scaled<P>, b: &mut [f64], ctl: &Control) -> Result<(f64, i32, usize, usize), P::Error> {
    let n = b.len();
    let maxit = ctl.maxit;
    if maxit == 0 { let f = s.f(b)?; return Ok((f, 0, 0, 0)); }
    let mut g = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut x = vec![0.0; n];
    let mut c = vec![0.0; n];
    // lower triangle, B[i][j] for j <= i
    let mut bm = vec![vec![0.0; n]; n];
    let mut f = s.f(b)?;
    if !f.is_finite() { return Err(s.p.error("initial value in 'vmmin' is not finite".into())); }
    let mut fmin = f;
    let mut funcount = 1;
    let mut gradcount = 1;
    s.gr(b, &mut g)?;
    let mut iter = 1;
    let mut ilast = gradcount;
    let mut count;
    loop {
        if ilast == gradcount {
            for i in 0..n {
                for j in 0..i { bm[i][j] = 0.0; }
                bm[i][i] = 1.0;
            }
        }
        for i in 0..n {
            x[i] = b[i];
            c[i] = g[i];
        }
        let mut gradproj = 0.0;
        for i in 0..n {
            let mut s_ = 0.0;
            for j in 0..=i { s_ -= bm[i][j] * g[j]; }
            for j in i + 1..n { s_ -= bm[j][i] * g[j]; }
            t[i] = s_;
            gradproj += s_ * g[i];
        }
        if gradproj < 0.0 {
            // downhill: backtrack until the Armijo test holds
            let mut steplength = 1.0;
            let mut accpoint = false;
            loop {
                count = 0;
                for i in 0..n {
                    b[i] = x[i] + steplength * t[i];
                    if RELTEST + x[i] == RELTEST + b[i] { count += 1; }
                }
                if count < n {
                    f = s.f(b)?;
                    funcount += 1;
                    accpoint = f.is_finite() && f <= fmin + gradproj * steplength * ACCTOL;
                    if !accpoint { steplength *= STEPREDN; }
                }
                if count == n || accpoint { break; }
            }
            let enough = f > ctl.abstol && (f - fmin).abs() > ctl.reltol * (fmin.abs() + ctl.reltol);
            if !enough {
                count = n;
                fmin = f;
            }
            if count < n {
                fmin = f;
                s.gr(b, &mut g)?;
                gradcount += 1;
                iter += 1;
                let mut d1 = 0.0;
                for i in 0..n {
                    t[i] *= steplength;
                    c[i] = g[i] - c[i];
                    d1 += t[i] * c[i];
                }
                if d1 > 0.0 {
                    let mut d2 = 0.0;
                    for i in 0..n {
                        let mut s_ = 0.0;
                        for j in 0..=i { s_ += bm[i][j] * c[j]; }
                        for j in i + 1..n { s_ += bm[j][i] * c[j]; }
                        x[i] = s_;
                        d2 += s_ * c[i];
                    }
                    d2 = 1.0 + d2 / d1;
                    for i in 0..n {
                        for j in 0..=i { bm[i][j] += (d2 * t[i] * t[j] - x[i] * t[j] - t[i] * x[j]) / d1; }
                    }
                } else {
                    ilast = gradcount;
                }
            } else if ilast < gradcount {
                count = 0;
                ilast = gradcount;
            }
        } else {
            // uphill: reset the metric unless it was just reset
            count = 0;
            if ilast == gradcount { count = n; } else { ilast = gradcount; }
        }
        if iter >= maxit { break; }
        if gradcount - ilast > 2 * n { ilast = gradcount; }
        if count == n && ilast == gradcount { break; }
    }
    Ok((fmin, if iter < maxit { 0 } else { 1 }, funcount, gradcount))
}

/// `cgmin`: conjugate gradients with R's line search and quadratic
/// interpolation step. Returns (x, fmin, fail, fncount, grcount); x is R's
/// `X`, the point of the last gradient evaluation.
fn cgmin<P: Problem>(s: &mut Scaled<P>, bvec: &mut [f64], ctl: &Control) -> Result<(Vec<f64>, f64, i32, usize, usize), P::Error> {
    let n = bvec.len();
    let mut x = bvec.to_vec();
    if ctl.maxit == 0 { let f = s.f(bvec)?; return Ok((x, f, 0, 0, 0)); }
    if !(1..=3).contains(&ctl.cg_type) { return Err(s.p.error("unknown 'type' in \"CG\" method of 'optim'".into())); }
    let (mut c, mut g, mut t) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let setstep = 1.7;
    let cyclimit = n;
    let tol = ctl.reltol * n as f64 * ctl.reltol.sqrt();
    let mut f = s.f(bvec)?;
    if !f.is_finite() { return Err(s.p.error("Function cannot be evaluated at initial parameters".into())); }
    let mut fmin = f;
    let mut funcount = 1;
    let mut gradcount = 0;
    let mut steplength = 1.0; // persists across cycles, as in R
    loop {
        for i in 0..n {
            t[i] = 0.0;
            c[i] = 0.0;
        }
        let mut cycle = 0;
        let mut oldstep = 1.0;
        let mut count = 0;
        let mut g1;
        loop {
            cycle += 1;
            count += 1;
            gradcount += 1;
            if gradcount > ctl.maxit { return Ok((x, fmin, 1, funcount, gradcount)); }
            s.gr(bvec, &mut g)?;
            g1 = 0.0;
            let mut g2 = 0.0;
            for i in 0..n {
                x[i] = bvec[i];
                match ctl.cg_type {
                    1 => { g1 += g[i] * g[i]; g2 += c[i] * c[i]; }
                    2 => { g1 += g[i] * (g[i] - c[i]); g2 += c[i] * c[i]; }
                    _ => { g1 += g[i] * (g[i] - c[i]); g2 += t[i] * (g[i] - c[i]); }
                }
                c[i] = g[i];
            }
            if g1 > tol {
                let g3 = if g2 > 0.0 { g1 / g2 } else { 1.0 };
                let mut gradproj = 0.0;
                for i in 0..n {
                    t[i] = t[i] * g3 - g[i];
                    gradproj += t[i] * g[i];
                }
                steplength = oldstep;
                let mut accpoint = false;
                loop {
                    count = 0;
                    for i in 0..n {
                        bvec[i] = x[i] + steplength * t[i];
                        if RELTEST + x[i] == RELTEST + bvec[i] { count += 1; }
                    }
                    if count < n {
                        f = s.f(bvec)?;
                        funcount += 1;
                        accpoint = f.is_finite() && f <= fmin + gradproj * steplength * ACCTOL;
                        if !accpoint { steplength *= STEPREDN; } else { fmin = f; }
                    }
                    if count == n || accpoint { break; }
                }
                if count < n {
                    let mut newstep = 2.0 * (f - fmin - gradproj * steplength);
                    if newstep > 0.0 {
                        newstep = -(gradproj * steplength * steplength / newstep);
                        for i in 0..n { bvec[i] = x[i] + newstep * t[i]; }
                        fmin = f;
                        f = s.f(bvec)?;
                        funcount += 1;
                        if f < fmin {
                            fmin = f;
                        } else {
                            for i in 0..n { bvec[i] = x[i] + steplength * t[i]; }
                        }
                    }
                }
            }
            oldstep = (setstep * steplength).min(1.0);
            if !(count != n && g1 > tol && cycle != cyclimit) { break; }
        }
        if !(cycle != 1 || (count != n && g1 > tol && fmin > ctl.abstol)) { break; }
    }
    Ok((x, fmin, 0, funcount, gradcount))
}

/// `samin`: simulated annealing (R's SANN). Candidates from the default
/// Gaussian Markov kernel p + scale t N(0,1) or, when the caller has a
/// `gradient`, from that function (R's `gr` for SANN generates candidates).
/// Returns (pb, yb); R reports maxit function evaluations.
fn samin<P: Problem>(s: &mut Scaled<P>, pb: &mut [f64], ctl: &Control) -> Result<f64, P::Error> {
    const E1: f64 = 1.7182818; // exp(1) - 1, as R writes it
    if s.p.random().is_none() { return Err(s.p.error("method \"SANN\" needs a random-number source".into())); }
    let n = pb.len();
    let mut yb = s.f(pb)?;
    if n == 0 { return Ok(yb); }
    if !yb.is_finite() { yb = BIG; }
    let mut p = pb.to_vec();
    let mut ptry = vec![0.0; n];
    let mut y = yb;
    let ti = ctl.temp;
    let scale = 1.0 / ti;
    let (maxit, tmax) = (ctl.maxit, ctl.tmax);
    let mut its = 1usize;
    while its < maxit {
        let t = ti / smath::ln((its as f64) + E1);
        let mut k = 1;
        while k <= tmax && its < maxit {
            // genptry
            let x = s.unscale(&p);
            if s.p.has_gradient() && p.iter().any(|v| !v.is_finite()) {
                return Err(s.p.error("non-finite value supplied by 'optim'".into()));
            }
            match s.p.gradient(&x) {
                Some(g) => {
                    let g = g?;
                    if g.len() != n { return Err(s.p.error(format!("candidate point in 'optim' evaluated to length {} not {}", g.len(), n))); }
                    for i in 0..n { ptry[i] = g[i] / s.ctl.parscale[i]; }
                }
                None => for i in 0..n { ptry[i] = p[i] + scale * t * s.p.random().map_or(f64::NAN, |r| r.norm_rand()); },
            }
            let mut ytry = s.f(&ptry)?;
            if !ytry.is_finite() { ytry = BIG; }
            let dy = ytry - y;
            if dy <= 0.0 || s.p.random().map_or(f64::NAN, |r| r.unif_rand()) < smath::exp(-dy / t) {
                p.copy_from_slice(&ptry);
                y = ytry;
                if y <= yb {
                    pb.copy_from_slice(&p);
                    yb = y;
                }
            }
            its += 1;
            k += 1;
        }
    }
    Ok(yb)
}

/// `optim(par, fn, gr, method, control)` on the block.
pub fn optim<P: Problem>(p: &mut P, par: &[f64], method: Method, ctl: &Control) -> Result<Optimum, P::Error> {
    let mut q: Vec<f64> = par.iter().zip(&ctl.parscale).map(|(a, s)| a / s).collect();
    if method == Method::Lbfgsb {
        // R: bounds scaled by parscale; nbd 0 free, 1 lower, 2 both, 3 upper.
        let n = q.len();
        let lower: Vec<f64> = (0..n).map(|i| ctl.lower[i] / ctl.parscale[i]).collect();
        let upper: Vec<f64> = (0..n).map(|i| ctl.upper[i] / ctl.parscale[i]).collect();
        let nbd: Vec<i32> = (0..n).map(|i| match (lower[i].is_finite(), upper[i].is_finite()) {
            (false, false) => 0, (true, false) => 1, (true, true) => 2, (false, true) => 3,
        }).collect();
        let mut s = Scaled { p, ctl, usebounds: true };
        let r = crate::lbfgsb::lbfgsb(&q, &lower, &upper, &nbd, ctl.lmm, ctl.factr, ctl.pgtol, ctl.maxit, &mut |x: &[f64]| {
            let f = s.f(x)?;
            if !f.is_finite() { return Err(s.p.error("L-BFGS-B needs finite values of 'fn'".into())); }
            let mut g = vec![0.0; x.len()];
            s.gr(x, &mut g)?;
            Ok((f, g))
        })?;
        let par = r.x.iter().zip(&ctl.parscale).map(|(a, s)| a * s).collect();
        return Ok(Optimum { par, value: r.f * ctl.fnscale, fncount: r.nfgv, grcount: Some(r.nfgv), fail: r.fail, message: Some(r.message) });
    }
    let mut s = Scaled { p, ctl, usebounds: false };
    let (qmin, val, fail, fncount, grcount) = match method {
        Method::Lbfgsb => unreachable!("handled above"),
        Method::Sann => {
            let f = samin(&mut s, &mut q, ctl)?;
            let fc = if q.is_empty() { 1 } else { ctl.maxit };
            (q, f, 0, fc, None)
        }
        Method::NelderMead => {
            let (x, f, fail, fc) = nmmin(&mut s, &mut q, ctl)?;
            (x, f, fail, fc, None)
        }
        Method::Bfgs => {
            let (f, fail, fc, gc) = vmmin(&mut s, &mut q, ctl)?;
            (q, f, fail, fc, Some(gc))
        }
        Method::Cg => {
            let (x, f, fail, fc, gc) = cgmin(&mut s, &mut q, ctl)?;
            (x, f, fail, fc, Some(gc))
        }
    };
    let par = qmin.iter().zip(&ctl.parscale).map(|(a, s)| a * s).collect();
    Ok(Optimum { par, value: val * ctl.fnscale, fncount, grcount, fail, message: None })
}

/// `optimHess(par, fn, gr, control)`: central differences of the gradient
/// (itself finite differences when no `gr`), symmetrised; n x n column-major.
pub fn optimhess<P: Problem>(p: &mut P, par: &[f64], ctl: &Control) -> Result<Vec<f64>, P::Error> {
    let n = par.len();
    let mut q: Vec<f64> = par.iter().zip(&ctl.parscale).map(|(a, s)| a / s).collect();
    let mut s = Scaled { p, ctl, usebounds: false };
    let mut ans = vec![0.0; n * n];
    let (mut df1, mut df2) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let eps = ctl.ndeps[i] / ctl.parscale[i];
        q[i] += eps;
        s.gr(&q, &mut df1)?;
        q[i] -= 2.0 * eps;
        s.gr(&q, &mut df2)?;
        for j in 0..n {
            ans[i * n + j] = ctl.fnscale * (df1[j] - df2[j]) / (2.0 * eps * ctl.parscale[i] * ctl.parscale[j]);
        }
        q[i] += eps;
    }
    for i in 0..n {
        for j in 0..i {
            let tmp = 0.5 * (ans[i * n + j] + ans[j * n + i]);
            ans[i * n + j] = tmp;
            ans[j * n + i] = tmp;
        }
    }
    Ok(ans)
}

#[cfg(test)]
mod tests;
