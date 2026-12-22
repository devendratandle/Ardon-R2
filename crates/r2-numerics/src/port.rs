//! R's `nlminb`: David Gay's PORT optimisation routines (`portsrc.f` in R's
//! stats package) ported line for line, with R's `port.c` driver.
//!
//! PORT works by reverse communication: each call of DRMNG and friends
//! returns asking for f(x) or its gradient. Here that loop lives in
//! [`nlminb`], which calls the [`Objective`] directly; the iv/v work
//! arrays stay internal, filled from the typed [`Control`]. All of PORT's
//! arrays share one buffer (`Ws::m`) so a call that passes the same storage
//! twice behaves exactly as the Fortran does.

mod assess;
mod bounds;
mod drmng;
mod drmnh;
mod gqts;
mod hbounds;
mod kernels;
mod setup;
#[cfg(test)]
mod tests;

/// PORT's iv subscripts.
#[allow(dead_code)]
pub(crate) mod iv {
    pub const TOOBIG: usize = 2; pub const IVNEED: usize = 3; pub const VNEED: usize = 4;
    pub const MODEL: usize = 5; pub const NFCALL: usize = 6; pub const NFGCAL: usize = 7;
    pub const RADINC: usize = 8; pub const RESTOR: usize = 9; pub const STAGE: usize = 10;
    pub const STGLIM: usize = 11; pub const SWITCH: usize = 12; pub const XIRC: usize = 13;
    pub const DTYPE: usize = 16; pub const MXFCAL: usize = 17; pub const MXITER: usize = 18;
    pub const OUTLEV: usize = 19; pub const PARPRT: usize = 20; pub const PRUNIT: usize = 21;
    pub const SOLPRT: usize = 22; pub const STATPR: usize = 23; pub const X0PRT: usize = 24;
    pub const INITH: usize = 25; pub const INITS: usize = 25; pub const G: usize = 28;
    pub const IRC: usize = 29; pub const NGCALL: usize = 30; pub const NITER: usize = 31;
    pub const MLSTGD: usize = 32; pub const KAGQT: usize = 33; pub const NWTSTP: usize = 34;
    pub const MODE: usize = 35; pub const DG: usize = 37; pub const OLDN: usize = 38;
    pub const STEP: usize = 40; pub const STLSTG: usize = 41; pub const LMAT: usize = 42;
    pub const X0: usize = 43; pub const LASTIV: usize = 44; pub const LASTV: usize = 45;
    pub const NEXTIV: usize = 46; pub const NEXTV: usize = 47; pub const G0: usize = 48;
    pub const PARSAV: usize = 49; pub const NVDFLT: usize = 50; pub const ALGSAV: usize = 51;
    pub const NFCOV: usize = 52; pub const NGCOV: usize = 53; pub const DTYPE0: usize = 54;
    pub const CNVCOD: usize = 55; pub const SGIRC: usize = 57; pub const PERM: usize = 58;
}

/// PORT's v subscripts.
#[allow(dead_code)]
pub(crate) mod vx {
    pub const DGNORM: usize = 1; pub const DSTNRM: usize = 2; pub const DST0: usize = 3;
    pub const GTSTEP: usize = 4; pub const STPPAR: usize = 5; pub const NREDUC: usize = 6;
    pub const PREDUC: usize = 7; pub const RADIUS: usize = 8; pub const RAD0: usize = 9;
    pub const F: usize = 10; pub const FDIF: usize = 11; pub const FLSTGD: usize = 12;
    pub const F0: usize = 13; pub const GTSLST: usize = 14; pub const PLSTGD: usize = 15;
    pub const RADFAC: usize = 16; pub const RELDX: usize = 17; pub const DSTSAV: usize = 18;
    pub const EPSLON: usize = 19; pub const PHMNFC: usize = 20; pub const PHMXFC: usize = 21;
    pub const DECFAC: usize = 22; pub const INCFAC: usize = 23; pub const RDFCMN: usize = 24;
    pub const RDFCMX: usize = 25; pub const TUNER1: usize = 26; pub const TUNER2: usize = 27;
    pub const TUNER3: usize = 28; pub const TUNER4: usize = 29; pub const TUNER5: usize = 30;
    pub const AFCTOL: usize = 31; pub const RFCTOL: usize = 32; pub const XCTOL: usize = 33;
    pub const XFTOL: usize = 34; pub const LMAX0: usize = 35; pub const LMAXS: usize = 36;
    pub const SCTOL: usize = 37; pub const DINIT: usize = 38; pub const DTINIT: usize = 39;
    pub const D0INIT: usize = 40; pub const DFAC: usize = 41; pub const ETA0: usize = 42;
    pub const BIAS: usize = 43; pub const GTHG: usize = 44; pub const GRDFAC: usize = 45;
    pub const NWTFAC: usize = 46;
}

/// The work arrays: `iv[1..=liv]`, and `m` = [unused, V(1..=lv), X, D, G, B, H].
pub(crate) struct Ws {
    pub iv: Vec<i32>,
    pub m: Vec<f64>,
    pub liv: usize,
    pub lv: usize,
    pub n: usize,
    /// Base of X (element i at m[xb + i]); D, G, B, H follow.
    pub xb: usize,
    pub db: usize,
    pub gb: usize,
    pub bb: usize,
    pub hb: usize,
    /// DITSUM lines waiting for the caller: (iteration, f, x).
    pub trace: Vec<(i32, f64, Vec<f64>)>,
}

impl Ws {
    fn new(n: usize) -> Self {
        let liv = 78 + 3 * n;
        let lv = 130 + n * (n + 27) / 2;
        let lh = n * (n + 1) / 2;
        let xb = lv;
        let (db, gb, bb, hb) = (xb + n, xb + 2 * n, xb + 3 * n, xb + 5 * n);
        Ws { iv: vec![0; liv + 1], m: vec![0.0; hb + lh + 1], liv, lv, n, xb, db, gb, bb, hb, trace: Vec::new() }
    }

    /// R's C DITSUM: one line every iv(OUTLEV) iterations.
    pub(crate) fn ditsum(&mut self, _g: usize) {
        let outlev = self.iv[iv::OUTLEV];
        if outlev == 0 { return; }
        let niter = self.iv[iv::NITER];
        if niter % outlev == 0 {
            let x = self.m[self.xb + 1..=self.xb + self.n].to_vec();
            self.trace.push((niter, self.m[vx::F], x));
        }
    }
}

/// `nlminb`'s `control`: `None` keeps PORT's default (as R's does).
#[derive(Debug, Clone, Default)]
pub struct Control {
    pub eval_max: Option<i32>,
    pub iter_max: Option<i32>,
    pub trace: Option<i32>,
    pub abs_tol: Option<f64>,
    pub rel_tol: Option<f64>,
    pub x_tol: Option<f64>,
    pub xf_tol: Option<f64>,
    pub step_min: Option<f64>,
    pub step_max: Option<f64>,
    pub sing_tol: Option<f64>,
    pub scale_init: Option<f64>,
    pub diff_g: Option<f64>,
}

/// R's `port_cpos`: control names and their iv (first three) or v subscripts.
pub const CONTROL_POS: [(&str, usize); 13] = [
    ("eval.max", 17), ("iter.max", 18), ("trace", 19), ("maxiter", 18),
    ("abs.tol", 31), ("rel.tol", 32), ("x.tol", 33), ("xf.tol", 34),
    ("step.min", 35), ("step.max", 36), ("sing.tol", 37), ("scale.init", 38), ("diff.g", 42),
];

/// What `nlminb` calls.
pub trait Objective {
    type Error;
    /// f(x); a NaN is replaced by +Inf after [`Objective::warning`].
    fn value(&mut self, x: &[f64]) -> Result<f64, Self::Error>;
    /// The analytic gradient (called only when [`Objective::has_gradient`]).
    fn gradient(&mut self, x: &[f64]) -> Result<Vec<f64>, Self::Error>;
    /// The analytic Hessian, n x n column-major (only when [`Objective::has_hessian`]).
    fn hessian(&mut self, _x: &[f64]) -> Result<Vec<f64>, Self::Error> { unreachable!() }
    fn has_gradient(&self) -> bool;
    fn has_hessian(&self) -> bool { false }
    /// Build the caller's error from one of R's messages.
    fn error(&self, msg: String) -> Self::Error;
    /// R's `warning()`.
    fn warning(&mut self, msg: &str);
    /// One `trace` line: iteration, f, x.
    fn trace(&mut self, _niter: i32, _f: f64, _x: &[f64]) {}
}

/// `nlminb`'s value.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub par: Vec<f64>,
    /// v[10] (F).
    pub objective: f64,
    /// iv[1]: 3-6 converged, otherwise R's convergence = 1.
    pub code: i32,
    pub iterations: i32,
    pub f_evals: i32,
    pub g_evals: i32,
    /// v[code] when 19 <= code <= 43 (the out-of-range control's value).
    pub bad_value: f64,
}

/// The parts of `nlminb`'s message; `OutOfRange` is formatted with C's %g by the caller.
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    Text(String),
    /// "'control' component '<name>' = %g, is out of range"
    Control(&'static str, f64),
    /// "V[IV[1]] = V[<i>] = %g is out of range (see PORT docu.)"
    Port(i32, f64),
}

impl Outcome {
    pub fn convergence(&self) -> i32 { if (3..=6).contains(&self.code) { 0 } else { 1 } }

    /// R's message for iv[1].
    pub fn message(&self) -> Message {
        let c = self.code;
        if (19..=43).contains(&c) {
            return match CONTROL_POS.iter().find(|(_, p)| *p as i32 == c) {
                Some((name, _)) => Message::Control(name, self.bad_value),
                None => Message::Port(c, self.bad_value),
            };
        }
        Message::Text(match c {
            3 => "X-convergence (3)".into(),
            4 => "relative convergence (4)".into(),
            5 => "both X-convergence and relative convergence (5)".into(),
            6 => "absolute function convergence (6)".into(),
            7 => "singular convergence (7)".into(),
            8 => "false convergence (8)".into(),
            9 => "function evaluation limit reached without convergence (9)".into(),
            10 => "iteration limit reached without convergence (10)".into(),
            14 => "storage only has been allocated (14)".into(),
            15 => "LIV too small (15)".into(),
            16 => "LV too small (16)".into(),
            63 => "fn cannot be computed at initial par (63)".into(),
            65 => "gr cannot be computed at initial par (65)".into(),
            300 => "initial par violates constraints".into(),
            _ => format!("See PORT documentation.  Code ({c})"),
        })
    }
}

/// `nlminb(start, objective, gradient, hessian, scale, control, lower, upper)`.
/// `scale` and the bounds are already recycled to `start`'s length; `bounds`
/// is `None` when every lower is -Inf and every upper +Inf (as R decides).
pub fn nlminb<P: Objective>(p: &mut P, start: &[f64], scale: &[f64], control: &Control,
                            bounds: Option<(&[f64], &[f64])>) -> Result<Outcome, P::Error> {
    let n = start.len();
    let mut w = Ws::new(n);
    setup::divset(&mut w);
    if let Some(k) = control.eval_max { w.iv[iv::MXFCAL] = k; }
    if let Some(k) = control.iter_max { w.iv[iv::MXITER] = k; }
    if let Some(k) = control.trace { w.iv[iv::OUTLEV] = k; }
    for (val, pos) in [(control.abs_tol, 31), (control.rel_tol, 32), (control.x_tol, 33), (control.xf_tol, 34),
                       (control.step_min, 35), (control.step_max, 36), (control.sing_tol, 37),
                       (control.scale_init, 38), (control.diff_g, 42)] {
        if let Some(v) = val { w.m[pos] = v; }
    }
    w.m[w.xb + 1..=w.xb + n].copy_from_slice(start);
    w.m[w.db + 1..=w.db + n].copy_from_slice(scale);
    if let Some((lo, up)) = bounds {
        for i in 0..n { w.m[w.bb + 2 * i + 1] = lo[i]; w.m[w.bb + 2 * i + 2] = up[i]; }
    }
    let (has_g, has_h) = (p.has_gradient(), p.has_gradient() && p.has_hessian());
    let mut fx = f64::INFINITY;
    loop {
        iterate(&mut w, fx, bounds.is_some(), has_g, has_h);
        for (k, f, x) in std::mem::take(&mut w.trace) { p.trace(k, f, &x); }
        let x = w.m[w.xb + 1..=w.xb + n].to_vec();
        if w.iv[1] == 2 && has_g {
            let g = p.gradient(&x)?;
            if g.len() != n {
                return Err(p.error(format!("gradient function must return a numeric vector of length {n}")));
            }
            if g.iter().any(|v| v.is_nan()) { return Err(p.error("NA/NaN gradient evaluation".into())); }
            w.m[w.gb + 1..=w.gb + n].copy_from_slice(&g);
            if has_h {
                let h = p.hessian(&x)?;
                if h.len() != n * n {
                    return Err(p.error(format!("Hessian function must return a square numeric matrix of order {n}")));
                }
                let mut pos = w.hb + 1;
                for i in 0..n {
                    for j in 0..=i {
                        let v = h[i + j * n];
                        if v.is_nan() { return Err(p.error("NA/NaN Hessian evaluation".into())); }
                        w.m[pos] = v;
                        pos += 1;
                    }
                }
            }
        } else {
            fx = p.value(&x)?;
            if fx.is_nan() {
                p.warning("NA/NaN function evaluation");
                fx = f64::INFINITY;
            }
        }
        if w.iv[1] >= 3 { break; }
    }
    let code = w.iv[1];
    Ok(Outcome {
        par: w.m[w.xb + 1..=w.xb + n].to_vec(),
        objective: w.m[vx::F],
        code,
        iterations: w.iv[iv::NITER],
        f_evals: w.iv[iv::NFCALL],
        g_evals: w.iv[iv::NGCALL],
        bad_value: if (1..=w.lv as i32).contains(&code) { w.m[code as usize] } else { f64::NAN },
    })
}

/// R's `nlminb_iterate`: pick the PORT routine for (bounds, gradient, Hessian).
fn iterate(w: &mut Ws, fx: f64, bounded: bool, g: bool, h: bool) {
    let (d, gb) = (w.db, w.gb);
    match (bounded, g, h) {
        (false, false, _) => drmng::drmnf(w, d, fx),
        (false, true, false) => drmng::drmng(w, d, fx, gb),
        (false, true, true) => { let hb = w.hb; drmnh::drmnh(w, d, fx, gb, hb) }
        (true, false, _) => { let bb = w.bb; bounds::drmnfb(w, bb, d, fx) }
        (true, true, false) => { let bb = w.bb; bounds::drmngb(w, bb, d, fx, gb) }
        (true, true, true) => { let (bb, hb) = (w.bb, w.hb); hbounds::drmnhb(w, bb, d, fx, gb, hb) }
    }
}
