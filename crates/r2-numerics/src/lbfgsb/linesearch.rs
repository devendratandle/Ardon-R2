//! Moré–Thuente line search (MINPACK-2 `dcsrch` / `dcstep`) as L-BFGS-B
//! calls it: ftol 1e-3, gtol 0.9, xtol 0.1, state kept between searches.

/// `dcsrch`'s saved state (isave/dsave).
#[derive(Default, Clone, Copy)]
pub(super) struct Search {
    brackt: bool, stage: i32,
    ginit: f64, gtest: f64, gx: f64, gy: f64, finit: f64, fx: f64, fy: f64,
    stx: f64, sty: f64, stmin: f64, stmax: f64, width: f64, width1: f64,
}

#[derive(PartialEq, Clone, Copy, Debug)]
pub(super) enum Task { Start, Fg, Conv, Warn, Error }

const FTOL: f64 = 1e-3;
const GTOL: f64 = 0.9;
const XTOL: f64 = 0.1;

#[allow(clippy::too_many_arguments)]
fn dcstep(stx: &mut f64, fx: &mut f64, dx: &mut f64, sty: &mut f64, fy: &mut f64, dy: &mut f64,
          stp: &mut f64, fp: f64, dp: f64, brackt: &mut bool, stpmin: f64, stpmax: f64) {
    let sgnd = dp * (*dx / dx.abs());
    let stpf;
    if fp > *fx {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp < *stx { gamma = -gamma; }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = *stx + r * (*stp - *stx);
        let stpq = *stx + ((*dx / ((*fx - fp) / (*stp - *stx) + *dx)) / 2.0) * (*stp - *stx);
        stpf = if (stpc - *stx).abs() < (stpq - *stx).abs() { stpc } else { stpc + (stpq - stpc) / 2.0 };
        *brackt = true;
    } else if sgnd < 0.0 {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp > *stx { gamma = -gamma; }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = *stp + r * (*stx - *stp);
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        stpf = if (stpc - *stp).abs() > (stpq - *stp).abs() { stpc } else { stpq };
        *brackt = true;
    } else if dp.abs() < dx.abs() {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * (0f64.max((theta / s).powi(2) - (*dx / s) * (dp / s))).sqrt();
        if *stp > *stx { gamma = -gamma; }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 { *stp + r * (*stx - *stp) } else if *stp > *stx { stpmax } else { stpmin };
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        if *brackt {
            let mut f = if (stpc - *stp).abs() < (stpq - *stp).abs() { stpc } else { stpq };
            f = if *stp > *stx { (*stp + 0.66 * (*sty - *stp)).min(f) } else { (*stp + 0.66 * (*sty - *stp)).max(f) };
            stpf = f;
        } else {
            let f = if (stpc - *stp).abs() > (stpq - *stp).abs() { stpc } else { stpq };
            stpf = stpmax.min(f).max(stpmin);
        }
    } else if *brackt {
        let theta = 3.0 * (fp - *fy) / (*sty - *stp) + *dy + dp;
        let s = theta.abs().max(dy.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dy / s) * (dp / s)).sqrt();
        if *stp > *sty { gamma = -gamma; }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dy;
        let r = p / q;
        stpf = *stp + r * (*sty - *stp);
    } else if *stp > *stx {
        stpf = stpmax;
    } else {
        stpf = stpmin;
    }
    if fp > *fx {
        *sty = *stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < 0.0 {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = *stp;
        *fx = fp;
        *dx = dp;
    }
    *stp = stpf;
}

/// `dcsrch` (Moré–Thuente). `task` Start begins a search.
pub(super) fn dcsrch(f: f64, g: f64, stp: &mut f64, stpmin: f64, stpmax: f64, task: &mut Task, s: &mut Search) {
    if *task == Task::Start {
        if *stp < stpmin || *stp > stpmax || g >= 0.0 || stpmax < stpmin {
            *task = Task::Error;
            return;
        }
        s.brackt = false;
        s.stage = 1;
        s.finit = f;
        s.ginit = g;
        s.gtest = FTOL * s.ginit;
        s.width = stpmax - stpmin;
        s.width1 = s.width / 0.5;
        s.stx = 0.0;
        s.fx = s.finit;
        s.gx = s.ginit;
        s.sty = 0.0;
        s.fy = s.finit;
        s.gy = s.ginit;
        s.stmin = 0.0;
        s.stmax = *stp + 4.0 * *stp;
        *task = Task::Fg;
        return;
    }
    let ftest = s.finit + *stp * s.gtest;
    if s.stage == 1 && f <= ftest && g >= 0.0 { s.stage = 2; }
    if s.brackt && (*stp <= s.stmin || *stp >= s.stmax) { *task = Task::Warn; }
    if s.brackt && s.stmax - s.stmin <= XTOL * s.stmax { *task = Task::Warn; }
    if *stp == stpmax && f <= ftest && g <= s.gtest { *task = Task::Warn; }
    if *stp == stpmin && (f > ftest || g >= s.gtest) { *task = Task::Warn; }
    if f <= ftest && g.abs() <= GTOL * (-s.ginit) { *task = Task::Conv; }
    if *task == Task::Warn || *task == Task::Conv { return; }
    if s.stage == 1 && f <= s.fx && f > ftest {
        let fm = f - *stp * s.gtest;
        let mut fxm = s.fx - s.stx * s.gtest;
        let mut fym = s.fy - s.sty * s.gtest;
        let gm = g - s.gtest;
        let mut gxm = s.gx - s.gtest;
        let mut gym = s.gy - s.gtest;
        dcstep(&mut s.stx, &mut fxm, &mut gxm, &mut s.sty, &mut fym, &mut gym, stp, fm, gm, &mut s.brackt, s.stmin, s.stmax);
        s.fx = fxm + s.stx * s.gtest;
        s.fy = fym + s.sty * s.gtest;
        s.gx = gxm + s.gtest;
        s.gy = gym + s.gtest;
    } else {
        dcstep(&mut s.stx, &mut s.fx, &mut s.gx, &mut s.sty, &mut s.fy, &mut s.gy, stp, f, g, &mut s.brackt, s.stmin, s.stmax);
    }
    if s.brackt {
        if (s.sty - s.stx).abs() >= 0.66 * s.width1 { *stp = s.stx + 0.5 * (s.sty - s.stx); }
        s.width1 = s.width;
        s.width = (s.sty - s.stx).abs();
    }
    if s.brackt {
        s.stmin = s.stx.min(s.sty);
        s.stmax = s.stx.max(s.sty);
    } else {
        s.stmin = *stp + 1.1 * (*stp - s.stx);
        s.stmax = *stp + 4.0 * (*stp - s.stx);
    }
    *stp = stp.max(stpmin);
    *stp = stp.min(stpmax);
    if (s.brackt && (*stp <= s.stmin || *stp >= s.stmax)) || (s.brackt && s.stmax - s.stmin <= XTOL * s.stmax) {
        *stp = s.stx;
    }
    *task = Task::Fg;
}

