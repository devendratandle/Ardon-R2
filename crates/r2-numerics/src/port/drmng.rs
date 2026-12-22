//! DRMNG (unconstrained minimisation, double-dogleg / BFGS steps, analytic
//! gradient), DRMNF (the same with finite-difference gradients) and
//! DS7GRD (Stewart's finite-difference gradient), line for line.
//! Each is one reverse-communication step: it returns with iv(1) = 1
//! ("set fx = f(x)"), 2 ("set g = grad f(x)"; for DRMNF: f at x) or >= 3 (done).

use r2_kernel::smath;
use super::assess::{da7sst, dd7dog};
use super::kernels::*;
use super::setup::{divset, dparck};
use super::{iv as I, vx as V, Ws};

/// Fortran `V(K)` passed as an array: base K - 1.
#[inline] fn b(k: i32) -> usize { k as usize - 1 }

/// DRMNG(D, FX, G, IV, LIV, LV, N, V, X); `d`, `g` are bases into `w.m`.
pub(crate) fn drmng(w: &mut Ws, d: usize, fx: f64, g: usize) {
    let n = w.n;
    let x = w.xb;
    let nn = (n * (n + 1) / 2) as i32;
    let mut rstrst = 0;
    let mut lbl: u32 = match w.iv[1] {
        1 => 50,
        2 => 60,
        _ => {
            if w.iv[1] == 0 { divset(w); }
            if w.iv[1] == 12 || w.iv[1] == 13 { w.iv[I::VNEED] += (n * (n + 13) / 2) as i32; }
            dparck(w, d);
            let i = w.iv[1] - 2;
            if i > 12 { return; }
            match i { 1..=6 => 190, 7 | 9 => 120, 8 => 90, 12 => 20, _ => 10 }
        }
    };
    loop {
        match lbl {
            10 => {
                let l = w.iv[I::LMAT];
                w.iv[I::X0] = l + nn;
                w.iv[I::STEP] = w.iv[I::X0] + n as i32;
                w.iv[I::STLSTG] = w.iv[I::STEP] + n as i32;
                w.iv[I::G0] = w.iv[I::STLSTG] + n as i32;
                w.iv[I::NWTSTP] = w.iv[I::G0] + n as i32;
                w.iv[I::DG] = w.iv[I::NWTSTP] + n as i32;
                w.iv[I::NEXTV] = w.iv[I::DG] + n as i32;
                if w.iv[1] == 13 { w.iv[1] = 14; return; }
                lbl = 20;
            }
            20 => {
                w.iv[I::NITER] = 0;
                w.iv[I::NFCALL] = 1;
                w.iv[I::NGCALL] = 1;
                w.iv[I::NFGCAL] = 1;
                w.iv[I::MODE] = -1;
                w.iv[I::MODEL] = 1;
                w.iv[I::STGLIM] = 1;
                w.iv[I::TOOBIG] = 0;
                w.iv[I::CNVCOD] = 0;
                w.iv[I::RADINC] = 0;
                w.m[V::RAD0] = 0.0;
                if w.m[V::DINIT] >= 0.0 { let c = w.m[V::DINIT]; dv7scp(&mut w.m, n, d, c); }
                if w.iv[I::INITH] == 1 {
                    // initial Hessian approximation diag(d)^-2: its factor diag(d)
                    let l = w.iv[I::LMAT];
                    dv7scp(&mut w.m, nn as usize, b(l), 0.0);
                    let mut k = (l - 1) as usize;
                    for i in 1..=n {
                        k += i;
                        let mut t = w.m[d + i];
                        if t <= 0.0 { t = 1.0; }
                        w.m[k] = t;
                    }
                }
                w.iv[1] = 1;
                return;
            }
            50 => {
                w.m[V::F] = fx;
                if w.iv[I::MODE] >= 0 { lbl = 190; continue; }
                w.m[V::F0] = fx;
                w.iv[1] = 2;
                if w.iv[I::TOOBIG] == 0 { return; }
                w.iv[1] = 63;
                lbl = 350;
            }
            60 => {
                if w.iv[I::TOOBIG] != 0 { w.iv[1] = 65; lbl = 350; continue; }
                let dg1 = w.iv[I::DG];
                dv7vmp(&mut w.m, n, b(dg1), g, d, -1);
                w.m[V::DGNORM] = dv2nrm(&w.m, n, b(dg1));
                if w.iv[I::CNVCOD] != 0 { lbl = 340; continue; }
                if w.iv[I::MODE] == 0 { lbl = 300; continue; }
                w.m[V::RADIUS] = w.m[V::LMAX0];
                w.iv[I::MODE] = 0;
                lbl = 80;
            }
            80 => { w.ditsum(g); lbl = 90; }
            90 => {
                let k = w.iv[I::NITER];
                if k >= w.iv[I::MXITER] { w.iv[1] = 10; lbl = 350; continue; }
                lbl = 100;
            }
            100 => {
                let k = w.iv[I::NITER];
                w.iv[I::NITER] = k + 1;
                if k > 0 { w.m[V::RADIUS] = w.m[V::RADFAC] * w.m[V::DSTNRM]; }
                let g01 = w.iv[I::G0];
                let x01 = w.iv[I::X0];
                w.m[V::F0] = w.m[V::F];
                w.iv[I::IRC] = 4;
                w.iv[I::KAGQT] = -1;
                dv7cpy(&mut w.m, n, b(x01), x);
                dv7cpy(&mut w.m, n, b(g01), g);
                lbl = 110;
            }
            110 => lbl = 130, // STOPX() is .FALSE. in R
            120 => {
                if w.m[V::F] >= w.m[V::F0] { lbl = 130; continue; }
                w.m[V::RADFAC] = 1.0;
                // K = IV(NITER); GO TO 100
                lbl = 100;
            }
            130 => {
                if w.iv[I::NFCALL] < w.iv[I::MXFCAL] { lbl = 150; continue; }
                w.iv[1] = 9;
                if w.m[V::F] >= w.m[V::F0] { lbl = 350; continue; }
                w.iv[I::CNVCOD] = w.iv[1];
                lbl = 290;
            }
            150 => {
                let step1 = w.iv[I::STEP];
                let dg1 = w.iv[I::DG];
                let nwtst1 = w.iv[I::NWTSTP];
                if w.iv[I::KAGQT] < 0 {
                    let l = w.iv[I::LMAT];
                    dl7ivm(&mut w.m, n, b(nwtst1), b(l), g);
                    w.m[V::NREDUC] = 0.5 * dd7tpr(&w.m, n, b(nwtst1), b(nwtst1));
                    dl7itv(&mut w.m, n, b(nwtst1), b(l), b(nwtst1));
                    dv7vmp(&mut w.m, n, b(step1), b(nwtst1), d, 1);
                    w.m[V::DST0] = dv2nrm(&w.m, n, b(step1));
                    dv7vmp(&mut w.m, n, b(dg1), b(dg1), d, -1);
                    dl7tvm(&mut w.m, n, b(step1), b(l), b(dg1));
                    w.m[V::GTHG] = dv2nrm(&w.m, n, b(step1));
                    w.iv[I::KAGQT] = 0;
                }
                dd7dog(&mut w.m, b(dg1), n, b(nwtst1), b(step1));
                if w.iv[I::IRC] == 6 {
                    if w.iv[I::RESTOR] != 2 { lbl = 190; continue; }
                    rstrst = 2;
                    lbl = 200;
                    continue;
                }
                // 170
                w.iv[I::TOOBIG] = 0;
                if w.m[V::DSTNRM] <= 0.0 { lbl = 190; continue; }
                if w.iv[I::IRC] == 5 && !(w.m[V::RADFAC] <= 1.0) && !(w.m[V::PREDUC] > 1.2 * w.m[V::FDIF]) {
                    if w.iv[I::RESTOR] != 2 { lbl = 190; continue; }
                    rstrst = 0;
                    lbl = 200;
                    continue;
                }
                lbl = 180;
            }
            180 => {
                let x01 = w.iv[I::X0];
                let step1 = w.iv[I::STEP];
                dv2axy(&mut w.m, n, x, 1.0, b(step1), b(x01));
                w.iv[I::NFCALL] += 1;
                w.iv[1] = 1;
                return;
            }
            190 => { rstrst = 3; lbl = 200; }
            200 => {
                let x01 = w.iv[I::X0];
                w.m[V::RELDX] = drldst(&w.m, n, d, x, b(x01));
                da7sst(w);
                let step1 = w.iv[I::STEP];
                let lstgst = w.iv[I::STLSTG];
                match w.iv[I::RESTOR] + 1 {
                    2 => dv7cpy(&mut w.m, n, x, b(x01)),
                    3 => dv7cpy(&mut w.m, n, b(lstgst), b(step1)),
                    4 => {
                        dv7cpy(&mut w.m, n, b(step1), b(lstgst));
                        dv2axy(&mut w.m, n, x, 1.0, b(step1), b(x01));
                        w.m[V::RELDX] = drldst(&w.m, n, d, x, b(x01));
                        w.iv[I::RESTOR] = rstrst;
                    }
                    _ => {}
                }
                // 240
                let k = w.iv[I::IRC];
                lbl = match k {
                    1 | 5 => { w.m[V::RADIUS] = w.m[V::RADFAC] * w.m[V::DSTNRM]; 110 }
                    2..=4 => 280,
                    6 => { w.m[V::RADIUS] = w.m[V::LMAXS]; 150 }
                    7..=12 => {
                        w.iv[I::CNVCOD] = k - 4;
                        if w.m[V::F] >= w.m[V::F0] || w.iv[I::XIRC] == 14 { 340 } else { w.iv[I::XIRC] = 14; 280 }
                    }
                    13 => { w.iv[1] = 64; 350 }
                    14 => 300,
                    _ => 250, // unreachable in practice: falls into 250
                };
                if lbl == 250 { w.m[V::RADIUS] = w.m[V::RADFAC] * w.m[V::DSTNRM]; lbl = 110; }
            }
            280 => {
                if w.iv[I::IRC] == 3 {
                    let step1 = w.iv[I::STEP];
                    let temp1 = w.iv[I::STLSTG];
                    let l = w.iv[I::LMAT];
                    dl7tvm(&mut w.m, n, b(temp1), b(l), b(step1));
                    dl7vml(&mut w.m, n, b(temp1), b(l), b(temp1));
                }
                lbl = 290;
            }
            290 => {
                w.iv[I::NGCALL] += 1;
                w.iv[1] = 2;
                return;
            }
            300 => {
                let g01 = w.iv[I::G0];
                dv2axy(&mut w.m, n, b(g01), -1.0, b(g01), g);
                let step1 = w.iv[I::STEP];
                let temp1 = w.iv[I::STLSTG];
                if w.iv[I::IRC] == 3 {
                    dv2axy(&mut w.m, n, b(temp1), -1.0, b(g01), b(temp1));
                    dv7vmp(&mut w.m, n, b(temp1), b(temp1), d, -1);
                    if dv2nrm(&w.m, n, b(temp1)) <= w.m[V::DGNORM] * w.m[V::TUNER4]
                        || !(dd7tpr(&w.m, n, g, b(step1)) >= w.m[V::GTSTEP] * w.m[V::TUNER5]) {
                        w.m[V::RADFAC] = w.m[V::INCFAC];
                    }
                }
                // 320
                let wv = w.iv[I::NWTSTP];
                let z = w.iv[I::X0];
                let l = w.iv[I::LMAT];
                dw7zbf(&mut w.m, b(l), n, b(step1), b(wv), b(g01), b(z));
                dl7upd(&mut w.m, b(temp1), b(step1), b(l), b(g01), b(l), n, b(wv), b(z));
                w.iv[1] = 2;
                lbl = 80;
            }
            340 => {
                w.iv[1] = w.iv[I::CNVCOD];
                w.iv[I::CNVCOD] = 0;
                lbl = 350;
            }
            350 => { w.ditsum(g); return; }
            _ => unreachable!("drmng label {lbl}"),
        }
    }
}

/// DRMNF(D, FX, IV, LIV, LV, N, V, X): DRMNG with DS7GRD's gradients.
pub(crate) fn drmnf(w: &mut Ws, d: usize, mut fx: f64) {
    let n = w.n;
    let mut iv1 = w.iv[1];
    let mut g1: i32 = w.iv[I::G];
    let mut lbl: u32 = if iv1 == 1 { 10 } else if iv1 == 2 { 50 } else {
        if w.iv[1] == 0 { divset(w); }
        iv1 = w.iv[1];
        if iv1 == 12 || iv1 == 13 { w.iv[I::VNEED] += (2 * n + 6) as i32; }
        if iv1 == 14 || (iv1 > 2 && iv1 < 12) { 10 } else {
            if iv1 == 12 { w.iv[1] = 13; }
            // G1 = 1; GO TO 20
            g1 = 1;
            drmng(w, d, fx, b(g1));
            25
        }
    };
    loop {
        match lbl {
            10 => {
                g1 = w.iv[I::G];
                drmng(w, d, fx, b(g1));
                lbl = 25;
            }
            25 => {
                if w.iv[1] < 2 { return; }
                if w.iv[1] > 2 {
                    // 70
                    if w.iv[1] != 14 { return; }
                    w.iv[I::G] = w.iv[I::NEXTV] + n as i32 + 6;
                    w.iv[I::NEXTV] = w.iv[I::G] + n as i32;
                    if iv1 != 13 { lbl = 10; continue; }
                    return;
                }
                if w.iv[I::NITER] == 0 { dv7scp(&mut w.m, n, b(g1), 0.0); }
                let mut j = w.iv[I::LMAT] as usize;
                let mut k = g1 as usize - n;
                for i in 1..=n {
                    w.m[k] = dd7tpr(&w.m, i, j - 1, j - 1);
                    k += 1;
                    j += i;
                }
                w.iv[I::NGCALL] -= 1;
                w.iv[I::SGIRC] = 0;
                fx = w.m[V::F];
                lbl = 60;
            }
            50 => {
                if w.iv[I::TOOBIG] != 0 { lbl = 10; continue; }
                lbl = 60;
            }
            60 => {
                g1 = w.iv[I::G];
                let alpha = g1 as usize - n;
                let wk = alpha - 6;
                let mut irc = w.iv[I::SGIRC];
                let eta0 = w.m[V::ETA0];
                ds7grd(&mut w.m, alpha - 1, d, eta0, &mut fx, g1 as usize - 1, &mut irc, n, wk - 1, w.xb);
                w.iv[I::SGIRC] = irc;
                if irc == 0 { lbl = 10; continue; }
                w.iv[I::NGCALL] += 1;
                return;
            }
            _ => unreachable!("drmnf label {lbl}"),
        }
    }
}

/// DS7GRD(ALPHA, D, ETA0, FX, G, IRC, N, W, X): one step of Stewart's
/// finite-difference gradient; `w6` is the base of its 6-word scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ds7grd(m: &mut [f64], alpha: usize, d: usize, eta0: f64, fx: &mut f64, g: usize,
                     irc: &mut i32, n: usize, w6: usize, x: usize) {
    const C2000: f64 = 2.0e3; const FOUR: f64 = 4.0; const HMAX0: f64 = 0.02; const HMIN0: f64 = 5.0e1;
    const P002: f64 = 0.002; const THREE: f64 = 3.0; const TWO: f64 = 2.0;
    const FH: usize = 3; const FX0: usize = 4; const HSAVE: usize = 5; const XISAVE: usize = 6;
    let lbl: u32;
    if *irc < 0 {
        let h = -m[w6 + HSAVE];
        let i = irc.unsigned_abs() as usize;
        if h > 0.0 {
            m[g + i] = (m[w6 + FH] - *fx) / (TWO * h);
            m[x + i] = m[w6 + XISAVE];
            lbl = 110;
        } else {
            m[w6 + FH] = *fx;
            m[x + i] = m[w6 + XISAVE] + h;
            m[w6 + HSAVE] = h;
            return;
        }
    } else if *irc > 0 {
        let i = *irc as usize;
        m[g + i] = (*fx - m[w6 + FX0]) / m[w6 + HSAVE];
        m[x + i] = m[w6 + XISAVE];
        lbl = 110;
    } else {
        m[w6 + 1] = dr7mdc(3);
        m[w6 + 2] = m[w6 + 1].sqrt();
        m[w6 + FX0] = *fx;
        lbl = 110;
    }
    debug_assert_eq!(lbl, 110);
    let i = irc.unsigned_abs() as usize + 1;
    if i > n {
        *fx = m[w6 + FX0];
        *irc = 0;
        return;
    }
    *irc = i as i32;
    let afx = m[w6 + FX0].abs();
    let machep = m[w6 + 1];
    let h0 = m[w6 + 2];
    let hmin = HMIN0 * machep;
    m[w6 + XISAVE] = m[x + i];
    let axi = m[x + i].abs();
    let axibar = axi.max(1.0 / m[d + i]);
    let gi = m[g + i];
    let agi = gi.abs();
    let mut eta = eta0.abs();
    if afx > 0.0 { eta = eta.max(agi * axi * machep / afx); }
    let alphai = m[alpha + i];
    let mut h;
    if alphai == 0.0 {
        h = axibar; // 170
    } else if gi == 0.0 || *fx == 0.0 {
        h = h0 * axibar; // 180
    } else {
        let afxeta = afx * eta;
        let aai = alphai.abs();
        if gi * gi <= afxeta * aai {
            // 120
            h = TWO * smath::pow(afxeta * agi, 1.0 / THREE) * smath::pow(aai, -TWO / THREE);
            h *= 1.0 - TWO * agi / (THREE * aai * h + FOUR * agi);
        } else {
            h = TWO * (afxeta / aai).sqrt();
            h *= 1.0 - aai * h / (THREE * aai * h + FOUR * agi);
        }
        // 130
        h = h.max(hmin * axibar);
        if aai * h <= P002 * agi {
            // 160
            if h >= HMAX0 * axibar { h = h0 * axibar; }
            if alphai * gi < 0.0 { h = -h; }
        } else {
            let discon = C2000 * afxeta;
            h = discon / (agi + (gi * gi + aai * discon).sqrt());
            h = h.max(hmin * axibar);
            if h >= HMAX0 * axibar { h = axibar * smath::pow(h0, TWO / THREE); }
            *irc = -(i as i32);
        }
    }
    // 200
    m[x + i] = m[w6 + XISAVE] + h;
    m[w6 + HSAVE] = h;
}
