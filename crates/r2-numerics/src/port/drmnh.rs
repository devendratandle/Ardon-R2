//! DRMNH: unconstrained minimisation with an analytic Hessian (Moré–Sorensen
//! trust-region steps from DG7QTS), line for line.

use super::assess::da7sst;
use super::gqts::{dd7dup, dg7qts, ds7lvm};
use super::kernels::*;
use super::setup::{divset, dparck};
use super::{iv as I, vx as V, Ws};

const DTOL: usize = 59;
const W: usize = 34;

#[inline] fn b(k: i32) -> usize { k as usize - 1 }

/// DRMNH(D, FX, G, H, IV, LH, LIV, LV, N, V, X); `d`, `g`, `h` are bases.
pub(crate) fn drmnh(w: &mut Ws, d: usize, fx: f64, g: usize, h: usize) {
    let n = w.n;
    let x = w.xb;
    let nn1o2 = (n * (n + 1) / 2) as i32;
    let mut rstrst = 0;
    let (mut x01, mut step1, mut lstgst) = (0i32, 0i32, 0i32);
    let mut lbl: u32 = match w.iv[1] {
        1 => 30,
        2 => 40,
        _ => {
            if w.iv[1] == 0 { divset(w); }
            if w.iv[1] == 12 || w.iv[1] == 13 { w.iv[I::VNEED] += (n * (n + 21) / 2 + 7) as i32; }
            dparck(w, d);
            let i = w.iv[1] - 2;
            if i > 12 { return; }
            // LH >= N(N+1)/2 always holds here
            match i { 1..=6 => 220, 7 | 9 => 160, 8 => 120, 12 => 20, _ => 10 }
        }
    };
    loop {
        match lbl {
            10 => {
                w.iv[DTOL] = w.iv[I::LMAT] + nn1o2;
                w.iv[I::X0] = w.iv[DTOL] + 2 * n as i32;
                w.iv[I::STEP] = w.iv[I::X0] + n as i32;
                w.iv[I::STLSTG] = w.iv[I::STEP] + n as i32;
                w.iv[I::DG] = w.iv[I::STLSTG] + n as i32;
                w.iv[W] = w.iv[I::DG] + n as i32;
                w.iv[I::NEXTV] = w.iv[W] + 4 * n as i32 + 7;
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
                w.m[V::STPPAR] = 0.0;
                if w.m[V::DINIT] >= 0.0 { let c = w.m[V::DINIT]; dv7scp(&mut w.m, n, d, c); }
                let k = w.iv[DTOL];
                if w.m[V::DTINIT] > 0.0 { let c = w.m[V::DTINIT]; dv7scp(&mut w.m, n, b(k), c); }
                let k = k + n as i32;
                if w.m[V::D0INIT] > 0.0 { let c = w.m[V::D0INIT]; dv7scp(&mut w.m, n, b(k), c); }
                w.iv[1] = 1;
                return;
            }
            30 => {
                w.m[V::F] = fx;
                if w.iv[I::MODE] >= 0 { lbl = 220; continue; }
                w.m[V::F0] = fx;
                w.iv[1] = 2;
                if w.iv[I::TOOBIG] == 0 { return; }
                w.iv[1] = 63;
                lbl = 400;
            }
            40 => {
                if w.iv[I::TOOBIG] != 0 { w.iv[1] = 65; lbl = 400; continue; }
                // 50
                let dg1 = w.iv[I::DG] as usize;
                if w.iv[I::DTYPE] > 0 {
                    let (mut k, mut j) = (dg1, 0);
                    for i in 1..=n { j += i; w.m[k] = w.m[h + j]; k += 1; }
                    let iv = w.iv.clone();
                    dd7dup(&mut w.m, &iv, d, dg1 - 1, n);
                }
                // 70
                let mut k = dg1;
                for i in 1..=n { w.m[k] = w.m[g + i] / w.m[d + i]; k += 1; }
                w.m[V::DGNORM] = dv2nrm(&w.m, n, dg1 - 1);
                let mut k = 1;
                for i in 1..=n {
                    let t = 1.0 / w.m[d + i];
                    for j in 1..=i {
                        w.m[h + k] = t * w.m[h + k] / w.m[d + j];
                        k += 1;
                    }
                }
                if w.iv[I::CNVCOD] != 0 { lbl = 390; continue; }
                if w.iv[I::MODE] == 0 { lbl = 350; continue; }
                w.m[V::RADIUS] = w.m[V::LMAX0] / (1.0 + w.m[V::PHMXFC]);
                w.iv[I::MODE] = 0;
                lbl = 110;
            }
            110 => { w.ditsum(g); lbl = 120; }
            120 => {
                let k = w.iv[I::NITER];
                if k >= w.iv[I::MXITER] { w.iv[1] = 10; lbl = 400; continue; }
                lbl = 130;
            }
            130 => {
                let k = w.iv[I::NITER];
                w.iv[I::NITER] = k + 1;
                x01 = w.iv[I::X0];
                w.m[V::F0] = w.m[V::F];
                w.iv[I::IRC] = 4;
                w.iv[I::KAGQT] = -1;
                dv7cpy(&mut w.m, n, b(x01), x);
                if k != 0 {
                    step1 = w.iv[I::STEP];
                    let mut kk = step1 as usize;
                    for i in 1..=n { w.m[kk] *= w.m[d + i]; kk += 1; }
                    w.m[V::RADIUS] = w.m[V::RADFAC] * dv2nrm(&w.m, n, b(step1));
                }
                lbl = 170; // 150: STOPX() is .FALSE.
            }
            160 => {
                if w.m[V::F] >= w.m[V::F0] { lbl = 170; continue; }
                w.m[V::RADFAC] = 1.0;
                lbl = 130;
            }
            170 => {
                if w.iv[I::NFCALL] < w.iv[I::MXFCAL] { lbl = 190; continue; }
                w.iv[1] = 9;
                if w.m[V::F] >= w.m[V::F0] { lbl = 400; continue; }
                w.iv[I::CNVCOD] = w.iv[1];
                lbl = 340;
            }
            190 => {
                step1 = w.iv[I::STEP];
                let dg1 = w.iv[I::DG];
                let l = w.iv[I::LMAT];
                let w1 = w.iv[W];
                let mut ka = w.iv[I::KAGQT];
                dg7qts(&mut w.m, d, b(dg1), h, &mut ka, b(l), n, b(step1), b(w1));
                w.iv[I::KAGQT] = ka;
                if w.iv[I::IRC] == 6 {
                    if w.iv[I::RESTOR] != 2 { lbl = 220; continue; }
                    rstrst = 2;
                    lbl = 230;
                    continue;
                }
                // 200
                w.iv[I::TOOBIG] = 0;
                if w.m[V::DSTNRM] <= 0.0 { lbl = 220; continue; }
                if w.iv[I::IRC] == 5 && !(w.m[V::RADFAC] <= 1.0) && !(w.m[V::PREDUC] > 1.2 * w.m[V::FDIF]) {
                    if w.iv[I::RESTOR] != 2 { lbl = 220; continue; }
                    rstrst = 0;
                    lbl = 230;
                    continue;
                }
                // 210
                x01 = w.iv[I::X0];
                step1 = w.iv[I::STEP];
                dv2axy(&mut w.m, n, x, 1.0, b(step1), b(x01));
                w.iv[I::NFCALL] += 1;
                w.iv[1] = 1;
                return;
            }
            220 => { rstrst = 3; lbl = 230; }
            230 => {
                x01 = w.iv[I::X0];
                w.m[V::RELDX] = drldst(&w.m, n, d, x, b(x01));
                da7sst(w);
                step1 = w.iv[I::STEP];
                lstgst = w.iv[I::STLSTG];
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
                // 270
                let k = w.iv[I::IRC];
                lbl = match k {
                    2..=4 => 310,
                    6 => { w.m[V::RADIUS] = w.m[V::LMAXS]; 190 }
                    7..=12 => {
                        w.iv[I::CNVCOD] = k - 4;
                        if w.m[V::F] >= w.m[V::F0] || w.iv[I::XIRC] == 14 { 390 } else { w.iv[I::XIRC] = 14; 310 }
                    }
                    13 => { w.iv[1] = 64; 400 }
                    14 => 350,
                    _ => { w.m[V::RADIUS] = w.m[V::RADFAC] * w.m[V::DSTNRM]; 170 } // 1, 5 (and 280's fall-through)
                };
            }
            310 => {
                if w.iv[I::IRC] == 3 {
                    let mut temp1 = lstgst as usize;
                    let mut k = x01 as usize;
                    let mut s1 = step1 as usize;
                    for i in 1..=n {
                        w.m[k] = w.m[d + i] * w.m[s1];
                        k += 1;
                        s1 += 1;
                    }
                    ds7lvm(&mut w.m, n, temp1 - 1, h, x01 as usize - 1);
                    for i in 1..=n {
                        w.m[temp1] = w.m[d + i] * w.m[temp1] + w.m[g + i];
                        temp1 += 1;
                    }
                }
                lbl = 340;
            }
            340 => {
                w.iv[I::NGCALL] += 1;
                w.iv[I::TOOBIG] = 0;
                w.iv[1] = 2;
                return;
            }
            350 => {
                w.iv[1] = 2;
                if w.iv[I::IRC] != 3 { lbl = 110; continue; }
                let temp1 = w.iv[I::STLSTG];
                step1 = w.iv[I::STEP];
                let mut k = temp1 as usize;
                for i in 1..=n {
                    w.m[k] = (w.m[k] - w.m[g + i]) / w.m[d + i];
                    k += 1;
                }
                if dv2nrm(&w.m, n, b(temp1)) <= w.m[V::DGNORM] * w.m[V::TUNER4]
                    || !(dd7tpr(&w.m, n, g, b(step1)) >= w.m[V::GTSTEP] * w.m[V::TUNER5]) {
                    w.m[V::RADFAC] = w.m[V::INCFAC];
                }
                lbl = 110;
            }
            390 => {
                w.iv[1] = w.iv[I::CNVCOD];
                w.iv[I::CNVCOD] = 0;
                lbl = 400;
            }
            400 => { w.ditsum(g); return; }
            _ => unreachable!("drmnh label {lbl}"),
        }
    }
}
