//! Bounds with an analytic Hessian: DRMNHB, DG7QSB (bounded Moré–Sorensen
//! step), DS7BQN (backtrack onto the bounds) and DS7IPR (permute a packed
//! symmetric matrix), line for line.

use super::assess::da7sst;
use super::bounds::{dq7rsh, dv7ipr, dv7shf, i7pnvr, i7shft};
use super::gqts::{dd7dup, dg7qts, ds7lvm};
use super::kernels::*;
use super::setup::{divset, dparck};
use super::{iv as I, vx as V, Ws};

const DTOL: usize = 59;
const W: usize = 34;
const N0: usize = 41;
const NC: usize = 48;

#[inline] fn b(k: i32) -> usize { k as usize - 1 }
#[inline] fn lo(m: &[f64], bb: usize, j: usize) -> f64 { m[bb + 2 * j - 1] }
#[inline] fn up(m: &[f64], bb: usize, j: usize) -> f64 { m[bb + 2 * j] }

/// DS7IPR(P, IP, H): H := P' H P for the permutation ip (packed lower triangle).
pub(crate) fn ds7ipr(m: &mut [f64], iv: &mut [i32], p: usize, ip: usize, h: usize) {
    for i in 1..=p {
        let mut j = iv[ip + i];
        if j == i as i32 { continue; }
        iv[ip + i] = j.abs();
        if j < 0 { continue; }
        let mut k = i as i32;
        loop {
            let (mut j1, mut k1) = (j as usize, k as usize);
            if j > k { j1 = k as usize; k1 = j as usize; }
            let kmj = k1 - j1;
            let mut l = j1 as i64 - 1;
            let mut jm = j1 * (j1 - 1) / 2;
            let mut km = k1 * (k1 - 1) / 2;
            if l > 0 {
                for _ in 1..=l {
                    jm += 1;
                    km += 1;
                    m.swap(h + jm, h + km);
                }
            }
            km += 1;
            let kk = km + kmj;
            jm += 1;
            m.swap(h + jm, h + kk);
            let jj1 = l as usize;
            l = kmj as i64 - 1;
            if l > 0 {
                for mm in 1..=l as usize {
                    jm = jm + jj1 + mm;
                    km += 1;
                    m.swap(h + jm, h + km);
                }
            }
            if k1 < p {
                let l = p - k1;
                let k1m = k1 - 1;
                km = kk;
                for mm in 1..=l {
                    km = km + k1m + mm;
                    jm = km - kmj;
                    m.swap(h + jm, h + km);
                }
            }
            // 80
            k = j;
            j = iv[ip + k as usize];
            iv[ip + k as usize] = -j;
            if j <= i as i32 { break; }
        }
    }
}

/// DS7BQN(B, D, DST, IPIV, IPIV1, IPIV2, KB, L, LV, NS, P, P1, STEP, TD, TG, V, W, X, X0).
#[allow(clippy::too_many_arguments)]
fn ds7bqn(m: &mut [f64], iv: &mut [i32], bb: usize, d: usize, dst: usize, ipiv: usize, ipiv1: usize, ipiv2: usize,
          kb: &mut i32, l: usize, ns: &mut i32, p: usize, p1: &mut usize, step: usize, td: usize, tg: usize,
          w: usize, x: usize, x0: usize) {
    const FUDGE: f64 = 1.0001;
    let dstmax = FUDGE * (1.0 + m[V::PHMXFC]) * m[V::RADIUS];
    let dstmin = (1.0 + m[V::PHMNFC]) * m[V::RADIUS];
    let mut dst1 = 0.0;
    let meps2 = 2.0 * dr7mdc(3);
    let p0 = *p1;
    *ns = 0;
    for i in 1..=p { iv[ipiv1 + i] = i as i32; iv[ipiv2 + i] = i as i32; }
    for i in 1..=*p1 { m[w + i] = -m[step + i] * m[td + i]; }
    let alpha = m[V::STPPAR].abs();
    m[V::PREDUC] = 0.0;
    let mut gts = -m[V::GTSTEP];
    if *kb < 0 { dv7scp(m, p, dst, 0.0); }
    *kb = 1;
    'l30: loop {
        let mut t = 1.0_f64;
        let mut k: i64 = 0;
        for i in 1..=*p1 {
            let j = iv[ipiv + i] as usize;
            let dx = m[w + i] / m[d + j];
            let xi = m[x + j] - dx;
            let ti;
            if xi < lo(m, bb, j) {
                ti = (m[x + j] - lo(m, bb, j)) / dx;
                k = -(i as i64);
            } else if xi <= up(m, bb, j) {
                continue;
            } else {
                ti = (m[x + j] - up(m, bb, j)) / dx;
                k = i as i64;
            }
            // 50
            if t <= ti { continue; }
            t = ti;
        }
        if p > *p1 { dv7cpy(m, p - *p1, step + *p1, dst + *p1); }
        dv2axy(m, *p1, step, -t, w, dst);
        let dst0 = dst1;
        dst1 = dv2nrm(m, p, step);
        if !(dst1 <= dstmax) {
            if *p1 < p0 {
                if dst0 < dstmin { *kb = 0; }
                break 'l30;
            }
            k = 0; // 70
        }
        // 80
        m[V::DSTNRM] = dst1;
        dv7cpy(m, *p1, dst, step);
        let t1 = 1.0 - t;
        for i in 1..=*p1 { m[tg + i] *= t1; }
        if alpha > 0.0 { dv2axy(m, *p1, tg, t * alpha, w, tg); }
        m[V::PREDUC] += t * ((1.0 - 0.5 * t) * gts + 0.5 * alpha * t * dd7tpr(m, *p1, w, w));
        if k == 0 { break 'l30; }
        let p1m1 = *p1 - 1;
        let j = k.unsigned_abs() as usize;
        if j != *p1 {
            *ns += 1;
            iv[ipiv2 + *p1] = j as i32;
            dq7rsh(m, j, *p1, l, w);
            i7shft(iv, *p1, j as i32, ipiv);
            i7shft(iv, *p1, j as i32, ipiv1);
            dv7shf(m, *p1, j, tg);
            dv7shf(m, *p1, j, dst);
        }
        // 100
        if k < 0 { iv[ipiv + *p1] = -iv[ipiv + *p1]; }
        *p1 = p1m1;
        if *p1 == 0 { break 'l30; }
        dl7ivm(m, *p1, w, l, tg);
        gts = dd7tpr(m, *p1, w, w);
        dl7itv(m, *p1, w, l, w);
    }
    // 110
    for i in 1..=p {
        let j = iv[ipiv + i].unsigned_abs() as usize;
        m[step + j] = m[dst + i] / m[d + j];
    }
    if *p1 < p0 {
        for i in *p1 + 1..=p0 {
            let mut j = iv[ipiv + i];
            let mut t = meps2;
            if j <= 0 {
                t = -t;
                j = -j;
                iv[ipiv + i] = j;
            }
            let j = j as usize;
            t *= m[x + j].abs().max(m[x0 + j].abs());
            m[step + j] += t;
        }
    }
    dv2axy(m, p, x, 1.0, step, x0);
    if *ns > 0 { dv7ipr(m, iv, p0, ipiv1, td); }
}

/// DG7QSB(B, D, DIHDI, G, IPIV, IPIV1, IPIV2, KA, L, LV, P, P0, PC, STEP, TD, TG, V, W, X, X0).
#[allow(clippy::too_many_arguments)]
fn dg7qsb(m: &mut [f64], iv: &mut [i32], bb: usize, d: usize, dihdi: usize, g: usize, ipiv: usize, ipiv1: usize,
          ipiv2: usize, ka: &mut i32, l: usize, p: usize, p0: &mut i32, pc: usize, step: usize, td: usize,
          tg: usize, w: usize, x: usize, x0: usize) {
    let mut p1 = pc;
    let (mut nred, mut ds0) = (0.0, 0.0);
    if *ka >= 0 {
        nred = m[V::NREDUC];
        ds0 = m[V::DST0];
    } else {
        *p0 = 0;
        *ka = -1;
    }
    // 20
    let mut kinit = -1;
    if *p0 == p1 as i32 { kinit = *ka; }
    dv7cpy(m, p, x, x0);
    let mut pred = 0.0;
    let rad = m[V::RADIUS];
    let mut kb = -1;
    m[V::DSTNRM] = 0.0;
    if p1 == 0 {
        nred = 0.0;
        ds0 = 0.0;
        dv7scp(m, p, step, 0.0);
    } else {
        dv7cpy(m, p, td, d);
        dv7ipr(m, iv, p, ipiv, td);
        dv7vmp(m, p, tg, g, d, -1);
        dv7ipr(m, iv, p, ipiv, tg);
        loop {
            let mut k = kinit;
            kinit = -1;
            m[V::RADIUS] = rad - m[V::DSTNRM];
            dg7qts(m, td, tg, dihdi, &mut k, l, p1, step, w);
            *p0 = p1 as i32;
            if *ka < 0 {
                nred = m[V::NREDUC];
                ds0 = m[V::DST0];
            }
            *ka = k;
            m[V::RADIUS] = rad;
            let p10 = p1;
            let mut ns = 0;
            ds7bqn(m, iv, bb, d, step + p, ipiv, ipiv1, ipiv2, &mut kb, l, &mut ns, p, &mut p1, step, td, tg, w, x, x0);
            if ns > 0 { ds7ipr(m, iv, p10, ipiv1, dihdi); }
            pred += m[V::PREDUC];
            if ns != 0 { *p0 = 0; }
            if kb > 0 { break; }
        }
    }
    // 60
    m[V::DST0] = ds0;
    m[V::NREDUC] = nred;
    m[V::PREDUC] = pred;
    m[V::GTSTEP] = dd7tpr(m, p, g, step);
}

/// DRMNHB(B, D, FX, G, H, IV, LH, LIV, LV, N, V, X).
pub(crate) fn drmnhb(w: &mut Ws, bb: usize, d: usize, fx: f64, g: usize, h: usize) {
    let n = w.n;
    let x = w.xb;
    let nn1o2 = (n * (n + 1) / 2) as i32;
    let ni = n as i32;
    let mut rstrst = 0;
    let (mut x01, mut step1, mut lstgst) = (0i32, 0i32, 0i32);
    let mut lbl: u32 = match w.iv[1] {
        1 => 50,
        2 => 60,
        _ => {
            if w.iv[1] == 0 { divset(w); }
            if (12..=13).contains(&w.iv[1]) {
                w.iv[I::VNEED] += (n * (n + 27) / 2 + 7) as i32;
                w.iv[I::IVNEED] += 3 * ni;
            }
            dparck(w, d);
            let i = w.iv[1] - 2;
            if i > 12 { return; }
            match i { 1..=6 => 250, 7 | 9 => 190, 8 => 150, 12 => 30, _ => 20 }
        }
    };
    loop {
        match lbl {
            20 => {
                w.iv[DTOL] = w.iv[I::LMAT] + nn1o2;
                w.iv[I::X0] = w.iv[DTOL] + 2 * ni;
                w.iv[I::STEP] = w.iv[I::X0] + 2 * ni;
                w.iv[I::DG] = w.iv[I::STEP] + 3 * ni;
                w.iv[W] = w.iv[I::DG] + 2 * ni;
                w.iv[I::NEXTV] = w.iv[W] + 4 * ni + 7;
                w.iv[I::NEXTIV] = w.iv[I::PERM] + 3 * ni;
                if w.iv[1] == 13 { w.iv[1] = 14; return; }
                lbl = 30;
            }
            30 => {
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
                w.iv[NC] = ni;
                w.m[V::RAD0] = 0.0;
                w.m[V::STPPAR] = 0.0;
                if w.m[V::DINIT] >= 0.0 { let c = w.m[V::DINIT]; dv7scp(&mut w.m, n, d, c); }
                let k = w.iv[DTOL];
                if w.m[V::DTINIT] > 0.0 { let c = w.m[V::DTINIT]; dv7scp(&mut w.m, n, b(k), c); }
                let k = k + ni;
                if w.m[V::D0INIT] > 0.0 { let c = w.m[V::D0INIT]; dv7scp(&mut w.m, n, b(k), c); }
                let mut ipi = w.iv[I::PERM] as usize;
                let mut bad = false;
                for i in 1..=n {
                    w.iv[ipi] = i as i32;
                    ipi += 1;
                    if lo(&w.m, bb, i) > up(&w.m, bb, i) { bad = true; break; }
                }
                if bad { w.iv[1] = 82; lbl = 440; continue; }
                w.iv[1] = 1;
                lbl = 450;
            }
            50 => {
                w.m[V::F] = fx;
                if w.iv[I::MODE] >= 0 { lbl = 250; continue; }
                w.m[V::F0] = fx;
                w.iv[1] = 2;
                if w.iv[I::TOOBIG] == 0 { return; }
                w.iv[1] = 63;
                lbl = 440;
            }
            60 => {
                if w.iv[I::TOOBIG] != 0 { w.iv[1] = 65; lbl = 440; continue; }
                // 70
                let dg1 = w.iv[I::DG] as usize;
                if w.iv[I::DTYPE] > 0 {
                    let (mut k, mut j) = (dg1, 0);
                    for i in 1..=n { j += i; w.m[k] = w.m[h + j]; k += 1; }
                    let iv = w.iv.clone();
                    dd7dup(&mut w.m, &iv, d, dg1 - 1, n);
                }
                // 90
                dv7vmp(&mut w.m, n, dg1 - 1, g, d, -1);
                let mut k = 1;
                for i in 1..=n {
                    let t = 1.0 / w.m[d + i];
                    for j in 1..=i {
                        w.m[h + k] = t * w.m[h + k] / w.m[d + j];
                        k += 1;
                    }
                }
                let perm = w.iv[I::PERM] as usize;
                let mut ipi = perm;
                let mut ipn = ipi + n;
                let ipiv2 = ipn - 1;
                i7pnvr(&mut w.iv, n, ipn - 1, ipi - 1);
                let kc = w.iv[NC];
                for i in 1..=n {
                    let mut free = !(lo(&w.m, bb, i) >= up(&w.m, bb, i));
                    if free {
                        let xi = w.m[x + i];
                        let gi = w.m[g + i];
                        if (xi <= lo(&w.m, bb, i) && gi > 0.0) || (xi >= up(&w.m, bb, i) && gi < 0.0) { free = false; }
                    }
                    if free {
                        w.iv[ipi] = i as i32;
                        ipi += 1;
                        let j = ipiv2 + i;
                        if w.iv[j] > kc { w.iv[I::CNVCOD] = 0; }
                    } else {
                        ipn -= 1;
                        w.iv[ipn] = i as i32;
                    }
                }
                w.iv[NC] = (ipn - perm) as i32;
                ds7ipr(&mut w.m, &mut w.iv, n, perm - 1, h);
                dv7ipr(&mut w.m, &w.iv, n, perm - 1, dg1 - 1);
                w.m[V::DGNORM] = 0.0;
                if w.iv[NC] > 0 { w.m[V::DGNORM] = dv2nrm(&w.m, w.iv[NC] as usize, dg1 - 1); }
                if w.iv[I::CNVCOD] != 0 { lbl = 430; continue; }
                if w.iv[I::MODE] == 0 { lbl = 380; continue; }
                w.m[V::RADIUS] = w.m[V::LMAX0] / (1.0 + w.m[V::PHMXFC]);
                w.iv[I::MODE] = 0;
                lbl = 140;
            }
            140 => { w.ditsum(g); lbl = 150; }
            150 => {
                let k = w.iv[I::NITER];
                if k >= w.iv[I::MXITER] { w.iv[1] = 10; lbl = 440; continue; }
                lbl = 160;
            }
            160 => {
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
                    let t = w.m[V::RADFAC] * dv2nrm(&w.m, n, b(step1));
                    if w.m[V::RADFAC] < 1.0 || t > w.m[V::RADIUS] { w.m[V::RADIUS] = t; }
                }
                lbl = 200; // 180: STOPX() is .FALSE.
            }
            190 => {
                if w.m[V::F] >= w.m[V::F0] { lbl = 200; continue; }
                w.m[V::RADFAC] = 1.0;
                lbl = 160;
            }
            200 => {
                if w.iv[I::NFCALL] < w.iv[I::MXFCAL] { lbl = 220; continue; }
                w.iv[1] = 9;
                if w.m[V::F] >= w.m[V::F0] { lbl = 440; continue; }
                w.iv[I::CNVCOD] = w.iv[1];
                lbl = 370;
            }
            220 => {
                step1 = w.iv[I::STEP];
                let l = w.iv[I::LMAT];
                let w1 = w.iv[W];
                let ipi = w.iv[I::PERM];
                let ipn = ipi + ni;
                let ipiv2 = ipn + ni;
                let tg1 = w.iv[I::DG];
                let td1 = tg1 + ni;
                x01 = w.iv[I::X0];
                let x11 = x01 + ni;
                let mut ka = w.iv[I::KAGQT];
                let mut p0 = w.iv[N0];
                let pc = w.iv[NC] as usize;
                dg7qsb(&mut w.m, &mut w.iv, bb, d, h, g, b(ipi), b(ipn), b(ipiv2), &mut ka, b(l), n, &mut p0, pc,
                       b(step1), b(td1), b(tg1), b(w1), b(x11), b(x01));
                w.iv[I::KAGQT] = ka;
                w.iv[N0] = p0;
                if w.iv[I::IRC] == 6 {
                    if w.iv[I::RESTOR] != 2 { lbl = 250; continue; }
                    rstrst = 2;
                    lbl = 260;
                    continue;
                }
                // 230
                w.iv[I::TOOBIG] = 0;
                if w.m[V::DSTNRM] <= 0.0 { lbl = 250; continue; }
                if w.iv[I::IRC] == 5 && !(w.m[V::RADFAC] <= 1.0) && !(w.m[V::PREDUC] > 1.2 * w.m[V::FDIF]) {
                    if w.iv[I::RESTOR] != 2 { lbl = 250; continue; }
                    rstrst = 0;
                    lbl = 260;
                    continue;
                }
                // 240
                dv2axy(&mut w.m, n, x, 1.0, b(step1), b(x01));
                w.iv[I::NFCALL] += 1;
                w.iv[1] = 1;
                lbl = 450;
            }
            250 => { rstrst = 3; lbl = 260; }
            260 => {
                x01 = w.iv[I::X0];
                w.m[V::RELDX] = drldst(&w.m, n, d, x, b(x01));
                da7sst(w);
                step1 = w.iv[I::STEP];
                lstgst = step1 + 2 * ni;
                match w.iv[I::RESTOR] + 1 {
                    2 => dv7cpy(&mut w.m, n, x, b(x01)),
                    3 => dv7cpy(&mut w.m, n, b(lstgst), x),
                    4 => {
                        dv7cpy(&mut w.m, n, x, b(lstgst));
                        dv2axy(&mut w.m, n, b(step1), -1.0, b(x01), x);
                        w.m[V::RELDX] = drldst(&w.m, n, d, x, b(x01));
                        w.iv[I::RESTOR] = rstrst;
                    }
                    _ => {}
                }
                // 300
                let k = w.iv[I::IRC];
                lbl = match k {
                    2..=4 => 340,
                    6 => { w.m[V::RADIUS] = w.m[V::LMAXS]; 220 }
                    7..=12 => {
                        w.iv[I::CNVCOD] = k - 4;
                        if w.m[V::F] >= w.m[V::F0] || w.iv[I::XIRC] == 14 { 430 } else { w.iv[I::XIRC] = 14; 340 }
                    }
                    13 => { w.iv[1] = 64; 440 }
                    14 => 380,
                    _ => { w.m[V::RADIUS] = w.m[V::RADFAC] * w.m[V::DSTNRM]; 200 } // 1, 5 -> 310 -> 180
                };
            }
            340 => {
                if w.iv[I::IRC] == 3 {
                    let temp1 = lstgst as usize;
                    let mut k = temp1;
                    let step0 = step1 as usize - 1;
                    let mut ipi = w.iv[I::PERM] as usize;
                    for _ in 1..=n {
                        let j = w.iv[ipi] as usize;
                        ipi += 1;
                        w.m[k] = w.m[d + j] * w.m[step0 + j];
                        k += 1;
                    }
                    ds7lvm(&mut w.m, n, x01 as usize - 1, h, temp1 - 1);
                    let temp0 = temp1 - 1;
                    let mut ipi = w.iv[I::PERM] as usize;
                    let mut xk = x01 as usize;
                    for _ in 1..=n {
                        let j = w.iv[ipi] as usize;
                        ipi += 1;
                        w.m[temp0 + j] = w.m[d + j] * w.m[xk] + w.m[g + j];
                        xk += 1;
                    }
                }
                lbl = 370;
            }
            370 => {
                w.iv[I::NGCALL] += 1;
                w.iv[I::TOOBIG] = 0;
                w.iv[1] = 2;
                lbl = 450;
            }
            380 => {
                w.iv[1] = 2;
                if w.iv[I::IRC] != 3 { lbl = 140; continue; }
                step1 = w.iv[I::STEP];
                let temp1 = step1 + 2 * ni;
                let mut k = temp1 as usize;
                for i in 1..=n {
                    w.m[k] = (w.m[k] - w.m[g + i]) / w.m[d + i];
                    k += 1;
                }
                if dv2nrm(&w.m, n, b(temp1)) <= w.m[V::DGNORM] * w.m[V::TUNER4]
                    || !(dd7tpr(&w.m, n, g, b(step1)) >= w.m[V::GTSTEP] * w.m[V::TUNER5]) {
                    w.m[V::RADFAC] = w.m[V::INCFAC];
                }
                lbl = 140;
            }
            430 => {
                w.iv[1] = w.iv[I::CNVCOD];
                w.iv[I::CNVCOD] = 0;
                lbl = 440;
            }
            440 => { w.ditsum(g); return; }
            450 => {
                for i in 1..=n {
                    if w.m[x + i] < lo(&w.m, bb, i) { w.m[x + i] = lo(&w.m, bb, i); }
                    if w.m[x + i] > up(&w.m, bb, i) { w.m[x + i] = up(&w.m, bb, i); }
                }
                return;
            }
            _ => unreachable!("drmnhb label {lbl}"),
        }
    }
}
