//! Simple bounds: DRMNGB (double-dogleg/BFGS with bounds), DRMNFB (its
//! finite-difference driver), DS3GRD (bound-respecting differences),
//! DD7DGB (the bounded double-dogleg step) and the QR / permutation helpers
//! they share, line for line. Integer arrays inside iv are bases too:
//! IV(IPI) passed as an array is base IPI - 1 into `iv`.

use r2_kernel::smath;
use super::assess::{da7sst, dd7dog};
use super::kernels::*;
use super::setup::{divset, dparck};
use super::{iv as I, vx as V, Ws};

#[inline] fn b(k: i32) -> usize { k as usize - 1 }
/// B(1,J) and B(2,J) for bounds stored at base `bb`.
#[inline] fn lo(m: &[f64], bb: usize, j: usize) -> f64 { m[bb + 2 * j - 1] }
#[inline] fn up(m: &[f64], bb: usize, j: usize) -> f64 { m[bb + 2 * j] }

/// DV7IPR (port.c): x[i] := x[ip[i]].
pub(crate) fn dv7ipr(m: &mut [f64], iv: &[i32], n: usize, ip: usize, x: usize) {
    let c: Vec<f64> = (1..=n).map(|i| m[x + iv[ip + i] as usize]).collect();
    for i in 1..=n { m[x + i] = c[i - 1]; }
}

/// I7PNVR (port.c): x = inverse of permutation y.
pub(crate) fn i7pnvr(iv: &mut [i32], n: usize, x: usize, y: usize) {
    for i in 1..=n { let k = iv[y + i] as usize; iv[x + k] = i as i32; }
}

/// I7SHFT(N, K, X): cyclic shift of integers.
pub(crate) fn i7shft(iv: &mut [i32], n: usize, k: i32, x: usize) {
    if k >= 0 {
        let k = k as usize;
        if k >= n { return; }
        let t = iv[x + k];
        for i in k..n { iv[x + i] = iv[x + i + 1]; }
        iv[x + n] = t;
    } else {
        let k1 = (-k) as usize;
        if k1 >= n { return; }
        let t = iv[x + n];
        for ii in 1..=n - k1 {
            let i = n - ii;
            iv[x + i + 1] = iv[x + i];
        }
        iv[x + k1] = t;
    }
}

/// DV7SHF(N, K, X): move x(k) to the end.
pub(crate) fn dv7shf(m: &mut [f64], n: usize, k: usize, x: usize) {
    if k >= n { return; }
    let t = m[x + k];
    for i in k..n { m[x + i] = m[x + i + 1]; }
    m[x + n] = t;
}

/// DH2RFG(A, B, X, Y, Z): a 2x2 Householder reflection.
pub(crate) fn dh2rfg(a: f64, b: f64) -> (f64, f64, f64, f64) {
    if b == 0.0 { return (a, 0.0, 0.0, 0.0); }
    let t = a.abs() + b.abs();
    let mut a1 = a / t;
    let b1 = b / t;
    let mut c = (a1 * a1 + b1 * b1).sqrt();
    if a1 > 0.0 { c = -c; }
    a1 -= c;
    let z = b1 / a1;
    let x = a1 / c;
    let y = b1 / c;
    (t * c, x, y, z)
}

/// DH2RFA(1, A, B, X, Y, Z) on single elements.
#[inline]
pub(crate) fn dh2rfa1(m: &mut [f64], a: usize, bi: usize, x: f64, y: f64, z: f64) {
    let t = m[a] * x + m[bi] * y;
    m[a] += t;
    m[bi] += t * z;
}

/// DQ7RSH(K, P, .FALSE., QTR, R, W): permute column k of packed R to the end
/// and restore triangularity.
pub(crate) fn dq7rsh(m: &mut [f64], k: usize, p: usize, r: usize, w: usize) {
    if k >= p { return; }
    let km1 = k - 1;
    let mut k1 = k * km1 / 2;
    dv7cpy(m, k, w, r + k1);
    let mut wj = m[w + k];
    let pm1 = p - 1;
    let mut j1 = k1 + km1;
    for j in k..=pm1 {
        let jm1 = j - 1;
        let jp1 = j + 1;
        if jm1 > 0 { dv7cpy(m, jm1, r + k1, r + j1 + 1); }
        j1 += jp1;
        k1 += j;
        let a = m[r + j1];
        let bb = m[r + j1 + 1];
        let (x, z);
        if bb == 0.0 {
            m[r + k1] = a;
            x = 0.0;
            z = 0.0;
        } else {
            let (h, hx, hy, hz) = dh2rfg(a, bb);
            m[r + k1] = h;
            x = hx;
            z = hz;
            if j != pm1 {
                let mut i1 = j1;
                for i in jp1..=pm1 {
                    i1 += i;
                    dh2rfa1(m, r + i1, r + i1 + 1, hx, hy, hz);
                }
            }
        }
        let t = x * wj;
        m[w + j] = wj + t;
        wj = t * z;
    }
    m[w + p] = wj;
    dv7cpy(m, p, r + k1, w);
}

/// DD7DGB(B, D, DIG, DST, G, IPIV, KA, L, LV, P, PC, NWTST, STEP, TD, TG, V, W, X0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dd7dgb(m: &mut [f64], iv: &mut [i32], bb: usize, d: usize, dig: usize, dst: usize, g: usize,
                     ipiv: usize, ka: &mut i32, l: usize, p: usize, pc: usize, nwtst: usize, step: usize,
                     td: usize, tg: usize, w: usize, x0: usize) {
    let meps2 = 2.0 * dr7mdc(3);
    let gnorm0 = m[V::DGNORM];
    m[V::DSTNRM] = 0.0;
    // DNWTST and NRED are unset in the Fortran when KA < 0 and PC = 0
    let (mut dnwtst, mut nred) = (0.0, 0.0);
    if *ka >= 0 {
        dnwtst = m[V::DST0];
        nred = m[V::NREDUC];
    }
    let mut pred = 0.0;
    m[V::STPPAR] = 0.0;
    let rad = m[V::RADIUS];
    let mut p1 = pc;
    if pc == 0 {
        dnwtst = 0.0;
        dv7scp(m, p, step, 0.0);
    } else {
        dv7cpy(m, p, td, d);
        dv7ipr(m, iv, p, ipiv, td);
        dv7scp(m, pc, dst, 0.0);
        dv7cpy(m, p, tg, g);
        dv7ipr(m, iv, p, ipiv, tg);
        'l30: loop {
            dl7ivm(m, p1, nwtst, l, tg);
            let ghinvg = dd7tpr(m, p1, nwtst, nwtst);
            m[V::NREDUC] = 0.5 * ghinvg;
            dl7itv(m, p1, nwtst, l, nwtst);
            dv7vmp(m, p1, step, nwtst, td, 1);
            m[V::DST0] = dv2nrm(m, pc, step);
            if *ka < 0 {
                *ka = 0;
                dnwtst = m[V::DST0];
                nred = m[V::NREDUC];
            }
            // 40
            m[V::RADIUS] = rad - m[V::DSTNRM];
            if m[V::RADIUS] <= 0.0 { break 'l30; }
            dv7vmp(m, p1, dig, tg, td, -1);
            let gnorm = dv2nrm(m, p1, dig);
            if gnorm <= 0.0 { break 'l30; }
            m[V::DGNORM] = gnorm;
            dv7vmp(m, p1, dig, dig, td, -1);
            dl7tvm(m, p1, w, l, dig);
            m[V::GTHG] = dv2nrm(m, p1, w);
            *ka += 1;
            dd7dog(m, dig, p1, nwtst, step);
            let mut t = 1.0_f64;
            let mut k: i64 = 0;
            for i in 1..=p1 {
                let j = iv[ipiv + i] as usize;
                let x0i = m[x0 + j] + m[dst + i] / m[td + i];
                let xi = x0i + m[step + i];
                let (ti, jj): (f64, i64);
                if xi < lo(m, bb, j) {
                    ti = (lo(m, bb, j) - x0i) / m[step + i];
                    jj = -(i as i64);
                } else if xi <= up(m, bb, j) {
                    continue;
                } else {
                    ti = (up(m, bb, j) - x0i) / m[step + i];
                    jj = i as i64;
                }
                // 60
                if t <= ti { continue; }
                k = jj;
                t = ti;
            }
            dv7vmp(m, p1, step, step, td, 1);
            dv2axy(m, p1, dst, t, step, dst);
            m[V::DSTNRM] = dv2nrm(m, pc, dst);
            let t1 = t * m[V::GRDFAC];
            let mut t2 = t * m[V::NWTFAC];
            let h = m[V::GTHG] * t1;
            pred = pred - t1 * gnorm * ((t2 + 1.0) * gnorm) - t2 * (1.0 + 0.5 * t2) * ghinvg - 0.5 * (h * h);
            if k == 0 { break 'l30; }
            dl7vml(m, p1, w, l, w);
            t2 = 1.0 - t2;
            for i in 1..=p1 { m[tg + i] = t2 * m[tg + i] - t1 * m[w + i]; }
            let p1m1 = p1 - 1;
            let j = k.unsigned_abs() as usize;
            if j != p1 {
                dq7rsh(m, j, p1, l, w);
                i7shft(iv, p1, j as i32, ipiv);
                dv7shf(m, p1, j, tg);
                dv7shf(m, p1, j, td);
                dv7shf(m, p1, j, dst);
            }
            // 90
            if k < 0 { iv[ipiv + p1] = -iv[ipiv + p1]; }
            p1 = p1m1;
            if p1 == 0 { break 'l30; }
        }
        // 100
        dv7scp(m, p, step, 0.0);
        for i in 1..=pc {
            let j = iv[ipiv + i].unsigned_abs() as usize;
            m[step + j] = m[dst + i] / m[td + i];
        }
        if p1 < pc {
            dv2axy(m, p, td, 1.0, step, x0);
            for i in p1 + 1..=pc {
                let mut j = iv[ipiv + i];
                let mut t = meps2;
                if j <= 0 {
                    t = -t;
                    j = -j;
                    iv[ipiv + i] = j;
                }
                let j = j as usize;
                t *= m[td + j].abs().max(m[x0 + j].abs());
                m[step + j] += t;
            }
        }
    }
    // 140
    m[V::DGNORM] = gnorm0;
    m[V::NREDUC] = nred;
    m[V::PREDUC] = pred;
    m[V::RADIUS] = rad;
    m[V::DST0] = dnwtst;
    m[V::GTSTEP] = dd7tpr(m, p, step, g);
}

/// DRMNGB(B, D, FX, G, IV, LIV, LV, N, V, X).
pub(crate) fn drmngb(w: &mut Ws, bb: usize, d: usize, fx: f64, g: usize) {
    let n = w.n;
    let x = w.xb;
    let mut rstrst = 0;
    let (mut x01, mut step1, mut temp1);
    let mut lbl: u32 = match w.iv[1] {
        1 => 70,
        2 => 80,
        _ => {
            if w.iv[1] == 0 { divset(w); }
            if (12..=13).contains(&w.iv[1]) {
                w.iv[I::VNEED] += (n * (n + 19) / 2) as i32;
                w.iv[I::IVNEED] += n as i32;
            }
            dparck(w, d);
            let i = w.iv[1] - 2;
            if i > 12 { return; }
            match i { 1..=6 => 250, 7 | 9 => 190, 8 => 150, 12 => 30, _ => 20 }
        }
    };
    const NC: usize = 48;
    loop {
        match lbl {
            20 => {
                let l = w.iv[I::LMAT];
                w.iv[I::X0] = l + (n * (n + 1) / 2) as i32;
                w.iv[I::STEP] = w.iv[I::X0] + 2 * n as i32;
                w.iv[I::STLSTG] = w.iv[I::STEP] + 2 * n as i32;
                w.iv[I::NWTSTP] = w.iv[I::STLSTG] + n as i32;
                w.iv[I::DG] = w.iv[I::NWTSTP] + 2 * n as i32;
                w.iv[I::NEXTV] = w.iv[I::DG] + 2 * n as i32;
                w.iv[I::NEXTIV] = w.iv[I::PERM] + n as i32;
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
                w.iv[NC] = n as i32;
                w.m[V::RAD0] = 0.0;
                let mut ipi = w.iv[I::PERM] as usize;
                let mut bad = false;
                for i in 1..=n {
                    w.iv[ipi] = i as i32;
                    ipi += 1;
                    if lo(&w.m, bb, i) > up(&w.m, bb, i) { bad = true; break; }
                }
                if bad { w.iv[1] = 82; lbl = 430; continue; }
                if w.m[V::DINIT] >= 0.0 { let c = w.m[V::DINIT]; dv7scp(&mut w.m, n, d, c); }
                if w.iv[I::INITH] == 1 {
                    let l = w.iv[I::LMAT];
                    dv7scp(&mut w.m, n * (n + 1) / 2, b(l), 0.0);
                    let mut k = (l - 1) as usize;
                    for i in 1..=n {
                        k += i;
                        let mut t = w.m[d + i];
                        if t <= 0.0 { t = 1.0; }
                        w.m[k] = t;
                    }
                }
                w.iv[1] = 1;
                lbl = 440;
            }
            70 => {
                w.m[V::F] = fx;
                if w.iv[I::MODE] >= 0 { lbl = 250; continue; }
                w.m[V::F0] = fx;
                w.iv[1] = 2;
                if w.iv[I::TOOBIG] == 0 { return; }
                w.iv[1] = 63;
                lbl = 430;
            }
            80 => {
                if w.iv[I::TOOBIG] != 0 { w.iv[1] = 65; lbl = 430; continue; }
                // 90: drop variables held at a bound by the gradient
                let ipi = w.iv[I::PERM] as usize;
                let mut ipn = ipi + n;
                let mut n1 = n;
                let np1 = n + 1;
                let l = w.iv[I::LMAT];
                let w1 = w.iv[I::NWTSTP] + n as i32;
                let k = n as i32 - w.iv[NC];
                for i in 1..=n {
                    ipn -= 1;
                    let j = w.iv[ipn] as usize;
                    let mut free = !(lo(&w.m, bb, j) >= up(&w.m, bb, j));
                    if free {
                        let xi = w.m[x + j];
                        let gi = w.m[g + j];
                        if (xi <= lo(&w.m, bb, j) && gi > 0.0) || (xi >= up(&w.m, bb, j) && gi < 0.0) { free = false; }
                    }
                    if free {
                        if i as i32 <= k { w.iv[I::CNVCOD] = 0; }
                        continue;
                    }
                    // 100
                    let i1 = np1 - i;
                    if i1 < n1 {
                        i7shft(&mut w.iv, n1, i1 as i32, ipi - 1);
                        dq7rsh(&mut w.m, i1, n1, b(l), b(w1));
                    }
                    n1 -= 1;
                }
                w.iv[NC] = n1 as i32;
                w.m[V::DGNORM] = 0.0;
                if n1 > 0 {
                    let dg1 = w.iv[I::DG];
                    dv7vmp(&mut w.m, n, b(dg1), g, d, -1);
                    dv7ipr(&mut w.m, &w.iv, n, ipi - 1, b(dg1));
                    w.m[V::DGNORM] = dv2nrm(&w.m, n1, b(dg1));
                }
                // 130
                if w.iv[I::CNVCOD] != 0 { lbl = 420; continue; }
                if w.iv[I::MODE] == 0 { lbl = 370; continue; }
                w.m[V::RADIUS] = w.m[V::LMAX0];
                w.iv[I::MODE] = 0;
                lbl = 140;
            }
            140 => { w.ditsum(g); lbl = 150; }
            150 => {
                let k = w.iv[I::NITER];
                if k >= w.iv[I::MXITER] { w.iv[1] = 10; lbl = 430; continue; }
                lbl = 160;
            }
            160 => {
                let k = w.iv[I::NITER];
                w.iv[I::NITER] = k + 1;
                if k != 0 {
                    let t = w.m[V::RADFAC] * w.m[V::DSTNRM];
                    if w.m[V::RADFAC] < 1.0 || t > w.m[V::RADIUS] { w.m[V::RADIUS] = t; }
                }
                // 170
                x01 = w.iv[I::X0];
                w.m[V::F0] = w.m[V::F];
                w.iv[I::IRC] = 4;
                w.iv[I::KAGQT] = -1;
                dv7cpy(&mut w.m, n, b(x01), x);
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
                if w.m[V::F] >= w.m[V::F0] { lbl = 430; continue; }
                w.iv[I::CNVCOD] = w.iv[1];
                lbl = 360;
            }
            220 => {
                step1 = w.iv[I::STEP];
                let dg1 = w.iv[I::DG];
                let nwtst1 = w.iv[I::NWTSTP];
                let w1 = nwtst1 + n as i32;
                let dstep1 = step1 + n as i32;
                let ipi = w.iv[I::PERM];
                let l = w.iv[I::LMAT];
                let tg1 = dg1 + n as i32;
                x01 = w.iv[I::X0];
                let td1 = x01 + n as i32;
                let mut ka = w.iv[I::KAGQT];
                let pc = w.iv[NC] as usize;
                dd7dgb(&mut w.m, &mut w.iv, bb, d, b(dg1), b(dstep1), g, b(ipi), &mut ka, b(l), n, pc,
                       b(nwtst1), b(step1), b(td1), b(tg1), b(w1), b(x01));
                w.iv[I::KAGQT] = ka;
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
                lbl = 440;
            }
            250 => { rstrst = 3; lbl = 260; }
            260 => {
                x01 = w.iv[I::X0];
                w.m[V::RELDX] = drldst(&w.m, n, d, x, b(x01));
                da7sst(w);
                step1 = w.iv[I::STEP];
                let lstgst = w.iv[I::STLSTG];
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
                        if w.m[V::F] >= w.m[V::F0] || w.iv[I::XIRC] == 14 { 420 } else { w.iv[I::XIRC] = 14; 340 }
                    }
                    13 => { w.iv[1] = 64; 430 }
                    14 => 370,
                    _ => { w.m[V::RADIUS] = w.m[V::RADFAC] * w.m[V::DSTNRM]; 200 } // 1, 5 -> 310 -> 180
                };
            }
            340 => {
                x01 = w.iv[I::X0];
                step1 = w.iv[I::STEP];
                dv2axy(&mut w.m, n, b(step1), -1.0, b(x01), x);
                if w.iv[I::IRC] == 3 {
                    let mut ipi = w.iv[I::PERM] as usize;
                    dv7cpy(&mut w.m, n, b(x01), b(step1));
                    dv7ipr(&mut w.m, &w.iv, n, ipi - 1, b(x01));
                    // DL7TVM(N, V(X01), V(L), V(X01)) passes X and Y as one
                    // array. R up to 4.5 compiled it into zeros (H*step = 0);
                    // R 4.6 fixed that (PR#19086). This is R 4.6's L L' step.
                    let l = w.iv[I::LMAT];
                    dl7tvm(&mut w.m, n, b(x01), b(l), b(x01));
                    dl7vml(&mut w.m, n, b(x01), b(l), b(x01));
                    temp1 = w.iv[I::STLSTG];
                    let temp0 = (temp1 - 1) as usize;
                    let mut xk = x01 as usize;
                    for _ in 1..=n {
                        let j = w.iv[ipi] as usize;
                        ipi += 1;
                        w.m[temp0 + j] = w.m[xk];
                        xk += 1;
                    }
                }
                lbl = 360;
            }
            360 => {
                let g01 = w.iv[I::NWTSTP] + n as i32;
                dv7cpy(&mut w.m, n, b(g01), g);
                w.iv[I::NGCALL] += 1;
                w.iv[I::TOOBIG] = 0;
                w.iv[1] = 2;
                return;
            }
            370 => {
                let g01 = w.iv[I::NWTSTP] + n as i32;
                dv2axy(&mut w.m, n, b(g01), -1.0, b(g01), g);
                step1 = w.iv[I::STEP];
                temp1 = w.iv[I::STLSTG];
                if w.iv[I::IRC] == 3 {
                    dv2axy(&mut w.m, n, b(temp1), -1.0, b(g01), b(temp1));
                    dv7vmp(&mut w.m, n, b(temp1), b(temp1), d, -1);
                    if dv2nrm(&w.m, n, b(temp1)) <= w.m[V::DGNORM] * w.m[V::TUNER4]
                        || !(dd7tpr(&w.m, n, g, b(step1)) >= w.m[V::GTSTEP] * w.m[V::TUNER5]) {
                        w.m[V::RADFAC] = w.m[V::INCFAC];
                    }
                }
                // 390
                let w1 = w.iv[I::NWTSTP];
                let z = w.iv[I::X0];
                let l = w.iv[I::LMAT];
                let ipi = w.iv[I::PERM] as usize;
                dv7ipr(&mut w.m, &w.iv, n, ipi - 1, b(step1));
                dv7ipr(&mut w.m, &w.iv, n, ipi - 1, b(g01));
                dw7zbf(&mut w.m, b(l), n, b(step1), b(w1), b(g01), b(z));
                dl7upd(&mut w.m, b(temp1), b(step1), b(l), b(g01), b(l), n, b(w1), b(z));
                w.iv[1] = 2;
                lbl = 140;
            }
            420 => {
                w.iv[1] = w.iv[I::CNVCOD];
                w.iv[I::CNVCOD] = 0;
                lbl = 430;
            }
            430 => { w.ditsum(g); return; }
            440 => {
                for i in 1..=n {
                    if w.m[x + i] < lo(&w.m, bb, i) { w.m[x + i] = lo(&w.m, bb, i); }
                    if w.m[x + i] > up(&w.m, bb, i) { w.m[x + i] = up(&w.m, bb, i); }
                }
                return;
            }
            _ => unreachable!("drmngb label {lbl}"),
        }
    }
}

/// DRMNFB(B, D, FX, IV, LIV, LV, P, V, X): DRMNGB with DS3GRD's gradients.
pub(crate) fn drmnfb(w: &mut Ws, bb: usize, d: usize, mut fx: f64) {
    let p = w.n;
    let mut iv1 = w.iv[1];
    let mut g1: i32 = w.iv[I::G];
    let mut lbl: u32 = if iv1 == 1 { 10 } else if iv1 == 2 { 50 } else {
        if w.iv[1] == 0 { divset(w); }
        iv1 = w.iv[1];
        if iv1 == 12 || iv1 == 13 { w.iv[I::VNEED] += (2 * p + 6) as i32; }
        if iv1 == 14 || (iv1 > 2 && iv1 < 12) { 10 } else {
            if iv1 == 12 { w.iv[1] = 13; }
            g1 = 1;
            drmngb(w, bb, d, fx, b(g1));
            25
        }
    };
    loop {
        match lbl {
            10 => {
                g1 = w.iv[I::G];
                drmngb(w, bb, d, fx, b(g1));
                lbl = 25;
            }
            25 => {
                if w.iv[1] < 2 { return; }
                if w.iv[1] > 2 {
                    // 80
                    if w.iv[1] != 14 { return; }
                    w.iv[I::G] = w.iv[I::NEXTV] + p as i32 + 6;
                    w.iv[I::NEXTV] = w.iv[I::G] + p as i32;
                    if iv1 != 13 { lbl = 10; continue; }
                    return;
                }
                if w.iv[I::NITER] == 0 { dv7scp(&mut w.m, p, b(g1), 0.0); }
                let mut j = w.iv[I::LMAT] as usize;
                let alpha0 = g1 as usize - p - 1;
                let mut ipi = w.iv[I::PERM] as usize;
                for i in 1..=p {
                    let k = alpha0 + w.iv[ipi] as usize;
                    w.m[k] = dd7tpr(&w.m, i, j - 1, j - 1);
                    ipi += 1;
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
                let alpha = g1 as usize - p;
                let wk = alpha - 6;
                let mut irc = w.iv[I::SGIRC];
                let eta0 = w.m[V::ETA0];
                let xb = w.xb;
                ds3grd(&mut w.m, alpha - 1, bb, d, eta0, &mut fx, g1 as usize - 1, &mut irc, p, wk - 1, xb);
                w.iv[I::SGIRC] = irc;
                if irc == 0 { lbl = 10; continue; }
                if irc > p as i32 { w.iv[I::TOOBIG] = 1; lbl = 10; continue; }
                w.iv[I::NGCALL] += 1;
                return;
            }
            _ => unreachable!("drmnfb label {lbl}"),
        }
    }
}

/// DS3GRD(ALPHA, B, D, ETA0, FX, G, IRC, P, W, X): DS7GRD's differences
/// kept inside [b(1,i), b(2,i)].
#[allow(clippy::too_many_arguments)]
pub(crate) fn ds3grd(m: &mut [f64], alpha: usize, bb: usize, d: usize, eta0: f64, fx: &mut f64, g: usize,
                     irc: &mut i32, p: usize, w6: usize, x: usize) {
    const C2000: f64 = 2.0e3; const FOUR: f64 = 4.0; const HMAX0: f64 = 0.02; const HMIN0: f64 = 5.0e1;
    const P002: f64 = 0.002; const THREE: f64 = 3.0; const TWO: f64 = 2.0;
    const FH: usize = 3; const FX0: usize = 4; const HSAVE: usize = 5; const XISAVE: usize = 6;
    let pi = p as i32;
    let (mut h, mut xih) = (0.0_f64, 0.0_f64);
    let mut i: usize = 0;
    let mut lbl: u32 = if *irc < 0 { 80 } else if *irc > 0 { 210 } else {
        m[w6 + 1] = dr7mdc(3);
        m[w6 + 2] = m[w6 + 1].sqrt();
        m[w6 + FX0] = *fx;
        20
    };
    // shared by 30..190
    let mut xi = 0.0_f64;
    let mut hit = false;
    loop {
        match lbl {
            20 => {
                i = irc.unsigned_abs() as usize + 1;
                if i > p { *irc = 0; *fx = m[w6 + FX0]; return; }
                *irc = i as i32;
                if !(lo(m, bb, i) < up(m, bb, i)) { m[g + i] = 0.0; continue; }
                // 30
                let afx = m[w6 + FX0].abs();
                let machep = m[w6 + 1];
                let h0 = m[w6 + 2];
                let hmin = HMIN0 * machep;
                xi = m[x + i];
                m[w6 + XISAVE] = xi;
                let axi = xi.abs();
                let axibar = axi.max(1.0 / m[d + i]);
                let gi = m[g + i];
                let agi = gi.abs();
                let mut eta = eta0.abs();
                if afx > 0.0 { eta = eta.max(agi * axi * machep / afx); }
                let alphai = m[alpha + i];
                if alphai == 0.0 { h = axibar; hit = false; lbl = 160; continue; }
                if gi == 0.0 || *fx == 0.0 { h = h0 * axibar; hit = false; lbl = 160; continue; }
                let afxeta = afx * eta;
                let aai = alphai.abs();
                if gi * gi <= afxeta * aai {
                    h = TWO * smath::pow(afxeta * agi, 1.0 / THREE) * smath::pow(aai, -TWO / THREE);
                    h *= 1.0 - TWO * agi / (THREE * aai * h + FOUR * agi);
                } else {
                    h = TWO * (afxeta / aai).sqrt();
                    h *= 1.0 - aai * h / (THREE * aai * h + FOUR * agi);
                }
                // 50
                h = h.max(hmin * axibar);
                if aai * h <= P002 * agi {
                    // 120
                    if h >= HMAX0 * axibar { h = h0 * axibar; }
                    if alphai * gi < 0.0 { h = -h; }
                    hit = false;
                    lbl = 160;
                    continue;
                }
                let discon = C2000 * afxeta;
                h = discon / (agi + (gi * gi + aai * discon).sqrt());
                h = h.max(hmin * axibar);
                if h >= HMAX0 * axibar { h = axibar * smath::pow(h0, TWO / THREE); }
                xih = xi + h;
                if xi - h < lo(m, bb, i) {
                    // 60
                    if xi + TWO * h > up(m, bb, i) { lbl = 190; continue; }
                    *irc = -(i as i32 + pi);
                    lbl = 200;
                    continue;
                }
                *irc = -(i as i32);
                if xih <= up(m, bb, i) { lbl = 200; continue; }
                h = -h;
                xih = xi + h;
                if xi + TWO * h < lo(m, bb, i) { lbl = 190; continue; }
                *irc = -(i as i32 + pi);
                lbl = 200;
            }
            80 => {
                i = (-*irc) as usize;
                if i <= p {
                    // 100
                    h = -m[w6 + HSAVE];
                    if h > 0.0 {
                        m[g + i] = (m[w6 + FH] - *fx) / (TWO * h);
                        m[x + i] = m[w6 + XISAVE];
                        lbl = 20;
                        continue;
                    }
                    m[w6 + FH] = *fx;
                    xih = m[w6 + XISAVE] + h;
                    lbl = 200;
                    continue;
                }
                i -= p;
                if i <= p {
                    m[w6 + FH] = *fx;
                    h = TWO * m[w6 + HSAVE];
                    xih = m[w6 + XISAVE] + h;
                    *irc -= pi;
                    lbl = 200;
                    continue;
                }
                // 90
                i -= p;
                m[g + i] = (FOUR * m[w6 + FH] - *fx - THREE * m[w6 + FX0]) / m[w6 + HSAVE];
                *irc = i as i32;
                m[x + i] = m[w6 + XISAVE];
                lbl = 20;
            }
            160 => {
                xih = xi + h;
                let inside = if h > 0.0 { xih <= up(m, bb, i) } else { xih >= lo(m, bb, i) };
                if inside { lbl = 200; continue; }
                // 180
                if hit { lbl = 190; continue; }
                hit = true;
                h = -h;
            }
            190 => {
                *irc = (i + p) as i32;
                *fx = m[w6 + FX0];
                return;
            }
            200 => {
                m[x + i] = xih;
                m[w6 + HSAVE] = h;
                return;
            }
            210 => {
                let k = *irc as usize;
                m[g + k] = (*fx - m[w6 + FX0]) / m[w6 + HSAVE];
                m[x + k] = m[w6 + XISAVE];
                lbl = 20;
            }
            _ => unreachable!("ds3grd label {lbl}"),
        }
    }
}
