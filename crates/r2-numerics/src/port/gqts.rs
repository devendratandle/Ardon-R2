//! DG7QTS (Moré–Sorensen trust-region step for a given Hessian), with the
//! helpers it and DRMNH need: DL7SRT (packed Cholesky), DL7SVN (smallest
//! singular value estimate), DS7LVM (symmetric packed matrix times vector)
//! and DD7DUP (scale update). Array arguments are bases into `m`.

use super::kernels::*;
use super::{iv as I, vx as V};

/// DL7SRT(N1, N, L, A, IRC): rows n1..n of the Cholesky factor of A; irc = 0
/// or the first non-positive pivot (its value left in L).
pub(crate) fn dl7srt(m: &mut [f64], n1: usize, n: usize, l: usize, a: usize) -> usize {
    let mut i0 = n1 * (n1 - 1) / 2;
    for i in n1..=n {
        let mut td = 0.0;
        if i != 1 {
            let mut j0 = 0;
            for j in 1..i {
                let mut t = 0.0;
                for k in 1..j { t += m[l + i0 + k] * m[l + j0 + k]; }
                let ij = i0 + j;
                j0 += j;
                t = (m[a + ij] - t) / m[l + j0];
                m[l + ij] = t;
                td += t * t;
            }
        }
        i0 += i;
        let t = m[a + i0] - td;
        if t <= 0.0 { m[l + i0] = t; return i; }
        m[l + i0] = t.sqrt();
    }
    0
}

/// DL7SVN(P, L, X, Y): an over-estimate of L's smallest singular value.
pub(crate) fn dl7svn(m: &mut [f64], p: usize, l: usize, x: usize, y: usize) -> f64 {
    const R9973: f64 = 9973.0;
    let mut ix: i64 = 2;
    let pm1 = p - 1;
    let mut ii = 0;
    let mut j0 = p * pm1 / 2;
    let mut jj = j0 + p;
    if m[l + jj] == 0.0 { return 0.0; }
    ix = (3432 * ix) % 9973;
    let mut b = 0.5 * (1.0 + ix as f64 / R9973);
    let mut xplus = b / m[l + jj];
    m[x + p] = xplus;
    if p > 1 {
        for i in 1..=pm1 {
            ii += i;
            if m[l + ii] == 0.0 { return 0.0; }
            m[x + i] = xplus * m[l + j0 + i];
        }
        for jjj in 1..=pm1 {
            let j = p - jjj;
            ix = (3432 * ix) % 9973;
            b = 0.5 * (1.0 + ix as f64 / R9973);
            xplus = b - m[x + j];
            let mut xminus = -b - m[x + j];
            let mut splus = xplus.abs();
            let mut sminus = xminus.abs();
            let jm1 = j - 1;
            j0 = j * jm1 / 2;
            jj = j0 + j;
            xplus /= m[l + jj];
            xminus /= m[l + jj];
            for i in 1..=jm1 {
                let ji = j0 + i;
                splus += (m[x + i] + m[l + ji] * xplus).abs();
                sminus += (m[x + i] + m[l + ji] * xminus).abs();
            }
            if sminus > splus { xplus = xminus; }
            m[x + j] = xplus;
            if jm1 > 0 { dv2axy(m, jm1, x, xplus, l + j0, x); }
        }
    }
    let t = 1.0 / dv2nrm(m, p, x);
    for i in 1..=p { m[x + i] *= t; }
    for j in 1..=p {
        let jm1 = j - 1;
        let j0 = j * jm1 / 2;
        let jj = j0 + j;
        let t = if jm1 > 0 { dd7tpr(m, jm1, l + j0, y) } else { 0.0 };
        m[y + j] = (m[x + j] - t) / m[l + jj];
    }
    1.0 / dv2nrm(m, p, y)
}

/// DS7LVM(P, Y, S, X): y = S x, S symmetric packed (lower triangle by rows).
pub(crate) fn ds7lvm(m: &mut [f64], p: usize, y: usize, s: usize, x: usize) {
    let mut j = 1;
    for i in 1..=p {
        m[y + i] = dd7tpr(m, i, s + j - 1, x);
        j += i;
    }
    if p <= 1 { return; }
    j = 1;
    for i in 2..=p {
        let xi = m[x + i];
        j += 1;
        for k in 1..i {
            m[y + k] += m[s + j] * xi;
            j += 1;
        }
    }
}

/// DD7DUP(D, HDIAG, IV, LIV, LV, N, V): update the scale d from diag(H).
pub(crate) fn dd7dup(m: &mut [f64], iv: &[i32], d: usize, hdiag: usize, n: usize) {
    const DTOL: usize = 59;
    if iv[I::DTYPE] != 1 && iv[I::NITER] > 0 { return; }
    let mut dtoli = iv[DTOL] as usize;
    let mut d0i = dtoli + n;
    let vdfac = m[V::DFAC];
    for i in 1..=n {
        let mut t = m[hdiag + i].abs().sqrt().max(vdfac * m[d + i]);
        if t < m[dtoli] { t = m[dtoli].max(m[d0i]); }
        m[d + i] = t;
        dtoli += 1;
        d0i += 1;
    }
}

/// DG7QTS(D, DIG, DIHDI, KA, L, P, STEP, V, W).
#[allow(unused_assignments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dg7qts(m: &mut [f64], d: usize, dig: usize, dihdi: usize, ka: &mut i32, l: usize, p: usize,
                     step: usize, w: usize) {
    const EPSFAC: f64 = 50.0; const KAPPA: f64 = 2.0; const P001: f64 = 1e-3;
    let big = dr7mdc(6);
    let dggdmx = p + 1;
    let emax = dggdmx + 1;
    let emin = emax + 1;
    let lk0 = emin + 1;
    let phipin = lk0 + 1;
    let uk0 = phipin + 1;
    let dstsav = uk0 + 1;
    let diag0 = dstsav;
    let diag = diag0 + 1;
    let q0 = diag0 + p;
    let q = q0 + 1;
    let x = q + p;
    let rad = m[V::RADIUS];
    let radsq = rad * rad;
    let phimax = m[V::PHMXFC] * rad;
    let phimin = m[V::PHMNFC] * rad;
    let mut psifac = big;
    let mut t1 = 2.0 * m[V::EPSLON]
        / (3.0 * (4.0 * (m[V::PHMNFC] + 1.0) * (KAPPA + 1.0) + KAPPA + 2.0) * rad);
    if t1 < big * rad.min(1.0) { psifac = t1 / rad; }
    let mut oldphi = 0.0;
    let eps = m[V::EPSLON];
    let mut irc: usize = 0;
    let mut restrt = false;
    let mut kalim = *ka + 50;
    let (mut uk, mut lk, mut alphak) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut phi, mut dst, mut gtsta) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut t, mut t2, mut sw, mut si) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut delta, mut twopsi) = (0.0_f64, 0.0_f64);
    let mut kamin: i32 = 0;
    let wv = |i: usize| w + i; // W(I) -> m[w + i]

    let mut lbl: u32 = if *ka >= 0 { 290 } else {
        uk = -1.0;
        *ka = 0;
        kalim = 50;
        m[V::DGNORM] = dv2nrm(m, p, dig);
        m[V::NREDUC] = 0.0;
        m[V::DST0] = 0.0;
        kamin = 3;
        if m[V::DGNORM] == 0.0 { kamin = 0; }
        let mut j = 0;
        for i in 1..=p { j += i; m[wv(diag0 + i)] = m[dihdi + j]; }
        t1 = 0.0;
        let j = p * (p + 1) / 2;
        for i in 1..=j { let t = m[dihdi + i].abs(); if t1 < t { t1 = t; } }
        m[wv(dggdmx)] = t1;
        30
    };
    loop {
        match lbl {
            30 => {
                irc = dl7srt(m, 1, p, l, dihdi);
                if irc == 0 { lbl = 50; continue; }
                let j = irc * (irc + 1) / 2;
                t = m[l + j];
                m[l + j] = 1.0;
                for i in 1..=irc { m[wv(i)] = 0.0; }
                m[wv(irc)] = 1.0;
                dl7itv(m, irc, w, l, w);
                t1 = dv2nrm(m, irc, w);
                lk = -t / t1 / t1;
                m[V::DST0] = -lk;
                lbl = if restrt { 210 } else { 70 };
            }
            50 => {
                lk = 0.0;
                t = dl7svn(m, p, l, wv(q) - 1, wv(q) - 1);
                if !(t >= 1.0) && m[V::DGNORM] >= t * t * big { lbl = 70; continue; }
                // 60
                dl7ivm(m, p, wv(q) - 1, l, dig);
                gtsta = dd7tpr(m, p, wv(q) - 1, wv(q) - 1);
                m[V::NREDUC] = 0.5 * gtsta;
                dl7itv(m, p, wv(q) - 1, l, wv(q) - 1);
                dst = dv2nrm(m, p, wv(q) - 1);
                m[V::DST0] = dst;
                phi = dst - rad;
                if phi <= phimax { lbl = 260; continue; }
                lbl = if restrt { 210 } else { 70 };
            }
            70 => {
                // the Gerschgorin bounds on the eigenvalues
                let mut kk = 0;
                for i in 1..=p {
                    let mut wi = 0.0;
                    for j in 1..i {
                        kk += 1;
                        let t = m[dihdi + kk].abs();
                        wi += t;
                        m[wv(j)] += t;
                    }
                    m[wv(i)] = wi;
                    kk += 1;
                }
                let mut kq = 1;
                t1 = m[wv(diag)] - m[wv(1)];
                for i in 2..=p {
                    let t = m[wv(diag0 + i)] - m[wv(i)];
                    if t >= t1 { continue; }
                    t1 = t;
                    kq = i;
                }
                // 120
                let sk = m[wv(kq)];
                let akk = m[wv(diag0 + kq)];
                let mut k1 = kq * (kq - 1) / 2 + 1;
                let mut inc = 1;
                t = 0.0;
                for i in 1..=p {
                    if i != kq {
                        let aki = m[dihdi + k1].abs();
                        let si = m[wv(i)];
                        let mut t1 = 0.5 * (akk - m[wv(diag0 + i)] + si - aki);
                        t1 += (t1 * t1 + sk * aki).sqrt();
                        if t < t1 { t = t1; }
                        if i < kq { k1 += inc; continue; }
                    }
                    inc = i;
                    k1 += inc;
                }
                m[wv(emin)] = akk - t;
                uk = m[V::DGNORM] / rad - m[wv(emin)];
                if m[V::DGNORM] == 0.0 { uk = uk + P001 + P001 * uk; }
                if uk <= 0.0 { uk = P001; }
                kq = 1;
                t1 = m[wv(diag)] + m[wv(1)];
                for i in 2..=p {
                    let t = m[wv(diag0 + i)] + m[wv(i)];
                    if t <= t1 { continue; }
                    t1 = t;
                    kq = i;
                }
                // 170
                let sk = m[wv(kq)];
                let akk = m[wv(diag0 + kq)];
                let mut k1 = kq * (kq - 1) / 2 + 1;
                let mut inc = 1;
                t = 0.0;
                for i in 1..=p {
                    if i != kq {
                        let aki = m[dihdi + k1].abs();
                        let si = m[wv(i)];
                        let mut t1 = 0.5 * (m[wv(diag0 + i)] + si - aki - akk);
                        t1 += (t1 * t1 + sk * aki).sqrt();
                        if t < t1 { t = t1; }
                        if i < kq { k1 += inc; continue; }
                    }
                    inc = i;
                    k1 += inc;
                }
                m[wv(emax)] = akk + t;
                lk = lk.max(m[V::DGNORM] / rad - m[wv(emax)]);
                alphak = m[V::STPPAR].abs() * m[V::RAD0] / rad;
                alphak = uk.min(alphak.max(lk));
                if irc != 0 { lbl = 210; continue; }
                dl7ivm(m, p, w, l, wv(q) - 1);
                t = dv2nrm(m, p, w);
                m[wv(phipin)] = rad / t / t;
                lk = lk.max(phi * m[wv(phipin)]);
                lbl = 210;
            }
            210 => {
                *ka += 1;
                if -m[V::DST0] >= alphak || alphak < lk || alphak >= uk {
                    alphak = uk * P001.max((lk / uk).sqrt());
                }
                if alphak <= 0.0 { alphak = 0.5 * uk; }
                if alphak <= 0.0 { alphak = uk; }
                let mut kk = 0;
                for i in 1..=p {
                    kk += i;
                    m[dihdi + kk] = m[wv(diag0 + i)] + alphak;
                }
                irc = dl7srt(m, 1, p, l, dihdi);
                if irc == 0 { lbl = 240; continue; }
                let j = (irc * (irc + 1)) / 2;
                t = m[l + j];
                m[l + j] = 1.0;
                for i in 1..=irc { m[wv(i)] = 0.0; }
                m[wv(irc)] = 1.0;
                dl7itv(m, irc, w, l, w);
                t1 = dv2nrm(m, irc, w);
                lk = alphak - t / t1 / t1;
                m[V::DST0] = -lk;
                if uk < lk { uk = lk; }
                if alphak < lk { lbl = 210; continue; }
                t = P001 * alphak;
                if t <= 0.0 { t = P001; }
                lk = alphak + t;
                if uk <= lk { uk = lk + t; }
                lbl = 210;
            }
            240 => {
                dl7ivm(m, p, wv(q) - 1, l, dig);
                gtsta = dd7tpr(m, p, wv(q) - 1, wv(q) - 1);
                dl7itv(m, p, wv(q) - 1, l, wv(q) - 1);
                dst = dv2nrm(m, p, wv(q) - 1);
                phi = dst - rad;
                if (phi <= phimax && phi >= phimin) || phi == oldphi { lbl = 270; continue; }
                oldphi = phi;
                lbl = if phi < 0.0 { 330 } else { 250 };
            }
            250 => {
                if *ka >= kalim { lbl = 270; continue; }
                if phi < 0.0 { uk = uk.min(alphak); }
                if kamin == 0 { lbl = 210; continue; }
                dl7ivm(m, p, w, l, wv(q) - 1);
                t1 = dv2nrm(m, p, w);
                alphak += (phi / t1) * (dst / t1) * (dst / rad);
                lk = lk.max(alphak);
                alphak = lk;
                lbl = 210;
            }
            260 => { alphak = 0.0; lbl = 270; }
            270 => {
                for i in 1..=p { m[step + i] = -m[wv(q0 + i)] / m[d + i]; }
                m[V::GTSTEP] = -gtsta;
                m[V::PREDUC] = 0.5 * (alphak.abs() * dst * dst + gtsta);
                lbl = 410;
            }
            290 => {
                if m[V::DST0] <= 0.0 || m[V::DST0] - rad > phimax { lbl = 310; continue; }
                restrt = true;
                *ka += 1;
                let mut kk = 0;
                for i in 1..=p {
                    kk += i;
                    m[dihdi + kk] = m[wv(diag0 + i)];
                }
                uk = -1.0;
                lbl = 30;
            }
            310 => {
                kamin = *ka + 3;
                if m[V::DGNORM] == 0.0 { kamin = 0; }
                if *ka == 0 { lbl = 50; continue; }
                dst = m[wv(dstsav)];
                alphak = m[V::STPPAR].abs();
                phi = dst - rad;
                let t = m[V::DGNORM] / rad;
                uk = t - m[wv(emin)];
                if m[V::DGNORM] == 0.0 { uk = uk + P001 + P001 * uk; }
                if uk <= 0.0 { uk = P001; }
                if rad > m[V::RAD0] {
                    // 320
                    if alphak > 0.0 { uk = uk.min(m[wv(uk0)]); }
                    lk = 0.0_f64.max(-m[V::DST0]).max(t - m[wv(emax)]);
                } else {
                    lk = 0.0;
                    if alphak > 0.0 { lk = m[wv(lk0)]; }
                    lk = lk.max(t - m[wv(emax)]);
                }
                if m[V::DST0] > 0.0 { lk = lk.max((m[V::DST0] - rad) * m[wv(phipin)]); }
                lbl = 250;
            }
            330 => {
                delta = alphak + 0.0_f64.min(m[V::DST0]);
                twopsi = alphak * dst * dst + gtsta;
                if *ka >= kamin || psifac >= big || !(delta >= psifac * twopsi) {
                    // 340
                    t = dl7svn(m, p, l, wv(x) - 1, w);
                    for i in 1..=p { m[wv(i)] *= t; }
                    dl7itv(m, p, w, l, w);
                    t2 = 1.0 / dv2nrm(m, p, w);
                    for i in 1..=p { m[wv(i)] *= t2; }
                    t *= t2;
                    sw = dd7tpr(m, p, wv(q) - 1, w);
                    t1 = (rad + dst) * (rad - dst);
                    let mut root = (sw * sw + t1).sqrt();
                    if sw < 0.0 { root = -root; }
                    si = t1 / (sw + root);
                    let ts = t2 * si;
                    if ts * ts <= eps * (dst * dst + alphak * radsq) { lbl = 380; continue; }
                    if m[V::DST0] <= 0.0 { m[V::DST0] = m[V::DST0].min(t2 * t2 - alphak); }
                    lk = lk.max(-m[V::DST0]);
                }
                // 370
                let dgxfac = EPSFAC * dr7mdc(3);
                lbl = if delta > dgxfac * m[wv(dggdmx)] { 250 } else { 270 };
            }
            380 => {
                alphak = -alphak;
                m[V::PREDUC] = 0.5 * twopsi;
                t1 = 0.0;
                let tt = si * (alphak * sw - 0.5 * si * (alphak + t * dd7tpr(m, p, wv(x) - 1, w)));
                if !(tt < eps * twopsi / 6.0) {
                    m[V::PREDUC] += tt;
                    dst = rad;
                    t1 = -si;
                }
                for i in 1..=p {
                    let j = q0 + i;
                    m[wv(j)] = t1 * m[wv(i)] - m[wv(j)];
                    m[step + i] = m[wv(j)] / m[d + i];
                }
                m[V::GTSTEP] = dd7tpr(m, p, dig, wv(q) - 1);
                lbl = 410;
            }
            410 => {
                m[V::DSTNRM] = dst;
                m[V::STPPAR] = alphak;
                m[wv(lk0)] = lk;
                m[wv(uk0)] = uk;
                m[V::RAD0] = rad;
                m[wv(dstsav)] = dst;
                let mut j = 0;
                for i in 1..=p {
                    j += i;
                    m[dihdi + j] = m[wv(diag0 + i)];
                }
                return;
            }
            _ => unreachable!("dg7qts label {lbl}"),
        }
    }
}
