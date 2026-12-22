//! Defaults and input checks: R's C `Rf_divset` (port.c), DV7DFL and
//! DPARCK, for algorithm 2 (general optimisation, as `nlminb` uses).
//! Fortran output (PU = 0 in R) is never produced.

use r2_kernel::smath;
use super::kernels::dr7mdc;
use super::{Ws, iv as I, vx as V};

/// Rf_divset(alg = 2): default iv and v values. `liv`/`lv` are the lengths.
pub(crate) fn divset(w: &mut Ws) {
    const MINIV: i32 = 59;
    const MINV: i32 = 71;
    let (liv, lv) = (w.liv, w.lv);
    if I::PRUNIT <= liv { w.iv[I::PRUNIT] = 0; }
    if I::ALGSAV <= liv { w.iv[I::ALGSAV] = 2; }
    if (liv as i32) < MINIV { w.iv[1] = 15; return; }
    if (lv as i32) < MINV { w.iv[1] = 16; return; }
    dv7dfl(&mut w.m, 2, 0);
    let iv = &mut w.iv;
    iv[1] = 12;
    iv[I::IVNEED] = 0;
    iv[I::LASTIV] = MINIV;
    iv[I::LASTV] = MINV;
    iv[I::LMAT] = MINV + 1;
    iv[I::MXFCAL] = 200;
    iv[I::MXITER] = 150;
    iv[I::OUTLEV] = 0;
    iv[I::PARPRT] = 1;
    iv[I::PERM] = MINIV + 1;
    iv[I::SOLPRT] = 0;
    iv[I::STATPR] = 0;
    iv[I::VNEED] = 0;
    iv[I::X0PRT] = 1;
    // general optimisation values (nlminb)
    iv[I::DTYPE] = 0;
    iv[I::INITS] = 1;
    iv[I::NFCOV] = 0;
    iv[I::NGCOV] = 0;
    iv[I::NVDFLT] = 25;
    iv[I::PARSAV] = 47;
    w.m[V::AFCTOL] = 0.0; // R >= 2.12.0 skips the |f(x)| test
}

/// DV7DFL(alg, lv, v) with V'(j) = m[vb + j].
pub(crate) fn dv7dfl(m: &mut [f64], alg: i32, vb: usize) {
    let machep = dr7mdc(3);
    let v = |k: usize| vb + k;
    m[v(V::AFCTOL)] = if machep > 1e-10 { machep * machep } else { 1e-20 };
    m[v(V::DECFAC)] = 0.5;
    let sqteps = dr7mdc(4);
    m[v(V::DFAC)] = 0.6;
    m[v(V::DTINIT)] = 1e-6;
    let mepcrt = smath::pow(machep, 1.0 / 3.0);
    m[v(V::D0INIT)] = 1.0;
    m[v(V::EPSLON)] = 0.1;
    m[v(V::INCFAC)] = 2.0;
    m[v(V::LMAX0)] = 1.0;
    m[v(V::LMAXS)] = 1.0;
    m[v(V::PHMNFC)] = -0.1;
    m[v(V::PHMXFC)] = 0.1;
    m[v(V::RDFCMN)] = 0.1;
    m[v(V::RDFCMX)] = 4.0;
    m[v(V::RFCTOL)] = 1e-10_f64.max(mepcrt * mepcrt);
    m[v(V::SCTOL)] = m[v(V::RFCTOL)];
    m[v(V::TUNER1)] = 0.1;
    m[v(V::TUNER2)] = 1e-4;
    m[v(V::TUNER3)] = 0.75;
    m[v(V::TUNER4)] = 0.5;
    m[v(V::TUNER5)] = 0.75;
    m[v(V::XCTOL)] = sqteps;
    m[v(V::XFTOL)] = 1e2 * machep;
    if alg == 1 {
        m[v(45)] = 1.5; // FUZZ
        m[v(47)] = 1e-6_f64.max(1e2 * machep); // COSMIN
        m[v(V::DINIT)] = 0.0;
        m[v(44)] = sqteps; // DELTA0
        m[v(42)] = mepcrt; // DLTFDC
        m[v(43)] = sqteps; // DLTFDJ
        m[v(46)] = dr7mdc(5); // RLIMIT
        m[v(49)] = 1e-3; // RSPTOL
        m[v(50)] = 1e-4; // SIGMIN
    } else {
        m[v(V::BIAS)] = 0.8;
        m[v(V::DINIT)] = -1.0;
        m[v(V::ETA0)] = 1e3 * machep;
    }
}

/// DPARCK(alg = 2, D, IV, LIV, LV, N, V): check iv and v; iv(1) = the
/// offending v subscript (19..43), 18 for a non-positive scale, ...
pub(crate) fn dparck(w: &mut Ws, d: usize) {
    const ALG: i32 = 2;
    const ALG1: i32 = 2;
    const NDFALT: usize = 25;
    let (liv, lv, n) = (w.liv, w.lv, w.n);
    let (tiny, machep, big) = (dr7mdc(1), dr7mdc(3), dr7mdc(6));
    // VM / VX: lower and upper limits for V(EPSLON..BIAS), PORT's tables
    let mut vm = [0.0_f64; 35];
    let mut vx = [0.0_f64; 35];
    for (k, a, b) in [(1, 1e-3, 0.9), (2, -0.99, -1e-3), (3, 1e-3, 1e1), (4, 1e-2, 0.8), (5, 1.2, 1e2),
                      (6, 1e-2, 0.8), (7, 1.2, 1e2), (8, 0.0, 0.5), (9, 0.0, 0.5), (10, 1e-3, 1.0),
                      (11, -1.0, 1.0), (13, 0.0, 0.0), (14, 0.0, 0.1), (15, 0.0, 1.0), (16, 0.0, 1.0),
                      (19, 0.0, 1.0), (20, -10.0, 0.0), (21, 0.0, 0.0), (22, 0.0, 0.0), (23, 0.0, 1.0),
                      (24, 0.0, 1.0), (25, 0.0, 1.0), (26, 0.0, 1.0), (27, 1.01, 1e10), (28, 1e10, 0.0),
                      (29, 0.0, 1.0), (30, 0.0, 0.0), (31, 0.0, 1.0), (32, 0.0, 1.0), (33, 0.0, 1.0),
                      (34, 0.0, 1.0)] {
        vm[k] = a; vx[k] = b;
    }
    vm[12] = machep; vx[12] = big; vx[13] = big; vm[14] = machep; vm[17] = tiny; vx[17] = big;
    vm[18] = tiny; vx[18] = big; vx[20] = big; vx[21] = big; vx[22] = big; vm[24] = machep;
    vm[25] = machep; vm[26] = machep; vx[28] = dr7mdc(5); vm[29] = machep; vx[30] = big; vm[33] = machep;

    if I::ALGSAV <= liv && ALG != w.iv[I::ALGSAV] { w.iv[1] = 67; return; }
    let mut miv1 = 59;
    if w.iv[1] == 15 {
        if I::LASTIV <= liv { w.iv[I::LASTIV] = miv1; }
        if I::LASTV <= liv { w.iv[I::LASTV] = 0; }
        return;
    }
    if w.iv[1] == 0 { divset(w); }
    let mut iv1 = w.iv[1];
    if iv1 == 13 || iv1 == 12 {
        let mut miv2 = 0;
        if I::PERM <= liv { miv1 = miv1.max(w.iv[I::PERM] - 1); }
        if I::IVNEED <= liv { miv2 = miv1 + w.iv[I::IVNEED].max(0); }
        if I::LASTIV <= liv { w.iv[I::LASTIV] = miv2; }
        if (liv as i32) < miv1 { w.iv[1] = 15; return; }
        w.iv[I::IVNEED] = 0;
        w.iv[I::LASTV] = w.iv[I::VNEED].max(0) + w.iv[I::LMAT] - 1;
        w.iv[I::VNEED] = 0;
        if (liv as i32) < miv2 { w.iv[1] = 15; return; }
        if (lv as i32) < w.iv[I::LASTV] { w.iv[1] = 16; return; }
    }
    if (12..=14).contains(&iv1) {
        if n < 1 { w.iv[1] = 81; return; }
        if iv1 != 14 {
            w.iv[I::NEXTIV] = w.iv[I::PERM];
            w.iv[I::NEXTV] = w.iv[I::LMAT];
        }
        if iv1 == 13 { return; }
        let k = (w.iv[I::PARSAV] - V::EPSLON as i32) as usize;
        dv7dfl(&mut w.m, ALG1, k);
        w.iv[I::DTYPE0] = 2 - ALG1;
        w.iv[I::OLDN] = n as i32;
    } else {
        if n as i32 != w.iv[I::OLDN] { w.iv[1] = 17; return; }
        if !(1..=11).contains(&iv1) { w.iv[1] = 80; return; }
    }
    if iv1 == 14 { iv1 = 12; }
    let mut m = 0usize;
    let (mut i, j) = (1usize, 24usize);
    let mut k = V::EPSLON;
    for _ in 0..NDFALT {
        let vk = w.m[k];
        if !(vk >= vm[i] && vk <= vx[i]) { m = k; }
        k += 1;
        i += 1;
        if i == j { i = 33; }
    }
    if w.iv[I::NVDFLT] != NDFALT as i32 { w.iv[1] = 51; return; }
    if !((w.iv[I::DTYPE] > 0 || w.m[V::DINIT] > 0.0) && iv1 == 12) {
        for i in 1..=n { if !(w.m[d + i] > 0.0) { m = 18; } }
    }
    if m != 0 { w.iv[1] = m as i32; }
    // PU = 0: nothing printed; the parameter-save copy is only for printing
}
