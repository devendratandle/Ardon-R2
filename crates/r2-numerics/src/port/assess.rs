//! DA7SST (assess a candidate step, decide convergence) and DD7DOG (the
//! double-dogleg step), line for line; Fortran labels are match arms.

use super::{iv as I, vx as V, Ws};

/// DA7SST(IV, LIV, LV, V).
pub(crate) fn da7sst(w: &mut Ws) {
    let (iv, v) = (&mut w.iv, &mut w.m);
    let mut nfc = iv[I::NFCALL];
    iv[I::SWITCH] = 0;
    iv[I::RESTOR] = 0;
    let mut rfac1 = 1.0_f64;
    let mut goodx = true;
    let mut i = iv[I::IRC];
    let mut lbl: u32 = match i {
        1 => 20, 2 => 30, 3 | 4 => 10, 5 => 40, 6 => 280, 7..=11 => 220, 12 => 170,
        _ => { iv[I::IRC] = 13; return; }
    };
    loop {
        match lbl {
            10 => {
                iv[I::STAGE] = 1;
                iv[I::RADINC] = 0;
                v[V::FLSTGD] = v[V::F0];
                if iv[I::TOOBIG] == 0 { lbl = 110; continue; }
                iv[I::STAGE] = -1;
                iv[I::XIRC] = i;
                lbl = 60;
            }
            20 => {
                if iv[I::MODEL] != iv[I::MLSTGD] { lbl = 30; continue; }
                iv[I::STAGE] = iv[I::STGLIM];
                iv[I::RADINC] = -1;
                lbl = 110;
            }
            30 => { iv[I::STAGE] += 1; lbl = 40; }
            40 => {
                if iv[I::STAGE] > 0 { lbl = 50; continue; }
                if iv[I::TOOBIG] != 0 { lbl = 60; continue; }
                iv[I::STAGE] = -iv[I::STAGE];
                i = iv[I::XIRC];
                lbl = match i { 1 => 20, 2 => 30, 3 | 4 => 110, 5 => 70, _ => 50 };
            }
            50 => {
                if iv[I::TOOBIG] == 0 { lbl = 70; continue; }
                iv[I::TOOBIG] = 0;
                if iv[I::RADINC] > 0 { lbl = 80; continue; }
                iv[I::STAGE] = -iv[I::STAGE];
                iv[I::XIRC] = iv[I::IRC];
                lbl = 60;
            }
            60 => {
                iv[I::TOOBIG] = 0;
                v[V::RADFAC] = v[V::DECFAC];
                iv[I::RADINC] -= 1;
                iv[I::IRC] = 5;
                iv[I::RESTOR] = 1;
                v[V::F] = v[V::FLSTGD];
                return;
            }
            70 => {
                if v[V::F] < v[V::FLSTGD] { lbl = 110; continue; }
                if iv[I::MODEL] != iv[I::MLSTGD] {
                    iv[I::MODEL] = iv[I::MLSTGD];
                    iv[I::SWITCH] = 1;
                }
                lbl = 80;
            }
            80 => {
                if v[V::FLSTGD] >= v[V::F0] { lbl = 110; continue; }
                if iv[I::STAGE] < iv[I::STGLIM] { goodx = false; }
                else if nfc < iv[I::NFGCAL] + iv[I::STGLIM] + 2 { goodx = false; }
                else if iv[I::SWITCH] != 0 { goodx = false; }
                iv[I::RESTOR] = 3;
                v[V::F] = v[V::FLSTGD];
                v[V::PREDUC] = v[V::PLSTGD];
                v[V::GTSTEP] = v[V::GTSLST];
                if iv[I::SWITCH] == 0 { rfac1 = v[V::DSTNRM] / v[V::DSTSAV]; }
                v[V::DSTNRM] = v[V::DSTSAV];
                if goodx {
                    v[V::FDIF] = v[V::F0] - v[V::F];
                    iv[I::IRC] = 4;
                    v[V::RADFAC] = rfac1;
                    return;
                }
                nfc = iv[I::NFGCAL];
                lbl = 110;
            }
            110 => {
                v[V::FDIF] = v[V::F0] - v[V::F];
                if v[V::FDIF] > v[V::TUNER2] * v[V::PREDUC] { lbl = 140; continue; }
                if iv[I::RADINC] > 0 { lbl = 140; continue; }
                if v[V::F] < v[V::F0] {
                    iv[I::NFGCAL] = nfc;
                } else {
                    iv[I::MLSTGD] = iv[I::MODEL];
                    v[V::FLSTGD] = v[V::F];
                    v[V::F] = v[V::F0];
                    iv[I::RESTOR] = 1;
                }
                iv[I::IRC] = 1;
                if iv[I::STAGE] >= iv[I::STGLIM] {
                    iv[I::IRC] = 5;
                    iv[I::RADINC] -= 1;
                }
                lbl = 160;
            }
            140 => {
                iv[I::NFGCAL] = nfc;
                rfac1 = 1.0;
                v[V::DSTSAV] = v[V::DSTNRM];
                if v[V::FDIF] > v[V::PREDUC] * v[V::TUNER1] { lbl = 190; continue; }
                iv[I::IRC] = if iv[I::STAGE] >= iv[I::STGLIM] { 4 } else { 2 };
                lbl = 160;
            }
            160 => {
                iv[I::XIRC] = iv[I::IRC];
                let emax = v[V::GTSTEP] + v[V::FDIF];
                v[V::RADFAC] = 0.5 * rfac1;
                if emax < v[V::GTSTEP] {
                    v[V::RADFAC] = rfac1 * v[V::RDFCMN].max(0.5 * v[V::GTSTEP] / emax);
                }
                lbl = 170;
            }
            170 => {
                if v[V::RELDX] <= v[V::XFTOL] { iv[I::IRC] = 12; lbl = 240; continue; }
                iv[I::IRC] = iv[I::XIRC];
                lbl = if v[V::F] < v[V::F0] { 200 } else { 230 };
            }
            190 => {
                if v[V::FDIF] < -v[V::TUNER3] * v[V::GTSTEP] || iv[I::RADINC] < 0
                    || iv[I::RESTOR] == 1 || iv[I::RESTOR] == 3 { lbl = 210; continue; }
                v[V::RADFAC] = v[V::RDFCMX];
                let gts = v[V::GTSTEP];
                if v[V::FDIF] < (0.5 / v[V::RADFAC] - 1.0) * gts {
                    v[V::RADFAC] = v[V::INCFAC].max(0.5 * gts / (gts + v[V::FDIF]));
                }
                iv[I::IRC] = 4;
                if v[V::STPPAR] == 0.0 { lbl = 230; continue; }
                if v[V::DST0] >= 0.0 && (v[V::DST0] < 2.0 * v[V::DSTNRM] || v[V::NREDUC] < 1.2 * v[V::FDIF]) {
                    lbl = 230; continue;
                }
                iv[I::IRC] = 5;
                iv[I::RADINC] += 1;
                lbl = 200;
            }
            200 => {
                v[V::FLSTGD] = v[V::F];
                iv[I::MLSTGD] = iv[I::MODEL];
                if iv[I::RESTOR] == 0 { iv[I::RESTOR] = 2; }
                v[V::DSTSAV] = v[V::DSTNRM];
                iv[I::NFGCAL] = nfc;
                v[V::PLSTGD] = v[V::PREDUC];
                v[V::GTSLST] = v[V::GTSTEP];
                lbl = 230;
            }
            210 => { v[V::RADFAC] = 1.0; iv[I::IRC] = 3; lbl = 230; }
            220 => {
                iv[I::IRC] = iv[I::XIRC];
                if !(v[V::DSTSAV] >= 0.0) { iv[I::IRC] = 12; }
                lbl = 240;
            }
            230 => { iv[I::XIRC] = iv[I::IRC]; lbl = 240; }
            240 => {
                if iv[I::RESTOR] == 1 && v[V::FLSTGD] < v[V::F0] { iv[I::RESTOR] = 3; }
                if v[V::F].abs() < v[V::AFCTOL] { iv[I::IRC] = 10; }
                if 0.5 * v[V::FDIF] > v[V::PREDUC] { return; }
                let emax = v[V::RFCTOL] * v[V::F0].abs();
                let emaxs = v[V::SCTOL] * v[V::F0].abs();
                if v[V::PREDUC] <= emaxs && (v[V::DSTNRM] > v[V::LMAXS] || v[V::STPPAR] == 0.0) {
                    iv[I::IRC] = 11;
                }
                if !(v[V::DST0] < 0.0) {
                    let mut k = 0;
                    if (v[V::NREDUC] > 0.0 && v[V::NREDUC] <= emax) || (v[V::NREDUC] == 0.0 && v[V::PREDUC] == 0.0) {
                        k = 2;
                    }
                    if v[V::STPPAR] == 0.0 && v[V::RELDX] <= v[V::XCTOL] && goodx { k += 1; }
                    if k > 0 { iv[I::IRC] = k + 6; }
                }
                // 250
                if iv[I::IRC] > 5 && iv[I::IRC] != 12 { return; }
                if v[V::STPPAR] == 0.0 { return; }
                if v[V::DSTNRM] > v[V::LMAXS] {
                    // 260
                    if 0.5 * v[V::DSTNRM] <= v[V::LMAXS] { return; }
                    let xmax = v[V::LMAXS] / v[V::DSTNRM];
                    if xmax * (2.0 - xmax) * v[V::PREDUC] >= emaxs { return; }
                } else {
                    if v[V::PREDUC] >= emaxs { return; }
                    if v[V::DST0] > 0.0 && 0.5 * v[V::DST0] <= v[V::LMAXS] { return; }
                }
                // 270
                if v[V::NREDUC] < 0.0 { lbl = 290; continue; }
                v[V::GTSLST] = v[V::GTSTEP];
                v[V::DSTSAV] = v[V::DSTNRM];
                if iv[I::IRC] == 12 { v[V::DSTSAV] = -v[V::DSTSAV]; }
                v[V::PLSTGD] = v[V::PREDUC];
                let k = iv[I::RESTOR];
                iv[I::RESTOR] = if k == 3 { 0 } else { 2 };
                iv[I::IRC] = 6;
                return;
            }
            280 => {
                v[V::GTSTEP] = v[V::GTSLST];
                v[V::DSTNRM] = v[V::DSTSAV].abs();
                iv[I::IRC] = iv[I::XIRC];
                if v[V::DSTSAV] <= 0.0 { iv[I::IRC] = 12; }
                v[V::NREDUC] = -v[V::PREDUC];
                v[V::PREDUC] = v[V::PLSTGD];
                iv[I::RESTOR] = 3;
                lbl = 290;
            }
            290 => {
                if -v[V::NREDUC] <= v[V::SCTOL] * v[V::F0].abs() { iv[I::IRC] = 11; }
                return;
            }
            _ => unreachable!("da7sst label {lbl}"),
        }
    }
}

/// DD7DOG(DIG, LV, N, NWTSTP, STEP, V): double-dogleg step; array args are bases into `m`.
pub(crate) fn dd7dog(m: &mut [f64], dig: usize, n: usize, nwtstp: usize, step: usize) {
    let v = m;
    let nwtnrm = v[V::DST0];
    let mut rlambd = 1.0;
    if nwtnrm > 0.0 { rlambd = v[V::RADIUS] / nwtnrm; }
    let gnorm = v[V::DGNORM];
    let ghinvg = 2.0 * v[V::NREDUC];
    v[V::GRDFAC] = 0.0;
    v[V::NWTFAC] = 0.0;
    if !(rlambd < 1.0) {
        v[V::STPPAR] = 0.0;
        v[V::DSTNRM] = nwtnrm;
        v[V::GTSTEP] = -ghinvg;
        v[V::PREDUC] = v[V::NREDUC];
        v[V::NWTFAC] = -1.0;
        for i in 1..=n { v[step + i] = -v[nwtstp + i]; }
        return;
    }
    v[V::DSTNRM] = v[V::RADIUS];
    let q = gnorm / v[V::GTHG];
    let cfact = q * q;
    let cnorm = gnorm * cfact;
    let relax = 1.0 - v[V::BIAS] * (1.0 - gnorm * cnorm / ghinvg);
    if !(rlambd < relax) {
        v[V::STPPAR] = 1.0 - (rlambd - relax) / (1.0 - relax);
        let t = -rlambd;
        v[V::GTSTEP] = t * ghinvg;
        v[V::PREDUC] = rlambd * (1.0 - 0.5 * rlambd) * ghinvg;
        v[V::NWTFAC] = t;
        for i in 1..=n { v[step + i] = t * v[nwtstp + i]; }
        return;
    }
    if !(cnorm < v[V::RADIUS]) {
        let t = -v[V::RADIUS] / gnorm;
        v[V::GRDFAC] = t;
        v[V::STPPAR] = 1.0 + cnorm / v[V::RADIUS];
        v[V::GTSTEP] = -v[V::RADIUS] * gnorm;
        let r = v[V::GTHG] / gnorm;
        v[V::PREDUC] = v[V::RADIUS] * (gnorm - 0.5 * v[V::RADIUS] * (r * r));
        for i in 1..=n { v[step + i] = t * v[dig + i]; }
        return;
    }
    let ctrnwt = cfact * relax * ghinvg / gnorm;
    let mut t1 = ctrnwt - gnorm * (cfact * cfact);
    let mut t2 = v[V::RADIUS] * (v[V::RADIUS] / gnorm) - gnorm * (cfact * cfact);
    let mut t = relax * nwtnrm;
    let femnsq = (t / gnorm) * t - ctrnwt - t1;
    t = t2 / (t1 + (t1 * t1 + femnsq * t2).sqrt());
    t1 = (t - 1.0) * cfact;
    v[V::GRDFAC] = t1;
    t2 = -t * relax;
    v[V::NWTFAC] = t2;
    v[V::STPPAR] = 2.0 - t;
    v[V::GTSTEP] = t1 * (gnorm * gnorm) + t2 * ghinvg;
    let h = v[V::GTHG] * t1;
    v[V::PREDUC] = -t1 * gnorm * ((t2 + 1.0) * gnorm) - t2 * (1.0 + 0.5 * t2) * ghinvg - 0.5 * (h * h);
    for i in 1..=n { v[step + i] = t1 * v[dig + i] + t2 * v[nwtstp + i]; }
}
