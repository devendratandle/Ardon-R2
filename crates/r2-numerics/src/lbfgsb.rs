//! L-BFGS-B (Byrd, Lu, Nocedal and Zhu), as R's `optim(method =
//! "L-BFGS-B")` runs it (`src/appl/lbfgsb.c`, from the Fortran 2.x code):
//! limited-memory BFGS with simple bounds — generalised Cauchy point,
//! subspace minimisation, Moré–Thuente line search.
//!
//! The Fortran's reverse communication (return to the caller for f and g)
//! is turned into direct calls; the order of every evaluation and decision
//! is unchanged, so the iterates are R's. Matrices keep the Fortran layout
//! (column-major, 1-based through [`Mat`]) so each routine reads against
//! the original line by line.

mod linpack;
mod linesearch;
use linpack::{ddot, dpofa, dtrsl, Mat};
use linesearch::{dcsrch, Search, Task};

/// What `optim` reports.
#[derive(Debug, Clone)]
pub struct Bounded {
    pub x: Vec<f64>,
    pub f: f64,
    /// R's counts: function and gradient evaluations (equal).
    pub nfgv: usize,
    /// 0 converged, 1 maxit, 51 warning, 52 error / abnormal.
    pub fail: i32,
    pub message: String,
}

/// The whole persistent state of `mainlb` and its helpers.
struct State {
    n: usize, m: usize,
    ws: Mat, wy: Mat, sy: Mat, ss: Mat, wt: Mat, wn: Mat, snd: Mat,
    z: Vec<f64>, r: Vec<f64>, d: Vec<f64>, t: Vec<f64>,
    wa: Vec<f64>,           // 8m, 1-based in the helpers' comments
    index: Vec<usize>, iwhere: Vec<i32>, indx2: Vec<usize>, // 1-based (slot 0 unused)
    theta: f64, col: usize, head: usize, iupdat: usize, itail: usize, updatd: bool,
}

impl State {
    fn refresh(&mut self) {
        self.col = 0;
        self.head = 1;
        self.theta = 1.0;
        self.iupdat = 0;
        self.updatd = false;
    }

    /// `bmv`: p = M v for the 2col x 2col middle matrix. v and p 0-based.
    fn bmv(&self, v: &[f64], p: &mut [f64]) -> usize {
        let col = self.col;
        if col == 0 { return 0; }
        let sy = &self.sy;
        p[col] = v[col];
        for i in 2..=col {
            let i2 = col + i;
            let mut sum = 0.0;
            for k in 1..i { sum += sy.g(i, k) * v[k - 1] / sy.g(k, k); }
            p[i2 - 1] = v[i2 - 1] + sum;
        }
        let info = dtrsl(&self.wt, col, &mut p[col..2 * col], 11);
        if info != 0 { return info; }
        for i in 1..=col { p[i - 1] = v[i - 1] / sy.g(i, i).sqrt(); }
        let info = dtrsl(&self.wt, col, &mut p[col..2 * col], 1);
        if info != 0 { return info; }
        for i in 1..=col { p[i - 1] = -p[i - 1] / sy.g(i, i).sqrt(); }
        for i in 1..=col {
            let mut sum = 0.0;
            for k in i + 1..=col { sum += sy.g(k, i) * p[col + k - 1] / sy.g(i, i); }
            p[i - 1] += sum;
        }
        0
    }
}

fn active(n: usize, l: &[f64], u: &[f64], nbd: &[i32], x: &mut [f64], iwhere: &mut [i32]) -> (bool, bool) {
    let (mut cnstnd, mut boxed) = (false, true);
    for i in 0..n {
        if nbd[i] > 0 {
            if nbd[i] <= 2 && x[i] <= l[i] {
                if x[i] < l[i] { x[i] = l[i]; }
            } else if nbd[i] >= 2 && x[i] >= u[i] && x[i] > u[i] {
                x[i] = u[i];
            }
        }
    }
    for i in 0..n {
        if nbd[i] != 2 { boxed = false; }
        if nbd[i] == 0 {
            iwhere[i + 1] = -1;
        } else {
            cnstnd = true;
            iwhere[i + 1] = if nbd[i] == 2 && u[i] - l[i] <= 0.0 { 3 } else { 0 };
        }
    }
    (cnstnd, boxed)
}

fn projgr(n: usize, l: &[f64], u: &[f64], nbd: &[i32], x: &[f64], g: &[f64]) -> f64 {
    let mut sbgnrm: f64 = 0.0;
    for i in 0..n {
        let mut gi = g[i];
        if nbd[i] != 0 {
            if gi < 0.0 {
                if nbd[i] >= 2 && gi < x[i] - u[i] { gi = x[i] - u[i]; }
            } else if nbd[i] <= 2 && gi > x[i] - l[i] {
                gi = x[i] - l[i];
            }
        }
        if sbgnrm < gi.abs() { sbgnrm = gi.abs(); }
    }
    sbgnrm
}

/// `hpsolb` on t[1..=n], iorder[1..=n] (1-based slices).
fn hpsolb(n: usize, t: &mut [f64], iorder: &mut [usize], iheap: i32) {
    if iheap == 0 {
        for k in 2..=n {
            let ddum = t[k];
            let indxin = iorder[k];
            let mut i = k;
            while i > 1 {
                let j = i / 2;
                if ddum < t[j] {
                    t[i] = t[j];
                    iorder[i] = iorder[j];
                    i = j;
                } else { break; }
            }
            t[i] = ddum;
            iorder[i] = indxin;
        }
    }
    if n > 1 {
        let mut i = 1;
        let out = t[1];
        let indxou = iorder[1];
        let ddum = t[n];
        let indxin = iorder[n];
        loop {
            let mut j = i + i;
            if j <= n - 1 {
                if t[j + 1] < t[j] { j += 1; }
                if t[j] < ddum {
                    t[i] = t[j];
                    iorder[i] = iorder[j];
                    i = j;
                } else { break; }
            } else { break; }
        }
        t[i] = ddum;
        iorder[i] = indxin;
        t[n] = out;
        iorder[n] = indxou;
    }
}

/// `cauchy`: the generalised Cauchy point into st.z; c = W'(xcp - x) left
/// in wa[2m..4m]. Returns (info, nint).
#[allow(clippy::too_many_arguments)]
fn cauchy(st: &mut State, x: &[f64], l: &[f64], u: &[f64], nbd: &[i32], g: &[f64], sbgnrm: f64, epsmch: f64) -> (usize, usize) {
    let (n, m, col) = (st.n, st.m, st.col);
    if sbgnrm <= 0.0 {
        st.z.copy_from_slice(x);
        return (0, 0);
    }
    // 1-based work vectors (t and iorder use st.t / st.indx2)
    let mut tb = vec![0.0; n + 1];
    let mut bnded = true;
    let mut nfree = n + 1;
    let mut nbreak = 0usize;
    let mut ibkmin = 0usize;
    let mut bkmin = 0.0;
    let col2 = 2 * col;
    let mut f1 = 0.0;
    let mut p = vec![0.0; 2 * m];
    let mut c = vec![0.0; 2 * m];
    let mut wbp = vec![0.0; 2 * m];
    let mut v = vec![0.0; 2 * m];
    let (mut tl, mut tu) = (0.0, 0.0);
    for i in 1..=n {
        let neggi = -g[i - 1];
        if st.iwhere[i] != 3 && st.iwhere[i] != -1 {
            if nbd[i - 1] <= 2 { tl = x[i - 1] - l[i - 1]; }
            if nbd[i - 1] >= 2 { tu = u[i - 1] - x[i - 1]; }
            let xlower = nbd[i - 1] <= 2 && tl <= 0.0;
            let xupper = nbd[i - 1] >= 2 && tu <= 0.0;
            st.iwhere[i] = 0;
            if xlower {
                if neggi <= 0.0 { st.iwhere[i] = 1; }
            } else if xupper {
                if neggi >= 0.0 { st.iwhere[i] = 2; }
            } else if neggi.abs() <= 0.0 {
                st.iwhere[i] = -3;
            }
        }
        let mut pointr = st.head;
        if st.iwhere[i] != 0 && st.iwhere[i] != -1 {
            st.d[i - 1] = 0.0;
        } else {
            st.d[i - 1] = neggi;
            f1 -= neggi * neggi;
            for j in 1..=col {
                p[j - 1] += st.wy.g(i, pointr) * neggi;
                p[col + j - 1] += st.ws.g(i, pointr) * neggi;
                pointr = pointr % m + 1;
            }
            if nbd[i - 1] <= 2 && nbd[i - 1] != 0 && neggi < 0.0 {
                nbreak += 1;
                st.indx2[nbreak] = i;
                tb[nbreak] = tl / (-neggi);
                if nbreak == 1 || tb[nbreak] < bkmin { bkmin = tb[nbreak]; ibkmin = nbreak; }
            } else if nbd[i - 1] >= 2 && neggi > 0.0 {
                nbreak += 1;
                st.indx2[nbreak] = i;
                tb[nbreak] = tu / neggi;
                if nbreak == 1 || tb[nbreak] < bkmin { bkmin = tb[nbreak]; ibkmin = nbreak; }
            } else {
                nfree -= 1;
                st.indx2[nfree] = i;
                if neggi.abs() > 0.0 { bnded = false; }
            }
        }
    }
    if st.theta != 1.0 { for j in 0..col { p[col + j] *= st.theta; } }
    st.z.copy_from_slice(x);
    if nbreak == 0 && nfree == n + 1 { return (0, 0); }
    let mut f2 = -st.theta * f1;
    let f2_org = f2;
    if col > 0 {
        let info = st.bmv(&p, &mut v);
        if info != 0 { return (info, 0); }
        f2 -= ddot(&v[..col2], &p[..col2]);
    }
    let mut dtm = -f1 / f2;
    let mut tsum = 0.0;
    let mut nint = 1;
    let mut all_fixed = false;
    if nbreak > 0 {
        let mut nleft = nbreak;
        let mut iter = 1;
        let mut tj = 0.0;
        loop {
            let tj0 = tj;
            let ibp;
            if iter == 1 {
                tj = bkmin;
                ibp = st.indx2[ibkmin];
            } else {
                if iter == 2 && ibkmin != nbreak {
                    tb[ibkmin] = tb[nbreak];
                    st.indx2[ibkmin] = st.indx2[nbreak];
                }
                hpsolb(nleft, &mut tb, &mut st.indx2, iter as i32 - 2);
                tj = tb[nleft];
                ibp = st.indx2[nleft];
            }
            let dt = tj - tj0;
            if dtm < dt { break; }
            tsum += dt;
            nleft -= 1;
            iter += 1;
            let dibp = st.d[ibp - 1];
            st.d[ibp - 1] = 0.0;
            let zibp;
            if dibp > 0.0 {
                zibp = u[ibp - 1] - x[ibp - 1];
                st.z[ibp - 1] = u[ibp - 1];
                st.iwhere[ibp] = 2;
            } else {
                zibp = l[ibp - 1] - x[ibp - 1];
                st.z[ibp - 1] = l[ibp - 1];
                st.iwhere[ibp] = 1;
            }
            if nleft == 0 && nbreak == n {
                dtm = dt;
                all_fixed = true;
                break;
            }
            nint += 1;
            let dibp2 = dibp * dibp;
            f1 = f1 + dt * f2 + dibp2 - st.theta * dibp * zibp;
            f2 -= st.theta * dibp2;
            if col > 0 {
                for k in 0..col2 { c[k] += dt * p[k]; }
                let mut pointr = st.head;
                for j in 1..=col {
                    wbp[j - 1] = st.wy.g(ibp, pointr);
                    wbp[col + j - 1] = st.theta * st.ws.g(ibp, pointr);
                    pointr = pointr % m + 1;
                }
                let info = st.bmv(&wbp, &mut v);
                if info != 0 { return (info, nint); }
                let wmc = ddot(&c[..col2], &v[..col2]);
                let wmp = ddot(&p[..col2], &v[..col2]);
                let wmw = ddot(&wbp[..col2], &v[..col2]);
                for k in 0..col2 { p[k] -= dibp * wbp[k]; }
                f1 += dibp * wmc;
                f2 = f2 + dibp * 2.0 * wmp - dibp2 * wmw;
            }
            f2 = f2.max(epsmch * f2_org);
            if nleft > 0 {
                dtm = -f1 / f2;
                continue;
            } else if bnded {
                dtm = 0.0;
            } else {
                dtm = -f1 / f2;
            }
            break;
        }
    }
    if !all_fixed {
        if dtm <= 0.0 { dtm = 0.0; }
        tsum += dtm;
        for i in 0..n { st.z[i] += tsum * st.d[i]; }
    }
    if col > 0 { for k in 0..col2 { c[k] += dtm * p[k]; } }
    // wa layout as R: p in [0, 2m), c in [2m, 4m)
    st.wa[..2 * m].copy_from_slice(&p);
    st.wa[2 * m..4 * m].copy_from_slice(&c);
    (0, nint)
}

/// `freev`: free/active sets at the GCP; returns (nfree, nenter, ileave, wrk).
fn freev(st: &mut State, nfree_old: usize, iter: usize, cnstnd: bool) -> (usize, usize, usize, bool) {
    let n = st.n;
    let mut nenter = 0;
    let mut ileave = n + 1;
    if iter > 0 && cnstnd {
        for i in 1..=nfree_old {
            let k = st.index[i];
            if st.iwhere[k] > 0 {
                ileave -= 1;
                st.indx2[ileave] = k;
            }
        }
        for i in nfree_old + 1..=n {
            let k = st.index[i];
            if st.iwhere[k] <= 0 {
                nenter += 1;
                st.indx2[nenter] = k;
            }
        }
    }
    let wrk = ileave < n + 1 || nenter > 0 || st.updatd;
    let mut nfree = 0;
    let mut iact = n + 1;
    for i in 1..=n {
        if st.iwhere[i] <= 0 {
            nfree += 1;
            st.index[nfree] = i;
        } else {
            iact -= 1;
            st.index[iact] = i;
        }
    }
    (nfree, nenter, ileave, wrk)
}

/// `formk`: the LEL' factorisation of the reduced KKT matrix into wn.
fn formk(st: &mut State, nsub: usize, nenter: usize, ileave: usize) -> i32 {
    let (n, m, col, head) = (st.n, st.m, st.col, st.head);
    let upcl;
    if st.updatd {
        if st.iupdat > m {
            for jy in 1..m {
                let js = m + jy;
                st.snd.copy_run(m - jy, jy + 1, jy + 1, jy, jy);
                st.snd.copy_run(m - jy, js + 1, js + 1, js, js);
                st.snd.copy_run(m - 1, m + 2, jy + 1, m + 1, jy);
            }
        }
        let (pbegin, pend, dbegin, dend) = (1, nsub, nsub + 1, n);
        let iy = col;
        let is = m + col;
        let mut ipntr = head + col - 1;
        if ipntr > m { ipntr -= m; }
        let mut jpntr = head;
        for jy in 1..=col {
            let js = m + jy;
            let (mut t1, mut t2, mut t3) = (0.0, 0.0, 0.0);
            for k in pbegin..=pend {
                let k1 = st.index[k];
                t1 += st.wy.g(k1, ipntr) * st.wy.g(k1, jpntr);
            }
            for k in dbegin..=dend {
                let k1 = st.index[k];
                t2 += st.ws.g(k1, ipntr) * st.ws.g(k1, jpntr);
                t3 += st.ws.g(k1, ipntr) * st.wy.g(k1, jpntr);
            }
            st.snd.s(iy, jy, t1);
            st.snd.s(is, js, t2);
            st.snd.s(is, jy, t3);
            jpntr = jpntr % m + 1;
        }
        let jy = col;
        let mut jpntr = head + col - 1;
        if jpntr > m { jpntr -= m; }
        let mut ipntr = head;
        for i in 1..=col {
            let is = m + i;
            let mut t3 = 0.0;
            for k in pbegin..=pend {
                let k1 = st.index[k];
                t3 += st.ws.g(k1, ipntr) * st.wy.g(k1, jpntr);
            }
            ipntr = ipntr % m + 1;
            st.snd.s(is, jy, t3);
        }
        upcl = col - 1;
    } else {
        upcl = col;
    }
    let mut ipntr = head;
    for iy in 1..=upcl {
        let is = m + iy;
        let mut jpntr = head;
        for jy in 1..=iy {
            let js = m + jy;
            let (mut t1, mut t2, mut t3, mut t4) = (0.0, 0.0, 0.0, 0.0);
            for k in 1..=nenter {
                let k1 = st.indx2[k];
                t1 += st.wy.g(k1, ipntr) * st.wy.g(k1, jpntr);
                t2 += st.ws.g(k1, ipntr) * st.ws.g(k1, jpntr);
            }
            for k in ileave..=n {
                let k1 = st.indx2[k];
                t3 += st.wy.g(k1, ipntr) * st.wy.g(k1, jpntr);
                t4 += st.ws.g(k1, ipntr) * st.ws.g(k1, jpntr);
            }
            let a = st.snd.g(iy, jy) + t1 - t3;
            st.snd.s(iy, jy, a);
            let b = st.snd.g(is, js) - t2 + t4;
            st.snd.s(is, js, b);
            jpntr = jpntr % m + 1;
        }
        ipntr = ipntr % m + 1;
    }
    let mut ipntr = head;
    for is in m + 1..=m + upcl {
        let mut jpntr = head;
        for jy in 1..=upcl {
            let (mut t1, mut t3) = (0.0, 0.0);
            for k in 1..=nenter {
                let k1 = st.indx2[k];
                t1 += st.ws.g(k1, ipntr) * st.wy.g(k1, jpntr);
            }
            for k in ileave..=n {
                let k1 = st.indx2[k];
                t3 += st.ws.g(k1, ipntr) * st.wy.g(k1, jpntr);
            }
            let v = if is <= jy + m { st.snd.g(is, jy) + t1 - t3 } else { st.snd.g(is, jy) - t1 + t3 };
            st.snd.s(is, jy, v);
            jpntr = jpntr % m + 1;
        }
        ipntr = ipntr % m + 1;
    }
    for iy in 1..=col {
        let is = col + iy;
        let is1 = m + iy;
        for jy in 1..=iy {
            let js = col + jy;
            let js1 = m + jy;
            st.wn.s(jy, iy, st.snd.g(iy, jy) / st.theta);
            st.wn.s(js, is, st.snd.g(is1, js1) * st.theta);
        }
        for jy in 1..iy { st.wn.s(jy, is, -st.snd.g(is1, jy)); }
        for jy in iy..=col { st.wn.s(jy, is, st.snd.g(is1, jy)); }
        let v = st.wn.g(iy, iy) + st.sy.g(iy, iy);
        st.wn.s(iy, iy, v);
    }
    if dpofa(&mut st.wn, 1, col) != 0 { return -1; }
    let col2 = 2 * col;
    for js in col + 1..=col2 {
        let mut b: Vec<f64> = (1..=col).map(|i| st.wn.g(i, js)).collect();
        dtrsl(&st.wn, col, &mut b, 11);
        for i in 1..=col { st.wn.s(i, js, b[i - 1]); }
    }
    for is in col + 1..=col2 {
        for js in is..=col2 {
            let mut s = 0.0;
            for k in 1..=col { s += st.wn.g(k, is) * st.wn.g(k, js); }
            let v = st.wn.g(is, js) + s;
            st.wn.s(is, js, v);
        }
    }
    if dpofa(&mut st.wn, col + 1, col) != 0 { return -2; }
    0
}

/// `cmprlb`: r = -Z'(B(xcp - x) + g) for the free variables (r 0-based).
fn cmprlb(st: &mut State, x: &[f64], g: &[f64], nfree: usize, cnstnd: bool) -> i32 {
    let (n, m, col) = (st.n, st.m, st.col);
    if !cnstnd && col > 0 {
        for i in 0..n { st.r[i] = -g[i]; }
        return 0;
    }
    for i in 1..=nfree {
        let k = st.index[i];
        st.r[i - 1] = -st.theta * (st.z[k - 1] - x[k - 1]) - g[k - 1];
    }
    let c: Vec<f64> = st.wa[2 * m..4 * m].to_vec();
    let mut p = vec![0.0; 2 * m];
    if st.bmv(&c, &mut p) != 0 { return -8; }
    st.wa[..2 * m].copy_from_slice(&p);
    let mut pointr = st.head;
    for j in 1..=col {
        let a1 = p[j - 1];
        let a2 = st.theta * p[col + j - 1];
        for i in 1..=nfree {
            let k = st.index[i];
            st.r[i - 1] += st.wy.g(k, pointr) * a1 + st.ws.g(k, pointr) * a2;
        }
        pointr = pointr % m + 1;
    }
    0
}

/// `subsm`: subspace minimisation from the GCP st.z along the free
/// variables (direction from st.r), then backtrack into the box.
fn subsm(st: &mut State, nsub: usize, l: &[f64], u: &[f64], nbd: &[i32]) -> i32 {
    let (m, col) = (st.m, st.col);
    if nsub == 0 { return 0; }
    let mut wv = vec![0.0; 2 * m];
    let mut pointr = st.head;
    for i in 1..=col {
        let (mut t1, mut t2) = (0.0, 0.0);
        for j in 1..=nsub {
            let k = st.index[j];
            t1 += st.wy.g(k, pointr) * st.r[j - 1];
            t2 += st.ws.g(k, pointr) * st.r[j - 1];
        }
        wv[i - 1] = t1;
        wv[col + i - 1] = st.theta * t2;
        pointr = pointr % m + 1;
    }
    let col2 = 2 * col;
    if dtrsl(&st.wn, col2, &mut wv[..col2], 11) != 0 { return 1; }
    for i in 0..col { wv[i] = -wv[i]; }
    if dtrsl(&st.wn, col2, &mut wv[..col2], 1) != 0 { return 1; }
    let mut pointr = st.head;
    for jy in 1..=col {
        let js = col + jy;
        for i in 1..=nsub {
            let k = st.index[i];
            st.r[i - 1] += st.wy.g(k, pointr) * wv[jy - 1] / st.theta + st.ws.g(k, pointr) * wv[js - 1];
        }
        pointr = pointr % m + 1;
    }
    for i in 0..nsub { st.r[i] /= st.theta; }
    let mut alpha: f64 = 1.0;
    let mut temp1 = alpha;
    let mut ibd = 0;
    for i in 1..=nsub {
        let k = st.index[i];
        let dk = st.r[i - 1];
        if nbd[k - 1] != 0 {
            if dk < 0.0 && nbd[k - 1] <= 2 {
                let temp2 = l[k - 1] - st.z[k - 1];
                if temp2 >= 0.0 { temp1 = 0.0; } else if dk * alpha < temp2 { temp1 = temp2 / dk; }
            } else if dk > 0.0 && nbd[k - 1] >= 2 {
                let temp2 = u[k - 1] - st.z[k - 1];
                if temp2 <= 0.0 { temp1 = 0.0; } else if dk * alpha > temp2 { temp1 = temp2 / dk; }
            }
            if temp1 < alpha {
                alpha = temp1;
                ibd = i;
            }
        }
    }
    if alpha < 1.0 {
        let dk = st.r[ibd - 1];
        let k = st.index[ibd];
        if dk > 0.0 {
            st.z[k - 1] = u[k - 1];
            st.r[ibd - 1] = 0.0;
        } else if dk < 0.0 {
            st.z[k - 1] = l[k - 1];
            st.r[ibd - 1] = 0.0;
        }
    }
    for i in 1..=nsub {
        let k = st.index[i];
        st.z[k - 1] += alpha * st.r[i - 1];
    }
    0
}

/// `matupd`: add (d, r) to the limited memory and update SY, SS, theta.
fn matupd(st: &mut State, rr: f64, dr: f64, stp: f64, dtd: f64) {
    let (n, m) = (st.n, st.m);
    if st.iupdat <= m {
        st.col = st.iupdat;
        st.itail = (st.head + st.iupdat - 2) % m + 1;
    } else {
        st.itail = st.itail % m + 1;
        st.head = st.head % m + 1;
    }
    let it = st.itail;
    for i in 1..=n {
        st.ws.s(i, it, st.d[i - 1]);
        st.wy.s(i, it, st.r[i - 1]);
    }
    st.theta = rr / dr;
    let col = st.col;
    if st.iupdat > m {
        for j in 1..col {
            st.ss.copy_run(j, 2, j + 1, 1, j);
            st.sy.copy_run(col - j, j + 1, j + 1, j, j);
        }
    }
    let mut pointr = st.head;
    for j in 1..col {
        let mut a = 0.0;
        let mut b = 0.0;
        for i in 1..=n {
            a += st.d[i - 1] * st.wy.g(i, pointr);
            b += st.ws.g(i, pointr) * st.d[i - 1];
        }
        st.sy.s(col, j, a);
        st.ss.s(j, col, b);
        pointr = pointr % m + 1;
    }
    st.ss.s(col, col, if stp == 1.0 { dtd } else { stp * stp * dtd });
    st.sy.s(col, col, dr);
}

/// `formt`: T = theta SS + L D^-1 L', Cholesky into wt. Returns info.
fn formt(st: &mut State) -> i32 {
    let col = st.col;
    for j in 1..=col { st.wt.s(1, j, st.theta * st.ss.g(1, j)); }
    for i in 2..=col {
        for j in i..=col {
            let k1 = i.min(j) - 1;
            let mut ddum = 0.0;
            for k in 1..=k1 { ddum += st.sy.g(i, k) * st.sy.g(j, k) / st.sy.g(k, k); }
            st.wt.s(i, j, ddum + st.theta * st.ss.g(i, j));
        }
    }
    if dpofa(&mut st.wt, 1, col) != 0 { -3 } else { 0 }
}

/// R's `lbfgsb()` driver around `mainlb`. `nbd`: 0 free, 1 lower, 2 both,
/// 3 upper. `fg` gives (f, g) at x; it is where R's "needs finite values"
/// check belongs.
#[allow(clippy::too_many_arguments)]
pub fn lbfgsb<E>(
    x0: &[f64], l: &[f64], u: &[f64], nbd: &[i32], m: usize, factr: f64, pgtol: f64, maxit: usize,
    fg: &mut dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), E>,
) -> Result<Bounded, E> {
    let n = x0.len();
    let mut x = x0.to_vec();
    let fin = |x: Vec<f64>, f: f64, nfgv: usize, fail: i32, msg: &str| Ok(Bounded { x, f, nfgv, fail, message: msg.to_string() });
    if n == 0 { let (f, _) = fg(&x)?; return fin(x, f, 1, 0, "NOTHING TO DO"); }
    // errclb
    if m == 0 { return fin(x, f64::NAN, 0, 52, "ERROR: M .LE. 0"); }
    if factr < 0.0 { return fin(x, f64::NAN, 0, 52, "ERROR: FACTR .LT. 0"); }
    for i in 0..n {
        if !(0..=3).contains(&nbd[i]) { return fin(x, f64::NAN, 0, 52, "ERROR: INVALID NBD"); }
        if nbd[i] == 2 && l[i] > u[i] { return fin(x, f64::NAN, 0, 52, "ERROR: NO FEASIBLE SOLUTION"); }
    }
    let epsmch = f64::EPSILON;
    let tol = factr * epsmch;
    let mut st = State {
        n, m,
        ws: Mat::new(n, m), wy: Mat::new(n, m), sy: Mat::new(m, m), ss: Mat::new(m, m), wt: Mat::new(m, m),
        wn: Mat::new(2 * m, 2 * m), snd: Mat::new(2 * m, 2 * m),
        z: vec![0.0; n], r: vec![0.0; n], d: vec![0.0; n], t: vec![0.0; n],
        wa: vec![0.0; 8 * m],
        index: vec![0; n + 1], iwhere: vec![0; n + 1], indx2: vec![0; n + 1],
        theta: 1.0, col: 0, head: 1, iupdat: 0, itail: 0, updatd: false,
    };
    let (cnstnd, boxed) = active(n, l, u, nbd, &mut x, &mut st.iwhere);
    let (mut f, mut g) = fg(&x)?;
    let mut nfgv = 1usize;
    let mut sbgnrm = projgr(n, l, u, nbd, &x, &g);
    if sbgnrm <= pgtol { return fin(x, f, nfgv, 0, "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL"); }
    let mut iter = 0usize;        // mainlb's
    let mut r_iter = 0usize;      // R's NEW_X counter
    let mut nfree = n;
    let mut wrk: bool;
    let (mut nenter, mut ileave) = (0usize, n + 1);
    let mut search = Search::default();
    let (mut fold, mut gd, mut stp, mut dtd): (f64, f64, f64, f64);
    let mut gdold = 0.0;
    'outer: loop {
        // L222
        if !cnstnd && st.col > 0 {
            st.z.copy_from_slice(&x);
            wrk = st.updatd;
        } else {
            let (info, _nint) = cauchy(&mut st, &x, l, u, nbd, &g, sbgnrm, epsmch);
            if info != 0 { st.refresh(); continue 'outer; }
            let fr = freev(&mut st, nfree, iter, cnstnd);
            nfree = fr.0;
            nenter = fr.1;
            ileave = fr.2;
            wrk = fr.3;
        }
        // L333
        if !(nfree == 0 || st.col == 0) {
            let mut info = if wrk { formk(&mut st, nfree, nenter, ileave) } else { 0 };
            if info == 0 {
                info = cmprlb(&mut st, &x, &g, nfree, cnstnd);
                if info == 0 { info = subsm(&mut st, nfree, l, u, nbd); }
            }
            if info != 0 { st.refresh(); continue 'outer; }
        }
        // L555: line search
        for i in 0..n { st.d[i] = st.z[i] - x[i]; }
        dtd = ddot(&st.d, &st.d);
        let dnorm = dtd.sqrt();
        let mut stpmx = 1e10;
        if cnstnd {
            if iter == 0 {
                stpmx = 1.0;
            } else {
                for i in 0..n {
                    let a1 = st.d[i];
                    if nbd[i] != 0 {
                        if a1 < 0.0 && nbd[i] <= 2 {
                            let a2 = l[i] - x[i];
                            if a2 >= 0.0 { stpmx = 0.0; } else if a1 * stpmx < a2 { stpmx = a2 / a1; }
                        } else if a1 > 0.0 && nbd[i] >= 2 {
                            let a2 = u[i] - x[i];
                            if a2 <= 0.0 { stpmx = 0.0; } else if a1 * stpmx > a2 { stpmx = a2 / a1; }
                        }
                    }
                }
            }
        }
        stp = if iter == 0 && !boxed { (1.0 / dnorm).min(stpmx) } else { 1.0 };
        st.t.copy_from_slice(&x);
        st.r.copy_from_slice(&g);
        fold = f;
        let mut ifun = 0usize;
        let mut iback = 0usize;
        let mut csave = Task::Start;
        let mut info = 0i32;
        loop {
            // L556
            gd = ddot(&g, &st.d);
            if ifun == 0 {
                gdold = gd;
                if gd >= 0.0 { info = -4; break; }
            }
            dcsrch(f, gd, &mut stp, 0.0, stpmx, &mut csave, &mut search);
            if csave != Task::Conv && csave != Task::Warn {
                ifun += 1;
                nfgv += 1;
                iback = ifun - 1;
                if stp == 1.0 { x.copy_from_slice(&st.z); } else { for i in 0..n { x[i] = stp * st.d[i] + st.t[i]; } }
                if iback >= 20 { break; }
                let (f1, g1) = fg(&x)?;
                f = f1;
                g = g1;
                continue;
            }
            break; // NEW_X
        }
        let failed = info != 0 || (csave != Task::Conv && csave != Task::Warn && iback >= 20);
        if failed {
            x.copy_from_slice(&st.t);
            g.copy_from_slice(&st.r);
            f = fold;
            if st.col == 0 {
                if info == 0 { nfgv -= 1; }
                return fin(x, f, nfgv, 52, "ABNORMAL_TERMINATION_IN_LNSRCH");
            }
            if info == 0 { nfgv -= 1; }
            st.refresh();
            continue 'outer;
        }
        iter += 1;
        sbgnrm = projgr(n, l, u, nbd, &x, &g);
        // NEW_X goes back to R's driver, which counts and checks maxit
        r_iter += 1;
        if r_iter > maxit { return fin(x, f, nfgv, 1, "NEW_X"); }
        // L777
        if sbgnrm <= pgtol { return fin(x, f, nfgv, 0, "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL"); }
        let ddum = fold.abs().max(f.abs()).max(1.0);
        if fold - f <= tol * ddum { return fin(x, f, nfgv, 0, "CONVERGENCE: REL_REDUCTION_OF_F <= FACTR*EPSMCH"); }
        for i in 0..n { st.r[i] = g[i] - st.r[i]; }
        let rr = ddot(&st.r, &st.r);
        let (dr, ddum2);
        if stp == 1.0 {
            dr = gd - gdold;
            ddum2 = -gdold;
        } else {
            dr = (gd - gdold) * stp;
            for v in st.d.iter_mut() { *v *= stp; }
            ddum2 = -gdold * stp;
        }
        if dr <= epsmch * ddum2 {
            st.updatd = false;
            continue 'outer;
        }
        st.updatd = true;
        st.iupdat += 1;
        matupd(&mut st, rr, dr, stp, dtd);
        if formt(&mut st) != 0 { st.refresh(); }
    }
}

#[cfg(test)]
mod tests;
