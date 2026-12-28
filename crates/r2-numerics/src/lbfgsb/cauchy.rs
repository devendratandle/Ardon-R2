//! The generalised Cauchy point of L-BFGS-B, and the heap that orders its
//! breakpoints.

use super::*;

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
pub(super) fn cauchy(st: &mut State, x: &[f64], l: &[f64], u: &[f64], nbd: &[i32], g: &[f64], sbgnrm: f64, epsmch: f64) -> (usize, usize) {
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
