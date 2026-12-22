//! QUADPACK's adaptive quadrature as R's `integrate` runs it (R's
//! `src/appl/integrate.c`): `dqags` on a finite interval (21-point
//! Gauss–Kronrod), `dqagi` on an infinite one (15-point rule after the
//! map x = bound + (1 - t)/t), both with Wynn's epsilon algorithm
//! extrapolating the sequence of sums.
//!
//! The integrand is evaluated a batch at a time, as R calls it: `f` gets a
//! slice of abscissae and overwrites it with the function values. So one R
//! call does 21 (or 15) points, and a vectorised R function runs at its
//! vector speed.
//!
//! Arrays keep QUADPACK's 1-based indices (slot 0 unused) so the code reads
//! line for line against the Fortran and R's C translation.
use r2_kernel::smath;

const EPMACH: f64 = f64::EPSILON;
const UFLOW: f64 = f64::MIN_POSITIVE;
const OFLOW: f64 = f64::MAX;

/// What `integrate` returns: the value, the error estimate, the number of
/// subintervals and QUADPACK's `ier` (0 = OK; see [`message`]).
#[derive(Debug, Clone, Copy)]
pub struct Integral {
    pub value: f64,
    pub abs_error: f64,
    pub subdivisions: usize,
    pub ier: i32,
    pub neval: usize,
}

/// R's message for each `ier`.
pub fn message(ier: i32) -> &'static str {
    match ier {
        0 => "OK",
        1 => "maximum number of subdivisions reached",
        2 => "roundoff error was detected",
        3 => "extremely bad integrand behaviour",
        4 => "roundoff error is detected in the extrapolation table",
        5 => "the integral is probably divergent",
        _ => "the input is invalid",
    }
}

/// One rule on [a, b]: (result, abserr, resabs, resasc).
type Rule = [f64; 4];

/// The error estimate's last step, shared by both rules.
fn finish_error(resk: f64, resg: f64, hlgth: f64, resabs: f64, resasc: f64) -> f64 {
    let mut abserr = ((resk - resg) * hlgth).abs();
    if resasc != 0.0 && abserr != 0.0 { abserr = resasc * 1f64.min(smath::pow(abserr * 200.0 / resasc, 1.5)); }
    if resabs > UFLOW / (EPMACH * 50.0) { abserr = (EPMACH * 50.0 * resabs).max(abserr); }
    abserr
}

const XGK21: [f64; 11] = [
    0.995657163025808080735527280689003, 0.973906528517171720077964012084452,
    0.930157491355708226001207180059508, 0.865063366688984510732096688423493,
    0.780817726586416897063717578345042, 0.679409568299024406234327365114874,
    0.562757134668604683339000099272694, 0.433395394129247190799265943165784,
    0.294392862701460198131126603103866, 0.148874338981631210884826001129720, 0.0,
];
const WGK21: [f64; 11] = [
    0.011694638867371874278064396062192, 0.032558162307964727478818972459390,
    0.054755896574351996031381300244580, 0.075039674810919952767043140916190,
    0.093125454583697605535065465083366, 0.109387158802297641899210590325805,
    0.123491976262065851077208252003104, 0.134709217311473325928054001771707,
    0.142775938577060080797094273138717, 0.147739104901338491374841515972068,
    0.149445554002916905664936468389821,
];
const WG10: [f64; 5] = [
    0.066671344308688137593568809893332, 0.149451349150580593145776339657697,
    0.219086362515982043995534934228163, 0.269266719309996355091226921569469,
    0.295524224714752870173892994651338,
];

/// `rdqk21`: the 21-point Kronrod rule and its embedded 10-point Gauss rule.
fn qk21<E>(f: &mut impl FnMut(&mut [f64]) -> Result<(), E>, a: f64, b: f64) -> Result<Rule, E> {
    let centr = (a + b) * 0.5;
    let hlgth = (b - a) * 0.5;
    let mut v = [0.0; 21];
    v[0] = centr;
    for j in 1..=5 {
        let absc = hlgth * XGK21[2 * j - 1];
        v[2 * j - 1] = centr - absc;
        v[2 * j] = centr + absc;
    }
    for j in 1..=5 {
        let absc = hlgth * XGK21[2 * j - 2];
        v[2 * j + 9] = centr - absc;
        v[2 * j + 10] = centr + absc;
    }
    f(&mut v)?;
    let fc = v[0];
    let mut resg = 0.0;
    let mut resk = WGK21[10] * fc;
    let mut resabs = resk.abs();
    let (mut fv1, mut fv2) = ([0.0; 10], [0.0; 10]);
    for j in 1..=5 {
        let jtw = 2 * j;
        let (f1, f2) = (v[2 * j - 1], v[2 * j]);
        fv1[jtw - 1] = f1;
        fv2[jtw - 1] = f2;
        let fsum = f1 + f2;
        resg += WG10[j - 1] * fsum;
        resk += WGK21[jtw - 1] * fsum;
        resabs += WGK21[jtw - 1] * (f1.abs() + f2.abs());
    }
    for j in 1..=5 {
        let jtwm1 = 2 * j - 1;
        let (f1, f2) = (v[2 * j + 9], v[2 * j + 10]);
        fv1[jtwm1 - 1] = f1;
        fv2[jtwm1 - 1] = f2;
        let fsum = f1 + f2;
        resk += WGK21[jtwm1 - 1] * fsum;
        resabs += WGK21[jtwm1 - 1] * (f1.abs() + f2.abs());
    }
    let reskh = resk * 0.5;
    let mut resasc = WGK21[10] * (fc - reskh).abs();
    for j in 0..10 { resasc += WGK21[j] * ((fv1[j] - reskh).abs() + (fv2[j] - reskh).abs()); }
    let dhlgth = hlgth.abs();
    let (resabs, resasc) = (resabs * dhlgth, resasc * dhlgth);
    Ok([resk * hlgth, finish_error(resk, resg, hlgth, resabs, resasc), resabs, resasc])
}

const XGK15: [f64; 8] = [
    0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
    0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
    0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
    0.207784955007898467600689403773245, 0.0,
];
const WGK15: [f64; 8] = [
    0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
    0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
    0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
    0.204432940075298892414161999234649, 0.209482141084727828012999174891714,
];
const WG7: [f64; 8] = [
    0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780,
    0.0, 0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327,
];

/// `rdqk15i`: the 15-point rule on (a, b) within (0, 1] after mapping the
/// infinite range: x = boun + dinf (1 - t)/t; `inf` 2 folds x and -x.
fn qk15i<E>(f: &mut impl FnMut(&mut [f64]) -> Result<(), E>, boun: f64, inf: i32, a: f64, b: f64) -> Result<Rule, E> {
    let dinf = inf.min(1) as f64;
    let centr = (a + b) * 0.5;
    let hlgth = (b - a) * 0.5;
    let map = |t: f64| boun + dinf * (1.0 - t) / t;
    let mut v = [0.0; 15];
    v[0] = map(centr);
    for j in 1..=7 {
        let absc = hlgth * XGK15[j - 1];
        v[2 * j - 1] = map(centr - absc);
        v[2 * j] = map(centr + absc);
    }
    let mut v2 = [0.0; 15];
    if inf == 2 { for (w, x) in v2.iter_mut().zip(&v) { *w = -x; } }
    f(&mut v)?;
    if inf == 2 { f(&mut v2)?; }
    let mut fval1 = v[0];
    if inf == 2 { fval1 += v2[0]; }
    let fc = fval1 / centr / centr;
    let mut resg = WG7[7] * fc;
    let mut resk = WGK15[7] * fc;
    let mut resabs = resk.abs();
    let (mut fv1, mut fv2) = ([0.0; 7], [0.0; 7]);
    for j in 1..=7 {
        let absc = hlgth * XGK15[j - 1];
        let (absc1, absc2) = (centr - absc, centr + absc);
        let (mut f1, mut f2) = (v[2 * j - 1], v[2 * j]);
        if inf == 2 { f1 += v2[2 * j - 1]; f2 += v2[2 * j]; }
        f1 = f1 / absc1 / absc1;
        f2 = f2 / absc2 / absc2;
        fv1[j - 1] = f1;
        fv2[j - 1] = f2;
        let fsum = f1 + f2;
        resg += WG7[j - 1] * fsum;
        resk += WGK15[j - 1] * fsum;
        resabs += WGK15[j - 1] * (f1.abs() + f2.abs());
    }
    let reskh = resk * 0.5;
    let mut resasc = WGK15[7] * (fc - reskh).abs();
    for j in 0..7 { resasc += WGK15[j] * ((fv1[j] - reskh).abs() + (fv2[j] - reskh).abs()); }
    let (resabs, resasc) = (resabs * hlgth, resasc * hlgth);
    Ok([resk * hlgth, finish_error(resk, resg, hlgth, resabs, resasc), resabs, resasc])
}

/// `rdqpsrt`: keep `iord` the subintervals in decreasing error order
/// (partly: only the part a limit-sized run can still reach).
fn qpsrt(limit: usize, last: usize, maxerr: &mut usize, ermax: &mut f64, elist: &[f64], iord: &mut [usize], nrmax: &mut usize) {
    'done: {
        if last <= 2 {
            iord[1] = 1;
            iord[2] = 2;
            break 'done;
        }
        let errmax = elist[*maxerr];
        if *nrmax > 1 {
            for _ in 1..*nrmax {
                let isucc = iord[*nrmax - 1];
                if errmax <= elist[isucc] { break; }
                iord[*nrmax] = isucc;
                *nrmax -= 1;
            }
        }
        let jupbn = if last > limit / 2 + 2 { limit + 3 - last } else { last };
        let errmin = elist[last];
        let jbnd = jupbn - 1;
        let mut i = *nrmax + 1;
        while i <= jbnd {
            let isucc = iord[i];
            if errmax >= elist[isucc] {
                iord[i - 1] = *maxerr;
                let mut k = jbnd;
                for _ in i..=jbnd {
                    let isucc = iord[k];
                    if errmin < elist[isucc] {
                        iord[k + 1] = last;
                        break 'done;
                    }
                    iord[k + 1] = isucc;
                    k -= 1;
                }
                iord[i] = last;
                break 'done;
            }
            iord[i - 1] = isucc;
            i += 1;
        }
        iord[jbnd] = *maxerr;
        iord[jupbn] = last;
    }
    *maxerr = iord[*nrmax];
    *ermax = elist[*maxerr];
}

/// `rdqelg`: Wynn's epsilon algorithm on `epstab[1..=n]`, returning the
/// extrapolated limit and its error estimate.
fn qelg(n: &mut usize, epstab: &mut [f64; 53], res3la: &mut [f64; 4], nres: &mut usize) -> (f64, f64) {
    *nres += 1;
    let mut abserr = OFLOW;
    let mut result = epstab[*n];
    'end: {
        if *n < 3 { break 'end; }
        let limexp = 50;
        epstab[*n + 2] = epstab[*n];
        let newelm = (*n - 1) / 2;
        epstab[*n] = OFLOW;
        let num = *n;
        let mut k1 = *n;
        let mut i = 1;
        while i <= newelm {
            let (k2, k3) = (k1 - 1, k1 - 2);
            let mut res = epstab[k1 + 2];
            let (e0, e1, e2) = (epstab[k3], epstab[k2], res);
            let e1abs = e1.abs();
            let delta2 = e2 - e1;
            let err2 = delta2.abs();
            let tol2 = e2.abs().max(e1abs) * EPMACH;
            let delta3 = e1 - e0;
            let err3 = delta3.abs();
            let tol3 = e1abs.max(e0.abs()) * EPMACH;
            if err2 <= tol2 && err3 <= tol3 {
                // e0, e1, e2 equal to machine accuracy: converged.
                result = res;
                abserr = err2 + err3;
                break 'end;
            }
            let e3 = epstab[k1];
            epstab[k1] = e1;
            let delta1 = e1 - e3;
            let err1 = delta1.abs();
            let tol1 = e1abs.max(e3.abs()) * EPMACH;
            let mut irregular = err1 <= tol1 || err2 <= tol2 || err3 <= tol3;
            let ss = 1.0 / delta1 + 1.0 / delta2 - 1.0 / delta3;
            if !irregular && (ss * e1).abs() <= 1e-4 { irregular = true; }
            if irregular {
                *n = i + i - 1;
                break;
            }
            res = e1 + 1.0 / ss;
            epstab[k1] = res;
            k1 -= 2;
            let err_a = err2 + (res - e2).abs() + err3;
            if err_a <= abserr {
                abserr = err_a;
                result = res;
            }
            i += 1;
        }
        if *n == limexp { *n = 2 * (limexp / 2) - 1; }
        let mut ib = if num % 2 == 0 { 2 } else { 1 };
        for _ in 1..=newelm + 1 {
            let ib2 = ib + 2;
            epstab[ib] = epstab[ib2];
            ib = ib2;
        }
        if num != *n {
            let mut indx = num - *n + 1;
            for i in 1..=*n {
                epstab[i] = epstab[indx];
                indx += 1;
            }
        }
        if *nres < 4 {
            res3la[*nres] = result;
            abserr = OFLOW;
        } else {
            abserr = (result - res3la[3]).abs() + (result - res3la[2]).abs() + (result - res3la[1]).abs();
            res3la[1] = res3la[2];
            res3la[2] = res3la[3];
            res3la[3] = result;
        }
    }
    (result, abserr.max(EPMACH * 5.0 * result.abs()))
}

/// The adaptive driver shared by `dqagse` and `dqagie` (they differ only in
/// the rule and the starting interval).
fn adaptive<E>(
    rule: &mut dyn FnMut(f64, f64) -> Result<Rule, E>,
    a: f64, b: f64, epsabs: f64, epsrel: f64, limit: usize,
) -> Result<(f64, f64, usize, i32), E> {
    if epsabs <= 0.0 && epsrel < (EPMACH * 50.0).max(5e-29) || limit < 1 { return Ok((0.0, 0.0, 0, 6)); }
    let mut alist = vec![0.0; limit + 1];
    let mut blist = vec![0.0; limit + 1];
    let mut rlist = vec![0.0; limit + 1];
    let mut elist = vec![0.0; limit + 1];
    let mut iord = vec![0usize; limit + 2];
    alist[1] = a;
    blist[1] = b;
    let mut ier = 0;
    let mut ierro = 0;
    let [mut result, mut abserr, defabs, resabs0] = rule(a, b)?;
    let dres = result.abs();
    let mut errbnd = epsabs.max(epsrel * dres);
    let mut last = 1;
    rlist[1] = result;
    elist[1] = abserr;
    iord[1] = 1;
    if abserr <= EPMACH * 100.0 * defabs && abserr > errbnd { ier = 2; }
    if limit == 1 { ier = 1; }
    if ier != 0 || (abserr <= errbnd && abserr != resabs0) || abserr == 0.0 { return Ok((result, abserr, last, ier)); }

    let mut rlist2 = [0.0; 53];
    let mut res3la = [0.0; 4];
    rlist2[1] = result;
    let mut errmax = abserr;
    let mut maxerr = 1;
    let mut area = result;
    let mut errsum = abserr;
    abserr = OFLOW;
    let mut nrmax = 1;
    let mut nres = 0;
    let mut numrl2 = 2;
    let mut ktmin = 0;
    let mut extrap = false;
    let mut noext = false;
    let (mut iroff1, mut iroff2, mut iroff3) = (0, 0, 0);
    let ksgn = if dres >= (1.0 - EPMACH * 50.0) * defabs { 1 } else { -1 };
    let (mut small, mut erlarg, mut ertest, mut correc) = (0.0, 0.0, 0.0, 0.0);

    // `sum_all` = QUADPACK's label L115: the plain sum of the pieces.
    let mut sum_all = false;
    last = 2;
    while last <= limit {
        let a1 = alist[maxerr];
        let b1 = (alist[maxerr] + blist[maxerr]) * 0.5;
        let (a2, b2) = (b1, blist[maxerr]);
        let erlast = errmax;
        let [area1, error1, _, defab1] = rule(a1, b1)?;
        let [area2, error2, _, defab2] = rule(a2, b2)?;
        let area12 = area1 + area2;
        let erro12 = error1 + error2;
        errsum = errsum + erro12 - errmax;
        area = area + area12 - rlist[maxerr];
        if !(defab1 == error1 || defab2 == error2) {
            if (rlist[maxerr] - area12).abs() <= area12.abs() * 1e-5 && erro12 >= errmax * 0.99 {
                if extrap { iroff2 += 1; } else { iroff1 += 1; }
            }
            if last > 10 && erro12 > errmax { iroff3 += 1; }
        }
        rlist[maxerr] = area1;
        rlist[last] = area2;
        errbnd = epsabs.max(epsrel * area.abs());
        if iroff1 + iroff2 >= 10 || iroff3 >= 20 { ier = 2; }
        if iroff2 >= 5 { ierro = 3; }
        if last == limit { ier = 1; }
        if a1.abs().max(b2.abs()) <= (EPMACH * 100.0 + 1.0) * (a2.abs() + UFLOW * 1e3) { ier = 4; }
        if error2 > error1 {
            alist[maxerr] = a2;
            alist[last] = a1;
            blist[last] = b1;
            rlist[maxerr] = area2;
            rlist[last] = area1;
            elist[maxerr] = error2;
            elist[last] = error1;
        } else {
            alist[last] = a2;
            blist[maxerr] = b1;
            blist[last] = b2;
            elist[maxerr] = error1;
            elist[last] = error2;
        }
        qpsrt(limit, last, &mut maxerr, &mut errmax, &elist, &mut iord, &mut nrmax);
        if errsum <= errbnd { sum_all = true; break; }
        if ier != 0 { break; }
        if last == 2 {
            small = (b - a).abs() * 0.375;
            erlarg = errsum;
            ertest = errbnd;
            rlist2[2] = area;
            last += 1;
            continue;
        }
        if noext { last += 1; continue; }
        erlarg -= erlast;
        if (b1 - a1).abs() > small { erlarg += erro12; }
        if !extrap {
            if (blist[maxerr] - alist[maxerr]).abs() > small { last += 1; continue; }
            extrap = true;
            nrmax = 2;
        }
        let mut large_left = false; // QUADPACK's `goto L90`
        if ierro != 3 && erlarg > ertest {
            let id = nrmax;
            let jupbnd = if last > limit / 2 + 2 { limit + 3 - last } else { last };
            for _ in id..=jupbnd {
                maxerr = iord[nrmax];
                errmax = elist[maxerr];
                if (blist[maxerr] - alist[maxerr]).abs() > small { large_left = true; break; }
                nrmax += 1;
            }
        }
        if large_left { last += 1; continue; }
        numrl2 += 1;
        rlist2[numrl2] = area;
        let (reseps, abseps) = qelg(&mut numrl2, &mut rlist2, &mut res3la, &mut nres);
        ktmin += 1;
        if ktmin > 5 && abserr < errsum * 0.001 { ier = 5; }
        if abseps < abserr {
            ktmin = 0;
            abserr = abseps;
            result = reseps;
            correc = erlarg;
            ertest = epsabs.max(epsrel * reseps.abs());
            if abserr <= ertest { break; }
        }
        if numrl2 == 1 { noext = true; }
        if ier == 5 { break; }
        maxerr = iord[1];
        errmax = elist[maxerr];
        nrmax = 1;
        extrap = false;
        small *= 0.5;
        erlarg = errsum;
        last += 1;
    }
    let last = last.min(limit);

    // L100: choose between the extrapolated result and the plain sum.
    if !sum_all {
        if abserr == OFLOW {
            sum_all = true;
        } else if ier + ierro != 0 {
            if ierro == 3 { abserr += correc; }
            if ier == 0 { ier = 3; }
            if result == 0.0 || area == 0.0 {
                if abserr > errsum { sum_all = true; } else if area == 0.0 {
                    if ier > 2 { ier -= 1; }
                    return Ok((result, abserr, last, ier));
                }
            } else if abserr / result.abs() > errsum / area.abs() {
                sum_all = true;
            }
        }
    }
    if !sum_all {
        // L110
        if !(ksgn == -1 && result.abs().max(area.abs()) <= defabs * 0.01)
            && (0.01 > result / area || result / area > 100.0 || errsum > area.abs())
        {
            ier = 5;
        }
    } else {
        result = rlist[1..=last].iter().sum();
        abserr = errsum;
    }
    if ier > 2 { ier -= 1; }
    Ok((result, abserr, last, ier))
}

/// `dqags`: the integral of `f` over the finite [a, b].
pub fn dqags<E>(mut f: impl FnMut(&mut [f64]) -> Result<(), E>, a: f64, b: f64, epsabs: f64, epsrel: f64, limit: usize) -> Result<Integral, E> {
    let (value, abs_error, last, ier) = adaptive(&mut |x, y| qk21(&mut f, x, y), a, b, epsabs, epsrel, limit)?;
    Ok(Integral { value, abs_error, subdivisions: last, ier, neval: if ier == 6 { 0 } else { 42 * last - 21 } })
}

/// `dqagi`: the integral over (bound, +Inf) for `inf` = 1, (-Inf, bound)
/// for -1, and (-Inf, +Inf) for 2 (bound ignored).
pub fn dqagi<E>(mut f: impl FnMut(&mut [f64]) -> Result<(), E>, bound: f64, inf: i32, epsabs: f64, epsrel: f64, limit: usize) -> Result<Integral, E> {
    let boun = if inf == 2 { 0.0 } else { bound };
    let (value, abs_error, last, ier) = adaptive(&mut |x, y| qk15i(&mut f, boun, inf, x, y), 0.0, 1.0, epsabs, epsrel, limit)?;
    let neval = if ier == 6 { 0 } else { (30 * last - 15) * if inf == 2 { 2 } else { 1 } };
    Ok(Integral { value, abs_error, subdivisions: last, ier, neval })
}

#[cfg(test)]
mod tests;
