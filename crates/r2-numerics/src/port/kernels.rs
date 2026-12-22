//! PORT's vector and packed-triangle kernels, and the C replacements R's
//! `port.c` supplies for the Fortran utilities (dd7tpr = BLAS ddot,
//! dv2nrm = BLAS dnrm2, ...).
//!
//! Memory model: every array lives in one `m: &mut [f64]`; an array argument
//! is its *base* `b` with element `i` (1-based, as in the Fortran) at
//! `m[b + i]`. So Fortran's `V(K)` passed as an array is base `K - 1`, and
//! arrays that share storage in a call share it here too.
//! Packed lower triangles are stored row-wise: L(i,j) at i(i-1)/2 + j.

/// d1mach-based machine constants (DR7MDC).
pub(crate) fn dr7mdc(k: i32) -> f64 {
    let (big, eta, machep) = (f64::MAX, f64::MIN_POSITIVE, f64::EPSILON);
    match k {
        1 => eta,
        2 => (256.0 * eta).sqrt() / 16.0,
        3 => machep,
        4 => machep.sqrt(),
        5 => (big / 256.0).sqrt() * 16.0,
        _ => big,
    }
}

/// Inner product: reference BLAS ddot (its 5-way unrolled sum adds left to right).
pub(crate) fn dd7tpr(m: &[f64], n: usize, x: usize, y: usize) -> f64 {
    let mut s = 0.0;
    for i in 1..=n { s += m[x + i] * m[y + i]; }
    s
}

/// 2-norm: R 4.5's BLAS dnrm2 (LAPACK 3.12, Blue's three accumulators).
pub(crate) fn dv2nrm(m: &[f64], n: usize, x: usize) -> f64 {
    let tsml = 2f64.powi(-511);
    let tbig = 2f64.powi(486);
    let ssml = 2f64.powi(537);
    let sbig = 2f64.powi(-538);
    if n == 0 { return 0.0; }
    let (mut asml, mut amed, mut abig, mut notbig) = (0.0, 0.0, 0.0, true);
    for i in 1..=n {
        let ax = m[x + i].abs();
        if ax > tbig { let t = ax * sbig; abig += t * t; notbig = false; }
        else if ax < tsml { if notbig { let t = ax * ssml; asml += t * t; } }
        else { amed += ax * ax; }
    }
    let (scl, sumsq);
    if abig > 0.0 {
        if amed > 0.0 || amed > f64::MAX || amed.is_nan() { abig += (amed * sbig) * sbig; }
        scl = 1.0 / sbig;
        sumsq = abig;
    } else if asml > 0.0 {
        if amed > 0.0 || amed > f64::MAX || amed.is_nan() {
            let amed = amed.sqrt();
            let asml = asml.sqrt() / ssml;
            let (ymin, ymax) = if asml > amed { (amed, asml) } else { (asml, amed) };
            scl = 1.0;
            let r = ymin / ymax;
            sumsq = ymax * ymax * (1.0 + r * r);
        } else {
            scl = 1.0 / ssml;
            sumsq = asml;
        }
    } else {
        scl = 1.0;
        sumsq = amed;
    }
    scl * sumsq.sqrt()
}

/// w = a x + y.
pub(crate) fn dv2axy(m: &mut [f64], n: usize, w: usize, a: f64, x: usize, y: usize) {
    for i in 1..=n { m[w + i] = a * m[x + i] + m[y + i]; }
}

/// dest = src (memmove semantics).
pub(crate) fn dv7cpy(m: &mut [f64], n: usize, dest: usize, src: usize) {
    if n > 0 { m.copy_within(src + 1..src + 1 + n, dest + 1); }
}

/// dest = c.
pub(crate) fn dv7scp(m: &mut [f64], n: usize, dest: usize, c: f64) {
    for i in 1..=n { m[dest + i] = c; }
}

/// dest = scal * src.
#[allow(dead_code)]
pub(crate) fn dv7scl(m: &mut [f64], n: usize, dest: usize, scal: f64, src: usize) {
    for i in 1..=n { m[dest + i] = scal * m[src + i]; }
}

/// x = y * z (k >= 0) or y / z (k < 0), componentwise.
pub(crate) fn dv7vmp(m: &mut [f64], n: usize, x: usize, y: usize, z: usize, k: i32) {
    if k >= 0 { for i in 1..=n { m[x + i] = m[y + i] * m[z + i]; } }
    else { for i in 1..=n { m[x + i] = m[y + i] / m[z + i]; } }
}

/// Relative difference between x and x0 (DRLDST).
pub(crate) fn drldst(m: &[f64], p: usize, d: usize, x: usize, x0: usize) -> f64 {
    let (mut emax, mut xmax) = (0.0_f64, 0.0_f64);
    for i in 1..=p {
        let t = (m[d + i] * (m[x + i] - m[x0 + i])).abs();
        if emax < t { emax = t; }
        let t = m[d + i] * (m[x + i].abs() + m[x0 + i].abs());
        if xmax < t { xmax = t; }
    }
    if xmax > 0.0 { emax / xmax } else { 0.0 }
}

/// Solve L x = y (DL7IVM).
pub(crate) fn dl7ivm(m: &mut [f64], n: usize, x: usize, l: usize, y: usize) {
    let mut k = 1;
    while k <= n {
        if m[y + k] != 0.0 { break; }
        m[x + k] = 0.0;
        k += 1;
    }
    if k > n { return; }
    let mut j = k * (k + 1) / 2;
    m[x + k] = m[y + k] / m[l + j];
    if k >= n { return; }
    for i in k + 1..=n {
        let t = dd7tpr(m, i - 1, l + j, x);
        j += i;
        m[x + i] = (m[y + i] - t) / m[l + j];
    }
}

/// Solve L' x = y (DL7ITV).
pub(crate) fn dl7itv(m: &mut [f64], n: usize, x: usize, l: usize, y: usize) {
    for i in 1..=n { m[x + i] = m[y + i]; }
    let mut i0 = n * (n + 1) / 2;
    for ii in 1..=n {
        let i = n + 1 - ii;
        let xi = m[x + i] / m[l + i0];
        m[x + i] = xi;
        if i <= 1 { return; }
        i0 -= i;
        if xi == 0.0 { continue; }
        for j in 1..i { m[x + j] -= xi * m[l + i0 + j]; }
    }
}

/// x = L' y (DL7TVM).
pub(crate) fn dl7tvm(m: &mut [f64], n: usize, x: usize, l: usize, y: usize) {
    let mut i0 = 0;
    for i in 1..=n {
        let yi = m[y + i];
        m[x + i] = 0.0;
        for j in 1..=i { m[x + j] += yi * m[l + i0 + j]; }
        i0 += i;
    }
}

/// x = L y (DL7VML).
pub(crate) fn dl7vml(m: &mut [f64], n: usize, x: usize, l: usize, y: usize) {
    let mut i0 = n * (n + 1) / 2;
    for ii in 1..=n {
        let i = n + 1 - ii;
        i0 -= i;
        let mut t = 0.0;
        for j in 1..=i { t += m[l + i0 + j] * m[y + j]; }
        m[x + i] = t;
    }
}

/// W and Z for the BFGS update of the Cholesky factor (DW7ZBF).
pub(crate) fn dw7zbf(m: &mut [f64], l: usize, n: usize, s: usize, w: usize, y: usize, z: usize) {
    const EPS: f64 = 0.1;
    dl7tvm(m, n, w, l, s);
    let shs = dd7tpr(m, n, w, w);
    let ys = dd7tpr(m, n, y, s);
    let (cy, cs);
    if ys < EPS * shs {
        let theta = (1.0 - EPS) * shs / (shs - ys);
        let epsrt = EPS.sqrt();
        cy = theta / (shs * epsrt);
        cs = (1.0 + (theta - 1.0) / epsrt) / shs;
    } else {
        cy = 1.0 / (ys.sqrt() * shs.sqrt());
        cs = 1.0 / shs;
    }
    dl7ivm(m, n, z, l, y);
    for i in 1..=n { m[z + i] = cy * m[z + i] - cs * m[w + i]; }
}

/// Rank-two update of a packed Cholesky factor (DL7UPD); lplus may be l.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dl7upd(m: &mut [f64], beta: usize, gamma: usize, l: usize, lambda: usize,
                     lplus: usize, n: usize, w: usize, z: usize) {
    let (mut nu, mut eta) = (1.0_f64, 0.0_f64);
    if n > 1 {
        let mut s = 0.0;
        for i in 1..n {
            let j = n - i;
            s += m[w + j + 1] * m[w + j + 1];
            m[lambda + j] = s;
        }
        for j in 1..n {
            let wj = m[w + j];
            let a = nu * m[z + j] - eta * wj;
            let theta = 1.0 + a * wj;
            let s = a * m[lambda + j];
            let mut lj = (theta * theta + a * s).sqrt();
            if theta > 0.0 { lj = -lj; }
            m[lambda + j] = lj;
            let b = theta * wj + s;
            m[gamma + j] = b * nu / lj;
            m[beta + j] = (a - b * eta) / lj;
            nu = -nu / lj;
            eta = -(eta + (a * a) / (theta - lj)) / lj;
        }
    }
    m[lambda + n] = 1.0 + (nu * m[z + n] - eta * m[w + n]) * m[w + n];
    let mut jj = n * (n + 1) / 2;
    for k in 1..=n {
        let j = n + 1 - k;
        let lj = m[lambda + j];
        let ljj = m[l + jj];
        m[lplus + jj] = lj * ljj;
        let wj = m[w + j];
        m[w + j] = ljj * wj;
        let zj = m[z + j];
        m[z + j] = ljj * zj;
        if k != 1 {
            let bj = m[beta + j];
            let gj = m[gamma + j];
            let mut ij = jj + j;
            for i in j + 1..=n {
                let lij = m[l + ij];
                m[lplus + ij] = lj * lij + bj * m[w + i] + gj * m[z + i];
                m[w + i] += lij * wj;
                m[z + i] += lij * zj;
                ij += i;
            }
        }
        jj -= j;
    }
}
