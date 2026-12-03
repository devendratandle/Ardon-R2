//! The LINPACK pieces L-BFGS-B uses, on a 1-based column-major matrix:
//! `dpofa` (R's relative-tolerance Cholesky) and `dtrsl`, plus `ddot`.

/// A column-major matrix addressed 1-based, as the Fortran.
pub(super) struct Mat { a: Vec<f64>, ld: usize }

impl Mat {
    pub(super) fn new(rows: usize, cols: usize) -> Self { Mat { a: vec![0.0; rows * cols], ld: rows } }
    #[inline] pub(super) fn ix(&self, i: usize, j: usize) -> usize { (j - 1) * self.ld + (i - 1) }
    #[inline] pub(super) fn g(&self, i: usize, j: usize) -> f64 { self.a[self.ix(i, j)] }
    #[inline] pub(super) fn s(&mut self, i: usize, j: usize, v: f64) { let k = self.ix(i, j); self.a[k] = v; }
    /// BLAS dcopy of `len` consecutive elements (stride 1) from (i1,j1) to (i2,j2).
    pub(super) fn copy_run(&mut self, len: usize, i1: usize, j1: usize, i2: usize, j2: usize) {
        let (src, dst) = (self.ix(i1, j1), self.ix(i2, j2));
        for k in 0..len { self.a[dst + k] = self.a[src + k]; }
    }
}

/// LINPACK `dpofa` as R ships it: Cholesky of the leading n x n of the
/// matrix at (off, off), upper factor in place; R's relative tolerance
/// (s <= 1e-14 |a(j,j)| is singular). Returns `info` (0 = success).
pub(super) fn dpofa(a: &mut Mat, off: usize, n: usize) -> usize {
    const EPS: f64 = 1e-14;
    let at = |i: usize, j: usize| (i + off - 1, j + off - 1);
    for j in 1..=n {
        let mut s = 0.0;
        for k in 1..j {
            let (kr, jc) = at(k, j);
            let mut t = a.g(kr, jc);
            for q in 1..k {
                let (qr, kc) = at(q, k);
                let (_, jc2) = at(q, j);
                t -= a.g(qr, kc) * a.g(qr, jc2);
            }
            let (kr2, kc2) = at(k, k);
            t /= a.g(kr2, kc2);
            a.s(kr, jc, t);
            s += t * t;
        }
        let (jr, jc) = at(j, j);
        let ajj = a.g(jr, jc);
        let s = ajj - s;
        if s <= EPS * ajj.abs() { return j; }
        a.s(jr, jc, s.sqrt());
    }
    0
}

/// LINPACK `dtrsl` for an upper-triangular t (the leading n x n of `t`):
/// job 01 solves t x = b, job 11 solves t' x = b. `b` is 0-based, length n.
pub(super) fn dtrsl(t: &Mat, n: usize, b: &mut [f64], job: u8) -> usize {
    for i in 1..=n { if t.g(i, i) == 0.0 { return i; } }
    if job == 1 {
        b[n - 1] /= t.g(n, n);
        for jj in 2..=n {
            let j = n - jj + 1;
            let temp = -b[j];
            for i in 1..=j { b[i - 1] += temp * t.g(i, j + 1); }
            b[j - 1] /= t.g(j, j);
        }
    } else {
        b[0] /= t.g(1, 1);
        for j in 2..=n {
            let mut s = 0.0;
            for i in 1..j { s += t.g(i, j) * b[i - 1]; }
            b[j - 1] = (b[j - 1] - s) / t.g(j, j);
        }
    }
    0
}

#[inline] pub(super) fn ddot(a: &[f64], b: &[f64]) -> f64 { let mut s = 0.0; for k in 0..a.len() { s += a[k] * b[k]; } s }
