//! Linear algebra: chol, svd, eigen, det, solve, triangular solves, conditioning.

use r2_types::*;
use crate::{gv, gn, Engine};
use crate::err;

// ── svd() — Singular Value Decomposition ─────────────────────────────

// Phase R.4: bi_svd moved to r2-linalg::ops. Returns full thin SVD
// (`$d`, `$u`, `$v`) via `dgesvd_full` (shipped v0.1.0).
pub(crate) fn bi_chol(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_base::linalg_ops::bi_chol(a)
}

pub(crate) fn bi_svd(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_base::linalg_ops::bi_svd(a)
}

// ── eigen() — Eigenvalue decomposition ───────────────────────────────

// Phase R.4: bi_eigen moved to r2-linalg::ops.
pub(crate) fn bi_eigen(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_base::linalg_ops::bi_eigen(a)
}

// ── det() — matrix determinant via LU (partial pivoting) ─────────────

pub(crate) fn bi_det(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let m = match &gv(a, 0) {
        RVal::Matrix(m) => m.clone(),
        _ => return err!(Runtime, "det: argument must be a matrix"),
    };
    if m.nrow != m.ncol { return err!(Runtime, "det: 'a' must be a square matrix"); }
    let d = r2_linalg::ddet(m.nrow, &m.data)
        .map_err(|e| R2Err { msg: format!("det: {}", e), kind: ErrKind::Runtime })?;
    Ok(RVal::Numeric(vec![r2_types::na::from_cell(d)].into(), Attrs::default()))
}

// ── solve() — matrix inverse, or solve a·x = b ───────────────────────

pub(crate) fn bi_solve(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if matches!(a.first().map(|x| &x.value), Some(RVal::TypeInstance(i)) if i.type_name.as_ref() == "qr") {
        return r2_base::qr_ops::solve_qr(a);
    }
    let m = match &gv(a, 0) {
        RVal::Matrix(m) => m.clone(),
        _ => return err!(Runtime, "solve: 'a' must be a matrix"),
    };
    if m.nrow != m.ncol { return err!(Runtime, "solve: 'a' must be a square matrix"); }
    match a.get(1).map(|x| &x.value) {
        // solve(a): inverse.
        None | Some(RVal::Null) => {
            let inv = r2_linalg::dgetri(m.nrow, &m.data)
                .map_err(|e| R2Err { msg: format!("solve: {}", e), kind: ErrKind::Runtime })?;
            Ok(RVal::Matrix(Matrix::new(inv, m.nrow, m.ncol)))
        }
        // solve(a, B): solve for each column of B.
        // solve(a, B): one LU, all columns of B solved together (it once
        // re-factored A for every column).
        Some(RVal::Matrix(b)) => {
            if b.nrow != m.nrow { return err!(Runtime, "solve: 'b' must have the same number of rows as 'a'"); }
            let out = lu_solve(&m, &b.data, b.ncol)?;
            Ok(RVal::Matrix(Matrix::new(out, b.nrow, b.ncol)))
        }
        // solve(a, b): b a vector.
        Some(other) => {
            let bvec: Vec<f64> = e.as_reals(other)?.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
            if bvec.len() != m.nrow { return err!(Runtime, "solve: length of 'b' must match the matrix dimension"); }
            let x = lu_solve(&m, &bvec, 1)?;
            Ok(RVal::Numeric(r2_types::na::from_cells(&x).into(), Attrs::default()))
        }
    }
}

/// `A·X = B` for `nrhs` column-major right-hand sides: LU once, then the
/// blocked triangular solves.
pub(crate) fn lu_solve(m: &Matrix, b: &[f64], nrhs: usize) -> Result<Vec<f64>, R2Err> {
    let fail = |e: r2_linalg::LinalgError| R2Err { msg: format!("solve: {}", e), kind: ErrKind::Runtime };
    let mut lu = m.data.to_vec();
    let ipiv = r2_linalg::dgetrf(m.nrow, &mut lu).map_err(fail)?;
    r2_linalg::dgetrs(m.nrow, &lu, &ipiv, b, nrhs).map_err(fail)
}

// ── backsolve()/forwardsolve() — triangular solve ────────────────────

/// Read a named logical argument (`TRUE`/`FALSE`, or numeric ≠ 0) if present.
pub(crate) fn named_bool(a: &[EvalArg], name: &str) -> Option<bool> {
    match gn(a, name)? {
        RVal::Logical(b, _) => b.first().copied().flatten(),
        RVal::Numeric(v, _) => v.first().copied().flatten().map(|x| x != 0.0),
        RVal::Integer(v, _) => v.first().copied().flatten().map(|x| x != 0),
        _ => None,
    }
}

/// `backsolve(r, x, k, upper.tri = TRUE, transpose = FALSE)` and
/// `forwardsolve(l, x, k, upper.tri = FALSE, transpose = FALSE)` — solve the
/// triangular system `op(r)·y = x` by substitution. `x` may be a vector or a
/// matrix (each column solved independently). `k` selects the leading k×k
/// block. Built on `r2_linalg::dtrsv_gen`.
pub(crate) fn triangular_solve(e: &mut Engine, a: &[EvalArg], default_upper: bool, who: &str) -> Result<RVal, R2Err> {
    let r = match &gv(a, 0) {
        RVal::Matrix(m) => m.clone(),
        _ => return err!(Runtime, "{}: first argument must be a matrix", who),
    };
    if r.nrow != r.ncol { return err!(Runtime, "{}: matrix must be square", who); }
    let n = r.nrow;
    let upper = named_bool(a, "upper.tri").unwrap_or(default_upper);
    let transpose = named_bool(a, "transpose").unwrap_or(false);
    // k: named, else the third positional arg, else n.
    let k = match gn(a, "k").or_else(|| a.get(2).filter(|x| x.name.is_none()).map(|x| x.value.clone())) {
        Some(v) => e.as_reals(&v)?.first().copied().flatten().map(|x| x as usize).unwrap_or(n),
        None => n,
    };
    if k == 0 || k > n { return err!(Runtime, "{}: 'k' out of range", who); }

    // Leading k×k block of r (column-major).
    let rsub: Vec<f64> = if k == n { r.data.to_vec() } else {
        let mut s = vec![0.0; k * k];
        for c in 0..k { for row in 0..k { s[c * k + row] = r.data[c * n + row]; } }
        s
    };

    // x: the second positional argument.
    let xval = a.get(1).map(|x| x.value.clone()).unwrap_or(RVal::Null);
    let solve_col = |b: &mut Vec<f64>| -> Result<(), R2Err> {
        r2_linalg::dtrsv_gen(k, &rsub, b, upper, transpose)
            .map_err(|err| R2Err { msg: format!("{}: {}", who, err), kind: ErrKind::Runtime })
    };

    match xval {
        RVal::Matrix(x) => {
            if x.nrow < k { return err!(Runtime, "{}: 'x' has fewer rows than 'k'", who); }
            let mut out = vec![0.0; k * x.ncol];
            for c in 0..x.ncol {
                let mut b: Vec<f64> = (0..k).map(|row| x.data[c * x.nrow + row]).collect();
                solve_col(&mut b)?;
                for row in 0..k { out[c * k + row] = b[row]; }
            }
            Ok(RVal::Matrix(Matrix::new(out, k, x.ncol)))
        }
        other => {
            let xv: Vec<f64> = e.as_reals(&other)?.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
            if xv.len() < k { return err!(Runtime, "{}: length of 'x' is less than 'k'", who); }
            let mut b = xv[..k].to_vec();
            solve_col(&mut b)?;
            Ok(RVal::Numeric(b.iter().map(|v| Some(*v)).collect::<Vec<_>>().into(), Attrs::default()))
        }
    }
}

pub(crate) fn bi_backsolve(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    triangular_solve(e, a, true, "backsolve")
}

pub(crate) fn bi_forwardsolve(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    triangular_solve(e, a, false, "forwardsolve")
}

// ── rcond()/kappa() — condition number ───────────────────────────────

/// `rcond(x)` — reciprocal of the 1-norm condition number,
/// `1 / (‖A‖₁ · ‖A⁻¹‖₁)`, computed exactly via the LU inverse. Returns 0 for a
/// singular matrix. (LAPACK estimates this; we compute it exactly — accurate
/// and fine for the moderate n where R2 is used.)
pub(crate) fn bi_rcond(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let m = match &gv(a, 0) {
        RVal::Matrix(m) => m.clone(),
        _ => return err!(Runtime, "rcond: argument must be a matrix"),
    };
    if m.nrow != m.ncol { return err!(Runtime, "rcond: matrix must be square"); }
    let n = m.nrow;
    let norm1 = |data: &[f64]| (0..n).map(|c| (0..n).map(|r| data[c * n + r].abs()).sum::<f64>())
        .fold(0.0f64, f64::max);
    let a_norm = norm1(&m.data);
    let rc = match r2_linalg::dgetri(n, &m.data) {
        Ok(inv) => {
            let inv_norm = norm1(&inv);
            if a_norm == 0.0 || inv_norm == 0.0 { 0.0 } else { 1.0 / (a_norm * inv_norm) }
        }
        Err(_) => 0.0, // singular → condition number ∞ → rcond 0
    };
    Ok(RVal::Numeric(vec![Some(rc)].into(), Attrs::default()))
}

/// `kappa(z)` — 2-norm condition number `σ_max / σ_min` (R's
/// `kappa(z, exact = TRUE)`; R's default is a cheaper estimate), from the
/// shared singular-value routine `svd()` uses. `Inf` for a singular matrix.
pub(crate) fn bi_kappa(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let m = match &gv(a, 0) {
        RVal::Matrix(m) => m.clone(),
        _ => return err!(Runtime, "kappa: argument must be a matrix"),
    };
    let (rows, cols) = (m.nrow, m.ncol);
    // the routine wants at least as many rows as columns; the transpose has the same σ
    let sigma = if rows >= cols {
        r2_linalg::dgesvd(rows, cols, &m.data)
    } else {
        let mut t = vec![0.0f64; rows * cols];
        for i in 0..rows { for j in 0..cols { t[i * cols + j] = m.data[j * rows + i]; } }
        r2_linalg::dgesvd(cols, rows, &t)
    }.map_err(|e| R2Err { msg: format!("kappa: {}", e), kind: ErrKind::Runtime })?;
    let smax = sigma.first().copied().unwrap_or(0.0);
    let smin = sigma.last().copied().unwrap_or(0.0);
    let k = if smin <= 0.0 { f64::INFINITY } else { smax / smin };
    Ok(RVal::Numeric(vec![Some(k)].into(), Attrs::default()))
}
