//! R2 Linalg builtins — Phase R.4.
//!
//! Domain crate for builtin functions whose body is a thin wrapper over
//! the BLAS-style numerical kernels (`dgesvd`, `dsyev`, …) plus the
//! lightweight constructors that produce `RVal::Matrix` / `RVal::Tensor`.
//!
//! All builtins follow the locked pure pattern
//! `fn(&[EvalArg]) -> Result<RVal, R2Err>` — no Engine dependency. Args
//! coerce via `RVal::as_reals()` / `scalar_f64()` from r2-types.
//!
//! Honesty notes:
//!   - `bi_eigen` dispatches on symmetry: symmetric → `dsyev_full`
//!     (tridiag + Wilkinson-shift QR), non-symmetric → `dgeev`
//!     (Hessenberg + Francis double-shift QR). Complex eigenvalues are
//!     surfaced honestly (`$imaginary` + a warning); complex eigenvectors
//!     await a complex type, so `$vectors` is `NULL` in that case rather
//!     than faked.
//!   - `bi_svd` returns `$d`, `$u`, `$v` (R's order), or only `$d` for
//!     `nu = 0, nv = 0`; small singular values accurate to ~ε·σ_max and U
//!     orthonormal even for rank-deficient input (see `bi_svd`).

use r2_kernel::smath;
use r2_linalg::{dgesvd_full, dpotrf, dsyev_full};
use r2_types::{cells_of, dim_labels, rval_length, take, with_shape, Attrs, ErrKind, EvalArg, Matrix, R2Err, RVal, Shape, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

const MAX_ALLOC_BYTES: usize = 500_000_000;

#[inline]
fn check_alloc(elements: usize, elem_size: usize) -> Result<(), R2Err> {
    let bytes = elements.saturating_mul(elem_size);
    if bytes > MAX_ALLOC_BYTES {
        return Err(R2Err {
            msg: format!(
                "allocation of {} bytes exceeds limit (max {} MB). Use chunked processing for large data.",
                bytes,
                MAX_ALLOC_BYTES / 1_000_000
            ),
            kind: ErrKind::Runtime,
        });
    }
    Ok(())
}

#[inline]
fn gv(args: &[EvalArg], i: usize) -> RVal {
    args.get(i).map(|a| a.value.clone()).unwrap_or(RVal::Null)
}

#[inline]
fn gn(args: &[EvalArg], name: &str) -> Option<RVal> {
    args.iter()
        .find(|a| a.name.as_ref().map(|n| n.as_ref()) == Some(name))
        .map(|a| a.value.clone())
}

#[inline]
fn rnums(v: &[f64]) -> RVal {
    RVal::Numeric(v.iter().map(|x| Some(*x)).collect(), Attrs::default())
}

// ─────────────────────────────────────────────────────────────────────
// matrix(), tensor(), t(), crossprod()
// ─────────────────────────────────────────────────────────────────────

/// `matrix(data = NA, nrow, ncol, byrow = FALSE, dimnames = NULL)`. Numbers
/// make a `Matrix`; logical and text data keep their type.
pub fn bi_matrix(a: &[EvalArg]) -> Result<RVal, R2Err> {
    const FORMALS: [&str; 5] = ["data", "nrow", "ncol", "byrow", "dimnames"];
    let mut given: [Option<&RVal>; 5] = [None; 5];
    for arg in a {
        if let Some(n) = arg.name.as_deref() {
            let k = FORMALS.iter().position(|f| *f == n).or_else(|| FORMALS.iter().position(|f| f.starts_with(n)));
            if let Some(k) = k { given[k] = Some(&arg.value); }
        }
    }
    for arg in a.iter().filter(|x| x.name.is_none()) {
        if let Some(slot) = given.iter_mut().find(|s| s.is_none()) { *slot = Some(&arg.value); }
    }
    let na = RVal::Logical(vec![None].into(), Attrs::default());
    let data = given[0].unwrap_or(&na);
    let n = rval_length(data);
    let size = |k: usize| given[k].and_then(|v| v.scalar_f64().ok().flatten()).map(|x| x.max(0.0) as usize);
    let (nr, nc) = match (size(1), size(2)) {
        (Some(r), Some(c)) => (r, c),
        (Some(r), None) => (r, n.div_ceil(r.max(1))),
        (None, Some(c)) => (n.div_ceil(c.max(1)), c),
        (None, None) => (n, 1),
    };
    let byrow = given[3].and_then(|v| v.as_logicals().ok()).and_then(|v| v.first().copied().flatten()).unwrap_or(false);
    let total = nr.saturating_mul(nc);
    check_alloc(total, 8)?;
    if n > 1 && total > 0 && total % n != 0 {
        let uneven = |d: usize| (n > d && n % d != 0) || (n < d && d % n != 0);
        r2_types::na::warn(if uneven(nr) { format!("data length [{n}] is not a sub-multiple or multiple of the number of rows [{nr}]") }
            else if uneven(nc) { format!("data length [{n}] is not a sub-multiple or multiple of the number of columns [{nc}]") }
            else { format!("data length differs from size of matrix: [{n} != {nr} x {nc}]") });
    }
    let mut shape = Shape { nrow: nr, ncol: nc, rows: None, cols: None };
    if let Some(RVal::List(dn, _)) = given[4] {
        if let Some((_, v)) = dn.first() { shape.rows = dim_labels(v, nr, 1)?; }
        if let Some((_, v)) = dn.get(1) { shape.cols = dim_labels(v, nc, 2)?; }
    }
    // the element of `data` each cell takes, column by column
    let from = |k: usize| if byrow { (k % nr) * nc + k / nr } else { k };
    if matches!(data, RVal::Logical(..) | RVal::Character(..) | RVal::Factor(_)) {
        let cells = cells_of(data);
        let filled = if n > 0 { take(&cells, &(0..total).map(|k| from(k) % n).collect::<Vec<_>>()) }
            else if matches!(cells, RVal::Logical(..)) { RVal::Logical(vec![None; total].into(), Attrs::default()) }
            else { RVal::Character(vec![None; total].into(), Attrs::default()) };
        return with_shape(&filled, shape);
    }
    // NA becomes the matrix NA cell
    let column;
    let owned: Vec<f64>;
    let v: &[f64] = match data {
        RVal::Matrix(m) => &m.data,
        RVal::Numeric(x, _) if x.columnar().is_dense() => { column = x.columnar(); column.values() }
        _ => { owned = data.as_reals()?.iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect(); &owned }
    };
    let cells: Vec<f64> = if n == 0 { vec![r2_types::na::NA_CELL; total] }
        else if n == total && !byrow { v.to_vec() }
        else if n == total { (0..nc).flat_map(|j| (0..nr).map(move |i| v[i * nc + j])).collect() }
        else { (0..total).map(|k| v[from(k) % n]).collect() };
    Ok(RVal::Matrix(shape.matrix(cells)))
}

/// `tensor(data, shape=)` — n-dimensional tensor constructor.
pub fn bi_tensor(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let data: Vec<f64> = gv(a, 0).as_reals()?.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
    let shape: Vec<usize> = if let Some(s) = gn(a, "shape") {
        s.as_reals()?.into_iter().filter_map(|x| x.map(|n| n as usize)).collect()
    } else {
        vec![data.len()]
    };
    Ok(RVal::Tensor(Tensor::new(data, shape)))
}

/// `t(M)` — matrix transpose.
pub fn bi_transpose(a: &[EvalArg]) -> Result<RVal, R2Err> {
    match &gv(a, 0) {
        RVal::Matrix(m) => Ok(RVal::Matrix(m.transpose())),
        _ => Err(R2Err { msg: "t() needs matrix".into(), kind: ErrKind::Runtime }),
    }
}

/// A matrix as it is, a vector as one column (a missing value as NaN).
fn column_matrix(v: &RVal) -> Result<Matrix, R2Err> {
    if let RVal::Matrix(m) = v { return Ok(m.clone()); }
    let data: Vec<f64> = v.as_reals()?.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
    let n = data.len();
    Ok(Matrix::new(data, n, 1))
}

/// The decompositions need finite input: LAPACK's iterations do not end on NaN.
fn all_finite(m: &Matrix) -> Result<(), R2Err> {
    if m.data.iter().all(|x| x.is_finite()) { return Ok(()); }
    Err(R2Err { msg: "infinite or missing values in 'x'".into(), kind: ErrKind::Runtime })
}

/// `crossprod(M)` — Mᵀ · M.
pub fn bi_crossprod(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let x = column_matrix(&gv(a, 0))?;
    match gn(a, "y").or_else(|| a.iter().filter(|e| e.name.is_none()).nth(1).map(|e| e.value.clone())) {
        None | Some(RVal::Null) => Ok(RVal::Matrix(x.crossprod())),
        Some(y) => x.transpose().matmul(&column_matrix(&y)?).map(RVal::Matrix).map_err(|msg| R2Err { msg, kind: ErrKind::Runtime }),
    }
}

// ─────────────────────────────────────────────────────────────────────
// svd(), eigen()
// ─────────────────────────────────────────────────────────────────────

/// `svd(M)` — thin singular value decomposition: M = U · diag(d) · Vᵀ.
///
/// Returns a list with three fields:
///   - `$d`: n singular values in descending order
///   - `$u`: m×n column-major matrix with orthonormal columns
///   - `$v`: n×n column-major matrix with orthonormal columns (V itself,
///     matching R's convention; Vᵀ is what one multiplies on the right
///     during reconstruction).
///
/// Implementation: Householder bidiagonalization (Golub-Kahan) with the
/// orthogonal factors recovered via reverse application of the stored
/// reflectors onto thin identities (`dorgbr`-style). The singular VALUES
/// come from the Golub–Kahan tridiagonal (eigenvalues ±σ, no squaring:
/// small σ accurate to ~ε·σ_max, like LAPACK); the vectors from the
/// tridiagonal eigenproblem of Bᵀ·B, with the columns of U for small σ
/// re-orthonormalised (see `decomp::svd_impl`).
pub fn bi_svd(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let mat = match &gv(a, 0) {
        RVal::Matrix(m) => m.clone(),
        _ => return Err(R2Err { msg: "svd() needs a matrix".into(), kind: ErrKind::Runtime }),
    };
    all_finite(&mat)?;
    let (m, n) = (mat.nrow, mat.ncol);
    let fail = |e: r2_linalg::LinalgError| R2Err { msg: format!("svd failed: {}", e), kind: ErrKind::Runtime };
    // svd(x, nu = 0, nv = 0): R returns only $d — and the values-only
    // routine skips building U and V (about half the time at n = 1000).
    let count = |k: &str| gn(a, k).and_then(|v| v.scalar_f64().ok().flatten());
    let (want_u, want_v) = (count("nu") != Some(0.0), count("nv") != Some(0.0));
    if !want_u && !want_v {
        let sigma = r2_linalg::dgesvd(m, n, &mat.data).map_err(fail)?;
        return Ok(RVal::list(vec![(Some(Arc::from("d")), rnums(&sigma))]));
    }
    let (sigma, u_data, vt_data) = dgesvd_full(m, n, &mat.data).map_err(fail)?;

    // R returns V (not Vᵀ) in the $v field. Transpose Vᵀ → V.
    let mut v_data = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            v_data[j * n + i] = vt_data[i * n + j];
        }
    }

    // In R's order, d then u then v (a HashMap here gave a random order).
    let mut fields = vec![(Some(Arc::from("d")), rnums(&sigma))];
    if want_u { fields.push((Some(Arc::from("u")), RVal::Matrix(Matrix::new(u_data, m, n)))); }
    if want_v { fields.push((Some(Arc::from("v")), RVal::Matrix(Matrix::new(v_data, n, n)))); }
    Ok(RVal::list(fields))
}

/// `chol(x)` — R's upper-triangular Cholesky factor R, `t(R) %*% R == x`,
/// zeros below the diagonal. The blocked `dpotrf` gives the lower factor
/// L = Rᵀ; this returns its transpose.
pub fn bi_chol(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let mat = match &gv(a, 0) {
        RVal::Matrix(m) if m.nrow == m.ncol => m.clone(),
        RVal::Matrix(_) => return Err(R2Err { msg: "chol: 'a' must be a square matrix".into(), kind: ErrKind::Runtime }),
        _ => return Err(R2Err { msg: "chol: 'x' must be a numeric matrix".into(), kind: ErrKind::Runtime }),
    };
    let n = mat.nrow;
    // R reads the upper triangle alone; dpotrf the lower, so transpose
    let mut l = vec![0.0; n * n];
    for j in 0..n { for i in 0..n { l[j * n + i] = mat.data[i * n + j]; } }
    dpotrf(n, &mut l).map_err(|e| R2Err { msg: format!("chol: {} (the matrix is not positive definite)", e), kind: ErrKind::Runtime })?;
    let mut r = vec![0.0; n * n];
    for j in 0..n { for i in 0..=j { r[j * n + i] = l[i * n + j]; } }
    Ok(RVal::Matrix(Matrix::new(r, n, n)))
}

/// `eigen(A)` — eigendecomposition, dispatching on symmetry.
///
/// **Symmetric** `A` (within tolerance): Householder tridiagonalization →
/// implicit symmetric QR with Wilkinson shift (`dsyev_full`) → real `$values`
/// (descending) + `$vectors` (column i is the eigenvector of `values[i]`).
///
/// **Non-symmetric** `A`: the general real eigenvalue path (`dgeev` — Hessenberg
/// reduction + Francis double-shift QR). Eigenvalues are returned sorted by
/// decreasing modulus. A real matrix can have complex-conjugate eigenvalue
/// pairs; R2 has no complex type yet, so:
///   - all-real spectrum → `$values` + `$vectors` (inverse iteration), like R;
///   - any complex eigenvalue → `$values` holds the real parts, `$imaginary`
///     the imaginary parts, and `$vectors` is `NULL` (complex eigenvectors need
///     the complex type). A one-line warning is emitted rather than silently
///     dropping the imaginary parts (which the old symmetric-only path did).
pub fn bi_eigen(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let mat = match &gv(a, 0) {
        RVal::Matrix(m) => m.clone(),
        _ => return Err(R2Err { msg: "eigen() needs a square matrix".into(), kind: ErrKind::Runtime }),
    };
    if mat.nrow != mat.ncol {
        return Err(R2Err { msg: "eigen() needs a square matrix".into(), kind: ErrKind::Runtime });
    }
    all_finite(&mat)?;
    let n = mat.nrow;

    // Symmetry test: max|a_ij - a_ji| relative to the matrix scale.
    let scale = mat.data.iter().fold(0.0f64, |m, &x| m.max(x.abs())).max(1.0);
    let mut symmetric = true;
    'sym: for j in 0..n {
        for i in (j + 1)..n {
            if (mat.data[j * n + i] - mat.data[i * n + j]).abs() > 1e-10 * scale { symmetric = false; break 'sym; }
        }
    }

    let mut fields: HashMap<Arc<str>, RVal> = HashMap::new();
    if symmetric {
        let (eigenvalues, vectors) = dsyev_full(n, &mat.data)
            .map_err(|e| R2Err { msg: format!("eigen failed: {}", e), kind: ErrKind::Runtime })?;
        fields.insert(Arc::from("values"), rnums(&eigenvalues));
        fields.insert(Arc::from("vectors"), RVal::Matrix(Matrix::new(vectors, n, n)));
        return Ok(RVal::list(fields.into_iter().map(|(k, v)| (Some(k), v)).collect()));
    }

    // Non-symmetric → general real eigenvalues.
    let (re, im) = r2_linalg::dgeev_values(n, &mat.data)
        .map_err(|e| R2Err { msg: format!("eigen failed: {}", e), kind: ErrKind::Runtime })?;

    // Sort eigenvalue pairs by decreasing modulus (then decreasing real part).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        let mi = smath::hypot(re[i], im[i]); let mj = smath::hypot(re[j], im[j]);
        mj.partial_cmp(&mi).unwrap().then(re[j].partial_cmp(&re[i]).unwrap())
    });
    let re: Vec<f64> = order.iter().map(|&i| re[i]).collect();
    let im: Vec<f64> = order.iter().map(|&i| im[i]).collect();

    let has_complex = im.iter().any(|&x| x.abs() > 1e-9 * scale);
    fields.insert(Arc::from("values"), rnums(&re));
    if has_complex {
        r2_types::out::rerr(
            "Warning: eigen(): matrix has complex eigenvalues; $values holds the real parts, \
             imaginary parts are in $imaginary, and $vectors is NULL (complex type pending).\n",
        );
        fields.insert(Arc::from("imaginary"), rnums(&im));
        fields.insert(Arc::from("vectors"), RVal::Null);
    } else {
        // All-real spectrum: eigenvectors via inverse iteration, one column each.
        let mut vecs = vec![0.0f64; n * n];
        let mut ok = true;
        for (c, &lambda) in re.iter().enumerate() {
            match r2_linalg::dgeev_real_vector(n, &mat.data, lambda) {
                Some(v) => for r in 0..n { vecs[c * n + r] = v[r]; },
                None => { ok = false; break; }
            }
        }
        if ok {
            fields.insert(Arc::from("vectors"), RVal::Matrix(Matrix::new(vecs, n, n)));
        } else {
            r2_types::out::rerr(
                "Warning: eigen(): eigenvectors for this non-symmetric matrix could not be \
                 computed by inverse iteration (defective/degenerate); $vectors is NULL.\n",
            );
            fields.insert(Arc::from("vectors"), RVal::Null);
        }
    }
    Ok(RVal::list(fields.into_iter().map(|(k, v)| (Some(k), v)).collect()))
}

// ─────────────────────────────────────────────────────────────────────
// Builtins registry (Phase R.4).
// ─────────────────────────────────────────────────────────────────────

/// Returns this crate's exported builtins as `(name, fn-pointer)` pairs.
pub fn register_builtins() -> Vec<(&'static str, fn(&[EvalArg]) -> Result<RVal, R2Err>)> {
    vec![
        ("matrix",    bi_matrix),
        ("tensor",    bi_tensor),
        ("t",         bi_transpose),
        ("crossprod", bi_crossprod),
        ("svd",       bi_svd),
        ("eigen",     bi_eigen),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nums(v: &[f64]) -> RVal {
        RVal::Numeric(v.iter().map(|x| Some(*x)).collect(), Attrs::default())
    }
    fn evarg(v: RVal) -> EvalArg { EvalArg { name: None, value: v } }
    fn evarg_named(name: &str, v: RVal) -> EvalArg {
        EvalArg { name: Some(Arc::from(name)), value: v }
    }

    #[test]
    fn matrix_fills_correct_shape() {
        let a = vec![
            evarg(nums(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            evarg_named("nrow", nums(&[2.0])),
            evarg_named("ncol", nums(&[3.0])),
        ];
        let r = bi_matrix(&a).unwrap();
        match r {
            RVal::Matrix(m) => { assert_eq!(m.nrow, 2); assert_eq!(m.ncol, 3); }
            _ => panic!("matrix() must return Matrix"),
        }
    }

    #[test]
    fn transpose_swaps_dims() {
        let m = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
        let r = bi_transpose(&[evarg(RVal::Matrix(m))]).unwrap();
        match r {
            RVal::Matrix(t) => { assert_eq!(t.nrow, 3); assert_eq!(t.ncol, 2); }
            _ => panic!("t() must return Matrix"),
        }
    }

    #[test]
    fn eigen_diagonal_returns_diag() {
        // 2x2 diag(3, 7) → eigenvalues are 3 and 7.
        let m = Matrix::new(vec![3.0, 0.0, 0.0, 7.0], 2, 2);
        let r = bi_eigen(&[evarg(RVal::Matrix(m))]).unwrap();
        match r {
            RVal::List(items, _) => {
                let (_, vals) = items.iter().find(|(k, _)| k.as_deref().map(|s| s.as_ref()) == Some("values")).unwrap();
                let v = vals.as_reals().unwrap();
                let mut sorted: Vec<f64> = v.iter().filter_map(|x| *x).collect();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                assert!((sorted[0] - 3.0).abs() < 1e-10);
                assert!((sorted[1] - 7.0).abs() < 1e-10);
            }
            _ => panic!("eigen() must return List"),
        }
    }

    #[test]
    fn svd_returns_d_u_v() {
        // 3x2 with known SVs (= 4, 3 since the columns are scaled basis vectors):
        // rows = [3,0; 0,4; 0,0]; column-major data.
        let data = vec![3.0, 0.0, 0.0,  0.0, 4.0, 0.0];
        let m_in = Matrix::new(data.clone(), 3, 2);
        let r = bi_svd(&[evarg(RVal::Matrix(m_in))]).unwrap();
        match r {
            RVal::List(items, _) => {
                let by_name: HashMap<&str, &RVal> = items.iter()
                    .filter_map(|(k, v)| k.as_deref().map(|s| (s.as_ref(), v)))
                    .collect();
                assert!(by_name.contains_key("d"));
                assert!(by_name.contains_key("u"));
                assert!(by_name.contains_key("v"));
                // Singular values descending: [4, 3].
                let d = match by_name["d"] { RVal::Numeric(d, _) => d, _ => panic!("$d not Numeric") };
                assert!((d[0].unwrap() - 4.0).abs() < 1e-10);
                assert!((d[1].unwrap() - 3.0).abs() < 1e-10);
                // U is 3×2, V is 2×2.
                let u = match by_name["u"] { RVal::Matrix(u) => u, _ => panic!("$u not Matrix") };
                let v = match by_name["v"] { RVal::Matrix(v) => v, _ => panic!("$v not Matrix") };
                assert_eq!((u.nrow, u.ncol), (3, 2));
                assert_eq!((v.nrow, v.ncol), (2, 2));
                // Reconstruct A = U · diag(d) · Vᵀ and compare.
                for j in 0..2 {
                    for i in 0..3 {
                        let mut s = 0.0;
                        for k in 0..2 {
                            // Vᵀ[k, j] = v.data[k * 2 + j]  (V is col-major n×n, so
                            //   V[j, k] = v.data[k * 2 + j]; Vᵀ[k, j] = V[j, k])
                            s += u.data[k * 3 + i] * d[k].unwrap() * v.data[k * 2 + j];
                        }
                        let orig = data[j * 3 + i];
                        assert!((orig - s).abs() < 1e-9, "rec[{},{}]: {} vs {}", i, j, orig, s);
                    }
                }
            }
            _ => panic!("svd() must return List"),
        }
    }

    #[test]
    fn crossprod_yields_square() {
        let m = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
        let r = bi_crossprod(&[evarg(RVal::Matrix(m))]).unwrap();
        match r {
            RVal::Matrix(c) => { assert_eq!(c.nrow, 3); assert_eq!(c.ncol, 3); }
            _ => panic!("crossprod() must return Matrix"),
        }
    }
}
