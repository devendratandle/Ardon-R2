//! `Matrix` — 2D numeric array with linear-algebra operations.

use std::sync::Arc;

// ═══════════════════════════════════════════════════════════════════════
// MATRIX — 2D numeric array with linear algebra operations
//
// This is the base type that ML libraries build on.
// Stored column-major (like R/Fortran) for BLAS compatibility.
// ═══════════════════════════════════════════════════════════════════════

/// A matrix's cells, shared copy-on-write as R shares them: a variable read
/// or a function argument clones the handle, not the cells; the first
/// write while another holder exists copies (Arc::make_mut). Reads deref
/// to the Vec, so `m.data[i]`, `&m.data[a..b]`, `m.data.iter()` are as before.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cells(Arc<Vec<f64>>);

impl Cells {
    /// The cells as an owned Vec (no copy when this is the only holder).
    pub fn into_vec(self) -> Vec<f64> { Arc::try_unwrap(self.0).unwrap_or_else(|a| (*a).clone()) }
}

impl std::ops::Deref for Cells {
    type Target = Vec<f64>;
    fn deref(&self) -> &Vec<f64> { &self.0 }
}

impl std::ops::DerefMut for Cells {
    fn deref_mut(&mut self) -> &mut Vec<f64> { Arc::make_mut(&mut self.0) }
}

impl FromIterator<f64> for Cells {
    fn from_iter<I: IntoIterator<Item = f64>>(it: I) -> Cells { Cells(Arc::new(it.into_iter().collect())) }
}

impl From<Vec<f64>> for Cells {
    fn from(v: Vec<f64>) -> Cells { Cells(Arc::new(v)) }
}

impl<'a> IntoIterator for &'a Cells {
    type Item = &'a f64;
    type IntoIter = std::slice::Iter<'a, f64>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter() }
}

#[derive(Debug, Clone)]
pub struct Matrix {
    pub data: Cells,        // column-major storage, no NA (use NaN for missing)
    pub nrow: usize,
    pub ncol: usize,
    pub col_names: Option<Vec<Arc<str>>>,
    pub row_names: Option<Vec<Arc<str>>>,
}

impl Matrix {
    pub fn new(data: Vec<f64>, nrow: usize, ncol: usize) -> Self {
        assert_eq!(data.len(), nrow * ncol, "data length must equal nrow * ncol");
        Matrix { data: data.into(), nrow, ncol, col_names: None, row_names: None }
    }

    pub fn zeros(nrow: usize, ncol: usize) -> Self {
        Matrix::new(vec![0.0; nrow * ncol], nrow, ncol)
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n { m.set(i, i, 1.0); }
        m
    }

    /// Get element at (row, col) — 0-based internal
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.data[col * self.nrow + row]
    }

    /// Set element at (row, col)
    pub fn set(&mut self, row: usize, col: usize, val: f64) {
        self.data[col * self.nrow + row] = val;
    }

    /// Get a column as a slice
    pub fn col_slice(&self, col: usize) -> &[f64] {
        let start = col * self.nrow;
        &self.data[start..start + self.nrow]
    }

    /// Transpose — uses r2-linalg kernel
    pub fn transpose(&self) -> Matrix {
        let mut result = vec![0.0; self.nrow * self.ncol];
        r2_linalg::dtranspose(self.nrow, self.ncol, &self.data, &mut result).unwrap();
        let mut t = Matrix::new(result, self.ncol, self.nrow);
        t.row_names = self.col_names.clone();
        t.col_names = self.row_names.clone();
        t
    }

    /// Matrix multiply: self (m x k) * other (k x n) -> (m x n)
    /// Uses r2-linalg dgemm kernel (cache-blocked, SIMD-friendly)
    pub fn matmul(&self, other: &Matrix) -> Result<Matrix, String> {
        if self.ncol != other.nrow {
            return Err(format!("incompatible dimensions: {}x{} * {}x{}", self.nrow, self.ncol, other.nrow, other.ncol));
        }
        let mut c = vec![0.0; self.nrow * other.ncol];
        // AVX2/AVX-512 selected at runtime inside dgemm; one binary.
        r2_linalg::dgemm(self.nrow, other.ncol, self.ncol, 1.0, &self.data, &other.data, 0.0, &mut c)
            .map_err(|e| e.to_string())?;
        Ok(Matrix::new(c, self.nrow, other.ncol))
    }

    /// Element-wise operation
    pub fn map(&self, f: impl Fn(f64) -> f64) -> Matrix {
        Matrix::new(self.data.iter().map(|x| f(*x)).collect(), self.nrow, self.ncol)
    }

    /// Element-wise binary operation
    pub fn zip_with(&self, other: &Matrix, f: impl Fn(f64, f64) -> f64) -> Result<Matrix, String> {
        if self.nrow != other.nrow || self.ncol != other.ncol {
            return Err("matrix dimensions must match".into());
        }
        Ok(Matrix::new(
            self.data.iter().zip(other.data.iter()).map(|(a, b)| f(*a, *b)).collect(),
            self.nrow, self.ncol,
        ))
    }

    /// Scalar multiplication — uses r2-linalg dscal kernel
    pub fn scale(&self, s: f64) -> Matrix {
        let mut data = self.data.to_vec();
        r2_linalg::dscal(s, &mut data);
        Matrix::new(data, self.nrow, self.ncol)
    }

    /// Add matrices
    pub fn add(&self, other: &Matrix) -> Result<Matrix, String> {
        self.zip_with(other, |a, b| a + b)
    }

    /// Subtract matrices
    pub fn sub(&self, other: &Matrix) -> Result<Matrix, String> {
        self.zip_with(other, |a, b| a - b)
    }

    /// Column means
    pub fn col_means(&self) -> Vec<f64> {
        (0..self.ncol).map(|c| {
            self.col_slice(c).iter().sum::<f64>() / self.nrow as f64
        }).collect()
    }

    /// Centre and scale every column, as R's `scale(x, center, scale)`: the column
    /// mean is subtracted when `center`; with `scale` each column is divided by its
    /// standard deviation (n − 1), or when not centred by its root mean square
    /// √(Σx²/(n − 1)). `floor` replaces a zero divisor, the caller's choice. Returns
    /// the matrix, the centres (zeros when not centred) and the divisors (ones when
    /// not scaled). `scale()` and `prcomp()` both stand on this.
    pub fn center_scale(&self, center: bool, scale: bool, floor: impl Fn(f64) -> f64) -> (Matrix, Vec<f64>, Vec<f64>) {
        let (m, n) = (self.nrow, self.ncol);
        // R's scale.default: the centre is colMeans(x, na.rm = TRUE) and the
        // divisor the root mean square of the present values (NA and NaN,
        // stored as NaN here, are left out of both and stay NaN).
        let present = |col: &[f64]| col.iter().copied().filter(|v| !v.is_nan()).collect::<Vec<f64>>();
        let centers: Vec<f64> = if center {
            r2_arrow::rsum::col_sums(&self.data, m, n, true, true).into_iter().map(|c| c.unwrap_or(crate::na::NA_CELL)).collect()
        } else { vec![0.0; n] };
        let mut x = self.data.to_vec();
        let mut divisors = vec![1.0; n];
        for c in 0..n {
            let col = &mut x[c * m..(c + 1) * m];
            if center { for v in col.iter_mut() { *v -= centers[c]; } }
            if scale {
                let p = present(col);
                let ss = r2_arrow::rsum::cross(&p, &p, 0.0, 0.0);
                divisors[c] = floor(ss.div((p.len().max(2) - 1) as f64).sqrt());
                for v in col.iter_mut() { *v /= divisors[c]; }
            }
        }
        let mut out = Matrix::new(x, m, n);
        out.col_names = self.col_names.clone();
        out.row_names = self.row_names.clone();
        (out, centers, divisors)
    }

    /// Column sums
    pub fn col_sums(&self) -> Vec<f64> {
        (0..self.ncol).map(|c| self.col_slice(c).iter().sum()).collect()
    }

    /// Row sums
    pub fn row_sums(&self) -> Vec<f64> {
        (0..self.nrow).map(|r| {
            (0..self.ncol).map(|c| self.get(r, c)).sum()
        }).collect()
    }

    /// Dot product of two column vectors — uses r2-linalg ddot kernel
    pub fn dot(a: &[f64], b: &[f64]) -> f64 {
        r2_linalg::ddot(a, b)
    }

    /// Frobenius norm — uses r2-linalg dnrm2 kernel
    pub fn norm(&self) -> f64 {
        r2_linalg::dnrm2(&self.data)
    }

    /// Convert to vector of rows (for iteration)
    pub fn rows(&self) -> Vec<Vec<f64>> {
        (0..self.nrow).map(|r| {
            (0..self.ncol).map(|c| self.get(r, c)).collect()
        }).collect()
    }

    /// Solve Ax = b using r2-linalg dgesv (LU with partial pivoting)
    /// MUCH faster and more stable than the old Gaussian elimination
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        if self.nrow != self.ncol { return Err("matrix must be square".into()); }
        if self.nrow != b.len() { return Err("dimensions don't match".into()); }
        let mut a = self.data.clone();
        let mut x = b.to_vec();
        r2_linalg::dgesv(self.nrow, &mut a, &mut x).map_err(|e| e.to_string())?;
        Ok(x)
    }

    /// Compute X^T * X — uses r2-linalg dcrossprod (avoids explicit transpose)
    pub fn crossprod(&self) -> Matrix {
        let mut c = vec![0.0; self.ncol * self.ncol];
        r2_linalg::dcrossprod(self.nrow, self.ncol, &self.data, &mut c).unwrap();
        Matrix::new(c, self.ncol, self.ncol)
    }

    /// Compute X^T * y where y is a vector — uses r2-linalg dgemv_t
    pub fn crossprod_vec(&self, y: &[f64]) -> Vec<f64> {
        let mut result = vec![0.0; self.ncol];
        r2_linalg::dgemv_t(self.nrow, self.ncol, 1.0, &self.data, y, 0.0, &mut result).unwrap();
        result
    }
}

