//! Shared centred-moment primitives — THE single implementation of the
//! `Σ(x-mx)(y-my)` family used by var / sd / cov / cor / cor matrix /
//! cor.test / total SS. One implementation, one set of numerics.
//!
//! The arithmetic is R's cov.c on the L1 accumulation block
//! (`r2_arrow::rsum`): means by R's two-pass MEAN, each product
//! (x - mx)(y - my) rounded to double, the sums held in extended precision
//! and divided by n - 1 before rounding, and cor = cov / (sd_x sd_y)
//! clamped to [-1, 1]. So cov, cor and var are R's to the last bit.

use r2_arrow::rsum::{self, Acc};
use r2_types::Real;

pub use r2_arrow::rsum::{mean, var};

/// Two-pass centred moments of one DENSE slice: `(n, mean, sxx)` with
/// `sxx = Σ(x-mean)²` (the core of sd / total SS / R²).
pub fn centred1_dense(x: &[f64]) -> (usize, f64, f64) {
    let m = rsum::mean(x);
    (x.len(), m, rsum::cross(x, x, m, m).value())
}

/// The centred cross-moments of two equal-length dense slices, kept in
/// extended precision until a statistic is asked for.
pub struct Centred {
    pub n: usize,
    pub mx: f64,
    pub my: f64,
    sxx: Acc,
    syy: Acc,
    sxy: Acc,
}

impl Centred {
    fn n1(&self) -> f64 { self.n as f64 - 1.0 }
    pub fn sxx(&self) -> f64 { self.sxx.value() }
    pub fn syy(&self) -> f64 { self.syy.value() }
    pub fn sxy(&self) -> f64 { self.sxy.value() }
    /// var(x), var(y), cov(x, y): R's `(double)(sum / n1)`.
    pub fn var_x(&self) -> f64 { self.sxx.div(self.n1()) }
    pub fn var_y(&self) -> f64 { self.syy.div(self.n1()) }
    pub fn cov(&self) -> f64 { self.sxy.div(self.n1()) }
    /// `cor()` as R reports it: NA with a warning when an sd is zero.
    pub fn cor_reported(&self) -> f64 {
        if self.var_x() == 0.0 || self.var_y() == 0.0 { r2_types::na::warn("the standard deviation is zero"); }
        self.cor()
    }

    /// R's cor: cov / (sd_x sd_y), clamped; NaN when an sd is zero (R: NA
    /// with "the standard deviation is zero").
    pub fn cor(&self) -> f64 {
        let (sx, sy) = (self.var_x().sqrt(), self.var_y().sqrt());
        if sx == 0.0 || sy == 0.0 { return f64::NAN; }
        (self.cov() / (sx * sy)).clamp(-1.0, 1.0)
    }
}

/// Centred moments over a pair of DENSE slices. The lengths MUST agree
/// (callers raise R's "incompatible dimensions"; `cor(1:4, 1:3)` once
/// returned 1 here by truncating).
pub fn centred2_dense(x: &[f64], y: &[f64]) -> Centred {
    debug_assert_eq!(x.len(), y.len(), "centred2_dense: length mismatch");
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    let (mx, my) = (rsum::mean(x), rsum::mean(y));
    Centred { n, mx, my, sxx: rsum::cross(x, x, mx, mx), syy: rsum::cross(y, y, my, my), sxy: rsum::cross(x, y, mx, my) }
}

/// The chosen rows of a row-major matrix with `p` columns, as columns.
pub fn columns(data: &[f64], p: usize, rows: &[usize]) -> Vec<Vec<f64>> {
    (0..p).map(|j| rows.iter().map(|&i| data[i * p + j]).collect()).collect()
}

/// Column means, and the centred cross-product sum of every pair of columns
/// (p x p, column-major) as `finish` rounds it: `Acc::value` for sums of
/// squares and products, `|s| s.div(n - 1)` for the covariance matrix.
pub fn cross_matrix(cols: &[Vec<f64>], finish: impl Fn(&Acc) -> f64) -> (Vec<f64>, Vec<f64>) {
    let p = cols.len();
    let means: Vec<f64> = cols.iter().map(|c| mean(c)).collect();
    let mut s = vec![0.0; p * p];
    for a in 0..p {
        for b in a..p {
            let v = finish(&rsum::cross(&cols[a], &cols[b], means[a], means[b]));
            s[b * p + a] = v;
            s[a * p + b] = v;
        }
    }
    (means, s)
}

/// Complete-pair centred moments over NA-aware inputs (R's
/// `use = "complete.obs"`): a row is dropped when either side is NA.
/// None when fewer than 2 complete pairs.
pub fn centred2_pairwise(x: &[Real], y: &[Real]) -> Option<Centred> {
    debug_assert_eq!(x.len(), y.len(), "centred2_pairwise: length mismatch");
    let (xs, ys) = r2_types::na::complete_pairs(x, y);
    if xs.len() < 2 { return None; }
    Some(centred2_dense(&xs, &ys))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moments_match_hand_computation() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [2.0, 4.0, 6.0, 8.0];
        let c = centred2_dense(&x, &y);
        assert_eq!(c.n, 4);
        assert_eq!((c.mx, c.my), (2.5, 5.0));
        assert_eq!((c.sxx(), c.syy(), c.sxy()), (5.0, 20.0, 10.0));
        assert_eq!(c.cor(), 1.0);
        assert_eq!(c.cov(), 10.0 / 3.0);
    }
    #[test]
    fn pairwise_drops_na_rows() {
        let x = [Some(1.0), None, Some(3.0), Some(4.0)];
        let y = [Some(2.0), Some(9.0), None, Some(8.0)];
        assert_eq!(centred2_pairwise(&x, &y).unwrap().n, 2); // only rows 0 and 3
    }
}
