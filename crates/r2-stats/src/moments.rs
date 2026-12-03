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

/// Complete-pair centred moments over NA-aware inputs (R's
/// `use = "complete.obs"`): a row is dropped when either side is NA.
/// None when fewer than 2 complete pairs.
pub fn centred2_pairwise(x: &[Real], y: &[Real]) -> Option<Centred> {
    debug_assert_eq!(x.len(), y.len(), "centred2_pairwise: length mismatch");
    let (xs, ys): (Vec<f64>, Vec<f64>) = x.iter().zip(y.iter())
        .filter_map(|(a, b)| match (a, b) { (Some(a), Some(b)) => Some((*a, *b)), _ => None })
        .unzip();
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
