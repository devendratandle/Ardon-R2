//! Distances between the rows of a matrix, by R's six measures. A pair of
//! values with one missing is left out, and a sum is scaled up to the number
//! of columns, as R's `dist` does.

use r2_oracle::{Op, Shape};
use r2_types::{na, Matrix};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Metric { Euclidean, Maximum, Manhattan, Canberra, Binary, Minkowski(f64) }

pub const METRICS: [&str; 6] = ["euclidean", "maximum", "manhattan", "canberra", "binary", "minkowski"];

impl Metric {
    pub fn named(name: &str, p: f64) -> Metric {
        match name {
            "maximum" => Metric::Maximum, "manhattan" => Metric::Manhattan, "canberra" => Metric::Canberra,
            "binary" => Metric::Binary, "minkowski" => Metric::Minkowski(p), _ => Metric::Euclidean,
        }
    }

    /// The distance between two rows with no value missing.
    #[inline]
    fn full(self, x: &[f64], y: &[f64]) -> f64 {
        match self {
            Metric::Euclidean => squared(x, y).sqrt(),
            Metric::Manhattan => x.iter().zip(y).map(|(a, b)| (a - b).abs()).sum(),
            Metric::Maximum => x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max),
            _ => self.careful(x, y),
        }
    }

    /// The distance with missing values, and terms that do not count.
    fn careful(self, x: &[f64], y: &[f64]) -> f64 {
        let (mut sum, mut count, mut apart) = (0.0f64, 0usize, 0usize);
        for (&a, &b) in x.iter().zip(y).filter(|(a, b)| !a.is_nan() && !b.is_nan()) {
            let d = (a - b).abs();
            let term = match self {
                Metric::Euclidean => d * d,
                Metric::Manhattan | Metric::Maximum => d,
                Metric::Minkowski(p) => r2_kernel::smath::pow(d, p),
                Metric::Canberra => {
                    let size = a.abs() + b.abs();
                    if size <= f64::MIN_POSITIVE && d <= f64::MIN_POSITIVE { continue; }
                    if d == f64::INFINITY && size == d { 1.0 } else { d / size }
                }
                // values only count as zero or not
                Metric::Binary => { apart += usize::from(a != 0.0 || b != 0.0); f64::from(a == 0.0 && b != 0.0 || a != 0.0 && b == 0.0) }
            };
            if term.is_nan() { continue; }
            sum = if self == Metric::Maximum { sum.max(term) } else { sum + term };
            count += 1;
        }
        if count == 0 { return na::NA_CELL; }
        if matches!(self, Metric::Maximum) { return sum; }
        if matches!(self, Metric::Binary) { return if apart == 0 { 0.0 } else { sum / apart as f64 }; }
        if count != x.len() { sum /= count as f64 / x.len() as f64; }
        match self { Metric::Euclidean => sum.sqrt(), Metric::Minkowski(p) => r2_kernel::smath::pow(sum, 1.0 / p), _ => sum }
    }
}

/// The squared distance, in four sums the compiler can keep in one register.
#[inline]
fn squared(x: &[f64], y: &[f64]) -> f64 {
    let (a, b) = (x.chunks_exact(4), y.chunks_exact(4));
    let rest: f64 = a.remainder().iter().zip(b.remainder()).map(|(p, q)| (p - q) * (p - q)).sum();
    let mut s = [0.0; 4];
    for (p, q) in a.zip(b) { for l in 0..4 { let d = p[l] - q[l]; s[l] += d * d; } }
    s[0] + s[1] + s[2] + s[3] + rest
}

/// The lower triangle of the distances between rows, by columns: row 2 to 1,
/// 3 to 1, ..., 3 to 2, ...
pub fn distances(m: &Matrix, metric: Metric) -> Vec<f64> {
    let (n, p) = (m.nrow, m.ncol);
    // a row's values side by side
    let mut rows = vec![0.0; n * p];
    for j in 0..p { for i in 0..n { rows[i * p + j] = m.data[j * n + i]; } }
    let whole = !rows.iter().any(|v| !v.is_finite());
    let row = |i: usize| &rows[i * p..(i + 1) * p];
    let one = |i: usize| (i + 1..n).map(|j| if whole { metric.full(row(i), row(j)) } else { metric.careful(row(i), row(j)) }).collect::<Vec<f64>>();
    r2_kernel::par_for_shaped(Op::PerPointDistance, Shape::nmk(n, n / 2, p), n, one).concat()
}
