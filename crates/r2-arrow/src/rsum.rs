//! R's `sum` and `mean` of doubles (summary.c `rsum`, `do_summary`'s mean):
//! R accumulates in `long double` (64-bit mantissa on x86) and rounds once.
//! A plain double running sum differs from R in the last bit often enough
//! to change an optimiser's path (`optim`'s finite-difference gradient
//! divides those bits by 2e-3).
//!
//! Here the accumulator is double-double (~106 bits, Knuth's TwoSum), so the
//! result is the correctly rounded sum; R's 80-bit result is the same
//! double whenever its own accumulation was exact enough, which is nearly
//! always. Four independent accumulators keep the dependency chain short;
//! merging them is exact to ~106 bits, so the order does not show.
//!
//! Non-finite values keep R's IEEE answers through a plain sum carried
//! alongside (Inf, -Inf, NaN propagate as in R).

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

#[inline(always)]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

/// A double-double running sum with a plain sum beside it for Inf/NaN.
#[derive(Clone, Copy, Debug, Default)]
pub struct Acc {
    hi: f64,
    lo: f64,
    plain: f64,
}

impl Acc {
    #[inline(always)]
    /// Add one value.
    pub fn add(&mut self, x: f64) {
        self.plain += x;
        let (s, e) = two_sum(self.hi, x);
        let (h, l) = fast_two_sum(s, e + self.lo);
        self.hi = h;
        self.lo = l;
    }

    /// Fold another accumulator in (for chunks and threads).
    pub fn merge(&mut self, o: Acc) {
        self.plain += o.plain;
        let (s, e) = two_sum(self.hi, o.hi);
        let (h, l) = fast_two_sum(s, e + self.lo + o.lo);
        self.hi = h;
        self.lo = l;
    }

    /// The rounded sum; R's IEEE result when anything was non-finite.
    pub fn value(&self) -> f64 {
        if !self.plain.is_finite() || !self.hi.is_finite() { return self.plain; }
        self.hi + self.lo
    }
}

/// Accumulate a slice with four interleaved accumulators.
pub fn acc_slice(xs: &[f64]) -> Acc {
    let mut a = [Acc::default(); 4];
    let mut chunks = xs.chunks_exact(4);
    for c in &mut chunks {
        a[0].add(c[0]);
        a[1].add(c[1]);
        a[2].add(c[2]);
        a[3].add(c[3]);
    }
    for (k, &x) in chunks.remainder().iter().enumerate() { a[k].add(x); }
    let [mut r, b, c, d] = a;
    r.merge(b);
    r.merge(c);
    r.merge(d);
    r
}

/// R's `sum(x)` for doubles.
pub fn sum(xs: &[f64]) -> f64 { acc_slice(xs).value() }

/// R's `mean(x)`: s = sum/n, then s + sum(x - s)/n, both sums accurate
/// (each x - s is taken exactly as a TwoSum pair). NaN for n = 0.
pub fn mean(xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    if xs.is_empty() { return f64::NAN; }
    let s = sum(xs) / n;
    if !s.is_finite() { return s; }
    s + correction(xs, s).value() / n
}

/// R's correction pass, sum(x - s), for one slice (four lanes). Each x - s
/// is split exactly into d + e: d goes to the double-double lanes, the tiny
/// e's to a plain sum (their own rounding is far below the result's ulp).
/// Merge the results of several slices with [`Acc::merge`].
pub fn correction(xs: &[f64], s: f64) -> Acc {
    let mut a = [Acc::default(); 4];
    let mut tail = [0.0_f64; 4];
    let mut chunks = xs.chunks_exact(4);
    for c in &mut chunks {
        for k in 0..4 {
            let (d, e) = two_sum(c[k], -s);
            a[k].add(d);
            tail[k] += e;
        }
    }
    for (k, &x) in chunks.remainder().iter().enumerate() {
        let (d, e) = two_sum(x, -s);
        a[k].add(d);
        tail[k] += e;
    }
    let [mut r, b, c, d] = a;
    r.merge(b);
    r.merge(c);
    r.merge(d);
    r.add(tail[0] + tail[1] + tail[2] + tail[3]);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_where_plain_sum_is_not() {
        // 0.1 * 10 in doubles: plain sum gives 0.9999999999999999
        assert_eq!(sum(&[0.1; 10]), 1.0);
        // cancellation: big + small - big
        assert_eq!(sum(&[1e16, 1.0, -1e16]), 1.0);
        assert_eq!(sum(&[1.0, 1e100, 1.0, -1e100]), 2.0);
    }

    #[test]
    fn ieee_specials_as_r() {
        assert_eq!(sum(&[1.0, f64::INFINITY]), f64::INFINITY);
        assert!(sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(sum(&[1.0, f64::NAN]).is_nan());
        assert_eq!(sum(&[]), 0.0);
        assert!(mean(&[]).is_nan());
    }

    #[test]
    fn mean_is_correctly_rounded_on_awkward_data() {
        // (1e16 + 2) / 3 is exact; a plain running sum loses both 1s
        assert_eq!(mean(&[1e16, 1.0, 1.0]), 3333333333333334.0);
        assert_eq!(mean(&[0.1, 0.2, 0.3]), 0.2);
    }
}
