//! Element-wise comparisons (`x > y`, `x == 2`) and the three-valued `&`, `|`.
//!
//! The operands are read where they lie, whatever their storage, and each loop
//! is free of branches so that it vectorises. A missing value (NA or NaN) on
//! either side gives NA, as in R.

use r2_oracle::{Backend, Op, Shape};
use rayon::prelude::*;

/// Values per parallel task.
const CHUNK: usize = 1 << 15;

/// The six comparison operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum CompareOp { Eq, Ne, Lt, Gt, Le, Ge }

/// A stored element read as a double, NaN when it is missing.
pub trait Cell: Copy + Sync {
    /// The value, or NaN.
    fn num(self) -> f64;
}
impl Cell for f64 { #[inline(always)] fn num(self) -> f64 { self } }
impl Cell for i32 { #[inline(always)] fn num(self) -> f64 { self as f64 } }
impl Cell for Option<f64> { #[inline(always)] fn num(self) -> f64 { self.unwrap_or(f64::NAN) } }
impl Cell for Option<i32> { #[inline(always)] fn num(self) -> f64 { self.map_or(f64::NAN, |v| v as f64) } }
impl Cell for Option<bool> { #[inline(always)] fn num(self) -> f64 { self.map_or(f64::NAN, |v| v as u8 as f64) } }

/// Whether `n` cells stay on one core. The Oracle reads the environment, which
/// costs more than comparing a short vector, so it is asked only about long ones.
fn serial(n: usize) -> bool {
    n < 4096 || r2_oracle::dispatch(Op::PerElementMap, Shape::n(n)) == Backend::Serial
}

/// `f` on each pair, in parallel chunks when the Oracle says so.
fn zip<A: Copy + Sync, B: Copy + Sync>(a: &[A], b: &[B], f: impl Fn(A, B) -> Option<bool> + Sync) -> Vec<Option<bool>> {
    assert_eq!(a.len(), b.len(), "compare: length mismatch (caller must recycle)");
    if serial(a.len()) {
        return a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect();
    }
    let mut out = vec![None; a.len()];
    out.par_chunks_mut(CHUNK).zip(a.par_chunks(CHUNK).zip(b.par_chunks(CHUNK)))
        .for_each(|(o, (x, y))| for (o, (&x, &y)) in o.iter_mut().zip(x.iter().zip(y)) { *o = f(x, y) });
    out
}

/// `f` on each element, in parallel chunks when the Oracle says so.
fn map<A: Copy + Sync>(a: &[A], f: impl Fn(A) -> Option<bool> + Sync) -> Vec<Option<bool>> {
    if serial(a.len()) {
        return a.iter().map(|&x| f(x)).collect();
    }
    let mut out = vec![None; a.len()];
    out.par_chunks_mut(CHUNK).zip(a.par_chunks(CHUNK))
        .for_each(|(o, x)| for (o, &x) in o.iter_mut().zip(x) { *o = f(x) });
    out
}

/// NA when either side is missing, else what `test` says.
#[inline(always)]
fn known(x: f64, y: f64, test: bool) -> Option<bool> {
    if x.is_nan() | y.is_nan() { None } else { Some(test) }
}

/// `a op b` for two vectors of one length.
pub fn compare<A: Cell, B: Cell>(op: CompareOp, a: &[A], b: &[B]) -> Vec<Option<bool>> {
    // one loop per operator, so none tests the operator inside
    macro_rules! by { ($t:tt) => { zip(a, b, |x, y| { let (x, y) = (x.num(), y.num()); known(x, y, x $t y) }) } }
    match op {
        CompareOp::Eq => by!(==), CompareOp::Ne => by!(!=), CompareOp::Lt => by!(<),
        CompareOp::Gt => by!(>), CompareOp::Le => by!(<=), CompareOp::Ge => by!(>=),
    }
}

/// `a op s` for a vector and one number.
pub fn compare_scalar<A: Cell>(op: CompareOp, a: &[A], s: f64) -> Vec<Option<bool>> {
    if s.is_nan() { return vec![None; a.len()]; }
    macro_rules! by { ($t:tt) => { map(a, |x| { let x = x.num(); known(x, s, x $t s) }) } }
    match op {
        CompareOp::Eq => by!(==), CompareOp::Ne => by!(!=), CompareOp::Lt => by!(<),
        CompareOp::Gt => by!(>), CompareOp::Le => by!(<=), CompareOp::Ge => by!(>=),
    }
}

/// R's `&`: FALSE decides, then NA, then TRUE.
#[inline(always)]
pub fn and3(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    if (a == Some(false)) | (b == Some(false)) { Some(false) }
    else if a.is_none() | b.is_none() { None } else { Some(true) }
}

/// R's `|`: TRUE decides, then NA, then FALSE.
#[inline(always)]
pub fn or3(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    if (a == Some(true)) | (b == Some(true)) { Some(true) }
    else if a.is_none() | b.is_none() { None } else { Some(false) }
}

/// `a & b` (or `a | b` when `or`) for two vectors of one length.
pub fn logic(or: bool, a: &[Option<bool>], b: &[Option<bool>]) -> Vec<Option<bool>> {
    if or { zip(a, b, or3) } else { zip(a, b, and3) }
}

fn count_true(mask: &[Option<bool>]) -> usize { mask.iter().filter(|m| **m == Some(true)).count() }

/// The values where `mask` is TRUE, in order. No branch on the mask, whose
/// pattern a processor cannot predict.
pub fn pick<T: Copy + Default>(values: &[T], mask: &[Option<bool>]) -> Vec<T> {
    let mut out = vec![T::default(); count_true(mask) + 1]; // one spare slot for the last write
    let mut k = 0;
    for (&v, &m) in values.iter().zip(mask) { out[k] = v; k += (m == Some(true)) as usize; }
    out.truncate(k);
    out
}

/// The 1-based positions where `mask` is TRUE, as R's `which`.
pub fn positions(mask: &[Option<bool>]) -> Vec<i32> {
    let mut out = vec![0i32; count_true(mask) + 1];
    let mut k = 0;
    for (i, &m) in mask.iter().enumerate() { out[k] = i as i32 + 1; k += (m == Some(true)) as usize; }
    out.truncate(k);
    out
}

/// Put NA wherever `bits`, a packed validity bitmap, has no value.
pub fn mask_missing(out: &mut [Option<bool>], bits: &[u8]) {
    for (cells, &byte) in out.chunks_mut(8).zip(bits) {
        if byte == 0xFF { continue; }
        for (i, c) in cells.iter_mut().enumerate() { if (byte >> i) & 1 == 0 { *c = None; } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPS: [CompareOp; 6] = [CompareOp::Eq, CompareOp::Ne, CompareOp::Lt, CompareOp::Gt, CompareOp::Le, CompareOp::Ge];

    fn plain(op: CompareOp, x: Option<f64>, y: Option<f64>) -> Option<bool> {
        let (x, y) = (x.filter(|v| !v.is_nan())?, y.filter(|v| !v.is_nan())?);
        Some(match op {
            CompareOp::Eq => x == y, CompareOp::Ne => x != y, CompareOp::Lt => x < y,
            CompareOp::Gt => x > y, CompareOp::Le => x <= y, CompareOp::Ge => x >= y,
        })
    }

    /// Every storage, serial and parallel lengths, against the definition.
    #[test]
    fn every_storage_agrees_with_the_definition() {
        for n in [0, 1, 7, 1000, 1_000_003] {
            let a: Vec<Option<f64>> = (0..n).map(|i| match i % 11 { 0 => None, 1 => Some(f64::NAN), 2 => Some(f64::INFINITY), 3 => Some(-0.0), k => Some(k as f64 - 6.0) }).collect();
            let b: Vec<Option<i32>> = (0..n).map(|i| if i % 13 == 0 { None } else { Some((i % 5) as i32 - 2) }).collect();
            let dense: Vec<f64> = a.iter().map(|x| x.unwrap_or(f64::NAN)).collect();
            let bf: Vec<Option<f64>> = b.iter().map(|x| x.map(f64::from)).collect();
            for op in OPS {
                let want: Vec<_> = a.iter().zip(&bf).map(|(x, y)| plain(op, *x, *y)).collect();
                assert_eq!(compare(op, &a, &b), want);
                assert_eq!(compare(op, &dense, &b), want);
                for s in [0.0, f64::NAN, f64::INFINITY] {
                    let want: Vec<_> = a.iter().map(|x| plain(op, *x, Some(s))).collect();
                    assert_eq!(compare_scalar(op, &dense, s), want);
                    assert_eq!(compare_scalar(op, &a, s), want);
                }
            }
        }
    }

    #[test]
    fn three_valued_logic() {
        let (t, f, na) = (Some(true), Some(false), None);
        let a = [t, t, t, f, f, f, na, na, na];
        let b = [t, f, na, t, f, na, t, f, na];
        assert_eq!(logic(false, &a, &b), [t, f, na, f, f, f, na, f, na]);
        assert_eq!(logic(true, &a, &b), [t, t, t, t, f, na, t, na, na]);
    }

    #[test]
    fn a_mask_picks_values_and_positions() {
        let mask = [Some(true), None, Some(false), Some(true), Some(true)];
        assert_eq!(pick(&[1.5, 2.5, 3.5, 4.5, 5.5], &mask), [1.5, 4.5, 5.5]);
        assert_eq!(positions(&mask), [1, 4, 5]);
        assert!(pick::<f64>(&[], &[]).is_empty() && positions(&[Some(false)]).is_empty());
    }

    #[test]
    fn the_bitmap_marks_missing_values() {
        let mut out = vec![Some(true); 10];
        mask_missing(&mut out, &[0b1111_1101, 0b01]);
        assert_eq!(out.iter().filter(|c| c.is_none()).count(), 2);
        assert!(out[1].is_none() && out[9].is_none());
    }
}
