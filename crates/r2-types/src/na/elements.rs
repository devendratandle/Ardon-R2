//! The missing-value rules of results made element by element: arithmetic,
//! logic, choosing by a mask, comparing values, and changing storage.
//! The fast loops are in `r2-kernel`; which value is missing is decided here.

use std::borrow::Cow;

use r2_arrow::ColumnarF64;

use super::{data_args, is_na_at, na_rm, Na};
use crate::{EvalArg, Integer, Logical, R2Err, RVal, Real, Reals};

// ── Changing storage ─────────────────────────────────────────────────

/// NA in a matrix, which stores plain doubles: R's own NA, a NaN whose low
/// word is 1954. Arithmetic carries it along, as in R, so `NA + 1` is NA
/// and `0 / 0` stays NaN.
pub const NA_CELL: f64 = f64::from_bits(0x7FF8_0000_0000_07A2);

/// Whether a matrix cell is NA (a NaN of any other kind is NaN).
#[inline]
pub fn is_na_cell(x: f64) -> bool { x.is_nan() && x.to_bits() as u32 == 1954 }

/// A matrix cell as a vector element. The one place that reads NA in one.
#[inline]
pub fn from_cell(x: f64) -> Real { if is_na_cell(x) { None } else { Some(x) } }

/// The result of arithmetic on two cells: NA when a cell was NA and the
/// result is missing (`NA^0` is 1), whichever NaN the hardware kept.
#[inline]
pub fn cell_result(a: f64, b: f64, r: f64) -> f64 { if r.is_nan() && (is_na_cell(a) || is_na_cell(b)) { NA_CELL } else { r } }

/// The cells of a matrix as vector elements.
pub fn from_cells(cells: &[f64]) -> Vec<Real> { cells.iter().map(|&x| from_cell(x)).collect() }

/// NA or NaN: R's `is.na` of one number.
#[inline]
pub fn is_missing(x: Real) -> bool { x.is_none_or(f64::is_nan) }

/// What a total over cells is when one is missing: NA if any is NA, else NaN.
pub fn missing_cells(mut cells: impl Iterator<Item = f64>) -> Real { if cells.any(is_na_cell) { None } else { Some(f64::NAN) } }

/// A vector element as a matrix cell.
#[inline]
pub fn to_cell(x: Real) -> f64 { x.unwrap_or(NA_CELL) }

/// `as.integer` of one number: cut towards zero; NA for NaN and for a value
/// no integer can hold.
#[inline]
pub fn to_integer(x: Real) -> Integer {
    x.filter(|v| *v > -2147483649.0 && *v < 2147483648.0).map(|v| v as i32).filter(|v| *v != i32::MIN)
}

// ── Arithmetic ───────────────────────────────────────────────────────

/// Which of `n` cells are present in every one of the bitmaps (`None` = all):
/// the joint bitmap and the number of missing cells.
fn all_present(n: usize, bitmaps: &[Option<&[u8]>]) -> Option<(Vec<u8>, usize)> {
    let mut own = bitmaps.iter().flatten();
    let mut bits = own.next()?[..n.div_ceil(8)].to_vec();
    for b in own { for (x, y) in bits.iter_mut().zip(*b) { *x &= y; } }
    if n % 8 != 0 { if let Some(last) = bits.last_mut() { *last &= (1u8 << (n % 8)) - 1; } }
    let present: usize = bits.iter().map(|b| b.count_ones() as usize).sum();
    Some((bits, n - present))
}

/// The result of arithmetic on every element: NA where any input is NA. A
/// NaN the arithmetic itself gave stays NaN.
pub fn elementwise(mut out: Vec<f64>, inputs: &[&ColumnarF64]) -> Reals {
    let bitmaps: Vec<Option<&[u8]>> = inputs.iter().map(|c| c.valid_bits().filter(|_| !c.is_dense())).collect();
    match all_present(out.len(), &bitmaps) {
        Some((bits, missing)) if missing > 0 => {
            for (i, x) in out.iter_mut().enumerate() { if (bits[i / 8] >> (i % 8)) & 1 == 0 { *x = f64::NAN; } }
            Reals::from_columnar(ColumnarF64::from_parts(out, Some(bits), missing))
        }
        _ => Reals::from_dense_f64(out),
    }
}

/// `a ^ b`: `NA^0` and `1^NA` are 1, whatever the missing value was.
#[inline]
pub fn power(a: Real, b: Real, pow: impl Fn(f64, f64) -> f64) -> Real {
    match (a, b) {
        (Some(a), Some(b)) => Some(pow(a, b)),
        (None, Some(b)) if b == 0.0 => Some(1.0),
        (Some(a), None) if a == 1.0 => Some(1.0),
        _ => None,
    }
}

/// `pmin` and `pmax` at one position: the best value there by `better(new,
/// old)`. A missing value makes it missing, NA before NaN; under `na.rm` only
/// where nothing is present.
pub fn extreme(values: impl Iterator<Item = Real>, na: Na, better: impl Fn(f64, f64) -> bool) -> Real {
    let (mut best, mut lost): (Real, Option<Real>) = (None, None);
    for x in values {
        match x {
            Some(v) if !v.is_nan() => if best.is_none_or(|b| better(v, b)) { best = Some(v) },
            m => lost = super::worst(lost, m),
        }
    }
    match (lost, best) {
        (Some(m), _) if na == Na::Keep => m,
        (Some(m), None) => m,
        (_, best) => best,
    }
}

// ── Logic and masks ──────────────────────────────────────────────────

/// `any` and `all` over every argument: `decides` settles the answer as soon
/// as it is seen; otherwise a missing value leaves it NA unless `na.rm`.
pub fn any_all(args: &[EvalArg], decides: bool) -> Result<Logical, R2Err> {
    let skip = na_rm(args)? == Na::Remove;
    let mut missing = false;
    for arg in data_args(args) {
        let own;
        let v: &[Logical] = match &arg.value { RVal::Logical(x, _) => x, other => { own = other.as_logicals()?; &own } };
        for x in v {
            if *x == Some(decides) { return Ok(Some(decides)); }
            missing |= x.is_none();
        }
    }
    Ok(if missing && !skip { None } else { Some(!decides) })
}

/// What a mask or subscript chooses where it is NA: no position at all.
pub const ABSENT: usize = usize::MAX;

/// The positions a logical subscript chooses along an axis of `n`, the mask
/// repeated to fill the axis; `ABSENT` where it is NA.
pub fn mask_positions(mask: &[Logical], n: usize) -> Vec<usize> {
    if mask.is_empty() { return Vec::new(); }
    let pick = |(i, m): (usize, &Logical)| match m { Some(true) => Some(i), Some(false) => None, None => Some(ABSENT) };
    if mask.len() >= n { return mask[..n].iter().enumerate().filter_map(pick).collect(); }
    mask.iter().cycle().take(n).enumerate().filter_map(pick).collect()
}

// ── Comparing and dropping ───────────────────────────────────────────

/// Whether two numbers are the same value, as `identical` asks: NA is NA,
/// NaN is NaN, and the two differ.
#[inline]
pub fn same(a: Real, b: Real) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a == b || (a.is_nan() && b.is_nan()),
        (None, None) => true,
        _ => false,
    }
}

/// The values that are neither NA nor NaN: R's `x[!is.na(x)]`.
pub fn present(x: &[Real]) -> Vec<f64> {
    // one pass without a branch; a second only when something is missing
    let mut missing = false;
    let mut out: Vec<f64> = x.iter().map(|v| { let v = v.unwrap_or(f64::NAN); missing |= v.is_nan(); v }).collect();
    if missing { out.retain(|v| !v.is_nan()); }
    out
}

/// The pairs with both sides present: R's complete observations.
pub fn complete_pairs(x: &[Real], y: &[Real]) -> (Vec<f64>, Vec<f64>) {
    x.iter().zip(y).filter_map(|(a, b)| Some(((*a)?, (*b)?))).filter(|(a, b)| !a.is_nan() && !b.is_nan()).unzip()
}

/// Numbers with their NaN made NA, for what counts both as missing (`table`).
pub fn nan_as_na(v: &RVal) -> Cow<'_, RVal> {
    match v {
        RVal::Numeric(x, at) if super::missing(x.columnar().values(), None, 0).is_some() =>
            Cow::Owned(RVal::Numeric(x.iter().map(|e| e.filter(|n| !n.is_nan())).collect(), at.clone())),
        v => Cow::Borrowed(v),
    }
}

/// Whether a table counts the missing values: R's `useNA =`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum CountNa { No, IfAny, Always }

/// Read `useNA =`; `exclude = NULL` asks for the same as `"ifany"`.
pub fn count_na(args: &[EvalArg]) -> Result<CountNa, R2Err> {
    let get = |name: &str| args.iter().find(|a| a.name.as_deref() == Some(name)).map(|a| &a.value);
    match (get("useNA"), get("exclude")) {
        (Some(RVal::Character(v, _)), _) => match v.first().and_then(|s| s.as_deref()) {
            Some("no") => Ok(CountNa::No),
            Some("ifany") => Ok(CountNa::IfAny),
            Some("always") => Ok(CountNa::Always),
            _ => Err(R2Err { msg: "'arg' should be one of ‘no’, ‘ifany’, ‘always’".into(), kind: crate::ErrKind::Runtime }),
        },
        (None, Some(RVal::Null)) => Ok(CountNa::IfAny),
        _ => Ok(CountNa::No),
    }
}

/// A factor with its missing values made a last level, `<NA>`.
pub fn level_for_na(mut f: crate::Factor, count: CountNa) -> crate::Factor {
    if count == CountNa::No || (count == CountNa::IfAny && f.codes.iter().all(|c| c.is_some())) { return f; }
    let own = f.levels.len() as u32;
    f.codes = f.codes.iter().map(|c| Some(c.unwrap_or(own))).collect();
    f.levels = f.levels.iter().cloned().chain([std::sync::Arc::from("<NA>")]).collect();
    f
}

/// `na.omit` of a vector or factor: the elements that are neither NA nor NaN.
pub fn omit(v: &RVal) -> RVal {
    let keep: Vec<usize> = (0..crate::rval_length(v)).filter(|&i| !is_na_at(v, i)).collect();
    crate::take(v, &keep)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: Real = Some(f64::NAN);

    /// A NaN the arithmetic made stays NaN; NA in any input gives NA.
    #[test]
    fn arithmetic_keeps_na_and_nan_apart() {
        for n in 1..40usize {
            let a: Vec<Real> = (0..n).map(|i| if i % 5 == 2 { None } else { Some(i as f64) }).collect();
            let b: Vec<Real> = (0..n).map(|i| match i % 7 { 3 => None, 4 => NAN, _ => Some(1.0) }).collect();
            let (ca, cb) = (ColumnarF64::from_option_slice(&a), ColumnarF64::from_option_slice(&b));
            let sum = ca.values().iter().zip(cb.values()).map(|(x, y)| x + y).collect();
            let got = elementwise(sum, &[&ca, &cb]);
            for i in 0..n {
                let want = match (a[i], b[i]) { (Some(x), Some(y)) => Some(x + y), _ => None };
                assert!(same(got[i], want), "n {n} at {i}: {:?} for {want:?}", got[i]);
            }
        }
    }

    #[test]
    fn powers_of_a_missing_value() {
        assert_eq!(power(None, Some(0.0), f64::powf), Some(1.0));
        assert_eq!(power(Some(1.0), None, f64::powf), Some(1.0));
        assert_eq!(power(None, Some(2.0), f64::powf), None);
    }

    #[test]
    fn extremes_prefer_na_to_nan() {
        let max = |v: &[Real], na| extreme(v.iter().copied(), na, |a, b| a > b);
        assert_eq!(max(&[Some(1.0), Some(3.0)], Na::Keep), Some(3.0));
        assert_eq!(max(&[NAN, None], Na::Keep), None);
        assert_eq!(max(&[None, NAN, Some(2.0)], Na::Keep), None);
        assert!(same(max(&[Some(1.0), NAN], Na::Keep), NAN));
        assert_eq!(max(&[Some(1.0), NAN, None], Na::Remove), Some(1.0));
        assert!(same(max(&[NAN, NAN], Na::Remove), NAN));
    }

    #[test]
    fn integers_hold_no_nan_and_nothing_out_of_range() {
        assert_eq!(to_integer(Some(-2.9)), Some(-2));
        assert_eq!(to_integer(Some(2147483647.5)), Some(2147483647));
        for x in [NAN, None, Some(2147483648.0), Some(-2147483648.0), Some(f64::INFINITY)] { assert_eq!(to_integer(x), None); }
    }

    #[test]
    fn masks_repeat_and_mark_na() {
        assert_eq!(mask_positions(&[Some(true), None, Some(false)], 5), vec![0, ABSENT, 3, ABSENT]);
        assert!(mask_positions(&[], 3).is_empty());
    }
}
