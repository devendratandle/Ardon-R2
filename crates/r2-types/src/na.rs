//! One place for R's missing-value rules, so every reduction treats NA and
//! NaN the same way.
//!
//! * NA is `None`; NaN is `Some(NaN)`. In the columnar form NA is a cleared
//!   validity bit and NaN is a NaN in the values.
//! * `na.rm = TRUE` drops both NA and NaN (R's `is.na` is TRUE for both).
//! * Without it, NA wins over NaN: `mean(c(NaN, NA))` is NA. R documents
//!   that which of the two `sum` and `prod` return is not guaranteed; R2
//!   always gives NA.
//! * Empty results (after removal) belong to each reduction: sum 0, prod 1,
//!   mean NaN, min/max +-Inf with a warning, var/sd/median NA.
//!
//! Functions call this module and hold no rule of their own; a rule that is
//! missing is added here. `na/elements.rs` has the element-by-element rules.

mod elements;
pub use elements::*;

use std::borrow::Cow;
use std::cell::RefCell;

use crate::{ErrKind, EvalArg, R2Err, RVal, Real};

/// What to do with missing values: R's `na.rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Na {
    /// `na.rm = FALSE`: a missing value makes the result missing.
    Keep,
    /// `na.rm = TRUE`: drop NA and NaN before reducing.
    Remove,
}

/// The cleaned input of a reduction: the present values, or the missing
/// value the whole result is (`None` = NA, `Some(NaN)` = NaN).
pub enum Clean<'a> {
    Values(Cow<'a, [f64]>),
    Missing(Real),
}

/// Read `na.rm` from the call's arguments, by exact name as R's primitives
/// do. Absent is `Keep`; TRUE or a non-zero number is `Remove`; NA or a
/// vector of another length is an error.
pub fn na_rm(args: &[EvalArg]) -> Result<Na, R2Err> {
    args.iter().find(|a| a.name.as_deref() == Some(NA_RM)).map_or(Ok(Na::Keep), |a| na_rm_value(&a.value))
}

/// The argument's name, for a function that passes it on.
pub const NA_RM: &str = "na.rm";

/// The value given for `na.rm`, for a function that also takes it by
/// position or has another default.
pub fn na_rm_value(value: &RVal) -> Result<Na, R2Err> {
    let flag: Option<bool> = match value {
        RVal::Logical(v, _) if v.len() == 1 => v[0],
        RVal::Integer(v, _) if v.len() == 1 => v[0].map(|x| x != 0),
        RVal::Numeric(v, _) if v.len() == 1 => v[0].filter(|x| !x.is_nan()).map(|x| x != 0.0),
        v => {
            let n = match v {
                RVal::Logical(x, _) => x.len(),
                RVal::Integer(x, _) => x.len(),
                RVal::Numeric(x, _) => x.len(),
                RVal::Character(x, _) => x.len(),
                RVal::Null => 0,
                _ => 1,
            };
            return Err(R2Err { msg: format!("invalid 'na.rm': 'length = {n}' in coercion to 'logical(1)'"), kind: ErrKind::Type });
        }
    };
    match flag {
        Some(true) => Ok(Na::Remove),
        Some(false) => Ok(Na::Keep),
        None => Err(R2Err { msg: "invalid 'na.rm': missing value where TRUE/FALSE needed".into(), kind: ErrKind::Type }),
    }
}

/// The arguments that are data, not `na.rm`.
pub fn data_args(args: &[EvalArg]) -> Vec<&EvalArg> {
    args.iter().filter(|a| a.name.as_deref() != Some(NA_RM)).collect()
}

/// The missing value a slice holds, NA first: `Some(None)` if any entry is
/// NA, `Some(Some(NaN))` if none is NA but one is NaN, `None` if neither.
/// `bits` is the columnar validity bitmap (`None` = all present).
pub fn missing(values: &[f64], bits: Option<&[u8]>, nulls: usize) -> Option<Real> {
    if nulls > 0 && bits.is_some() { return Some(None); }
    if values.iter().any(|x| x.is_nan()) { return Some(Some(f64::NAN)); }
    None
}

/// Clean the columnar form: `values` with its validity bitmap and null count.
/// Borrows when nothing has to be dropped.
pub fn clean_columnar<'a>(values: &'a [f64], bits: Option<&[u8]>, nulls: usize, na: Na) -> Clean<'a> {
    match na {
        Na::Keep => match missing(values, bits, nulls) {
            Some(m) => Clean::Missing(m),
            None => Clean::Values(Cow::Borrowed(values)),
        },
        Na::Remove => {
            let bits = bits.filter(|_| nulls > 0);
            if bits.is_none() && !values.iter().any(|x| x.is_nan()) { return Clean::Values(Cow::Borrowed(values)); }
            Clean::Values(Cow::Owned(present_columnar(values, bits)))
        }
    }
}

/// The values that are neither NA nor NaN, in order.
fn present_columnar(values: &[f64], bits: Option<&[u8]>) -> Vec<f64> {
    let mut out = match bits { Some(b) => valid(values, b), None => values.to_vec() };
    if out.iter().fold(false, |n, x| n | x.is_nan()) { out.retain(|x| !x.is_nan()); }
    out
}

/// The values of a vector that are neither NA nor NaN, read from its column.
pub fn present_in(v: &RVal) -> Result<Vec<f64>, R2Err> {
    let RVal::Numeric(x, _) = v else { return Ok(present(&v.as_reals()?)) };
    let col = x.columnar();
    Ok(present_columnar(col.values(), col.valid_bits().filter(|_| col.null_count() > 0)))
}

/// The values that are not NA, in order, a byte of the bitmap (eight values)
/// at a time: a run of full bytes is copied in one go.
fn valid(values: &[f64], bits: &[u8]) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::with_capacity(values.len());
    let groups = values.len().div_ceil(8);
    let mut g = 0;
    while g < groups {
        let run = bits[g..groups].iter().take_while(|b| **b == 0xff).count();
        out.extend_from_slice(&values[g * 8..((g + run) * 8).min(values.len())]);
        g += run;
        if g == groups { break; }
        let group = &values[g * 8..(g * 8 + 8).min(values.len())];
        let (mut kept, mut k) = ([0.0; 8], 0);
        for (i, &x) in group.iter().enumerate() {
            kept[k] = x;
            k += ((bits[g] >> i) & 1) as usize;
        }
        out.extend_from_slice(&kept[..k]);
        g += 1;
    }
    out
}

/// Reduce the columnar form with `f`, paying nothing for the NA rules on the
/// common path. With no NA, `f` runs on the stored values straight away;
/// only when its result is NaN (`nan_out`) are the values searched for a
/// NaN, which then decides: kept, the result is the missing NaN; removed,
/// `f` runs again without them. `f` must give NaN whenever its input holds
/// one (sums, means and products do; make extremes NaN-propagating).
pub fn reduce_columnar<T>(
    values: &[f64], bits: Option<&[u8]>, nulls: usize, na: Na,
    f: impl Fn(&[f64]) -> T, nan_out: impl Fn(&T) -> bool,
) -> Result<T, Real> {
    if nulls > 0 && bits.is_some() {
        return match clean_columnar(values, bits, nulls, na) {
            Clean::Values(xs) => Ok(f(&xs)),
            Clean::Missing(m) => Err(m),
        };
    }
    let t = f(values);
    if !nan_out(&t) || !values.iter().any(|x| x.is_nan()) { return Ok(t); }
    match na {
        Na::Keep => Err(Some(f64::NAN)),
        Na::Remove => Ok(f(&values.iter().copied().filter(|x| !x.is_nan()).collect::<Vec<_>>())),
    }
}

/// Clean the boxed form (`None` = NA).
pub fn clean_reals(values: &[Real], na: Na) -> Clean<'static> {
    match na {
        Na::Keep => {
            let mut nan = false;
            let mut out = Vec::with_capacity(values.len());
            for x in values {
                match x {
                    None => return Clean::Missing(None),
                    Some(v) => { nan |= v.is_nan(); out.push(*v); }
                }
            }
            if nan { Clean::Missing(Some(f64::NAN)) } else { Clean::Values(Cow::Owned(out)) }
        }
        Na::Remove => Clean::Values(Cow::Owned(values.iter().filter_map(|x| x.filter(|v| !v.is_nan())).collect())),
    }
}

/// R's `is.na(v)[i]` for an atomic vector or factor: NA, and NaN for doubles.
pub fn is_na_at(v: &RVal, i: usize) -> bool {
    match v {
        RVal::Numeric(x, _) => x.get(i).is_some_and(|e| e.is_none_or(f64::is_nan)),
        RVal::Integer(x, _) => x.get(i).is_some_and(|e| e.is_none()),
        RVal::Logical(x, _) => x.get(i).is_some_and(|e| e.is_none()),
        RVal::Character(x, _) => x.get(i).is_some_and(|e| e.is_none()),
        RVal::Factor(f) => f.codes.get(i).is_some_and(|e| e.is_none()),
        _ => false,
    }
}

/// `na.action = na.omit` for a call whose first argument is a resolved model
/// formula: a row with a missing value in the response, a predictor, a
/// grouping or an `Error()` term leaves every one of them together, and a
/// factor then loses the levels no row uses. Any other call, and one with
/// nothing missing, comes back as it is.
pub fn omit_incomplete(args: &[EvalArg]) -> Cow<'_, [EvalArg]> {
    let Some(RVal::List(items, at)) = args.first().map(|a| &a.value) else { return Cow::Borrowed(args) };
    let Some(lhs) = items.iter().find(|(n, _)| n.as_deref() == Some("~lhs")).map(|(_, v)| v) else { return Cow::Borrowed(args) };
    let n = rows_of(lhs);
    let mut drop = vec![false; n];
    for (_, v) in items { mark_missing(v, &mut drop); }
    if !drop.contains(&true) && !items.iter().any(|(_, v)| has_unused_levels(v)) { return Cow::Borrowed(args); }
    let keep: Vec<usize> = (0..n).filter(|&i| !drop[i]).collect();
    let kept = items.iter().map(|(k, v)| (k.clone(), keep_rows(v, n, &keep))).collect();
    let mut out = args.to_vec();
    out[0].value = RVal::List(kept, at.clone());
    Cow::Owned(out)
}

/// R's `complete.cases(...)`: true for a row with no NA or NaN in any
/// argument (vectors, matrices, data frames, mixed). Err when the
/// arguments have different numbers of rows.
pub fn complete_rows(args: &[&RVal]) -> Result<Vec<bool>, String> {
    let rows = |v: &RVal| match v { RVal::DataFrame(df) => df.nrow(), v => rows_of(v) };
    let n = args.first().map_or(0, |v| rows(v));
    let mut drop = vec![false; n];
    for v in args {
        if rows(v) != n { return Err("not all arguments have the same length".into()); }
        match v {
            RVal::DataFrame(df) => for (_, c) in &df.columns { mark_missing(c, &mut drop); },
            v => mark_missing(v, &mut drop),
        }
    }
    Ok(drop.into_iter().map(|d| !d).collect())
}

/// Rows of a formula's response: those of its first column.
fn rows_of(v: &RVal) -> usize {
    match v {
        RVal::List(items, _) => items.first().map_or(0, |(_, v)| rows_of(v)),
        RVal::Matrix(m) => m.nrow,
        v => crate::rval_length(v),
    }
}

/// Flag the rows missing in any column under `v`. A value of another length
/// is not a column (the formula's own markers).
fn mark_missing(v: &RVal, drop: &mut [bool]) {
    let n = drop.len();
    match v {
        RVal::List(items, _) => for (_, v) in items { mark_missing(v, drop); },
        RVal::Matrix(m) if m.nrow == n => for (i, x) in m.data.iter().enumerate() { drop[i % n] |= x.is_nan(); },
        RVal::Matrix(_) => {}
        v if crate::rval_length(v) == n => for (i, d) in drop.iter_mut().enumerate() { *d |= is_na_at(v, i); },
        _ => {}
    }
}

fn keep_rows(v: &RVal, n: usize, keep: &[usize]) -> RVal {
    match v {
        RVal::List(items, at) => RVal::List(items.iter().map(|(k, v)| (k.clone(), keep_rows(v, n, keep))).collect(), at.clone()),
        RVal::Matrix(m) if m.nrow == n => RVal::Matrix(matrix_rows(m, keep)),
        RVal::Matrix(_) => v.clone(),
        v if crate::rval_length(v) == n => match crate::take(v, keep) {
            RVal::Factor(f) => RVal::Factor(used_levels(f)),
            v => v,
        },
        v => v.clone(),
    }
}

/// Matrices of observations without their incomplete rows: `together` when a
/// row of one belongs to the same row of the others (a paired test).
pub fn complete_matrices(ms: &[&RVal], together: bool) -> Result<Vec<RVal>, String> {
    let joint = if together { Some(complete_rows(ms)?) } else { None };
    ms.iter().map(|m| {
        let keep = match &joint { Some(k) => k.clone(), None => complete_rows(&[m])? };
        let at: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
        Ok(match m {
            RVal::List(cols, a) => RVal::List(cols.iter().map(|(k, v)| (k.clone(), crate::take(v, &at))).collect(), a.clone()),
            m => keep_rows(m, keep.len(), &at),
        })
    }).collect()
}

/// The rows `keep` of a matrix, with their names.
pub fn matrix_rows(m: &crate::Matrix, keep: &[usize]) -> crate::Matrix {
    let data = (0..m.ncol).flat_map(|j| keep.iter().map(move |&i| j * m.nrow + i)).map(|at| m.data[at]).collect::<Vec<f64>>();
    let mut out = crate::Matrix::new(data, keep.len(), m.ncol);
    out.col_names = m.col_names.clone();
    out.row_names = m.row_names.as_ref().map(|r| keep.iter().map(|&i| r[i].clone()).collect());
    out
}

/// A model has no term for a level that no row has.
fn has_unused_levels(v: &RVal) -> bool {
    match v {
        RVal::List(items, _) => items.iter().any(|(_, v)| has_unused_levels(v)),
        RVal::Factor(f) => {
            let mut used = vec![false; f.levels.len()];
            for c in f.codes.iter().flatten() { used[*c as usize] = true; }
            used.contains(&false)
        }
        _ => false,
    }
}

/// `f` without the levels no value has. A contrast matrix has a row for
/// each level, so it goes with them.
fn used_levels(mut f: crate::Factor) -> crate::Factor {
    let used: Vec<bool> = (0..f.levels.len()).map(|l| f.codes.iter().any(|c| c.is_some_and(|c| c as usize == l))).collect();
    if used.iter().all(|u| *u) { return f; }
    let mut next = 0;
    let renumbered: Vec<_> = used.iter().map(|u| { let c = next; next += *u as u32; c }).collect();
    f.codes = f.codes.iter().map(|c| c.map(|c| renumbered[c as usize] as _)).collect();
    f.levels = f.levels.iter().zip(&used).filter(|(_, u)| **u).map(|(l, _)| l.clone()).collect();
    if matches!(f.contrasts, Some(crate::Coding::Matrix(_))) {
        warn("contrasts dropped from a factor due to missing levels");
        f.contrasts = None;
    }
    f
}

/// Combine the missing values of several pieces: NA wins over NaN.
pub fn worst(a: Option<Real>, b: Real) -> Option<Real> {
    match (a, b) {
        (Some(None), _) | (_, None) => Some(None),
        _ => Some(Some(f64::NAN)),
    }
}

// ── Warnings raised away from the engine ─────────────────────────────
//
// Reductions live in crates with no engine access. They queue R's warnings
// here; the engine moves them into its own list right after the builtin
// returns, so `suppressWarnings` sees them.

thread_local! {
    static WARNINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Queue a warning (message only, no "Warning:" prefix).
pub fn warn(msg: impl Into<String>) { WARNINGS.with(|w| w.borrow_mut().push(msg.into())); }

/// Take the queued warnings.
pub fn take_warnings() -> Vec<String> { WARNINGS.with(|w| std::mem::take(&mut *w.borrow_mut())) }

#[cfg(test)]
mod tests {
    use super::*;

    fn vals(c: Clean) -> Vec<f64> { match c { Clean::Values(v) => v.into_owned(), Clean::Missing(_) => panic!("missing") } }
    fn miss(c: Clean) -> Real { match c { Clean::Missing(m) => m, Clean::Values(_) => panic!("values") } }

    #[test]
    fn na_wins_over_nan() {
        assert_eq!(miss(clean_reals(&[Some(1.0), Some(f64::NAN), None], Na::Keep)), None);
        assert!(miss(clean_reals(&[Some(1.0), Some(f64::NAN)], Na::Keep)).unwrap().is_nan());
        assert_eq!(worst(Some(Some(f64::NAN)), None), Some(None));
    }

    #[test]
    fn remove_drops_na_and_nan() {
        assert_eq!(vals(clean_reals(&[Some(1.0), None, Some(f64::NAN), Some(3.0)], Na::Remove)), vec![1.0, 3.0]);
        let v = [1.0, f64::NAN, 2.0, 9.0];
        let bits = [0b0111u8];
        assert_eq!(vals(clean_columnar(&v, Some(&bits), 1, Na::Remove)), vec![1.0, 2.0]);
        assert_eq!(miss(clean_columnar(&v, Some(&bits), 1, Na::Keep)), None);
        assert!(matches!(clean_columnar(&[1.0, 2.0], None, 0, Na::Remove), Clean::Values(Cow::Borrowed(_))));
    }

    /// Dropping eight at a time keeps what dropping one at a time keeps, at
    /// every length around a group and with NA and NaN in any place.
    #[test]
    fn dropping_in_groups_keeps_every_present_value() {
        for n in 0..40usize {
            for pattern in 0..60usize {
                let kind = |i: usize| (i * 7 + pattern * 5 + i * i * pattern) % 11;
                let opts: Vec<Real> = (0..n).map(|i| match kind(i) {
                    0 => None,
                    1 if pattern % 2 == 0 => Some(f64::NAN),
                    _ => Some(i as f64),
                }).collect();
                let want: Vec<f64> = opts.iter().flatten().copied().filter(|x| !x.is_nan()).collect();
                let col = r2_arrow::ColumnarF64::from_options(opts);
                let Clean::Values(got) = clean_columnar(col.values(), col.valid_bits(), col.null_count(), Na::Remove) else { panic!("missing") };
                assert_eq!(got.as_ref(), &want[..], "n {n} pattern {pattern}");
            }
        }
    }

    #[test]
    fn reads_na_rm() {
        let arg = |v: RVal| vec![EvalArg { name: Some("na.rm".into()), value: v }];
        let lgl = |b: Option<bool>| RVal::Logical(vec![b].into(), Default::default());
        assert_eq!(na_rm(&[]).unwrap(), Na::Keep);
        assert_eq!(na_rm(&arg(lgl(Some(true)))).unwrap(), Na::Remove);
        assert_eq!(na_rm(&arg(RVal::Numeric(vec![Some(2.0)].into(), Default::default()))).unwrap(), Na::Remove);
        assert!(na_rm(&arg(lgl(None))).is_err());
        assert!(na_rm(&arg(RVal::Logical(vec![Some(true), Some(false)].into(), Default::default()))).is_err());
    }
}
