//! Builtins: constructors, coercions and predicates.
#![allow(clippy::all)]
use std::sync::Arc;
use r2_types::*;
use super::core::*;
use super::attr_access::attrs_of;
use crate::{gv, gn, val_to_str, Engine};

// ── Tier-3 constructors / coercions / predicates ───────────────────

pub(crate) fn bi_numeric(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let n = e.scalar_f64(&gv(a,0)).ok().flatten().unwrap_or(0.0).max(0.0) as usize;
    Ok(RVal::Numeric(vec![Some(0.0); n].into(), Attrs::default()))
}
pub(crate) fn bi_integer(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let n = e.scalar_f64(&gv(a,0)).ok().flatten().unwrap_or(0.0).max(0.0) as usize;
    Ok(RVal::Integer(vec![Some(0); n].into(), Attrs::default()))
}
pub(crate) fn bi_character(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let n = e.scalar_f64(&gv(a,0)).ok().flatten().unwrap_or(0.0).max(0.0) as usize;
    Ok(RVal::Character(vec![Some(Arc::from("")); n].into(), Attrs::default()))
}
pub(crate) fn bi_logical(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let n = e.scalar_f64(&gv(a,0)).ok().flatten().unwrap_or(0.0).max(0.0) as usize;
    Ok(RVal::Logical(vec![Some(false); n].into(), Attrs::default()))
}
pub(crate) fn bi_as_vector(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(match gv(a,0) {
        m @ RVal::Matrix(_) => cells_of(&m),
        RVal::Numeric(v, _) => RVal::Numeric(v, Attrs::default()),
        RVal::Integer(v, _) => RVal::Integer(v, Attrs::default()),
        RVal::Character(v, _) => RVal::Character(v, Attrs::default()),
        RVal::Logical(v, _) => RVal::Logical(v, Attrs::default()),
        other => other,
    })
}
pub(crate) fn bi_as_list(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(match gv(a,0) {
        RVal::List(items, _) => RVal::list(items),
        RVal::DataFrame(df) => RVal::list(df.columns.iter().map(|(n, v)| (Some(n.clone()), v.clone())).collect()),
        other => RVal::list(elements(&other).into_iter().map(|v| (None, v)).collect()),
    })
}
pub(crate) fn bi_is_function(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { Ok(rbool(matches!(gv(a,0), RVal::Closure(_)))) }

/// Operators as first-class functions: `` `+` ``, `` `*` ``, … so they can be
/// passed to `Reduce`/`Map`/`do.call` (idiomatic functional R). Normal
/// `a + b` still goes through `Expr::Binary`, not the registry, so this
/// only affects the backtick-quoted / passed-as-value form.
macro_rules! op_fn {
    ($name:ident, $op:ident) => {
        pub(crate) fn $name(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
            e.binary_op(r2_types::BinOp::$op, &gv(a,0), &gv(a,1))
        }
    };
}
op_fn!(bi_op_add, Add);  op_fn!(bi_op_sub, Sub);  op_fn!(bi_op_mul, Mul);
op_fn!(bi_op_div, Div);  op_fn!(bi_op_pow, Pow);  op_fn!(bi_op_mod, Mod);
op_fn!(bi_op_eq, Eq);    op_fn!(bi_op_ne, Ne);    op_fn!(bi_op_lt, Lt);
op_fn!(bi_op_gt, Gt);    op_fn!(bi_op_le, Le);     op_fn!(bi_op_ge, Ge);

/// Read the `value =` argument of a replacement function as a name vector.
pub(crate) fn setter_names(a: &[EvalArg]) -> Vec<Arc<str>> {
    let val = gn(a, "value").or_else(|| a.iter().filter(|x| x.name.is_none()).nth(1).map(|x| x.value.clone()));
    match val {
        Some(RVal::Character(v, _)) => v.into_iter().map(|x| x.unwrap_or_else(|| Arc::from("NA"))).collect(),
        Some(RVal::Null) => Vec::new(),
        Some(other) => factor_labels(&other).map(|(l, _)| l).unwrap_or_default().into_iter().map(|x| x.unwrap_or_else(|| Arc::from("NA"))).collect(),
        None => Vec::new(),
    }
}

/// `names(x) <- value` — set names on a vector/list/data.frame.
pub(crate) fn bi_names_set(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let names = setter_names(a);
    let kept = (!names.is_empty()).then(|| names.clone());
    Ok(match gv(a, 0) {
        RVal::DataFrame(mut df) => { for (i, c) in df.columns.iter_mut().enumerate() { if let Some(nm) = names.get(i) { c.0 = nm.clone(); } } RVal::DataFrame(df) }
        RVal::List(mut items, at) => { for (i, it) in items.iter_mut().enumerate() { it.0 = names.get(i).cloned(); } RVal::List(items, at) }
        RVal::Numeric(v, mut at)   => { at.names = kept; RVal::Numeric(v, at) }
        RVal::Integer(v, mut at)   => { at.names = kept; RVal::Integer(v, at) }
        RVal::Character(v, mut at) => { at.names = kept; RVal::Character(v, at) }
        RVal::Logical(v, mut at)   => { at.names = kept; RVal::Logical(v, at) }
        other => other,
    })
}

/// `diag(x)` — matrix → its diagonal vector; vector → a diagonal matrix;
/// a single integer k → the k×k identity matrix (R's overloaded `diag`).
/// `diag(x = 1, nrow, ncol)`, as R: a matrix gives its diagonal; one number
/// alone is the size of an identity; otherwise x recycled down the diagonal
/// of an nrow x ncol matrix (nrow defaults to length(x), ncol to nrow).
pub(crate) fn bi_diag(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let m = super::args::match_args("diag", a, &["x", "nrow", "ncol", "names"])?;
    if let Some(RVal::Matrix(mx)) = m.get("x") {
        let n = mx.nrow.min(mx.ncol);
        let d: Vec<Real> = (0..n).map(|i| Some(mx.get(i, i))).collect();
        return Ok(RVal::Numeric(d.into(), Attrs::default()));
    }
    let size = |k: &str| -> Result<Option<usize>, R2Err> {
        match m.get(k) {
            None => Ok(None),
            Some(v) => match v.scalar_f64()? {
                Some(x) if x >= 0.0 => Ok(Some(x as usize)),
                _ => Err(R2Err { msg: format!("invalid '{k}' value (< 0)"), kind: ErrKind::Runtime }),
            },
        }
    };
    let (nrow, ncol) = (size("nrow")?, size("ncol")?);
    let x: Vec<f64> = match m.get("x") {
        Some(v) => v.as_reals()?.into_iter().map(|z| z.unwrap_or(r2_types::na::NA_CELL)).collect(),
        None => vec![1.0],
    };
    let (n, x) = match nrow {
        Some(n) => (n, x),
        // diag(k): the k x k identity
        None if m.get("x").is_some() && x.len() == 1 && ncol.is_none() => (x[0].max(0.0) as usize, vec![1.0]),
        None if m.get("x").is_none() => (1, x),
        None => (x.len(), x),
    };
    let p = ncol.unwrap_or(n);
    let mut data = vec![0.0; n * p];
    if !x.is_empty() {
        for i in 0..n.min(p) { data[i * n + i] = x[i % x.len()]; }
    }
    Ok(RVal::Matrix(Matrix::new(data, n, p)))
}

/// `isTRUE(x)` / `isFALSE(x)` — TRUE only for a length-1, non-NA logical of
/// that value. Common in `if (isTRUE(...))` guards and test code.
pub(crate) fn bi_is_true(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(rbool(matches!(&gv(a,0), RVal::Logical(v,_) if v.as_vec().len()==1 && v.as_vec()[0]==Some(true))))
}
pub(crate) fn bi_is_false(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(rbool(matches!(&gv(a,0), RVal::Logical(v,_) if v.as_vec().len()==1 && v.as_vec()[0]==Some(false))))
}

/// Structural (type-strict) equality for `identical()`.
pub(crate) fn rval_identical(a: &RVal, b: &RVal) -> bool {
    match (a, b) {
        (RVal::Numeric(x,_),   RVal::Numeric(y,_))   => x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| na::same(*a, *b)),
        (RVal::Matrix(x),      RVal::Matrix(y))      => x.nrow == y.nrow && x.ncol == y.ncol
            && x.row_names == y.row_names && x.col_names == y.col_names
            && x.data.iter().zip(y.data.iter()).all(|(a, b)| na::same(na::from_cell(*a), na::from_cell(*b))),
        (RVal::Integer(x,_),   RVal::Integer(y,_))   => x.as_vec() == y.as_vec(),
        (RVal::Character(x,_), RVal::Character(y,_)) => x == y,
        (RVal::Logical(x,_),   RVal::Logical(y,_))   => x.as_vec() == y.as_vec(),
        (RVal::Null,           RVal::Null)           => true,
        (RVal::List(x, _),        RVal::List(y, _))        =>
            x.len()==y.len() && x.iter().zip(y).all(|((n1,v1),(n2,v2))| n1==n2 && rval_identical(v1,v2)),
        _ => false,
    }
}
pub(crate) fn bi_identical(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(rbool(rval_identical(&gv(a,0), &gv(a,1))))
}

/// `all.equal(x, y, tolerance=)` — near-equality. Returns TRUE within
/// tolerance (numeric, relative), else a character difference message —
/// so the idiomatic `isTRUE(all.equal(a, b))` works. Non-numeric falls
/// back to `identical`.
pub(crate) fn bi_all_equal(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let x = gv(a,0); let y = gv(a,1);
    let tol = gn(a, "tolerance").and_then(|v| v.as_reals().ok())
        .and_then(|r| r.first().copied().flatten()).unwrap_or(1.5e-8);
    if let (Ok(xr), Ok(yr)) = (x.as_reals(), y.as_reals()) {
        if xr.len() != yr.len() {
            return Ok(rstr(&format!("Lengths ({}, {}) differ", xr.len(), yr.len())));
        }
        let (mut sumabs, mut sumtarget) = (0.0f64, 0.0f64);
        for (xi, yi) in xr.iter().zip(yr.iter()) {
            match (xi, yi) {
                _ if na::same(*xi, *yi) => sumtarget += xi.filter(|v| v.is_finite()).unwrap_or(0.0).abs(),
                // NA and NaN count as the same missing value here, as in R
                (x, y) if na::is_missing(*x) && na::is_missing(*y) => {}
                (x, y) if na::is_missing(*x) || na::is_missing(*y) => return Ok(rstr("NA mismatch")),
                (Some(xv), Some(yv)) => { sumabs += (xv - yv).abs(); sumtarget += xv.abs(); }
                _ => return Ok(rstr("NA mismatch")),
            }
        }
        let rel = if sumtarget > 0.0 { sumabs / sumtarget } else { sumabs };
        return Ok(if rel <= tol { rbool(true) } else { rstr(&format!("Mean relative difference: {}", rel)) });
    }
    Ok(if rval_identical(&x, &y) { rbool(true) } else { rstr("objects differ") })
}
pub(crate) fn bi_is_list(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { if let RVal::TypeInstance(i) = &gv(a,0) { return Ok(rbool(super::attrs::is_result_object(e, i))); } Ok(rbool(matches!(gv(a,0), RVal::List(_, _) | RVal::DataFrame(_)))) }
pub(crate) fn bi_is_vector(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(rbool(matches!(gv(a,0), RVal::Numeric(..) | RVal::Integer(..) | RVal::Character(..) | RVal::Logical(..))))
}


/// R's `is.numeric`: a double or integer vector or a numeric matrix — but
/// not a `Date`, `POSIXct` or `difftime`, whose `is.numeric` methods say
/// FALSE although they are doubles underneath.
pub(crate) fn bi_is_num(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(rbool(match gv(a,0) {
        RVal::Numeric(_, at) | RVal::Integer(_, at) =>
            !at.classes().iter().any(|c| matches!(c.as_ref(), "Date" | "POSIXct" | "difftime")),
        RVal::Matrix(_) => true,
        _ => false,
    }))
}
pub(crate) fn bi_is_chr(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { Ok(rbool(matches!(gv(a,0), RVal::Character(..)))) }
pub(crate) fn bi_is_lgl(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { Ok(rbool(matches!(gv(a,0), RVal::Logical(..)))) }
/// R's text-to-number for as.numeric/as.integer: decimal, exponent, Inf,
/// NaN, hex (`0x1A`). Anything else, the text "NA" too, is NA and counted, for R's
/// "NAs introduced by coercion" warning.
fn parse_r_numbers(v: &Strs, bad: &mut usize) -> Vec<Real> {
    v.iter().map(|x| {
        let s = x.as_ref()?.trim();
        let (neg, body) = match s.strip_prefix('-') { Some(b) => (true, b), None => (false, s.strip_prefix('+').unwrap_or(s)) };
        let hex = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X"))
            .and_then(|h| u64::from_str_radix(h, 16).ok()).map(|n| n as f64);
        match hex.or_else(|| s.parse::<f64>().ok()) {
            Some(n) => Some(if neg && hex.is_some() { -n } else { n }),
            None => { *bad += 1; None }
        }
    }).collect()
}

fn coercion_warning(e: &mut Engine, bad: usize) {
    if bad > 0 { e.warnings.push("Warning: NAs introduced by coercion".into()); }
}

pub(crate) fn bi_as_num(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    // as.numeric("153") parses the string (NA if not a number), like R.
    if let RVal::Character(v, _) = &gv(a,0) {
        let mut bad = 0;
        let nums = parse_r_numbers(v, &mut bad);
        coercion_warning(e, bad);
        return Ok(RVal::Numeric(nums.into(), Attrs::default()));
    }
    // Columnar fast path: as.numeric(1:n)-style dense integer input
    // converts i32→f64 in one tight loop — no Option boxing either side.
    if let RVal::Integer(v, _) = &gv(a,0) {
        let col = v.columnar();
        if col.is_dense() {
            let out: Vec<f64> = col.values().iter().map(|&x| x as f64).collect();
            return Ok(RVal::Numeric(Reals::from_dense_f64(out), Attrs::default()));
        }
    }
    Ok(RVal::Numeric(e.as_reals(&gv(a,0))?.into(), Attrs::default()))
}
/// `as.single(x)` — coerce to f32 single-precision storage (Phase F.7).
/// Halves memory footprint vs `as.numeric`; arithmetic with `numeric`
/// promotes back to f64.
pub(crate) fn bi_as_single(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let v = a.first().map(|x| x.value.clone()).unwrap_or(RVal::Null);
    let singles = v.as_singles()?;
    Ok(RVal::Single(Singles::new(singles), Attrs::default()))
}
pub(crate) fn bi_is_single(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    Ok(rbool(matches!(gv(a,0), RVal::Single(..))))
}
pub(crate) fn bi_as_chr(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    // A Date / POSIXct stringifies to its formatted calendar form, like R.
    if let Some(at) = attrs_of(&gv(a,0)) {
        if matches!(at.class.as_deref(), Some("Date") | Some("POSIXct") | Some("POSIXt")) {
            return r2_stats::time::bi_format_time(a);
        }
    }
    match &gv(a,0) {
        RVal::Character(v, _) => Ok(RVal::Character(v.clone(), Attrs::default())),
        RVal::Numeric(v, _) => Ok(RVal::Character(v.iter().map(|x| x.map(|n| r2_types::intern(&r2_types::as_character(n)))).collect(), Attrs::default())),
        RVal::Integer(v, _) => Ok(RVal::Character(v.iter().map(|x| x.map(|n| r2_types::intern(&n.to_string()))).collect(), Attrs::default())),
        RVal::Logical(v, _) => Ok(RVal::Character(v.iter().map(|x| x.map(|b| Arc::from(if b { "TRUE" } else { "FALSE" }))).collect(), Attrs::default())),
        RVal::Factor(f) => Ok(RVal::Character(f.codes.iter().map(|c| c.and_then(|i| f.levels.get(i as usize).cloned())).collect(), Attrs::default())),
        _ => Ok(rstr(&val_to_str(&gv(a,0)))),
    }
}
pub(crate) fn bi_as_int(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let RVal::Character(cv, _) = &gv(a,0) {
        let mut bad = 0;
        let nums = parse_r_numbers(cv, &mut bad);
        coercion_warning(e, bad);
        return Ok(integers(e, nums));
    }
    if let v @ RVal::Integer(..) = gv(a, 0) { return Ok(cells_of(&v)); }
    let v = e.as_reals(&gv(a,0))?;
    Ok(integers(e, v))
}

/// Numbers cut to integers, with R's warning for those too large to be one.
fn integers(e: &mut Engine, v: Vec<Real>) -> RVal {
    let out: Vec<Integer> = v.iter().map(|x| na::to_integer(*x)).collect();
    if v.iter().zip(&out).any(|(x, i)| i.is_none() && x.is_some_and(|x| !x.is_nan())) {
        e.warnings.push("Warning: NAs introduced by coercion to integer range".into());
    }
    RVal::Integer(out.into(), Attrs::default())
}
pub(crate) fn bi_strict(e: &mut Engine, _a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { e.mode = ErrorMode::Strict; soutln!("Mode: strict"); Ok(RVal::Null) }
pub(crate) fn bi_lenient(e: &mut Engine, _a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { e.mode = ErrorMode::Lenient; soutln!("Mode: lenient"); Ok(RVal::Null) }
pub(crate) fn bi_search(e: &mut Engine, _a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { for p in e.registry.search_path() { soutln!("{}", p); } Ok(RVal::Null) }

