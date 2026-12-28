//! Operators and arithmetic functions on data frames, and what R makes of a
//! factor in an operator. A data frame works column by column: arithmetic
//! gives a data frame, a comparison or a logical operator a logical matrix.

use std::cmp::Ordering;
use std::sync::Arc;

use r2_types::*;

use crate::ops_attrs::op_name;
use crate::recycle::{repeat_to, slice_of, without_dims};
use crate::{err, Engine};

fn is_arithmetic(op: BinOp) -> bool {
    matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow | BinOp::Mod | BinOp::IntDiv)
}

fn is_comparison(op: BinOp) -> bool {
    matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge)
}

/// The other operand, shared out over the columns of a data frame.
enum Side<'a> {
    Frame(&'a DataFrame),
    /// One element per column, recycled.
    List(&'a [(Option<Arc<str>>, RVal)]),
    /// The same value for every column: one number, or one per row.
    Whole(RVal),
    /// Filled column by column, as the cells of a matrix are.
    Cells(RVal),
}

impl Side<'_> {
    fn of(v: &RVal, nrow: usize, ncol: usize) -> Side<'_> {
        match v {
            RVal::DataFrame(d) => Side::Frame(d),
            RVal::List(items, _) if !items.is_empty() => Side::List(items),
            RVal::List(..) | RVal::Null => Side::Whole(RVal::Numeric(Vec::<Real>::new().into(), Attrs::default())),
            _ => match rval_length(v) {
                0 => Side::Whole(v.clone()),
                1 => Side::Whole(without_labels(v)),
                n => {
                    let bare = without_dims(v).unwrap_or_else(|_| v.clone());
                    if n == nrow { Side::Whole(bare) } else { Side::Cells(repeat_to(&bare, nrow * ncol)) }
                }
            },
        }
    }

    fn column(&self, j: usize, nrow: usize) -> RVal {
        match self {
            Side::Frame(d) => d.columns[j].1.clone(),
            Side::List(items) => items[j % items.len()].1.clone(),
            Side::Whole(v) => v.clone(),
            Side::Cells(v) => slice_of(v, j * nrow, nrow),
        }
    }
}

/// `v` without names or dimensions; a class stays (a date plus one day).
fn without_labels(v: &RVal) -> RVal {
    let mut out = match v { RVal::Matrix(_) => without_dims(v).unwrap_or_else(|_| v.clone()), _ => v.clone() };
    if let RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) = &mut out {
        at.names = None;
        at.dim = None;
        at.custom.remove("dimnames");
    }
    out
}

/// Columns of TRUE and FALSE as R's logical matrix, rows named only when the
/// data frame's own rows are.
fn logical_matrix(df: &DataFrame, cells: Vec<Logical>) -> RVal {
    let shape = Shape {
        nrow: df.nrow(), ncol: df.ncol(), rows: df.row_names.clone(),
        cols: if df.columns.is_empty() { None } else { Some(df.columns.iter().map(|(n, _)| n.clone()).collect()) },
    };
    RVal::Logical(cells.into(), shape.attrs())
}

/// `is.na(df)`: a logical matrix, one cell per value.
pub(crate) fn frame_is_na(df: &DataFrame) -> RVal {
    let mut cells: Vec<Logical> = Vec::with_capacity(df.nrow() * df.ncol());
    for (_, col) in &df.columns {
        match col {
            RVal::Numeric(x, _) => cells.extend(x.iter().map(|v| Some(v.is_none_or(|v| v.is_nan())))),
            RVal::Integer(x, _) => cells.extend(x.iter().map(|v| Some(v.is_none()))),
            RVal::Logical(x, _) => cells.extend(x.iter().map(|v| Some(v.is_none()))),
            RVal::Character(x, _) => cells.extend(x.iter().map(|v| Some(v.is_none()))),
            RVal::Factor(f) => cells.extend(f.codes.iter().map(|v| Some(v.is_none()))),
            other => cells.extend(vec![Some(false); rval_length(other)]),
        }
    }
    logical_matrix(df, cells)
}

/// A numeric or logical column without a class: what R's Math and Summary
/// functions take from a data frame.
fn number_like(v: &RVal) -> bool {
    matches!(v, RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) if at.class.is_none())
}

fn is_math(f: &str) -> bool {
    matches!(f, "abs" | "sign" | "sqrt" | "floor" | "ceiling" | "trunc" | "round" | "signif" | "exp" | "log" | "expm1"
        | "log1p" | "log2" | "log10" | "cos" | "sin" | "tan" | "cospi" | "sinpi" | "tanpi" | "acos" | "asin" | "atan"
        | "cosh" | "sinh" | "tanh" | "acosh" | "asinh" | "atanh" | "gamma" | "lgamma" | "digamma" | "trigamma"
        | "cumsum" | "cumprod" | "cummax" | "cummin")
}

impl Engine {
    /// An elementwise operator with a data frame on either side.
    pub(crate) fn frame_op(&mut self, op: BinOp, lhs: &RVal, rhs: &RVal) -> Result<Option<RVal>, R2Err> {
        let df = match (lhs, rhs) { (RVal::DataFrame(d), _) | (_, RVal::DataFrame(d)) => d, _ => return Ok(None) };
        let arithmetic = is_arithmetic(op);
        if !arithmetic && !is_comparison(op) && !matches!(op, BinOp::And | BinOp::Or) { return Ok(None); }
        let (nrow, ncol) = (df.nrow(), df.ncol());
        if let (RVal::DataFrame(a), RVal::DataFrame(b)) = (lhs, rhs) {
            if a.nrow() != b.nrow() || a.ncol() != b.ncol() {
                return err!(Runtime, "'{}' only defined for equally-sized data frames", op_name(op));
            }
        }
        let (l, r) = (Side::of(lhs, nrow, ncol), Side::of(rhs, nrow, ncol));
        let mut columns = Vec::with_capacity(ncol);
        let mut cells: Vec<Logical> = Vec::new();
        for (j, (name, _)) in df.columns.iter().enumerate() {
            let out = self.binary_op(op, &l.column(j, nrow), &r.column(j, nrow))?;
            if arithmetic { columns.push((name.clone(), out)); continue; }
            let RVal::Logical(out, _) = out else { return err!(Runtime, "'{}' did not give logical values", op_name(op)) };
            // a comparison with nothing is unknown in every row
            if j == 0 { cells.reserve_exact(nrow * ncol); }
            if out.is_empty() { cells.resize(cells.len() + nrow, None); } else { cells.extend_from_slice(&out); }
        }
        if !arithmetic { return Ok(Some(logical_matrix(df, cells))); }
        let row_names = match (lhs, rhs) {
            (RVal::DataFrame(a), RVal::DataFrame(b)) => a.row_names.clone().or_else(|| b.row_names.clone()),
            _ => df.row_names.clone(),
        };
        let rows: Vec<usize> = columns.iter().map(|(_, v)| rval_length(v)).collect();
        if let Some(other) = rows.iter().find(|n| **n != rows[0]) {
            return err!(Runtime, "arguments imply differing number of rows: {}, {}", rows[0], other);
        }
        let out = DataFrame { columns, row_names };
        let kept = out.nrow() == nrow;
        Ok(Some(RVal::DataFrame(if kept { out } else { DataFrame { row_names: None, ..out } })))
    }

    /// `-df`, `+df` and `!df`.
    pub(crate) fn frame_unary(&mut self, op: UnOp, df: &DataFrame) -> Result<RVal, R2Err> {
        let mut columns = Vec::with_capacity(df.ncol());
        for (name, col) in &df.columns { columns.push((name.clone(), self.unary_op(op, col)?)); }
        if matches!(op, UnOp::Not) {
            let mut cells = Vec::with_capacity(df.nrow() * df.ncol());
            for (_, c) in &columns { cells.extend(c.as_logicals()?); }
            return Ok(logical_matrix(df, cells));
        }
        Ok(RVal::DataFrame(DataFrame { columns, row_names: df.row_names.clone() }))
    }

    /// R's Math functions on a data frame (`sqrt(df)`, `round(df, 1)`): each
    /// column in turn. Its Summary functions (`sum(df)`, `max(df)`): over
    /// every value. `None` for any other function.
    pub(crate) fn frame_call(&mut self, name: &str, args: &[EvalArg], env: &EnvRef) -> Option<Result<RVal, R2Err>> {
        if is_math(name) {
            let RVal::DataFrame(df) = &args.first()?.value else { return None };
            let odd: Vec<&str> = df.columns.iter().filter(|(_, c)| !number_like(c)).map(|(n, _)| n.as_ref()).collect();
            if !odd.is_empty() {
                return Some(err!(Runtime, "non-numeric-alike variable(s) in data frame: {}", odd.join(", ")));
            }
            let f = RVal::BuiltinFn(Arc::from(name));
            let mut call = args.to_vec();
            let mut columns = Vec::with_capacity(df.ncol());
            for (n, c) in &df.columns {
                call[0].value = c.clone();
                match self.call_fn(&f, &call, env) { Ok(v) => columns.push((n.clone(), v)), Err(e) => return Some(Err(e)) }
            }
            return Some(Ok(RVal::DataFrame(DataFrame { columns, row_names: df.row_names.clone() })));
        }
        if !matches!(name, "sum" | "prod" | "max" | "min" | "range" | "any" | "all") { return None; }
        let mut call = Vec::with_capacity(args.len());
        for a in args {
            let RVal::DataFrame(df) = &a.value else { call.push(a.clone()); continue };
            if !df.columns.iter().all(|(_, c)| number_like(c)) {
                return Some(err!(Runtime, "only defined on a data frame with all numeric-alike variables"));
            }
            for (_, c) in &df.columns { call.push(EvalArg { name: None, value: c.clone() }); }
        }
        Some(self.call_fn(&RVal::BuiltinFn(Arc::from(name)), &call, env))
    }

    /// A factor in an operator: only `==` and `!=` mean something for one
    /// without order, and the comparisons for an ordered one, by the order of
    /// its levels. Everything else is NA with R's warning.
    pub(crate) fn factor_op(&mut self, op: BinOp, lhs: &RVal, rhs: &RVal) -> Result<Option<RVal>, R2Err> {
        let f = match (lhs, rhs) {
            (RVal::Factor(a), RVal::Factor(b)) => if b.ordered && !a.ordered { b } else { a },
            (RVal::Factor(f), _) | (_, RVal::Factor(f)) => f,
            _ => return Ok(None),
        };
        if matches!(op, BinOp::Eq | BinOp::Ne) || !(is_arithmetic(op) || is_comparison(op) || matches!(op, BinOp::And | BinOp::Or)) {
            return Ok(None);
        }
        let (nl, nr) = (rval_length(lhs), rval_length(rhs));
        if !f.ordered || !is_comparison(op) {
            self.warn_factor(op_name(op), f.ordered);
            let n = if nl == 0 || nr == 0 { 0 } else { nl.max(nr) };
            return Ok(Some(RVal::Logical(vec![None; n].into(), Attrs::default())));
        }
        let codes = |v: &RVal| -> Result<Vec<Option<u32>>, R2Err> {
            match v {
                RVal::Factor(g) if g.levels == f.levels => Ok(g.codes.clone()),
                RVal::Factor(_) => err!(Runtime, "level sets of factors are different"),
                other => Ok(factor_labels(other).map(|(l, _)| l).unwrap_or_default().iter()
                    .map(|s| s.as_ref().and_then(|s| f.levels.iter().position(|l| l == s)).map(|k| k as u32)).collect()),
            }
        };
        let (a, b) = (codes(lhs)?, codes(rhs)?);
        let n = self.recycled_len(a.len(), b.len())?;
        let holds = |o: Ordering| match op { BinOp::Lt => o.is_lt(), BinOp::Gt => o.is_gt(), BinOp::Le => o.is_le(), _ => o.is_ge() };
        let out: Vec<Logical> = (0..n).map(|i| Some(holds(a[i % a.len()]?.cmp(&b[i % b.len()]?)))).collect();
        Ok(Some(RVal::Logical(out.into(), Attrs::default())))
    }

    pub(crate) fn warn_factor(&mut self, op: &str, ordered: bool) {
        self.warnings.push(if ordered { format!("Warning: '{op}' is not meaningful for ordered factors") }
            else { format!("Warning: '{op}' not meaningful for factors") });
    }
}

// ── a logical matrix as a subscript ─────────────────────────────────────

/// A logical matrix of the data frame's own shape, as `df > 2` gives.
fn is_mask(df: &DataFrame, idx: &RVal) -> bool {
    matches!(idx, RVal::Logical(..)) && shape_of(idx).is_some_and(|s| s.nrow == df.nrow() && s.ncol == df.ncol())
}

/// `frame_masked` when nothing is missing and every column holds doubles.
fn masked_dense(df: &DataFrame, mask: &[Logical], nrow: usize) -> Option<RVal> {
    if nrow == 0 || mask.iter().any(|m| m.is_none()) { return None; }
    let mut out = Vec::new();
    for ((_, col), part) in df.columns.iter().zip(mask.chunks(nrow)) {
        let RVal::Numeric(x, _) = col else { return None };
        let cells = x.dense_form().filter(|c| c.is_dense())?;
        out.extend(r2_kernel::pick(cells.values(), part));
    }
    Some(RVal::Numeric(Reals::from_dense_f64(out), Attrs::default()))
}

/// `df[mask]`: the cells where it is TRUE, column by column (NA where it is
/// NA): numbers, or text when any column holds text.
pub(crate) fn frame_masked(df: &DataFrame, idx: &RVal) -> Option<RVal> {
    if !is_mask(df, idx) { return None; }
    let RVal::Logical(mask, _) = idx else { return None };
    let nrow = df.nrow();
    if let Some(out) = masked_dense(df, mask, nrow) { return Some(out); }
    let all = |f: fn(&RVal) -> bool| df.columns.iter().all(|(_, c)| f(c));
    let numeric = all(number_like);
    let logical = all(|c| matches!(c, RVal::Logical(..)));
    let (mut nums, mut lgls, mut text) = (Vec::<Real>::new(), Vec::<Logical>::new(), Vec::<Character>::new());
    for (j, (_, col)) in df.columns.iter().enumerate() {
        let part = &mask[j * nrow..(j + 1) * nrow];
        macro_rules! keep { ($out:expr, $vals:expr) => {{
            let vals = $vals;
            $out.extend(part.iter().zip(vals.iter()).filter(|(m, _)| **m != Some(false)).map(|(m, v)| if m.is_some() { v.clone() } else { None }));
        }} }
        if logical { keep!(lgls, col.as_logicals().ok()?) }
        else if numeric { keep!(nums, col.as_reals().ok()?) }
        else { keep!(text, factor_labels(col)?.0) }
    }
    Some(if logical { RVal::Logical(lgls.into(), Attrs::default()) }
        else if numeric { RVal::Numeric(nums.into(), Attrs::default()) }
        else { RVal::Character(text.into(), Attrs::default()) })
}

/// `df[mask] <- val`: one value for every TRUE cell, or one for each, column
/// by column. False when `idx` is not such a mask.
pub(crate) fn assign_masked(df: &mut DataFrame, idx: &RVal, val: &RVal) -> Result<bool, R2Err> {
    if !is_mask(df, idx) { return Ok(false); }
    let RVal::Logical(mask, _) = idx else { return Ok(false) };
    let (nrow, len) = (df.nrow(), rval_length(val));
    let total = mask.iter().filter(|m| **m == Some(true)).count();
    if len != 1 && len != total { return err!(Runtime, "'value' is the wrong length"); }
    let mut used = 0;
    for (j, (_, col)) in df.columns.iter_mut().enumerate() {
        let at: Vec<Real> = mask[j * nrow..(j + 1) * nrow].iter().enumerate()
            .filter(|(_, m)| **m == Some(true)).map(|(i, _)| Some((i + 1) as f64)).collect();
        if at.is_empty() { continue; }
        let n = at.len();
        let part = if len == 1 { val.clone() } else { slice_of(val, used, n) };
        used += n;
        *col = replace_elems(col, &RVal::Numeric(at.into(), Attrs::default()), &part)?;
    }
    Ok(true)
}
