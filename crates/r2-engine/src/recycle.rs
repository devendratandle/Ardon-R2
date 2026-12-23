//! R's recycling rules: how two operands of different lengths pair up, when
//! that is an error (matrices, data-frame columns) and when only a warning.

use r2_types::*;

use crate::{err, Engine};

const NOT_A_MULTIPLE: &str = "longer object length is not a multiple of shorter object length";
const ARRAY_OF_ONE: &str = "Recycling array of length 1 in array-vector arithmetic is deprecated.\n  Use c() or as.vector() instead.";

/// The dimensions of a matrix or of a vector that carries them.
enum Dims<'a> { Matrix([usize; 2]), Attr(&'a [usize]) }

impl Dims<'_> {
    fn get(&self) -> &[usize] { match self { Dims::Matrix(d) => d, Dims::Attr(d) => d } }
}

fn dims(v: &RVal) -> Option<Dims<'_>> {
    match v {
        RVal::Matrix(m) => Some(Dims::Matrix([m.nrow, m.ncol])),
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => at.dim.as_deref().map(Dims::Attr),
        _ => None,
    }
}

/// The values of `v` without its dimensions, as R's `c(v)` gives them.
fn without_dims(v: &RVal) -> Result<RVal, R2Err> {
    Ok(match v {
        RVal::Matrix(_) => RVal::Numeric(v.as_reals()?.into(), Attrs::default()),
        RVal::Numeric(x, _) => RVal::Numeric(x.clone(), Attrs::default()),
        RVal::Integer(x, _) => RVal::Integer(x.clone(), Attrs::default()),
        RVal::Logical(x, _) => RVal::Logical(x.clone(), Attrs::default()),
        other => other.clone(),
    })
}

impl Engine {
    /// The length of an elementwise result: the longer operand's, or 0 when
    /// either is empty. When the shorter does not fit a whole number of times
    /// R recycles it all the same and warns; after `strict()` that stops.
    pub(crate) fn recycled_len(&mut self, a: usize, b: usize) -> Result<usize, R2Err> {
        if a == b { return Ok(a); }
        if a == 0 || b == 0 { return Ok(0); }
        let (long, short) = (a.max(b), a.min(b));
        if long % short != 0 {
            if self.mode == ErrorMode::Strict { return err!(Runtime, "{NOT_A_MULTIPLE} ({a} and {b})"); }
            self.warnings.push(format!("Warning: {NOT_A_MULTIPLE}"));
        }
        Ok(long)
    }

    /// The cases of an elementwise operator that its operands' shapes decide:
    /// arrays must agree in every dimension, and no vector may be longer than
    /// the array it is recycled over. `Some` is the finished result (an empty
    /// operand, or a one-element array that arithmetic treats as a number).
    pub(crate) fn shape_rules(&mut self, op: BinOp, lhs: &RVal, rhs: &RVal) -> Result<Option<RVal>, R2Err> {
        let arithmetic = matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow | BinOp::Mod | BinOp::IntDiv);
        let (nl, nr) = (rval_length(lhs), rval_length(rhs));
        let (dl, dr) = (dims(lhs), dims(rhs));
        let (cells, other) = match (&dl, &dr) {
            (Some(a), Some(b)) => {
                if a.get() != b.get() { return err!(Runtime, "non-conformable arrays"); }
                return Ok(None);
            }
            (Some(_), None) => (nl, nr),
            (None, Some(_)) => (nr, nl),
            (None, None) => (usize::MAX, 0),
        };
        // NULL, or an empty vector beside a matrix. Text has its own rules.
        let empty = |v: &RVal, n: usize| n == 0 && dims(v).is_none() && !matches!(v, RVal::Character(..) | RVal::List(..) | RVal::DataFrame(_));
        let plain = |v: &RVal| !matches!(v, RVal::DataFrame(_)) && !(arithmetic && matches!(v, RVal::Character(..)));
        if (empty(lhs, nl) && plain(rhs)) || (empty(rhs, nr) && plain(lhs)) {
            let null = matches!(lhs, RVal::Null) || matches!(rhs, RVal::Null);
            if null || cells != usize::MAX {
                return Ok(Some(if arithmetic { RVal::Numeric(Vec::<Real>::new().into(), Attrs::default()) }
                    else { RVal::Logical(Vec::<Logical>::new().into(), Attrs::default()) }));
            }
        }
        if other > cells {
            if cells == 1 && arithmetic {
                self.warnings.push(format!("Warning: {ARRAY_OF_ONE}"));
                return self.binary_values(op, &without_dims(lhs)?, &without_dims(rhs)?).map(Some);
            }
            return err!(Runtime, "dims [product {cells}] do not match the length of object [{other}]");
        }
        Ok(None)
    }

    /// Inside `tryCatch(warning = )` the first warning raised since `before`
    /// becomes the signal that unwinds to the handler.
    #[inline]
    pub(crate) fn signal_warning(&mut self, before: usize) -> Result<(), R2Err> {
        if self.warn_catch == 0 || self.warnings.len() <= before { return Ok(()); }
        let msg = crate::call::warning_message(&self.warnings[before]);
        self.warnings.truncate(before);
        Err(R2Err { msg, kind: ErrKind::Warning })
    }
}

/// Whether a data-frame column of this kind is recycled to the frame's rows.
pub(crate) fn is_column(v: &RVal) -> bool {
    matches!(v, RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..) | RVal::Character(..) | RVal::Factor(_))
}

/// The elements `idx` of a column, keeping its class (a Date stays a Date).
fn pick(v: &RVal, idx: &[usize]) -> RVal {
    let mut out = take(v, idx);
    if let (RVal::Numeric(_, from) | RVal::Integer(_, from) | RVal::Logical(_, from) | RVal::Character(_, from),
            RVal::Numeric(_, to) | RVal::Integer(_, to) | RVal::Logical(_, to) | RVal::Character(_, to)) = (v, &mut out) {
        to.class = from.class.clone();
        to.custom = from.custom.clone();
    }
    out
}

/// `v` repeated to `n` elements.
pub(crate) fn repeat_to(v: &RVal, n: usize) -> RVal {
    let len = rval_length(v);
    if len == n || len == 0 { return v.clone(); }
    pick(v, &(0..n).map(|i| i % len).collect::<Vec<_>>())
}

/// The `n` elements of `v` from `start`.
pub(crate) fn slice_of(v: &RVal, start: usize, n: usize) -> RVal {
    pick(v, &(start..start + n).collect::<Vec<_>>())
}

/// `val` as a column of `n` rows, as `d$x <- val` stores it: a length that
/// divides the rows is repeated, any other is an error (never a short column).
pub(crate) fn column_of(val: &RVal, n: usize) -> Result<RVal, R2Err> {
    let len = rval_length(val);
    if !is_column(val) || len == n { return Ok(val.clone()); }
    if len == 0 || len > n || n % len != 0 {
        return err!(Runtime, "replacement has {len} {}, data has {n}", if len == 1 { "row" } else { "rows" });
    }
    Ok(repeat_to(val, n))
}
