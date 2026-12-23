//! Comparisons of numbers and the elementwise `&` and `|`: which storage each
//! operand has, recycling, and the call into `r2_kernel::compare`.
//! Text and factors compare by label, in `ops.rs`.

use std::borrow::Cow;

use r2_kernel::{compare, compare_scalar, mask_missing, CompareOp};
use r2_types::*;

use crate::Engine;

/// An operand's cells where they lie. The second field of the dense forms is
/// the validity bitmap, present when some value is missing.
enum View<'a> {
    Dense(&'a [f64], Option<&'a [u8]>),
    DenseInt(&'a [i32], Option<&'a [u8]>),
    Real(Cow<'a, [Real]>),
    Int(&'a [Integer]),
    Logical(&'a [Logical]),
}

impl<'a> View<'a> {
    fn of(v: &'a RVal) -> Result<View<'a>, R2Err> {
        Ok(match v {
            RVal::Matrix(m) => View::Dense(&m.data, None),
            RVal::Numeric(x, _) => match x.dense_form() {
                Some(c) => View::Dense(c.values(), c.valid_bits().filter(|_| !c.is_dense())),
                None => View::Real(Cow::Borrowed(x)),
            },
            RVal::Integer(x, _) => match x.dense_form() {
                Some(c) => View::DenseInt(c.values(), c.valid_bits().filter(|_| !c.is_dense())),
                None => View::Int(x),
            },
            RVal::Logical(x, _) => View::Logical(x),
            other => View::Real(Cow::Owned(other.as_reals()?)),
        })
    }

    fn len(&self) -> usize {
        match self {
            View::Dense(x, _) => x.len(), View::DenseInt(x, _) => x.len(), View::Real(x) => x.len(),
            View::Int(x) => x.len(), View::Logical(x) => x.len(),
        }
    }

    fn bits(&self) -> Option<&'a [u8]> {
        match self { View::Dense(_, b) | View::DenseInt(_, b) => *b, _ => None }
    }

    /// The first `n` cells as doubles, recycled; NaN is missing. The bitmap
    /// is applied here.
    fn doubles(&self, n: usize) -> Cow<'_, [f64]> {
        use r2_kernel::Cell;
        if let View::Dense(x, None) = self { if x.len() == n { return Cow::Borrowed(x); } }
        let mut own: Vec<f64> = match self {
            View::Dense(x, _) => x.to_vec(),
            View::DenseInt(x, _) => x.iter().map(|v| v.num()).collect(),
            View::Real(x) => x.iter().map(|v| v.num()).collect(),
            View::Int(x) => x.iter().map(|v| v.num()).collect(),
            View::Logical(x) => x.iter().map(|v| v.num()).collect(),
        };
        if let Some(bits) = self.bits() {
            for (i, v) in own.iter_mut().enumerate() { if (bits[i / 8] >> (i % 8)) & 1 == 0 { *v = f64::NAN; } }
        }
        if own.len() != n { own = own.iter().copied().cycle().take(n).collect(); }
        Cow::Owned(own)
    }

    fn against(&self, op: CompareOp, s: f64) -> Vec<Logical> {
        let mut out = match self {
            View::Dense(x, _) => compare_scalar(op, x, s),
            View::DenseInt(x, _) => compare_scalar(op, x, s),
            View::Real(x) => compare_scalar(op, x, s),
            View::Int(x) => compare_scalar(op, x, s),
            View::Logical(x) => compare_scalar(op, x, s),
        };
        if let Some(bits) = self.bits() { mask_missing(&mut out, bits); }
        out
    }
}

/// The kernel's name for a comparison operator.
fn compare_op(op: BinOp) -> Option<CompareOp> {
    Some(match op {
        BinOp::Eq => CompareOp::Eq, BinOp::Ne => CompareOp::Ne, BinOp::Lt => CompareOp::Lt,
        BinOp::Gt => CompareOp::Gt, BinOp::Le => CompareOp::Le, BinOp::Ge => CompareOp::Ge,
        _ => return None,
    })
}

/// The operator with its sides exchanged: `2 < x` is `x > 2`.
fn swapped(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Lt => CompareOp::Gt, CompareOp::Gt => CompareOp::Lt,
        CompareOp::Le => CompareOp::Ge, CompareOp::Ge => CompareOp::Le,
        same => same,
    }
}

fn logicals(v: &RVal) -> Result<Cow<'_, [Logical]>, R2Err> {
    Ok(match v { RVal::Logical(x, _) => Cow::Borrowed(x), other => Cow::Owned(other.as_logicals()?) })
}

fn bare(out: Vec<Logical>) -> RVal { RVal::Logical(out.into(), Attrs::default()) }

impl Engine {
    /// `lhs op rhs` for numbers; `None` when `op` is not a comparison.
    pub(crate) fn compare_numbers(&mut self, op: BinOp, lhs: &RVal, rhs: &RVal) -> Result<Option<RVal>, R2Err> {
        let Some(op) = compare_op(op) else { return Ok(None) };
        let (l, r) = (View::of(lhs)?, View::of(rhs)?);
        let n = self.recycled_len(l.len(), r.len())?;
        if n == 0 { return Ok(Some(bare(Vec::new()))); }
        if r.len() == 1 { return Ok(Some(bare(l.against(op, r.doubles(1)[0])))); }
        if l.len() == 1 { return Ok(Some(bare(r.against(swapped(op), l.doubles(1)[0])))); }
        if let (View::DenseInt(a, None), View::DenseInt(b, None)) = (&l, &r) {
            if a.len() == b.len() { return Ok(Some(bare(compare(op, a, b)))); }
        }
        Ok(Some(bare(compare(op, &l.doubles(n), &r.doubles(n)))))
    }

    /// The elementwise `&` and `|`.
    pub(crate) fn logic_elementwise(&mut self, or: bool, lhs: &RVal, rhs: &RVal) -> Result<RVal, R2Err> {
        let (l, r) = (logicals(lhs)?, logicals(rhs)?);
        let n = self.recycled_len(l.len(), r.len())?;
        if n == 0 { return Ok(bare(Vec::new())); }
        let fill = |v: Cow<'_, [Logical]>| -> Vec<Logical> { v.iter().copied().cycle().take(n).collect() };
        Ok(bare(match (l.len() == n, r.len() == n) {
            (true, true) => r2_kernel::logic(or, &l, &r),
            (true, false) => r2_kernel::logic(or, &l, &fill(r)),
            _ => r2_kernel::logic(or, &fill(l), &r),
        }))
    }
}
