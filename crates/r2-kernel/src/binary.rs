//! Binary kernel — Phase K.3.

use crate::{SerialBackend, RayonBackend};
use r2_oracle::{Backend, Op, Shape};
use rayon::prelude::*;

// ════════════════════════════════════════════════════════════════════
// Binary kernel — Phase K.3
// ════════════════════════════════════════════════════════════════════
//
// Element-wise vector⊗vector arithmetic. Both inputs must have matching
// length (R-style recycling is the *caller's* responsibility for now —
// recycling lives at a higher layer because it depends on R-syntax
// semantics, not on numerical kernels). NA in either input → NA out.

/// Element-wise binary operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
}

#[inline]
fn apply_binop(op: BinaryOp, a: f64, b: f64) -> f64 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Pow => crate::smath::pow(a, b),
        BinaryOp::Mod => a.rem_euclid(b),
    }
}

pub trait BinaryBackend: Send + Sync {
    fn binary(&self, op: BinaryOp, a: &[Option<f64>], b: &[Option<f64>]) -> Vec<Option<f64>>;
}

impl BinaryBackend for SerialBackend {
    fn binary(&self, op: BinaryOp, a: &[Option<f64>], b: &[Option<f64>]) -> Vec<Option<f64>> {
        debug_assert_eq!(a.len(), b.len(), "binary kernel: length mismatch (caller must recycle)");
        a.iter().zip(b.iter()).map(|(x, y)| match (x, y) {
            (Some(xv), Some(yv)) => Some(apply_binop(op, *xv, *yv)),
            _ => None,
        }).collect()
    }
}

impl BinaryBackend for RayonBackend {
    fn binary(&self, op: BinaryOp, a: &[Option<f64>], b: &[Option<f64>]) -> Vec<Option<f64>> {
        debug_assert_eq!(a.len(), b.len(), "binary kernel: length mismatch (caller must recycle)");
        a.par_iter().zip(b.par_iter()).map(|(x, y)| match (x, y) {
            (Some(xv), Some(yv)) => Some(apply_binop(op, *xv, *yv)),
            _ => None,
        }).collect()
    }
}

/// Element-wise binary dispatcher. Backend chosen by Oracle.
/// Inputs must have equal length — recycling is a higher-layer concern.
pub fn binary(op: BinaryOp, a: &[Option<f64>], b: &[Option<f64>]) -> Vec<Option<f64>> {
    match r2_oracle::dispatch(Op::PerElementMap, Shape::n(a.len())) {
        Backend::Serial => SerialBackend.binary(op, a, b),
        // The Oracle only returns Gpu for matmul, never for these ops;

        // if that ever changes, parallel CPU is the safe equivalent.

        Backend::Gpu | Backend::Rayon => RayonBackend.binary(op, a, b),
    }
}

/// Chunk of a dense parallel binary op: big enough to amortise a task,
/// small enough to spread a 1e6 vector over every core.
const DENSE_BIN_CHUNK: usize = 1 << 15;

/// R's `%%` for doubles: `x - floor(x/y)*y` (the sign follows y).
#[inline]
fn r_mod(x: f64, y: f64) -> f64 { x - (x / y).floor() * y }

fn dense_slice(op: BinaryOp, a: &[f64], b: &[f64], o: &mut [f64]) {
    // one loop per op, so each is branch-free and vectorises
    let it = o.iter_mut().zip(a.iter().zip(b));
    match op {
        BinaryOp::Add => for (o, (x, y)) in it { *o = x + y },
        BinaryOp::Sub => for (o, (x, y)) in it { *o = x - y },
        BinaryOp::Mul => for (o, (x, y)) in it { *o = x * y },
        BinaryOp::Div => for (o, (x, y)) in it { *o = x / y },
        BinaryOp::Pow => crate::smath::pow_slice(a, b, o),
        BinaryOp::Mod => for (o, (x, y)) in it { *o = r_mod(*x, *y) },
    }
}

fn dense_scalar_slice(op: BinaryOp, a: &[f64], s: f64, o: &mut [f64]) {
    let it = o.iter_mut().zip(a);
    match op {
        BinaryOp::Add => for (o, x) in it { *o = x + s },
        BinaryOp::Sub => for (o, x) in it { *o = x - s },
        BinaryOp::Mul => for (o, x) in it { *o = x * s },
        BinaryOp::Div => for (o, x) in it { *o = x / s },
        BinaryOp::Pow => crate::smath::pow_slice(a, &[s], o),
        BinaryOp::Mod => for (o, x) in it { *o = r_mod(*x, s) },
    }
}

/// `a op b` over two dense (NA-free) buffers of equal length, in parallel
/// chunks when the Oracle says so. The output pages are first touched by
/// the workers that fill them, so the fault-in is spread across cores too.
pub fn binary_dense(op: BinaryOp, a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len(), "binary_dense: length mismatch (caller must recycle)");
    let mut out = vec![0.0f64; a.len()];
    match r2_oracle::dispatch(Op::PerElementMap, Shape::n(a.len())) {
        Backend::Serial => dense_slice(op, a, b, &mut out),
        Backend::Gpu | Backend::Rayon => out.par_chunks_mut(DENSE_BIN_CHUNK)
            .zip(a.par_chunks(DENSE_BIN_CHUNK).zip(b.par_chunks(DENSE_BIN_CHUNK)))
            .for_each(|(o, (x, y))| dense_slice(op, x, y, o)),
    }
    out
}

/// `a op s` for a dense buffer and one non-NA number.
pub fn binary_dense_scalar(op: BinaryOp, a: &[f64], s: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; a.len()];
    match r2_oracle::dispatch(Op::PerElementMap, Shape::n(a.len())) {
        Backend::Serial => dense_scalar_slice(op, a, s, &mut out),
        Backend::Gpu | Backend::Rayon => out.par_chunks_mut(DENSE_BIN_CHUNK)
            .zip(a.par_chunks(DENSE_BIN_CHUNK))
            .for_each(|(o, x)| dense_scalar_slice(op, x, s, o)),
    }
    out
}
