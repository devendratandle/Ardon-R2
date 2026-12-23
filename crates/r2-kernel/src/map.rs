//! Element-wise map kernel — Phase K.2.

use crate::{SerialBackend, RayonBackend};
use r2_oracle::{Backend, Op, Shape};
use rayon::prelude::*;

// ════════════════════════════════════════════════════════════════════
// Element-wise map kernel — Phase K.2
// ════════════════════════════════════════════════════════════════════
//
// `MapOp` covers unary functions that produce one output per input.
// NA preserved: `None` in → `None` out at the same index. Domain errors
// (sqrt of negative, log of non-positive) yield `NaN` per IEEE 754;
// builtins decide whether to surface them as warnings.

/// Element-wise unary operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapOp {
    Sqrt,
    Abs,
    Exp,
    Ln,
    Log2,
    Log10,
    Neg,
    // Phase R.M.1 — trig and transcendental ops. NA-aware, IEEE-754 NaN
    // propagation through every operation. Match CRAN R 4.5 behavior:
    // sin/cos/tan accept radians, asin/acos return NaN outside [-1,1].
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Sign,
    Trunc,
    Expm1,
    Log1p,
    // Inverse hyperbolics, exact-at-half-integers trig, psi functions.
    Asinh,
    Acosh,
    Atanh,
    Cospi,
    Sinpi,
    Tanpi,
    Digamma,
    Trigamma,
}

pub trait MapBackend: Send + Sync {
    fn map(&self, op: MapOp, data: &[Option<f64>]) -> Vec<Option<f64>>;
}

#[inline]
fn apply_op(op: MapOp, v: f64) -> f64 {
    match op {
        MapOp::Sqrt  => v.sqrt(),
        MapOp::Abs   => v.abs(),
        MapOp::Exp   => crate::smath::exp(v),
        MapOp::Ln    => crate::smath::ln(v),
        MapOp::Log2  => crate::smath::log2(v),
        MapOp::Log10 => crate::smath::log10(v),
        MapOp::Neg   => -v,
        MapOp::Sin   => crate::smath::sin(v),
        MapOp::Cos   => crate::smath::cos(v),
        MapOp::Tan   => crate::smath::tan(v),
        MapOp::Asin  => crate::smath::asin(v),
        MapOp::Acos  => crate::smath::acos(v),
        MapOp::Atan  => crate::smath::atan(v),
        MapOp::Sinh  => crate::scalar_hyper::sinh(v),
        MapOp::Cosh  => crate::scalar_hyper::cosh(v),
        MapOp::Tanh  => crate::scalar_hyper::tanh(v),
        MapOp::Sign  => if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else if v == 0.0 { 0.0 } else { f64::NAN },
        MapOp::Trunc => v.trunc(),
        MapOp::Expm1 => crate::smath::expm1(v),
        MapOp::Log1p => crate::smath::log1p(v),
        MapOp::Asinh => crate::scalar_math::asinh(v),
        MapOp::Acosh => crate::scalar_math::acosh(v),
        MapOp::Atanh => crate::scalar_math::atanh(v),
        MapOp::Cospi => crate::scalar_math::cospi(v),
        MapOp::Sinpi => crate::scalar_math::sinpi(v),
        MapOp::Tanpi => crate::scalar_math::tanpi(v),
        MapOp::Digamma => crate::scalar_math::digamma(v),
        MapOp::Trigamma => crate::scalar_math::trigamma(v),
    }
}

impl MapBackend for SerialBackend {
    fn map(&self, op: MapOp, data: &[Option<f64>]) -> Vec<Option<f64>> {
        data.iter().map(|x| x.map(|v| apply_op(op, v))).collect()
    }
}

impl MapBackend for RayonBackend {
    fn map(&self, op: MapOp, data: &[Option<f64>]) -> Vec<Option<f64>> {
        data.par_iter().map(|x| x.map(|v| apply_op(op, v))).collect()
    }
}

/// Rows per parallel task in `map_dense`: big enough to amortise a task,
/// small enough to balance six cores on a few million elements.
const DENSE_CHUNK: usize = 1 << 15;

/// One contiguous slice through the scalar op. The vector kernels slot in
/// here per op; everything else is the libm call per element.
fn apply_slice(op: MapOp, x: &[f64], out: &mut [f64]) {
    if crate::vmath::apply(op, x, out) { return; }
    for (o, &v) in out.iter_mut().zip(x) { *o = apply_op(op, v); }
}

/// Element-wise map over a dense `f64` buffer (NA slots hold NaN and stay
/// NaN; the caller keeps the validity bitmap). No `Option` boxing, one
/// output allocation, parallel in chunks when the Oracle says so.
pub fn map_dense(op: MapOp, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    match r2_oracle::dispatch(Op::PerElementMap, Shape::n(x.len())) {
        Backend::Serial => apply_slice(op, x, &mut out),
        Backend::Gpu | Backend::Rayon => out.par_chunks_mut(DENSE_CHUNK)
            .zip(x.par_chunks(DENSE_CHUNK))
            .for_each(|(o, i)| apply_slice(op, i, o)),
    }
    out
}

/// Element-wise `f` over a dense buffer, in parallel chunks when the Oracle
/// says so: for callers whose function is not a `MapOp` (the distribution
/// families' d/p/q functions). Rayon stays in this crate.
pub fn map_dense_fn<F: Fn(f64) -> f64 + Sync>(x: &[f64], f: F) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    let run = |i: &[f64], o: &mut [f64]| for (o, &v) in o.iter_mut().zip(i) { *o = f(v); };
    match r2_oracle::dispatch(Op::PerElementMap, Shape::n(x.len())) {
        Backend::Serial => run(x, &mut out),
        Backend::Gpu | Backend::Rayon => out.par_chunks_mut(DENSE_CHUNK)
            .zip(x.par_chunks(DENSE_CHUNK))
            .for_each(|(o, i)| run(i, o)),
    }
    out
}

/// `f(i, x[i])` over a dense buffer, for a map whose parameters vary with the
/// position. The Oracle picks serial or parallel, as for [`map_dense_fn`].
pub fn map_dense_indexed<F: Fn(usize, f64) -> f64 + Sync>(x: &[f64], f: F) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    let run = |at: usize, i: &[f64], o: &mut [f64]| for (k, (o, &v)) in o.iter_mut().zip(i).enumerate() { *o = f(at + k, v); };
    match r2_oracle::dispatch(Op::PerElementMap, Shape::n(x.len())) {
        Backend::Serial => run(0, x, &mut out),
        Backend::Gpu | Backend::Rayon => out.par_chunks_mut(DENSE_CHUNK)
            .zip(x.par_chunks(DENSE_CHUNK)).enumerate()
            .for_each(|(c, (o, i))| run(c * DENSE_CHUNK, i, o)),
    }
    out
}

/// `atan2(y, x)` over two dense buffers of equal length.
pub fn atan2_dense(y: &[f64], x: &[f64]) -> Vec<f64> {
    assert_eq!(y.len(), x.len());
    let run = |y: &[f64], x: &[f64], o: &mut [f64]| {
        if crate::vmath::atan2(y, x, o) { return; }
        for ((o, &a), &b) in o.iter_mut().zip(y).zip(x) { *o = crate::scalar_hyper::atan2(a, b); }
    };
    let mut out = vec![0.0f64; y.len()];
    match r2_oracle::dispatch(Op::PerElementMap, Shape::n(y.len())) {
        Backend::Serial => run(y, x, &mut out),
        Backend::Gpu | Backend::Rayon => out.par_chunks_mut(DENSE_CHUNK)
            .zip(y.par_chunks(DENSE_CHUNK).zip(x.par_chunks(DENSE_CHUNK)))
            .for_each(|(o, (y, x))| run(y, x, o)),
    }
    out
}

/// Element-wise map dispatcher. Backend chosen by Oracle (Op::PerElementMap).
pub fn map(op: MapOp, data: &[Option<f64>]) -> Vec<Option<f64>> {
    match r2_oracle::dispatch(Op::PerElementMap, Shape::n(data.len())) {
        Backend::Serial => SerialBackend.map(op, data),
        // The Oracle only returns Gpu for matmul, never for these ops;

        // if that ever changes, parallel CPU is the safe equivalent.

        Backend::Gpu | Backend::Rayon => RayonBackend.map(op, data),
    }
}
