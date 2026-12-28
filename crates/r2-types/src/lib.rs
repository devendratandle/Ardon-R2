// ═══════════════════════════════════════════════════════════════════════
// r2-types: The R2 Type System
//
// Design principles:
//   - Everything is a vector (scalar = vector of length 1)
//   - NA is compile-time enforced via Option<T>
//   - Text is ALWAYS text (never auto-factor)
//   - TRUE/FALSE/T/F are immutable reserved values
//   - 1-based indexing (user-facing)
//   - One unified `type` system (no S3/S4/R5/R6)
//   - Tensor type in base for ML library support
//   - Matrix type with linear algebra primitives
//   - Expr (AST) and RVal (runtime) are separate
// ═══════════════════════════════════════════════════════════════════════

use std::collections::HashMap;
use std::sync::Arc;

// Phase A — Type inferencer (annotation-only pass, see docs/ARCHITECTURE.md §5).
pub mod infer;

// ── Module layout ────────────────────────────────────────────────────
//
// The type system is large, so it's split into cohesive modules and
// re-exported flat from the crate root — every `r2_types::X` path (and
// the pervasive `use r2_types::*`) is unchanged. `lib.rs` keeps the
// interlinked core: the central value structs (Attrs/Factor/Env/Closure/
// DataFrame/…), `RVal` and its Display/methods, and the `out` sink.
//
//   error    — R2Err / ErrKind + the global interrupt flag
//   columnar — NA-aware element aliases + Reals/Singles/Ints/Logicals
//   matrix   — Matrix (2D + linear algebra)
//   tensor   — Tensor (N-dimensional, ML)
//   expr     — Expr AST + call/arg/operator enums
//   factor   — R's default factor levels (sorted) + level labels
//   sort     — R's orderings: collation, sort/order keys, unique keys
//   replace  — `x[i] <- v`: subscripts, growth, type widening
//   numfmt   — R's formatReal: one common format per numeric vector
pub mod args;
mod error;
mod columnar;
mod matrix;
mod tensor;
mod expr;
mod factor;
mod shape;
mod sort;
pub mod intern;
pub mod na;
mod deparse;
pub use deparse::{deparse, deparse_function};
pub use intern::{intern, intern_string, str_eq, StrIds};
mod replace;
mod numfmt;
mod display;
mod dist_text;
mod env;
mod list_meta;
mod signature;
pub mod out;

pub use error::*;
pub use columnar::*;
pub use matrix::*;
pub use tensor::*;
pub use expr::*;
pub use factor::*;
pub use shape::{array_as_matrix, with_dimnames, numeric_matrix, name_match, cells_of, columns_joined, dim_labels, math1_wrap, shape_of, with_shape, Names, Shape};
pub use sort::*;
pub use replace::*;
pub use numfmt::*;
pub use display::*;
pub use dist_text::dist_square;
pub use env::*;
pub use list_meta::*;
pub use signature::*;

#[derive(Debug, Clone, Default)]
pub struct Attrs {
    pub names: Option<Vec<Arc<str>>>,
    pub dim: Option<Vec<usize>>,
    pub class: Option<Arc<str>>,
    pub custom: HashMap<Arc<str>, RVal>,
}

/// Where a class vector longer than one is kept. `class` holds its first element,
/// which is what R2's own class checks read.
const ALL_CLASSES: &str = ".class";

impl Attrs {
    /// The class attribute, in full.
    pub fn classes(&self) -> Vec<Arc<str>> {
        if let Some(RVal::Character(all, _)) = self.custom.get(ALL_CLASSES) {
            return all.iter().flatten().cloned().collect();
        }
        self.class.iter().cloned().collect()
    }

    /// Replace the class attribute; an empty vector removes it.
    pub fn set_classes(&mut self, classes: Vec<Arc<str>>) {
        self.class = classes.first().cloned();
        if classes.len() > 1 {
            self.custom.insert(Arc::from(ALL_CLASSES), RVal::Character(classes.into_iter().map(Some).collect(), Attrs::default()));
        } else {
            self.custom.remove(ALL_CLASSES);
        }
    }
}

// ── Factor (explicit categorical — never auto-created) ───────────────

#[derive(Debug, Clone)]
pub struct Factor {
    pub codes: Vec<Option<u32>>,
    pub levels: Vec<Arc<str>>,
    pub ordered: bool,
    /// How models code it, when `contrasts(f) <- ` said so.
    pub contrasts: Option<Coding>,
}

/// The contrasts of a factor: a coding function's name, or its matrix with a
/// row for each level.
#[derive(Debug, Clone)]
pub enum Coding { Named(Arc<str>), Matrix(Arc<Matrix>) }

// ── Formula (first-class for statistical modeling) ───────────────────

#[derive(Debug, Clone)]
pub struct Formula {
    pub lhs: Option<Box<FormulaExpr>>,
    pub rhs: Box<FormulaExpr>,
}

#[derive(Debug, Clone)]
pub enum FormulaExpr {
    Var(Arc<str>),
    Intercept,
    Dot,
    Add(Box<FormulaExpr>, Box<FormulaExpr>),
    Remove(Box<FormulaExpr>, Box<FormulaExpr>),
    Interact(Box<FormulaExpr>, Box<FormulaExpr>),
    Cross(Box<FormulaExpr>, Box<FormulaExpr>),
    Group(Box<FormulaExpr>, Box<FormulaExpr>),
    AsIs(Box<FormulaExpr>),
}

// ── R2 Type Definition (the ONE object system) ───────────────────────

#[derive(Debug, Clone)]
pub struct TypeDef {
    pub name: Arc<str>,
    pub fields: Vec<FieldDef>,
    pub parent: Option<Arc<str>>,
}

#[derive(Debug, Clone)]
pub struct FieldDef {
    pub name: Arc<str>,
    pub field_type: FieldType,
    pub default: Option<RVal>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FieldType {
    Numeric, Integer, Character, Logical, Any,
    ListOf(Box<FieldType>),
    TypeRef(Arc<str>),
    Tensor,
    Matrix,
}

#[derive(Debug, Clone)]
pub struct TypeInstance {
    pub type_name: Arc<str>,
    pub fields: HashMap<Arc<str>, RVal>,
}

// ── Closure ──────────────────────────────────────────────────────────

/// Shared, JIT-friendly view of a function body. Using `Arc<Expr>` (rather
/// than `Box<Expr>`) lets the engine use `Arc::as_ptr(&body)` as a stable
/// cache key across Closure clones — needed by the JIT cache (Phase C.2).
#[derive(Debug, Clone)]
pub struct Closure {
    pub params: Vec<Param>,
    pub body: Arc<Expr>,
    pub env: EnvRef,
}

/// What signature a JIT-compiled function was specialized for.
/// (Phase C.2 → Scalar; C.3 → adds Vector1ToScalar; C.4 → adds VectorMap.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitKind {
    /// `(f64, f64, ...) -> f64` — every arg and the return are scalar.
    Scalar,
    /// `(*const f64, i64) -> f64` — one f64 vector in, one scalar out.
    Vector1ToScalar,
    /// `(*const f64, *const f64, i64) -> f64` — TWO same-length f64 vectors in,
    /// one scalar out. Fused binary map-reduce, e.g. `sum(x*w)` (dot product).
    /// Phase J.2.
    Vector2ToScalar,
    /// `(*const f64, *mut f64, i64) -> ()` — element-wise vector → vector.
    /// Caller pre-allocates the output buffer of the same length.
    VectorMap,
    /// `(*const f64, *const f64, *mut f64, i64) -> ()` — element-wise binary
    /// vector ⊗ vector → vector. Both inputs must be same length.
    VectorBinaryMap,
    /// `(*const f64, *const f64, *const f64, *mut f64, i64) -> ()` —
    /// element-wise ternary map: three same-length input vectors → one output.
    /// Used for branchy closures over three columns, e.g. an `ifelse`-shape
    /// `function(c, a, b) if (c > 0) a else b`. Phase C.5.
    VectorTernaryMap,
    /// `(*const f64, *mut f64, i64) -> f64` — Phase J.3 indexed-**store** map:
    /// an imperative loop `for(i in 1:length(x)) y[i] <- f(x[i])` with an
    /// arbitrary (multi-statement) body writing `y[i]` via a real `Store`. The
    /// f64 return is a dummy (the loop yields NULL); the out buffer carries the
    /// result. One input vector.
    IndexedStoreMap1,
    /// `(*const f64, *const f64, *mut f64, i64) -> f64` — two-input indexed
    /// store map, e.g. `for(i in 1:length(x)) y[i] <- x[i] + w[i]`. Phase J.3.
    IndexedStoreMap2,
    /// `(m_ptr, nrow, ncol, v_ptr, out_ptr)` — Phase J.4 matrix state: a
    /// column-major n×p matrix + an n-vector in, a p-vector out. The compiled
    /// body is an iterative kernel with `X %*% b` / `t(X) %*% r` statements
    /// (multi-parameter gradient descent / IRLS-core shape).
    MatVecIterOut,
}

/// Object-safe handle to a JIT-compiled function. Lives in r2-jit (and any
/// future backends); declared here so `r2-engine` can hold one without a
/// direct dependency on `r2-jit`.
// `Send + Sync`: a JIT handle wraps immutable, reentrant native code (a raw
// function pointer kept alive by an owned module). Sharing it across threads
// for *calling* is safe — the code is read-only after finalize and has no
// shared mutable state. Required so `Engine` (which caches handles) can be
// used by parallel workers (Phase P). The concrete impl asserts this via
// `unsafe impl Send + Sync` with the same justification.
pub trait JitHandle: std::fmt::Debug + Send + Sync {
    /// Specialization shape — engine uses this to pick the right call method.
    fn kind(&self) -> JitKind;
    /// Number of formal parameters (in source units, not ABI slots).
    fn arity(&self) -> usize;
    /// Scalar dispatch (Phase C.2). Returns `None` if `kind()` isn't Scalar.
    fn try_call_real(&self, args: &[f64]) -> Option<f64>;
    /// The vector entry points take SLICES and check that every length
    /// agrees before the native code runs, so the pointer/length promise
    /// the JIT'd code depends on is enforced here, once, rather than
    /// re-stated in an `unsafe` block at every call site in the engine.
    /// Each returns `None`/`false` when `kind()` does not match or the
    /// lengths do not.
    ///
    /// Vector1ToScalar dispatch (Phase C.3).
    fn try_call_vec1(&self, _x: &[f64]) -> Option<f64> { None }
    /// Vector2ToScalar dispatch (Phase J.2) — fused binary map-reduce.
    fn try_call_vec2(&self, _a: &[f64], _b: &[f64]) -> Option<f64> { None }
    /// VectorMap dispatch (Phase C.4): `out[i] = f(x[i])`.
    fn try_call_vec_map(&self, _x: &[f64], _out: &mut [f64]) -> bool { false }
    /// VectorBinaryMap dispatch (C.4-full): `out[i] = f(a[i], b[i])`.
    fn try_call_vec_binary(&self, _a: &[f64], _b: &[f64], _out: &mut [f64]) -> bool { false }
    /// VectorTernaryMap dispatch (Phase C.5): `out[i] = f(a[i], b[i], c[i])`.
    fn try_call_vec_ternary(&self, _a: &[f64], _b: &[f64], _c: &[f64], _out: &mut [f64]) -> bool { false }
    /// IndexedStoreMap1 dispatch (Phase J.3).
    fn try_call_ixstore1(&self, _x: &[f64], _out: &mut [f64]) -> bool { false }
    /// IndexedStoreMap2 dispatch (Phase J.3).
    fn try_call_ixstore2(&self, _a: &[f64], _b: &[f64], _out: &mut [f64]) -> bool { false }
    /// MatVecIterOut dispatch (Phase J.4 matrix state): `m` is nrow x ncol
    /// column-major, `v` has nrow elements, `out` has ncol.
    fn try_call_matvec(&self, _m: &[f64], _nrow: usize, _ncol: usize, _v: &[f64], _out: &mut [f64]) -> bool { false }
}

/// EngineCtx — Phase R.2 step 6.
///
/// Trait that domain crates use when they need to call back into the
/// language evaluator (e.g., the apply family invoking a user-supplied
/// closure). r2-engine implements this for `Engine`; domain crates
/// program against the trait so they have no engine dependency.
///
/// Locked decision (§4.7): backwards-compatible — existing engine code
/// keeps using `Engine::call_fn` directly. The trait is a parallel
/// surface for crates outside the engine.
pub trait EngineCtx {
    /// Apply a function value to evaluated arguments.
    fn ctx_call_fn(&mut self, func: &RVal, args: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err>;
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: Arc<str>,
    pub default: Option<Box<Expr>>,
    pub dots: bool,
}

// ── Method (attached to a type) ──────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Method {
    pub name: Arc<str>,
    pub type_name: Arc<str>,
    pub param_name: Arc<str>,
    pub extra_params: Vec<Param>,
    pub body: Box<Expr>,
}

// ── DataFrame ────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct DataFrame {
    pub columns: Vec<(Arc<str>, RVal)>,
    pub row_names: Option<Vec<Arc<str>>>,
}

impl DataFrame {
    pub fn nrow(&self) -> usize { self.columns.first().map_or(0, |(_, col)| rval_length(col)) }
    pub fn ncol(&self) -> usize { self.columns.len() }
    pub fn get_col(&self, name: &str) -> Option<&RVal> {
        self.columns.iter().find(|(n, _)| n.as_ref() == name).map(|(_, v)| v)
    }
}

// ═══════════════════════════════════════════════════════════════════════
// RVal — every R2 runtime value
// ═══════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
pub enum RVal {
    // Atomic vectors
    Numeric(Reals, Attrs),
    /// Single-precision float vector (Phase F.7). Opt-in via `as.single(x)`.
    /// Half the memory of `Numeric`. Arithmetic promotes to `Numeric` (f64)
    /// when mixed; pure Single + Single stays in f32.
    Single(Singles, Attrs),
    Integer(Ints, Attrs),
    Character(Strs, Attrs),
    Logical(Logicals, Attrs),
    Raw(Vec<u8>, Attrs),

    // Compound
    List(Vec<(Option<Arc<str>>, RVal)>, Attrs),
    DataFrame(DataFrame),
    Matrix(Matrix),
    Factor(Factor),
    Tensor(Tensor),

    // Language objects
    Formula(Formula),
    Closure(Closure),
    BuiltinFn(Arc<str>),
    /// A quoted, unevaluated expression — R's LANGSXP/EXPRSXP. Produced by
    /// `quote()`/`parse()`/`body()`; consumed by `eval()`/`deparse()`.
    /// `Arc<Expr>` is how `Closure` already stores its body, so this is a
    /// cheap, shareable handle onto the AST. (Phase L.1.)
    Lang(Arc<Expr>),

    // Type system
    TypeDef(TypeDef),
    TypeInstance(TypeInstance),

    // Special
    Null,
    Env(EnvRef),
}

pub fn rval_length(v: &RVal) -> usize {
    match v {
        RVal::Numeric(v, _) => v.len(),
        RVal::Single(v, _) => v.len(),
        RVal::Integer(v, _) => v.len(),
        RVal::Character(v, _) => v.len(),
        RVal::Logical(v, _) => v.len(),
        RVal::Raw(v, _) => v.len(),
        RVal::List(v, _) => v.len(),
        RVal::DataFrame(df) => df.nrow(),
        RVal::Factor(f) => f.codes.len(),
        RVal::Matrix(m) => m.nrow * m.ncol,
        RVal::Tensor(t) => t.numel(),
        RVal::Null => 0,
        _ => 1,
    }
}

pub fn rnum(x: f64) -> RVal { RVal::Numeric(vec![Some(x)].into(), Attrs::default()) }
pub fn rint(x: i32) -> RVal { RVal::Integer(vec![Some(x)].into(), Attrs::default()) }
pub fn rstr(s: &str) -> RVal { RVal::Character(vec![Some(crate::intern(s))].into(), Attrs::default()) }
pub fn rbool(b: bool) -> RVal { RVal::Logical(vec![Some(b)].into(), Attrs::default()) }
pub fn rna() -> RVal { RVal::Numeric(vec![None].into(), Attrs::default()) }
// Columnar-first: dense f64 slices have no NAs by construction, so build
// the Arrow form directly (tight memcpy); the boxed Vec<Option> view only
// materialises if a caller later asks for &[Real].
pub fn rnums(v: &[f64]) -> RVal { RVal::Numeric(Reals::from_dense_f64(v.to_vec()), Attrs::default()) }
// Columnar-first: dense i32 slices (ranges, indices) have no NAs.
pub fn rints(v: &[i32]) -> RVal { RVal::Integer(Ints::from_dense_i32(v.to_vec()), Attrs::default()) }

impl RVal {
    /// A list with no attributes.
    pub fn list(items: Vec<(Option<Arc<str>>, RVal)>) -> RVal { RVal::List(items, Attrs::default()) }

    pub fn type_name(&self) -> &'static str {
        match self {
            RVal::Numeric(..) => "numeric", RVal::Single(..) => "single",
            RVal::Integer(..) => "integer",
            RVal::Character(..) => "character", RVal::Logical(..) => "logical",
            RVal::Raw(..) => "raw", RVal::List(..) => "list",
            RVal::DataFrame(..) => "data.frame", RVal::Matrix(..) => "matrix",
            RVal::Factor(..) => "factor", RVal::Tensor(..) => "tensor",
            RVal::Formula(..) => "formula", RVal::Closure(..) => "function",
            RVal::Lang(e) if matches!(e.as_ref(), Expr::Binary { op: BinOp::Tilde, .. }) => "formula",
            RVal::Lang(..) => "call",
            RVal::BuiltinFn(..) => "builtin", RVal::TypeDef(..) => "type",
            RVal::TypeInstance(..) => "instance", RVal::Null => "NULL",
            RVal::Env(..) => "environment",
        }
    }

    /// Phase R.1 step 2 — coerce a numeric-ish `RVal` to `Vec<Real>`.
    /// Was a method on Engine (`Engine::as_reals`); moved here because it
    /// doesn't need engine state. Engine still has a thin wrapper for
    /// backward compatibility.
    pub fn as_reals(&self) -> Result<Vec<Real>, R2Err> {
        match self {
            RVal::Numeric(v, _)  => Ok(v.as_vec().clone()),
            // Single promotes to f64 on read (Phase F.7 promotion rule).
            RVal::Single(v, _)   => Ok(v.iter().map(|x| x.map(|n| n as f64)).collect()),
            RVal::Integer(v, _)  => Ok(v.iter().map(|x| x.map(|n| n as f64)).collect()),
            RVal::Logical(v, _)  => Ok(v.iter().map(|x| x.map(|b| if b { 1.0 } else { 0.0 })).collect()),
            RVal::Matrix(m)      => Ok(na::from_cells(&m.data)),
            // `as.numeric(factor)` returns the integer codes (1-based), as in
            // R — needed by manova/aov/etc. to build group design matrices.
            RVal::Factor(f)      => Ok(f.codes.iter().map(|c| c.map(|i| i as f64 + 1.0)).collect()),
            // A list of length-1 numerics flattens to a vector (R's
            // `as.numeric(list(1,2,3))`, and `as.numeric(tapply(...))`).
            RVal::List(items, _) => {
                let mut out = Vec::with_capacity(items.len());
                for (_, v) in items {
                    let r = v.as_reals()?;
                    if r.len() != 1 {
                        return Err(R2Err { msg: "cannot coerce list with non-scalar elements to numeric".into(), kind: ErrKind::Type });
                    }
                    out.push(r[0]);
                }
                Ok(out)
            }
            // Exhaustive on purpose (no `_`): adding a new RVal variant must
            // be a COMPILE error here, not a silent runtime "cannot convert".
            // That is exactly the gap that let factors slip past for so long.
            RVal::Character(..) | RVal::Raw(..) | RVal::DataFrame(..)
            | RVal::Tensor(..) | RVal::Formula(..) | RVal::Closure(..) | RVal::BuiltinFn(..)
            | RVal::Lang(..) | RVal::TypeDef(..) | RVal::TypeInstance(..) | RVal::Null
            | RVal::Env(..) => Err(R2Err {
                msg: format!("cannot convert {} to numeric. If this is a data.frame column, use df$column_name", self.type_name()),
                kind: ErrKind::Type,
            }),
        }
    }

    /// Coerce to `Vec<Single>` (f32). Lossy narrowing from Numeric.
    pub fn as_singles(&self) -> Result<Vec<Single>, R2Err> {
        match self {
            RVal::Single(v, _)   => Ok(v.as_vec().clone()),
            RVal::Numeric(v, _)  => Ok(v.iter().map(|x| x.map(|n| n as f32)).collect()),
            RVal::Integer(v, _)  => Ok(v.iter().map(|x| x.map(|n| n as f32)).collect()),
            RVal::Logical(v, _)  => Ok(v.iter().map(|x| x.map(|b| if b { 1.0_f32 } else { 0.0 })).collect()),
            _ => Err(R2Err {
                msg: format!("cannot convert {} to single", self.type_name()),
                kind: ErrKind::Type,
            }),
        }
    }

    /// Coerce to a `Vec<Logical>`.
    pub fn as_logicals(&self) -> Result<Vec<Logical>, R2Err> {
        match self {
            RVal::Logical(v, _) => Ok(v.as_vec().clone()),
            RVal::Numeric(v, _) => Ok(v.iter().map(|x| x.filter(|n| !n.is_nan()).map(|n| n != 0.0)).collect()),
            RVal::Integer(v, _) => Ok(v.iter().map(|x| x.map(|n| n != 0)).collect()),
            RVal::Matrix(m) => Ok(m.data.iter().map(|&n| (!n.is_nan()).then_some(n != 0.0)).collect()),
            RVal::Null => Ok(Vec::new()),
            _ => Err(R2Err {
                msg: format!("cannot coerce {} to logical", self.type_name()),
                kind: ErrKind::Type,
            }),
        }
    }

    /// Extract the first numeric scalar (NA-aware).
    pub fn scalar_f64(&self) -> Result<Real, R2Err> {
        Ok(self.as_reals()?.into_iter().next().unwrap_or(None))
    }

    /// Iterate an RVal as a sequence of single-element items. Used by
    /// the apply family. Was an Engine method; moved here as an RVal
    /// method since it doesn't need engine state.
    pub fn to_items(&self) -> Result<Vec<RVal>, R2Err> {
        match self {
            RVal::Integer(v, _) => Ok(v.iter().map(|x| RVal::Integer(vec![*x].into(), Attrs::default())).collect()),
            RVal::Numeric(v, _) => Ok(v.iter().map(|x| RVal::Numeric(vec![*x].into(), Attrs::default())).collect()),
            RVal::Character(v, _) => Ok(v.iter().map(|x| RVal::Character(vec![x.clone()].into(), Attrs::default())).collect()),
            RVal::List(v, _) => Ok(v.iter().map(|(_, val)| val.clone()).collect()),
            // A data.frame iterates over its COLUMNS (R's list-like semantics),
            // so lapply/sapply/Map fold over columns, not cells.
            RVal::DataFrame(df) => Ok(df.columns.iter().map(|(_, val)| val.clone()).collect()),
            _ => Err(R2Err {
                msg: format!("cannot iterate over {}", self.type_name()),
                kind: ErrKind::Runtime,
            }),
        }
    }

    /// Phase F.1 — produce a columnar `ColumnarF64` view of any numeric-ish
    /// `RVal`. Materializes by converting (Vec<Option<f64>> → ColumnarF64).
    /// Future F.2+ will store the columnar form directly inside RVal,
    /// making this a zero-copy borrow.
    ///
    /// Returns `None` for non-numeric types (caller falls back to existing
    /// `as_reals` path or errors).
    pub fn to_columnar(&self) -> Option<r2_arrow::ColumnarF64> {
        match self {
            // F.3a: borrow the slice — no Vec clone before walking.
            RVal::Numeric(v, _) => Some(r2_arrow::ColumnarF64::from_option_slice(v)),
            RVal::Integer(v, _) => {
                // Integer → Real conversion still requires one allocation.
                let opts: Vec<Option<f64>> = v.iter().map(|x| x.map(|n| n as f64)).collect();
                Some(r2_arrow::ColumnarF64::from_options(opts))
            }
            RVal::Logical(v, _) => {
                let opts: Vec<Option<f64>> = v.iter().map(|x| x.map(|b| if b { 1.0 } else { 0.0 })).collect();
                Some(r2_arrow::ColumnarF64::from_options(opts))
            }
            RVal::Matrix(m) => {
                // Already contiguous f64: a dense column, unless a cell is NA
                Some(if m.data.iter().any(|&x| na::is_na_cell(x)) { r2_arrow::ColumnarF64::from_options(na::from_cells(&m.data)) }
                    else { r2_arrow::ColumnarF64::from_vec(m.data.to_vec()) })
            }
            _ => None,
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════
// TESTS
// ═══════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matrix_multiply() {
        let a = Matrix::new(vec![1.0, 3.0, 2.0, 4.0], 2, 2); // col-major: [[1,2],[3,4]]
        let b = Matrix::new(vec![5.0, 7.0, 6.0, 8.0], 2, 2);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.nrow, 2);
        assert_eq!(c.ncol, 2);
    }

    #[test]
    fn test_matrix_solve() {
        // 2x + 3y = 8, x + y = 3 → x=1, y=2
        let a = Matrix::new(vec![2.0, 1.0, 3.0, 1.0], 2, 2);
        let b = vec![8.0, 3.0];
        let x = a.solve(&b).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-10);
        assert!((x[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_matrix_transpose() {
        let m = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
        let t = m.transpose();
        assert_eq!(t.nrow, 3);
        assert_eq!(t.ncol, 2);
    }

    #[test]
    fn test_tensor_basic() {
        let t = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        assert_eq!(t.ndim(), 2);
        assert_eq!(t.numel(), 6);
        assert_eq!(t.get(&[0, 0]), 1.0);
        assert_eq!(t.get(&[1, 2]), 6.0);
    }

    #[test]
    fn test_tensor_reshape() {
        let t = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let r = t.reshape(vec![3, 2]).unwrap();
        assert_eq!(r.shape, vec![3, 2]);
        assert_eq!(r.numel(), 6);
    }

    #[test]
    fn test_tensor_relu() {
        let t = Tensor::new(vec![-1.0, 0.0, 1.0, -2.0, 3.0, -0.5], vec![6]);
        let r = t.relu();
        assert_eq!(r.data, vec![0.0, 0.0, 1.0, 0.0, 3.0, 0.0]);
    }

    #[test]
    fn test_tensor_sigmoid() {
        let t = Tensor::new(vec![0.0], vec![1]);
        let s = t.sigmoid();
        assert!((s.data[0] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_tensor_softmax() {
        let t = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]);
        let s = t.softmax();
        assert!((s.sum() - 1.0).abs() < 1e-10);
        assert!(s.data[2] > s.data[1] && s.data[1] > s.data[0]);
    }

    #[test]
    fn test_tensor_matmul() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);
        let c = a.matmul_2d(&b).unwrap();
        assert_eq!(c.shape, vec![2, 2]);
        assert_eq!(c.get(&[0, 0]), 19.0); // 1*5 + 2*7
    }

    #[test]
    fn test_tensor_from_matrix() {
        let m = Matrix::new(vec![1.0, 3.0, 2.0, 4.0], 2, 2); // col-major [[1,2],[3,4]]
        let t = Tensor::from_matrix(&m);
        assert_eq!(t.get(&[0, 0]), 1.0);
        assert_eq!(t.get(&[0, 1]), 2.0);
        assert_eq!(t.get(&[1, 0]), 3.0);
        assert_eq!(t.get(&[1, 1]), 4.0);
    }

    #[test]
    fn test_matrix_crossprod() {
        // X^T * X should be symmetric
        let x = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2);
        let xtx = x.crossprod();
        assert_eq!(xtx.nrow, 2);
        assert_eq!(xtx.ncol, 2);
    }
}

#[cfg(test)]
mod out_tests {
    use super::out;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn routed_output_is_line_buffered_and_captured() {
        let captured: Rc<RefCell<Vec<(String, bool)>>> = Rc::new(RefCell::new(Vec::new()));
        let sink = captured.clone();
        out::set_output_hook(Some(Box::new(move |line: &str, is_err: bool| {
            sink.borrow_mut().push((line.to_string(), is_err));
        })));

        // println-style: one complete line, trailing newline stripped.
        out::rout("Welch Two Sample t-test\n");
        // print-style fragments: joined until the newline flushes them.
        out::rout("mean of x = 4.86");
        out::rout(", mean of y = 6.06\n");
        // error stream carries the is_err flag.
        out::rerr("a warning\n");

        out::set_output_hook(None);

        let got = captured.borrow();
        assert_eq!(got[0], ("Welch Two Sample t-test".to_string(), false));
        assert_eq!(got[1], ("mean of x = 4.86, mean of y = 6.06".to_string(), false));
        assert_eq!(got[2], ("a warning".to_string(), true));
    }
}
