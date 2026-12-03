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
use std::fmt;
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
mod error;
mod columnar;
mod matrix;
mod tensor;
mod expr;
mod factor;
mod sort;
pub mod intern;
pub use intern::{intern, intern_string, str_eq, StrIds};
mod replace;
mod numfmt;

pub use error::*;
pub use columnar::*;
pub use matrix::*;
pub use tensor::*;
pub use expr::*;
pub use factor::*;
pub use sort::*;
pub use replace::*;
pub use numfmt::*;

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
}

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

// ── Environment (lexical scope chain) ────────────────────────────────

pub type EnvRef = Arc<Env>;

/// Environments are R's mutable scope objects: a frame of bindings plus a
/// parent pointer. Interior mutability (RwLock) makes every `EnvRef` a LIVE
/// reference — a closure that captured its defining environment sees (and
/// can mutate, via `<<-`) the same frame on every call. This is what makes
/// stateful closures (counters, accumulators, factories) work like R.
#[derive(Debug)]
pub struct Env {
    pub name: Option<Arc<str>>,
    pub bindings: std::sync::RwLock<HashMap<Arc<str>, RVal>>,
    pub parent: Option<EnvRef>,
    pub locked: bool,
}

impl Clone for Env {
    fn clone(&self) -> Self {
        Env {
            name: self.name.clone(),
            bindings: std::sync::RwLock::new(self.bindings.read().unwrap().clone()),
            parent: self.parent.clone(),
            locked: self.locked,
        }
    }
}

impl Env {
    pub fn new_global() -> EnvRef {
        Arc::new(Env { name: Some(Arc::from(".GlobalEnv")), bindings: std::sync::RwLock::new(HashMap::new()), parent: None, locked: false })
    }
    pub fn new_child(parent: EnvRef, name: Option<&str>) -> EnvRef {
        Arc::new(Env { name: name.map(Arc::from), bindings: std::sync::RwLock::new(HashMap::new()), parent: Some(parent), locked: false })
    }
    /// Walk the scope chain; clone the value out (bindings live behind a lock).
    pub fn lookup(&self, name: &str) -> Option<RVal> {
        if let Some(v) = self.bindings.read().unwrap().get(name) { return Some(v.clone()); }
        self.parent.as_ref().and_then(|p| p.lookup(name))
    }
    /// Bind `name` in THIS frame (R's `<-` inside the owning scope).
    pub fn set(&self, name: Arc<str>, val: RVal) {
        self.bindings.write().unwrap().insert(name, val);
    }
    /// R's `<<-`: rebind where `name` is found in the ENCLOSING chain
    /// (starting at this frame's parent). Returns false if not found —
    /// the caller then binds in the global environment, as R does.
    pub fn set_in_enclosing(&self, name: &Arc<str>, val: &RVal) -> bool {
        let mut cur = self.parent.clone();
        while let Some(e) = cur {
            if e.bindings.read().unwrap().contains_key(name.as_ref()) {
                e.bindings.write().unwrap().insert(name.clone(), val.clone());
                return true;
            }
            cur = e.parent.clone();
        }
        false
    }
    pub fn contains(&self, name: &str) -> bool {
        self.bindings.read().unwrap().contains_key(name)
    }
    pub fn remove(&self, name: &str) -> Option<RVal> {
        self.bindings.write().unwrap().remove(name)
    }
    /// Snapshot of the frame's own names (for ls()/exists()).
    pub fn own_names(&self) -> Vec<Arc<str>> {
        self.bindings.read().unwrap().keys().cloned().collect()
    }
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

/// Deparse an `Expr` back into R source text — the inverse of parsing.
/// Lives here (next to `Expr`) so both `RVal::Lang`'s `Display` and the
/// engine's `deparse()` builtin share one implementation. (Phase L.1;
/// formerly `fmt_expr` in r2-engine/formula.rs.)
pub fn deparse(e: &Expr) -> String {
    match e {
        Expr::Symbol(s) => s.to_string(),
        Expr::NumLit(n) => fmt_num(*n),
        Expr::IntLit(n) => format!("{}", n),
        Expr::StrLit(s) => format!("\"{}\"", s),
        Expr::BoolLit(b) => if *b { "TRUE".into() } else { "FALSE".into() },
        Expr::NaLit => "NA".into(),
        Expr::NullLit => "NULL".into(),
        Expr::Binary { op, lhs, rhs } => {
            let opstr = match op {
                BinOp::Add => "+", BinOp::Sub => "-", BinOp::Mul => "*", BinOp::Div => "/",
                BinOp::Pow => "^", BinOp::Mod => "%%", BinOp::IntDiv => "%/%",
                BinOp::Eq => "==", BinOp::Ne => "!=", BinOp::Lt => "<", BinOp::Gt => ">",
                BinOp::Le => "<=", BinOp::Ge => ">=",
                BinOp::And => "&", BinOp::Or => "|",
                BinOp::AndShort => "&&", BinOp::OrShort => "||",
                BinOp::Tilde => "~", BinOp::MatMul => "%*%",
                BinOp::Colon => ":",
            };
            // R writes `^` and `:` without spaces (`x^2`, `1:3`)
            if matches!(op, BinOp::Pow | BinOp::Colon) {
                format!("{}{}{}", deparse(lhs), opstr, deparse(rhs))
            } else {
                format!("{} {} {}", deparse(lhs), opstr, deparse(rhs))
            }
        }
        Expr::Call { func, args } if matches!(func.as_ref(), Expr::Symbol(s) if s.as_ref() == "(") && args.len() == 1 => {
            format!("({})", deparse(&args[0].value))
        }
        Expr::Call { func, args } => {
            let fname = deparse(func);
            let parts: Vec<String> = args.iter().map(|a| match &a.name {
                Some(n) => format!("{} = {}", n, deparse(&a.value)),
                None => deparse(&a.value),
            }).collect();
            format!("{}({})", fname, parts.join(", "))
        }
        Expr::Dollar { object, field } => format!("{}${}", deparse(object), field),
        Expr::Index { object, indices } => {
            let parts: Vec<String> = indices.iter().map(|i| match i {
                Some(e) => deparse(e),
                None => String::new(),
            }).collect();
            format!("{}[{}]", deparse(object), parts.join(", "))
        }
        _ => "<expr>".into(),
    }
}

thread_local! {
    /// Significant digits `fmt_num` prints: R's `digits`, 7 by default.
    static PRINT_DIGITS: std::cell::Cell<usize> = const { std::cell::Cell::new(7) };
}

/// Run `f` with `fmt_num` printing `digits` significant digits (R's
/// `print(x, digits = n)`), restoring the previous setting afterwards —
/// also on error, so one call cannot leak its digits into the next.
pub fn with_print_digits<R>(digits: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore { fn drop(&mut self) { PRINT_DIGITS.with(|d| d.set(self.0)); } }
    let _restore = Restore(PRINT_DIGITS.with(|d| d.replace(digits.clamp(1, 22))));
    f()
}

/// The significant digits printing uses: 7, or `n` inside `print(x, digits = n)`.
pub fn print_digits() -> usize { PRINT_DIGITS.with(|d| d.get()) }

/// Central numeric formatting: `digits` (7 unless `with_print_digits`)
/// significant digits, scientific for extreme values. At 7 every branch
/// is exactly what it always was.
pub fn fmt_num(n: f64) -> String {
    if n.is_nan() { return "NaN".into(); }
    if n.is_infinite() { return if n > 0.0 { "Inf".into() } else { "-Inf".into() }; }
    if n == 0.0 { return "0".into(); }
    let digits = PRINT_DIGITS.with(|d| d.get());
    let abs = n.abs();
    // the integer-valued test must not swallow digits the caller asked for
    let int_tol = if digits <= 7 { 1e-10 } else { 10f64.powi(-(digits as i32 + 2)) };
    if abs >= 1e15 || (abs < 1e-4 && abs > 0.0) {
        // Scientific notation as R writes it: `digits` significant digits
        // (trailing zeros dropped) and a signed exponent of at least two
        // digits — `3.333333e-09`, `1e+15`. Rust's `{:e}` writes `3.3e-9`,
        // and this used one digit too many as well.
        let s = format!("{:.prec$e}", n, prec = digits - 1);
        if let Some(pos) = s.find('e') {
            let mantissa = s[..pos].trim_end_matches('0').trim_end_matches('.').to_string();
            let e: i32 = s[pos + 1..].parse().unwrap_or(0);
            format!("{}e{}{:02}", mantissa, if e < 0 { '-' } else { '+' }, e.abs())
        } else { s }
    } else if (n - n.round()).abs() < int_tol && abs < 1e12 {
        // Integer-valued float: show without decimals.
        // Bug fix: use `n.round()` not `n as i64` — the latter truncates
        // toward zero so 0.9999999999999998 became "0" instead of "1".
        format!("{}", n.round() as i64)
    } else {
        // Fixed notation: 7 SIGNIFICANT digits like R's default (digits=7),
        // so 0.03177295 keeps all 7 (the old per-magnitude table capped
        // sub-1 values at 7 DECIMALS, silently dropping a digit for
        // leading-zero values like 0.03…).
        let decimals = (digits as i32 - 1 - abs.log10().floor() as i32).clamp(0, 22) as usize;
        let s = format!("{:.prec$}", n, prec = decimals);
        let s = s.trim_end_matches('0');
        let s = s.trim_end_matches('.');
        s.to_string()
    }
}

// ── Display ──────────────────────────────────────────────────────────

/// Attributes the type itself prints or R2 keeps for its own use.
const QUIET_ATTRS: [&str; 10] = ["dnn", "tsp", "index", "index.class", "units", "tzone", "match.length", "dimnames", "levels", ALL_CLASSES];
/// Classes with their own way of printing, so `attr(,"class")` would be noise.
const PRINTING_CLASSES: [&str; 8] = ["Date", "POSIXct", "difftime", "proc_time", "summaryDefault", "table", "ts", "xts"];

/// A list as R prints it: each element under its tag, then a blank line, with the
/// elements of a nested list tagged `$a$b`.
fn list_text(items: &[(Option<Arc<str>>, RVal)], prefix: &str) -> String {
    let mut out = String::new();
    for (i, (name, val)) in items.iter().enumerate() {
        let tag = match name {
            Some(n) if !n.is_empty() => format!("{}${}", prefix, n),
            _ => format!("{}[[{}]]", prefix, i + 1),
        };
        out.push_str(&tag);
        out.push('\n');
        match val {
            RVal::List(sub, at) if !sub.is_empty() && at.class.is_none() && at.custom.is_empty() => out.push_str(&list_text(sub, &tag)),
            other => { out.push_str(&other.to_string()); out.push('\n'); }
        }
        out.push('\n');
    }
    out
}

/// `attr(,"note")` and `attr(,"class")` after a value, as R prints them.
fn write_attributes(v: &RVal, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let at = match v {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Character(_, at) | RVal::Logical(_, at) | RVal::List(_, at) => at,
        _ => return Ok(()),
    };
    let mut keys: Vec<&Arc<str>> = at.custom.keys().filter(|k| !QUIET_ATTRS.contains(&k.as_ref())).collect();
    keys.sort();
    for k in keys { write!(f, "\nattr(,\"{}\")\n{}", k, at.custom[k])?; }
    match &at.class {
        Some(c) if !PRINTING_CLASSES.contains(&c.as_ref()) => {
            let classes = RVal::Character(at.classes().into_iter().map(Some).collect(), Attrs::default());
            write!(f, "\nattr(,\"class\")\n{}", classes)
        }
        _ => Ok(()),
    }
}

impl fmt::Display for RVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_value(f)?;
        write_attributes(self, f)
    }
}

impl RVal {
    fn fmt_value(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(text) = dim_text(self) { return write!(f, "{}", text); }
        if let (RVal::Numeric(_, at), Some(hook)) = (self, CLASS_TEXT.get()) {
            if matches!(at.class.as_deref(), Some("Date" | "POSIXct" | "difftime")) {
                match hook(self) {
                    Some(ClassText::Text(t)) => return write!(f, "{}", t),
                    Some(ClassText::Elements(strs)) => {
                        if let Some(r) = write_named(f, at, &strs) { return r; }
                        return write_vec(f, &strs, |s| s.clone(), false, "Date of length 0");
                    }
                    None => {}
                }
            }
        }
        match self {
            RVal::Numeric(v, at) if v.is_empty() && at.names.is_some() => write!(f, "named numeric(0)"),
            RVal::Integer(v, at) if v.is_empty() && at.names.is_some() => write!(f, "named integer(0)"),
            RVal::Logical(v, at) if v.is_empty() && at.names.is_some() => write!(f, "named logical(0)"),
            RVal::Character(v, at) if v.is_empty() && at.names.is_some() => write!(f, "named character(0)"),
            RVal::Null => write!(f, "NULL"),
            RVal::Numeric(v, attrs) => {
                // system.time(): R prints user / system / elapsed only.
                if attrs.class.as_deref() == Some("proc_time") && v.len() >= 3 {
                    let shown = Attrs { names: Some(vec![Arc::from("user"), Arc::from("system"), Arc::from("elapsed")]), ..Default::default() };
                    let strs: Vec<String> = v[..3].iter().map(|x| x.map_or("NA".into(), |n| format!("{:.3}", n))).collect();
                    if let Some(r) = write_named(f, &shown, &strs) { return r; }
                }
                // logLik(fit): print.logLik's one line.
                if attrs.class.as_deref() == Some("logLik") {
                    let vals: Vec<String> = format_reals(v, print_digits(), 0).into_iter().map(|s| s.trim().to_string()).collect();
                    let df = match attrs.custom.get("df") { Some(RVal::Numeric(d, _)) => d.first().copied().flatten(), _ => None };
                    let df = df.map_or("NA".to_string(), |d| format!("{}", d));
                    return write!(f, "'log Lik.' {} (df={})", vals.join(", "), df);
                }
                // summary(x): 4 significant digits (R: digits - 3), the NA
                // count as a whole number.
                if attrs.class.as_deref() == Some("summaryDefault") && attrs.names.is_some() {
                    let k = v.len().min(6);
                    let mut strs = format_reals(&v[..k], print_digits().saturating_sub(3).max(3), 0);
                    strs.extend(v[k..].iter().map(|x| x.map_or("NA".into(), |n| format!("{}", n as i64))));
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                // One common format for the whole vector, as R prints it.
                let strs = format_reals(v, print_digits(), 0);
                if attrs.names.is_some() {
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                // Already padded to formatReal's common width; trimming would lose the
                // room R keeps for a sign plus a 3-digit exponent on different elements.
                write_vec(f, &strs, |s| s.clone(), false, "numeric(0)")
            }
            RVal::Single(v, _) => {
                // Print like Numeric but with `(single)` annotation
                // after the value list. f32-as-displayed loses precision
                // beyond ~7 digits; the `fmt_num` helper handles that.
                write_vec(f, v, |x| match x { Some(n) => fmt_num(*n as f64), None => "NA".into() }, false, "single(0)")
            }
            RVal::Integer(v, attrs) => {
                if attrs.names.is_some() {
                    let strs: Vec<String> = v.iter().map(|x| match x { Some(n) => format!("{}", n), None => "NA".into() }).collect();
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                write_vec(f, v, |x| match x { Some(n) => format!("{}", n), None => "NA".into() }, false, "integer(0)")
            }
            RVal::Character(v, attrs) => {
                let cell = |x: &Character| match x { Some(s) => format!("\"{}\"", escape_string(s)), None => "NA".into() };
                if attrs.names.is_some() {
                    let strs: Vec<String> = v.iter().map(cell).collect();
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                write_vec(f, v, cell, true, "character(0)")
            }
            RVal::Logical(v, attrs) => {
                let cell = |x: &Logical| match x { Some(true) => "TRUE".into(), Some(false) => "FALSE".into(), None => "NA".into() };
                if attrs.names.is_some() {
                    let strs: Vec<String> = v.iter().map(cell).collect();
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                write_vec(f, v, cell, false, "logical(0)")
            }
            RVal::Tensor(t) => {
                write!(f, "Tensor {:?}", t.shape)?;
                if t.numel() <= 20 {
                    write!(f, " [")?;
                    for (i, v) in t.data.iter().enumerate() {
                        if i > 0 { write!(f, ", ")?; }
                        write!(f, "{}", fmt_num(*v))?;
                    }
                    write!(f, "]")?;
                }
                Ok(())
            }
            RVal::Matrix(m) => {
                let max_rows = m.nrow.min(20);
                // Row labels: names left-aligned to the longest (R), else "[i,]" right-aligned.
                let rn_width = match &m.row_names {
                    Some(rn) => rn.iter().take(max_rows).map(|s| s.chars().count()).max().unwrap_or(0),
                    None => format!("[{},]", max_rows).len(),
                };
                // Compute column widths
                let mut col_widths: Vec<usize> = Vec::new();
                let mut col_headers: Vec<String> = Vec::new();
                // R formats each column as one vector: common decimals per column.
                let mut cells: Vec<Vec<String>> = Vec::with_capacity(m.ncol);
                for c in 0..m.ncol {
                    let header = m.col_names.as_ref().and_then(|cn| cn.get(c)).map(|s| s.to_string()).unwrap_or(format!("[,{}]", c + 1));
                    // A matrix keeps NA as NaN; show it as R shows NA.
                    let col: Vec<Real> = (0..m.nrow).map(|r| { let v = m.get(r, c); if v.is_nan() { None } else { Some(v) } }).collect();
                    let strs: Vec<String> = format_reals(&col, print_digits(), 0).into_iter().take(max_rows)
                        .map(|s| s.trim_start().to_string()).collect();
                    let max_val = strs.iter().map(|s| s.len()).max().unwrap_or(1);
                    col_widths.push(header.len().max(max_val));
                    col_headers.push(header);
                    cells.push(strs);
                }
                // Header
                write!(f, "{:>w$}", "", w = rn_width)?;
                for (c, h) in col_headers.iter().enumerate() { write!(f, " {:>w$}", h, w = col_widths[c])?; }
                writeln!(f)?;
                // Rows
                // Newlines between rows only: the printer ends the last line.
                for r in 0..max_rows {
                    if r > 0 { writeln!(f)?; }
                    let rn = m.row_names.as_ref().and_then(|rn| rn.get(r)).map(|s| s.to_string()).unwrap_or(format!("[{},]", r + 1));
                    if m.row_names.is_some() { write!(f, "{:<w$}", rn, w = rn_width)?; } else { write!(f, "{:>w$}", rn, w = rn_width)?; }
                    for c in 0..m.ncol { write!(f, " {:>w$}", cells[c][r], w = col_widths[c])?; }
                }
                if m.nrow > 20 { write!(f, "\n... ({} more rows)", m.nrow - 20)?; }
                Ok(())
            }
            RVal::DataFrame(df) => {
                let nrow = df.nrow().min(20);
                let ncol = df.columns.len();
                let rn_width = format!("{}", nrow).len().max(1);

                // Compute column widths based on content and header
                let mut col_strs: Vec<Vec<String>> = Vec::new();
                let mut col_widths: Vec<usize> = Vec::new();
                for (name, col) in &df.columns {
                    // A numeric column is one vector to R: common decimals.
                    let elems: Vec<String> = match col {
                        RVal::Numeric(v, _) => format_reals(v, print_digits(), 0).into_iter()
                            .map(|s| s.trim_start().to_string()).collect(),
                        _ => (0..nrow).map(|r| fmt_elem(col, r)).collect(),
                    };
                    let max_elem = elems.iter().map(|s| s.len()).max().unwrap_or(0);
                    let w = name.len().max(max_elem);
                    col_widths.push(w);
                    col_strs.push(elems);
                }

                // Row labels: the row names if set, else 1..n; left-aligned
                // as R prints them.
                let labels: Vec<String> = (0..nrow).map(|r| df.row_names.as_ref()
                    .and_then(|rn| rn.get(r)).map(|s| s.to_string()).unwrap_or_else(|| (r + 1).to_string())).collect();
                let rn_width = labels.iter().map(|l| l.chars().count()).max().unwrap_or(rn_width);

                // Header row (no trailing newline: the printer adds one)
                write!(f, "{:>w$}", "", w = rn_width)?;
                for (i, (name, _)) in df.columns.iter().enumerate() {
                    write!(f, " {:>w$}", name, w = col_widths[i])?;
                }
                // Data rows; strings right-aligned, as print.data.frame does
                for (r, label) in labels.iter().enumerate() {
                    writeln!(f)?;
                    write!(f, "{:<w$}", label, w = rn_width)?;
                    for c in 0..ncol {
                        write!(f, " {:>w$}", col_strs[c][r], w = col_widths[c])?;
                    }
                }
                if df.nrow() > 20 { write!(f, "\n... ({} more rows)", df.nrow() - 20)?; }
                Ok(())
            }
            RVal::TypeInstance(inst) => {
                if inst.type_name.as_ref() == "qr" {
                    for name in ["qr", "rank", "qraux", "pivot"] {
                        if let Some(v) = inst.fields.get(name) { write!(f, "${}\n{}\n\n", name, v)?; }
                    }
                    return write!(f, "attr(,\"class\")\n[1] \"qr\"");
                }
                // A result that carries its report (a hypothesis test: the
                // engine keeps the text the test produced on the result
                // instead of printing it when the test RUNS) displays as
                // that report — so it appears when the result is printed or
                // auto-printed, and `res$p.value` alone shows only the number.
                if let Some(RVal::Character(lines, _)) = inst.fields.get(".report") {
                    let text: String = lines.iter().flatten().map(|s| s.as_ref()).collect();
                    return write!(f, "{}", text.strip_suffix('\n').unwrap_or(&text));
                }
                match inst.type_name.as_ref() {
                    "lm" | "glm" => {
                        writeln!(f, "\nCall: {}(formula)\n", inst.type_name)?;
                        writeln!(f, "Coefficients:")?;
                        if let Some(coefs) = inst.fields.get("coefficients") {
                            write!(f, "{}", coefs)?;
                        }
                        Ok(())
                    }
                    "rpart" | "rf" | "kmeans" | "prcomp" | "naive.bayes" | "gbm" | "cv" | "confusion" | "aov" | "anova" | "cor.test" | "shapiro.test" | "wilcox.test" | "fisher.test" | "htest" => {
                        write!(f, "<{} model>", inst.type_name)
                    }
                    _ => {
                        // User-defined types: show fields
                        writeln!(f, "<{}>", inst.type_name)?;
                        for (k, v) in &inst.fields { writeln!(f, "  ${}: {}", k, v)?; }
                        Ok(())
                    }
                }
            }
            RVal::List(items, _) => {
                if items.is_empty() { return write!(f, "list()"); }
                // The caller ends the line, which makes the last blank one.
                let text = list_text(items, "");
                write!(f, "{}", text.strip_suffix('\n').unwrap_or(&text))
            }
            RVal::Factor(fct) => {
                let display_vals: Vec<String> = fct.codes.iter().map(|c| match c {
                    Some(idx) => fct.levels.get(*idx as usize).map(|s| s.to_string()).unwrap_or("NA".into()),
                    None => "<NA>".into(),
                }).collect();
                write_vec(f, &display_vals, |s| s.clone(), true, "factor(0)")?;
                write!(f, "\nLevels: {}", fct.levels.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(if fct.ordered { " < " } else { " " }))
            }
            RVal::BuiltinFn(name) => {
                let sig = builtin_signature(name);
                write!(f, "{}", sig)
            }
            RVal::Closure(cls) => {
                let params: Vec<String> = cls.params.iter().map(|p| {
                    if p.dots { "...".into() }
                    else if p.default.is_some() { format!("{} = <default>", p.name) }
                    else { p.name.to_string() }
                }).collect();
                write!(f, "function({})\n{{\n    <user-defined>\n}}", params.join(", "))
            }
            // A quoted expression prints as its deparsed source (R's behaviour).
            RVal::Lang(e) => write!(f, "{}", deparse(e)),
            _ => write!(f, "<{}>", self.type_name()),
        }
    }
}

/// A string as R's `print` shows it inside quotes (`encodeString`):
/// backslash, the quote and control characters escaped, so
/// "C:\\Users" prints with its backslashes doubled and a newline stays on
/// one line as `\n`. `cat` writes the raw text.
pub fn escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\x07' => out.push_str("\\a"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\x0b' => out.push_str("\\v"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\{:03o}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// A named vector as R prints it: every field right-aligned to ONE common
/// width (the widest name or value) and followed by a space, names over
/// values, wrapped to 80 columns. A `table` first prints its dimnames
/// header line (the variable name, or empty).
fn write_named(f: &mut fmt::Formatter, attrs: &Attrs, strs: &[String]) -> Option<fmt::Result> {
    let names = attrs.names.as_ref().filter(|n| n.len() == strs.len() && !n.is_empty())?;
    Some((|| {
        if attrs.class.as_deref() == Some("table") {
            let dnn = match attrs.custom.get("dnn") { Some(RVal::Character(d, _)) => d.first().cloned().flatten(), _ => None };
            writeln!(f, "{}", dnn.as_deref().unwrap_or(""))?;
        }
        let w = names.iter().map(|n| n.chars().count()).chain(strs.iter().map(|s| s.chars().count())).max().unwrap_or(0);
        let per_line = (80 / (w + 1)).max(1);
        for (k, start) in (0..strs.len()).step_by(per_line).enumerate() {
            if k > 0 { writeln!(f)?; }
            let end = (start + per_line).min(strs.len());
            for n in &names[start..end] { write!(f, "{:>w$} ", n, w = w)?; }
            writeln!(f)?;
            for s in &strs[start..end] { write!(f, "{:>w$} ", s, w = w)?; }
        }
        Ok(())
    })())
}

/// How a date, a date-time or a time difference prints. The calendar lives in
/// r2-stats, so the engine installs the formatter (`set_class_text`).
pub enum ClassText {
    /// One string per element, laid out as a vector.
    Elements(Vec<String>),
    /// The whole printed form ("Time difference of 5 days").
    Text(String),
}

static CLASS_TEXT: std::sync::OnceLock<fn(&RVal) -> Option<ClassText>> = std::sync::OnceLock::new();

/// Install the formatter for dates, date-times and time differences. The
/// first one installed stays.
pub fn set_class_text(f: fn(&RVal) -> Option<ClassText>) { let _ = CLASS_TEXT.set(f); }

/// A two-way table as R prints one: the column variable's name over the
/// column labels, the row variable's name heading the row labels, which are
/// indented two spaces and left-aligned; counts right-aligned per column.
fn table_text(v: &RVal, nrow: usize, ncol: usize, dn: &[(Option<Arc<str>>, RVal)]) -> String {
    let labels = |k: usize| -> Vec<String> {
        match dn.get(k).map(|x| &x.1) {
            Some(RVal::Character(s, _)) => s.iter().map(|x| x.as_deref().unwrap_or("NA").to_string()).collect(),
            _ => Vec::new(),
        }
    };
    let name = |k: usize| dn.get(k).and_then(|x| x.0.as_deref()).unwrap_or("").to_string();
    let (rows, cols) = (labels(0), labels(1));
    let cells: Vec<String> = match v.as_reals() {
        Ok(x) => x.iter().map(|c| c.map(fmt_num).unwrap_or_else(|| "NA".into())).collect(),
        Err(_) => return String::new(),
    };
    let w = rows.iter().map(|r| r.len() + 2).max().unwrap_or(2).max(name(0).len());
    // the counts share one width, a column widens only for a longer label
    let cell_w = cells.iter().map(|c| c.len()).max().unwrap_or(0);
    let widths: Vec<usize> = (0..ncol).map(|j| cols.get(j).map_or(0, |c| c.len()).max(cell_w)).collect();
    let mut out = format!("{:w$}{}", "", name(1), w = w);
    out.push_str(&format!("\n{:<w$}", name(0), w = w));
    for (j, cw) in widths.iter().enumerate() { out.push_str(&format!(" {:>cw$}", cols.get(j).map_or("", |c| c.as_str()), cw = cw)); }
    for i in 0..nrow {
        out.push_str(&format!("\n{:<w$}", format!("  {}", rows.get(i).map_or("", |r| r.as_str())), w = w));
        for (j, cw) in widths.iter().enumerate() { out.push_str(&format!(" {:>cw$}", cells[j * nrow + i], cw = cw)); }
    }
    out
}

/// An atomic vector with two dimensions, as R prints a matrix. Numbers go
/// through `Matrix`'s own printing; logical and text cells are laid out here.
fn dim_text(v: &RVal) -> Option<String> {
    let at = match v {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => at,
        _ => return None,
    };
    let (nrow, ncol) = match at.dim.as_deref() { Some(&[r, c]) => (r, c), _ => return None };
    if nrow * ncol != rval_length(v) { return None; }
    if let (Some("table"), Some(RVal::List(dn, _))) = (at.class.as_deref(), at.custom.get("dimnames")) {
        return Some(table_text(v, nrow, ncol, dn));
    }
    let (cells, left): (Vec<String>, bool) = match v {
        RVal::Numeric(..) | RVal::Integer(..) => {
            let data = v.as_reals().ok()?.iter().map(|x| x.unwrap_or(f64::NAN)).collect();
            return Some(RVal::Matrix(Matrix::new(data, nrow, ncol)).to_string());
        }
        RVal::Logical(x, _) => (x.iter().map(|b| match b { Some(true) => "TRUE".into(), Some(false) => "FALSE".into(), None => "NA".into() }).collect(), false),
        RVal::Character(x, _) => (x.iter().map(|s| match s { Some(s) => format!("\"{}\"", escape_string(s)), None => "NA".into() }).collect(), true),
        _ => return None,
    };
    let label_w = format!("[{},]", nrow).len();
    let mut out = format!("{:w$}", "", w = label_w);
    let widths: Vec<usize> = (0..ncol).map(|j| {
        let head = format!("[,{}]", j + 1).len();
        cells[j * nrow..(j + 1) * nrow].iter().map(|c| c.len()).max().unwrap_or(0).max(head)
    }).collect();
    for (j, w) in widths.iter().enumerate() {
        let head = format!("[,{}]", j + 1);
        if left { out.push_str(&format!(" {:<w$}", head, w = w)); } else { out.push_str(&format!(" {:>w$}", head, w = w)); }
    }
    for i in 0..nrow {
        out.push_str(&format!("\n{:>w$}", format!("[{},]", i + 1), w = label_w));
        for (j, w) in widths.iter().enumerate() {
            let c = &cells[j * nrow + i];
            if left { out.push_str(&format!(" {:<w$}", c, w = w)); } else { out.push_str(&format!(" {:>w$}", c, w = w)); }
        }
    }
    Some(out)
}

/// An unnamed vector as R's print.default writes it: every element padded
/// to one common width (text left-aligned, numbers right-aligned), the
/// `[k]` labels right-aligned to the widest label, as many elements per
/// line as fit in 80 columns. `empty` is what a length-0 vector prints
/// (`numeric(0)`, `character(0)`, ...).
fn write_vec<T>(f: &mut fmt::Formatter, v: &[T], fmt_fn: impl Fn(&T) -> String, left: bool, empty: &str) -> fmt::Result {
    if v.is_empty() { return write!(f, "{}", empty); }
    let strs: Vec<String> = v.iter().map(&fmt_fn).collect();
    let w = strs.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    let label_w = format!("[{}]", strs.len()).len();
    let per_line = ((80 - label_w.min(79)) / (w + 1)).max(1);
    for (k, start) in (0..strs.len()).step_by(per_line).enumerate() {
        if k > 0 { writeln!(f)?; }
        write!(f, "{:>lw$}", format!("[{}]", start + 1), lw = label_w)?;
        for s in &strs[start..(start + per_line).min(strs.len())] {
            if left { write!(f, " {:<w$}", s, w = w)?; } else { write!(f, " {:>w$}", s, w = w)?; }
        }
    }
    Ok(())
}

fn fmt_elem(col: &RVal, row: usize) -> String {
    match col {
        RVal::Numeric(v, _) => v.get(row).map(|x| match x { Some(n) => fmt_num(*n), None => "NA".into() }).unwrap_or_default(),
        RVal::Integer(v, _) => v.get(row).map(|x| match x { Some(n) => format!("{}", n), None => "NA".into() }).unwrap_or_default(),
        RVal::Character(v, _) => v.get(row).map(|x| match x { Some(s) => s.to_string(), None => "NA".into() }).unwrap_or_default(),
        RVal::Logical(v, _) => v.get(row).map(|x| match x { Some(true) => "TRUE".into(), Some(false) => "FALSE".into(), None => "NA".into() }).unwrap_or_default(),
        // a factor cell prints its level, as R's print.data.frame does
        RVal::Factor(fc) => fc.codes.get(row).map(|c| c.and_then(|i| fc.levels.get(i as usize))
            .map(|s| s.to_string()).unwrap_or_else(|| "<NA>".into())).unwrap_or_default(),
        _ => "?".into(),
    }
}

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
            RVal::Matrix(m)      => Ok(m.data.iter().map(|x| if x.is_nan() { None } else { Some(*x) }).collect()),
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
            RVal::Numeric(v, _) => Ok(v.iter().map(|x| x.map(|n| n != 0.0)).collect()),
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
                // Already contiguous f64; treat as dense column. NaN entries
                // are *valid values* in Matrix (same as r2-engine convention).
                Some(r2_arrow::ColumnarF64::from_vec(m.data.to_vec()))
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

/// Return R2-style function signature for built-in functions
pub fn builtin_signature(name: &str) -> String {
    let sig = match name {
        // Statistics
        "lm" => "function(formula, data, subset, weights, na.action,\n    method = \"qr\", model = TRUE, x = FALSE, y = FALSE)\n{\n    # Linear regression via normal equations: beta = (X'X)^-1 X'y\n    # Returns: coefficients, residuals, fitted.values, r.squared,\n    #          adj.r.squared, sigma, std.errors, t.values, p.values\n    .Built-in\n}",
        "glm" => "function(formula, data, family = \"gaussian\", subset, weights)\n{\n    # Generalized linear model (binomial, poisson, gaussian)\n    # Uses IRLS (Iteratively Reweighted Least Squares)\n    # Returns: coefficients, deviance, fitted.values\n    .Built-in\n}",
        "t.test" => "function(x, y = NULL, mu = 0, alternative = \"two.sided\",\n    conf.level = 0.95, paired = FALSE)\n{\n    # Student's t-test (one-sample, two-sample, paired)\n    # Returns: statistic, p.value, conf.int, estimate\n    .Built-in\n}",
        "chisq.test" => "function(x, p = NULL, correct = TRUE)\n{\n    # Chi-squared test\n    # x = vector: goodness-of-fit test\n    # x = matrix: test of independence\n    # correct: Yates' continuity correction for 2x2 tables\n    # Returns: statistic, p.value, parameter (df)\n    .Built-in\n}",
        "aov" => "function(formula, data)\n{\n    # One-way Analysis of Variance\n    # Tests if group means differ significantly\n    # Returns: f.statistic, p.value, ss.between, ss.within\n    .Built-in\n}",
        "anova" => "function(model)\n{\n    # ANOVA table for lm/glm model\n    # Shows: Df, Sum Sq, Mean Sq, F value, Pr(>F)\n    .Built-in\n}",
        "cor.test" => "function(x, y, method = \"pearson\")\n{\n    # Test if correlation is significantly different from zero\n    # Returns: estimate (r), statistic (t), p.value, df\n    .Built-in\n}",
        "shapiro.test" => "function(x)\n{\n    # Shapiro-Wilk test for normality\n    # H0: data is normally distributed\n    # Returns: statistic (W), p.value\n    .Built-in\n}",
        "wilcox.test" => "function(x, y = NULL, mu = 0, alternative = \"two.sided\")\n{\n    # Wilcoxon rank-sum (2-sample) or signed-rank (1-sample) test\n    # Non-parametric alternative to t.test\n    # Returns: statistic, p.value\n    .Built-in\n}",
        "fisher.test" => "function(x)\n{\n    # Fisher's exact test for 2x2 contingency tables\n    # Returns: p.value, estimate (odds ratio)\n    .Built-in\n}",
        // ML
        "rpart" => "function(formula, data, max_depth = 5, min_samples = 5,\n    type = \"auto\")\n{\n    # Decision tree (CART)\n    # Auto-detects classification vs regression\n    # Returns: predictions, tree structure\n    .Built-in\n}",
        "rf" => "function(formula, data, ntrees = 100, max_depth = 10,\n    type = \"classification\")\n{\n    # Random forest (bootstrap aggregation of decision trees)\n    # Returns: predictions, feature importance\n    .Built-in\n}",
        "gbm" => "function(formula, data, ntrees = 100, learning_rate = 0.1,\n    max_depth = 3, subsample = 0.8, loss = \"squared\")\n{\n    # Gradient boosted trees (XGBoost-style)\n    # loss: \"squared\", \"logistic\", \"huber\"\n    # Returns: predictions, importance, train.loss\n    .Built-in\n}",
        "kmeans" => "function(x, centers, iter.max = 100)\n{\n    # K-means clustering\n    # Returns: cluster, centers, withinss, totss, size\n    .Built-in\n}",
        "knn" => "function(train, test, labels, k = 3)\n{\n    # K-nearest neighbors classification\n    # Returns: predicted class labels\n    .Built-in\n}",
        "prcomp" => "function(x, center = TRUE, scale. = FALSE)\n{\n    # Principal Component Analysis\n    # Returns: sdev, eigenvalues, prop.variance\n    .Built-in\n}",
        "naive.bayes" => "function(x, y)\n{\n    # Gaussian Naive Bayes classifier\n    # Returns: classes, priors, means, vars\n    .Built-in\n}",
        // Data
        "read.csv" => "function(file, header = TRUE, sep = \",\")\n{\n    # Read CSV file into data.frame\n    # Handles: quoted fields, NA values, type inference\n    .Built-in\n}",
        "write.csv" => "function(x, file)\n{\n    # Write data.frame to CSV file\n    .Built-in\n}",
        "filter" => "function(df, mask)\n{\n    # Keep rows where mask is TRUE\n    .Built-in\n}",
        "select" => "function(df, ...)\n{\n    # Keep only named columns\n    .Built-in\n}",
        "mutate" => "function(df, ...)\n{\n    # Add or modify columns (named arguments)\n    .Built-in\n}",
        "summary" => "function(object, ...)\n{\n    # Summary statistics — auto-dispatches by class:\n    # numeric:    Min, 1Q, Median, Mean, 3Q, Max\n    # data.frame: per-column summary\n    # lm/glm:     coefficients, std.errors, t, p, R2, F\n    # rpart/rf/gbm: model-specific summary\n    # kmeans:     cluster sizes, within-SS\n    .Built-in\n}",
        "plot" => "function(x, y = NULL, main = \"\", xlab = \"\", ylab = \"\",\n    col = \"steelblue\")\n{\n    # Scatter plot (SVG output)\n    # Auto-dispatches: lm->residuals, gbm->loss curve\n    .Built-in\n}",
        // Core
        "mean" => "function(x, na.rm = FALSE)\n{\n    # Arithmetic mean\n    .Built-in\n}",
        "sd" => "function(x, na.rm = FALSE)\n{\n    # Standard deviation (n-1 denominator)\n    .Built-in\n}",
        "var" => "function(x, na.rm = FALSE)\n{\n    # Variance (n-1 denominator)\n    .Built-in\n}",
        "cor" => "function(x, y)\n{\n    # Pearson correlation coefficient\n    .Built-in\n}",
        "c" => "function(...)\n{\n    # Combine values into a vector\n    .Built-in\n}",
        "print" => "function(x, ...)\n{\n    # Print value to console\n    .Built-in\n}",
        "cat" => "function(..., sep = \" \")\n{\n    # Concatenate and print\n    .Built-in\n}",
        "paste" => "function(..., sep = \" \")\n{\n    # Concatenate strings with separator\n    .Built-in\n}",
        "length" => "function(x)\n{\n    # Length of vector/list\n    .Built-in\n}",
        "head" => "function(x, n = 6)\n{\n    # First n elements/rows\n    .Built-in\n}",
        "tail" => "function(x, n = 6)\n{\n    # Last n elements/rows\n    .Built-in\n}",
        "data.frame" => "function(...)\n{\n    # Create data frame from named vectors\n    .Built-in\n}",
        "matrix" => "function(data, nrow, ncol, byrow = FALSE)\n{\n    # Create matrix (column-major by default)\n    .Built-in\n}",
        _ => return format!("function(...)\n{{\n    .Built-in(\"{}\")\n}}", name),
    };
    sig.to_string()
}

// ═══════════════════════════════════════════════════════════════════════
// List-dispatch metadata — Phase L (auto-parallel over heterogeneous lists)
// ═══════════════════════════════════════════════════════════════════════
//
// A `list(a=..., b=...)` in R is a labeled heterogeneous container. When
// such a list is passed to an apply-family function (`lapply`/`sapply`),
// the natural parallelism axis is **across components** — each
// component's processing is an independent unit. R2's Oracle can pick
// Serial vs Rayon for this fork-join based on the aggregate work of the
// components.
//
// `ListMeta` is a lightweight snapshot of the per-component shape used
// by Oracle. Built on demand (not embedded in `RVal::List`, so legacy
// callers see no change in the type). Computed in one O(n) pass over
// the components — n is typically <10 so this is cheap.

/// Per-component shape information extracted from `RVal::List`.
#[derive(Debug, Clone)]
pub struct ComponentInfo {
    /// Component label, if named (`list(a = ...)`); `None` for positional.
    pub name: Option<Arc<str>>,
    /// The component's RVal variant as a stable string tag.
    /// Used by Oracle and apply-family to decide processing strategy.
    pub kind: &'static str,
    /// Length: vector size, df nrow, matrix nrow * ncol, etc.
    /// Sub-list length is 1 by convention (don't recurse — Oracle treats
    /// nested lists as one work unit and re-enters at apply time).
    pub len: usize,
}

/// Aggregate metadata over a list's components. Built via `list_meta()`.
#[derive(Debug, Clone)]
pub struct ListMeta {
    /// Per-component info, same order as the list.
    pub components: Vec<ComponentInfo>,
    /// Sum of component lengths — what Oracle uses for the parallel
    /// threshold check (a list of [1M numeric + 100 char] has aggregate
    /// work dominated by the big numeric component).
    pub total_work: usize,
    /// `Some(kind)` when every component shares the same RVal variant;
    /// `None` otherwise. Lets future passes specialize code (e.g. fuse
    /// per-component math when all numeric) without a runtime check.
    pub homogeneous_kind: Option<&'static str>,
}

/// Build a `ListMeta` snapshot for a list's components.
///
/// O(n_components) — typically n < 10 so the cost is negligible vs the
/// dispatch decision it enables.
pub fn list_meta(items: &[(Option<Arc<str>>, RVal)]) -> ListMeta {
    let mut components = Vec::with_capacity(items.len());
    let mut total_work = 0usize;
    let mut first_kind: Option<&'static str> = None;
    let mut homogeneous = true;
    for (name, val) in items {
        let kind = val.type_name();
        let len = match val {
            RVal::Numeric(v, _)   => v.len_fast(),
            RVal::Integer(v, _)   => v.len(),
            RVal::Logical(v, _)   => v.len(),
            RVal::Character(v, _) => v.len(),
            RVal::Raw(v, _)       => v.len(),
            RVal::List(v, _)         => v.len(),
            RVal::Matrix(m)       => m.nrow.saturating_mul(m.ncol),
            RVal::DataFrame(df)   => df.nrow().saturating_mul(df.ncol()),
            _ => 1,
        };
        match first_kind {
            None => first_kind = Some(kind),
            Some(k) if k != kind => homogeneous = false,
            _ => {}
        }
        total_work = total_work.saturating_add(len);
        components.push(ComponentInfo { name: name.clone(), kind, len });
    }
    ListMeta {
        components,
        total_work,
        homogeneous_kind: if homogeneous { first_kind } else { None },
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Routed console output
//
// Compute crates (r2-stats, …) print formatted results but cannot reach
// the engine's OutputSink. They emit through this thread-local hook
// instead of writing straight to stdout, so a frontend can capture the
// output:
//   * GUI  — installs a hook forwarding each line to its ConsoleBuffer
//            (otherwise the output is lost: a windowed app has no console).
//   * CLI  — leaves the hook unset → falls back to stdout / stderr.
//
// Output is line-buffered: text is accumulated and only *complete* lines
// (split on '\n') are dispatched, each WITHOUT the trailing newline —
// matching `ConsoleBuffer::push_output` and correctly reassembling
// piecewise `print!` + `println!` sequences (e.g. table rows).
// ═══════════════════════════════════════════════════════════════════════
pub mod out {
    use std::cell::RefCell;

    thread_local! {
        static HOOK: RefCell<Option<Box<dyn FnMut(&str, bool)>>> = RefCell::new(None);
        static LINEBUF: RefCell<String> = RefCell::new(String::new());
    }

    /// Install (or clear, with `None`) the per-thread output hook. The
    /// closure receives one complete line (no trailing newline) and a
    /// flag: `true` = error stream, `false` = standard output.
    pub fn set_output_hook(hook: Option<Box<dyn FnMut(&str, bool)>>) {
        HOOK.with(|h| *h.borrow_mut() = hook);
    }

    fn dispatch(line: &str, is_err: bool) {
        HOOK.with(|h| {
            let mut slot = h.borrow_mut();
            if let Some(f) = slot.as_mut() {
                f(line, is_err);
            } else if is_err {
                eprintln!("{}", line);
            } else {
                println!("{}", line);
            }
        });
    }

    thread_local! {
        /// Open captures, innermost last: while one is open, standard
        /// output goes into it instead of to the console.
        static CAPTURE: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    /// Run `f` with its standard output collected instead of printed, and
    /// return that text with `f`'s result. Nested captures each get their
    /// own text; error output is never captured.
    pub fn capture<R>(f: impl FnOnce() -> R) -> (R, String) {
        CAPTURE.with(|c| c.borrow_mut().push(String::new()));
        // pop even if `f` panics, so one failure cannot swallow later output
        struct Pop;
        impl Drop for Pop { fn drop(&mut self) { CAPTURE.with(|c| { c.borrow_mut().pop(); }); } }
        let guard = Pop;
        let r = f();
        let text = CAPTURE.with(|c| c.borrow_mut().last_mut().map(std::mem::take).unwrap_or_default());
        drop(guard);
        (r, text)
    }

    fn write_routed(s: &str, is_err: bool) {
        if !is_err {
            let captured = CAPTURE.with(|c| {
                let mut c = c.borrow_mut();
                match c.last_mut() { Some(buf) => { buf.push_str(s); true } None => false }
            });
            if captured { return; }
        }
        LINEBUF.with(|lb| {
            let mut buf = lb.borrow_mut();
            buf.push_str(s);
            while let Some(pos) = buf.find('\n') {
                let line: String = buf[..pos].to_string();
                buf.drain(..=pos);
                dispatch(&line, is_err);
            }
        });
    }

    /// Emit what is still buffered without a newline: a script that ends in
    /// `cat("x")`, or a REPL line before the next prompt. Without this the
    /// last partial line was never printed.
    pub fn flush() {
        let rest = LINEBUF.with(|lb| std::mem::take(&mut *lb.borrow_mut()));
        if rest.is_empty() { return; }
        HOOK.with(|h| {
            let mut slot = h.borrow_mut();
            if let Some(f) = slot.as_mut() { f(&rest, false); }
            else { print!("{rest}"); let _ = std::io::Write::flush(&mut std::io::stdout()); }
        });
    }

    /// Emit standard output through the routed sink (line-buffered).
    pub fn rout(s: &str) { write_routed(s, false); }
    /// Emit error output through the routed sink (line-buffered).
    pub fn rerr(s: &str) { write_routed(s, true); }

    thread_local! {
        static CLEAR_HOOK: RefCell<Option<Box<dyn FnMut()>>> = RefCell::new(None);
        static VIEW_HOOK: RefCell<Option<Box<dyn FnMut(&str, &super::RVal)>>> = RefCell::new(None);
    }

    /// Install (or clear) the per-thread `View()` hook. The GUI installs one
    /// that opens its data viewer; without one `View()` prints the value.
    pub fn set_view_hook(hook: Option<Box<dyn FnMut(&str, &super::RVal)>>) {
        VIEW_HOOK.with(|h| *h.borrow_mut() = hook);
    }

    /// Hand `val` to the installed `View()` hook under `title`. False when
    /// no hook is installed (a terminal), so the caller prints instead.
    pub fn request_view(title: &str, val: &super::RVal) -> bool {
        VIEW_HOOK.with(|h| match h.borrow_mut().as_mut() {
            Some(f) => { f(title, val); true }
            None => false,
        })
    }

    /// Install (or clear) the per-thread "clear console" hook. The GUI
    /// installs one that empties its `ConsoleBuffer`; the CLI leaves it
    /// unset and falls back to an ANSI clear-screen sequence.
    pub fn set_clear_hook(hook: Option<Box<dyn FnMut()>>) {
        CLEAR_HOOK.with(|h| *h.borrow_mut() = hook);
    }

    /// Clear the console — invoked by the `clear()` / `cls()` builtin.
    /// Routes to the installed hook (GUI buffer); otherwise emits the
    /// ANSI "clear screen + scrollback + home" sequence for terminals.
    pub fn request_clear() {
        CLEAR_HOOK.with(|h| {
            let mut slot = h.borrow_mut();
            if let Some(f) = slot.as_mut() {
                f();
            } else {
                // \x1b[2J clear screen, \x1b[3J scrollback, \x1b[H home.
                print!("\x1b[2J\x1b[3J\x1b[H");
                use std::io::Write;
                let _ = std::io::stdout().flush();
            }
        });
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
