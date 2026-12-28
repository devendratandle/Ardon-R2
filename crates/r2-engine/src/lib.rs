// Builtin function names mirror R's exact identifiers (`Sys.time`,
// `colMeans`, `rowSums`, …). The Rust function names follow the R
// names so the registration site is grep-friendly; the snake_case
// lint is silenced crate-wide rather than scattered per item.
#![allow(non_snake_case)]

// R2 Engine — layered namespace resolution for proper function masking
// Both <- and = work for assignment (user's choice)
//
// Resolution order (top wins):
//   1. User-defined functions in global environment
//   2. Last loaded addon package
//   3. ... earlier addon packages ...
//   4. Base libraries (stats, graphics, utils, base)
//   5. CORE primitives (IMMUTABLE — addons CANNOT mask these)
//
// pkg::func() bypasses resolution — goes direct to package namespace.
// detach(pkg) removes layer — everything below is naturally restored.

use r2_types::*;
use std::collections::HashMap;
use std::sync::Arc;
use rayon::prelude::*;

pub type BuiltinFn = fn(&mut Engine, &[EvalArg], &EnvRef) -> Result<RVal, R2Err>;

// Builtin shims grouped by domain. See `src/builtins/mod.rs`. The
// `use ::*` line brings each shim into the same scope as a bare
// `bi_plot` / `bi_hist` etc. so the registration tables below don't
// need a `builtins::graphics::` prefix.
// ── Routed output macros ─────────────────────────────────────────────
// Drop-in stdout-macro replacements that send formatted builtin output
// (str, summary, data-frame printing, package + mode messages, …)
// through the GUI/CLI-capturable sink (r2_types::out) instead of the raw
// process console — a windowed GUI has none. Defined before the module
// declarations so the builtin submodules can use them.
macro_rules! soutln {
    () => { $crate::__rout("\n") };
    ($($arg:tt)*) => { $crate::__rout(&format!("{}\n", format_args!($($arg)*))) };
}
macro_rules! sout {
    ($($arg:tt)*) => { $crate::__rout(&format!("{}", format_args!($($arg)*))) };
}
#[allow(unused_macros)]
macro_rules! serrln {
    () => { $crate::__rerr("\n") };
    ($($arg:tt)*) => { $crate::__rerr(&format!("{}\n", format_args!($($arg)*))) };
}
#[doc(hidden)]
pub fn __rout(s: &str) { r2_types::out::rout(s); }
#[doc(hidden)]
#[allow(dead_code)]
pub fn __rerr(s: &str) { r2_types::out::rerr(s); }

mod builtins;
use builtins::cells::*;
use builtins::core::*;
use builtins::math_extra::*;
use builtins::env_access::*;
use builtins::numerics::*;
use builtins::optim_r::*;
use builtins::nlminb_r::*;
use builtins::functional_r::*;
use builtins::unlist_r::*;
use builtins::data_apply::*;
use builtins::sys_models::*;
use builtins::ml_data::*;
use builtins::{matrix_ops::*, memory_gpu::*, parallel::*, on_disk::*};
use builtins::qr::*;
use builtins::attrs::*;
use builtins::help::*;
use builtins::session::*;
use builtins::internal::*;
use builtins::llm::*;
use builtins::llm_train::*;
use builtins::llm_inspect::*;
use builtins::data::*;
use builtins::graphics::*;
use builtins::io::*;
use builtins::ml::*;
use builtins::stats::*;
use crate::builtins::vectors::*;
use builtins::strings::*;
use builtins::lang::*;
use builtins::coerce::*;
use builtins::{attr_access::*, describe::*, frames::*, special_maths::*};
use builtins::summary::*;

// PackageLayer / PackageTier / FunctionRegistry moved to `registry.rs`.
mod registry;
mod registry_tables;
mod packages;
mod ops;
mod ops_compare;    // comparisons of numbers, `&` and `|`
mod ops_attrs;  // what operators carry besides values: names, dim, date arithmetic
mod recycle;        // operand lengths and shapes: what recycles, warns or stops
mod ops_frame;      // operators on data frames and factors
mod eval;
mod indexing;
mod assign;
mod fusion;
mod formula_eval;
mod formula_call;  // lm(y ~ x, data = df) and friends: the formula interface
mod special_forms; // NSE calls intercepted before argument evaluation
mod s3;            // UseMethod, NextMethod, and methods for builtins and operators
mod call;          // call_fn: builtins, closures, type constructors
mod lazy;          // lazy expression parameters, capture.output
mod jit_call;      // the compiled fast path of a closure call
use packages::*;
pub use registry::{FunctionRegistry, PackageLayer, PackageTier};

pub mod membudget;
pub mod policy;
pub use policy::Policy;

/// The PRODUCT version (`r2.exe` / `R2Gui.exe`), set once by the frontend
/// from its own `CARGO_PKG_VERSION`. The engine crate has its own, unrelated
/// version number, and `version()` used to print that — so the binary said
/// 0.1.1 while every Cargo.toml, the installer and the README said 0.4.0.
static PRODUCT_VERSION: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// Record the product version. Call once from `main`; later calls are ignored.
pub fn set_product_version(v: &'static str) { let _ = PRODUCT_VERSION.set(v); }

/// The product version if a frontend set one, else this crate's.
pub fn product_version() -> &'static str {
    PRODUCT_VERSION.get().copied().unwrap_or(env!("CARGO_PKG_VERSION"))
}

// Formula-walking helpers (Error(...) splitter for repeated measures,
// (1|group) random-intercept splitter, Expr→source deparser).
mod formula;  // deparse + Error()/(1|g) splitters; used by eval.rs & formula_eval.rs

// ── Engine ───────────────────────────────────────────────────────────

pub struct Engine {
    pub global_env: EnvRef,
    /// Capability policy — checked at builtin dispatch (see policy.rs).
    pub policy: Policy,
    pub mode: ErrorMode,
    /// R's visibility: whether the value the last evaluation produced should
    /// auto-print at the top level. Assignments, loops, `invisible()`,
    /// `print()` and friends clear it; a function call leaves whatever its
    /// body's last expression left. The consoles read it after each
    /// top-level statement (`r2_console::should_autoprint`).
    pub visible: bool,
    pub registry: FunctionRegistry,
    pub lib_paths: Vec<String>,                              // where to find packages on disk
    pub installed: HashMap<String, InstalledPkgInfo>,         // discovered packages
    types: HashMap<Arc<str>, TypeDef>,
    methods: HashMap<(Arc<str>, Arc<str>), Method>,
    pub(crate) warnings: Vec<String>,
    /// Active `tryCatch(..., warning = )` handlers: while above zero, a
    /// warning raised by a builtin unwinds as `ErrKind::Warning` (call.rs).
    pub(crate) warn_catch: usize,
    /// Depth of `suppressMessages(...)` calls being evaluated; `message()`
    /// prints nothing while it is above zero.
    pub(crate) quiet_messages: u32,
    /// Call-frame stack: one live environment per active function call.
    /// Frames are real `Env`s (interior-mutable), so a closure defined in a
    /// frame captures it by reference and `<<-` mutates the ORIGINAL frame —
    /// R's environment semantics. The stack tracks call depth and the
    /// current write target; lookup goes through the env chain.
    frames: Vec<EnvRef>,
    /// JIT cache keyed by closure body's Arc pointer (Phase C.2).
    /// Value is `None` when compilation has been tried and rejected,
    /// `Some(handle)` when a callable specialization exists.
    // Keyed by the closure body's Arc pointer. The value RETAINS a clone of
    // that `Arc<Expr>` so the address cannot be freed and recycled by a
    // different anonymous closure — without this, short-lived anon closures
    // (e.g. repeated `Reduce`/`Map`/`sapply` calls) could collide on a reused
    // pointer and run the WRONG compiled body.
    jit_cache: HashMap<usize, (Arc<Expr>, Option<jit_call::Compiled>)>,
    /// Master switch — disabled via env `R2_JIT=0`. Default on.
    jit_enabled: bool,
    /// Call frames for NSE (Phase L.3): pushed ONLY when calling a closure
    /// whose body uses substitute/match.call/sys.call (see `call_cache`).
    /// `substitute`/`match.call`/`sys.call` read the top frame. Empty for
    /// the overwhelmingly common non-NSE call — zero hot-path cost.
    nse_stack: Vec<NseFrame>,
    /// Per closure body, keyed by `Arc::as_ptr(&closure.body)` with the Arc
    /// retained against pointer reuse: NSE gate, lazy parameters, default
    /// stand-ins (lazy.rs `call_info`).
    pub(crate) call_cache: lazy::CallCache,
    /// The visibility a forced promise left, for capture.output (lazy.rs).
    pub(crate) forced_visible: Option<bool>,
    /// Promises being forced, (frame, name): R's recursive-default guard.
    pub(crate) forcing: Vec<(usize, Arc<str>)>,
    /// Names of functions that could be S3 methods (`print.money`), so a
    /// builtin or an operator looks for one only when one could exist.
    pub(crate) s3_names: std::collections::HashSet<Arc<str>>,
    /// The dispatches in progress, for `NextMethod` and `.Generic`.
    pub(crate) s3_stack: Vec<s3::S3Call>,
}

/// One NSE call frame (Phase L.3). Captures the UNEVALUATED call so that
/// `substitute`/`match.call`/`sys.call` can recover the caller's
/// expressions — R's eager-model stand-in for promises.
pub(crate) struct NseFrame {
    /// The `Expr::Call` that invoked the closure (func + unevaluated args).
    pub(crate) call: Arc<Expr>,
    /// The called closure's formals — for R-style arg→param matching.
    pub(crate) params: Vec<r2_types::Param>,
    /// The evaluated arguments of the call, which `UseMethod` passes on.
    pub(crate) args: Vec<EvalArg>,
}

/// Does this expression define or return a closure anywhere? Used to keep
/// the numeric JIT away from functions that build/return functions (which it
/// cannot represent). Conservative: also true for inline `function(...)`
/// passed to sapply/Reduce/etc. — those aren't numeric hot loops either.
fn body_defines_closure(e: &Expr) -> bool {
    match e {
        Expr::FuncDef { .. } | Expr::Lambda { .. } => true,
        Expr::Block(s) => s.iter().any(body_defines_closure),
        Expr::Binary { lhs, rhs, .. } => body_defines_closure(lhs) || body_defines_closure(rhs),
        Expr::Unary { expr, .. } => body_defines_closure(expr),
        Expr::Assign { target, value, .. } => body_defines_closure(target) || body_defines_closure(value),
        Expr::Call { func, args } => body_defines_closure(func) || args.iter().any(|a| body_defines_closure(&a.value)),
        Expr::If { cond, then, else_ } =>
            body_defines_closure(cond) || body_defines_closure(then) || else_.as_deref().is_some_and(body_defines_closure),
        Expr::For { iter, body, .. } => body_defines_closure(iter) || body_defines_closure(body),
        Expr::While { cond, body } => body_defines_closure(cond) || body_defines_closure(body),
        Expr::Repeat { body } => body_defines_closure(body),
        Expr::Return(e) => body_defines_closure(e),
        Expr::Index { object, indices } => body_defines_closure(object) || indices.iter().flatten().any(body_defines_closure),
        Expr::DblIndex { object, index } => body_defines_closure(object) || body_defines_closure(index),
        Expr::Dollar { object, .. } => body_defines_closure(object),
        Expr::Pipe { lhs, rhs } => body_defines_closure(lhs) || body_defines_closure(rhs),
        _ => false,
    }
}

/// Info about an installed (but not necessarily loaded) package
#[derive(Clone, Debug)]
pub struct InstalledPkgInfo {
    pub name: String,
    pub version: String,
    pub path: String,
    pub exports: Vec<String>,
    pub depends: Vec<String>,
}

// Phase R foundation: error types now live in r2-types (so per-domain
// crates like r2-stats can return R2Err without depending on r2-engine).
pub use r2_types::{R2Err, ErrKind};

#[macro_export] macro_rules! err { ($k:ident, $($a:tt)*) => { Err(R2Err { msg: format!($($a)*), kind: ErrKind::$k }) }; }

pub(crate) fn gv(args: &[EvalArg], i: usize) -> RVal { args.get(i).map(|a| a.value.clone()).unwrap_or(RVal::Null) }
pub(crate) fn gn(args: &[EvalArg], name: &str) -> Option<RVal> { args.iter().find(|a| a.name.as_ref().map(|n| n.as_ref()) == Some(name)).map(|a| a.value.clone()) }

/// Bind in-place: `Env` is interior-mutable, so writes are visible through
/// every Arc alias of the environment (closures, the frame stack, `env`
/// parameters held by callers) — no copy-on-write detachment.
pub(crate) fn env_insert(env: &mut EnvRef, name: Arc<str>, val: RVal) {
    env.set(name, val);
}

fn mkpkg(name: &str, tier: PackageTier, fns: Vec<(&str, BuiltinFn)>) -> PackageLayer {
    let exports = fns.iter().map(|(n,_)| n.to_string()).collect();
    let functions = fns.into_iter().map(|(n,f)| (n.to_string(), f)).collect();
    PackageLayer { name: name.to_string(), tier, functions, exports }
}

// Phase R.2 step 6: implement r2-types' `EngineCtx` so domain crates
// (r2-data::apply) can call back into the evaluator without depending
// on r2-engine. The trait method just delegates to the existing
// (private) `Engine::call_fn`.
impl r2_types::EngineCtx for Engine {
    fn ctx_call_fn(&mut self, func: &RVal, args: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
        self.call_fn(func, args, env)
    }
}

impl Engine {
    /// A type the script declared with `type`.
    pub(crate) fn is_user_type(&self, name: &str) -> bool { self.types.contains_key(name) }

    /// Phase P — a per-worker engine for parallel `apply`. Shares the
    /// read-only registry / global env / installed packages (cloned; the
    /// heavy inner data is `Arc`), with FRESH per-eval scratch (scopes,
    /// warnings, an empty JIT cache, NSE stack). Workers never mutate shared
    /// state — closure calls build child envs copy-on-write — so parallel
    /// evaluation is data-race-free for pure map closures.
    pub fn fork_worker(&self) -> Engine {
        Engine {
            global_env: self.global_env.clone(),
            policy: self.policy,
            mode: self.mode,
            visible: true,
            registry: self.registry.clone(),
            lib_paths: self.lib_paths.clone(),
            installed: self.installed.clone(),
            types: self.types.clone(),
            methods: self.methods.clone(),
            warnings: Vec::new(), warn_catch: 0, quiet_messages: 0,
            // Carry the caller's frame stack (Arc clones — frames are shared
            // live envs guarded by RwLock) so a mapped closure still sees
            // enclosing-function locals. Pure map closures only read.
            frames: self.frames.clone(),
            jit_cache: HashMap::new(),
            jit_enabled: self.jit_enabled,
            nse_stack: Vec::new(),
            call_cache: Default::default(),
            forced_visible: None,
            forcing: Vec::new(),
            s3_names: self.s3_names.clone(),
            s3_stack: Vec::new(),
        }
    }

    /// Install the host's output sink as the single, process-wide
    /// console (R's `R_WriteConsole` model). This is the ONE channel:
    /// engine `print`/`cat`/formatter output AND every compute crate's
    /// `soutln!` (via `r2_types::out`) converge here, so the frontend
    /// wires output exactly once. The CLI leaves it unset → output
    /// falls back to stdout/stderr; the GUI installs a sink backed by
    /// its `ConsoleBuffer`.
    ///
    /// `r2_types::out` is line-buffered and hands the sink complete
    /// lines (no trailing newline) — `StdoutSink` appends one,
    /// `ConsoleBuffer::push_output` treats each as a line.
    pub fn set_output_sink(&mut self, mut sink: Box<dyn r2_console::OutputSink>) {
        r2_types::out::set_output_hook(Some(Box::new(move |line: &str, is_err: bool| {
            if is_err { sink.write_error(line); } else { sink.write_output(line); }
        })));
    }

    /// Emit through the single console channel. `print`/`cat`/etc. call
    /// this; it preserves the historical "one trailing newline" sink
    /// contract, then routes through `r2_types::out` — the same channel
    /// the compute crates use — so there is exactly one output path.
    pub fn emit_output(&mut self, text: &str) {
        if text.ends_with('\n') { r2_types::out::rout(text); }
        else { r2_types::out::rout(&format!("{}\n", text)); }
    }
    pub fn emit_error(&mut self, text: &str) {
        if text.ends_with('\n') { r2_types::out::rerr(text); }
        else { r2_types::out::rerr(&format!("{}\n", text)); }
    }

    /// Opt in to the browser-based plot viewer (interactive CLI only).
    /// By default no auto-view occurs — scripts, the test suite, and the
    /// GUI (own plot window) never spawn a browser. The interactive REPL
    /// calls this so `plot()` opens a live viewer, like RGui opening a
    /// device. Exposed here so `r2-repl` needn't depend on r2-graphics.
    pub fn enable_plot_autoview(&self) {
        r2_graphics::device::enable_autoview();
    }

    pub fn new() -> Self {
        r2_types::set_class_text(ops_attrs::time_text);
        r2_types::set_signature_lookup(crate::builtins::help::signature_of);
        // As in R, the constants and datasets live OUTSIDE the workspace, in
        // a base environment that is the global environment's parent:
        // lookups find them, and `ls()` lists only what the user created.
        let base: EnvRef = Arc::new(Env {
            name: Some(Arc::from("base")), bindings: std::sync::RwLock::new(HashMap::new()),
            parent: None, locked: false,
        });
        let global = Env::new_child(base.clone(), Some(".GlobalEnv"));
        let mut e = Engine {
            global_env: global, policy: Policy::allow_all(), mode: ErrorMode::Lenient, visible: true,
            registry: FunctionRegistry::new(),
            lib_paths: {
                let mut paths = vec![];
                // Windows: %USERPROFILE%\.r2\library
                if let Ok(home) = std::env::var("USERPROFILE") {
                    paths.push(format!("{}\\.r2\\library", home));
                }
                // Unix: ~/.r2/library
                if let Ok(home) = std::env::var("HOME") {
                    paths.push(format!("{}/.r2/library", home));
                }
                paths.push("/usr/lib/r2/library".into());
                paths
            },
            installed: HashMap::new(),
            types: HashMap::new(), methods: HashMap::new(), warnings: Vec::new(), warn_catch: 0, quiet_messages: 0,
            frames: Vec::new(),
            jit_cache: HashMap::new(),
            jit_enabled: std::env::var("R2_JIT").map(|v| v != "0").unwrap_or(true),
            nse_stack: Vec::new(),
            call_cache: Default::default(),
            forced_visible: None,
            forcing: Vec::new(),
            s3_names: Default::default(),
            s3_stack: Vec::new(),
        };

        // Built-in package layers. The tables live in `registry_tables`
        // (single source of truth — also read by `try_reload_base`).
        e.registry.add_layer(mkpkg("core", PackageTier::Core, registry_tables::core_table()));
        e.registry.add_layer(mkpkg("base", PackageTier::Base, registry_tables::base_table()));
        e.registry.add_layer(mkpkg("stats", PackageTier::Base, registry_tables::stats_table()));
        e.registry.add_layer(mkpkg("graphics", PackageTier::Base, registry_tables::graphics_table()));
        e.registry.add_layer(mkpkg("utils", PackageTier::Base, registry_tables::utils_table()));

        // ── DATASETS ─────────────────────────────────────────────────
        r2_base::register_datasets(&mut base.bindings.write().unwrap());

        // ── BUILT-IN CONSTANTS (Phase R.M.1) ─────────────────────────
        // R-compatible numeric constants. Users write `pi`, `Inf`, `NaN`
        // and they resolve to these without needing a function call.
        let scalar = |x: f64| RVal::Numeric(vec![Some(x)].into(), Attrs::default());
        base.set(Arc::from("pi"),  scalar(std::f64::consts::PI));
        base.set(Arc::from("Inf"), scalar(f64::INFINITY));
        base.set(Arc::from("NaN"), scalar(f64::NAN));
        // Typed missing values (`NA` itself is a logical literal).
        base.set(Arc::from("NA_real_"), RVal::Numeric(vec![None].into(), Attrs::default()));
        base.set(Arc::from("NA_integer_"), RVal::Integer(vec![None].into(), Attrs::default()));
        base.set(Arc::from("NA_character_"), RVal::Character(vec![None].into(), Attrs::default()));
        // R's .Machine: the IEEE double and 32-bit integer limits scripts use
        let int = |i: i32| RVal::Integer(vec![Some(i)].into(), Attrs::default());
        base.set(Arc::from(".Machine"), RVal::list(vec![
            (Some(Arc::from("double.eps")), scalar(f64::EPSILON)),
            (Some(Arc::from("double.neg.eps")), scalar(f64::EPSILON / 2.0)),
            (Some(Arc::from("double.xmin")), scalar(f64::MIN_POSITIVE)),
            (Some(Arc::from("double.xmax")), scalar(f64::MAX)),
            (Some(Arc::from("double.base")), int(2)),
            (Some(Arc::from("double.digits")), int(53)),
            (Some(Arc::from("double.min.exp")), int(-1022)),
            (Some(Arc::from("double.max.exp")), int(1024)),
            (Some(Arc::from("integer.max")), int(i32::MAX)),
            (Some(Arc::from("sizeof.long")), int(if cfg!(windows) { 4 } else { 8 })),
            (Some(Arc::from("sizeof.longlong")), int(8)),
            (Some(Arc::from("sizeof.pointer")), int(8)),
        ]));
        // R's character constants.
        let chars = |v: Vec<String>| RVal::Character(v.into_iter().map(|s| Some(Arc::from(s.as_str()))).collect(), Attrs::default());
        base.set(Arc::from("letters"), chars(('a'..='z').map(String::from).collect()));
        base.set(Arc::from("LETTERS"), chars(('A'..='Z').map(String::from).collect()));
        const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July",
                                    "August", "September", "October", "November", "December"];
        base.set(Arc::from("month.name"), chars(MONTHS.iter().map(|m| m.to_string()).collect()));
        base.set(Arc::from("month.abb"), chars(MONTHS.iter().map(|m| m[..3].to_string()).collect()));
        e
    }

    /// Load addon package — blocks if it tries to mask core functions
    pub fn load_addon(&mut self, layer: PackageLayer) -> Result<Vec<String>, String> {
        for name in &layer.exports {
            if self.registry.is_core(name) {
                return Err(format!("package '{}' cannot mask core function '{}'", layer.name, name));
            }
        }
        let masks = self.registry.check_masks(&layer.exports);
        let mut warnings = Vec::new();
        for (func, from) in &masks {
            let msg = format!("package '{}' masks '{}' from '{}'", layer.name, func, from);
            warnings.push(msg.clone());
            self.warnings.push(format!("Warning: {}", msg));
        }
        self.registry.add_layer(layer);
        Ok(warnings)
    }

    /// Detach package — lower layers naturally restore for builtins.
    /// For addon packages (R2 scripts), also removes functions from global env.
    pub fn detach_package(&mut self, name: &str) -> Result<Vec<String>, String> {
        // Get exports before removing
        let exports: Vec<String> = self.registry.layers.iter()
            .find(|l| l.name == name)
            .map(|l| l.exports.clone())
            .unwrap_or_default();

        let result = self.registry.remove_layer(name)?;

        // For addon packages: remove their functions + types from global env
        for fname in &exports {
            self.global_env.remove(fname.as_str());
        }

        // Drop any types and methods the package contributed, so a detached
        // package leaves no type/method dispatch behind.
        for ex in &exports {
            self.types.remove(ex.as_str());
        }
        self.methods.retain(|(mname, _), _| !exports.iter().any(|x| x.as_str() == mname.as_ref()));

        Ok(result)
    }

    pub fn eval(&mut self, expr: &Expr) -> Result<RVal, R2Err> { let env = self.global_env.clone(); self.eval_in(expr, &env) }
    /// Enable / disable the Phase C.2 JIT path. Used by benchmarks and
    /// for opting out at runtime; the env var `R2_JIT=0` does the same.
    pub fn set_jit_enabled(&mut self, on: bool) { self.jit_enabled = on; self.jit_cache.clear(); }

    pub fn as_reals(&self, obj: &RVal) -> Result<Vec<Real>, R2Err> { obj.as_reals() }
    pub fn as_logicals(&self, obj: &RVal) -> Result<Vec<Logical>, R2Err> { obj.as_logicals() }
    pub(crate) fn scalar_f64(&self, obj: &RVal) -> Result<Real, R2Err> { obj.scalar_f64() }
    pub(crate) fn truthy(&self, obj: &RVal) -> Result<bool, R2Err> { match obj { RVal::Logical(v,_) => v.first().copied().flatten().ok_or(R2Err{msg:"NA where TRUE/FALSE needed".into(),kind:ErrKind::Runtime}), RVal::Numeric(v,_) => v.first().copied().flatten().map(|n| n!=0.0).ok_or(R2Err{msg:"NA where TRUE/FALSE needed".into(),kind:ErrKind::Runtime}), _ => err!(Type,"cannot coerce {} to logical",obj.type_name()) } }
    fn vals_eq(&self, a: &RVal, b: &RVal) -> bool { match (a,b) { (RVal::Numeric(a,_),RVal::Numeric(b,_)) => a==b, (RVal::Character(a,_),RVal::Character(b,_)) => a==b, (RVal::Integer(a,_),RVal::Integer(b,_)) => a==b, _ => false } }
    pub fn drain_warnings(&mut self) -> Vec<String> { std::mem::take(&mut self.warnings) }

    /// Insert into the correct scope: the current call frame (inside a
    /// function) or the global environment (top level). Writes are in-place;
    /// every holder of the env Arc sees them immediately.
    fn scope_insert(&mut self, name: Arc<str>, val: RVal) {
        match self.frames.last() {
            Some(f) => f.set(name, val),
            None => self.global_env.set(name, val),
        }
    }

    /// `<<-` superassignment — R's LEXICAL rule: rebind where the name is
    /// found walking the current frame's ENCLOSING environment chain (the
    /// closure capture chain, not the dynamic call stack); if absent all
    /// the way up, bind in the global environment.
    fn super_assign(&mut self, name: Arc<str>, val: RVal) {
        if let Some(f) = self.frames.last() {
            if f.set_in_enclosing(&name, &val) { return; }
        }
        self.global_env.set(name, val);
    }

}

/// A value as one line of plain text: its elements with spaces between.
pub(crate) fn val_to_str(v: &RVal) -> String { match v { RVal::Numeric(v,_) => v.iter().map(|x| match x {Some(n)=>fmt_num(*n),None=>"NA".into()}).collect::<Vec<_>>().join(" "), RVal::Single(v,_) => v.iter().map(|x| match x {Some(n)=>fmt_num(*n as f64),None=>"NA".into()}).collect::<Vec<_>>().join(" "), RVal::Integer(v,_) => v.iter().map(|x| match x {Some(n)=>format!("{}",n),None=>"NA".into()}).collect::<Vec<_>>().join(" "), RVal::Character(v,_) => v.iter().map(|x| match x {Some(s)=>s.to_string(),None=>"NA".into()}).collect::<Vec<_>>().join(" "), RVal::Logical(v,_) => v.iter().map(|x| match x {Some(true)=>"TRUE",Some(false)=>"FALSE",None=>"NA"}).collect::<Vec<_>>().join(" "), RVal::Null => "NULL".into(), _ => format!("<{}>",v.type_name()) } }

// Phase R.4: matrix/tensor/t/crossprod moved to r2-linalg::ops.
fn bi_tensor(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_base::linalg_ops::bi_tensor(a) }
fn bi_crossprod(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_base::linalg_ops::bi_crossprod(a) }

// The apply family lives in r2-data::apply.
pub(crate) use r2_data::apply::pure_apply;
fn bi_sapply(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> { r2_data::apply::bi_sapply(e, a, env) }
fn bi_lapply(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> { r2_data::apply::bi_lapply(e, a, env) }
fn bi_vapply(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> { r2_data::apply::bi_vapply(e, a, env) }
fn bi_mapply(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> { r2_data::apply::bi_mapply(e, a, env) }

