//! Lazy expression parameters and `capture.output`.
//!
//! R evaluates an argument when the function first uses it, so
//! `timeit <- function(expr) system.time(expr)` times the caller's
//! expression, and `quiet <- function(expr) suppressWarnings(expr)` hides
//! its warnings. R2 evaluates arguments eagerly (faster calls, the JIT), so
//! a closure is lazy only where it matters: a parameter that its body hands,
//! as a bare name, to a call that controls how an expression runs. That
//! argument is bound to a stand-in holding the caller's expression and the
//! caller's environment; the first read evaluates it there (call.rs
//! `force_binding`). Every other argument, and every other closure, stays
//! eager. Decided once per function body and cached.

use std::collections::HashMap;
use std::sync::Arc;
use r2_types::*;
use crate::Engine;

/// Calls whose argument R2 must not evaluate before the call runs it.
fn controls_evaluation(f: &str) -> bool {
    matches!(f, "system.time" | "suppressWarnings" | "suppressMessages" | "tryCatch" | "try"
        | "capture.output" | "with" | "withCallingHandlers" | "invisible" | "local")
}

/// What a body passes on as bare names: to evaluation-controlling calls
/// (`direct`), and to other named functions (`calls`, resolved later: a
/// wrapper of a wrapper is lazy too).
#[derive(Default)]
struct Found { direct: Vec<Arc<str>>, calls: Vec<(Arc<str>, Vec<CallArg>)> }

/// The names `e` reads as whole statements or assigned values.
fn bare_names(e: &Expr, out: &mut Vec<Arc<str>>) {
    match e {
        Expr::Symbol(s) => if !out.contains(s) { out.push(s.clone()); },
        Expr::Block(stmts) => for s in stmts { bare_names(s, out); },
        Expr::Assign { value, .. } => bare_names(value, out),
        Expr::Call { args, .. } => for a in args { bare_names(&a.value, out); },
        _ => {}
    }
}

fn collect(e: &Expr, out: &mut Found) {
    match e {
        Expr::Call { func, args } => {
            if let Expr::Symbol(f) = func.as_ref() {
                if controls_evaluation(f) {
                    // `tryCatch(e, ...)`, and `tryCatch({ e; 1 }, ...)` or `tryCatch(v <- e, ...)`
                    for a in args { bare_names(&a.value, &mut out.direct); }
                } else if args.iter().any(|a| matches!(a.value, Expr::Symbol(_))) {
                    out.calls.push((f.clone(), args.clone()));
                }
            }
            collect(func, out);
            for a in args { collect(&a.value, out); }
        }
        Expr::Unary { expr, .. } => collect(expr, out),
        Expr::Binary { lhs, rhs, .. } | Expr::Pipe { lhs, rhs } => { collect(lhs, out); collect(rhs, out); }
        Expr::Assign { target, value, .. } => { collect(target, out); collect(value, out); }
        Expr::Index { object, indices } => { collect(object, out); for i in indices.iter().flatten() { collect(i, out); } }
        Expr::DblIndex { object, index } => { collect(object, out); collect(index, out); }
        Expr::Dollar { object, .. } => collect(object, out),
        Expr::If { cond, then, else_ } => { collect(cond, out); collect(then, out); if let Some(x) = else_ { collect(x, out); } }
        Expr::For { iter, body, .. } => { collect(iter, out); collect(body, out); }
        Expr::While { cond, body } => { collect(cond, out); collect(body, out); }
        Expr::Repeat { body } => collect(body, out),
        Expr::Block(stmts) => for s in stmts { collect(s, out); },
        Expr::Return(x) => collect(x, out),
        Expr::TryCatch { body, catch, .. } => { collect(body, out); collect(catch, out); }
        // inner functions have their own parameters
        _ => {}
    }
}

const ENV_FIELD: &str = "env";

/// The environment a promised argument is evaluated in, if it is one.
pub(crate) fn promise_env(v: &RVal) -> Option<EnvRef> {
    let RVal::TypeInstance(i) = v else { return None };
    match i.fields.get(ENV_FIELD) { Some(RVal::Env(e)) => Some(e.clone()), _ => None }
}

fn promise(expr: &Expr, env: &EnvRef) -> RVal {
    let mut fields = HashMap::new();
    fields.insert(Arc::from("expr"), crate::call::pending_default(expr));
    fields.insert(Arc::from(ENV_FIELD), RVal::Env(env.clone()));
    RVal::TypeInstance(TypeInstance { type_name: Arc::from(crate::call::PENDING), fields })
}

impl Engine {
    /// What a call of `cl` needs to know about its body, computed once per
    /// body: whether it needs its call kept (substitute & co.), which
    /// parameters are lazy, and a stand-in for each non-literal default.
    pub(crate) fn call_info(&mut self, cl: &Closure) -> Arc<CallInfo> {
        let key = Arc::as_ptr(&cl.body) as usize;
        if let Some(info) = self.call_cache.get(&key) {
            if Arc::ptr_eq(&info.body, &cl.body) { return info.clone(); }
        }
        let nse = crate::builtins::lang::expr_uses_nse(&cl.body)
            || cl.params.iter().any(|p| p.default.as_deref().is_some_and(crate::builtins::lang::expr_uses_nse));
        let defaults: Vec<Option<RVal>> = cl.params.iter().map(|p| match p.default.as_deref() {
            Some(d) if !p.dots && !crate::call::literal(d) => Some(crate::call::pending_default(d)),
            _ => None,
        }).collect();
        // provisional entry: a function that reaches itself stops here
        let provisional = |lazy| Arc::new(CallInfo { body: cl.body.clone(), nse, lazy, defaults: defaults.clone() });
        self.call_cache.insert(key, provisional(Arc::from(Vec::new())));
        let mut found = Found::default();
        collect(&cl.body, &mut found);
        let mut used = found.direct;
        for (fname, args) in &found.calls {
            let callee = cl.env.lookup(fname).or_else(|| self.global_env.lookup(fname));
            let Some(RVal::Closure(c)) = callee else { continue };
            let lazy = self.call_info(&c).lazy.clone();
            if lazy.is_empty() { continue; }
            for (a, t) in args.iter().zip(arg_targets(&c.params, args)) {
                if let (Expr::Symbol(s), Some(t)) = (&a.value, t) {
                    if lazy.contains(&t) && !used.contains(s) { used.push(s.clone()); }
                }
            }
        }
        let lazy: Arc<[Arc<str>]> = cl.params.iter()
            .filter(|p| !p.dots && used.contains(&p.name)).map(|p| p.name.clone()).collect();
        let info = provisional(lazy);
        self.call_cache.insert(key, info.clone());
        info
    }

    /// For each call argument, a promise if it binds a lazy parameter of
    /// `cl`, else None.
    pub(crate) fn promised_args(&mut self, cl: &Closure, args: &[CallArg], env: &EnvRef) -> Vec<Option<RVal>> {
        let lazy = self.call_info(cl).lazy.clone();
        if lazy.is_empty() { return Vec::new(); }
        args.iter().zip(arg_targets(&cl.params, args)).map(|(a, t)| match t {
            Some(t) if lazy.contains(&t) && !matches!(a.value, Expr::NumLit(_) | Expr::StrLit(_)) =>
                Some(promise(&a.value, env)),
            _ => None,
        }).collect()
    }

    /// `capture.output(...)`: run each expression, printing visible values
    /// as the console would, and return the printed lines.
    pub(crate) fn nse_capture_output(&mut self, args: &[CallArg], env: &EnvRef) -> Result<RVal, R2Err> {
        let (r, text) = r2_types::out::capture(|| -> Result<(), R2Err> {
            for a in args.iter().filter(|a| a.name.is_none()) {
                self.forced_visible = None;
                let v = self.eval_in(&a.value, env)?;
                // a promised argument is shown as its own expression left it (R's withVisible)
                let shown = match (&a.value, self.forced_visible.take()) {
                    (Expr::Symbol(_), Some(vis)) => vis,
                    _ => self.visible,
                };
                if shown {
                    crate::builtins::core::bi_print(self, &[EvalArg { name: None, value: v }], env)?;
                }
            }
            Ok(())
        });
        r?;
        self.visible = true;
        let mut lines: Vec<&str> = text.split('\n').collect();
        if lines.last() == Some(&"") { lines.pop(); }
        Ok(RVal::Character(lines.iter().map(|l| Some(Arc::from(l.trim_end_matches('\r')))).collect::<Vec<_>>().into(), Attrs::default()))
    }
}

/// Per function body: see `call_info`.
pub(crate) struct CallInfo {
    body: Arc<Expr>,
    pub(crate) nse: bool,
    pub(crate) lazy: Arc<[Arc<str>]>,
    pub(crate) defaults: Vec<Option<RVal>>,
}

/// Keys are body addresses: one multiply spreads them (SipHash costs
/// more than the rest of a small call's bookkeeping).
#[derive(Default)]
pub(crate) struct PtrHasher(u64);
impl std::hash::Hasher for PtrHasher {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, bytes: &[u8]) { for b in bytes { self.0 = (self.0 ^ *b as u64).wrapping_mul(0x100_0000_01b3); } }
    fn write_usize(&mut self, n: usize) { let x = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15); self.0 = x ^ (x >> 29); }
}
pub(crate) type CallCache = HashMap<usize, Arc<CallInfo>, std::hash::BuildHasherDefault<PtrHasher>>;

/// The parameter each call argument binds: by exact name, else by position
/// among the parameters not named; nothing after `...` or for `...` itself.
fn arg_targets(params: &[Param], args: &[CallArg]) -> Vec<Option<Arc<str>>> {
    let named: Vec<&str> = args.iter().filter_map(|a| a.name.as_deref()).collect();
    let mut free = params.iter().take_while(|p| !p.dots).filter(|p| !named.contains(&p.name.as_ref()));
    let mut past_dots = false;
    args.iter().map(|a| {
        if matches!(a.value, Expr::Dots) { past_dots = true; return None; }
        match &a.name {
            Some(n) => params.iter().find(|p| p.name.as_ref() == n.as_ref()).map(|p| p.name.clone()),
            None if past_dots => None,
            None => free.next().map(|p| p.name.clone()),
        }
    }).collect()
}
