//! Calling a function value: a builtin (through the capability policy
//! and the package search order), a closure (compiled when the JIT can
//! take it — `jit_call.rs` — else interpreted in a fresh call frame), or
//! a type's constructor.

#![allow(clippy::all)]
use std::collections::HashMap;
use std::sync::Arc;
use r2_types::*;
use crate::Engine;
use crate::err;
use crate::eval::is_htest_builtin;

impl Engine {
    pub(crate) fn call_fn(&mut self, func: &RVal, args: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
        match func {
            RVal::BuiltinFn(name) if self.warn_catch == 0 => self.call_builtin(name, args, env),
            // Inside tryCatch(warning = ): the builtin's first warning
            // becomes the signal that unwinds to the handler.
            RVal::BuiltinFn(name) => {
                let before = self.warnings.len();
                let r = self.call_builtin(name, args, env);
                if r.is_ok() { self.signal_warning(before)?; }
                r
            }
            RVal::Closure(cl) => self.call_closure(cl, args),
            RVal::TypeDef(td) => Ok(self.construct_type(td, args)),
            _ => err!(Runtime, "not callable as a function. Check spelling or use help() to find the right function name"),
        }
    }

    fn call_builtin(&mut self, name: &Arc<str>, args: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
        // Capability policy — the SINGLE security choke point for
        // server-hosted (LLM-agent) sessions. Interactive engines run
        // allow-all, so this is a no-op there.
        let bare = name.rsplit("::").next().unwrap_or(name.as_ref());
        if let Some(reason) = self.policy.deny_reason(bare) {
            return err!(Runtime, "{}", reason);
        }
        // pkg::func — resolve in that package only.
        if let Some(sep) = name.find("::") {
            let pkg = &name[..sep];
            let fname = &name[sep+2..];
            let Some(f) = self.registry.resolve_in_package(pkg, fname) else {
                return err!(Runtime, "'{}' not found in package '{}'", fname, pkg);
            };
            let r = f(self, args, env);
            self.after_builtin(fname);
            return r;
        }
        // A user's S3 method for this builtin on a classed object (s3.rs).
        if !matches!(bare, "class" | "oldClass" | "unclass" | "inherits" | "attr" | "attributes" | "structure"
            | "invisible" | "is.list" | "identical" | "stop" | "warning") {
            if let Some(r) = self.builtin_method(bare, args, env) { return r; }
        }
        if args.iter().any(|a| matches!(a.value, RVal::DataFrame(_))) {
            if let Some(r) = self.frame_call(bare, args, env) { return r; }
        }
        // Numeric linear algebra reads TRUE and FALSE as 1 and 0.
        let counted: Vec<EvalArg>;
        let args = if crate::ops_attrs::wants_numbers(bare) && args.iter().any(|a| matches!(a.value, RVal::Logical(..))) {
            counted = args.iter().map(|a| crate::ops_attrs::matrix_first(std::slice::from_ref(a)).remove(0)).collect();
            &counted[..]
        } else { args };
        // These read a matrix as the vector of its cells.
        let flat: Vec<EvalArg>;
        let args = if matches!(bare, "rep" | "rev" | "sort" | "order" | "rank" | "table" | "mapply" | "as.character" | "match" | "%in%" | "is.element")
            && args.iter().any(|a| matches!(a.value, RVal::Matrix(_))) {
            flat = args.iter().map(|a| match &a.value {
                m @ RVal::Matrix(_) => EvalArg { name: a.name.clone(), value: r2_types::cells_of(m) },
                _ => a.clone(),
            }).collect();
            &flat[..]
        } else { args };
        // Normal resolution through search order
        let Some((f, _pkg)) = self.registry.resolve(name.as_ref()) else {
            return err!(Runtime, "unknown function '{}'", name);
        };
        let r = if is_htest_builtin(bare) {
            // R's design: the test RETURNS its result and prints nothing;
            // the report appears when the result is printed. R2's tests
            // write their report as they run, so it is captured here and
            // kept on the result.
            let (r, report) = r2_types::out::capture(|| f(self, args, env));
            match r {
                Ok(RVal::TypeInstance(mut inst)) if !report.is_empty() => {
                    inst.fields.insert(Arc::from(".report"),
                        RVal::Character(vec![Some(Arc::from(report.as_str()))].into(), Attrs::default()));
                    Ok(RVal::TypeInstance(inst))
                }
                // anything else: the text goes out as it always did
                other => { r2_types::out::rout(&report); other }
            }
        } else {
            f(self, args, env)
        };
        self.after_builtin(bare);
        r
    }

    fn call_closure(&mut self, cl: &Closure, args: &[EvalArg]) -> Result<RVal, R2Err> {
        if self.frames.len() >= 500 {
            return err!(Runtime, "recursion depth limit exceeded (max 500). Use iteration instead.");
        }
        if let Some(v) = self.try_jit_call(cl, args) {
            return Ok(v);
        }
        // Tree-walking interpreter.
        let func_env = bind_args(cl, args);
        // R semantics: defaults evaluate lazily IN THE FUNCTION'S OWN
        // environment, so `function(x, y = x * 2)` sees the bound `x`, and
        // later defaults can use earlier ones (`m = n+1, p = m*2` — params
        // are processed in declaration order). Record which params were
        // NOT supplied first, for `missing()`.
        let unsupplied: Vec<Option<Arc<str>>> = cl.params.iter()
            .filter(|p| !p.dots && !func_env.contains(p.name.as_ref()))
            .map(|p| Some(p.name.clone())).collect();
        if !unsupplied.is_empty() {
            func_env.set(Arc::from(".missing"), RVal::Character(unsupplied.into(), Attrs::default()));
        }
        self.frames.push(func_env.clone());
        // Defaults are lazy, as R's (see `bind_defaults`).
        if let Err(e) = self.bind_defaults(cl, &func_env) { self.frames.pop(); return Err(e); }
        let result = match self.eval_in(&cl.body, &func_env) {
            Err(R2Err { kind: ErrKind::CtrlReturn(v), .. }) => Ok(*v),
            r => r,
        };
        self.frames.pop();
        result
    }

    /// A type's constructor. Fields are gathered parent-first along the
    /// `extends` chain so an inheriting type accepts and stores inherited
    /// fields (not just its own). Positional args fill them in declaration
    /// order: ancestors first, then this type's fields.
    fn construct_type(&self, td: &TypeDef, args: &[EvalArg]) -> RVal {
        let mut chain: Vec<Arc<str>> = Vec::new();
        let mut cur = td.parent.clone();
        while let Some(p) = cur {
            match self.types.get(&p) {
                Some(ptd) => { chain.push(p.clone()); cur = ptd.parent.clone(); }
                None => break,
            }
        }
        let mut ordered: Vec<(Arc<str>, Option<RVal>)> = Vec::new();
        for anc in chain.iter().rev() {
            if let Some(ptd) = self.types.get(anc) {
                for fd in &ptd.fields { ordered.push((fd.name.clone(), fd.default.clone())); }
            }
        }
        for fd in &td.fields { ordered.push((fd.name.clone(), fd.default.clone())); }
        let mut fields = HashMap::new();
        for (i, (fname, fdefault)) in ordered.iter().enumerate() {
            let v = get_arg(args, i, fname).or_else(|| fdefault.clone()).unwrap_or(RVal::Null);
            fields.insert(fname.clone(), v);
        }
        RVal::TypeInstance(TypeInstance { type_name: td.name.clone(), fields })
    }
}

/// A new call frame with the arguments bound. The frame is a LIVE child of
/// the closure's captured env: closures defined in the body capture it by
/// reference, and `<<-` from inner calls mutates it in place.
///
/// R-style matching with `...`: named args bind to formals by name;
/// positional args fill the formals before `...`; everything left over is
/// collected into `...` (bound as a List of (name, value) under "...").
fn bind_args(cl: &Closure, args: &[EvalArg]) -> EnvRef {
    let func_env = Env::new_child(cl.env.clone(), None);
    {
        let mut m = func_env.bindings.write().unwrap();
        let dots_pos = cl.params.iter().position(|p| p.dots);
        let mut used = vec![false; args.len()];
        for p in cl.params.iter().filter(|p| !p.dots) {
            if let Some(j) = (0..args.len()).find(|&j| !used[j] && args[j].name.as_deref() == Some(p.name.as_ref())) {
                used[j] = true;
                m.insert(p.name.clone(), args[j].value.clone());
            }
        }
        let before = dots_pos.unwrap_or(cl.params.len());
        let mut pos = 0usize;
        for (i, p) in cl.params.iter().enumerate() {
            if p.dots || i >= before || m.contains_key(p.name.as_ref()) { continue; }
            while pos < args.len() && (used[pos] || args[pos].name.is_some()) { pos += 1; }
            if pos < args.len() { used[pos] = true; m.insert(p.name.clone(), args[pos].value.clone()); pos += 1; }
        }
        if dots_pos.is_some() {
            let dots: Vec<(Option<Arc<str>>, RVal)> = (0..args.len())
                .filter(|&j| !used[j])
                .map(|j| (args[j].name.clone(), args[j].value.clone()))
                .collect();
            m.insert(Arc::from("..."), RVal::list(dots));
        }
        // Record the call's argument count for nargs().
        m.insert(Arc::from(".nargs"), RVal::Integer(vec![Some(args.len() as i32)].into(), Attrs::default()));
    }
    func_env
}

/// The argument named `name`, else the one at position `pos`.
fn get_arg(args: &[EvalArg], pos: usize, name: &str) -> Option<RVal> {
    args.iter().find(|a| a.name.as_ref().map(|n| n.as_ref()) == Some(name)).map(|a| a.value.clone())
        .or_else(|| args.get(pos).map(|a| a.value.clone()))
}

// ── Arguments whose evaluation failed ────────────────────────────────
//
// R evaluates a closure's arguments lazily: an error in one is raised when
// the function first uses it, inside whatever tryCatch the function set up,
// and never if the function does not use it. R2 evaluates arguments before
// the call; when one fails, the error is bound to the parameter instead and
// raised at its first use (eval.rs, symbol lookup), which gives the same
// outcome. Side effects of the argument happen at the call, as before.

const DEFERRED: &str = ".deferred_error";

/// The stand-in bound to a parameter whose argument raised `e`.
pub(crate) fn deferred_error(e: &R2Err) -> RVal {
    let mut fields = HashMap::new();
    fields.insert(Arc::from("msg"), RVal::Character(vec![Some(Arc::from(e.msg.as_str()))].into(), Attrs::default()));
    RVal::TypeInstance(TypeInstance { type_name: Arc::from(DEFERRED), fields })
}

/// The error a stand-in carries, to raise at the parameter's first use.
#[inline]
pub(crate) fn as_deferred(v: &RVal) -> Option<R2Err> {
    let RVal::TypeInstance(i) = v else { return None };
    if i.type_name.as_ref() != DEFERRED { return None; }
    let msg = match i.fields.get("msg") { Some(RVal::Character(c, _)) => c.first().cloned().flatten().map(|s| s.to_string()), _ => None };
    Some(R2Err { msg: msg.unwrap_or_default(), kind: ErrKind::Runtime })
}

/// The message of a stored warning line: "Warning: In f() : text" or
/// "Warning: text" gives "text", as conditionMessage(w) does.
pub(crate) fn warning_message(line: &str) -> String {
    let s = line.strip_prefix("Warning: ").unwrap_or(line);
    match s.strip_prefix("In ").and_then(|r| r.split_once(" : ")) {
        Some((_, msg)) => msg.to_string(),
        None => s.to_string(),
    }
}

// ── Lazy default arguments ───────────────────────────────────────────
//
// R evaluates a default when the function first uses the parameter, in the
// function's own environment, so `function(x, n = length(y)) { y <- x*2; n }`
// sees the `y` the body made. A parameter left to a non-literal default is
// bound to a stand-in holding the expression; the first read (symbol
// lookup, call position, get()) evaluates it where it is bound and stores
// the value. Literal defaults (`k = 10`, `type = "a"`) are bound at once.

/// A stand-in is a quoted call to this name, which R code cannot write (R
/// strings hold no NUL), so cloning one is an Arc clone. A promised
/// argument wraps it with the caller's environment (lazy.rs).
const PROMISE: &str = "\0promise";
pub(crate) const PENDING: &str = ".pending_default";

pub(crate) fn pending_default(expr: &Expr) -> RVal {
    RVal::Lang(Arc::new(Expr::Call {
        func: Box::new(Expr::Symbol(Arc::from(PROMISE))),
        args: vec![CallArg { name: None, value: expr.clone() }],
    }))
}

/// The stand-in's wrapped call, if `v` is one.
#[inline]
pub(crate) fn as_pending(v: &RVal) -> Option<Arc<Expr>> {
    let e = match v {
        RVal::Lang(e) => e,
        RVal::TypeInstance(i) if i.type_name.as_ref() == PENDING => match i.fields.get("expr") { Some(RVal::Lang(e)) => e, _ => return None },
        _ => return None,
    };
    match e.as_ref() {
        Expr::Call { func, args } if args.len() == 1 && matches!(func.as_ref(), Expr::Symbol(s) if s.as_ref() == PROMISE) => Some(e.clone()),
        _ => None,
    }
}

fn promise_body(e: &Expr) -> &Expr {
    match e { Expr::Call { args, .. } => &args[0].value, _ => e }
}

/// A default that needs no evaluation order: a literal.
pub(crate) fn literal(e: &Expr) -> bool {
    matches!(e, Expr::NumLit(_) | Expr::IntLit(_) | Expr::StrLit(_) | Expr::BoolLit(_) | Expr::NaLit | Expr::NullLit)
}

impl Engine {
    /// The value of `name` read as `v` from `env`'s chain: a stand-in is
    /// evaluated, stored in the frame that binds it, and returned; a stored
    /// argument error is raised. Anything else comes back as is.
    pub(crate) fn force_binding(&mut self, name: &str, v: RVal, env: &EnvRef) -> Result<RVal, R2Err> {
        if let Some(e) = as_deferred(&v) { return Err(e); }
        let Some(wrapped) = as_pending(&v) else { return Ok(v) };
        let mut cur = Some(env.clone());
        // the frame that binds it, and its name key (no new allocation)
        let (owner, key_name) = loop {
            let Some(e) = cur else { break (self.global_env.clone(), Arc::<str>::from(name)) };
            let found = e.bindings.read().unwrap().get_key_value(name).map(|(k, _)| k.clone());
            if let Some(k) = found { break (e, k); }
            cur = e.parent.clone();
        };
        // R's guard against `function(x = x)`
        let key = (Arc::as_ptr(&owner) as usize, key_name);
        if self.forcing.contains(&key) {
            return Err(R2Err { msg: "promise already under evaluation: recursive default argument reference or earlier problems?".into(), kind: ErrKind::Runtime });
        }
        // a promised argument runs where the caller wrote it (lazy.rs)
        let at = crate::lazy::promise_env(&v).unwrap_or_else(|| owner.clone());
        // `<-` writes to the top frame, so the expression's own scope goes on top
        self.forcing.push(key);
        self.frames.push(at.clone());
        let r = self.eval_in(promise_body(&wrapped), &at);
        self.frames.pop();
        let (_, name) = self.forcing.pop().expect("pushed above");
        self.forced_visible = Some(self.visible);
        match r {
            Ok(val) => { owner.set(name, val.clone()); Ok(val) }
            Err(err) => Err(err),
        }
    }

    /// Bind each parameter the call left out: a literal default now, any
    /// other default as a stand-in evaluated at first use, none as NULL.
    pub(crate) fn bind_defaults(&mut self, cl: &Closure, func_env: &EnvRef) -> Result<(), R2Err> {
        let mut info = None; // looked up only if a non-literal default is needed
        for (i, p) in cl.params.iter().enumerate().filter(|(_, p)| !p.dots) {
            if func_env.contains(p.name.as_ref()) { continue; }
            let v = match p.default.as_deref() {
                Some(d) if literal(d) => self.eval_in(d, func_env)?,
                Some(d) => {
                    let info = info.get_or_insert_with(|| self.call_info(cl));
                    info.defaults.get(i).cloned().flatten().unwrap_or_else(|| pending_default(d))
                }
                None => RVal::Null,
            };
            func_env.set(p.name.clone(), v);
        }
        Ok(())
    }
}
