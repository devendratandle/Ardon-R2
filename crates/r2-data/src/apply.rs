//! Apply family — Phase R.2 step 6 (Option 2: full migration via EngineCtx).
//!
//! `lapply`, `sapply`, `apply`, `tapply`, `aggregate`, `mapply`, `vapply`.
//!
//! These functions iterate over a list/vector/data.frame and invoke a
//! function per item. The inner function may be:
//!   - A pure builtin (`sum`, `mean`, ...) — fast path via `pure_apply`,
//!     no engine needed; parallelism via `kernel::par_for`.
//!   - Anything else (Closure, non-pure builtin) — falls back to
//!     `EngineCtx::ctx_call_fn` to evaluate per item.
//!
//! Phase R.2 step 6 design: domain crate takes `&mut dyn EngineCtx`
//! instead of `&mut Engine`. r2-engine implements `EngineCtx` for
//! `Engine`; r2-data has no engine dependency.
//!
//! Locked decisions honoured:
//!   §4.5 Pure-Rust deps only
//!   §4.7 Backwards-compatible — engine adapters delegate
//!   §4.9 Parallelism via `r2_kernel::par_for`, not `par_iter`

use r2_kernel::smath;
use r2_oracle::Op;
use r2_types::*;
use std::sync::Arc;

#[inline]
fn first_arg(args: &[EvalArg]) -> RVal { args.first().map(|a| a.value.clone()).unwrap_or(RVal::Null) }
#[inline]
fn nth_arg(args: &[EvalArg], i: usize) -> RVal { args.get(i).map(|a| a.value.clone()).unwrap_or(RVal::Null) }

// ── pure_apply allowlist ────────────────────────────────────────────
//
// Pure-function dispatch for builtins safe to call from threads.
// To extend: add a match arm. Avoid anything that needs engine state.

pub fn pure_apply(name: &str, arg: &RVal) -> Option<Result<RVal, R2Err>> {
    let coerce_reals = |v: &RVal| -> Option<Vec<Real>> {
        match v {
            RVal::Numeric(vs, _) => Some(vs.as_vec().clone()),
            RVal::Integer(vs, _) => Some(vs.iter().map(|x| x.map(|n| n as f64)).collect()),
            RVal::Logical(vs, _) => Some(vs.iter().map(|x| x.map(|b| if b { 1.0 } else { 0.0 })).collect()),
            RVal::Matrix(m) => Some(m.data.iter().map(|x| if x.is_nan() { None } else { Some(*x) }).collect()),
            _ => None,
        }
    };
    match name {
        // The same reductions as the builtins: r2_types::na rules.
        "sum" | "mean" | "sd" | "var" | "min" | "max" | "prod" => {
            coerce_reals(arg)?;
            let a = [EvalArg { name: None, value: arg.clone() }];
            Some(match name {
                "sum" => r2_stats::bi_sum(&a), "mean" => r2_stats::bi_mean(&a),
                "sd" => r2_stats::bi_sd(&a), "var" => r2_stats::bi_var(&a),
                "min" => r2_stats::bi_min(&a), "max" => r2_stats::bi_max(&a),
                _ => r2_stats::bi_prod(&a),
            })
        }
        "length" => {
            let n = match arg {
                RVal::Numeric(v, _) => v.len(), RVal::Integer(v, _) => v.len(),
                RVal::Character(v, _) => v.len(), RVal::Logical(v, _) => v.len(),
                RVal::List(v, _) => v.len(), RVal::Matrix(m) => m.data.len(),
                RVal::Null => 0, _ => 1,
            };
            Some(Ok(RVal::Integer(vec![Some(n as i32)].into(), Attrs::default())))
        }
        "sqrt" | "abs" | "exp" | "log" | "log2" | "log10" => {
            let v = coerce_reals(arg)?;
            let f: fn(f64) -> f64 = match name {
                "sqrt" => f64::sqrt, "abs" => f64::abs, "exp" => smath::exp,
                "log" => smath::ln, "log2" => smath::log2, "log10" => smath::log10,
                _ => unreachable!(),
            };
            Some(Ok(RVal::Numeric(v.iter().map(|x| x.map(f)).collect(), Attrs::default())))
        }
        _ => None,
    }
}

// ── Helper: run apply over `items` choosing fast/serial/closure path ─

fn map_items<C: EngineCtx + ?Sized>(
    ctx: &mut C, func: &RVal, items: &[RVal], env: &EnvRef,
) -> Result<Vec<RVal>, R2Err> {
    // Fast path: pure builtin, parallel via kernel::par_for.
    if let RVal::BuiltinFn(fname) = func {
        if !items.is_empty() && pure_apply(fname, &items[0]).is_some() {
            // Aggregate-work dispatch: when items vary in size (e.g. a
            // `list(big_vec, small_vec, big_vec)`), the parallel
            // crossover should be based on TOTAL work across components,
            // not on `items.len()` which would mis-classify a 3-component
            // list of 1M-element vectors as "too small for parallel".
            //
            // For all-scalar items (the common vector-mapped case),
            // total_work == items.len() so behavior is unchanged.
            let component_lens: Vec<usize> = items.iter().map(item_work_units).collect();
            let total_work: usize = component_lens.iter().sum();
            let is_heterogeneous = component_lens.iter().any(|&n| n > 1);
            let dispatch_op = if is_heterogeneous { r2_oracle::Op::ListMap } else { Op::PerElementMap };
            let dispatch_shape = r2_oracle::Shape::n(total_work);
            let fname_owned = fname.to_string();
            let items_owned = items.to_vec();
            // Use par_for's threshold logic via Oracle: ask whether the
            // aggregate work crosses the parallel threshold for the
            // appropriate op, then dispatch by index.
            let go_parallel = matches!(
                r2_oracle::dispatch(dispatch_op, dispatch_shape),
                r2_oracle::Backend::Rayon
            );
            let results: Vec<Result<RVal, R2Err>> = if go_parallel {
                // Use the bypass-Oracle Rayon helper since we've already
                // made the dispatch decision above with the right Op +
                // aggregate work.
                r2_kernel::par_for_rayon(items.len(), move |i| {
                    pure_apply(&fname_owned, &items_owned[i]).unwrap_or(Ok(RVal::Null))
                })
            } else {
                (0..items.len()).map(|i| {
                    pure_apply(&fname_owned, &items_owned[i]).unwrap_or(Ok(RVal::Null))
                }).collect()
            };
            return results.into_iter().collect();
        }
    }
    // Closure / non-pure builtin: sequential engine callback.
    // (Parallel closure dispatch would require Send+Sync on the engine
    // context, which we don't have. Pure builtins above are the parallel
    // path; closures stay sequential.)
    let mut r = Vec::with_capacity(items.len());
    for item in items {
        let call_args = vec![EvalArg { name: None, value: item.clone() }];
        r.push(ctx.ctx_call_fn(func, &call_args, env)?);
    }
    Ok(r)
}

/// FUN's extra arguments (R's `...` of lapply / sapply / vapply): every
/// argument after the first `npos` positional ones, except the function's
/// own named ones.
fn fun_extras(a: &[EvalArg], npos: usize, own: &[&str]) -> Vec<EvalArg> {
    let named_own = a.iter().filter(|e| e.name.as_deref().is_some_and(|n| own.contains(&n))).count();
    let skip = npos.saturating_sub(named_own.min(2));
    let mut pos = 0;
    a.iter().filter(|e| match e.name.as_deref() {
        Some(n) => !own.contains(&n) && !n.starts_with('_'),
        None => { pos += 1; pos > skip }
    }).cloned().collect()
}

/// [`map_items`] with FUN's extra arguments appended to every call.
fn map_items_extra<C: EngineCtx + ?Sized>(ctx: &mut C, func: &RVal, items: &[RVal], extra: &[EvalArg], env: &EnvRef)
    -> Result<Vec<RVal>, R2Err> {
    if extra.is_empty() { return map_items(ctx, func, items, env); }
    items.iter().map(|item| {
        let mut call_args = vec![EvalArg { name: None, value: item.clone() }];
        call_args.extend(extra.iter().cloned());
        ctx.ctx_call_fn(func, &call_args, env)
    }).collect()
}

/// Per-item work units for ListMap dispatch — captures the natural
/// "size" of each RVal variant so Oracle compares apples to apples.
fn item_work_units(v: &RVal) -> usize {
    match v {
        RVal::Numeric(r, _)   => r.len_fast(),
        RVal::Integer(r, _)   => r.len(),
        RVal::Logical(r, _)   => r.len(),
        RVal::Character(r, _) => r.len(),
        RVal::Raw(r, _)       => r.len(),
        RVal::List(items, _)     => items.len(),
        RVal::Matrix(m)       => m.nrow.saturating_mul(m.ncol),
        RVal::DataFrame(df)   => df.nrow().saturating_mul(df.ncol()),
        _ => 1,
    }
}

// ── lapply ──────────────────────────────────────────────────────────

pub fn bi_lapply<C: EngineCtx + ?Sized>(ctx: &mut C, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = first_arg(a);
    let func = nth_arg(a, 1);
    let items = x.to_items()?;
    let results = map_items_extra(ctx, &func, &items, &fun_extras(a, 2, &["X", "FUN"]), env)?;
    // R: the result keeps names(X)
    let names = result_names(&x, true, false, results.len());
    Ok(RVal::list(results.into_iter().enumerate().map(|(i, v)| (names.as_ref().map(|n| n[i].clone()), v)).collect()))
}

// ── sapply ──────────────────────────────────────────────────────────

pub fn bi_sapply<C: EngineCtx + ?Sized>(ctx: &mut C, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = first_arg(a);
    let func = nth_arg(a, 1);
    let items = x.to_items()?;
    let results = map_items_extra(ctx, &func, &items, &fun_extras(a, 2, &["X", "FUN", "simplify", "USE.NAMES"]), env)?;
    // R's simplification: length-1 atomic results combine as c() would
    // (logical < integer < double < character), named by a character X.
    let x_names = result_names(&x, use_names(a), true, results.len());
    if !simplify(a) { return Ok(listed(results, x_names.as_ref())); }
    match simplify_scalars(&results)? {
        Some(mut v) => {
            if let (Some(ns), RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at)) = (&x_names, &mut v) {
                if at.names.is_none() { at.names = Some(ns.clone()); }
            }
            Ok(v)
        }
        None => match columns_joined(&results, || joined(&results), x_names.clone())? {
            Some(m) => Ok(m),
            None => Ok(listed(results, x_names.as_ref())),
        },
    }
}

/// `USE.NAMES` (TRUE unless given FALSE).
fn use_names(a: &[EvalArg]) -> bool {
    !matches!(arg_named(a, "USE.NAMES"), Some(RVal::Logical(v, _)) if v.first() == Some(&Some(false)))
}

/// The names an apply result carries, as R: X's names (a data frame's
/// columns, a list's or a vector's names) and, for sapply/vapply
/// (`char_values`), a character X's own values when it has no names.
fn result_names(x: &RVal, use_names: bool, char_values: bool, n: usize) -> Option<Vec<Arc<str>>> {
    if !use_names { return None; }
    match x {
        RVal::DataFrame(df) => Some(df.columns.iter().map(|(n, _)| n.clone()).collect()),
        RVal::List(items, _) if items.iter().any(|(n, _)| n.is_some()) =>
            Some(items.iter().map(|(n, _)| n.clone().unwrap_or_else(|| Arc::from(""))).collect()),
        RVal::Character(xs, at) => at.names.clone().or_else(|| char_values.then(||
            xs.iter().map(|s| s.clone().unwrap_or_else(|| Arc::from("NA"))).collect())),
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) => at.names.clone(),
        _ => None,
    }.filter(|v| v.len() == n)
}

/// `c(results...)` when every result is a length-1 atomic vector, else None.
fn simplify_scalars(results: &[RVal]) -> Result<Option<RVal>, R2Err> {
    let scalar = |r: &RVal| matches!(r, RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..) | RVal::Character(..))
        && rval_length(r) == 1;
    if results.is_empty() || !results.iter().all(scalar) { return Ok(None); }
    let args: Vec<EvalArg> = results.iter().map(|r| EvalArg { name: None, value: r.clone() }).collect();
    crate::concat::bi_c(&args).map(Some)
}

// ── vapply (type-strict sapply) ─────────────────────────────────────

pub fn bi_vapply<C: EngineCtx + ?Sized>(ctx: &mut C, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = first_arg(a);
    let func = nth_arg(a, 1);
    // a[2] is FUN.VALUE — accepted but not enforced in current impl.
    let items = x.to_items()?;
    let results = map_items_extra(ctx, &func, &items, &fun_extras(a, 3, &["X", "FUN", "FUN.VALUE", "USE.NAMES"]), env)?;
    if results.is_empty() { return Ok(RVal::Numeric(Vec::<Real>::new().into(), Attrs::default())); }
    let names = result_names(&x, use_names(a), true, results.len());
    let mut v = match simplify_scalars(&results)? {
        Some(v) => v,
        None => return columns_joined(&results, || joined(&results), names)?.ok_or_else(|| R2Err {
            msg: "values must be the same length".into(), kind: ErrKind::Type }),
    };
    if let (Some(ns), RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at))
        = (result_names(&x, use_names(a), true, results.len()), &mut v) {
        if at.names.is_none() { at.names = Some(ns); }
    }
    Ok(v)
}

// ── mapply (multivariate apply) ─────────────────────────────────────

pub fn bi_mapply<C: EngineCtx + ?Sized>(ctx: &mut C, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    if a.len() < 2 {
        return Err(R2Err { msg: "mapply: needs FUN + at least one input".into(), kind: ErrKind::Runtime });
    }
    let func = first_arg(a);
    let inputs: Vec<Vec<RVal>> = (1..a.len())
        .map(|i| nth_arg(a, i).to_items().unwrap_or_default())
        .collect();
    let max_len = inputs.iter().map(|v| v.len()).max().unwrap_or(0);
    if max_len == 0 { return Ok(RVal::list(vec![])); }

    // Single-input pure-builtin fast path
    if inputs.len() == 1 {
        if let RVal::BuiltinFn(fname) = &func {
            if pure_apply(fname, &inputs[0][0]).is_some() {
                let results = map_items(ctx, &func, &inputs[0], env)?;
                let mut nums = Vec::new(); let mut all_num = true;
                for r in &results {
                    match r {
                        RVal::Numeric(v, _) if v.len() == 1 => nums.push(v[0]),
                        _ => { all_num = false; break; }
                    }
                }
                return if all_num { Ok(RVal::Numeric(nums.into(), Attrs::default())) }
                else { Ok(RVal::list(results.into_iter().map(|v| (None, v)).collect())) };
            }
        }
    }

    // General serial path: zip with R-style recycling.
    let mut results = Vec::with_capacity(max_len);
    for i in 0..max_len {
        let call_args: Vec<EvalArg> = inputs.iter().map(|input| {
            let idx = if input.is_empty() { 0 } else { i % input.len() };
            EvalArg { name: None, value: input.get(idx).cloned().unwrap_or(RVal::Null) }
        }).collect();
        results.push(ctx.ctx_call_fn(&func, &call_args, env)?);
    }
    let mut nums = Vec::new(); let mut all_num = true;
    for r in &results {
        match r {
            RVal::Numeric(v, _) if v.len() == 1 => nums.push(v[0]),
            _ => { all_num = false; break; }
        }
    }
    if all_num { Ok(RVal::Numeric(nums.into(), Attrs::default())) }
    else { Ok(RVal::list(results.into_iter().map(|v| (None, v)).collect())) }
}

// ── apply (matrix margin = 1 row / 2 col) ───────────────────────────

/// `apply(X, MARGIN, FUN, ..., simplify = TRUE)` over rows (1), columns (2) or
/// cells (`c(1, 2)`). A data frame goes through `as.matrix`, so text cells
/// stay text. Each slice carries the names of the other side, and results
/// simplify as R's: one value each makes a named vector, one length a matrix.
pub fn bi_apply<C: EngineCtx + ?Sized>(ctx: &mut C, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let runtime = |msg: &str| R2Err { msg: msg.into(), kind: ErrKind::Runtime };
    let mut x = first_arg(a);
    if matches!(x, RVal::DataFrame(_)) {
        x = ctx.ctx_call_fn(&RVal::BuiltinFn(Arc::from("as.matrix")), &[EvalArg { name: None, value: x }], env)?;
    }
    let shape = shape_of(&x).ok_or_else(|| runtime("dim(X) must have a positive length"))?;
    let own = |n: &str, pos: usize| arg_named(a, n).unwrap_or_else(|| nth_arg(a, pos));
    let (margin, func) = (own("MARGIN", 1).as_reals()?, own("FUN", 2));
    let extra: Vec<EvalArg> = a.iter().enumerate()
        .filter(|(i, e)| match e.name.as_deref() { Some(n) => !matches!(n, "X" | "MARGIN" | "FUN" | "simplify"), None => *i > 2 })
        .map(|(_, e)| e.clone()).collect();
    let (nrow, ncol) = (shape.nrow, shape.ncol);
    // a numeric matrix gives its slices without a copy of the whole
    let numbers: Option<&[f64]> = if let RVal::Matrix(m) = &x { Some(&m.data) } else { None };
    let cells = if numbers.is_some() { RVal::Null } else { cells_of(&x) };
    let slice = |idx: &mut dyn Iterator<Item = usize>| match numbers {
        Some(d) => RVal::Numeric(idx.map(|k| Some(d[k]).filter(|v| !v.is_nan())).collect::<Vec<Real>>().into(), Attrs::default()),
        None => take(&cells, &idx.collect::<Vec<_>>()),
    };
    if margin == [Some(1.0), Some(2.0)] {
        let items: Vec<RVal> = (0..nrow * ncol).map(|k| slice(&mut std::iter::once(k))).collect();
        let results = map_items_extra(ctx, &func, &items, &extra, env)?;
        return match simplify_scalars(&results)? {
            Some(v) => with_shape(&v, shape),
            None => Ok(RVal::list(results.into_iter().map(|v| (None, v)).collect())),
        };
    }
    let by_row = match margin[..] {
        [Some(m)] if m == 1.0 => true,
        [Some(m)] if m == 2.0 => false,
        _ => return Err(runtime("'MARGIN' does not match dim(X)")),
    };
    let (count, own_names, slice_names) = if by_row { (nrow, shape.rows, shape.cols) } else { (ncol, shape.cols, shape.rows) };
    let items: Vec<RVal> = (0..count).map(|k| {
        let v = if by_row { slice(&mut (0..ncol).map(|j| j * nrow + k)) } else { slice(&mut (k * nrow..(k + 1) * nrow)) };
        named(v, slice_names.as_ref())
    }).collect();
    let results = map_items_extra(ctx, &func, &items, &extra, env)?;
    if !simplify(a) { return Ok(listed(results, own_names.as_ref())); }
    if let Some(v) = simplify_scalars(&results)? { return Ok(named(cells_of(&v), own_names.as_ref())); }
    match columns_joined(&results, || joined(&results), own_names.clone())? {
        Some(m) => Ok(m),
        None => Ok(listed(results, own_names.as_ref())),
    }
}

/// `simplify` (TRUE unless given FALSE).
fn simplify(a: &[EvalArg]) -> bool {
    !matches!(arg_named(a, "simplify"), Some(RVal::Logical(v, _)) if v.first() == Some(&Some(false)))
}

/// `c(results...)`.
fn joined(results: &[RVal]) -> Result<RVal, R2Err> {
    crate::concat::bi_c(&results.iter().map(|r| EvalArg { name: None, value: cells_of(r) }).collect::<Vec<_>>())
}

fn listed(results: Vec<RVal>, names: Option<&Vec<Arc<str>>>) -> RVal {
    RVal::list(results.into_iter().enumerate().map(|(i, v)| (names.map(|n| n[i].clone()), v)).collect())
}

/// An atomic vector with these names, when there are any.
fn named(mut v: RVal, names: Option<&Vec<Arc<str>>>) -> RVal {
    if let (Some(n), RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at)) = (names, &mut v) {
        at.names = Some(n.clone());
    }
    v
}

// tapply / aggregate / by / rowsum live in grouped.rs (the grouping block).

#[inline]
fn arg_named(a: &[EvalArg], name: &str) -> Option<RVal> {
    a.iter().find(|ea| ea.name.as_ref().map(|n| n.as_ref()) == Some(name)).map(|ea| ea.value.clone())
}

/// `do.call(func, list_of_args)` — Phase R.7.
/// Calls `func` with the entries of `list_of_args` as arguments.
pub fn bi_do_call<C: EngineCtx + ?Sized>(
    ctx: &mut C, a: &[EvalArg], env: &EnvRef,
) -> Result<RVal, R2Err> {
    let func = a.first().map(|x| x.value.clone()).unwrap_or(RVal::Null);
    let arg_list = match a.get(1).map(|x| &x.value) {
        Some(RVal::List(items, _)) => items.clone(),
        _ => return Err(R2Err {
            msg: "do.call needs list of arguments".into(),
            kind: ErrKind::Type,
        }),
    };
    let ea: Vec<EvalArg> = arg_list.into_iter()
        .map(|(name, val)| EvalArg { name, value: val })
        .collect();
    ctx.ctx_call_fn(&func, &ea, env)
}
