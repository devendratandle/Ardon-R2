//! Pieces of the reduction kernels: one element, one reduction, one wave of them, scalar or SIMD.

use cranelift::prelude::*;
use crate::clif::block_args;
use r2_types::BinOp;
use std::collections::HashMap;
use crate::*;

// ── Phase J.4 brick 2 — multi-reduction scalar kernels ───────────────
//
// Compiles a scalar-returning function whose body *combines several whole-
// vector reductions* — the shape the single-reduction paths can't express:
//   function(x, y) sum(x*y) / sum(x*x)                 (regression coefficient)
//   function(x)    { m <- mean(x); sum((x-m)*(x-m)) }  (centred sum / variance)
//   function(x, y) { mx<-mean(x); my<-mean(y); sum((x-mx)*(y-my)) } (covariance)
//
// Each `sum`/`prod`/`mean` emits its own fused loop (no intermediate vector is
// ever materialised); scalar locals thread between the loops as plain SSA
// values. Reuses the `Vector1/2ToScalar` ABI (`(ptr[,ptr],len)->f64`) and the
// existing engine dispatch — no new ABI surface.

pub(crate) struct Kctx<'a> {
    pub(crate) x_ptr: Value,
    pub(crate) y_ptr: Option<Value>,
    pub(crate) len: Value,   // i64 element count
    pub(crate) len_f: Value, // f64 element count (for mean / length)
    pub(crate) names: &'a [std::sync::Arc<str>],
    pub(crate) math: &'a HashMap<&'static str, cranelift::prelude::codegen::ir::FuncRef>,
    /// J.4 vector state — loop-carried vectors: name → scratch base pointer
    /// (length-n f64 buffer allocated at kernel entry, freed at exit). Element
    /// loads for these join the input params in every wave / map pass.
    pub(crate) carried: std::cell::RefCell<HashMap<std::sync::Arc<str>, Value>>,
}

/// Does `e` evaluate to a VECTOR — a bare vector name (input param or carried
/// buffer) under element-wise operations? Reductions collapse to scalar.
pub(crate) fn is_vector_expr(e: &r2_types::Expr, vec_names: &[std::sync::Arc<str>]) -> bool {
    use r2_types::Expr::*;
    match e {
        Symbol(s) => vec_names.iter().any(|n| n.as_ref() == s.as_ref()),
        Unary { expr, .. } => is_vector_expr(expr, vec_names),
        Binary { lhs, rhs, .. } => is_vector_expr(lhs, vec_names) || is_vector_expr(rhs, vec_names),
        If { cond, then, else_ } => is_vector_expr(cond, vec_names) || is_vector_expr(then, vec_names)
            || else_.as_ref().map_or(false, |x| is_vector_expr(x, vec_names)),
        Call { func, args } => {
            if matches!(func.as_ref(), Symbol(s) if matches!(s.as_ref(), "sum" | "prod" | "mean" | "length")) {
                return false;
            }
            args.iter().any(|a| is_vector_expr(&a.value, vec_names))
        }
        _ => false,
    }
}

/// Pre-scan (program order, through loop bodies): every Assign target whose
/// rhs is vector-valued needs a scratch buffer. Matches the runtime
/// classification in `emit_kernel_prologue` exactly.
pub(crate) fn collect_carried_vectors(stmts: &[r2_types::Expr], param_names: &[std::sync::Arc<str>], out: &mut Vec<std::sync::Arc<str>>) {
    use r2_types::Expr::*;
    for st in stmts {
        match st {
            Assign { target, value, .. } => {
                if let Symbol(n) = target.as_ref() {
                    let known: Vec<std::sync::Arc<str>> =
                        param_names.iter().chain(out.iter()).cloned().collect();
                    if is_vector_expr(value, &known) && !out.iter().any(|c| c.as_ref() == n.as_ref()) {
                        out.push(n.clone());
                    }
                }
            }
            For { body, .. } | While { body, .. } => {
                let inner: Vec<r2_types::Expr> = match body.as_ref() {
                    Block(b) => b.clone(),
                    single => vec![single.clone()],
                };
                collect_carried_vectors(&inner, param_names, out);
            }
            _ => {}
        }
    }
}

/// Load the current element of every carried vector buffer into `env`
/// (F64 scalar or F64X2 two-lane, matching the surrounding loop).
pub(crate) fn load_carried_elems(bcx: &mut FunctionBuilder, k: &Kctx, off: Value, simd: bool, env: &mut HashMap<std::sync::Arc<str>, Value>) {
    let mf = MemFlagsData::trusted();
    for (nm, ptr) in k.carried.borrow().iter() {
        let addr = bcx.ins().iadd(*ptr, off);
        let v = if simd { bcx.ins().load(types::F64X2, mf, addr, 0) }
                else { bcx.ins().load(types::F64, mf, addr, 0) };
        env.insert(nm.clone(), v);
    }
}

/// Emit a pure element-wise expression (inside a reduction loop). `env` maps the
/// vector param names → the loaded element value, and any scalar locals → their
/// (loop-invariant) values. No reductions here — those live at the scalar level.
pub(crate) fn emit_elem(bcx: &mut FunctionBuilder, k: &Kctx, e: &r2_types::Expr, env: &HashMap<std::sync::Arc<str>, Value>) -> JitResult<Value> {
    use r2_types::Expr::*;
    match e {
        NumLit(x) => Ok(bcx.ins().f64const(*x)),
        IntLit(x) => Ok(bcx.ins().f64const(*x as f64)),
        BoolLit(b) => Ok(bcx.ins().f64const(if *b { 1.0 } else { 0.0 })),
        Symbol(s) => env.get(s).copied()
            .ok_or_else(|| JitError::Unsupported(format!("element expr references non-vector `{}`", s))),
        Unary { op, expr } => {
            let v = emit_elem(bcx, k, expr, env)?;
            Ok(match op {
                r2_types::UnOp::Neg => bcx.ins().fneg(v),
                r2_types::UnOp::Pos => v,
                r2_types::UnOp::Not => { let z = bcx.ins().f64const(0.0); cmp_to_f64(bcx, v, z, FloatCC::Equal) }
            })
        }
        Binary { op, lhs, rhs } => {
            let a = emit_elem(bcx, k, lhs, env)?;
            let b = emit_elem(bcx, k, rhs, env)?;
            emit_binop(bcx, k, *op, a, b)
        }
        Call { func, args } => {
            let fname = match func.as_ref() { Symbol(s) => s.clone(), _ => return Err(JitError::Unsupported("call target".into())) };
            let mut av = Vec::with_capacity(args.len());
            for a in args { av.push(emit_elem(bcx, k, &a.value, env)?); }
            emit_math_call(bcx, k, fname.as_ref(), &av)
        }
        If { cond, then, else_ } => {
            let e2 = else_.as_ref().ok_or_else(|| JitError::Unsupported("if without else in element expr".into()))?;
            let c = emit_elem(bcx, k, cond, env)?;
            let t = emit_elem(bcx, k, then, env)?;
            let f = emit_elem(bcx, k, e2, env)?;
            let z = bcx.ins().f64const(0.0);
            let nz = bcx.ins().fcmp(FloatCC::NotEqual, c, z);
            Ok(bcx.ins().select(nz, t, f))
        }
        _ => Err(JitError::Unsupported("unsupported node in element expr".into())),
    }
}

pub(crate) fn emit_binop(bcx: &mut FunctionBuilder, k: &Kctx, op: BinOp, a: Value, b: Value) -> JitResult<Value> {
    Ok(match op {
        BinOp::Add => bcx.ins().fadd(a, b),
        BinOp::Sub => bcx.ins().fsub(a, b),
        BinOp::Mul => bcx.ins().fmul(a, b),
        BinOp::Div => bcx.ins().fdiv(a, b),
        BinOp::Lt => cmp_to_f64(bcx, a, b, FloatCC::LessThan),
        BinOp::Gt => cmp_to_f64(bcx, a, b, FloatCC::GreaterThan),
        BinOp::Le => cmp_to_f64(bcx, a, b, FloatCC::LessThanOrEqual),
        BinOp::Ge => cmp_to_f64(bcx, a, b, FloatCC::GreaterThanOrEqual),
        BinOp::Eq => cmp_to_f64(bcx, a, b, FloatCC::Equal),
        BinOp::Ne => cmp_to_f64(bcx, a, b, FloatCC::NotEqual),
        BinOp::Pow => {
            let f = k.math.get("^").ok_or_else(|| JitError::CraneliftError("pow extern missing".into()))?;
            let call = bcx.ins().call(*f, &[a, b]);
            bcx.inst_results(call)[0]
        }
        other => return Err(JitError::Unsupported(format!("binop {:?}", other))),
    })
}

pub(crate) fn emit_math_call(bcx: &mut FunctionBuilder, k: &Kctx, name: &str, av: &[Value]) -> JitResult<Value> {
    match (name, av.len()) {
        ("sqrt", 1) => return Ok(bcx.ins().sqrt(av[0])),
        ("abs", 1) => return Ok(bcx.ins().fabs(av[0])),
        ("floor", 1) => return Ok(bcx.ins().floor(av[0])),
        ("ceil", 1) => return Ok(bcx.ins().ceil(av[0])),
        ("trunc", 1) => return Ok(bcx.ins().trunc(av[0])),
        ("round", 1) => return Ok(bcx.ins().nearest(av[0])),
        ("min", 2) => return Ok(crate::lower::extreme(bcx, av[0], av[1], FloatCC::LessThan)),
        ("max", 2) => return Ok(crate::lower::extreme(bcx, av[0], av[1], FloatCC::GreaterThan)),
        _ => {}
    }
    let me = find_math_extern(name).ok_or_else(|| JitError::Unsupported(format!("call `{}` unsupported", name)))?;
    if me.arity != av.len() { return Err(JitError::Unsupported(format!("`{}` arity", name))); }
    let f = k.math.get(me.r_name).ok_or_else(|| JitError::CraneliftError(format!("extern `{}` missing", name)))?;
    let call = bcx.ins().call(*f, av);
    Ok(bcx.inst_results(call)[0])
}

/// Emit a fused reduction loop: `acc = identity; for i in 0..len { acc = acc
/// <op> elem(i) }`. `scalar_env` provides loop-invariant locals visible in the
/// element expression. Returns the accumulator value.
pub(crate) fn emit_reduction(bcx: &mut FunctionBuilder, k: &Kctx, elem: &r2_types::Expr, op: FusedReduceOp, scalar_env: &HashMap<std::sync::Arc<str>, Value>) -> JitResult<Value> {
    let header = bcx.create_block();
    let body = bcx.create_block();
    let exit = bcx.create_block();
    bcx.append_block_param(header, types::I64);
    bcx.append_block_param(header, types::F64);
    bcx.append_block_param(body, types::I64);
    bcx.append_block_param(body, types::F64);
    bcx.append_block_param(exit, types::F64);

    let identity = match op { FusedReduceOp::Sum => 0.0, FusedReduceOp::Prod => 1.0 };
    let zero_i = bcx.ins().iconst(types::I64, 0);
    let id_v = bcx.ins().f64const(identity);
    bcx.ins().jump(header, &block_args(&[zero_i, id_v]));

    bcx.switch_to_block(header);
    let i_h = bcx.block_params(header)[0];
    let acc_h = bcx.block_params(header)[1];
    let lt = bcx.ins().icmp(IntCC::SignedLessThan, i_h, k.len);
    bcx.ins().brif(lt, body, &block_args(&[i_h, acc_h]), exit, &block_args(&[acc_h]));

    bcx.switch_to_block(body);
    let i_b = bcx.block_params(body)[0];
    let acc_b = bcx.block_params(body)[1];
    let eight = bcx.ins().iconst(types::I64, 8);
    let off = bcx.ins().imul(i_b, eight);
    let mf = MemFlagsData::trusted();
    let mut env = scalar_env.clone();
    let xa = bcx.ins().iadd(k.x_ptr, off);
    let xv = bcx.ins().load(types::F64, mf, xa, 0);
    env.insert(k.names[0].clone(), xv);
    if let Some(yp) = k.y_ptr {
        let ya = bcx.ins().iadd(yp, off);
        let yv = bcx.ins().load(types::F64, mf, ya, 0);
        if k.names.len() > 1 { env.insert(k.names[1].clone(), yv); }
    }
    load_carried_elems(bcx, k, off, false, &mut env);
    let e = emit_elem(bcx, k, elem, &env)?;
    let new_acc = match op { FusedReduceOp::Sum => bcx.ins().fadd(acc_b, e), FusedReduceOp::Prod => bcx.ins().fmul(acc_b, e) };
    let one = bcx.ins().iconst(types::I64, 1);
    let i_next = bcx.ins().iadd(i_b, one);
    bcx.ins().jump(header, &block_args(&[i_next, new_acc]));

    bcx.switch_to_block(exit);
    Ok(bcx.block_params(exit)[0])
}

/// Is `e` computable with F64X2 SIMD (arithmetic + native-instruction math
/// only — no extern transcendentals, comparisons, or branches)?
pub(crate) fn elem_simd_ok(e: &r2_types::Expr) -> bool {
    use r2_types::Expr::*;
    match e {
        NumLit(_) | IntLit(_) | BoolLit(_) | Symbol(_) => true,
        Unary { op, expr } => matches!(op, r2_types::UnOp::Neg | r2_types::UnOp::Pos) && elem_simd_ok(expr),
        Binary { op, lhs, rhs } => matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
            && elem_simd_ok(lhs) && elem_simd_ok(rhs),
        Call { func, args } => matches!(func.as_ref(), Symbol(s)
            if matches!(s.as_ref(), "sqrt" | "abs" | "floor" | "ceil" | "trunc" | "round"))
            && args.iter().all(|a| elem_simd_ok(&a.value)),
        _ => false,
    }
}

/// Emit an element expression as an `F64X2` SIMD value. `env` maps each vector
/// param name → the 2-lane loaded value and each scalar local → its splatted
/// value. Pre-gated by `elem_simd_ok`, so every node here is representable.
pub(crate) fn emit_elem_simd(bcx: &mut FunctionBuilder, e: &r2_types::Expr, env: &HashMap<std::sync::Arc<str>, Value>) -> JitResult<Value> {
    use r2_types::Expr::*;
    let splat = |bcx: &mut FunctionBuilder, s: Value| bcx.ins().splat(types::F64X2, s);
    match e {
        NumLit(x) => { let s = bcx.ins().f64const(*x); Ok(splat(bcx, s)) }
        IntLit(x) => { let s = bcx.ins().f64const(*x as f64); Ok(splat(bcx, s)) }
        BoolLit(b) => { let s = bcx.ins().f64const(if *b { 1.0 } else { 0.0 }); Ok(splat(bcx, s)) }
        Symbol(s) => env.get(s).copied().ok_or_else(|| JitError::Unsupported(format!("simd elem `{}`", s))),
        Unary { op, expr } => {
            let v = emit_elem_simd(bcx, expr, env)?;
            Ok(match op { r2_types::UnOp::Neg => bcx.ins().fneg(v), _ => v })
        }
        Binary { op, lhs, rhs } => {
            let a = emit_elem_simd(bcx, lhs, env)?;
            let b = emit_elem_simd(bcx, rhs, env)?;
            Ok(match op { BinOp::Add => bcx.ins().fadd(a, b), BinOp::Sub => bcx.ins().fsub(a, b),
                BinOp::Mul => bcx.ins().fmul(a, b), BinOp::Div => bcx.ins().fdiv(a, b),
                _ => return Err(JitError::Unsupported("simd binop".into())) })
        }
        Call { func, args } => {
            let name = match func.as_ref() { Symbol(s) => s.clone(), _ => return Err(JitError::Unsupported("simd call".into())) };
            let mut av = Vec::with_capacity(args.len());
            for a in args { av.push(emit_elem_simd(bcx, &a.value, env)?); }
            Ok(match (name.as_ref(), av.len()) {
                ("sqrt", 1) => bcx.ins().sqrt(av[0]), ("abs", 1) => bcx.ins().fabs(av[0]),
                ("floor", 1) => bcx.ins().floor(av[0]), ("ceil", 1) => bcx.ins().ceil(av[0]),
                ("trunc", 1) => bcx.ins().trunc(av[0]), ("round", 1) => bcx.ins().nearest(av[0]),
                _ => return Err(JitError::Unsupported("simd math".into())),
            })
        }
        _ => Err(JitError::Unsupported("simd elem node".into())),
    }
}

/// SIMD (F64X2) version of `emit_reduction_wave`: a 2-elements-per-iteration
/// main loop with vector accumulators, a horizontal reduce, then a scalar tail
/// for the odd element. Returns `None` if any element expression isn't SIMD-able
/// (caller falls back to the scalar wave) — nothing is emitted in that case.
pub(crate) fn emit_reduction_wave_simd(bcx: &mut FunctionBuilder, k: &Kctx, reds: &[(&r2_types::Expr, FusedReduceOp)], scalar_env: &HashMap<std::sync::Arc<str>, Value>) -> JitResult<Option<Vec<Value>>> {
    if !reds.iter().all(|(e, _)| elem_simd_ok(e)) { return Ok(None); }
    let n = reds.len();

    let simd_hdr = bcx.create_block();
    let simd_body = bcx.create_block();
    let simd_exit = bcx.create_block();
    let rem_hdr = bcx.create_block();
    let rem_body = bcx.create_block();
    let exit = bcx.create_block();
    bcx.append_block_param(simd_hdr, types::I64);
    for _ in 0..n { bcx.append_block_param(simd_hdr, types::F64X2); }
    bcx.append_block_param(simd_exit, types::I64);
    for _ in 0..n { bcx.append_block_param(simd_exit, types::F64X2); }
    bcx.append_block_param(rem_hdr, types::I64);
    for _ in 0..n { bcx.append_block_param(rem_hdr, types::F64); }
    for _ in 0..n { bcx.append_block_param(exit, types::F64); }

    // simd_end = len rounded down to even.
    let simd_end = bcx.ins().band_imm_s(k.len, -2);
    let mut init = Vec::with_capacity(n + 1);
    init.push(bcx.ins().iconst(types::I64, 0));
    for (_, op) in reds {
        let s = bcx.ins().f64const(match op { FusedReduceOp::Sum => 0.0, FusedReduceOp::Prod => 1.0 });
        init.push(bcx.ins().splat(types::F64X2, s));
    }
    bcx.ins().jump(simd_hdr, &block_args(&init));

    // SIMD header: while i < simd_end.
    bcx.switch_to_block(simd_hdr);
    let hp: Vec<Value> = bcx.block_params(simd_hdr).to_vec();
    let cond = bcx.ins().icmp(IntCC::SignedLessThan, hp[0], simd_end);
    // simd_body has no params (it reads the header's param Values directly via
    // dominance); simd_exit takes (i, accs...).
    bcx.ins().brif(cond, simd_body, &[], simd_exit, &block_args(&hp));

    // SIMD body: load 2 lanes, accumulate.
    bcx.switch_to_block(simd_body);
    let bp: Vec<Value> = bcx.block_params(simd_hdr).to_vec(); // same values (single pred)
    let i_b = bp[0];
    let eight = bcx.ins().iconst(types::I64, 8);
    let off = bcx.ins().imul(i_b, eight);
    let mf = MemFlagsData::trusted();
    let mut env: HashMap<std::sync::Arc<str>, Value> = HashMap::new();
    for (nm, v) in scalar_env { let sp = bcx.ins().splat(types::F64X2, *v); env.insert(nm.clone(), sp); }
    let xa = bcx.ins().iadd(k.x_ptr, off);
    env.insert(k.names[0].clone(), bcx.ins().load(types::F64X2, mf, xa, 0));
    if let Some(yp) = k.y_ptr {
        let ya = bcx.ins().iadd(yp, off);
        let yv = bcx.ins().load(types::F64X2, mf, ya, 0);
        if k.names.len() > 1 { env.insert(k.names[1].clone(), yv); }
    }
    load_carried_elems(bcx, k, off, true, &mut env);
    let mut nxt = Vec::with_capacity(n + 1);
    let two = bcx.ins().iconst(types::I64, 2);
    nxt.push(bcx.ins().iadd(i_b, two));
    for (j, (elem, op)) in reds.iter().enumerate() {
        let e = emit_elem_simd(bcx, elem, &env)?;
        let acc = bp[1 + j];
        nxt.push(match op { FusedReduceOp::Sum => bcx.ins().fadd(acc, e), FusedReduceOp::Prod => bcx.ins().fmul(acc, e) });
    }
    bcx.ins().jump(simd_hdr, &block_args(&nxt));

    // SIMD exit: horizontal-reduce each vector accumulator to a scalar.
    bcx.switch_to_block(simd_exit);
    let ep: Vec<Value> = bcx.block_params(simd_exit).to_vec();
    let i_rem = ep[0];
    let mut scalars = Vec::with_capacity(n + 1);
    scalars.push(i_rem);
    for (j, (_, op)) in reds.iter().enumerate() {
        let v = ep[1 + j];
        let l0 = bcx.ins().extractlane(v, 0);
        let l1 = bcx.ins().extractlane(v, 1);
        scalars.push(match op { FusedReduceOp::Sum => bcx.ins().fadd(l0, l1), FusedReduceOp::Prod => bcx.ins().fmul(l0, l1) });
    }
    bcx.ins().jump(rem_hdr, &block_args(&scalars));

    // Remainder header: while i < len (0 or 1 iterations).
    bcx.switch_to_block(rem_hdr);
    let rp: Vec<Value> = bcx.block_params(rem_hdr).to_vec();
    let rcond = bcx.ins().icmp(IntCC::SignedLessThan, rp[0], k.len);
    // rem_body has no params (reads rem_hdr's directly); exit takes (accs...).
    bcx.ins().brif(rcond, rem_body, &[], exit, &block_args(&rp[1..]));

    // Remainder body: scalar accumulate one element.
    bcx.switch_to_block(rem_body);
    let rbp: Vec<Value> = bcx.block_params(rem_hdr).to_vec();
    let i_r = rbp[0];
    let eight_r = bcx.ins().iconst(types::I64, 8); // fresh: simd_body's `eight` doesn't dominate here
    let off_r = bcx.ins().imul(i_r, eight_r);
    let mut env_r: HashMap<std::sync::Arc<str>, Value> = scalar_env.clone();
    let xar = bcx.ins().iadd(k.x_ptr, off_r);
    env_r.insert(k.names[0].clone(), bcx.ins().load(types::F64, mf, xar, 0));
    if let Some(yp) = k.y_ptr {
        let yar = bcx.ins().iadd(yp, off_r);
        let yvr = bcx.ins().load(types::F64, mf, yar, 0);
        if k.names.len() > 1 { env_r.insert(k.names[1].clone(), yvr); }
    }
    load_carried_elems(bcx, k, off_r, false, &mut env_r);
    let mut nxt_r = Vec::with_capacity(n + 1);
    let one = bcx.ins().iconst(types::I64, 1);
    nxt_r.push(bcx.ins().iadd(i_r, one));
    for (j, (elem, op)) in reds.iter().enumerate() {
        let e = emit_elem(bcx, k, elem, &env_r)?;
        let acc = rbp[1 + j];
        nxt_r.push(match op { FusedReduceOp::Sum => bcx.ins().fadd(acc, e), FusedReduceOp::Prod => bcx.ins().fmul(acc, e) });
    }
    bcx.ins().jump(rem_hdr, &block_args(&nxt_r));

    bcx.switch_to_block(exit);
    Ok(Some(bcx.block_params(exit).to_vec()))
}

/// Phase J.4 brick 4 — emit a *single* loop that computes several reductions at
/// once (one accumulator each), loading each vector element just once. The
/// reductions' element expressions typically share sub-terms (e.g. `x[i]-mx`);
/// Cranelift's value numbering folds those to one computation. Matches what a
/// hand-written native `cor`/`cov` does: one pass for `sxy`,`sxx`,`syy`.
pub(crate) fn emit_reduction_wave(bcx: &mut FunctionBuilder, k: &Kctx, reds: &[(&r2_types::Expr, FusedReduceOp)], scalar_env: &HashMap<std::sync::Arc<str>, Value>) -> JitResult<Vec<Value>> {
    let n = reds.len();
    let header = bcx.create_block();
    let body = bcx.create_block();
    let exit = bcx.create_block();
    bcx.append_block_param(header, types::I64);
    for _ in 0..n { bcx.append_block_param(header, types::F64); }
    bcx.append_block_param(body, types::I64);
    for _ in 0..n { bcx.append_block_param(body, types::F64); }
    for _ in 0..n { bcx.append_block_param(exit, types::F64); }

    let mut init_args = Vec::with_capacity(n + 1);
    init_args.push(bcx.ins().iconst(types::I64, 0));
    for (_, op) in reds { init_args.push(bcx.ins().f64const(match op { FusedReduceOp::Sum => 0.0, FusedReduceOp::Prod => 1.0 })); }
    bcx.ins().jump(header, &block_args(&init_args));

    bcx.switch_to_block(header);
    let hp: Vec<Value> = bcx.block_params(header).to_vec();
    let i_h = hp[0];
    let lt = bcx.ins().icmp(IntCC::SignedLessThan, i_h, k.len);
    let then_args: Vec<Value> = hp.clone();          // (i, accs...)
    let else_args: Vec<Value> = hp[1..].to_vec();    // (accs...)
    bcx.ins().brif(lt, body, &block_args(&then_args), exit, &block_args(&else_args));

    bcx.switch_to_block(body);
    let bp: Vec<Value> = bcx.block_params(body).to_vec();
    let i_b = bp[0];
    let eight = bcx.ins().iconst(types::I64, 8);
    let off = bcx.ins().imul(i_b, eight);
    let mf = MemFlagsData::trusted();
    let mut env = scalar_env.clone();
    let xa = bcx.ins().iadd(k.x_ptr, off);
    let xv = bcx.ins().load(types::F64, mf, xa, 0);
    env.insert(k.names[0].clone(), xv);
    if let Some(yp) = k.y_ptr {
        let ya = bcx.ins().iadd(yp, off);
        let yv = bcx.ins().load(types::F64, mf, ya, 0);
        if k.names.len() > 1 { env.insert(k.names[1].clone(), yv); }
    }
    load_carried_elems(bcx, k, off, false, &mut env);
    let mut next = Vec::with_capacity(n + 1);
    let one = bcx.ins().iconst(types::I64, 1);
    next.push(bcx.ins().iadd(i_b, one));
    for (j, (elem, op)) in reds.iter().enumerate() {
        let e = emit_elem(bcx, k, elem, &env)?;
        let acc = bp[1 + j];
        next.push(match op { FusedReduceOp::Sum => bcx.ins().fadd(acc, e), FusedReduceOp::Prod => bcx.ins().fmul(acc, e) });
    }
    bcx.ins().jump(header, &block_args(&next));

    bcx.switch_to_block(exit);
    Ok(bcx.block_params(exit).to_vec())
}

/// Emit a scalar expression whose leaves are reductions, scalar locals,
/// literals, and scalar math — combined by arithmetic.
pub(crate) fn emit_scalar(bcx: &mut FunctionBuilder, k: &Kctx, e: &r2_types::Expr, scalar_env: &HashMap<std::sync::Arc<str>, Value>) -> JitResult<Value> {
    use r2_types::Expr::*;
    let is_vec = |s: &str| k.names.iter().any(|n| n.as_ref() == s)
        || k.carried.borrow().contains_key(s);
    match e {
        // Scalar if/else as a value (adaptive updates: `b <- if (g>0) a else c`).
        // Lowered branch-free via `select`: both arms are pure scalar exprs, so
        // evaluating both is safe (an untaken arm's NaN is discarded).
        If { cond, then, else_ } => {
            let e2 = else_.as_ref().ok_or_else(|| JitError::Unsupported("scalar if without else".into()))?;
            let c = emit_scalar(bcx, k, cond, scalar_env)?;
            let t = emit_scalar(bcx, k, then, scalar_env)?;
            let f = emit_scalar(bcx, k, e2, scalar_env)?;
            let z = bcx.ins().f64const(0.0);
            let nz = bcx.ins().fcmp(FloatCC::NotEqual, c, z);
            Ok(bcx.ins().select(nz, t, f))
        }
        NumLit(x) => Ok(bcx.ins().f64const(*x)),
        IntLit(x) => Ok(bcx.ins().f64const(*x as f64)),
        BoolLit(b) => Ok(bcx.ins().f64const(if *b { 1.0 } else { 0.0 })),
        Symbol(s) => {
            if is_vec(s) { return Err(JitError::Unsupported(format!("bare vector `{}` used as scalar", s))); }
            scalar_env.get(s).copied().ok_or_else(|| JitError::Unsupported(format!("unknown scalar `{}`", s)))
        }
        Unary { op, expr } => {
            let v = emit_scalar(bcx, k, expr, scalar_env)?;
            Ok(match op { r2_types::UnOp::Neg => bcx.ins().fneg(v), r2_types::UnOp::Pos => v,
                r2_types::UnOp::Not => { let z = bcx.ins().f64const(0.0); cmp_to_f64(bcx, v, z, FloatCC::Equal) } })
        }
        Binary { op, lhs, rhs } => {
            let a = emit_scalar(bcx, k, lhs, scalar_env)?;
            let b = emit_scalar(bcx, k, rhs, scalar_env)?;
            emit_binop(bcx, k, *op, a, b)
        }
        Call { func, args } => {
            let fname = match func.as_ref() { Symbol(s) => s.clone(), _ => return Err(JitError::Unsupported("call target".into())) };
            match (fname.as_ref(), args.len()) {
                ("sum", 1) => emit_reduction(bcx, k, &args[0].value, FusedReduceOp::Sum, scalar_env),
                ("prod", 1) => emit_reduction(bcx, k, &args[0].value, FusedReduceOp::Prod, scalar_env),
                ("mean", 1) => {
                    let s = emit_reduction(bcx, k, &args[0].value, FusedReduceOp::Sum, scalar_env)?;
                    Ok(bcx.ins().fdiv(s, k.len_f))
                }
                ("length", 1) => match &args[0].value {
                    Symbol(v) if is_vec(v) => Ok(k.len_f),
                    _ => Err(JitError::Unsupported("length of non-vector".into())),
                },
                _ => {
                    let mut av = Vec::with_capacity(args.len());
                    for a in args { av.push(emit_scalar(bcx, k, &a.value, scalar_env)?); }
                    emit_math_call(bcx, k, fname.as_ref(), &av)
                }
            }
        }
        _ => Err(JitError::Unsupported("unsupported node in scalar body".into())),
    }
}

/// Does `e` reference any symbol in `names`? Used to decide whether a reduction
/// can join the current fused wave (it cannot if its element expr depends on a
/// scalar local being produced by another reduction in the same wave).
pub(crate) fn expr_refs_any(e: &r2_types::Expr, names: &std::collections::HashSet<std::sync::Arc<str>>) -> bool {
    use r2_types::Expr::*;
    match e {
        Symbol(s) => names.contains(s),
        Unary { expr, .. } => expr_refs_any(expr, names),
        Binary { lhs, rhs, .. } => expr_refs_any(lhs, names) || expr_refs_any(rhs, names),
        Call { func, args } => expr_refs_any(func, names) || args.iter().any(|a| expr_refs_any(&a.value, names)),
        If { cond, then, else_ } => expr_refs_any(cond, names) || expr_refs_any(then, names)
            || else_.as_ref().map_or(false, |x| expr_refs_any(x, names)),
        _ => false,
    }
}

/// Emit the pending reduction batch as one fused loop and bind each result
/// (dividing by `len` for `mean`) into `scalar_env`; then clear the batch.
pub(crate) fn flush_wave(
    bcx: &mut FunctionBuilder, k: &Kctx,
    batch: &mut Vec<(std::sync::Arc<str>, &r2_types::Expr, FusedReduceOp, bool)>,
    batch_names: &mut std::collections::HashSet<std::sync::Arc<str>>,
    scalar_env: &mut HashMap<std::sync::Arc<str>, Value>,
) -> JitResult<()> {
    if batch.is_empty() { return Ok(()); }
    let reds: Vec<(&r2_types::Expr, FusedReduceOp)> = batch.iter().map(|(_, e, op, _)| (*e, *op)).collect();
    // Prefer the F64X2 SIMD wave; fall back to the scalar wave if any element
    // expression isn't SIMD-representable (transcendentals, branches, …).
    let vals = match emit_reduction_wave_simd(bcx, k, &reds, scalar_env)? {
        Some(v) => v,
        None => emit_reduction_wave(bcx, k, &reds, scalar_env)?,
    };
    for ((name, _, _, is_mean), v) in batch.iter().zip(vals.into_iter()) {
        let bound = if *is_mean { bcx.ins().fdiv(v, k.len_f) } else { v };
        scalar_env.insert(name.clone(), bound);
    }
    batch.clear();
    batch_names.clear();
    Ok(())
}
