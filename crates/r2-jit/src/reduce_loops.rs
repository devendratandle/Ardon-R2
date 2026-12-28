//! The loops of the reduction kernels: vector maps, counted loops and while.

use cranelift::prelude::*;
use crate::clif::block_args;
use r2_types::BinOp;
use std::collections::HashMap;
use crate::*;

/// Process a kernel body's leading `local <- <scalar>` assignments into
/// `scalar_env`, batching independent reductions into fused waves. Shared by the
/// scalar-return and vector-return kernels.
/// J.4 vector state — emit one element-wise map pass `out[i] = elem(...)` over
/// the full length: F64X2 two-wide main loop (when the expression is
/// SIMD-clean) + scalar tail. Loads input params AND carried buffers; `out_ptr`
/// may itself be one of the carried buffers (same-index read-then-write is
/// safe for pure element expressions). Used for carried-vector updates and the
/// kernel's final vector output.
pub(crate) fn emit_map_pass(
    bcx: &mut FunctionBuilder,
    k: &Kctx,
    elem: &r2_types::Expr,
    scalar_env: &HashMap<std::sync::Arc<str>, Value>,
    out_ptr: Value,
) -> JitResult<()> {
    let simd_ok = elem_simd_ok(elem);
    let mf = MemFlagsData::trusted();
    let rhdr = bcx.create_block();
    let rbody = bcx.create_block();
    let exit = bcx.create_block();
    bcx.append_block_param(rhdr, types::I64);

    if simd_ok {
        let shdr = bcx.create_block();
        let sbody = bcx.create_block();
        bcx.append_block_param(shdr, types::I64);
        let simd_end = bcx.ins().band_imm_s(k.len, -2);
        let zero = bcx.ins().iconst(types::I64, 0);
        bcx.ins().jump(shdr, &block_args(&[zero]));

        bcx.switch_to_block(shdr);
        let i_sh = bcx.block_params(shdr)[0];
        let scond = bcx.ins().icmp(IntCC::SignedLessThan, i_sh, simd_end);
        bcx.ins().brif(scond, sbody, &[], rhdr, &block_args(&[i_sh]));

        bcx.switch_to_block(sbody);
        let eight = bcx.ins().iconst(types::I64, 8);
        let off = bcx.ins().imul(i_sh, eight);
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
        let v = emit_elem_simd(bcx, elem, &env)?;
        let oa = bcx.ins().iadd(out_ptr, off);
        bcx.ins().store(mf, v, oa, 0);
        let two = bcx.ins().iconst(types::I64, 2);
        let nx = bcx.ins().iadd(i_sh, two);
        bcx.ins().jump(shdr, &block_args(&[nx]));
    } else {
        let zero = bcx.ins().iconst(types::I64, 0);
        bcx.ins().jump(rhdr, &block_args(&[zero]));
    }

    bcx.switch_to_block(rhdr);
    let i_rh = bcx.block_params(rhdr)[0];
    let rcond = bcx.ins().icmp(IntCC::SignedLessThan, i_rh, k.len);
    bcx.ins().brif(rcond, rbody, &[], exit, &[]);

    bcx.switch_to_block(rbody);
    let eight_r = bcx.ins().iconst(types::I64, 8);
    let off_r = bcx.ins().imul(i_rh, eight_r);
    let mut env_r = scalar_env.clone();
    let xar = bcx.ins().iadd(k.x_ptr, off_r);
    env_r.insert(k.names[0].clone(), bcx.ins().load(types::F64, mf, xar, 0));
    if let Some(yp) = k.y_ptr {
        let yar = bcx.ins().iadd(yp, off_r);
        let yv = bcx.ins().load(types::F64, mf, yar, 0);
        if k.names.len() > 1 { env_r.insert(k.names[1].clone(), yv); }
    }
    load_carried_elems(bcx, k, off_r, false, &mut env_r);
    let v = emit_elem(bcx, k, elem, &env_r)?;
    let oar = bcx.ins().iadd(out_ptr, off_r);
    bcx.ins().store(mf, v, oar, 0);
    let one = bcx.ins().iconst(types::I64, 1);
    let nx = bcx.ins().iadd(i_rh, one);
    bcx.ins().jump(rhdr, &block_args(&[nx]));

    bcx.switch_to_block(exit);
    Ok(())
}

/// Phase J.4 (whole-function slice 1) — compile a counted loop whose body is a
/// sequence of scalar assignments that may embed whole-vector reductions:
///
///   for (it in 1:K) { g <- mean(x - b); b <- b + 0.2*g }
///
/// The iterative-algorithm shape (gradient descent, Newton, fixed-point, EM
/// updates). Loop-carried scalars ride as header block params (SSA phis); each
/// iteration re-runs the body's fused reduction waves against the carried
/// values. `1:K` matches R in BOTH directions (step ±1, so `1:0` iterates 1,0).
pub(crate) fn emit_scalar_loop(
    bcx: &mut FunctionBuilder,
    k: &Kctx,
    var: &std::sync::Arc<str>,
    iter: &r2_types::Expr,
    body: &r2_types::Expr,
    scalar_env: &mut HashMap<std::sync::Arc<str>, Value>,
) -> JitResult<()> {
    use r2_types::Expr::*;
    let hi_expr = match iter {
        Binary { op: BinOp::Colon, lhs, rhs }
            if matches!(lhs.as_ref(), NumLit(x) if *x == 1.0)
                || matches!(lhs.as_ref(), IntLit(1)) => rhs.as_ref(),
        _ => return Err(JitError::Unsupported("iterative kernel: loop must be `for (v in 1:K)`".into())),
    };
    let body_stmts: Vec<r2_types::Expr> = match body {
        Block(b) => b.clone(),
        other => vec![other.clone()],
    };

    // Carried scalars = every Assign target in the body, first-assign order.
    let mut carried: Vec<std::sync::Arc<str>> = Vec::new();
    for bs in &body_stmts {
        match bs {
            Assign { target, .. } => match target.as_ref() {
                Symbol(n) => if !k.carried.borrow().contains_key(n.as_ref()) && !carried.iter().any(|c| c.as_ref() == n.as_ref()) { carried.push(n.clone()); },
                _ => return Err(JitError::Unsupported("iterative kernel: non-symbol assign in loop body".into())),
            },
            _ => return Err(JitError::Unsupported("iterative kernel: loop body must be assignments".into())),
        }
    }
    if carried.is_empty() && body_stmts.is_empty() { return Err(JitError::Unsupported("iterative kernel: empty loop body".into())); }

    // Safety: no name may be read before it is defined (pre-loop or earlier in
    // the body) — otherwise the 0.0 phi-init would be observable where R errors.
    {
        let mut defined: std::collections::HashSet<String> =
            scalar_env.keys().map(|s| s.to_string()).collect();
        for bs in &body_stmts {
            if let Assign { target, value, .. } = bs {
                if let Some(bad) = first_undefined_symbol(value, &defined, k, var.as_ref()) {
                    return Err(JitError::Unsupported(format!("iterative kernel: `{}` read before defined", bad)));
                }
                if let Symbol(n) = target.as_ref() { defined.insert(n.to_string()); }
            }
        }
    }

    // Loop bound (loop-invariant, evaluated once) + R-faithful ±1 step.
    let hi_f = emit_scalar(bcx, k, hi_expr, scalar_env)?;
    let hi_i = bcx.ins().fcvt_to_sint(types::I64, hi_f);
    let one_i = bcx.ins().iconst(types::I64, 1);
    let neg1 = bcx.ins().iconst(types::I64, -1);
    let asc = bcx.ins().icmp(IntCC::SignedGreaterThanOrEqual, hi_i, one_i);
    let step = bcx.ins().select(asc, one_i, neg1);

    let header = bcx.create_block();
    let bodyb = bcx.create_block();
    let exit = bcx.create_block();
    bcx.append_block_param(header, types::I64);
    for _ in &carried { bcx.append_block_param(header, types::F64); }
    for _ in &carried { bcx.append_block_param(exit, types::F64); }

    let mut init_args: Vec<Value> = vec![one_i];
    let zero = bcx.ins().f64const(0.0);
    for c in &carried {
        init_args.push(scalar_env.get(c).copied().unwrap_or(zero));
    }
    bcx.ins().jump(header, &block_args(&init_args));

    // Header: continue while (i - hi) * step <= 0 (runs 1..=hi both directions).
    bcx.switch_to_block(header);
    let hp: Vec<Value> = bcx.block_params(header).to_vec();
    let i_h = hp[0];
    let diff = bcx.ins().isub(i_h, hi_i);
    let prod = bcx.ins().imul(diff, step);
    let cond = bcx.ins().icmp_imm_s(IntCC::SignedLessThan, prod, 1);
    bcx.ins().brif(cond, bodyb, &[], exit, &block_args(&hp[1..]));

    // Body: bind carried + induction var, run the statements (waves + scalars),
    // loop back with the updated carried values.
    bcx.switch_to_block(bodyb);
    let mut env2 = scalar_env.clone();
    for (j, c) in carried.iter().enumerate() { env2.insert(c.clone(), hp[1 + j]); }
    let i_f = bcx.ins().fcvt_from_sint(types::F64, i_h);
    env2.insert(var.clone(), i_f);
    emit_kernel_prologue(bcx, k, &body_stmts, &mut env2)?;
    let mut next: Vec<Value> = vec![bcx.ins().iadd(i_h, step)];
    for c in &carried {
        next.push(*env2.get(c).ok_or_else(|| JitError::Unsupported("iterative kernel: carried scalar lost".into()))?);
    }
    bcx.ins().jump(header, &block_args(&next));

    // Exit: carried values become the post-loop scalars; `var` ends at hi (R).
    bcx.switch_to_block(exit);
    let xp: Vec<Value> = bcx.block_params(exit).to_vec();
    for (j, c) in carried.iter().enumerate() { scalar_env.insert(c.clone(), xp[j]); }
    scalar_env.insert(var.clone(), hi_f);
    Ok(())
}

/// Phase J.4 — `while (cond) { scalar stmts }` convergence loop. The condition
/// is a scalar expression of pre-loop state (it may itself embed reductions,
/// e.g. `while (mean(abs(x - b)) > 1e-8)` — the wave re-runs per iteration in
/// the header region). Loop-carried scalars ride as header block params, same
/// as `emit_scalar_loop`. Safety: every name the condition reads must exist
/// before the loop, and the body may not read a name before defining it — so
/// the 0.0 phi-init is never observable where R would error. A genuinely
/// non-terminating loop hangs exactly like the interpreter would.
pub(crate) fn emit_scalar_while(
    bcx: &mut FunctionBuilder,
    k: &Kctx,
    cond: &r2_types::Expr,
    body: &r2_types::Expr,
    scalar_env: &mut HashMap<std::sync::Arc<str>, Value>,
) -> JitResult<()> {
    use r2_types::Expr::*;
    let body_stmts: Vec<r2_types::Expr> = match body {
        Block(b) => b.clone(),
        other => vec![other.clone()],
    };
    let mut carried: Vec<std::sync::Arc<str>> = Vec::new();
    for bs in &body_stmts {
        match bs {
            Assign { target, .. } => match target.as_ref() {
                Symbol(n) => if !k.carried.borrow().contains_key(n.as_ref()) && !carried.iter().any(|c| c.as_ref() == n.as_ref()) { carried.push(n.clone()); },
                _ => return Err(JitError::Unsupported("while kernel: non-symbol assign".into())),
            },
            _ => return Err(JitError::Unsupported("while kernel: body must be assignments".into())),
        }
    }
    if carried.is_empty() && body_stmts.is_empty() { return Err(JitError::Unsupported("while kernel: empty body".into())); }

    // Safety checks (see doc comment).
    {
        let pre: std::collections::HashSet<String> = scalar_env.keys().map(|s| s.to_string()).collect();
        if let Some(bad) = first_undefined_symbol(cond, &pre, k, "") {
            return Err(JitError::Unsupported(format!("while kernel: condition reads undefined `{}`", bad)));
        }
        let mut defined = pre;
        for bs in &body_stmts {
            if let Assign { target, value, .. } = bs {
                if let Some(bad) = first_undefined_symbol(value, &defined, k, "") {
                    return Err(JitError::Unsupported(format!("while kernel: `{}` read before defined", bad)));
                }
                if let Symbol(n) = target.as_ref() { defined.insert(n.to_string()); }
            }
        }
    }

    let header = bcx.create_block();
    let bodyb = bcx.create_block();
    let exit = bcx.create_block();
    for _ in &carried { bcx.append_block_param(header, types::F64); }
    for _ in &carried { bcx.append_block_param(exit, types::F64); }

    let zero = bcx.ins().f64const(0.0);
    let init_args: Vec<Value> = carried.iter()
        .map(|c| scalar_env.get(c).copied().unwrap_or(zero))
        .collect();
    bcx.ins().jump(header, &block_args(&init_args));

    // Header: bind carried, evaluate the condition (waves allowed), branch.
    bcx.switch_to_block(header);
    let hp: Vec<Value> = bcx.block_params(header).to_vec();
    let mut env_h = scalar_env.clone();
    for (j, c) in carried.iter().enumerate() { env_h.insert(c.clone(), hp[j]); }
    let cv = emit_scalar(bcx, k, cond, &env_h)?;
    let z = bcx.ins().f64const(0.0);
    let nz = bcx.ins().fcmp(FloatCC::NotEqual, cv, z);
    bcx.ins().brif(nz, bodyb, &[], exit, &block_args(&hp));

    // Body: run the statements against the carried values, loop back.
    bcx.switch_to_block(bodyb);
    let mut env2 = scalar_env.clone();
    for (j, c) in carried.iter().enumerate() { env2.insert(c.clone(), hp[j]); }
    emit_kernel_prologue(bcx, k, &body_stmts, &mut env2)?;
    let next: Vec<Value> = carried.iter()
        .map(|c| env2.get(c).copied().ok_or_else(|| JitError::Unsupported("while kernel: carried scalar lost".into())))
        .collect::<JitResult<Vec<_>>>()?;
    bcx.ins().jump(header, &block_args(&next));

    bcx.switch_to_block(exit);
    let xp: Vec<Value> = bcx.block_params(exit).to_vec();
    for (j, c) in carried.iter().enumerate() { scalar_env.insert(c.clone(), xp[j]); }
    Ok(())
}
