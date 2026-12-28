//! AST-based reduction & vector-output kernels (Phase J.4 bricks 2-4): multi-reduction scalar kernels, vector-local fusion, CSE + wave fusion (scalar & SIMD), and vector-returning map kernels. Emits Cranelift directly from the R2 AST.

use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use std::collections::HashMap;
use crate::*;

/// Declare the scratch alloc/free imports (J.4 vector state). Returns their
/// FuncIds; callers materialise per-function FuncRefs.
fn declare_scratch_imports(module: &mut JITModule) -> JitResult<(cranelift_module::FuncId, cranelift_module::FuncId)> {
    let mut asig = module.make_signature();
    asig.params.push(AbiParam::new(types::I64));
    asig.returns.push(AbiParam::new(types::I64));
    let aid = module.declare_function("__r2_scratch_alloc", Linkage::Import, &asig)
        .map_err(|e| JitError::CraneliftError(format!("declare scratch_alloc: {:?}", e)))?;
    let mut fsig = module.make_signature();
    fsig.params.push(AbiParam::new(types::I64));
    fsig.params.push(AbiParam::new(types::I64));
    let fid = module.declare_function("__r2_scratch_free", Linkage::Import, &fsig)
        .map_err(|e| JitError::CraneliftError(format!("declare scratch_free: {:?}", e)))?;
    Ok((aid, fid))
}

/// First symbol in `e` that is neither defined, a vector param, nor the loop
/// var — used to guarantee a loop-carried scalar's 0.0-init is never observed
/// (read-before-define inside a compiled loop must reject → interpreter, which
/// reports R's "object not found" instead of silently computing with 0).
pub(crate) fn first_undefined_symbol<'e>(
    e: &'e r2_types::Expr,
    defined: &std::collections::HashSet<String>,
    k: &Kctx,
    var: &str,
) -> Option<&'e str> {
    use r2_types::Expr::*;
    match e {
        Symbol(s) => {
            let name = s.as_ref();
            if defined.contains(name) || var == name
                || k.names.iter().any(|n| n.as_ref() == name)
                || k.carried.borrow().contains_key(name) { None } else { Some(name) }
        }
        Unary { expr, .. } => first_undefined_symbol(expr, defined, k, var),
        Binary { lhs, rhs, .. } => first_undefined_symbol(lhs, defined, k, var)
            .or_else(|| first_undefined_symbol(rhs, defined, k, var)),
        // Function-position symbols (sum/mean/sqrt/…) are not variables.
        Call { args, .. } => args.iter().find_map(|a| first_undefined_symbol(&a.value, defined, k, var)),
        If { cond, then, else_ } => first_undefined_symbol(cond, defined, k, var)
            .or_else(|| first_undefined_symbol(then, defined, k, var))
            .or_else(|| else_.as_ref().and_then(|x| first_undefined_symbol(x, defined, k, var))),
        _ => None,
    }
}

pub(crate) fn emit_kernel_prologue(bcx: &mut FunctionBuilder, k: &Kctx, init: &[r2_types::Expr], scalar_env: &mut HashMap<std::sync::Arc<str>, Value>) -> JitResult<()> {
    let mut batch: Vec<(std::sync::Arc<str>, &r2_types::Expr, FusedReduceOp, bool)> = Vec::new();
    let mut batch_names: std::collections::HashSet<std::sync::Arc<str>> = std::collections::HashSet::new();
    for st in init {
        // J.4 iterative kernels — a counted `for` carrying scalar state across
        // per-iteration reduction waves (gradient descent / Newton / EM shape).
        if let r2_types::Expr::For { var, iter, body } = st {
            flush_wave(bcx, k, &mut batch, &mut batch_names, scalar_env)?;
            emit_scalar_loop(bcx, k, var, iter, body, scalar_env)?;
            continue;
        }
        if let r2_types::Expr::While { cond, body } = st {
            flush_wave(bcx, k, &mut batch, &mut batch_names, scalar_env)?;
            emit_scalar_while(bcx, k, cond, body, scalar_env)?;
            continue;
        }
        let (nm, value) = match st {
            r2_types::Expr::Assign { target, value, .. } => match target.as_ref() {
                r2_types::Expr::Symbol(n) => (n.clone(), value.as_ref()),
                _ => return Err(JitError::Unsupported("non-symbol assign in kernel".into())),
            },
            _ => return Err(JitError::Unsupported("non-assign statement before final expr".into())),
        };
        let red: Option<(&r2_types::Expr, FusedReduceOp, bool)> = match value {
            r2_types::Expr::Call { func, args } if args.len() == 1 => match func.as_ref() {
                r2_types::Expr::Symbol(s) if s.as_ref() == "sum" => Some((&args[0].value, FusedReduceOp::Sum, false)),
                r2_types::Expr::Symbol(s) if s.as_ref() == "prod" => Some((&args[0].value, FusedReduceOp::Prod, false)),
                r2_types::Expr::Symbol(s) if s.as_ref() == "mean" => Some((&args[0].value, FusedReduceOp::Sum, true)),
                _ => None,
            },
            _ => None,
        };
        match red {
            Some((elem, op, is_mean)) => {
                if expr_refs_any(elem, &batch_names) { flush_wave(bcx, k, &mut batch, &mut batch_names, scalar_env)?; }
                batch_names.insert(nm.clone());
                batch.push((nm, elem, op, is_mean));
            }
            None => {
                flush_wave(bcx, k, &mut batch, &mut batch_names, scalar_env)?;
                // Vector-valued rhs → an element-wise map pass into the
                // target's scratch buffer (pre-allocated at kernel entry).
                let vec_names: Vec<std::sync::Arc<str>> = k.names.iter().cloned()
                    .chain(k.carried.borrow().keys().cloned()).collect();
                if is_vector_expr(value, &vec_names) {
                    let ptr = *k.carried.borrow().get(&nm).ok_or_else(||
                        JitError::Unsupported(format!("vector local `{}` has no buffer", nm)))?;
                    emit_map_pass(bcx, k, value, scalar_env, ptr)?;
                } else {
                    let v = emit_scalar(bcx, k, value, scalar_env)?;
                    scalar_env.insert(nm, v);
                }
            }
        }
    }
    flush_wave(bcx, k, &mut batch, &mut batch_names, scalar_env)
}

/// Phase J.4 (matrix/vector-lowering step 1) — compile a **vector-returning**
/// kernel `function(x[,y]) <element-expr>` where the element expr may embed
/// whole-vector reductions of the inputs. Reductions are computed first (fused
/// waves → scalar locals), then a single map pass writes the element expression
/// to the output buffer. This is the centring/standardise/normalise class:
///   d(x) = x - mean(x);  (x-mean(x))/sd;  x/sum(x)
/// The `pow`-free element map is SIMD-vectorised (F64X2 + scalar tail); the ABI
/// is `VectorMap` / `VectorBinaryMap` (`(in.., out, len)`), so the existing
/// engine dispatch applies unchanged.
pub(crate) fn compile_reduction_map_kernel(body: &r2_types::Expr, param_names: &[std::sync::Arc<str>]) -> JitResult<CompiledFn> {
    let n_vec = param_names.len();
    if !(1..=2).contains(&n_vec) { return Err(JitError::Unsupported("reduction-map needs 1-2 params".into())); }

    let mut jit_builder = JITBuilder::new(cranelift_module::default_libcall_names())
        .map_err(|e| JitError::CraneliftError(format!("JITBuilder: {:?}", e)))?;
    register_math_symbols(&mut jit_builder);
    jit_builder.symbol("__r2_scratch_alloc", r2_scratch_alloc as *const u8);
    jit_builder.symbol("__r2_scratch_free", r2_scratch_free as *const u8);
    let mut module = JITModule::new(jit_builder);
    let math_ids = declare_math_imports(&mut module)?;
    let (alloc_id, free_id) = declare_scratch_imports(&mut module)?;

    // Signature: (in_ptr.. , out_ptr, len), all i64. No return.
    let mut sig = module.make_signature();
    for _ in 0..n_vec { sig.params.push(AbiParam::new(types::I64)); }
    sig.params.push(AbiParam::new(types::I64)); // out_ptr
    sig.params.push(AbiParam::new(types::I64)); // len

    let func_id = module.declare_function("__jit_reduction_map", Linkage::Export, &sig)
        .map_err(|e| JitError::CraneliftError(format!("declare: {:?}", e)))?;
    let mut ctx = module.make_context();
    ctx.func.signature = sig;
    let mut fbctx = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fbctx);
        let math: HashMap<&'static str, cranelift::prelude::codegen::ir::FuncRef> =
            math_ids.iter().map(|(kk, id)| (*kk, module.declare_func_in_func(*id, &mut bcx.func))).collect();

        let entry = bcx.create_block();
        bcx.append_block_params_for_function_params(entry);
        bcx.switch_to_block(entry);
        let ps: Vec<Value> = bcx.block_params(entry).to_vec();
        let x_ptr = ps[0];
        let y_ptr = if n_vec == 2 { Some(ps[1]) } else { None };
        let out_ptr = ps[n_vec];
        let len = ps[n_vec + 1];
        let len_f = bcx.ins().fcvt_from_sint(types::F64, len);
        let k = Kctx { x_ptr, y_ptr, len, len_f, names: param_names, math: &math,
                       carried: std::cell::RefCell::new(HashMap::new()) };

        let (last, init): (&r2_types::Expr, &[r2_types::Expr]) = match body {
            r2_types::Expr::Block(stmts) if !stmts.is_empty() => { let (l, i) = stmts.split_last().unwrap(); (l, i) }
            other => (other, &[]),
        };

        // J.4 vector state — pre-scan for carried vectors, allocate their
        // scratch buffers (n f64 each) once at entry, free them at exit.
        let aref = module.declare_func_in_func(alloc_id, &mut bcx.func);
        let fref = module.declare_func_in_func(free_id, &mut bcx.func);
        let mut carried_names: Vec<std::sync::Arc<str>> = Vec::new();
        collect_carried_vectors(init, param_names, &mut carried_names);
        let eight_b = bcx.ins().iconst(types::I64, 8);
        let bytes = bcx.ins().imul(len, eight_b);
        for nm in &carried_names {
            let call = bcx.ins().call(aref, &[bytes]);
            let ptr = bcx.inst_results(call)[0];
            k.carried.borrow_mut().insert(nm.clone(), ptr);
        }

        let mut scalar_env: HashMap<std::sync::Arc<str>, Value> = HashMap::new();
        emit_kernel_prologue(&mut bcx, &k, init, &mut scalar_env)?;

        // Final map pass: out[i] = last(...) — loads params + carried buffers.
        emit_map_pass(&mut bcx, &k, last, &scalar_env, out_ptr)?;

        // Free the scratch buffers.
        let eight_e = bcx.ins().iconst(types::I64, 8);
        let bytes_e = bcx.ins().imul(len, eight_e);
        let ptrs: Vec<Value> = k.carried.borrow().values().copied().collect();
        for p in ptrs { bcx.ins().call(fref, &[p, bytes_e]); }
        bcx.ins().return_(&[]);
        bcx.seal_all_blocks();
        bcx.finalize(module.target_config());
    }
    module.define_function(func_id, &mut ctx).map_err(|e| JitError::CraneliftError(format!("define: {:?}", e)))?;
    module.clear_context(&mut ctx);
    module.finalize_definitions().map_err(|e| JitError::CraneliftError(format!("finalize: {:?}", e)))?;
    let ptr = module.get_finalized_function(func_id);
    let kind = if n_vec == 1 { r2_types::JitKind::VectorMap } else { r2_types::JitKind::VectorBinaryMap };
    Ok(CompiledFn { ptr, arity: n_vec, kind, _module: module })
}

/// Compile a multi-reduction scalar kernel over 1–2 vector params. `body` is a
/// scalar expression, or a `Block` of `local <- <scalar>` assignments followed
/// by a final scalar expression.
pub(crate) fn compile_reduction_kernel(body: &r2_types::Expr, param_names: &[std::sync::Arc<str>]) -> JitResult<CompiledFn> {
    let n_vec = param_names.len();
    if !(1..=2).contains(&n_vec) { return Err(JitError::Unsupported("reduction kernel needs 1-2 params".into())); }

    let mut jit_builder = JITBuilder::new(cranelift_module::default_libcall_names())
        .map_err(|e| JitError::CraneliftError(format!("JITBuilder: {:?}", e)))?;
    register_math_symbols(&mut jit_builder);
    jit_builder.symbol("__r2_scratch_alloc", r2_scratch_alloc as *const u8);
    jit_builder.symbol("__r2_scratch_free", r2_scratch_free as *const u8);
    let mut module = JITModule::new(jit_builder);
    let math_ids = declare_math_imports(&mut module)?;
    let (alloc_id, free_id) = declare_scratch_imports(&mut module)?;

    let mut sig = module.make_signature();
    for _ in 0..n_vec { sig.params.push(AbiParam::new(types::I64)); }
    sig.params.push(AbiParam::new(types::I64));
    sig.returns.push(AbiParam::new(types::F64));

    let func_id = module.declare_function("__jit_reduction_kernel", Linkage::Export, &sig)
        .map_err(|e| JitError::CraneliftError(format!("declare: {:?}", e)))?;
    let mut ctx = module.make_context();
    ctx.func.signature = sig;
    let mut fbctx = FunctionBuilderContext::new();
    {
        let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fbctx);
        let math: HashMap<&'static str, cranelift::prelude::codegen::ir::FuncRef> =
            math_ids.iter().map(|(kk, id)| (*kk, module.declare_func_in_func(*id, &mut bcx.func))).collect();

        let entry = bcx.create_block();
        bcx.append_block_params_for_function_params(entry);
        bcx.switch_to_block(entry);
        let ps: Vec<Value> = bcx.block_params(entry).to_vec();
        let x_ptr = ps[0];
        let y_ptr = if n_vec == 2 { Some(ps[1]) } else { None };
        let len = ps[n_vec];
        let len_f = bcx.ins().fcvt_from_sint(types::F64, len);
        let k = Kctx { x_ptr, y_ptr, len, len_f, names: param_names, math: &math,
                       carried: std::cell::RefCell::new(HashMap::new()) };

        // J.4 vector state — pre-allocate scratch for any carried vectors.
        let aref = module.declare_func_in_func(alloc_id, &mut bcx.func);
        let fref = module.declare_func_in_func(free_id, &mut bcx.func);
        if let r2_types::Expr::Block(stmts) = body {
            let mut carried_names: Vec<std::sync::Arc<str>> = Vec::new();
            collect_carried_vectors(stmts, param_names, &mut carried_names);
            let eight_b = bcx.ins().iconst(types::I64, 8);
            let bytes = bcx.ins().imul(len, eight_b);
            for nm in &carried_names {
                let call = bcx.ins().call(aref, &[bytes]);
                let ptr = bcx.inst_results(call)[0];
                k.carried.borrow_mut().insert(nm.clone(), ptr);
            }
        }

        let mut scalar_env: HashMap<std::sync::Arc<str>, Value> = HashMap::new();
        let result = match body {
            r2_types::Expr::Block(stmts) => {
                if stmts.is_empty() { return Err(JitError::Unsupported("empty body".into())); }
                let (last, init) = stmts.split_last().unwrap();
                emit_kernel_prologue(&mut bcx, &k, init, &mut scalar_env)?;
                emit_scalar(&mut bcx, &k, last, &scalar_env)?
            }
            other => emit_scalar(&mut bcx, &k, other, &scalar_env)?,
        };
        // Free scratch buffers before returning.
        let eight_e = bcx.ins().iconst(types::I64, 8);
        let bytes_e = bcx.ins().imul(len, eight_e);
        let ptrs: Vec<Value> = k.carried.borrow().values().copied().collect();
        for p in ptrs { bcx.ins().call(fref, &[p, bytes_e]); }
        bcx.ins().return_(&[result]);
        bcx.seal_all_blocks();
        bcx.finalize(module.target_config());
    }
    module.define_function(func_id, &mut ctx).map_err(|e| JitError::CraneliftError(format!("define: {:?}", e)))?;
    module.clear_context(&mut ctx);
    module.finalize_definitions().map_err(|e| JitError::CraneliftError(format!("finalize: {:?}", e)))?;
    let ptr = module.get_finalized_function(func_id);
    let kind = if n_vec == 1 { r2_types::JitKind::Vector1ToScalar } else { r2_types::JitKind::Vector2ToScalar };
    Ok(CompiledFn { ptr, arity: n_vec, kind, _module: module })
}
