//! How work is run: explain(), mclapply() and par.sapply().

use std::sync::Arc;
use rayon::prelude::*;
use r2_types::*;
use crate::Engine;
use crate::err;

/// `explain(f)` — report how R2 will execute closure `f`: JIT-compiled (and to
/// which native specialization) or interpreter (with the first reason it can't
/// JIT). The developer feedback loop for writing fast R2 libraries. (J.5
/// groundwork / execution explainability.)
pub(crate) fn bi_explain(_e: &mut Engine, a: &[EvalArg], _env: &EnvRef) -> Result<RVal, R2Err> {
    let v = match a.first().map(|p| &p.value) {
        Some(v) => v,
        None => return err!(Runtime, "explain: needs an argument (a function or data)"),
    };
    // A function → JIT execution plan.
    if let RVal::Closure(cl) = v {
        let verdict = r2_jit::explain_closure(cl);
        // The doc promise is a *feedback loop for writing fast libraries*, so
        // when the JIT falls back, name the remedy — not just the blocker.
        let mut out = verdict.clone();
        if verdict.starts_with("interpreter") {
            let hint = if verdict.contains("string") {
                "  fix: keep the hot body numeric — strings run interpreted; do text work outside the loop."
            } else if verdict.contains("call") || verdict.contains("builtin") {
                "  fix: the JIT inlines arithmetic + a fixed math set; a called function/builtin blocks it — inline the math or precompute."
            } else if verdict.contains("for") || verdict.contains("loop") {
                "  fix: counted for(v in a:b) loops JIT; other control flow (repeat/tryCatch/break) falls back — restructure to a counted loop."
            } else {
                "  fix: the JIT compiles numeric bodies of arithmetic, counted loops, and a fixed math set; anything else runs interpreted (correct, just not compiled)."
            };
            out.push('\n');
            out.push_str(hint);
        }
        return Ok(RVal::Character(vec![Some(Arc::from(out.as_str()))].into(), Attrs::default()));
    }
    // Data → size + architecture + how the Oracle will dispatch work on it.
    let hw = r2_oracle::hw();
    // A bare positive whole number is read as a HYPOTHETICAL vector length:
    // `explain(1e8)` reports how the Oracle would dispatch 100M elements
    // WITHOUT allocating them (`explain(rnorm(1e8))` hits the allocation cap
    // first — the data must exist before explain sees it). Explaining an
    // actual scalar is useless (n=1 is always serial), so this reading is
    // strictly more informative and never surprising.
    let hypothetical_n: Option<usize> = if r2_types::rval_length(v) == 1 {
        match v {
            RVal::Numeric(..) | RVal::Integer(..) => v
                .scalar_f64().ok().flatten()
                .filter(|f| f.is_finite() && *f >= 1.0 && f.fract() == 0.0)
                .map(|f| f as usize),
            _ => None,
        }
    } else {
        None
    };
    let (n, shape, mm): (usize, String, Option<(usize, usize)>) = if let Some(hn) = hypothetical_n {
        (hn, format!("hypothetical vector, length {} (not allocated)", hn), None)
    } else {
        match v {
            RVal::Matrix(m) => (m.nrow * m.ncol, format!("matrix {}x{}", m.nrow, m.ncol), Some((m.nrow, m.ncol))),
            RVal::DataFrame(df) => (df.nrow() * df.columns.len(), format!("data.frame {}x{}", df.nrow(), df.columns.len()), None),
            RVal::Numeric(x, _) => (x.len(), format!("numeric vector, length {}", x.len()), None),
            RVal::Integer(x, _) => (x.len(), format!("integer vector, length {}", x.len()), None),
            RVal::Logical(x, _) => (x.len(), format!("logical vector, length {}", x.len()), None),
            RVal::Character(x, _) => (x.len(), format!("character vector, length {}", x.len()), None),
            RVal::List(x, _) => (x.len(), format!("list, {} elements", x.len()), None),
            other => (1, other.type_name().to_string(), None),
        }
    };
    // Smallest length at which `op` flips serial → parallel, by scanning a
    // doubling sequence (dispatch is O(1), so this is cheap). None → the
    // Oracle never parallelizes this op on this machine at any size.
    let crossover = |op| -> Option<usize> {
        let mut probe = 1usize;
        while probe <= (1usize << 34) {
            if r2_oracle::dispatch(op, r2_oracle::Shape::n(probe)) == r2_oracle::Backend::Rayon {
                return Some(probe);
            }
            probe = probe.saturating_mul(2);
        }
        None
    };
    // Verdict at the current size, plus WHERE the crossover is — the
    // question a library author actually asks ("when does this go parallel?").
    let method = |op| {
        let parallel_now = r2_oracle::dispatch(op, r2_oracle::Shape::n(n)) == r2_oracle::Backend::Rayon;
        match (parallel_now, crossover(op)) {
            (true, Some(c)) => format!("PARALLEL ({} cores) — serial below n={}", hw.cores, c),
            (true, None) => format!("PARALLEL ({} cores)", hw.cores),
            (false, Some(c)) => format!("serial — parallel at n≥{}", c),
            (false, None) => "serial (never parallelized on this machine)".to_string(),
        }
    };
    let simd = if hw.has_avx512 { " +AVX-512" } else if hw.has_avx2 { " +AVX2" } else if hw.has_fma { " +FMA" } else { "" };
    let mut s = String::new();
    s.push_str(&format!("data:     {shape}  (~{} KB in memory)\n", (n * 8) / 1024 + 1));
    s.push_str(&format!("hardware: {} / {}, {} cores{simd}\n", hw.arch, hw.os, hw.cores));
    s.push_str(&format!("method — reductions (sum/mean/sd):   {}\n", method(r2_oracle::Op::Reduction)));
    s.push_str(&format!("method — element-wise (a+b, f(x)):   {}\n", method(r2_oracle::Op::PerElementMap)));
    if let Some((nr, nc)) = mm {
        let mmb = if r2_oracle::dispatch(r2_oracle::Op::MatMul, r2_oracle::Shape::nmk(nr, nc, nc)) == r2_oracle::Backend::Rayon {
            format!("PARALLEL ({} cores)", hw.cores)
        } else { "serial".to_string() };
        s.push_str(&format!("method — matrix multiply:            {mmb}\n"));
    }
    s.push_str("(parallel ≈ that many cores faster than serial; the Oracle picks per data size)");
    Ok(RVal::Character(vec![Some(Arc::from(s.as_str()))].into(), Attrs::default()))
}

// ═══════════════════════════════════════════════════════════════════════
// help-block + trailing builtins moved to builtins/misc.rs.

/// Phase P — `mclapply(x, FUN)` / `par.sapply(x, FUN)`: apply `FUN` to each
/// element of `x` **in parallel** across cores, returning a list of results.
/// Each element is evaluated in an isolated per-worker engine (see
/// `fork_worker`). `FUN` must be a pure function (no `<<-` to shared state),
/// matching R's `parallel::` worker isolation. Falls back to serial for a
/// non-closure `FUN` or tiny `x`.
pub(crate) fn bi_mclapply(e: &mut Engine, a: &[EvalArg], _env: &EnvRef) -> Result<RVal, R2Err> {
    let x = a.first().map(|p| p.value.clone()).unwrap_or(RVal::Null);
    let f = a.iter().find(|p| p.name.as_deref() == Some("FUN"))
        .map(|p| p.value.clone())
        .unwrap_or_else(|| a.get(1).map(|p| p.value.clone()).unwrap_or(RVal::Null));
    if !matches!(f, RVal::Closure(_)) {
        return err!(Runtime, "mclapply: FUN must be a function");
    }
    // Split x into per-element RVals.
    let elems: Vec<RVal> = match &x {
        RVal::Numeric(v, _)   => v.iter().map(|o| RVal::Numeric(vec![*o].into(), Attrs::default())).collect(),
        RVal::Integer(v, _)   => v.iter().map(|o| RVal::Integer(vec![*o].into(), Attrs::default())).collect(),
        RVal::Character(v, _) => v.iter().map(|o| RVal::Character(vec![o.clone()].into(), Attrs::default())).collect(),
        RVal::Logical(v, _)   => v.iter().map(|o| RVal::Logical(vec![*o].into(), Attrs::default())).collect(),
        RVal::List(items, _)     => items.iter().map(|(_, val)| val.clone()).collect(),
        _ => return err!(Runtime, "mclapply: x must be a vector or list"),
    };

    // Per-element RNG stream (Phase P): seed derived from the element index
    // and the current global seed, so `sample()`/`rnorm()` inside FUN are
    // independent per task AND reproducible regardless of core count (better
    // than R's default parallel RNG). set.seed() controls the base.
    let base = r2_stats::rng::current_seed();
    let seed_for = |i: usize| base ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i as u64 + 1));
    let run_i = |worker: &mut Engine, i: usize| -> Result<RVal, R2Err> {
        r2_stats::rng::set_worker_seed(Some(seed_for(i)));
        let genv = worker.global_env.clone();
        let out = worker.call_fn(&f, &[EvalArg { name: None, value: elems[i].clone() }], &genv);
        r2_stats::rng::set_worker_seed(None);
        out
    };
    let n_el = elems.len();
    // Serial for trivially small inputs (thread overhead not worth it).
    let results: Vec<Result<RVal, R2Err>> = if n_el < 4 {
        (0..n_el).map(|i| run_i(&mut e.fork_worker(), i)).collect()
    } else {
        let eng: &Engine = &*e;
        // R2's tree-walking interpreter recurses deeply; give workers a big
        // stack (Rayon's default ~2 MB overflows on nested library calls).
        let pool = rayon::ThreadPoolBuilder::new()
            .stack_size(64 * 1024 * 1024)
            .build()
            .map_err(|err| R2Err { msg: format!("mclapply: thread pool: {err}"), kind: ErrKind::Runtime })?;
        pool.install(|| {
            (0..n_el).into_par_iter()
                .map_init(|| eng.fork_worker(), |worker, i| run_i(worker, i))
                .collect()
        })
    };

    let mut out = Vec::with_capacity(results.len());
    for r in results { out.push((None, r?)); }
    Ok(RVal::list(out))
}

/// Phase P — `par.sapply(x, FUN)`: like `mclapply` but simplifies the result
/// (all length-1 numeric → vector; all equal-length numeric → a matrix with
/// one column per element; otherwise the list).
pub(crate) fn bi_par_sapply(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let items = match bi_mclapply(e, a, env)? {
        RVal::List(it, _) => it,
        other => return Ok(other),
    };
    if items.is_empty() { return Ok(RVal::list(items)); }
    // Try to read every result as a dense numeric vector of equal length.
    let cols: Option<Vec<Vec<Real>>> = items.iter()
        .map(|(_, v)| v.as_reals().ok())
        .collect();
    if let Some(cols) = cols {
        let len = cols[0].len();
        if len >= 1 && cols.iter().all(|c| c.len() == len) {
            if len == 1 {
                let flat: Vec<Real> = cols.iter().map(|c| c[0]).collect();
                return Ok(RVal::Numeric(flat.into(), Attrs::default()));
            }
            // column-major matrix: len rows × items cols
            let mut data = Vec::with_capacity(len * cols.len());
            for c in &cols { data.extend(c.iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL))); }
            return Ok(RVal::Matrix(r2_types::Matrix::new(data, len, cols.len())));
        }
    }
    Ok(RVal::list(items))
}
