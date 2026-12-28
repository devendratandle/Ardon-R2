//! Summary statistics — Phase R.9.
//!
//! `cov`, `quantile`, `range`, `which.min`, `which.max`, `cumsum`,
//! `cumprod`, `cummax`, `cummin`, `diff`. Pure builtins.

use r2_types::{Attrs, ErrKind, EvalArg, R2Err, RVal, Real};

#[inline]
fn first(a: &[EvalArg]) -> RVal { a.first().map(|x| x.value.clone()).unwrap_or(RVal::Null) }

#[inline]
fn nth(a: &[EvalArg], i: usize) -> RVal { a.get(i).map(|x| x.value.clone()).unwrap_or(RVal::Null) }

#[inline]
fn named(a: &[EvalArg], name: &str) -> Option<RVal> {
    a.iter().find(|x| x.name.as_deref() == Some(name)).map(|x| x.value.clone())
}

/// Ranks with ties averaged — R's `rank(x, ties.method = "average")`.
pub(crate) fn avg_ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
    let mut r = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] { j += 1; }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j { r[idx[k]] = avg; }
        i = j + 1;
    }
    r
}

/// Kendall's tau-b, what R's `cor(method = "kendall")` returns:
/// `(C - D) / sqrt((n0 - n1)(n0 - n2))` with ties in x and y counted
/// apart. O(n^2), as R's own implementation is.
pub(crate) fn kendall_tau_b(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let (mut s, mut tx, mut ty) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        for j in (i + 1)..n {
            let a = (x[i] - x[j]).signum() * if x[i] == x[j] { 0.0 } else { 1.0 };
            let b = (y[i] - y[j]).signum() * if y[i] == y[j] { 0.0 } else { 1.0 };
            s += a * b;
            tx += a * a;
            ty += b * b;
        }
    }
    s / (tx * ty).sqrt()
}

#[inline]
fn rnum(n: f64) -> RVal { RVal::Numeric(vec![Some(n)].into(), Attrs::default()) }

#[inline]
fn rna() -> RVal { RVal::Numeric(vec![None].into(), Attrs::default()) }

#[inline]
fn rint(n: i32) -> RVal { RVal::Integer(vec![Some(n)].into(), Attrs::default()) }

// ─────────────────────────────────────────────────────────────────────
// Pairwise / windowed
// ─────────────────────────────────────────────────────────────────────

/// Two complete double vectors of equal length (length >= 2), straight
/// from their stored slices: the case with no NA, no copying.
fn dense_pair(a: &[EvalArg]) -> Option<crate::moments::Centred> {
    let (RVal::Numeric(xv, _), RVal::Numeric(yv, _)) = (&a.first()?.value, &a.get(1)?.value) else { return None };
    if a.get(1)?.name.is_some() && a.get(1)?.name.as_deref() != Some("y") { return None; }
    let (cx, cy) = (xv.columnar(), yv.columnar());
    let (x, y) = (cx.values(), cy.values());
    (cx.is_dense() && cy.is_dense() && x.len() == y.len() && x.len() >= 2).then(|| crate::moments::centred2_dense(x, y))
}

fn is_pearson(a: &[EvalArg]) -> bool {
    match named(a, "method") {
        Some(RVal::Character(v, _)) => v.first().cloned().flatten().is_none_or(|s| &*s == "pearson"),
        _ => true,
    }
}

/// R's `use =` for cov and cor: true when the answer is NA ("everything", the
/// default, with an NA present); "all.obs" with an NA is an error; the
/// complete-case options drop the incomplete rows.
fn na_by_use(a: &[EvalArg], x: &[Real], y: &[Real]) -> Result<bool, R2Err> {
    let u = match named(a, "use") {
        Some(RVal::Character(v, _)) => v.first().cloned().flatten().map(|s| s.to_string()).unwrap_or_default(),
        _ => "everything".to_string(),
    };
    let any_na = x.iter().chain(y).any(|v| v.is_none_or(f64::is_nan));
    match u.as_str() {
        "everything" => Ok(any_na),
        "all.obs" if any_na => Err(R2Err { msg: "missing observations in cov/cor".into(), kind: ErrKind::Runtime }),
        "all.obs" | "complete.obs" | "na.or.complete" | "pairwise.complete.obs" => Ok(false),
        _ => Err(R2Err { msg: "invalid 'use' argument".into(), kind: ErrKind::Runtime }),
    }
}

pub fn bi_cor(a: &[EvalArg]) -> Result<RVal, R2Err> {
    if let Some(r) = crate::covmat::pairwise(a, true) { return r; }
    if is_pearson(a) {
        // NaN: `use =` decides below
        if let Some(r) = dense_pair(a).map(|c| c.cor()).filter(|r| !r.is_nan()) { return Ok(rnum(r)); }
    }
    // One implementation of the centred-moment math (crate::moments) is
    // shared by cor/cov/cor-matrix/cor.test — accuracy consistency rule.
    let x = first(a).as_reals()?;
    let y = nth(a, 1).as_reals()?;
    if x.len() != y.len() { return Err(R2Err { msg: "incompatible dimensions".into(), kind: ErrKind::Runtime }); }
    if na_by_use(a, &x, &y)? { return Ok(rna()); }
    // `method =` used to be ignored: every call was Pearson's r.
    let method = match named(a, "method") {
        Some(RVal::Character(v, _)) => v.first().cloned().flatten().map(|s| s.to_string()).unwrap_or_default(),
        _ => "pearson".to_string(),
    };
    if method != "pearson" {
        let (xs, ys) = r2_types::na::complete_pairs(&x, &y);
        if xs.len() < 2 { return Ok(rna()); }
        let r = match method.as_str() {
            "spearman" => {
                // Pearson on the average-tie ranks, as R's cor does
                let (rx, ry) = (avg_ranks(&xs), avg_ranks(&ys));
                crate::moments::centred2_dense(&rx, &ry).cor_reported()
            }
            "kendall" => kendall_tau_b(&xs, &ys),
            m => return Err(R2Err {
                msg: format!("cor: method must be \"pearson\", \"kendall\" or \"spearman\", not \"{m}\""),
                kind: ErrKind::Runtime,
            }),
        };
        return Ok(if r.is_nan() { rna() } else { rnum(r) });
    }
    match crate::moments::centred2_pairwise(&x, &y) {
        Some(c) => { let r = c.cor_reported(); if r.is_nan() { Ok(rna()) } else { Ok(rnum(r)) } }
        None => Ok(rna()),
    }
}

pub fn bi_cov(a: &[EvalArg]) -> Result<RVal, R2Err> {
    if let Some(r) = crate::covmat::pairwise(a, false) { return r; }
    if let Some(v) = dense_pair(a).map(|c| c.cov()).filter(|v| !v.is_nan()) { return Ok(rnum(v)); }
    let x = first(a).as_reals()?;
    let y = nth(a, 1).as_reals()?;
    if x.len() != y.len() { return Err(R2Err { msg: "incompatible dimensions".into(), kind: ErrKind::Runtime }); }
    if na_by_use(a, &x, &y)? { return Ok(rna()); }
    match crate::moments::centred2_pairwise(&x, &y) {
        Some(c) => { let v = c.cov(); if v.is_nan() { Ok(rna()) } else { Ok(rnum(v)) } }
        None => Ok(rna()),
    }
}

pub fn bi_diff(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let mut v: Vec<Real> = first(a).as_reals()?;
    // `lag` and `differences`, by name or as the second and third argument
    let mut by_place = a.iter().skip(1).filter(|x| x.name.is_none()).map(|x| x.value.clone());
    let mut count = |name: &str| -> Result<usize, R2Err> {
        let Some(given) = named(a, name).or_else(|| by_place.next()) else { return Ok(1) };
        given.scalar_f64()?.filter(|k| *k >= 1.0).map(|k| k as usize)
            .ok_or_else(|| R2Err { msg: "'lag' and 'differences' must be integers >= 1".into(), kind: ErrKind::Runtime })
    };
    let (lag, differences) = (count("lag")?, count("differences")?);
    // a matrix: down each column, as R
    if let RVal::Matrix(m) = first(a) {
        let mut m = m.clone();
        for _ in 0..differences {
            if m.nrow == 0 { break; }
            let rows = m.nrow.saturating_sub(lag);
            let at = |i: usize, j: usize| m.data[j * m.nrow + i];
            let cells = (0..m.ncol).flat_map(|j| (0..rows).map(move |i| (i, j)))
                .map(|(i, j)| { let (x, y) = (at(i + lag, j), at(i, j)); r2_types::na::cell_result(x, y, x - y) }).collect();
            let mut next = r2_types::Matrix::new(cells, rows, m.ncol);
            next.col_names = m.col_names.clone();
            next.row_names = m.row_names.as_ref().map(|r| r[lag.min(r.len())..].to_vec());
            m = next;
        }
        return Ok(RVal::Matrix(m));
    }
    for _ in 0..differences {
        if v.is_empty() { break; }
        v = (lag..v.len()).map(|i| Some(v[i]? - v[i - lag]?)).collect();
    }
    Ok(RVal::Numeric(v.into(), Attrs::default()))
}

// ─────────────────────────────────────────────────────────────────────
// Cumulative reductions
// ─────────────────────────────────────────────────────────────────────

// Phase K.7: cumulative reductions now go through r2-kernel's `scan`
// dispatcher (Oracle picks Serial vs Rayon). Bonus correctness fix:
// the previous cummax/cummin implementations didn't propagate NA past
// the first None — `.map(|n| { max = max.max(n); max })` runs the
// closure even on Some after a None has set the running max. The
// kernel path uses an explicit `hit_na` flag and emits None for all
// positions after the first None, matching R semantics.

/// cumsum / cumprod: a dense double vector runs straight through the L1
/// block on its stored slice; names are kept, as R keeps them.
fn r_cumulative(a: &[EvalArg], op: r2_kernel::ScanOp) -> Result<RVal, R2Err> {
    let x = first(a);
    if let RVal::Numeric(v, at) = &x {
        let col = v.columnar();
        if col.is_dense() {
            let mut out = vec![0.0; col.values().len()];
            if op == r2_kernel::ScanOp::Cumsum { r2_arrow::rsum::cumsum(col.values(), &mut out) } else { r2_arrow::rsum::cumprod(col.values(), &mut out) }
            return Ok(RVal::Numeric(r2_types::Reals::from_dense_f64(out), Attrs { names: at.names.clone(), ..Default::default() }));
        }
    }
    let names = match &x { RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) => at.names.clone(), _ => None };
    let v = x.as_reals()?;
    Ok(RVal::Numeric(r2_kernel::scan(op, &v).into(), Attrs { names, ..Default::default() }))
}

pub fn bi_cumsum(a: &[EvalArg]) -> Result<RVal, R2Err> { r_cumulative(a, r2_kernel::ScanOp::Cumsum) }

pub fn bi_cumprod(a: &[EvalArg]) -> Result<RVal, R2Err> { r_cumulative(a, r2_kernel::ScanOp::Cumprod) }

pub fn bi_cummax(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    Ok(RVal::Numeric(r2_kernel::scan(r2_kernel::ScanOp::Cummax, &v).into(), Attrs::default()))
}

pub fn bi_cummin(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    Ok(RVal::Numeric(r2_kernel::scan(r2_kernel::ScanOp::Cummin, &v).into(), Attrs::default()))
}

// ─────────────────────────────────────────────────────────────────────
// Rolling window reductions (Phase K.9 — exposed as user-facing builtins)
// ─────────────────────────────────────────────────────────────────────
//
// `rollsum(x, k)`, `rollmean(x, k)`, `rollmax(x, k)`, `rollmin(x, k)`,
// `rollsd(x, k)` — fixed-width sliding-window reductions. Output is
// shorter than input by `k-1` (right-aligned, no padding). Matches
// `zoo::rollapply(..., align="right")` shape.

fn arg_window(a: &[EvalArg]) -> Result<usize, R2Err> {
    let v = a.get(1).map(|x| x.value.clone()).unwrap_or(RVal::Null);
    let n = v.scalar_f64()?.unwrap_or(0.0);
    if n < 1.0 {
        return Err(R2Err {
            msg: format!("rolling: window must be >= 1, got {}", n),
            kind: ErrKind::Runtime,
        });
    }
    Ok(n as usize)
}

/// A reduction over each window of `w` values. The kernel slides its sum, so
/// a NaN or an infinity would stay in every later window: it is given the
/// finite values, and the windows that hold another one are reduced here.
fn rolled(op: r2_kernel::RollingOp, v: &[Real], w: usize) -> RVal {
    use r2_kernel::RollingOp::{Max, Mean, Min, Sd, Sum};
    if v.iter().fold(true, |ok, x| ok & x.map_or(true, f64::is_finite)) {
        return RVal::Numeric(r2_kernel::rolling(op, v, w).into(), Attrs::default());
    }
    let finite: Vec<Real> = v.iter().map(|x| x.filter(|x| x.is_finite())).collect();
    let mut out = r2_kernel::rolling(op, &finite, w);
    for (i, o) in out.iter_mut().enumerate() {
        let window = &v[i..i + w];
        if window.iter().flatten().all(|x| x.is_finite()) { continue; }
        *o = match r2_types::na::clean_reals(window, r2_types::na::Na::Keep) {
            r2_types::na::Clean::Missing(m) => m,
            r2_types::na::Clean::Values(x) => Some(match op {
                Sum => r2_arrow::rsum::sum(&x),
                Mean => r2_arrow::rsum::mean(&x),
                Max => x.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                Min => x.iter().copied().fold(f64::INFINITY, f64::min),
                Sd => f64::NAN,
            }),
        };
    }
    RVal::Numeric(out.into(), Attrs::default())
}

pub fn bi_rollsum(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    let w = arg_window(a)?;
    Ok(rolled(r2_kernel::RollingOp::Sum, &v, w))
}

pub fn bi_rollmean(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    let w = arg_window(a)?;
    Ok(rolled(r2_kernel::RollingOp::Mean, &v, w))
}

pub fn bi_rollmax(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    let w = arg_window(a)?;
    Ok(rolled(r2_kernel::RollingOp::Max, &v, w))
}

pub fn bi_rollmin(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    let w = arg_window(a)?;
    Ok(rolled(r2_kernel::RollingOp::Min, &v, w))
}

pub fn bi_rollsd(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    let w = arg_window(a)?;
    Ok(rolled(r2_kernel::RollingOp::Sd, &v, w))
}

// ─────────────────────────────────────────────────────────────────────
// Quantiles + range / which-extrema
// ─────────────────────────────────────────────────────────────────────

pub fn bi_quantile(a: &[EvalArg]) -> Result<RVal, R2Err> {
    // Phase memory.scratch: use the per-thread pool for the sorted
    // workspace. Quantile is a sort-then-index pattern, classic
    // "materialise and discard" use case.
    // r2_types::na rules: na.rm drops NA and NaN; without it R refuses.
    let na_mode = r2_types::na::na_rm(a)?;
    let input = first(a).as_reals()?;
    let needed = input.len();
    let mut v = r2_memory::scratch_acquire(needed);
    for x in input.iter() {
        match x {
            Some(n) if !n.is_nan() => v.push(*n),
            _ if na_mode == r2_types::na::Na::Remove => {}
            _ => {
                r2_memory::scratch_release(v);
                return Err(R2Err { msg: "missing values and NaN's not allowed if 'na.rm' is FALSE".into(), kind: ErrKind::Runtime });
            }
        }
    }
    v.sort_by(f64::total_cmp);
    // probs: by name, else the second unnamed argument.
    let probs_arg = named(a, "probs").or_else(|| a.iter().filter(|x| x.name.is_none()).nth(1).map(|x| x.value.clone()));
    let probs: Vec<Real> = if let Some(p) = probs_arg {
        p.as_reals()?.into_iter().map(|x| x.filter(|p| !p.is_nan())).collect()
    } else {
        [0.0, 0.25, 0.5, 0.75, 1.0].map(Some).to_vec()
    };
    let mut attrs = Attrs::default();
    if named(a, "names").and_then(|v| v.as_logicals().ok()).and_then(|v| v.first().copied().flatten()) != Some(false) {
        attrs.names = Some(probs.iter().map(|p| std::sync::Arc::from(p.map_or(String::new(), |p| format!("{}%", r2_types::format_reals(&[Some(100.0 * p)], 7, 0)[0].trim_start())))).collect());
    }
    if v.is_empty() {
        r2_memory::scratch_release(v);
        return Ok(RVal::Numeric(vec![None; probs.len()].into(), attrs));
    }
    let n = v.len();
    // `type =` 1..9, R's `quantile.default` line for line (Hyndman & Fan
    // 1996). It used to be ignored: every type returned type 7.
    let qtype = named(a, "type").and_then(|t| t.as_reals().ok())
        .and_then(|t| t.first().copied().flatten()).unwrap_or(7.0) as i64;
    if !(1..=9).contains(&qtype) {
        r2_memory::scratch_release(v);
        return Err(R2Err { msg: "quantile: 'type' must be 1, 2, ..., 9".into(), kind: ErrKind::Runtime });
    }
    let fuzz = 4.0 * f64::EPSILON;
    let result: Vec<Real> = probs.iter().map(|&p| {
        let p = p?;
        if qtype == 7 {
            // R's own type-7 branch: x[lo], moved toward x[hi] only when
            // they differ (so a tie returns the value exactly).
            let index = (n - 1) as f64 * p;
            let (lo, hi) = (index.floor() as usize, index.ceil() as usize);
            let (lo, hi) = (lo.min(n - 1), hi.min(n - 1));
            let mut q = v[lo];
            if index > lo as f64 && v[hi] != q {
                let h = index - lo as f64;
                q = (1.0 - h) * q + h * v[hi];
            }
            return Some(q);
        }
        let nf = n as f64;
        let (j, h) = if qtype <= 3 {
            let nppm = if qtype == 3 { nf * p - 0.5 } else { nf * p };
            let j = (nppm + fuzz).floor();
            let h = match qtype {
                1 => if nppm > j { 1.0 } else { 0.0 },
                2 => ((if nppm > j { 1.0 } else { 0.0 }) + 1.0) / 2.0,
                _ => if nppm != j || (j as i64).rem_euclid(2) == 1 { 1.0 } else { 0.0 },
            };
            (j, h)
        } else {
            let (aa, bb) = match qtype { 4 => (0.0, 1.0), 5 => (0.5, 0.5), 6 => (0.0, 0.0),
                                         8 => (1.0 / 3.0, 1.0 / 3.0), _ => (3.0 / 8.0, 3.0 / 8.0) };
            let nppm = aa + p * (nf + 1.0 - aa - bb);
            let j = (nppm + fuzz).floor();
            let h = nppm - j;
            (j, if h.abs() < fuzz { 0.0 } else { h })
        };
        // R pads x as c(x[1], x[1], x, x[n], x[n]) and reads x[j+2] and
        // x[j+3] (1-based): padded position k is v[k - 3], clamped.
        let at = |k: f64| v[((k as i64) - 3).clamp(0, n as i64 - 1) as usize];
        let (xl, xh) = (at(j + 2.0), at(j + 3.0));
        let mut q = xl;
        if h == 1.0 { q = xh; }
        else if 0.0 < h && h < 1.0 && xl != xh { q = (1.0 - h) * xl + h * xh; }
        Some(q)
    }).collect();
    r2_memory::scratch_release(v);
    Ok(RVal::Numeric(result.into(), attrs))
}

pub fn bi_range(a: &[EvalArg]) -> Result<RVal, R2Err> {
    // R's range: c(min, max) under the shared NA rules (r2_types::na).
    // `finite = TRUE` leaves out infinities as well as missing values.
    let finite_only: Vec<EvalArg>;
    let a = if named(a, "finite").and_then(|v| v.as_logicals().ok()).and_then(|v| v.first().copied().flatten()) == Some(true) {
        finite_only = r2_types::na::data_args(a).into_iter().filter(|x| x.name.as_deref() != Some("finite")).map(|x| {
            let kept: Vec<Real> = x.value.as_reals()?.into_iter().filter(|v| v.is_some_and(f64::is_finite)).collect();
            Ok(EvalArg { name: x.name.clone(), value: RVal::Numeric(kept.into(), Attrs::default()) })
        }).collect::<Result<_, R2Err>>()?;
        &finite_only[..]
    } else { a };
    let r = crate::on_clean(a, true, |x| (crate::extreme(x, false), crate::extreme(x, true)), |t| t.0.is_nan())?;
    let (lo, hi) = match r { Ok((lo, hi)) => (Some(lo), Some(hi)), Err(m) => (m, m) };
    Ok(RVal::Numeric(vec![lo, hi].into(), Attrs::default()))
}

// Phase K.8: which.min / which.max now route through r2-kernel's
// `which_min` / `which_max`. The previous implementations didn't
// propagate NA — they silently skipped Nones, which can give wrong
// answers when the actual extremum is NA. R's behavior is to return
// `integer(0)` when all-NA; we return the smallest valid index as a
// pragmatic 1-based answer (caller can check for non-empty input first).
//
// Note: R uses 1-based indexing; the kernel returns 0-based, so we add 1.
pub fn bi_which_min(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    match r2_kernel::which_min(&v) {
        Some(idx) => Ok(rint((idx + 1) as i32)),
        None => Ok(RVal::Integer(Vec::<r2_types::Integer>::new().into(), Attrs::default())),
    }
}

pub fn bi_which_max(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let v = first(a).as_reals()?;
    match r2_kernel::which_max(&v) {
        Some(idx) => Ok(rint((idx + 1) as i32)),
        None => Ok(RVal::Integer(Vec::<r2_types::Integer>::new().into(), Attrs::default())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nums(v: &[f64]) -> RVal {
        use r2_types::Reals;
        // Columnar-first: dense, no NAs by construction.
        RVal::Numeric(Reals::from_dense_f64(v.to_vec()), Attrs::default())
    }
    fn evarg(v: RVal) -> EvalArg { EvalArg { name: None, value: v } }

    #[test]
    fn cov_perfect_correlation_equals_var() {
        let x = nums(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let r = bi_cov(&[evarg(x.clone()), evarg(x)]).unwrap();
        match r {
            RVal::Numeric(v, _) => assert!((v[0].unwrap() - 2.5).abs() < 1e-12),
            _ => panic!(),
        }
    }

    #[test]
    fn diff_pairs() {
        let r = bi_diff(&[evarg(nums(&[1.0, 3.0, 6.0, 10.0]))]).unwrap();
        match r {
            RVal::Numeric(v, _) => {
                let got: Vec<f64> = v.iter().filter_map(|x| *x).collect();
                assert_eq!(got, vec![2.0, 3.0, 4.0]);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn cumsum_accumulates() {
        let r = bi_cumsum(&[evarg(nums(&[1.0, 2.0, 3.0]))]).unwrap();
        match r {
            RVal::Numeric(v, _) => {
                let got: Vec<f64> = v.iter().filter_map(|x| *x).collect();
                assert_eq!(got, vec![1.0, 3.0, 6.0]);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn cummax_is_running_max() {
        let r = bi_cummax(&[evarg(nums(&[3.0, 1.0, 4.0, 1.0, 5.0]))]).unwrap();
        match r {
            RVal::Numeric(v, _) => {
                let got: Vec<f64> = v.iter().filter_map(|x| *x).collect();
                assert_eq!(got, vec![3.0, 3.0, 4.0, 4.0, 5.0]);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn quantile_default_returns_5_breakpoints() {
        let r = bi_quantile(&[evarg(nums(&[1.0, 2.0, 3.0, 4.0, 5.0]))]).unwrap();
        match r {
            RVal::Numeric(v, _) => {
                let got: Vec<f64> = v.iter().filter_map(|x| *x).collect();
                assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn range_returns_min_max() {
        let r = bi_range(&[evarg(nums(&[3.0, 1.0, 4.0, 1.0, 5.0]))]).unwrap();
        match r {
            RVal::Numeric(v, _) => {
                let got: Vec<f64> = v.iter().filter_map(|x| *x).collect();
                assert_eq!(got, vec![1.0, 5.0]);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn which_min_max_are_1_based() {
        assert!(matches!(
            bi_which_min(&[evarg(nums(&[3.0, 1.0, 4.0]))]).unwrap(),
            RVal::Integer(v, _) if v[0] == Some(2)
        ));
        assert!(matches!(
            bi_which_max(&[evarg(nums(&[3.0, 1.0, 4.0]))]).unwrap(),
            RVal::Integer(v, _) if v[0] == Some(3)
        ));
    }
}
