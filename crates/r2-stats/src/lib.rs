#![cfg_attr(test, allow(clippy::disallowed_methods))] // tests measure against std's maths
//! R2 Stats — canonical statistical math.
//!
//! Per docs/ARCHITECTURE.md §5 Phase R:
//!   - Each statistical operation is defined ONCE here.
//!   - r2-engine's `bi_*` functions are thin wrappers that handle
//!     argument parsing/coercion, then delegate to this crate.
//!   - This crate has no dependency on r2-engine — it's reusable by
//!     any Rust caller (other R2 builtins, addon packages, third-party
//!     consumers, the future general-purpose stats framework).
//!
//! Backend dispatch (Serial / Rayon / future GPU) lives below this layer
//! in `r2-kernel`. This crate is pure math + NA semantics; it doesn't
//! know about parallelism.
//!
//! Locked decisions honoured:
//!   §4.5 Pure-Rust deps only — depends on `r2-types` and `r2-kernel`.
//!   §4.9 Parallelism stays below the kernel layer; this crate uses the
//!        kernel's public API and never touches Rayon directly.

use r2_kernel::{ReduceOp, MapOp, BinaryOp};
use r2_types::*;

// ── Routed output macros ─────────────────────────────────────────────
// Drop-in replacements for `println!` / `print!` that send through the
// engine/GUI-capturable sink (r2_types::out) instead of raw stdout, so
// formatted results (t.test, aov, manova, summary, …) appear in the
// desktop GUI console — not just a terminal. Defined before the module
// declarations so every submodule can use them.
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
pub fn __rerr(s: &str) { r2_types::out::rerr(s); }

pub mod dist;
pub mod betagamma;
pub(crate) mod betatail;
pub(crate) mod tquantile;
pub(crate) mod gammatail;
pub mod classics;
pub mod families;
pub mod rfamilies;
pub mod moments;
pub mod summary;
pub mod covmat;
pub mod robust;
pub mod htest;
pub mod models;
pub mod anova_lm;
pub mod rng;
pub mod mt;
pub(crate) mod rcounts;
pub(crate) mod rcontinuous;
pub(crate) mod rhyper;
pub mod sample;
pub mod terms;
pub mod strata;
pub mod multivariate;
pub mod mixed;
pub mod time;
pub mod plssem;

// Re-export numerical helpers for engine-side callers (model summaries
// like lm/glm still print inline using these).
pub use dist::{erf, erfc, phi, phi_upper, qnorm_approx};
pub use htest::{
    chi_sq_cdf, chi_sq_quantile, chi_sq_sf, dgamma, fmt_pval, gamma_approx, incomplete_beta, ln_gamma,
    pgamma_log_tails,
    signif_stars, t_cdf,
};

// ── Reductions ───────────────────────────────────────────────────────
//
// Each reduction is one line — the kernel handles serial/parallel
// dispatch and NA propagation internally. The engine's `bi_*` wrappers
// call these.

pub fn sum(v: &[Real])    -> Real { r2_kernel::reduce(ReduceOp::Sum,    v) }
pub fn mean(v: &[Real])   -> Real { r2_kernel::reduce(ReduceOp::Mean,   v) }
pub fn min(v: &[Real])    -> Real { r2_kernel::reduce(ReduceOp::Min,    v) }
pub fn max(v: &[Real])    -> Real { r2_kernel::reduce(ReduceOp::Max,    v) }
pub fn prod(v: &[Real])   -> Real { r2_kernel::reduce(ReduceOp::Prod,   v) }
pub fn var(v: &[Real])    -> Real { r2_kernel::reduce(ReduceOp::Var,    v) }
pub fn sd(v: &[Real])     -> Real { r2_kernel::reduce(ReduceOp::Sd,     v) }
pub fn median(v: &[Real]) -> Real { r2_kernel::reduce(ReduceOp::Median, v) }

// ── Element-wise math (re-exposed via the map kernel) ────────────────

pub fn sqrt(v: &[Real]) -> Vec<Real> { r2_kernel::map(MapOp::Sqrt, v) }
pub fn abs(v: &[Real])  -> Vec<Real> { r2_kernel::map(MapOp::Abs,  v) }
pub fn exp(v: &[Real])  -> Vec<Real> { r2_kernel::map(MapOp::Exp,  v) }
pub fn ln(v: &[Real])   -> Vec<Real> { r2_kernel::map(MapOp::Ln,   v) }

// ── Two-vector statistics ────────────────────────────────────────────
//
// Correlation and covariance — Bessel-corrected (sample, n-1 divisor).
// Matches R's `cor()` and `cov()`.

pub fn cov(x: &[Real], y: &[Real]) -> Real {
    let pairs: Vec<(f64, f64)> = x.iter().zip(y.iter())
        .filter_map(|(a, b)| match (a, b) { (Some(a), Some(b)) => Some((*a, *b)), _ => None })
        .collect();
    let n = pairs.len();
    if n < 2 { return None; }
    let nf = n as f64;
    let mx = pairs.iter().map(|(a, _)| a).sum::<f64>() / nf;
    let my = pairs.iter().map(|(_, b)| b).sum::<f64>() / nf;
    let c = pairs.iter().map(|(a, b)| (a - mx) * (b - my)).sum::<f64>() / (nf - 1.0);
    Some(c)
}

pub fn cor(x: &[Real], y: &[Real]) -> Real {
    let pairs: Vec<(f64, f64)> = x.iter().zip(y.iter())
        .filter_map(|(a, b)| match (a, b) { (Some(a), Some(b)) => Some((*a, *b)), _ => None })
        .collect();
    let n = pairs.len();
    if n < 2 { return None; }
    let nf = n as f64;
    let mx = pairs.iter().map(|(a, _)| a).sum::<f64>() / nf;
    let my = pairs.iter().map(|(_, b)| b).sum::<f64>() / nf;
    let c  = pairs.iter().map(|(a, b)| (a - mx) * (b - my)).sum::<f64>() / (nf - 1.0);
    let sx = (pairs.iter().map(|(a, _)| (a - mx).powi(2)).sum::<f64>() / (nf - 1.0)).sqrt();
    let sy = (pairs.iter().map(|(_, b)| (b - my).powi(2)).sum::<f64>() / (nf - 1.0)).sqrt();
    if sx == 0.0 || sy == 0.0 { None } else { Some(c / (sx * sy)) }
}

// ── Element-wise binary (passthroughs to kernel) ─────────────────────

pub fn add(a: &[Real], b: &[Real]) -> Vec<Real> { r2_kernel::binary(BinaryOp::Add, a, b) }
pub fn sub(a: &[Real], b: &[Real]) -> Vec<Real> { r2_kernel::binary(BinaryOp::Sub, a, b) }
pub fn mul(a: &[Real], b: &[Real]) -> Vec<Real> { r2_kernel::binary(BinaryOp::Mul, a, b) }
pub fn div(a: &[Real], b: &[Real]) -> Vec<Real> { r2_kernel::binary(BinaryOp::Div, a, b) }

// ════════════════════════════════════════════════════════════════════
// Builtin wrappers — Phase R completion
// ════════════════════════════════════════════════════════════════════
//
// One generic type-coercion helper handles RVal → Vec<Real> for the
// common numeric inputs. Each `bi_*` becomes a 3-line wrapper.
//
// Builtins return `Result<RVal, R2Err>`. Both types live in r2-types.
// The function signature matches r2-engine's `BuiltinFn` — no engine
// dep needed because we don't use the `&mut Engine` parameter for
// pure stats operations.

fn coerce_reals(arg: &RVal) -> Result<Vec<Real>, R2Err> {
    match arg {
        RVal::Numeric(v, _) => Ok(v.as_vec().clone()),
        RVal::Integer(v, _) => Ok(v.iter().map(|x| x.map(|n| n as f64)).collect()),
        RVal::Logical(v, _) => Ok(v.iter().map(|x| x.map(|b| if b { 1.0 } else { 0.0 })).collect()),
        RVal::Matrix(m) => Ok(na::from_cells(&m.data)),
        _ => Err(R2Err {
            msg: format!("cannot reduce non-numeric '{}'", arg.type_name()),
            kind: ErrKind::Type,
        }),
    }
}

/// Run `f` on the present values of the data arguments (every one when
/// `variadic`, else the first), cleaned by `r2_types::na`: `na.rm` read
/// once, NA and NaN dropped together, NA winning over NaN when kept.
/// A missing input gives `Err(missing)` without calling `f`.
/// `nan_out` says whether a result is NaN (see `na::reduce_columnar`).
pub(crate) fn on_clean<T>(
    args: &[EvalArg], variadic: bool, f: impl Fn(&[f64]) -> T, nan_out: impl Fn(&T) -> bool,
) -> Result<Result<T, Real>, R2Err> {
    use r2_types::na::{self, Clean};
    let na_mode = na::na_rm(args)?;
    let data = na::data_args(args);
    let data = if variadic { &data[..] } else { &data[..data.len().min(1)] };
    if let [one] = data {
        if let RVal::Numeric(v, _) = &one.value {
            let col = v.columnar();
            return Ok(na::reduce_columnar(col.values(), col.valid_bits(), col.null_count(), na_mode, f, nan_out));
        }
    }
    let (mut all, mut miss) = (Vec::new(), None);
    for a in data {
        match na::clean_reals(&coerce_reals(&a.value)?, na_mode) {
            Clean::Values(xs) => all.extend_from_slice(&xs),
            Clean::Missing(m) => miss = na::worst(miss, m),
        }
    }
    Ok(match miss { Some(m) => Err(m), None => Ok(f(&all)) })
}

fn num(x: Real) -> RVal { RVal::Numeric(vec![x].into(), Attrs::default()) }

/// R's `min`/`max`: NaN if any value is NaN, +-Inf with R's warning when
/// there is no value.
pub(crate) fn extreme(xs: &[f64], is_max: bool) -> f64 {
    if xs.is_empty() {
        let (name, inf) = if is_max { ("max", "-Inf") } else { ("min", "Inf") };
        r2_types::na::warn(format!("no non-missing arguments to {name}; returning {inf}"));
        return if is_max { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    if is_max { lanes::<true>(xs) } else { lanes::<false>(xs) }
}

/// Eight lanes of plain compares (they vectorise; `f64::max` would not),
/// NaN tracked on the side and returned when seen.
fn lanes<const MAX: bool>(xs: &[f64]) -> f64 {
    #[inline(always)]
    fn better<const MAX: bool>(x: f64, m: f64) -> bool { if MAX { x > m } else { x < m } }
    let init = if MAX { f64::NEG_INFINITY } else { f64::INFINITY };
    let mut acc = [init; 8];
    let mut nan = false;
    let chunks = xs.chunks_exact(8);
    let tail = chunks.remainder();
    for c in chunks {
        for i in 0..8 { let x = c[i]; nan |= x.is_nan(); if better::<MAX>(x, acc[i]) { acc[i] = x; } }
    }
    for &x in tail { nan |= x.is_nan(); if better::<MAX>(x, acc[0]) { acc[0] = x; } }
    if nan { return f64::NAN; }
    acc.iter().copied().fold(init, |m, x| if better::<MAX>(x, m) { x } else { m })
}

/// The median; NaN if any value is NaN (made NA by the caller), NA if empty.
fn median_clean(xs: &[f64]) -> Real {
    let n = xs.len();
    if n == 0 { return None; }
    if xs.iter().any(|x| x.is_nan()) { return Some(f64::NAN); }
    let mut buf = xs.to_vec();
    let (lower, mid, _) = buf.select_nth_unstable_by(n / 2, f64::total_cmp);
    let hi = *mid;
    if n % 2 == 1 { return Some(hi); }
    let lo = lower.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some((lo + hi) / 2.0)
}

fn nan(x: &f64) -> bool { x.is_nan() }
fn nan_opt(x: &Real) -> bool { x.is_some_and(f64::is_nan) }

/// A reduction to one double: the value, or the missing value it became.
fn one(r: Result<f64, Real>) -> RVal { num(r.map(Some).unwrap_or_else(|m| m)) }
/// var/sd/median: any missing value (NA or NaN) makes the result NA, as in R.
fn one_na(r: Result<Real, Real>) -> RVal { num(r.unwrap_or(None)) }

/// One vector with NA to drop, reduced in place under its bitmap by `f`. A
/// NaN among the values shows in the result; then (and for any other call)
/// this is None and the general way decides.
fn in_place(args: &[EvalArg], f: impl Fn(&[f64], &[u8]) -> f64) -> Result<Option<RVal>, R2Err> {
    use r2_types::na::{self, Na};
    if na::na_rm(args)? != Na::Remove { return Ok(None); }
    let [data] = na::data_args(args)[..] else { return Ok(None) };
    let RVal::Numeric(v, _) = &data.value else { return Ok(None) };
    let col = v.columnar();
    let Some(bits) = col.valid_bits().filter(|_| col.null_count() > 0) else { return Ok(None) };
    let r = f(col.values(), bits);
    Ok((!r.is_nan()).then(|| num(Some(r))))
}

pub fn bi_sum(args: &[EvalArg]) -> Result<RVal, R2Err> {
    if let Some(r) = in_place(args, r2_arrow::rsum::sum_valid)? { return Ok(r); }
    Ok(one(on_clean(args, true, r2_arrow::rsum::sum, nan)?))
}
pub fn bi_prod(args: &[EvalArg]) -> Result<RVal, R2Err> { Ok(one(on_clean(args, true, r2_arrow::rsum::prod, nan)?)) }
pub fn bi_mean(args: &[EvalArg]) -> Result<RVal, R2Err> {
    if let Some(t) = robust::trim_arg(args)? { return robust::trimmed_mean(args, t); }
    if let Some(r) = in_place(args, r2_arrow::rsum::mean_valid)? { return Ok(r); }
    Ok(one(on_clean(args, false, |x| if x.is_empty() { f64::NAN } else { r2_arrow::rsum::mean(x) }, |m| m.is_nan())?))
}
pub fn bi_min(args: &[EvalArg]) -> Result<RVal, R2Err> { Ok(one(on_clean(args, true, |x| extreme(x, false), nan)?)) }
pub fn bi_max(args: &[EvalArg]) -> Result<RVal, R2Err> { Ok(one(on_clean(args, true, |x| extreme(x, true), nan)?)) }
pub fn bi_var(args: &[EvalArg]) -> Result<RVal, R2Err> {
    // var(matrix or data frame) is its covariance matrix, as in R
    if let Some(r) = crate::covmat::pairwise(args, false) { return r; }
    // var(x, y) is their covariance; na.rm = TRUE drops the incomplete pairs
    let second = args.iter().skip(1).find(|a| a.name.is_none() || a.name.as_deref() == Some("y"));
    if let Some(y) = second.filter(|a| !matches!(a.value, RVal::Null)) {
        let mut pair = vec![EvalArg { name: None, value: args[0].value.clone() }, EvalArg { name: None, value: y.value.clone() }];
        let given = args.iter().find(|a| a.name.as_deref() == Some("use")).cloned();
        let complete = || EvalArg { name: Some("use".into()), value: RVal::Character(vec![Some("na.or.complete".into())].into(), Attrs::default()) };
        let remove = na::na_rm(args)? == na::Na::Remove;
        pair.extend(given.or_else(|| remove.then(complete)));
        return crate::summary::bi_cov(&pair);
    }
    Ok(one_na(on_clean(args, false, |x| (x.len() >= 2).then(|| r2_arrow::rsum::var(x)), nan_opt)?))
}
pub fn bi_sd(args: &[EvalArg]) -> Result<RVal, R2Err> {
    Ok(one_na(on_clean(args, false, |x| (x.len() >= 2).then(|| r2_arrow::rsum::var(x).sqrt()), nan_opt)?))
}
pub fn bi_median(args: &[EvalArg]) -> Result<RVal, R2Err> {
    Ok(one_na(on_clean(args, false, median_clean, nan_opt)?))
}

/// Returns the list of (name, function-pointer) pairs this crate exports.
/// r2-engine's startup calls this and adds each entry to its registry.
/// Pattern locks in: every domain crate (`r2-ml`, `r2-data`, `r2-graphics`)
/// will export the same shape — `pub fn register_builtins()`.
///
/// Note: the returned signature is `fn(&[EvalArg]) -> Result<RVal, R2Err>`
/// — pure-stats builtins do not need `&mut Engine`. r2-engine wraps these
/// to match its `BuiltinFn` signature at registration time.
pub fn register_builtins() -> Vec<(&'static str, fn(&[EvalArg]) -> Result<RVal, R2Err>)> {
    vec![
        ("sum",    bi_sum),
        ("mean",   bi_mean),
        ("min",    bi_min),
        ("max",    bi_max),
        ("prod",   bi_prod),
        ("var",    bi_var),
        ("sd",     bi_sd),
        ("median", bi_median),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum_mean_known() {
        let v: Vec<Real> = vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)];
        assert_eq!(sum(&v),  Some(10.0));
        assert_eq!(mean(&v), Some(2.5));
        assert_eq!(min(&v),  Some(1.0));
        assert_eq!(max(&v),  Some(4.0));
    }

    #[test]
    fn na_rm_flag_is_honored() {
        fn val(r: RVal) -> Option<f64> {
            if let RVal::Numeric(v, _) = r { v.as_vec().first().copied().flatten() } else { None }
        }
        // data = c(1, 2, NA, 4)
        let data = EvalArg {
            name: None,
            value: RVal::Numeric(vec![Some(1.0), Some(2.0), None, Some(4.0)].into(), Attrs::default()),
        };
        let narm = EvalArg {
            name: Some(std::sync::Arc::from(na::NA_RM)),
            value: RVal::Logical(Logicals::new(vec![Some(true)]), Attrs::default()),
        };
        let with = vec![data.clone(), narm];
        assert_eq!(val(bi_sum(&with).unwrap()),  Some(7.0));
        assert_eq!(val(bi_mean(&with).unwrap()), Some(7.0 / 3.0));
        assert_eq!(val(bi_min(&with).unwrap()),  Some(1.0));
        assert_eq!(val(bi_max(&with).unwrap()),  Some(4.0));
        assert_eq!(val(bi_median(&with).unwrap()), Some(2.0));
        // Default (no na.rm): NA propagates.
        assert_eq!(val(bi_mean(&[data]).unwrap()), None);
    }

    #[test]
    fn test_sd_var_match() {
        // [2,4,4,4,5,5,7,9] — mean=5, sum-of-squared-dev=32, sample var=32/7≈4.5714.
        let v: Vec<Real> = vec![Some(2.0), Some(4.0), Some(4.0), Some(4.0), Some(5.0), Some(5.0), Some(7.0), Some(9.0)];
        let s = sd(&v).unwrap();
        let va = var(&v).unwrap();
        assert!((va - 32.0/7.0).abs() < 1e-10, "var={}", va);
        assert!((s - (32.0/7.0_f64).sqrt()).abs() < 1e-10, "sd={}", s);
        assert!((va.sqrt() - s).abs() < 1e-10);
    }

    #[test]
    fn test_cor_perfect_linear() {
        let x: Vec<Real> = vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0)];
        let y: Vec<Real> = vec![Some(2.0), Some(4.0), Some(6.0), Some(8.0), Some(10.0)];
        let r = cor(&x, &y).unwrap();
        assert!((r - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_cov_matches_var() {
        // cov(x, x) == var(x)
        let x: Vec<Real> = vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0)];
        assert!((cov(&x, &x).unwrap() - var(&x).unwrap()).abs() < 1e-12);
    }

    #[test]
    fn test_na_propagates() {
        let v: Vec<Real> = vec![Some(1.0), None, Some(3.0)];
        assert_eq!(sum(&v),  None);
        assert_eq!(mean(&v), None);
    }

    #[test]
    fn test_map_ops() {
        let v: Vec<Real> = vec![Some(4.0), Some(9.0), Some(16.0)];
        let s = sqrt(&v);
        assert_eq!(s, vec![Some(2.0), Some(3.0), Some(4.0)]);
    }
}
