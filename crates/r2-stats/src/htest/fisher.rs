//! `fisher.test` on a 2 x 2 table: the exact hypergeometric test.

use super::tests_impl::{check_counts, cross_counts, two_way_counts};
use super::*;
use r2_kernel::smath;
use r2_types::{EvalArg, R2Err, RVal, TypeInstance};
use std::collections::HashMap;

/// log C(n, k) via log-gamma. Returns -∞ when k > n or k < 0.
fn lchoose(n: i64, k: i64) -> f64 {
    if k < 0 || k > n { return f64::NEG_INFINITY; }
    ln_gamma((n + 1) as f64) - ln_gamma((k + 1) as f64) - ln_gamma((n - k + 1) as f64)
}

/// Hypergeometric PMF for 2×2 tables with fixed margins.
/// `k` = count in cell (0,0); other cells determined by row/col totals.
/// P(X=k) = C(n1, k) · C(n2, m1-k) / C(n, m1)
fn hypergeom_pmf(k: i64, n1: i64, n2: i64, m1: i64) -> f64 {
    let n = n1 + n2;
    let log_p = lchoose(n1, k) + lchoose(n2, m1 - k) - lchoose(n, m1);
    if log_p.is_finite() { smath::exp(log_p) } else { 0.0 }
}

pub fn bi_fisher_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let x = first(a);
    let y = a.iter().skip(1).find(|e| e.name.is_none() || e.name.as_deref() == Some("y")).map(|e| &e.value);
    let (cells, nr, nc) = match (two_way_counts(&x), y) {
        (Some(t), _) => t,
        (None, Some(y)) if !matches!(y, RVal::Null) => cross_counts(&x, y)?,
        _ => return Err(runtime_err("fisher.test needs a 2x2 matrix".into())),
    };
    if nr != 2 || nc != 2 {
        return Err(runtime_err("fisher.test needs a 2x2 matrix".into()));
    }
    check_counts(&cells)?;
    // column-major: a c b d
    let [aa, cc, bb, dd] = [0, 1, 2, 3].map(|k| cells[k].round() as i64);

    // Sample odds ratio for the report (NOT the conditional MLE — matches
    // R's `estimate` field semantics for fisher.test 2x2).
    let or = if bb > 0 && cc > 0 {
        (aa as f64 * dd as f64) / (bb as f64 * cc as f64)
    } else {
        f64::INFINITY
    };

    // Fixed-margins exact test. Cell (0,0) ~ Hypergeometric(n, m1, n1).
    let n1 = aa + bb;        // row 0 total
    let n2 = cc + dd;        // row 1 total
    let m1 = aa + cc;        // col 0 total
    let k_min = (m1 - n2).max(0);
    let k_max = m1.min(n1);

    // Two-sided p: sum over the conditional distribution of all outcomes
    // at least as extreme as observed (P(X=k) <= P(X=aa)). This is R's
    // default `alternative = "two.sided"` semantics.
    let p_obs = hypergeom_pmf(aa, n1, n2, m1);
    // Tolerance trims floating-point ties that should be counted in.
    let tol = 1e-7 * p_obs.max(1.0);
    let mut p_value = 0.0_f64;
    for k in k_min..=k_max {
        let p_k = hypergeom_pmf(k, n1, n2, m1);
        if p_k <= p_obs + tol {
            p_value += p_k;
        }
    }
    let p_value = p_value.clamp(0.0, 1.0);

    soutln!("\n  Fisher's Exact Test for Count Data\n");
    soutln!("p-value = {}", fmt_pval(p_value));
    soutln!("alternative hypothesis: true odds ratio is not equal to 1");
    soutln!("sample estimate:");
    soutln!("odds ratio: {}", fmt_n(or));

    let mut fields = HashMap::new();
    fields.insert(Arc::from("p.value"), rnum(p_value));
    fields.insert(Arc::from("estimate"), named(&[or], &["odds ratio"]));
    fields.insert(Arc::from("method"), rstr("Fisher's Exact Test for Count Data"));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("fisher.test"), fields }))
}
