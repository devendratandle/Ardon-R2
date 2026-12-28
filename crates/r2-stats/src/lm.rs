//! lm: linear regression by least squares.

use crate::models::*;
use crate::moments;
use r2_types::{Attrs, EvalArg, Matrix, R2Err, RVal, TypeInstance};
use std::collections::HashMap;
use std::sync::Arc;

// ─────────────────────────────────────────────────────────────────────
// lm — Ordinary least squares via normal equations
// ─────────────────────────────────────────────────────────────────────

pub fn bi_lm(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let a = &r2_types::na::omit_incomplete(a)[..];
    refuse_unused(a, "lm")?;
    let first = gv(a, 0);
    // Which term each column of the design comes from (0 is the intercept),
    // the terms' labels, and the response's name: what anova() needs.
    let mut assign: Vec<i32> = vec![0];
    let mut terms: Vec<String> = Vec::new();
    let mut response = String::from("y");

    let (y_vec, x_mat, col_names) = if is_formula(&first) {
        let items: Vec<(Option<Arc<str>>, RVal)> = match &first { RVal::List(v, _) => v.clone(), _ => vec![] };
        let lhs_raw = items.iter().find(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("~lhs"))
            .map(|(_, v)| v.clone()).unwrap_or(RVal::Null);
        let rhs_raw = items.iter().find(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("~rhs"))
            .map(|(_, v)| v.clone()).unwrap_or(RVal::Null);
        let lhs = match &lhs_raw {
            RVal::List(items, _) if !items.is_empty() => {
                items[0].1.clone()
            }
            other => other.clone(),
        };
        response = crate::terms::response_name(&items);
        let y_raw = lhs.as_reals()?;
        // The shared model matrix (terms.rs): interactions, `- 1`, contrasts.
        let (predictor_cols, names, intercept) = crate::terms::model_columns(&rhs_raw)?;
        let (y, predictor_cols) = complete_cases(&y_raw, &predictor_cols)?;
        let n = y.len();
        let p = predictor_cols.len() + intercept as usize;
        let mut x_data = if intercept { vec![1.0f64; n] } else { Vec::with_capacity(n * p) };
        for col in &predictor_cols { x_data.extend(col); }
        (y, Matrix::new(x_data, n, p), names)
    } else {
        // Two-vector legacy path: lm(y, x). Phase S.1 — expand factor/char x.
        let y_raw = gv(a, 0).as_reals()?;
        let x_raw_val = gv(a, 1);
        let (x_cols, x_names) = model_matrix_expand("x1", &x_raw_val)?;
        terms.push("x1".into());
        assign.extend(std::iter::repeat(1).take(x_cols.len()));
        let (y, x_cols) = complete_cases(&y_raw, &x_cols)?;
        let n = y.len();
        let p = x_cols.len() + 1;
        let mut x_data = vec![1.0f64; n];
        for col in &x_cols { x_data.extend(col); }
        let mut full_names = vec!["(Intercept)".to_string()];
        full_names.extend(x_names);
        (y, Matrix::new(x_data, n, p), full_names)
    };

    let n = y_vec.len();
    // One block does the fit, as R's lm.fit calls dqrls: dqrdc2's pivoting
    // (tol 1e-7) decides the aliased columns (reported NA), and the same QR
    // gives coefficients, residuals and the R factor for chol2inv — XᵀX is
    // never formed, so the condition number is not squared anywhere.
    let p_full = x_mat.ncol;
    let fit = r2_linalg::linpack::dqrls(&x_mat.data, n, p_full, &y_vec, 1e-7);
    let kept = fit.kept();
    let p = fit.rank;
    let coeffs: Vec<f64> = kept.iter().map(|&j| fit.coef[j]).collect();
    let residuals = fit.residuals.clone();
    let fitted = fit.fitted.clone();

    let ss_res: f64 = residuals.iter().map(|r| r * r).sum();
    // Total SS via the shared centred-moment primitive (same numerics as
    // sd/var/cor everywhere else).
    let (_, _, ss_centred) = moments::centred1_dense(&y_vec);
    // Without an intercept R measures fit against 0, not the mean: the total
    // is sum(y^2) and the model df is p (summary.lm, df.int = 0).
    let has_int = col_names.first().map(|s| s == "(Intercept)").unwrap_or(false);
    let ss_tot = if has_int { ss_centred } else { y_vec.iter().map(|v| v * v).sum() };
    let df_int = has_int as usize;
    // R: an intercept-only model has R² = adj R² = 0 by definition.
    let r_squared = if p == df_int || ss_tot <= 0.0 { 0.0 } else { 1.0 - ss_res / ss_tot };
    let adj_r2 = if n > p && p > df_int { 1.0 - (1.0 - r_squared) * (n - df_int) as f64 / (n - p) as f64 } else { 0.0 };
    let rse = if n > p { (ss_res / (n - p) as f64).sqrt() } else { 0.0 };

    // (XᵀX)⁻¹ = R⁻¹R⁻ᵀ — R's chol2inv(qr.R).
    let xtx_inv_result = r2_linalg::chol2inv(p, &fit.r_factor());
    let mut std_errors = vec![0.0; p];
    let mut t_values = vec![0.0; p];
    let mut p_values = vec![1.0; p];
    if let Ok(xtx_inv) = &xtx_inv_result {
        let sigma2 = if n > p { ss_res / (n - p) as f64 } else { 1.0 };
        // Residual degrees of freedom for the coefficient t-tests. R uses
        // the t-distribution (Pr(>|t|)), not the normal — the difference
        // matters at small n. t_cdf is exact (Lentz incomplete beta).
        let df_resid = if n > p { (n - p) as f64 } else { 0.0 };
        for j in 0..p {
            let var_j = xtx_inv[j * p + j] * sigma2;
            std_errors[j] = if var_j > 0.0 { var_j.sqrt() } else { 0.0 };
            t_values[j] = if std_errors[j] > 1e-15 { coeffs[j] / std_errors[j] } else { 0.0 };
            p_values[j] = if df_resid > 0.0 {
                2.0 * crate::htest::t_cdf(-t_values[j].abs(), df_resid)   // tail directly; 1 - cdf cancelled to 0
            } else { 1.0 };
        }
    }
    let ss_reg = ss_tot - ss_res;
    let f_stat = if p > df_int && n > p && ss_res > 0.0 {
        (ss_reg / (p - df_int) as f64) / (ss_res / (n - p) as f64)
    } else { 0.0 };

    // Back to one entry per design column: NA where a column was aliased.
    let full = |v: &[f64]| -> Vec<Option<f64>> {
        let mut out = vec![None; p_full];
        for (k, &j) in kept.iter().enumerate() { out[j] = Some(v[k]); }
        out
    };
    let num = |v: Vec<Option<f64>>, attrs: Attrs| RVal::Numeric(v.into(), attrs);
    let mut coef_attrs = Attrs::default();
    coef_attrs.names = Some(col_names.iter().map(|s| Arc::from(s.as_str())).collect());
    let coef_val = num(full(&coeffs), coef_attrs);

    let mut fields = HashMap::new();
    // what anova() reads; the dot keeps it out of names(fit)
    fields.insert(Arc::from(".x"), RVal::Matrix(x_mat.clone()));
    fields.insert(Arc::from(".y"), rnums(&y_vec));
    fields.insert(Arc::from(".assign"), RVal::Integer(assign.iter().map(|&k| Some(k)).collect(), Attrs::default()));
    fields.insert(Arc::from(".terms"), RVal::Character(terms.iter().map(|t| Some(Arc::from(t.as_str()))).collect(), Attrs::default()));
    fields.insert(Arc::from(".response"), RVal::Character(vec![Some(Arc::from(response.as_str()))].into(), Attrs::default()));
    keep_formula(&mut fields, &first);
    // the columns it was fitted to, which contrast() asks about
    if is_formula(&first) { fields.insert(Arc::from(".model"), first.clone()); }
    fields.insert(Arc::from("coefficients"), coef_val);
    fields.insert(Arc::from("residuals"), rnums(&residuals));
    fields.insert(Arc::from("deviance"), rnum(ss_res)); // deviance.lm = RSS
    fields.insert(Arc::from("fitted.values"), rnums(&fitted));
    fields.insert(Arc::from("r.squared"), rnum(r_squared));
    fields.insert(Arc::from("adj.r.squared"), rnum(adj_r2));
    fields.insert(Arc::from("df"), rint((n - p) as i32));
    fields.insert(Arc::from("sigma"), rnum(rse));
    fields.insert(Arc::from("std.errors"), num(full(&std_errors), Attrs::default()));
    fields.insert(Arc::from("t.values"), num(full(&t_values), Attrs::default()));
    fields.insert(Arc::from("p.values"), num(full(&p_values), Attrs::default()));
    fields.insert(Arc::from("rank"), rint(p as i32));
    fields.insert(Arc::from("f.statistic"), rnum(f_stat));
    if let Some(call_str) = gn(a, "_call") { fields.insert(Arc::from("call"), call_str); }
    // The sequential (Type I) table anova() prints, from the same terms.
    if let Some((yname, yk, d)) = crate::terms::formula_frame(a)? {
        let s = crate::terms::sequential_ss(&yk, &d.cols, &d.assign, d.terms.len(), d.intercept);
        let mut t = crate::terms::table(&d.terms, &s);
        t.push((Arc::from("response"), RVal::Character(vec![Some(Arc::from(yname.as_str()))].into(), Attrs::default())));
        fields.insert(Arc::from(".anova"), RVal::list(t.into_iter().map(|(k, v)| (Some(k), v)).collect()));
    }
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("lm"), fields }))
}
