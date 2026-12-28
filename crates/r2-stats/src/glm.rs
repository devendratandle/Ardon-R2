//! glm: binomial and Poisson regression by iteratively reweighted least squares.

use crate::models::*;
use crate::moments;
use crate::phi_upper;
use r2_kernel::smath;
use r2_types::{Attrs, ErrKind, EvalArg, Matrix, R2Err, RVal, TypeInstance};
use std::collections::HashMap;
use std::sync::Arc;

// ─────────────────────────────────────────────────────────────────────
// glm — Generalized linear model via IRLS (binomial / poisson) or OLS
// ─────────────────────────────────────────────────────────────────────

pub fn bi_glm(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let a = &r2_types::na::omit_incomplete(a)[..];
    refuse_unused(a, "glm")?;
    let first = gv(a, 0);
    let family = gn(a, "family")
        .map(|v| match &v {
            RVal::List(items, _) => items.iter()
                .find(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("family"))
                .map(|(_, val)| val_to_str(val))
                .unwrap_or_else(|| "gaussian".into()),
            // R accepts the bare family function: glm(..., family = binomial)
            RVal::BuiltinFn(name) => name.to_string(),
            _ => val_to_str(&v),
        })
        .unwrap_or_else(|| "gaussian".into());

    if !is_formula(&first) {
        return Err(R2Err { msg: "glm() needs a formula (y ~ x)".into(), kind: ErrKind::Runtime });
    }

    let items: Vec<(Option<Arc<str>>, RVal)> = match &first { RVal::List(v, _) => v.clone(), _ => vec![] };
    let lhs_raw = items.iter().find(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("~lhs")).map(|(_, v)| v.clone()).unwrap_or(RVal::Null);
    let rhs_raw = items.iter().find(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("~rhs")).map(|(_, v)| v.clone()).unwrap_or(RVal::Null);
    let lhs = match &lhs_raw { RVal::List(items, _) if !items.is_empty() => items[0].1.clone(), other => other.clone() };
    // A binomial factor is "not the first level" (R's binomial()$initialize):
    // its codes 1, 2, ... would fit nonsense without a word.
    let y_raw = match (&lhs, family.as_str()) {
        (RVal::Factor(f), "binomial") => f.codes.iter().map(|c| c.map(|k| if k == 0 { 0.0 } else { 1.0 })).collect(),
        _ => lhs.as_reals()?,
    };

    // The shared model matrix (terms.rs): interactions, `- 1`, contrasts.
    let design = crate::terms::design(&rhs_raw)?;
    let intercept = design.intercept;
    let assign: Vec<Option<i32>> = intercept.then_some(Some(0)).into_iter().chain(design.assign.iter().map(|&t| Some(t as i32 + 1))).collect();
    let terms = design.terms.clone();
    let (predictor_cols, col_names) = design.into_columns();
    let (y, predictor_cols) = complete_cases(&y_raw, &predictor_cols)?;
    let refuse = |msg: &str| Err::<RVal, R2Err>(R2Err { msg: msg.into(), kind: ErrKind::Runtime });
    if family == "binomial" && y.iter().any(|&v| !(0.0..=1.0).contains(&v)) { return refuse("y values must be 0 <= y <= 1"); }
    if family == "poisson" && y.iter().any(|&v| v < 0.0) { return refuse("negative values not allowed for the 'Poisson' family"); }
    let n = y.len();
    let p = predictor_cols.len() + intercept as usize;
    let mut x_data = if intercept { vec![1.0f64; n] } else { Vec::with_capacity(n * p) };
    for col in &predictor_cols { x_data.extend(col); }
    let x_mat = Matrix::new(x_data, n, p);

    let (coeffs, iter_count, converged) = glm_coefficients(&x_mat, &y, &family)?;
    let fitted = glm_fitted(&x_mat, &coeffs, &family);
    let residuals: Vec<f64> = y.iter().zip(fitted.iter()).map(|(y, f)| y - f).collect();

    // Residual deviance — by family. Same formulas R uses.
    let deviance = family_deviance(&family, &y, &fitted, &residuals);

    // Null deviance — fit intercept-only model and compute its deviance.
    // For binomial/poisson the intercept is log-link of mean(y); for gaussian
    // it's mean(y) directly. We compute the null deviance analytically rather
    // than re-running IRLS, since the closed forms are well-known.
    // Without an intercept nothing is fitted: the linear predictor is 0.
    let ybar = if intercept { moments::mean(&y) } else { glm_mean(&family, 0.0) };
    let null_fitted: Vec<f64> = vec![ybar; n];
    let null_resid: Vec<f64> = y.iter().map(|yi| yi - ybar).collect();
    let null_deviance = family_deviance(&family, &y, &null_fitted, &null_resid);

    // Coefficient standard errors via the IRLS-converged (X'WX)^-1.
    // For gaussian we use the regular (X'X)^-1 × σ². For binomial/poisson
    // the weights at convergence are mu*(1-mu) and mu respectively.
    let weights = glm_weights(&fitted, &family);
    // (XᵀWX)⁻¹ via the QR of W^{1/2}X (glm.fit's Cdqrls), so the
    // conditioning is that of W^{1/2}X and not its square. Near-separated
    // logistic fits are where the difference shows.
    let xtwx_inv = weighted_xtx_inv(&x_mat, &weights, n, p);
    // Aliased columns (NaN on the diagonal) are NA, as R reports them, and
    // cost no degree of freedom: the model's df is the QR rank.
    let aliased: Vec<bool> = match &xtwx_inv { Ok(inv) => (0..p).map(|j| inv[j * p + j].is_nan()).collect(), Err(_) => vec![false; p] };
    let rank = p - aliased.iter().filter(|&&a| a).count();
    let na = |v: &[f64]| RVal::Numeric(v.iter().zip(&aliased).map(|(x, &a)| if a { None } else { Some(*x) }).collect::<Vec<_>>().into(), Attrs::default());
    let dispersion = if family == "gaussian" && n > rank {
        residuals.iter().map(|r| r * r).sum::<f64>() / (n - rank) as f64
    } else { 1.0 };
    let mut std_errors = vec![0.0; p];
    let mut z_values = vec![0.0; p];
    let mut p_values = vec![1.0; p];
    if let Ok(inv) = &xtwx_inv {
        for j in 0..p {
            let var_j = inv[j * p + j] * dispersion;
            std_errors[j] = if var_j > 0.0 { var_j.sqrt() } else { 0.0 };
            z_values[j] = if std_errors[j] > 1e-15 { coeffs[j] / std_errors[j] } else { 0.0 };
            // R's summary.glm: when the dispersion is ESTIMATED (gaussian
            // here) the statistic is t on the residual df, not z — at
            // n = 10 the normal tail understated the p-value by ~20
            // orders of magnitude (5.6e-6 in R, 3.9e-26 here).
            p_values[j] = if family == "gaussian" && n > rank {
                2.0 * crate::htest::t_cdf(-z_values[j].abs(), (n - rank) as f64)
            } else {
                2.0 * phi_upper(z_values[j].abs())
            };
        }
    }

    // AIC = -2·logL + 2k. logL uses the family-specific likelihood.
    let aic = match family.as_str() {
        "binomial" => deviance + 2.0 * rank as f64,
        // -2 logL = 2 Σ(μ - y ln μ) + 2 Σ ln y!
        //         = deviance - 2 Σ(y ln y - y) + 2 Σ ln y!   (0 ln 0 = 0)
        // The middle term was missing: 300.19 for a fit R puts at 46.50.
        "poisson"  => {
            let ylny: f64 = y.iter().map(|&yi| if yi > 0.0 { yi * smath::ln(yi) - yi } else { 0.0 }).sum();
            deviance - 2.0 * ylny + 2.0 * rank as f64 + 2.0 * log_factorial_sum(&y)
        }
        _          => {
            // Gaussian MLE: log L = -n/2 [log(2π·σ²) + 1], σ² = SS_res/n
            let sigma2 = residuals.iter().map(|r| r * r).sum::<f64>() / n as f64;
            n as f64 * (smath::ln(2.0 * std::f64::consts::PI * sigma2) + 1.0) + 2.0 * (rank as f64 + 1.0)
        }
    };

    let mut coef_attrs = Attrs::default();
    coef_attrs.names = Some(col_names.iter().map(|s| Arc::from(s.as_str())).collect());
    let coef_val = RVal::Numeric(
        coeffs.iter().zip(&aliased).map(|(c, &a)| if a { None } else { Some(*c) }).collect::<Vec<_>>().into(), coef_attrs);

    let mut fields = HashMap::new();
    keep_formula(&mut fields, &first);
    fields.insert(Arc::from("coefficients"), coef_val);
    fields.insert(Arc::from("residuals"), rnums(&residuals));
    fields.insert(Arc::from("fitted.values"), rnums(&fitted));
    fields.insert(Arc::from("deviance"), rnum(deviance));
    fields.insert(Arc::from("null.deviance"), rnum(null_deviance));
    fields.insert(Arc::from("aic"), rnum(aic));
    fields.insert(Arc::from("iter"), rint(iter_count as i32));
    fields.insert(Arc::from("dispersion"), rnum(dispersion));
    fields.insert(Arc::from("std.errors"), na(&std_errors));
    fields.insert(Arc::from("z.values"), na(&z_values));
    fields.insert(Arc::from("p.values"), na(&p_values));
    fields.insert(Arc::from("df.residual"), rint((n - rank) as i32));
    fields.insert(Arc::from("rank"), rint(rank as i32));
    fields.insert(Arc::from("converged"), RVal::Logical(vec![Some(converged)].into(), Attrs::default()));
    // glm.fit's warnings, in R's order; the engine moves them to its
    // warning list (r2-stats has no channel of its own).
    let eps10 = 10.0 * f64::EPSILON;
    let mut warns: Vec<Option<Arc<str>>> = Vec::new();
    if !converged { warns.push(Some(Arc::from("glm.fit: algorithm did not converge"))); }
    if family == "binomial" && fitted.iter().any(|&m| m > 1.0 - eps10 || m < eps10) {
        warns.push(Some(Arc::from("glm.fit: fitted probabilities numerically 0 or 1 occurred")));
    }
    if family == "poisson" && fitted.iter().any(|&m| m < eps10) {
        warns.push(Some(Arc::from("glm.fit: fitted rates numerically 0 occurred")));
    }
    if !warns.is_empty() { fields.insert(Arc::from(".warnings"), RVal::Character(warns.into(), Attrs::default())); }
    fields.insert(Arc::from("df.null"), rint((n - intercept as usize) as i32));
    // what anova() reads; the dot keeps it out of names(fit)
    fields.insert(Arc::from(".response"), rstr(&crate::terms::response_name(&items)));
    fields.insert(Arc::from(".x"), RVal::Matrix(x_mat));
    fields.insert(Arc::from(".y"), rnums(&y));
    fields.insert(Arc::from(".assign"), RVal::Integer(assign.into(), Attrs::default()));
    fields.insert(Arc::from(".terms"), RVal::Character(terms.iter().map(|t| Some(Arc::from(t.as_str()))).collect(), Attrs::default()));
    fields.insert(Arc::from("family"), rstr(&family));
    fields.insert(Arc::from("df"), rint((n - rank) as i32));
    if let Some(call_str) = gn(a, "_call") { fields.insert(Arc::from("call"), call_str); }
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("glm"), fields }))
}

/// The coefficients (0 for an aliased column), the iterations used and
/// whether they converged.
pub(crate) fn glm_coefficients(x: &Matrix, y: &[f64], family: &str) -> Result<(Vec<f64>, usize, bool), R2Err> {
    let (n, p) = (x.nrow, x.ncol);
    match family {
        "gaussian" => Ok((solve_wls(x, &vec![1.0; n], y, n, p)?, 1, true)),
        "binomial" => irls_binomial(x, y, n, p),
        "poisson" => irls_poisson(x, y, n, p),
        _ => Err(R2Err {
            msg: format!("glm family '{family}' not supported (use gaussian, binomial, poisson)"),
            kind: ErrKind::Runtime,
        }),
    }
}

/// The mean at linear predictor `eta`, by the inverse link the iteration used.
pub(crate) fn glm_mean(family: &str, eta: f64) -> f64 {
    match family { "binomial" => glm_linkinv(true, eta), "poisson" => glm_linkinv(false, eta), _ => eta }
}

pub(crate) fn glm_fitted(x: &Matrix, beta: &[f64], family: &str) -> Vec<f64> {
    (0..x.nrow).map(|i| glm_mean(family, (0..x.ncol).map(|j| x.get(i, j) * beta[j]).sum())).collect()
}

/// The working weights at the fit: mu(1 - mu), mu, or 1.
pub(crate) fn glm_weights(fitted: &[f64], family: &str) -> Vec<f64> {
    match family {
        "binomial" => fitted.iter().map(|p| p * (1.0 - p)).collect(),
        "poisson" => fitted.to_vec(),
        _ => vec![1.0; fitted.len()],
    }
}

/// The deviance of a fit and the rank of its design.
pub(crate) fn glm_deviance(x: &Matrix, y: &[f64], beta: &[f64], family: &str) -> (f64, usize) {
    let (n, p) = (x.nrow, x.ncol);
    let fitted = glm_fitted(x, beta, family);
    let resid: Vec<f64> = y.iter().zip(&fitted).map(|(y, f)| y - f).collect();
    let rank = r2_linalg::linpack::dqrls_weighted(&x.data, n, p, &vec![0.0; n], &glm_weights(&fitted, family), GLM_TOL).rank;
    (family_deviance(family, y, &fitted, &resid), rank)
}

/// Family-specific deviance: D = -2·logL relative to the saturated model.
/// Used for both residual deviance (with `fitted` = model fits) and null
/// deviance (with `fitted` = mean(y) constant).
pub(crate) fn family_deviance(family: &str, y: &[f64], fitted: &[f64], resid: &[f64]) -> f64 {
    match family {
        // R's binomial()$dev.resids: 2 [y log(y/mu) + (1-y) log((1-y)/(1-mu))],
        // y log y = 0 at y = 0, and no clamp on mu (one cost 4x at separation).
        "binomial" => 2.0 * y.iter().zip(fitted.iter()).map(|(&yi, &m)| {
            let ylogy = |a: f64, b: f64| if a != 0.0 { a * smath::ln(a / b) } else { 0.0 };
            ylogy(yi, m) + ylogy(1.0 - yi, 1.0 - m)
        }).sum::<f64>(),
        "poisson" => 2.0 * y.iter().zip(fitted.iter()).map(|(yi, mi)| {
            if *yi > 0.0 { yi * smath::ln(yi / mi) - (yi - mi) } else { *mi }
        }).sum::<f64>(),
        _ => resid.iter().map(|r| r * r).sum(),
    }
}

/// Σ log(y_i!) for the Poisson AIC normalization.
pub(crate) fn log_factorial_sum(y: &[f64]) -> f64 {
    y.iter().map(|yi| {
        let n = yi.round() as i64;
        if n <= 1 { 0.0 }
        else if n <= 50 {
            // Exact for small integers.
            (2..=n).map(|k| smath::ln(k as f64)).sum()
        } else {
            // lgamma(n + 1), as R's dpois uses. (This was the three-term
            // Stirling formula, short by ~1/(12n) per count: 1.6e-3 at
            // n = 51, a visible shift in the AIC of any count model.)
            crate::htest::ln_gamma(n as f64 + 1.0)
        }
    }).sum()
}

/// IRLS for logistic regression. Returns `(beta, n_iterations)` so
/// `summary(glm)` can report "Fisher Scoring iterations" like R does.
pub(crate) fn irls_binomial(x_mat: &Matrix, y: &[f64], n: usize, p: usize) -> Result<(Vec<f64>, usize, bool), R2Err> {
    irls_r(x_mat, y, n, p, true)
}

pub(crate) fn irls_poisson(x_mat: &Matrix, y: &[f64], n: usize, p: usize) -> Result<(Vec<f64>, usize, bool), R2Err> {
    irls_r(x_mat, y, n, p, false)
}

/// R's `C_logit_linkinv` (family.c): exp(eta) is replaced by DBL_EPSILON
/// below -30 and 1/DBL_EPSILON above 30, then x/(1+x). Nothing else clamps.
pub(crate) fn logit_linkinv(eta: f64) -> f64 {
    let t = if eta < -30.0 { f64::EPSILON } else if eta > 30.0 { 1.0 / f64::EPSILON } else { smath::exp(eta) };
    t / (1.0 + t)
}

/// R's `C_logit_mu_eta`: DBL_EPSILON outside [-30, 30].
pub(crate) fn logit_mu_eta(eta: f64) -> f64 {
    if !(-30.0..=30.0).contains(&eta) { return f64::EPSILON; }
    let opexp = 1.0 + smath::exp(eta);
    smath::exp(eta) / (opexp * opexp)
}

/// The inverse link: logit for binomial, log for poisson (pmax(exp, eps)).
pub fn glm_linkinv(binomial: bool, eta: f64) -> f64 {
    if binomial { logit_linkinv(eta) } else { smath::exp(eta).max(f64::EPSILON) }
}

/// R's glm.fit for the canonical binomial (logit) and Poisson (log) links:
/// start at R's `initialize` (mu = (y + 1/2)/2 for binomial, y + 0.1 for
/// Poisson), iterate the working response z = eta + (y - mu)/mu' with
/// weights mu'^2/V(mu), and stop as R does, when
/// |dev - dev_old| / (|dev| + 0.1) < 1e-8 (at most 25 iterations), so the
/// estimates are R's to its own stopping point.
pub(crate) fn irls_r(x_mat: &Matrix, y: &[f64], n: usize, p: usize, binomial: bool) -> Result<(Vec<f64>, usize, bool), R2Err> {
    let linkinv = |e: f64| glm_linkinv(binomial, e);
    let mu_eta = |e: f64| if binomial { logit_mu_eta(e) } else { smath::exp(e).max(f64::EPSILON) };
    let variance = |m: f64| if binomial { m * (1.0 - m) } else { m };
    let ylogy = |a: f64, b: f64| if a > 0.0 { a * smath::ln(a / b) } else { 0.0 };
    let dev = |mu: &[f64]| -> f64 { y.iter().zip(mu).map(|(&yi, &m)| if binomial {
        2.0 * (ylogy(yi, m) + ylogy(1.0 - yi, 1.0 - m))
    } else { 2.0 * (ylogy(yi, m) - (yi - m)) }).sum() };
    let mut mu: Vec<f64> = y.iter().map(|&yi| if binomial { (yi + 0.5) / 2.0 } else { yi + 0.1 }).collect();
    let mut eta: Vec<f64> = mu.iter().map(|&m| if binomial { smath::ln(m / (1.0 - m)) } else { smath::ln(m) }).collect();
    let mut dev_old = dev(&mu);
    let mut beta = vec![0.0; p];
    let mut iter_used = 0;
    let mut converged = false;
    for it in 1..=25 {
        iter_used = it;
        let d: Vec<f64> = eta.iter().map(|&e| mu_eta(e)).collect();
        let z: Vec<f64> = (0..n).map(|i| eta[i] + (y[i] - mu[i]) / d[i]).collect();
        let w: Vec<f64> = (0..n).map(|i| d[i] * d[i] / variance(mu[i])).collect();
        beta = solve_wls(x_mat, &w, &z, n, p)?;
        for (i, e) in eta.iter_mut().enumerate() { *e = (0..p).map(|j| x_mat.get(i, j) * beta[j]).sum(); }
        for i in 0..n { mu[i] = linkinv(eta[i]); }
        let dv = dev(&mu);
        if (dv - dev_old).abs() / (dv.abs() + 0.1) < 1e-8 { converged = true; break; }
        dev_old = dv;
    }
    Ok((beta, iter_used, converged))
}

/// glm.fit's tolerance for its QR: `min(1e-7, control$epsilon / 1000)`, with
/// glm.control's `epsilon = 1e-8` (the convergence one, not machine epsilon).
pub(crate) const GLM_TOL: f64 = 1e-11;

/// One IRLS step, min ‖W^{1/2}(z − Xβ)‖₂, through the shared QR block (R's
/// Cdqrls). An aliased column's coefficient is 0 here, so it adds nothing
/// to the linear predictor — as glm.fit's `fit$coefficients[!good] <- 0`.
pub(crate) fn solve_wls(x_mat: &Matrix, w: &[f64], z: &[f64], n: usize, p: usize) -> Result<Vec<f64>, R2Err> {
    let fit = r2_linalg::linpack::dqrls_weighted(&x_mat.data, n, p, z, w, GLM_TOL);
    if fit.rank == 0 {
        return Err(R2Err { msg: "glm IRLS failed: the design has rank 0".into(), kind: ErrKind::Runtime });
    }
    Ok(fit.coef.iter().map(|&b| if b.is_nan() { 0.0 } else { b }).collect())
}

/// `(XᵀWX)⁻¹` from the R factor of `W^{1/2}X = QR` (R's chol2inv), back in
/// the original column order; an aliased column's row and column are NaN.
pub(crate) fn weighted_xtx_inv(x_mat: &Matrix, w: &[f64], n: usize, p: usize) -> Result<Vec<f64>, r2_linalg::LinalgError> {
    let fit = r2_linalg::linpack::dqrls_weighted(&x_mat.data, n, p, &vec![0.0; n], w, GLM_TOL);
    let k = fit.rank;
    let inv = r2_linalg::chol2inv(k, &fit.r_factor())?;
    let kept = fit.kept();
    let mut out = vec![r2_types::na::NA_CELL; p * p];
    for (a, &i) in kept.iter().enumerate() {
        for (b, &j) in kept.iter().enumerate() { out[j * p + i] = inv[b * k + a]; }
    }
    Ok(out)
}
