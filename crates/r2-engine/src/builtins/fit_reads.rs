//! What a fitted model answers: `predict`, `residuals`, `fitted`, `coef`,
//! `deviance`, `logLik`, `AIC`, `BIC` and `nobs`.

use std::sync::Arc;

use r2_kernel::smath;
use r2_types::*;

use crate::{err, gn, gv, Engine};

// ═══════════════════════════════════════════════════════════════════════
// predict() and residuals() for lm objects
// ═══════════════════════════════════════════════════════════════════════

pub(crate) fn bi_predict(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let model = gv(a, 0);
    let newdata = gn(a, "newdata").or_else(|| a.iter().skip(1).find(|x| x.name.is_none()).map(|x| x.value.clone()));

    match &model {
        RVal::TypeInstance(inst) => {
            if let Some(r) = r2_ml::model::predict(inst, a) { return r; }
            match inst.type_name.as_ref() {
                "lm" | "glm" => {
                    super::predict::predict_linear(e, a, inst, newdata.as_ref(), env)
                }
                "kmeans" | "naive.bayes" => {
                    if newdata.as_ref().is_some_and(|v| !matches!(v, RVal::Null)) { return err!(Runtime, "predict(): 'newdata' is not supported yet for {}", inst.type_name); }
                    inst.fields.get("predictions").or(inst.fields.get("cluster")).cloned()
                        .ok_or(R2Err{msg:"no predictions".into(),kind:ErrKind::Runtime})
                }
                _ => err!(Runtime, "predict() does not support {} objects", inst.type_name),
            }
        }
        _ => err!(Runtime, "predict() needs a model object (lm, glm, rpart, rf, kmeans)"),
    }
}

pub(crate) fn bi_residuals(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    match &gv(a,0) {
        RVal::TypeInstance(inst) if inst.type_name.as_ref() == "lm" => {
            inst.fields.get("residuals").cloned().ok_or(R2Err{msg:"no residuals".into(),kind:ErrKind::Runtime})
        }
        _ => err!(Runtime, "residuals() needs an lm object"),
    }
}

pub(crate) fn bi_fitted(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    match &gv(a,0) {
        RVal::TypeInstance(inst) if inst.type_name.as_ref() == "lm" => {
            inst.fields.get("fitted.values").cloned().ok_or(R2Err{msg:"no fitted values".into(),kind:ErrKind::Runtime})
        }
        _ => err!(Runtime, "fitted() needs an lm object"),
    }
}

pub(crate) fn bi_coef(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    match &gv(a,0) {
        RVal::TypeInstance(inst) if inst.type_name.as_ref() == "lm" || inst.type_name.as_ref() == "glm" => {
            inst.fields.get("coefficients").cloned().ok_or(R2Err{msg:"no coefficients".into(),kind:ErrKind::Runtime})
        }
        RVal::TypeInstance(inst) if inst.type_name.as_ref() == "aov" => {
            // R's coef.aov leaves out what the fit could not estimate
            let Some(RVal::Numeric(b, at)) = super::contrasts::as_lm(inst)?.fields.remove("coefficients") else { return err!(Runtime, "no coefficients") };
            let kept: Vec<usize> = (0..b.len()).filter(|&i| b[i].is_some()).collect();
            Ok(take(&RVal::Numeric(b, at), &kept))
        }
        _ => err!(Runtime, "coef() needs an lm, glm or aov object"),
    }
}

pub(crate) fn bi_deviance(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    match &gv(a,0) {
        RVal::TypeInstance(inst) if matches!(inst.type_name.as_ref(), "lm" | "glm") => {
            inst.fields.get("deviance").cloned()
                .ok_or(R2Err{msg:"no deviance".into(),kind:ErrKind::Runtime})
        }
        _ => err!(Runtime, "deviance() needs an lm or glm object"),
    }
}

/// R's `logLik` of an lm or glm: (value, df, nobs).
/// lm: 0.5 (-N (log 2pi + 1 - log N + log RSS)), df = rank + 1 (sigma).
/// glm: p - aic/2 with p = rank, + 1 for gaussian (the dispersion).
fn loglik_parts(v: &RVal) -> Result<(f64, f64, f64), R2Err> {
    let RVal::TypeInstance(inst) = v else { return err!(Runtime, "logLik() needs an lm or glm object") };
    let num = |k: &str| inst.fields.get(k).and_then(|x| x.scalar_f64().ok().flatten());
    let res: Vec<f64> = match inst.fields.get("residuals") {
        Some(r) => r.as_reals()?.into_iter().flatten().collect(),
        None => return err!(Runtime, "logLik(): the fit carries no residuals"),
    };
    let n = res.len() as f64;
    let rank = num("rank").ok_or(R2Err { msg: "logLik(): the fit carries no rank".into(), kind: ErrKind::Runtime })?;
    match inst.type_name.as_ref() {
        "lm" => {
            let rss: f64 = res.iter().map(|r| r * r).sum();
            Ok((0.5 * (-n * (smath::ln(2.0 * std::f64::consts::PI) + 1.0 - smath::ln(n) + smath::ln(rss))), rank + 1.0, n))
        }
        "glm" => {
            let aic = num("aic").ok_or(R2Err { msg: "logLik(): the fit carries no aic".into(), kind: ErrKind::Runtime })?;
            let gaussian = matches!(inst.fields.get("family"), Some(RVal::Character(f, _)) if f.first().and_then(|s| s.as_deref()) == Some("gaussian"));
            let p = rank + gaussian as i32 as f64;
            Ok((p - aic / 2.0, p, n))
        }
        _ => err!(Runtime, "logLik() needs an lm or glm object"),
    }
}

pub(crate) fn bi_loglik(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let (ll, df, n) = loglik_parts(&gv(a, 0))?;
    let mut attrs = Attrs { class: Some(Arc::from("logLik")), ..Default::default() };
    attrs.custom.insert(Arc::from("df"), rnum(df));
    attrs.custom.insert(Arc::from("nobs"), rnum(n));
    Ok(RVal::Numeric(vec![Some(ll)].into(), attrs))
}

/// `AIC(fit, k = 2)`: -2 logLik + k df.
pub(crate) fn bi_aic(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let (ll, df, _) = loglik_parts(&gv(a, 0))?;
    let k = gn(a, "k").and_then(|v| v.scalar_f64().ok().flatten()).unwrap_or(2.0);
    Ok(rnum(-2.0 * ll + k * df))
}

/// `BIC(fit)`: -2 logLik + log(nobs) df.
pub(crate) fn bi_bic(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let (ll, df, n) = loglik_parts(&gv(a, 0))?;
    Ok(rnum(-2.0 * ll + smath::ln(n) * df))
}

/// `nobs(fit)`: the number of observations used.
pub(crate) fn bi_nobs(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let (_, _, n) = loglik_parts(&gv(a, 0))?;
    Ok(RVal::Integer(vec![Some(n as i32)].into(), Default::default()))
}

