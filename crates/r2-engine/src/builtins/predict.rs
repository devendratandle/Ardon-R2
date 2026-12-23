//! `predict()` for a linear or generalized linear model: the model's own
//! formula evaluated on `newdata`, its factors coded with the levels of the
//! data it was fitted to, times the coefficients. A row with a missing
//! value is predicted as NA.

use std::sync::Arc;
use r2_types::*;
use crate::{gn, val_to_str, Engine};
use crate::err;
use crate::formula::{split_error_term, split_random_effects};
use crate::formula_call::formula_expr;
use r2_stats::models::glm_linkinv;

/// `newdata = NULL` predicts the rows of the fit.
pub(crate) fn predict_linear(e: &mut Engine, a: &[EvalArg], inst: &TypeInstance, newdata: Option<&RVal>, env: &EnvRef) -> Result<RVal, R2Err> {
    for name in ["se.fit", "interval"] {
        if gn(a, name).is_some_and(|v| !matches!(v, RVal::Null) && !matches!(&v, RVal::Logical(l, _) if l.first() == Some(&Some(false)))
            && !matches!(&v, RVal::Character(..) if val_to_str(&v) == "none")) {
            return err!(Runtime, "predict(): '{}' is not supported yet", name);
        }
    }
    let family = inst.fields.get("family").map(val_to_str).filter(|_| inst.type_name.as_ref() == "glm").unwrap_or_else(|| "gaussian".into());
    // R: the scale of the linear predictor unless the response is asked for
    let response = match gn(a, "type").map(|v| val_to_str(&v)) {
        None => false,
        Some(t) if t == "response" => true,
        Some(t) if t == "link" => false,
        Some(t) => return err!(Runtime, "predict(): type \"{}\" is not supported (use \"link\" or \"response\")", t),
    };
    let coef = e.as_reals(inst.fields.get("coefficients").unwrap_or(&RVal::Null))?;
    let (eta, names) = match newdata {
        None | Some(RVal::Null) => {
            let Some(fitted) = inst.fields.get("fitted.values") else { return err!(Runtime, "no fitted values") };
            if family == "gaussian" || response { return Ok(fitted.clone()); }
            let link = |m: f64| if family == "binomial" { r2_kernel::smath::ln(m / (1.0 - m)) } else { r2_kernel::smath::ln(m) };
            return Ok(RVal::Numeric(fitted.as_reals()?.into_iter().map(|m| m.map(link)).collect::<Vec<_>>().into(), Attrs::default()));
        }
        // a plain matrix gives the columns in the order of the coefficients
        Some(RVal::Matrix(x)) => {
            if x.ncol + 1 != coef.len() { return err!(Runtime, "predict(): newdata has {} columns, the model has {} predictors", x.ncol, coef.len().saturating_sub(1)); }
            let cols: Vec<Vec<f64>> = (0..x.ncol).map(|j| x.data[j * x.nrow..(j + 1) * x.nrow].to_vec()).collect();
            (times(&cols, true, &coef, x.nrow), None)
        }
        Some(RVal::DataFrame(df)) => {
            let (cols, intercept) = design_of(e, inst, df, env)?;
            if cols.len() + intercept as usize != coef.len() { return err!(Runtime, "predict(): newdata does not give the model's columns"); }
            let names = df.row_names.clone().unwrap_or_else(|| (1..=df.nrow()).map(|i| Arc::from(i.to_string())).collect());
            (times(&cols, intercept, &coef, df.nrow()), Some(names))
        }
        Some(other) => return err!(Type, "predict(): 'newdata' must be a data frame, not {}", other.type_name()),
    };
    let out = eta.into_iter().map(|v| {
        let v = na::from_cell(v)?;
        Some(if response && family != "gaussian" { glm_linkinv(family == "binomial", v) } else { v })
    });
    Ok(RVal::Numeric(out.collect::<Vec<Real>>().into(), Attrs { names, ..Default::default() }))
}

/// Columns times coefficients. An aliased coefficient (NA) takes no part.
fn times(cols: &[Vec<f64>], intercept: bool, coef: &[Real], n: usize) -> Vec<f64> {
    let first = if intercept { coef[0].unwrap_or(0.0) } else { 0.0 };
    let mut out = vec![first; n];
    for (col, b) in cols.iter().zip(&coef[intercept as usize..]) {
        let Some(b) = b else { continue };
        for (o, x) in out.iter_mut().zip(col) { *o += b * x; }
    }
    out
}

/// The model matrix of the fit's formula on new data.
fn design_of(e: &mut Engine, inst: &TypeInstance, df: &DataFrame, env: &EnvRef) -> Result<(Vec<Vec<f64>>, bool), R2Err> {
    let formula = inst.fields.get(".formula").and_then(formula_expr);
    let Some(Expr::Binary { rhs, .. }) = formula.as_deref() else {
        return err!(Runtime, "predict(): the model was not fitted from a formula; give 'newdata' as a matrix");
    };
    let fixed = split_random_effects(&split_error_term(rhs).0).0;
    let terms = e.resolve_fixed_terms(&fixed, df, env)?;
    let levels = inst.fields.get(".xlevels").cloned().unwrap_or(RVal::Null);
    let (cols, _, intercept) = r2_stats::terms::model_columns(&recode(terms, &levels)?)?;
    if let Some(c) = cols.iter().find(|c| c.len() != df.nrow()) {
        return err!(Runtime, "'newdata' had {} rows but variables found have {} rows", df.nrow(), c.len());
    }
    Ok((cols, intercept))
}

/// Give every factor or text column the levels it had in the fit.
fn recode(v: RVal, levels: &RVal) -> Result<RVal, R2Err> {
    let RVal::List(items, at) = v else { return Ok(v) };
    let known = |name: &str| match levels {
        RVal::List(l, _) => l.iter().find(|(n, _)| n.as_deref() == Some(name)).and_then(|(_, v)| match v {
            RVal::Character(c, _) => Some(c.iter().flatten().cloned().collect::<Vec<_>>()),
            _ => None,
        }),
        _ => None,
    };
    let mut out = Vec::with_capacity(items.len());
    for (name, col) in items {
        let col = match (&col, name.as_deref().and_then(known).or_else(|| known(""))) {
            (RVal::List(..), _) => recode(col, levels)?,
            (_, Some(fit)) => {
                let Some(f) = Factor::from_values(&col) else { return err!(Type, "variable '{}' is not a factor", name.unwrap_or_default()) };
                let mut codes = Vec::with_capacity(f.levels.len());
                let used = f.drop_unused();
                for l in &used.levels {
                    match fit.iter().position(|k| k == l) {
                        Some(k) => codes.push(k as u32),
                        None => return err!(Runtime, "factor {} has new level {}", name.unwrap_or_default(), l),
                    }
                }
                RVal::Factor(Factor { codes: used.codes.iter().map(|c| c.map(|c| codes[c as usize])).collect(), levels: fit.into(), ordered: false })
            }
            _ => col,
        };
        out.push((name, col));
    }
    Ok(RVal::List(out, at))
}
