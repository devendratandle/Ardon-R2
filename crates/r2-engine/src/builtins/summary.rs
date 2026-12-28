//! `summary(x)` returns a value, as R's does, and prints only when that
//! value is printed or auto-printed — `s <- summary(fit)` is silent and
//! `summary(fit)$coefficients` shows just the table.
//!
//! A numeric vector gives R's six-number `summaryDefault` (plus `NAs`);
//! a fitted `lm`/`glm` gives `summary.lm`/`summary.glm` carrying the fit's
//! fields and R's four-column `coefficients` matrix; a data frame gives a
//! `table`. The report text is still produced by `describe::summary_report`
//! — it is captured and kept on the result as `.report`, the way the
//! hypothesis tests keep theirs.

use std::collections::HashMap;
use std::sync::Arc;
use r2_types::*;
use crate::{gv, Engine};
use super::describe::summary_report;

pub(crate) fn bi_summary(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = gv(a, 0);
    if let RVal::Numeric(..) | RVal::Integer(..) = &x {
        return Ok(summary_default(&x.as_reals()?));
    }
    if let (RVal::TypeInstance(fit), Some(split)) = (&x, a.iter().find(|x| x.name.as_deref() == Some("split")).map(|x| &x.value)) {
        return split_summary(fit, split, a);
    }
    let (r, report) = r2_types::out::capture(|| summary_report(e, a, env));
    let r = r?;
    let (type_name, mut fields): (Arc<str>, HashMap<Arc<str>, RVal>) = match &x {
        RVal::TypeInstance(inst) => {
            let mut fields = inst.fields.clone();
            if let Some(m) = coef_table(inst) { fields.insert(Arc::from("coefficients"), m); }
            if inst.type_name.as_ref() == "manova" {
                let test = a.iter().find(|x| x.name.as_deref() == Some("test")).map(|x| x.value.clone())
                    .or_else(|| a.iter().filter(|x| x.name.is_none()).nth(1).map(|x| x.value.clone()));
                let test = match test { Some(RVal::Character(v, _)) => v.first().cloned().flatten()
                    .map(|s| s.to_string()).unwrap_or_else(|| "Pillai".into()), _ => "Pillai".into() };
                fields.insert(Arc::from("stats"), manova_stats(inst, &test)?);
            }
            (Arc::from(format!("summary.{}", inst.type_name).as_str()), fields)
        }
        RVal::DataFrame(_) => (Arc::from("table"), HashMap::new()),
        _ if report.is_empty() => return Ok(r),
        _ => (Arc::from("summary"), HashMap::new()),
    };
    fields.insert(Arc::from(".report"), RVal::Character(vec![Some(Arc::from(report.as_str()))].into(), Attrs::default()));
    Ok(RVal::TypeInstance(TypeInstance { type_name, fields }))
}

/// `summary(aov, split, expand.split = TRUE)`: the table with terms divided
/// among their contrasts.
fn split_summary(fit: &TypeInstance, split: &RVal, a: &[EvalArg]) -> Result<RVal, R2Err> {
    let formula = fit.fields.get(".formula").filter(|_| fit.type_name.as_ref() == "aov");
    let Some(formula) = formula else { return Err(R2Err { msg: "summary: 'split' is for a fit by aov() without an Error() term".into(), kind: ErrKind::Runtime }) };
    let expand = a.iter().find(|x| x.name.as_deref() == Some("expand.split")).and_then(|x| x.value.as_logicals().ok()).is_none_or(|v| v.first() != Some(&Some(false)));
    let table = r2_stats::aov_split::split_table(formula, split, expand)?;
    let (_, report) = r2_types::out::capture(|| r2_stats::terms::print_table(&table, 4));
    let mut fields = fit.fields.clone();
    fields.extend(table);
    fields.insert(Arc::from(".report"), RVal::Character(vec![Some(Arc::from(report.as_str()))].into(), Attrs::default()));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("summary.aov"), fields }))
}

/// R's `summary.manova(fit, test)$stats`: the term's row (Df, the
/// statistic, approx F, num Df, den Df, Pr(>F)) and the Residuals row (Df,
/// then NA), named as R names them.
fn manova_stats(inst: &TypeInstance, test: &str) -> Result<RVal, R2Err> {
    let (stat, key) = match test {
        "Pillai" => ("pillai.trace", "pillai"),
        "Wilks" => ("wilks.lambda", "wilks"),
        "Hotelling-Lawley" | "Hotelling" => ("hotelling.lawley", "hotelling.lawley"),
        "Roy" => ("roy.largest", "roy"),
        other => return Err(R2Err { msg: format!("summary.manova: test must be Pillai, Wilks, Hotelling-Lawley or Roy, not '{other}'"), kind: ErrKind::Runtime }),
    };
    let f = |k: &str| inst.fields.get(k).and_then(|v| v.scalar_f64().ok().flatten()).unwrap_or(r2_types::na::NA_CELL);
    let (n, k) = (f("n"), f("k.groups"));
    let na = r2_types::na::NA_CELL;
    // column-major 2 x 6
    let data = vec![k - 1.0, n - k, f(stat), na, f(&format!("f.{key}")), na,
                    f(&format!("df1.{key}")), na, f(&format!("df2.{key}")), na, f(&format!("p.{key}")), na];
    let term = match inst.fields.get("term") { Some(RVal::Character(v, _)) => v.first().cloned().flatten(), _ => None }
        .unwrap_or_else(|| Arc::from("group"));
    let label = if test == "Hotelling" { "Hotelling-Lawley" } else { test };
    let mut m = Matrix::new(data, 2, 6);
    m.col_names = Some(["Df", label, "approx F", "num Df", "den Df", "Pr(>F)"].iter().map(|s| Arc::from(*s)).collect());
    m.row_names = Some(vec![term, Arc::from("Residuals")]);
    Ok(RVal::Matrix(m))
}

/// R's `summary.default` of numbers: Min., 1st Qu., Median, Mean, 3rd Qu.,
/// Max. (quantile type 7), then the NA count if there are any. Printed
/// with 4 significant digits (see `summaryDefault` in r2-types' Display).
fn summary_default(v: &[Real]) -> RVal {
    let mut x: Vec<f64> = v.iter().flatten().copied().filter(|x| !x.is_nan()).collect();
    let nas = v.len() - x.len();
    x.sort_by(|p, q| p.total_cmp(q));
    let quantile = |p: f64| -> Real {
        if x.is_empty() { return None; }
        let h = (x.len() - 1) as f64 * p;
        let (lo, hi) = (h.floor() as usize, h.ceil() as usize);
        Some(x[lo] + (h - lo as f64) * (x[hi] - x[lo]))
    };
    let mean = Some(r2_arrow::rsum::mean(&x)); // NaN for nothing
    let mut vals = vec![quantile(0.0), quantile(0.25), quantile(0.5), mean, quantile(0.75), quantile(1.0)];
    let mut names = vec!["Min.", "1st Qu.", "Median", "Mean", "3rd Qu.", "Max."];
    // R >= 4.6 labels missing values "NAs" (R 4.5: "NA's", PR#16348)
    if nas > 0 { vals.push(Some(nas as f64)); names.push("NAs"); }
    RVal::Numeric(vals.into(), Attrs {
        names: Some(names.into_iter().map(Arc::from).collect()),
        class: Some(Arc::from("summaryDefault")),
        ..Default::default()
    })
}

/// R's `coef(summary(fit))`: Estimate, Std. Error, t (or z) value and its
/// p-value per coefficient, rows named by the coefficients.
fn coef_table(inst: &TypeInstance) -> Option<RVal> {
    let glm = inst.type_name.as_ref() == "glm";
    let col = |k: &str| inst.fields.get(k).and_then(|v| v.as_reals().ok());
    let cols = [col("coefficients")?, col("std.errors")?, col(if glm { "z.values" } else { "t.values" })?, col("p.values")?];
    let n = cols[0].len();
    if n == 0 || cols.iter().any(|c| c.len() != n) { return None; }
    let data: Vec<f64> = cols.iter().flat_map(|c| c.iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL))).collect();
    let mut m = Matrix::new(data, n, 4);
    m.row_names = match inst.fields.get("coefficients") {
        Some(RVal::Numeric(_, at)) => at.names.clone(),
        _ => None,
    };
    let (stat, p) = if glm { ("z value", "Pr(>|z|)") } else { ("t value", "Pr(>|t|)") };
    m.col_names = Some(["Estimate", "Std. Error", stat, p].into_iter().map(Arc::from).collect());
    Some(RVal::Matrix(m))
}
