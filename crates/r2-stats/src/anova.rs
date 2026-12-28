//! `anova()`: the sequential table of one `lm` or `glm`, and the comparison
//! of two or more nested fits, as R's `anova.lm`, `anova.lmlist`,
//! `anova.glm` and `anova.glmlist` compute them.

use std::collections::HashMap;
use std::sync::Arc;

use crate::htest::{chi_sq_sf, f_sf};
use crate::models::{glm_coefficients, glm_deviance};
use crate::terms::{print_columns, print_table};
use r2_types::{deparse, ErrKind, EvalArg, Matrix, R2Err, RVal, TypeInstance};

type Column = (&'static str, Vec<Option<f64>>);

fn fail(m: &str) -> R2Err { R2Err { msg: format!("anova(): {m}"), kind: ErrKind::Runtime } }

fn number(m: &TypeInstance, k: &str) -> Result<f64, R2Err> {
    m.fields.get(k).and_then(|v| v.scalar_f64().ok().flatten()).ok_or_else(|| fail(&format!("the model has no '{k}'")))
}

fn text(m: &TypeInstance, k: &str) -> Option<String> {
    match m.fields.get(k) { Some(RVal::Character(v, _)) => v.first().cloned().flatten().map(|s| s.to_string()), _ => None }
}

fn is_glm(m: &TypeInstance) -> bool { m.type_name.as_ref() == "glm" }

pub fn bi_anova(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let models: Vec<&TypeInstance> = a.iter().filter(|x| x.name.as_deref() != Some("test")).filter_map(|x| match &x.value {
        RVal::TypeInstance(m) if matches!(m.type_name.as_ref(), "lm" | "glm") => Some(m),
        _ => None,
    }).collect();
    let test = a.iter().find(|x| x.name.as_deref() == Some("test")).map(|x| &x.value);
    match models.as_slice() {
        [] => crate::models::bi_aov(a),
        [m] if is_glm(m) => glm_terms(m, test),
        [m] => lm_terms(m),
        many => compare(many, test),
    }
}

/// R's anova.lm: one sequential row per term, then Residuals.
fn lm_terms(m: &TypeInstance) -> Result<RVal, R2Err> {
    let Some(RVal::List(items, _)) = m.fields.get(".anova") else {
        // lm(y, x) has no formula frame: the table from its stored design
        return crate::anova_lm::sequential(m).ok_or_else(|| fail("the model does not carry its design"));
    };
    let t: Vec<(Arc<str>, RVal)> = items.iter().filter_map(|(k, v)| k.clone().map(|k| (k, v.clone()))).collect();
    soutln!("Analysis of Variance Table\n");
    if let Some(r) = text(m, ".response") { soutln!("Response: {r}"); }
    print_table(&t, 5);
    let mut fields: HashMap<Arc<str>, RVal> = t.into_iter().collect();
    // rownames(a) and dimnames(a) read `.rownames`
    if let Some(rn) = fields.get("row.names").cloned() { fields.insert(Arc::from(".rownames"), rn); }
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("anova"), fields }))
}

#[derive(Clone, Copy, PartialEq)]
enum Test { F, Chisq, None }

/// `test =`, or R's default: F when the dispersion is estimated, else
/// chi-squared.
fn which_test(given: Option<&RVal>, estimated: bool) -> Result<Test, R2Err> {
    let default = if estimated { Test::F } else { Test::Chisq };
    match given {
        None | Some(RVal::Null) => Ok(default),
        Some(RVal::Logical(v, _)) if v.first() == Some(&Some(false)) => Ok(Test::None),
        Some(RVal::Character(v, _)) => match v.first().and_then(|s| s.as_deref()) {
            Some("F") => Ok(Test::F),
            Some("Chisq" | "LRT") => Ok(Test::Chisq),
            Some(other) => Err(fail(&format!("test = \"{other}\" is not supported; use \"F\" or \"Chisq\""))),
            None => Ok(default),
        },
        _ => Err(fail("test must be \"F\" or \"Chisq\"")),
    }
}

/// R's stat.anova: the statistic and p-value of each drop in deviance.
/// `scale` is the dispersion, on `scale_df` degrees of freedom (infinite
/// when it is known). A row that changes no df, or whose deviance went up,
/// has no test.
fn tests(kind: Test, df: &[Option<f64>], drop: &[Option<f64>], scale: f64, scale_df: f64, f_name: &'static str) -> Vec<Column> {
    let rows = df.iter().zip(drop).map(|(d, s)| Some(((*d)?, (*s)?)).filter(|(d, _)| *d != 0.0));
    match kind {
        Test::None => Vec::new(),
        Test::F => {
            let f: Vec<Option<f64>> = rows.map(|r| r.map(|(d, s)| s / d / scale).filter(|f| !(*f < 0.0))).collect();
            let p = f.iter().zip(df).map(|(f, d)| Some((*f)?).zip(*d).map(|(f, d)| {
                if scale_df.is_infinite() { chi_sq_sf(f * d.abs(), d.abs()) } else { f_sf(f, d.abs(), scale_df) }
            })).collect();
            vec![(f_name, f), ("Pr(>F)", p)]
        }
        Test::Chisq => vec![("Pr(>Chi)", rows.map(|r| {
            let (d, s) = r?;
            let x = s / scale * d.signum();
            (!(x < 0.0)).then(|| chi_sq_sf(x, d.abs()))
        }).collect())],
    }
}

/// Print the table and return it, its columns under R's names.
fn finish(rows: Vec<String>, cols: Vec<Column>) -> RVal {
    print_columns(&rows, &cols, 5);
    let chars = |v: Vec<&str>| RVal::Character(v.into_iter().map(|s| Some(Arc::from(s))).collect(), Default::default());
    let names = chars(rows.iter().map(|s| s.as_str()).collect());
    let mut fields: HashMap<Arc<str>, RVal> = HashMap::new();
    fields.insert(Arc::from(".order"), chars(cols.iter().map(|c| c.0).collect()));
    fields.insert(Arc::from(".rownames"), names.clone());
    fields.insert(Arc::from("row.names"), names);
    for (k, v) in cols { fields.insert(Arc::from(k), RVal::Numeric(v.into(), Default::default())); }
    RVal::TypeInstance(TypeInstance { type_name: Arc::from("anova"), fields })
}

/// Each value's fall from the one before; the first row has none.
fn falls(v: &[f64]) -> Vec<Option<f64>> {
    std::iter::once(None).chain(v.windows(2).map(|w| Some(w[0] - w[1]))).collect()
}

fn some(v: &[f64]) -> Vec<Option<f64>> { v.iter().map(|x| Some(*x)).collect() }

/// `anova(m1, m2, ...)`: each model against the one before it. The scale is
/// that of the largest model, the one with the fewest residual df.
fn compare(models: &[&TypeInstance], test: Option<&RVal>) -> Result<RVal, R2Err> {
    let glm = is_glm(models[0]);
    if models.iter().any(|m| is_glm(m) != glm) { return Err(fail("the models must be all lm or all glm")); }
    let response = |m: &TypeInstance| m.fields.get(".y").and_then(|v| v.as_reals().ok()).unwrap_or_default();
    let y = response(models[0]);
    for m in &models[1..] {
        let other = response(m);
        if other.len() != y.len() { return Err(fail("models were not all fitted to the same size of dataset")); }
        if other != y { return Err(fail("the models have different responses")); }
        if text(m, "family") != text(models[0], "family") { return Err(fail("the models have different families")); }
    }
    let (df_name, dev_name) = if glm { ("df.residual", "deviance") } else { ("df", "deviance") };
    let res_df: Vec<f64> = models.iter().map(|m| number(m, df_name)).collect::<Result<_, _>>()?;
    let res_dev: Vec<f64> = models.iter().map(|m| number(m, dev_name)).collect::<Result<_, _>>()?;
    // the first of the smallest, as R's order(resdf)[1]
    let big = (0..models.len()).fold(0, |b, i| if res_df[i] < res_df[b] { i } else { b });
    let estimated = !glm || text(models[0], "family").as_deref() == Some("gaussian");
    let kind = which_test(test, estimated)?;
    let scale = if !estimated { 1.0 } else { res_dev[big] / res_df[big] };
    let (df, drop) = (falls(&res_df), falls(&res_dev));
    let tested = tests(kind, &df, &drop, scale, if estimated { res_df[big] } else { f64::INFINITY }, "F");

    soutln!("Analysis of {} Table\n", if glm { "Deviance" } else { "Variance" });
    for (i, m) in models.iter().enumerate() {
        let formula = match m.fields.get(".formula") { Some(RVal::Lang(e)) => deparse(e), _ => "y ~ x1".into() };
        soutln!("Model {}: {}", i + 1, formula);
    }
    let mut cols: Vec<Column> = if glm {
        vec![("Resid. Df", some(&res_df)), ("Resid. Dev", some(&res_dev)), ("Df", df), ("Deviance", drop)]
    } else {
        vec![("Res.Df", some(&res_df)), ("RSS", some(&res_dev)), ("Df", df), ("Sum of Sq", drop)]
    };
    cols.extend(tested);
    Ok(finish((1..=models.len()).map(|i| i.to_string()).collect(), cols))
}

/// `anova(glm)`: the deviance as the terms enter one by one, each step a
/// fit of its own.
fn glm_terms(m: &TypeInstance, test: Option<&RVal>) -> Result<RVal, R2Err> {
    let Some(RVal::Matrix(x)) = m.fields.get(".x") else { return Err(fail("the model does not carry its design")) };
    let reals = |k: &str| -> Vec<f64> {
        m.fields.get(k).and_then(|v| v.as_reals().ok()).unwrap_or_default().into_iter().flatten().collect()
    };
    let (y, assign) = (reals(".y"), reals(".assign"));
    let terms: Vec<String> = match m.fields.get(".terms") {
        Some(RVal::Character(v, _)) => v.iter().flatten().map(|s| s.to_string()).collect(),
        _ => Vec::new(),
    };
    let family = text(m, "family").unwrap_or_else(|| "gaussian".into());
    let (mut res_df, mut res_dev) = (vec![number(m, "df.null")?], vec![number(m, "null.deviance")?]);
    for t in 1..terms.len() {
        // the design's columns stand in term order
        let p = assign.iter().filter(|&&k| k as usize <= t).count();
        let part = Matrix::new(x.data[..p * x.nrow].to_vec(), x.nrow, p);
        let (beta, _, _) = glm_coefficients(&part, &y, &family)?;
        let (dev, rank) = glm_deviance(&part, &y, &beta, &family);
        res_df.push((y.len() - rank) as f64);
        res_dev.push(dev);
    }
    if !terms.is_empty() {
        res_df.push(number(m, "df.residual")?);
        res_dev.push(number(m, "deviance")?);
    }
    let estimated = family == "gaussian";
    let kind = which_test(test, estimated)?;
    let df = falls(&res_df);
    let drop: Vec<Option<f64>> = falls(&res_dev).into_iter().map(|d| d.map(|d| d.max(0.0))).collect();
    let scale_df = if estimated { number(m, "df.residual")? } else { f64::INFINITY };
    let tested = tests(kind, &df, &drop, number(m, "dispersion")?, scale_df, "F");

    let link = match family.as_str() { "binomial" => "logit", "poisson" => "log", _ => "identity" };
    soutln!("Analysis of Deviance Table\n\nModel: {family}, link: {link}\n");
    soutln!("Response: {}\n\nTerms added sequentially (first to last)\n\n", text(m, ".response").unwrap_or_default());
    let mut cols: Vec<Column> = vec![("Df", df), ("Deviance", drop), ("Resid. Df", some(&res_df)), ("Resid. Dev", some(&res_dev))];
    cols.extend(tested);
    let rows = std::iter::once("NULL".to_string()).chain(terms).collect();
    Ok(finish(rows, cols))
}
