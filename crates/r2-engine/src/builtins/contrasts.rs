//! Contrasts in the calls that use them: `contrasts(f) <- `, `C()`, the
//! `contrasts =` of a model, `options(contrasts =)`, `model.matrix()`. The
//! coding itself is `r2_stats::contrasts`; the engine only finds which
//! coding a call means, as that may be a function of the user's own.

use std::sync::Arc;
use r2_stats::contrasts as coding;
use r2_types::*;
use super::cells::assigned;
use super::ml::from;
use crate::{err, gn, gv, Engine};

from! { r2_stats::contrasts: bi_contr_treatment bi_contr_sum bi_contr_helmert bi_contr_poly bi_contr_sas bi_contrasts bi_relevel }
from! { r2_stats::htest: bi_contrast }

/// Give `f` the contrasts `spec` means: a function, its name, a matrix or
/// a vector of weights.
fn set(e: &mut Engine, f: &mut Factor, spec: &RVal, how_many: Option<usize>, more: &[EvalArg], env: &EnvRef) -> Result<(), R2Err> {
    let known = |n: &str| coding::NAMES.contains(&n) && how_many.is_none() && more.is_empty();
    let function = match spec {
        RVal::Null => { f.contrasts = None; return Ok(()); }
        RVal::Character(s, _) => {
            let Some(name) = s.first().cloned().flatten() else { return err!(Runtime, "contrasts: the name of the contrast function is missing") };
            if known(&name) && f.levels.len() > 1 { f.contrasts = Some(Coding::Named(name)); return Ok(()); }
            match env.lookup(&name) {
                Some(v @ (RVal::Closure(_) | RVal::BuiltinFn(_))) => v,
                _ if coding::NAMES.contains(&name.as_ref()) => RVal::BuiltinFn(name),
                _ => return err!(Runtime, "contrasts: there is no function '{}'", name),
            }
        }
        RVal::BuiltinFn(name) if known(name) && f.levels.len() > 1 => { f.contrasts = Some(Coding::Named(name.clone())); return Ok(()); }
        v @ (RVal::Closure(_) | RVal::BuiltinFn(_)) => v.clone(),
        m => return coding::assign(f, m, how_many),
    };
    let levels = RVal::Character(f.levels.iter().cloned().map(Some).collect(), Attrs::default());
    let args: Vec<EvalArg> = [EvalArg { name: None, value: levels }].into_iter().chain(more.iter().cloned()).collect();
    let m = e.call_fn(&function, &args, env)?;
    coding::assign(f, &m, how_many)
}

fn factor(v: &RVal) -> Result<Factor, R2Err> {
    match v {
        RVal::Factor(f) => Ok(f.clone()),
        RVal::Logical(..) => Factor::from_values(v).ok_or(R2Err { msg: "contrasts apply only to factors".into(), kind: ErrKind::Type }),
        _ => err!(Type, "contrasts apply only to factors"),
    }
}

/// `contrasts(x, how.many) <- value`.
pub(crate) fn bi_contrasts_set(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let mut f = factor(&gv(a, 0))?;
    // `contrasts(f, 1) <- m`: the assigned value comes by name
    let by_name = a.iter().any(|x| x.name.as_deref() == Some("value"));
    let how_many = gn(a, "how.many").or_else(|| a.iter().skip(1).find(|x| x.name.is_none()).filter(|_| by_name).map(|x| x.value.clone()));
    let how_many = match how_many { Some(v) => v.scalar_f64()?.map(|k| k as usize), None => None };
    set(e, &mut f, &assigned(a), how_many, &[], env)?;
    Ok(RVal::Factor(f))
}

/// `C(object, contr, how.many, ...)`: a factor with its contrasts, for use in
/// a formula. `C(f, sum)` reads `sum` as `contr.sum` (`nse_c`).
pub(crate) fn bi_c_contrasts(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let mut plain = a.iter().filter(|x| x.name.is_none()).map(|x| x.value.clone());
    let mut take = |name: &str| gn(a, name).or_else(|| plain.next());
    let Some(object) = take("object") else { return err!(Runtime, "argument \"object\" is missing, with no default") };
    let (contr, how_many) = (take("contr"), take("how.many"));
    let Some(mut f) = Factor::from_values(&object).filter(|f| !f.levels.is_empty()) else { return err!(Type, "object not interpretable as a factor") };
    let how_many = match how_many { Some(v) => v.scalar_f64()?.map(|k| k as usize), None => None };
    let more: Vec<EvalArg> = a.iter().filter(|x| x.name.as_deref().is_some_and(|n| !matches!(n, "object" | "contr" | "how.many"))).cloned().collect();
    let contr = match contr {
        Some(c) => c,
        None if !matches!(e.contrasts[f.ordered as usize], RVal::Null) => e.contrasts[f.ordered as usize].clone(),
        None => RVal::BuiltinFn(Arc::from(if f.ordered { "contr.poly" } else { "contr.treatment" })),
    };
    set(e, &mut f, &contr, how_many, &more, env)?;
    Ok(RVal::Factor(f))
}

/// `options(contrasts = c(unordered, ordered))`: the contrasts of a factor
/// that has none of its own. The value is what they were before.
pub(crate) fn bi_options(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let given: Vec<(Option<Arc<str>>, RVal)> = match a {
        [EvalArg { name: None, value: RVal::List(items, _) }] => items.clone(),
        a => a.iter().map(|x| (x.name.clone(), x.value.clone())).collect(),
    };
    let before = option_contrasts(e);
    e.visible = given.iter().all(|(n, _)| n.is_none());
    if given.is_empty() { return Ok(RVal::list(vec![(Some(Arc::from("contrasts")), before)])); }
    for (name, v) in given {
        match (name.as_deref(), v) {
            (Some("contrasts"), RVal::Character(s, _)) if s.len() == 2 && s.iter().all(Option::is_some) =>
                e.contrasts = [0, 1].map(|i| RVal::Character(vec![s[i].clone()].into(), Attrs::default())),
            (Some("contrasts"), _) => return err!(Runtime, "options(contrasts =) takes two names, for unordered and for ordered factors"),
            (None, RVal::Character(s, _)) if s.len() == 1 && s[0].as_deref() == Some("contrasts") => {}
            (Some(n), _) => return err!(Runtime, "options(): '{}' is not supported yet; only 'contrasts' is", n),
            (None, _) => return err!(Runtime, "options(): only 'contrasts' is supported"),
        }
    }
    Ok(RVal::list(vec![(Some(Arc::from("contrasts")), before)]))
}

/// The two names `options("contrasts")` holds.
pub(crate) fn option_contrasts(e: &Engine) -> RVal {
    let name = |i: usize, usual: &str| match &e.contrasts[i] { RVal::Character(s, _) => s[0].clone(), _ => Some(Arc::from(usual)) };
    RVal::Character(vec![name(0, "contr.treatment"), name(1, "contr.poly")].into(),
        Attrs { names: Some(vec![Arc::from("unordered"), Arc::from("ordered")]), ..Default::default() })
}

/// The factors of a right side with the contrasts the call asks for.
fn code(e: &mut Engine, v: &RVal, name: &str, asked: &[(Option<Arc<str>>, RVal)], found: &mut Vec<String>, env: &EnvRef) -> Result<RVal, R2Err> {
    match v {
        RVal::List(items, at) => {
            let mut out = Vec::with_capacity(items.len());
            for (n, v) in items {
                let hidden = n.as_deref().is_some_and(|n| n.starts_with('~'));
                out.push((n.clone(), if hidden { v.clone() } else { code(e, v, n.as_deref().unwrap_or(name), asked, found, env)? }));
            }
            Ok(RVal::List(out, at.clone()))
        }
        RVal::Factor(_) | RVal::Character(..) => {
            let spec = asked.iter().find(|(n, _)| n.as_deref() == Some(name)).map(|(_, s)| s.clone());
            let (own, ordered) = match v { RVal::Factor(f) => (f.contrasts.is_some(), f.ordered), _ => (false, false) };
            if spec.is_some() { found.push(name.to_string()); }
            let spec = match spec {
                Some(s) => s,
                None if !own && !matches!(e.contrasts[ordered as usize], RVal::Null) => e.contrasts[ordered as usize].clone(),
                None => return Ok(v.clone()),
            };
            let Some(mut f) = Factor::from_values(v) else { return Ok(v.clone()) };
            set(e, &mut f, &spec, None, &[], env)?;
            Ok(RVal::Factor(f))
        }
        v => Ok(v.clone()),
    }
}

/// A model's arguments with its factors coded: incomplete rows and unused
/// levels leave first, then `contrasts =` (or `option`, its name) is applied.
pub(crate) fn coded(e: &mut Engine, a: &[EvalArg], option: &str, env: &EnvRef) -> Result<Vec<EvalArg>, R2Err> {
    let mut a = if option == "contrasts" { na::omit_incomplete(a).into_owned() } else { a.to_vec() };
    let asked = match a.iter().position(|x| x.name.as_deref() == Some(option)).map(|i| a.remove(i).value) {
        None | Some(RVal::Null) => Vec::new(),
        Some(RVal::List(items, _)) if items.iter().all(|(n, _)| n.is_some()) => items,
        Some(RVal::Character(s, at)) if at.names.is_some() => at.names.unwrap_or_default().into_iter().zip(s.iter())
            .map(|(n, s)| (Some(n), RVal::Character(vec![s.clone()].into(), Attrs::default()))).collect(),
        Some(_) => return err!(Runtime, "'{}' must be a list named by the factors, such as list(g = \"contr.sum\")", option),
    };
    let rhs = match a.first().map(|x| &x.value) {
        Some(RVal::List(items, _)) => items.iter().position(|(n, _)| n.as_deref() == Some("~rhs")).map(|i| (i, items[i].1.clone())),
        _ => None,
    };
    let Some((i, rhs)) = rhs else {
        if asked.is_empty() { return Ok(a); }
        return err!(Runtime, "'{}' needs a formula", option);
    };
    let mut found = Vec::new();
    let value = code(e, &rhs, "", &asked, &mut found, env)?;
    if let RVal::List(items, _) = &mut a[0].value { items[i].1 = value; }
    for (n, _) in &asked {
        let n = n.as_deref().unwrap_or("");
        if !found.iter().any(|f| f == n) { e.warnings.push(format!("Warning: variable '{n}' is absent, or not a factor; its contrast will be ignored")); }
    }
    Ok(a)
}

/// `model.matrix(object, data, contrasts.arg)`: the columns of a formula or of
/// a fitted linear model.
pub(crate) fn bi_model_matrix(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    if let Some(RVal::TypeInstance(fit)) = a.first().map(|x| &x.value) {
        let formula = match fit.fields.get(".x") {
            Some(RVal::Matrix(x)) => {
                let mut x = x.clone();
                if let Some(RVal::Numeric(_, at)) = fit.fields.get("coefficients") { x.col_names = at.names.clone(); }
                x.row_names = Some((1..=x.nrow).map(|i| Arc::from(i.to_string())).collect());
                return Ok(RVal::Matrix(x));
            }
            _ => fit.fields.get(".formula").cloned(),
        };
        let Some(formula @ RVal::List(..)) = formula else { return err!(Runtime, "model.matrix() needs a formula, or a fit by lm() or aov()") };
        return bi_model_matrix(e, &[EvalArg { name: None, value: formula }], env);
    }
    let a = coded(e, a, "contrasts.arg", env)?;
    let rhs = match a.first().map(|x| &x.value) { Some(RVal::List(items, _)) => items.iter().find(|(n, _)| n.as_deref() == Some("~rhs")).map(|(_, v)| v.clone()), _ => None };
    let Some(rhs) = rhs else { return err!(Runtime, "model.matrix() needs a formula, or a fit by lm() or aov()") };
    let (cols, names, intercept) = r2_stats::terms::model_columns(&rhs)?;
    let frame = a.iter().skip(1).find_map(|x| match &x.value { RVal::DataFrame(df) => Some(df), _ => None });
    let n = cols.first().map(Vec::len).or_else(|| frame.map(DataFrame::nrow)).unwrap_or(0);
    if cols.iter().any(|c| c.len() != n) { return err!(Runtime, "model.matrix(): variable lengths differ"); }
    let keep: Vec<usize> = (0..n).filter(|&i| cols.iter().all(|c| !c[i].is_nan())).collect();
    let mut data = vec![1.0; if intercept { keep.len() } else { 0 }];
    for c in &cols { data.extend(keep.iter().map(|&i| c[i])); }
    let mut m = Matrix::new(data, keep.len(), names.len());
    let named = frame.and_then(|f| f.row_names.as_ref()).filter(|r| r.len() == n);
    m.row_names = Some(keep.iter().map(|&i| named.map_or_else(|| Arc::from((i + 1).to_string()), |r| r[i].clone())).collect());
    m.col_names = Some(names.iter().map(|s| Arc::from(s.as_str())).collect());
    Ok(RVal::Matrix(m))
}

/// The linear model behind an analysis of variance, as R's `aov` object is one.
pub(crate) fn as_lm(fit: &TypeInstance) -> Result<TypeInstance, R2Err> {
    let Some(formula) = fit.fields.get(".formula") else { return err!(Runtime, "a fit with an Error() term has no single set of coefficients") };
    let mut args = vec![EvalArg { name: None, value: formula.clone() }];
    if let Some(call) = fit.fields.get("call") { args.push(EvalArg { name: Some(Arc::from("_call")), value: call.clone() }); }
    match r2_stats::models::bi_lm(&args)? { RVal::TypeInstance(i) => Ok(i), _ => err!(Runtime, "lm() gave no fit") }
}

/// `summary.lm(fit)`: the coefficient table of `lm` or `aov`, which for
/// planned contrasts is a t test of each.
pub(crate) fn bi_summary_lm(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let fit = match a.first().map(|x| &x.value) {
        Some(RVal::TypeInstance(i)) if i.type_name.as_ref() == "aov" => as_lm(i)?,
        Some(RVal::TypeInstance(i)) if i.type_name.as_ref() == "lm" => i.clone(),
        _ => return err!(Runtime, "summary.lm() needs a fit by lm() or aov()"),
    };
    super::summary::bi_summary(e, &[EvalArg { name: None, value: RVal::TypeInstance(fit) }], env)
}
