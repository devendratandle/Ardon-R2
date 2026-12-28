//! str(x), and the printed report of summary(x).

use r2_stats::htest::{fmt_pval, signif_stars};
use std::sync::Arc;
use r2_types::*;
use crate::{gv, val_to_str, Engine};

pub(crate) fn bi_str(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let v = gv(a,0);
    // a matrix shows its extents and then its cells
    let extent = shape_of(&v).map_or_else(|| format!("1:{}", rval_length(&v)), |s| format!("1:{}, 1:{}", s.nrow, s.ncol));
    let v = if shape_of(&v).is_some() { cells_of(&v) } else { v };
    match &v {
        RVal::DataFrame(df) => {
            // R pads the names to the longest one and separates with a tab
            soutln!("'data.frame':\t{} obs. of  {} variable{}:", df.nrow(), df.ncol(), if df.ncol() == 1 { "" } else { "s" });
            let width = df.columns.iter().map(|(n, _)| n.chars().count()).max().unwrap_or(0);
            // as many values as R's str shows, then "..." when there are more
            let more = |len: usize, shown: usize| if len > shown { " ..." } else { "" };
            for (n, c) in &df.columns {
                let preview = match c {
                    RVal::Numeric(v, _) => {
                        let vals: Vec<String> = v.iter().take(10).map(|x| match x { Some(n) => fmt_num(*n), None => "NA".into() }).collect();
                        format!(" num  {}{}", vals.join(" "), more(v.len(), 10))
                    }
                    RVal::Integer(v, _) => {
                        let vals: Vec<String> = v.iter().take(10).map(|x| match x { Some(n) => format!("{}", n), None => "NA".into() }).collect();
                        format!(" int  {}{}", vals.join(" "), more(v.len(), 10))
                    }
                    RVal::Character(v, _) => {
                        let vals: Vec<String> = v.iter().take(4).map(|x| match x { Some(s) => format!("\"{}\"", s), None => "NA".into() }).collect();
                        format!(" chr  {}{}", vals.join(" "), more(v.len(), 4))
                    }
                    RVal::Logical(v, _) => {
                        let vals: Vec<String> = v.iter().take(6).map(|x| match x { Some(true) => "TRUE".into(), Some(false) => "FALSE".into(), None => "NA".into() }).collect();
                        format!(" logi {}{}", vals.join(" "), more(v.len(), 6))
                    }
                    RVal::Factor(f) => {
                        let vals: Vec<String> = f.codes.iter().take(10).map(|x| match x { Some(c) => format!("{}", c + 1), None => "NA".into() }).collect();
                        let vals = if f.codes.len() > 10 { let mut v = vals; v.push("...".into()); v } else { vals };
                        let levels: Vec<String> = f.levels.iter().take(4).map(|s| format!("\"{}\"", s)).collect();
                        let more = if f.levels.len() > 4 { ",.." } else { "" };
                        let kind = if f.ordered { "Ord.factor" } else { "Factor" };
                        format!(" {} w/ {} level{} {}{}: {}", kind, f.levels.len(), if f.levels.len() == 1 { "" } else { "s" },
                            levels.join(","), more, vals.join(" "))
                    }
                    _ => format!(" {}", c.type_name()),
                };
                soutln!(" $ {:w$}:{}", n, preview, w = width);
            }
        }
        RVal::Numeric(v, _) => { let vals: Vec<String> = v.iter().take(10).map(|x| match x { Some(n) => fmt_num(*n), None => "NA".into() }).collect(); soutln!(" num [{}] {}", extent, vals.join(" ")); }
        RVal::Integer(v, _) => { let vals: Vec<String> = v.iter().take(10).map(|x| match x { Some(n) => format!("{}", n), None => "NA".into() }).collect(); soutln!(" int [{}] {}", extent, vals.join(" ")); }
        RVal::Character(v, _) => { let vals: Vec<String> = v.iter().take(5).map(|x| match x { Some(s) => format!("\"{}\"", s), None => "NA".into() }).collect(); soutln!(" chr [{}] {}", extent, vals.join(" ")); }
        RVal::Logical(v, _) => { let vals: Vec<&str> = v.iter().take(6).map(|x| match x { Some(true) => "TRUE", Some(false) => "FALSE", None => "NA" }).collect(); soutln!(" logi [{}] {}{}", extent, vals.join(" "), if v.len() > 6 { " ..." } else { "" }); }
        RVal::List(items, _) => { soutln!("List of {}", items.len()); for (i, (n, v)) in items.iter().enumerate().take(10) { let label = n.as_ref().map(|s| format!("${}", s)).unwrap_or(format!("[[{}]]", i+1)); soutln!(" {} : {} [1:{}]", label, v.type_name(), rval_length(v)); } }
        _ => soutln!(" {} [1:{}]", v.type_name(), rval_length(&v)),
    }
    Ok(RVal::Null)
}

/// The printed report of `summary(x)`; `summary::bi_summary` captures it and
/// returns a value that prints it.
pub(crate) fn summary_report(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let v = gv(a,0);
    // Phase R.2 step 5: data-shaped paths (DataFrame, Numeric) handled by
    // r2-data::summary. Returns Some(()) if handled; falls through here
    // for TypeInstance (model summaries) and other inputs.
    if r2_data::summary::try_summary(&v).is_some() {
        return Ok(RVal::Null);
    }
    match &v {
        RVal::TypeInstance(inst) => {
            // Phase R.S.3 — `summary(lmer)` dispatches to the verbose
            // R-style formatter (scaled residuals + variance/Std.Dev. columns
            // + t-values + p-values + correlation matrix).
            if inst.type_name.as_ref() == "lmer" {
                r2_stats::mixed::format_lmer_summary(inst)?;
                return Ok(RVal::Null);
            }
            match inst.type_name.as_ref() {
                "lm" | "glm" => model_report(e, inst),
                "rpart" => {
                    soutln!("\nDecision Tree Summary:");
                    if let Some(tp) = inst.fields.get("type") { soutln!("Type: {}", tp); }
                    if let Some(md) = inst.fields.get("max_depth") { soutln!("Max depth: {}", md); }
                    if let Some(pred) = inst.fields.get("predictions") { soutln!("Training samples: {}", rval_length(pred)); }
                }
                "rf" => {
                    soutln!("\nRandom Forest Summary:");
                    if let Some(nt) = inst.fields.get("ntrees") { soutln!("Number of trees: {}", nt); }
                    if let Some(tp) = inst.fields.get("type") { soutln!("Type: {}", tp); }
                    if let Some(pred) = inst.fields.get("predictions") { soutln!("Training samples: {}", rval_length(pred)); }
                }
                "gbm" => {
                    soutln!("\nGradient Boosted Trees Summary:");
                    if let Some(nt) = inst.fields.get("ntrees") { soutln!("Number of trees: {}", nt); }
                    if let Some(lr) = inst.fields.get("learning_rate") { soutln!("Learning rate: {}", lr); }
                    if let Some(loss) = inst.fields.get("loss") { soutln!("Loss function: {}", loss); }
                    if let Some(tl) = inst.fields.get("train.loss") {
                        let losses = e.as_reals(tl).unwrap_or_default();
                        if let Some(last) = losses.last().and_then(|x| *x) { soutln!("Final training loss: {}", fmt_num(last)); }
                    }
                    if let Some(imp) = inst.fields.get("importance") {
                        soutln!("Feature importance:");
                        let vals = e.as_reals(imp).unwrap_or_default();
                        let names: Vec<String> = inst.fields.get("xnames")
                            .and_then(|v| if let RVal::Character(cs, _) = v { Some(cs.iter().map(|x| x.as_ref().map(|s| s.to_string()).unwrap_or_default()).collect()) } else { None })
                            .unwrap_or_else(|| (0..vals.len()).map(|i| format!("X{}", i + 1)).collect());
                        let mut indexed: Vec<(usize, f64)> = vals.iter().enumerate().filter_map(|(i, x)| x.map(|v| (i, v * 100.0))).collect();
                        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                        for (i, pct) in indexed.iter().take(10) {
                            if *pct > 0.0 {
                                let label = names.get(*i).map(|s| s.as_str()).unwrap_or("?");
                                soutln!("  {}: {}%", label, fmt_num(*pct));
                            }
                        }
                    }
                }
                "kmeans" => {
                    soutln!("\nK-means Clustering Summary:");
                    if let Some(sz) = inst.fields.get("size") { soutln!("Cluster sizes: {}", sz); }
                    if let Some(tw) = inst.fields.get("tot.withinss") { soutln!("Total within-SS: {}", tw); }
                    if let Some(bs) = inst.fields.get("betweenss") { soutln!("Between-SS: {}", bs); }
                    if let Some(ts) = inst.fields.get("totss") {
                        if let Some(bs) = inst.fields.get("betweenss") {
                            let tot = e.scalar_f64(ts).ok().flatten().unwrap_or(1.0);
                            let bet = e.scalar_f64(bs).ok().flatten().unwrap_or(0.0);
                            soutln!("Between/Total: {}%", fmt_num(bet / tot * 100.0));
                        }
                    }
                }
                "prcomp" => {
                    soutln!("\nPCA Summary:");
                    if let Some(sd) = inst.fields.get("sdev") { soutln!("Standard deviations: {}", sd); }
                    if let Some(pv) = inst.fields.get("prop.variance") { soutln!("Proportion of variance: {}", pv); }
                }
                "cv" => {
                    soutln!("\nCross-Validation Summary:");
                    if let Some(k) = inst.fields.get("k") { soutln!("Folds: {}", k); }
                    if let Some(mm) = inst.fields.get("mean.mse") { soutln!("Mean MSE: {}", mm); }
                    if let Some(sd) = inst.fields.get("sd.mse") { soutln!("SD MSE: {}", sd); }
                }
                "confusion" => {
                    soutln!("\nConfusion Matrix Summary:");
                    if let Some(acc) = inst.fields.get("accuracy") { soutln!("Accuracy: {}", acc); }
                }
                t if t == "aovlist" || inst.fields.contains_key("strata") => {
                    // One table per stratum, in order (summary.aovlist).
                    let order: Vec<String> = match inst.fields.get("strata") {
                        Some(RVal::Character(v, _)) => v.iter().flatten().map(|s| s.to_string()).collect(),
                        _ => Vec::new(),
                    };
                    for name in order {
                        let Some(RVal::List(outer, _)) = inst.fields.get(name.as_str()) else { continue };
                        let Some((_, RVal::List(tab, _))) = outer.first() else { continue };
                        let t: Vec<(Arc<str>, RVal)> = tab.iter().filter_map(|(k, v)| k.clone().map(|k| (k, v.clone()))).collect();
                        soutln!("\n{}", name);
                        r2_stats::terms::print_table(&t, 4);
                    }
                }
                "aov" | "anova" if inst.fields.contains_key("Df") => {
                    // A sequential table (multi-term aov, anova(lm)): R's layout.
                    let t: Vec<(Arc<str>, RVal)> = ["Df", "Sum Sq", "Mean Sq", "F value", "Pr(>F)", "row.names"].iter()
                        .filter_map(|k| inst.fields.get(*k).map(|v| (Arc::from(*k), v.clone()))).collect();
                    r2_stats::terms::print_table(&t, 4);
                }
                "aov" | "anova" => {
                    // Already printed by aov()/anova() — just suppress field dump
                    let fv = inst.fields.get("f.statistic").and_then(|v| e.scalar_f64(v).ok().flatten()).unwrap_or(0.0);
                    let pv = inst.fields.get("p.value").and_then(|v| e.scalar_f64(v).ok().flatten()).unwrap_or(1.0);
                    soutln!("\nANOVA: F = {}, p-value = {}", fmt_num(fv), fmt_pval(pv));
                }
                "cor.test" | "shapiro.test" | "wilcox.test" | "fisher.test" | "htest" => {
                    // Already printed by test function — show key result
                    if let Some(pv) = inst.fields.get("p.value") {
                        let p = e.scalar_f64(pv).ok().flatten().unwrap_or(1.0);
                        soutln!("p-value: {}", fmt_pval(p));
                    }
                    if let Some(est) = inst.fields.get("estimate") {
                        let ev = e.scalar_f64(est).ok().flatten().unwrap_or(0.0);
                        soutln!("estimate: {}", fmt_num(ev));
                    }
                }
                _ => {
                    soutln!("\n<{}>", inst.type_name);
                    for (k, v) in &inst.fields {
                        if !k.starts_with('_') { soutln!("  ${}: {}", k, v); }
                    }
                }
            }
            // R's summary() returns an object; `s <- summary(fit); s$r.squared`
            // must work. Top-level auto-print is already suppressed (`summary`
            // is in the console's silent set), so no double printing.
            Ok(RVal::TypeInstance(inst.clone()))
        }
        _ => { soutln!("{}", v); Ok(RVal::Null) }
    }
}

/// `summary` of an lm or glm: call, residuals, coefficients, fit.
fn model_report(e: &mut Engine, inst: &TypeInstance) {
    // Show the captured original call (`lm(y ~ x, data = df)`)
    // when available; fall back to the generic placeholder
    // for old-style positional calls without NSE capture.
    let call = inst.fields.get("call")
        .map(|v| val_to_str(v))
        .unwrap_or_else(|| format!("{}(formula)", inst.type_name));
    soutln!("\nCall:\n{}", call);
    // Residuals summary
    if let Some(res) = inst.fields.get("residuals") {
        let r: Vec<f64> = e.as_reals(res).unwrap_or_default().into_iter().filter_map(|x| x).collect();
        if !r.is_empty() {
            let mut sorted = r.clone();
            sorted.sort_by(f64::total_cmp);
            let n = sorted.len();
            soutln!("\nResiduals:");
            soutln!("      Min        1Q    Median        3Q       Max");
            soutln!("{:>9} {:>9} {:>9} {:>9} {:>9}",
                fmt_num(sorted[0]), fmt_num(sorted[n/4]),
                fmt_num(sorted[n/2]), fmt_num(sorted[3*n/4]),
                fmt_num(sorted[n-1]));
        }
    }
    // Coefficient table with Std.Error, t value, Pr(>|t|)
    let coefs_val = inst.fields.get("coefficients");
    let se_val = inst.fields.get("std.errors");
    let is_glm = inst.type_name.as_ref() == "glm";
    // glm stores z.values; lm stores t.values. Both use p.values.
    let stat_val = if is_glm {
        inst.fields.get("z.values").or_else(|| inst.fields.get("t.values"))
    } else {
        inst.fields.get("t.values")
    };
    let pv_val = inst.fields.get("p.values");
    if let Some(cv) = coefs_val {
        let coeffs: Vec<f64> = e.as_reals(cv).unwrap_or_default().into_iter().filter_map(|x| x).collect();
        let se: Vec<f64> = se_val.and_then(|v| e.as_reals(v).ok()).unwrap_or_default().into_iter().filter_map(|x| x).collect();
        let stat: Vec<f64> = stat_val.and_then(|v| e.as_reals(v).ok()).unwrap_or_default().into_iter().filter_map(|x| x).collect();
        let pv: Vec<f64> = pv_val.and_then(|v| e.as_reals(v).ok()).unwrap_or_default().into_iter().filter_map(|x| x).collect();
        let names: Vec<String> = match cv {
            RVal::Numeric(_, at) => at.names.as_ref().map(|n| n.iter().map(|s| s.to_string()).collect()).unwrap_or_else(|| (0..coeffs.len()).map(|i| format!("X{}", i)).collect()),
            _ => (0..coeffs.len()).map(|i| format!("X{}", i)).collect(),
        };
        let (stat_label, pval_label) = if is_glm {
            ("z value", "Pr(>|z|)")
        } else {
            ("t value", "Pr(>|t|)")
        };
        soutln!("\nCoefficients:");
        soutln!("{:<15} {:>12} {:>12} {:>10} {:>10}",
            "", "Estimate", "Std. Error", stat_label, pval_label);
        for i in 0..coeffs.len() {
            let s = se.get(i).copied().unwrap_or(0.0);
            let t = stat.get(i).copied().unwrap_or(0.0);
            let p = pv.get(i).copied().unwrap_or(1.0);
            let stars = signif_stars(p);
            let p_str = fmt_pval(p);
            soutln!("{:<15} {:>12} {:>12} {:>10} {:>10} {}",
                names.get(i).map(|s| s.as_str()).unwrap_or("?"),
                fmt_num(coeffs[i]), fmt_num(s), fmt_num(t), p_str, stars);
        }
        soutln!("---");
        soutln!("Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1");
    }
    soutln!();
    // Residual standard error / R² / F-statistic are LM-specific
    // (gaussian linear model with closed-form OLS). For GLM the
    // analogous diagnostics are residual deviance + AIC, printed
    // in the glm-specific block below.
    if !is_glm {
        if let Some(sig) = inst.fields.get("sigma") {
            let sv = e.scalar_f64(sig).ok().flatten().unwrap_or(0.0);
            sout!("Residual standard error: {}", fmt_num(sv));
            if let Some(df) = inst.fields.get("df") {
                let dv = e.scalar_f64(df).ok().flatten().unwrap_or(0.0);
                sout!(" on {} degrees of freedom", dv as i32);
            }
            soutln!();
        }
        if let Some(r2) = inst.fields.get("r.squared") {
            let rv = e.scalar_f64(r2).ok().flatten().unwrap_or(0.0);
            sout!("Multiple R-squared:  {},", fmt_num(rv));
        }
        if let Some(ar2) = inst.fields.get("adj.r.squared") {
            let av = e.scalar_f64(ar2).ok().flatten().unwrap_or(0.0);
            soutln!("  Adjusted R-squared:  {}", fmt_num(av));
        }
    }
    if !is_glm { if let Some(fs) = inst.fields.get("f.statistic") {
        let fv = e.scalar_f64(fs).ok().flatten().unwrap_or(0.0);
        if let Some(df) = inst.fields.get("df") {
            let dv = e.scalar_f64(df).ok().flatten().unwrap_or(0.0) as i32;
            let coefs: Vec<f64> = inst.fields.get("coefficients").and_then(|v| e.as_reals(v).ok()).unwrap_or_default().into_iter().filter_map(|x| x).collect();
            let p_1 = coefs.len().saturating_sub(1);
            soutln!("F-statistic: {} on {} and {} DF", fmt_num(fv), p_1, dv);
        } else {
            soutln!("F-statistic: {}", fmt_num(fv));
        }
    } }
    // GLM-specific diagnostics: Null/Residual deviance + AIC + Fisher iterations.
    if is_glm {
        if let Some(d) = inst.fields.get("dispersion") {
            let dv = e.scalar_f64(d).ok().flatten().unwrap_or(1.0);
            let fam = inst.fields.get("family").map(|v| val_to_str(v)).unwrap_or_default();
            soutln!();
            soutln!("(Dispersion parameter for {} family taken to be {})", fam, fmt_num(dv));
        }
        if let (Some(nd), Some(dfn)) = (inst.fields.get("null.deviance"), inst.fields.get("df.null")) {
            let ndv = e.scalar_f64(nd).ok().flatten().unwrap_or(0.0);
            let dfn = e.scalar_f64(dfn).ok().flatten().unwrap_or(0.0) as i32;
            soutln!();
            soutln!("    Null deviance: {} on {} degrees of freedom", fmt_num(ndv), dfn);
        }
        if let (Some(rd), Some(dfr)) = (inst.fields.get("deviance"), inst.fields.get("df.residual")) {
            let rdv = e.scalar_f64(rd).ok().flatten().unwrap_or(0.0);
            let dfr = e.scalar_f64(dfr).ok().flatten().unwrap_or(0.0) as i32;
            soutln!("Residual deviance: {} on {} degrees of freedom", fmt_num(rdv), dfr);
        }
        if let Some(aic) = inst.fields.get("aic") {
            let av = e.scalar_f64(aic).ok().flatten().unwrap_or(0.0);
            soutln!("AIC: {}", fmt_num(av));
        }
        if let Some(it) = inst.fields.get("iter") {
            let iv = e.scalar_f64(it).ok().flatten().unwrap_or(0.0) as i32;
            soutln!();
            soutln!("Number of Fisher Scoring iterations: {}", iv);
        }
    }
}
