//! aov: one-way, factorial and repeated-measures analysis of variance.

use crate::models::*;
use crate::moments;
use crate::{fmt_pval, signif_stars};
use r2_types::{fmt_num, ErrKind, EvalArg, Factor, R2Err, RVal, TypeInstance};
use std::collections::HashMap;
use std::sync::Arc;

// ─────────────────────────────────────────────────────────────────────
// aov — one-way analysis of variance
// ─────────────────────────────────────────────────────────────────────

/// Extract a column from a formula component as a vector of string labels.
/// Used for grouping factors (treatment, subject, etc.) regardless of
/// whether the column came in as Character, Factor, or Numeric. Wraps
/// the common patterns from the formula RHS / Error term unwrapping.
pub(crate) fn extract_labels(v: &RVal) -> Result<Vec<String>, R2Err> {
    let col = match v {
        RVal::List(items, _) if !items.is_empty() => items[0].1.clone(),
        other => other.clone(),
    };
    Ok(match &col {
        RVal::Character(v, _) => v.iter().map(|x| x.as_ref().map(|s| s.to_string()).unwrap_or("NA".into())).collect(),
        RVal::Factor(f) => f.codes.iter()
            .map(|c| c.and_then(|i| f.levels.get(i as usize)).map(|s| s.to_string()).unwrap_or("NA".into()))
            .collect(),
        _ => col.as_reals()?.iter().map(|x| x.map(fmt_num).unwrap_or("NA".into())).collect(),
    })
}

pub fn bi_aov(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let a = &r2_types::na::omit_incomplete(a)[..];
    refuse_unused(a, "aov")?;
    let first = gv(a, 0);
    let data = gn(a, "data");

    // Phase R.S.1 — repeated-measures branch.
    // If the formula carries an `~error` stratum (added by the engine's
    // formula-construction code when it sees Error(subject/treatment)),
    // dispatch to the rm-aov computation. The classical one-way / between-
    // subject path below is untouched.
    // The data frame may have come by position: the formula alone decides.
    {
        let items: Vec<(Option<Arc<str>>, RVal)> = match &first { RVal::List(v, _) => v.clone(), _ => vec![] };
        if items.iter().any(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("~error")) {
            // Several error terms (`subject/B`) or several treatment terms: R's
            // multi-stratum fit. One term in each: the exact one-way RM path.
            let count = |k: &str| items.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| match v {
                RVal::List(t, _) => t.iter().filter(|(n, _)| n.as_deref().map(|s| !s.starts_with('~')).unwrap_or(true)).count(),
                RVal::Null => 0, _ => 1 }).unwrap_or(0);
            let interaction = matches!(items.iter().find(|(n, _)| n.as_deref() == Some("~error_terms")), Some((_, RVal::List(t, _)))
                if t.iter().any(|(_, v)| matches!(v, RVal::List(i, _) if i.first().and_then(|x| x.0.as_deref()) == Some("~interaction"))));
            if interaction || count("~error_terms") > 1 || count("~rhs") > 1 { return crate::strata::aov_strata(&items, a); }
            return aov_repeated_measures(&items, a);
        }
    }

    // A formula: R's sequential table from the shared design, whether or not
    // `data =` is given. A numeric term is a slope, not a set of groups.
    if matches!(&data, Some(RVal::DataFrame(_))) || is_formula(&first) { return crate::terms::aov_multi(a); }
    let (y_vec, group_vec): (Vec<f64>, Vec<String>) = {
        let (y, g) = (first.as_reals()?, gv(a, 1));
        if r2_types::rval_length(&g) != y.len() {
            return Err(R2Err { msg: "aov: y and group must have same length".into(), kind: ErrKind::Runtime });
        }
        let keep: Vec<usize> = (0..y.len()).filter(|&i| y[i].is_some_and(|v| !v.is_nan()) && !r2_types::na::is_na_at(&g, i)).collect();
        let y: Vec<f64> = keep.iter().filter_map(|&i| y[i]).collect();
        let groups: Vec<String> = match &r2_types::take(&g, &keep) {
            v => extract_labels(v)?,
        };
        (y, groups)
    };

    if y_vec.len() != group_vec.len() {
        return Err(R2Err { msg: "aov: y and group must have same length".into(), kind: ErrKind::Runtime });
    }
    let n = y_vec.len();

    let mut unique_groups: Vec<String> = Vec::new();
    for g in &group_vec { if !unique_groups.contains(g) { unique_groups.push(g.clone()); } }
    let k = unique_groups.len();

    let grand_mean = moments::mean(&y_vec);
    let mut ss_within = 0.0;
    let mut group_means: Vec<f64> = Vec::new();
    let mut group_sizes: Vec<usize> = Vec::new();
    for g in &unique_groups {
        let vals: Vec<f64> = y_vec.iter().zip(group_vec.iter()).filter(|(_, gi)| *gi == g).map(|(y, _)| *y).collect();
        let (size, mean, ss) = moments::centred1_dense(&vals);
        group_sizes.push(size);
        group_means.push(mean);
        ss_within += ss;
    }

    let ss_between: f64 = group_means.iter().zip(group_sizes.iter())
        .map(|(m, n)| *n as f64 * (m - grand_mean).powi(2)).sum();
    let ss_total = ss_between + ss_within;
    let df_between = (k - 1) as f64;
    let df_within = (n - k) as f64;
    let ms_between = ss_between / df_between;
    let ms_within = if df_within > 0.0 { ss_within / df_within } else { 0.0 };
    let f_stat = if ms_within > 1e-15 { ms_between / ms_within } else { f64::INFINITY };

    // Exact F upper-tail via the incomplete-beta identity.
    let p_value = if df_within > 0.0 {
        crate::htest::f_sf(f_stat, df_between, df_within)
    } else { 1.0 };

    soutln!("\nAnalysis of Variance Table\n");
    soutln!("{:<15} {:>5} {:>12} {:>12} {:>10} {:>10}", "Source", "Df", "Sum Sq", "Mean Sq", "F value", "Pr(>F)");
    let p_str = fmt_pval(p_value);
    let stars = signif_stars(p_value);
    soutln!("{:<15} {:>5} {:>12} {:>12} {:>10} {:>10} {}",
        "Treatment", k - 1, fmt_num(ss_between), fmt_num(ms_between), fmt_num(f_stat), p_str, stars);
    soutln!("{:<15} {:>5} {:>12} {:>12}", "Residuals", n - k, fmt_num(ss_within), fmt_num(ms_within));
    soutln!("Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1");
    soutln!("\nGroup means:");
    let max_name = unique_groups.iter().map(|g| g.len()).max().unwrap_or(5);
    for (i, g) in unique_groups.iter().enumerate() {
        soutln!("  {:>w$}  {:>10}  (n={})", g, fmt_num(group_means[i]), group_sizes[i], w = max_name);
    }

    let mut fields = HashMap::new();
    fields.insert(Arc::from("f.statistic"), rnum(f_stat));
    fields.insert(Arc::from("p.value"), rnum(p_value));
    fields.insert(Arc::from("ss.between"), rnum(ss_between));
    fields.insert(Arc::from("ss.within"), rnum(ss_within));
    fields.insert(Arc::from("ss.total"), rnum(ss_total));
    fields.insert(Arc::from("df.between"), rnum(df_between));
    fields.insert(Arc::from("df.within"), rnum(df_within));
    fields.insert(Arc::from("ms.between"), rnum(ms_between));
    fields.insert(Arc::from("ms.within"), rnum(ms_within));
    if let Some(call_str) = gn(a, "_call") { fields.insert(Arc::from("call"), call_str); }
    let labels: Vec<Option<Arc<str>>> = group_vec.iter().map(|g| Some(Arc::from(g.as_str()))).collect();
    let group = RVal::list(vec![(Some(Arc::from("group")), RVal::Character(labels.into(), Default::default()))]);
    fields.insert(Arc::from(".formula"), RVal::list(vec![
        (Some(Arc::from("~class")), rstr("formula")),
        (Some(Arc::from("~lhs")), RVal::list(vec![(Some(Arc::from("y")), rnums(&y_vec))])), (Some(Arc::from("~rhs")), group)]));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("aov"), fields }))
}

// ─────────────────────────────────────────────────────────────────────
// Phase R.S.1 — Repeated-measures ANOVA.
//
// Classical one-way within-subject design. Each subject is measured
// under every treatment level (balanced). Total variance decomposes:
//
//   SS_total  = Σ_ij (y_ij - ȳ..)²
//   SS_subj   = k · Σ_i (ȳ_i. - ȳ..)²        ← Error: subject stratum
//   SS_treat  = n · Σ_j (ȳ_.j - ȳ..)²        ← within-subject fixed effect
//   SS_within = SS_total - SS_subj - SS_treat ← residual within-subject
//
// where n = number of subjects, k = number of treatment levels.
//
// Degrees of freedom:
//   df_subj   = n - 1
//   df_treat  = k - 1
//   df_within = (n - 1)(k - 1)
//
// F-statistic for the treatment (within-subject) effect:
//   F = (SS_treat / df_treat) / (SS_within / df_within)
//
// The output table follows R's `summary(aov(y ~ t + Error(subj)))`
// layout — two strata, "Error: subject" first (just the subject
// residual line) then "Error: Within" with the treatment row plus the
// within-subject residuals.
// ─────────────────────────────────────────────────────────────────────

pub(crate) fn aov_repeated_measures(
    items: &[(Option<Arc<str>>, RVal)],
    a: &[EvalArg],
) -> Result<RVal, R2Err> {
    // ── 1. Extract y, treatment, and subject vectors ────────────────
    let lhs = items.iter()
        .find(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("~lhs"))
        .map(|(_, v)| v.clone())
        .unwrap_or(RVal::Null);
    let rhs = items.iter()
        .find(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("~rhs"))
        .map(|(_, v)| v.clone())
        .unwrap_or(RVal::Null);
    let err = items.iter()
        .find(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some("~error"))
        .map(|(_, v)| v.clone())
        .unwrap_or(RVal::Null);

    let y_col = match &lhs {
        RVal::List(items, _) if !items.is_empty() => items[0].1.clone(),
        other => other.clone(),
    };
    let y: Vec<f64> = y_col.as_reals()?.into_iter().filter_map(|x| x).collect();

    let treatment_col = match &rhs {
        RVal::List(items, _) => items.iter()
            .find(|(n, _)| !n.as_ref().map(|s| s.starts_with('~')).unwrap_or(true))
            .map(|(_, v)| match v {
                RVal::List(inner, _) if !inner.is_empty() => inner[0].1.clone(),
                v => v.clone(),
            })
            .unwrap_or(RVal::Null),
        v => v.clone(),
    };
    // Phase R.S.1 — guard against the common confusion of putting the
    // fixed effect inside Error() and leaving the LHS empty. If the
    // formula RHS is null (i.e. user wrote `aov(y ~ Error(drug))`
    // with no fixed effect), there is nothing to test.
    if matches!(rhs, RVal::Null) || matches!(&treatment_col, RVal::Null) {
        return Err(R2Err {
            msg: "aov: no fixed effect on the right-hand side of '~'. \
                  You wrote 'aov(y ~ Error(X))' — the Error() term is for clustering, \
                  not the thing you want to test. \
                  For between-subject one-way ANOVA write 'aov(y ~ X, data=df)' \
                  (no Error needed). For within-subject (repeated measures) write \
                  'aov(y ~ treatment + Error(subject), data=df)'.".into(),
            kind: ErrKind::Runtime,
        });
    }

    let treatments = extract_labels(&treatment_col)?;
    let subjects = extract_labels(&err)?;

    // Phase R.S.1 — guard against the user putting the fixed effect
    // inside Error() (e.g. `Error(drug)` or `Error(drug/subjects)`).
    // When the stratum column equals the treatment column, the random
    // unit and the fixed effect are the same thing — meaningless.
    if treatments == subjects {
        return Err(R2Err {
            msg: "aov: Error(...) stratum is the same as the fixed effect. \
                  You wrote something like 'aov(y ~ drug + Error(drug))' or \
                  'aov(y ~ drug + Error(drug/subject))' — the Error term is for \
                  the random/clustering variable (subjects), NOT the fixed effect \
                  (the thing whose means you compare). \
                  For repeated measures write 'aov(y ~ drug + Error(subject), data=df)'.".into(),
            kind: ErrKind::Runtime,
        });
    }

    if y.len() != treatments.len() || y.len() != subjects.len() {
        return Err(R2Err {
            msg: format!(
                "aov(... + Error(...)): y ({}), treatment ({}), and subject ({}) must have equal length",
                y.len(), treatments.len(), subjects.len()
            ),
            kind: ErrKind::Runtime,
        });
    }
    let n_obs = y.len();
    if n_obs == 0 {
        return Err(R2Err { msg: "aov: empty data".into(), kind: ErrKind::Runtime });
    }

    // ── 2. Identify unique subjects and treatments ─────────────────
    let mut unique_subjects: Vec<String> = Vec::new();
    for s in &subjects { if !unique_subjects.contains(s) { unique_subjects.push(s.clone()); } }
    let n_subj = unique_subjects.len();

    let mut unique_treatments: Vec<String> = Vec::new();
    for t in &treatments { if !unique_treatments.contains(t) { unique_treatments.push(t.clone()); } }
    let k_treat = unique_treatments.len();

    if n_subj < 2 || k_treat < 2 {
        return Err(R2Err {
            msg: format!(
                "aov(... + Error(...)): need at least 2 subjects and 2 treatments (got {} subjects, {} treatments)",
                n_subj, k_treat
            ),
            kind: ErrKind::Runtime,
        });
    }

    // The shared multi-stratum fit, with subjects as groups whatever their
    // type (a numeric id is a label).
    let subj_col = match &err { RVal::List(v, _) if !v.is_empty() => v[0].1.clone(), other => other.clone() };
    let named = |k: &str| match items.iter().find(|(n, _)| n.as_deref() == Some(k)) { Some((_, RVal::List(v, _))) if !v.is_empty() => v[0].0.clone(), _ => None };
    let subj_name = named("~error_terms").or_else(|| named("~error")).unwrap_or_else(|| Arc::from("subject"));
    let subj = Factor::from_values(&subj_col).map(RVal::Factor).unwrap_or(subj_col);
    let mut strata: Vec<(Option<Arc<str>>, RVal)> = items.iter()
        .filter(|(n, _)| !matches!(n.as_deref(), Some("~error" | "~error_terms"))).cloned().collect();
    strata.push((Some(Arc::from("~error_terms")), RVal::list(vec![(Some(subj_name.clone()), subj)])));
    let RVal::TypeInstance(mut fit) = crate::strata::aov_strata(&strata, a)? else { unreachable!("aov_strata returns a fit") };

    // Balanced: subjects are the first stratum, the treatment and its error
    // the second, and the familiar one-way names are added.
    let column = |stratum: &str, k: &str| -> Vec<f64> {
        let Some(RVal::List(outer, _)) = fit.fields.get(format!("Error: {stratum}").as_str()) else { return Vec::new() };
        let Some((_, RVal::List(tab, _))) = outer.first() else { return Vec::new() };
        tab.iter().find(|(n, _)| n.as_deref() == Some(k)).and_then(|(_, v)| v.as_reals().ok())
            .unwrap_or_default().into_iter().flatten().collect()
    };
    let (ss_s, df_s) = (column(&subj_name, "Sum Sq"), column(&subj_name, "Df"));
    let (ss_w, df_w) = (column("Within", "Sum Sq"), column("Within", "Df"));
    if let ([ss_s], [df_s], [ss_t, ss_e], [df_t, df_e]) = (&ss_s[..], &df_s[..], &ss_w[..], &df_w[..]) {
        let f = (ss_t / df_t) / (ss_e / df_e);
        for (k, v) in [
            ("f.statistic", f), ("p.value", crate::htest::f_sf(f, *df_t, *df_e)),
            ("ss.subject", *ss_s), ("ss.treatment", *ss_t), ("ss.within", *ss_e), ("ss.total", ss_s + ss_t + ss_e),
            ("df.subject", *df_s), ("df.treatment", *df_t), ("df.within", *df_e),
            ("ms.subject", ss_s / df_s), ("ms.treatment", ss_t / df_t), ("ms.within", ss_e / df_e),
            ("n.subjects", n_subj as f64), ("n.treatments", k_treat as f64),
        ] { fit.fields.insert(Arc::from(k), rnum(v)); }
        fit.fields.insert(Arc::from("type"), rstr("aov-rm"));
        fit.type_name = Arc::from("aov");
    }
    Ok(RVal::TypeInstance(fit))
}
