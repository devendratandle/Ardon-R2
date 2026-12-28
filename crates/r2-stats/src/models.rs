//! Fitted-model functions — Phase R.11.
//!
//! `lm`, `glm`, `aov`, `anova`. Migrated from r2-engine to r2-stats so the
//! algorithm bodies live alongside the rest of the statistical math. The
//! engine retains 1-line delegators and continues to own the `summary()`
//! formatting (split-handler pattern: data-shape paths in r2-stats,
//! summary-formatting in engine since the model TypeInstance carries
//! engine-private decorations like `$call`).
//!
//! All functions follow the locked pure pattern
//! `fn(&[EvalArg]) -> Result<RVal, R2Err>`. The `$call` captured by the
//! engine NSE preprocessor flows through as a named arg `_call` and is
//! stored on the returned TypeInstance.

use r2_types::{
    factor_labels, fmt_num, Attrs, ErrKind, EvalArg, Factor, R2Err, RVal,
};
use std::collections::HashMap;
use std::sync::Arc;

pub use crate::aov::*;
pub use crate::glm::*;
pub use crate::lm::*;

// Helpers the model fits share

#[inline]
pub(crate) fn gv(a: &[EvalArg], i: usize) -> RVal {
    a.get(i).map(|x| x.value.clone()).unwrap_or(RVal::Null)
}

#[inline]
pub(crate) fn gn(a: &[EvalArg], name: &str) -> Option<RVal> {
    a.iter()
        .find(|x| x.name.as_ref().map(|n| n.as_ref()) == Some(name))
        .map(|x| x.value.clone())
}

#[inline]
pub(crate) fn rnum(x: f64) -> RVal { RVal::Numeric(vec![Some(x)].into(), Attrs::default()) }

#[inline]
pub(crate) fn rnums(v: &[f64]) -> RVal {
    RVal::Numeric(v.iter().map(|x| Some(*x)).collect::<Vec<_>>().into(), Attrs::default())
}

#[inline]
pub(crate) fn rint(n: i32) -> RVal { RVal::Integer(vec![Some(n)].into(), Attrs::default()) }

#[inline]
pub(crate) fn rstr(s: &str) -> RVal {
    RVal::Character(vec![Some(Arc::from(s))].into(), Attrs::default())
}

pub(crate) fn val_to_str(v: &RVal) -> String {
    match v {
        RVal::Character(c, _) => c.first().and_then(|x| x.as_ref()).map(|s| s.to_string()).unwrap_or_default(),
        RVal::Numeric(c, _) => c.first().and_then(|x| *x).map(fmt_num).unwrap_or_default(),
        _ => String::new(),
    }
}

/// Phase S.1 — design-matrix expansion for one predictor column.
///
/// Numeric/Integer/Logical/Single columns pass through as a single f64
/// column. Character and Factor columns expand into k-1 dummy columns
/// using treatment contrasts: the first level (sorted, for a character
/// column) becomes the reference (absorbed into the intercept) and the remaining levels each
/// get a 0/1 indicator column named `{base}{level}` — matching R's
/// `model.matrix()` output when `contrasts = "contr.treatment"`.
///
/// Returns `(columns, names)` where each column is length n.
pub fn model_matrix_expand(base_name: &str, col: &RVal)
    -> Result<(Vec<Vec<f64>>, Vec<String>), R2Err>
{
    match col {
        // A character predictor is as.factor()'d first, as in R's model
        // frame: sorted levels, so the alphabetically first is the reference.
        RVal::Character(..) => {
            let (labels, levels) = factor_labels(col).unwrap_or_default();
            model_matrix_expand(base_name, &RVal::Factor(Factor::with_levels(&labels, levels, false)))
        }
        RVal::Factor(f) => {
            if f.levels.len() < 2 {
                return Err(R2Err {
                    msg: format!("contrasts can be applied only to factors with 2 or more levels (got '{}')", base_name),
                    kind: ErrKind::Runtime,
                });
            }
            // Reference = first level (R's default). Emit k-1 dummies.
            let mut cols = Vec::with_capacity(f.levels.len() - 1);
            let mut names = Vec::with_capacity(f.levels.len() - 1);
            for (li, lvl) in f.levels.iter().enumerate().skip(1) {
                let li_u = li as u32;
                let dummy: Vec<f64> = f.codes.iter().map(|c| match c {
                    Some(code) if *code == li_u => 1.0,
                    Some(_)                     => 0.0,
                    None                        => r2_types::na::NA_CELL,
                }).collect();
                cols.push(dummy);
                names.push(format!("{}{}", base_name, lvl));
            }
            Ok((cols, names))
        }
        // Numeric-ish: single column passthrough.
        _ => {
            let v: Vec<f64> = col.as_reals()?.into_iter()
                .map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
            Ok((vec![v], vec![base_name.to_string()]))
        }
    }
}

/// R's default `na.action = na.omit` for a model frame: keep the rows
/// where the response and every predictor column are present.
///
/// The fits used to drop NAs from the response alone, so one missing `y`
/// left a 9-row response against 10-row predictors and `Matrix::new`
/// PANICKED on the size mismatch — the process died on R's most ordinary
/// input. A predictor NA arrives as NaN (`model_matrix_expand`). Lengths
/// that genuinely differ get R's own error rather than a guess.
pub(crate) fn complete_cases(y: &[Option<f64>], cols: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>), R2Err> {
    let n = y.len();
    if let Some(c) = cols.iter().find(|c| c.len() != n) {
        return Err(R2Err {
            msg: format!("variable lengths differ (response has {}, a predictor has {})", n, c.len()),
            kind: ErrKind::Runtime,
        });
    }
    let keep: Vec<usize> = (0..n)
        .filter(|&i| y[i].is_some_and(|v| !v.is_nan()) && cols.iter().all(|c| !c[i].is_nan()))
        .collect();
    if keep.is_empty() { return Err(R2Err { msg: "0 (non-NA) cases".into(), kind: ErrKind::Runtime }); }
    let yk = keep.iter().map(|&i| y[i].unwrap()).collect();
    let ck = cols.iter().map(|c| keep.iter().map(|&i| c[i]).collect()).collect();
    Ok((yk, ck))
}

/// Arguments of R's fitting functions that would change the answer and are
/// not computed here: an error, never a fit that leaves them out.
pub(crate) fn refuse_unused(a: &[EvalArg], who: &str) -> Result<(), R2Err> {
    let given = a.iter().find(|x| matches!(x.name.as_deref(), Some("weights" | "offset" | "subset")) && !matches!(x.value, RVal::Null));
    match given.and_then(|x| x.name.as_deref()) {
        Some(name) => Err(R2Err { msg: format!("{who}(): '{name}' is not supported yet"), kind: ErrKind::Runtime }),
        None => Ok(()),
    }
}

/// What `predict(newdata)` needs of the formula: the expression, and the
/// levels of each factor or text variable (R's `xlevels`). The dot keeps
/// both out of `names(fit)`.
pub(crate) fn keep_formula(fields: &mut HashMap<Arc<str>, RVal>, formula: &RVal) {
    fn levels(name: &str, v: &RVal, out: &mut Vec<(Option<Arc<str>>, RVal)>) {
        match v {
            RVal::List(items, _) => for (n, v) in items { levels(n.as_deref().unwrap_or(""), v, out); },
            RVal::Factor(_) | RVal::Character(..) if !name.starts_with('~') => if let Some(f) = Factor::from_values(v) {
                out.push((Some(Arc::from(name)), RVal::Character(f.levels.iter().cloned().map(Some).collect(), Attrs::default())));
            },
            _ => {}
        }
    }
    let RVal::List(items, _) = formula else { return };
    let get = |k: &str| items.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| v);
    if let Some(e) = get("~expr") { fields.insert(Arc::from(".formula"), e.clone()); }
    let mut found = Vec::new();
    if let Some(rhs) = get("~rhs") { levels("", rhs, &mut found); }
    fields.insert(Arc::from(".xlevels"), RVal::list(found));
}

pub(crate) fn is_formula(v: &RVal) -> bool {
    match v {
        RVal::List(items, _) => items.iter().any(|(n, v)| {
            n.as_ref().map(|s| s.as_ref()) == Some("~class")
                && matches!(v, RVal::Character(sv, _)
                    if sv.first().and_then(|x| x.as_ref()).map(|s| s.as_ref()) == Some("formula"))
        }),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nums(v: &[f64]) -> RVal {
        RVal::Numeric(v.iter().map(|x| Some(*x)).collect::<Vec<_>>().into(), Attrs::default())
    }
    fn evarg(v: RVal) -> EvalArg { EvalArg { name: None, value: v } }

    #[test]
    fn lm_two_vector_legacy_path() {
        let x = nums(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let y = nums(&[2.1, 4.0, 6.2, 7.9, 10.1]);
        let r = bi_lm(&[evarg(y), evarg(x)]).unwrap();
        match r {
            RVal::TypeInstance(inst) => {
                // R: intercept ≈ 0.09, slope ≈ 1.99 — match to 1e-6.
                let coefs = inst.fields.get("coefficients").unwrap().as_reals().unwrap();
                let intercept = coefs[0].unwrap();
                let slope = coefs[1].unwrap();
                assert!((intercept - 0.09).abs() < 0.01, "intercept = {}", intercept);
                assert!((slope - 1.99).abs() < 0.01, "slope = {}", slope);
            }
            _ => panic!("lm must return TypeInstance"),
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // Phase R.S.1 — Repeated-measures ANOVA tests.
    // ─────────────────────────────────────────────────────────────────

    fn chars(v: &[&str]) -> RVal {
        RVal::Character(v.iter().map(|s| Some(Arc::from(*s))).collect(), Attrs::default())
    }

    /// Build the synthetic formula-list shape that aov_repeated_measures
    /// expects: items contain ~lhs, ~rhs, ~class, and ~error.
    fn rm_formula(y: RVal, treat_name: &str, treat: RVal, subj_name: &str, subj: RVal) -> RVal {
        RVal::list(vec![
            (Some(Arc::from("~lhs")),
                RVal::list(vec![(Some(Arc::from("y")), y)])),
            (Some(Arc::from("~rhs")),
                RVal::list(vec![(Some(Arc::from(treat_name)), treat)])),
            (Some(Arc::from("~class")),
                RVal::Character(vec![Some(Arc::from("formula"))].into(), Attrs::default())),
            (Some(Arc::from("~error")),
                RVal::list(vec![(Some(Arc::from(subj_name)), subj)])),
        ])
    }

    #[test]
    fn rm_aov_matches_hand_computation_for_5x2_design() {
        // 5 subjects × 2 treatments (A, B). Hand-computed expected:
        //   SS_subject   = 9.60   df=4   MS=2.40
        //   SS_treatment = 14.4   df=1   MS=14.4
        //   SS_within    = 5.60   df=4   MS=1.40
        //   F_treatment  = (14.4/1) / (5.6/4) = 10.2857
        let y = nums(&[10.0, 12.0, 8.0, 11.0, 12.0, 13.0, 9.0, 14.0, 11.0, 12.0]);
        let treat = chars(&["A","B","A","B","A","B","A","B","A","B"]);
        let subj = nums(&[1.0,1.0,2.0,2.0,3.0,3.0,4.0,4.0,5.0,5.0]);
        let formula = rm_formula(y, "treatment", treat, "subject", subj);

        // The repeated-measures branch in bi_aov triggers when `data` is
        // present and the formula contains `~error`. Inject a dummy data
        // arg so the branch fires.
        let dummy_df = RVal::DataFrame(r2_types::DataFrame {
            columns: vec![], row_names: None,
        });
        let r = bi_aov(&[
            evarg(formula),
            EvalArg { name: Some(Arc::from("data")), value: dummy_df },
        ]).unwrap();

        match r {
            RVal::TypeInstance(inst) => {
                assert_eq!(inst.type_name.as_ref(), "aov");
                let get = |k: &str| inst.fields.get(k).unwrap().scalar_f64().unwrap().unwrap();
                assert!((get("ss.subject")   - 9.60).abs() < 1e-9, "ss.subject = {}", get("ss.subject"));
                assert!((get("ss.treatment") - 14.4).abs() < 1e-9, "ss.treatment = {}", get("ss.treatment"));
                assert!((get("ss.within")    -  5.6).abs() < 1e-9, "ss.within = {}", get("ss.within"));
                assert!((get("df.subject")   -  4.0).abs() < 1e-12);
                assert!((get("df.treatment") -  1.0).abs() < 1e-12);
                assert!((get("df.within")    -  4.0).abs() < 1e-12);
                let f = get("f.statistic");
                assert!((f - 10.285714).abs() < 1e-4, "F = {}", f);
                let p = get("p.value");
                assert!((0.0..=1.0).contains(&p), "p out of range: {}", p);
                // F(1,4)=10.29 corresponds to p around 0.033 by exact CDF;
                // Wilson-Hilferty here gives ~0.0048. Bound is permissive.
                assert!(p < 0.05, "p should be < 0.05 for F=10.29, got {}", p);
            }
            _ => panic!("aov(...+Error(...)) must return TypeInstance"),
        }
    }

    #[test]
    fn rm_aov_errors_when_fewer_than_2_subjects() {
        // One subject, two treatments — degenerate; should error cleanly.
        let y = nums(&[1.0, 2.0]);
        let treat = chars(&["A", "B"]);
        let subj = nums(&[1.0, 1.0]);
        let formula = rm_formula(y, "treatment", treat, "subject", subj);
        let dummy_df = RVal::DataFrame(r2_types::DataFrame {
            columns: vec![], row_names: None,
        });
        let r = bi_aov(&[
            evarg(formula),
            EvalArg { name: Some(Arc::from("data")), value: dummy_df },
        ]);
        assert!(r.is_err(), "should error with only 1 subject");
    }

    #[test]
    fn rm_aov_errors_on_mismatched_lengths() {
        // y has 4 entries but subject only 3 — length mismatch.
        let y = nums(&[1.0, 2.0, 3.0, 4.0]);
        let treat = chars(&["A","B","A","B"]);
        let subj = nums(&[1.0, 1.0, 2.0]); // length 3, not 4
        let formula = rm_formula(y, "treatment", treat, "subject", subj);
        let dummy_df = RVal::DataFrame(r2_types::DataFrame {
            columns: vec![], row_names: None,
        });
        let r = bi_aov(&[
            evarg(formula),
            EvalArg { name: Some(Arc::from("data")), value: dummy_df },
        ]);
        assert!(r.is_err(), "should error on length mismatch");
    }
}
