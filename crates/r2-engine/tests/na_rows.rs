//! A row with a missing value leaves a model whole. Each fit is compared
//! with the same fit on the complete rows; values that can be compared with
//! R itself are in tests/differential/cases/na_rules_{stats,models}.R.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::RVal;

fn eval(script: &str) -> Result<RVal, String> {
    let mut e = Engine::new();
    let mut last = RVal::Null;
    for ex in Parser::parse(script).expect("parse ok") {
        last = e.eval(&ex).map_err(|x| x.msg)?;
    }
    Ok(last)
}

/// The numeric fields of a fit, sorted by name.
fn fields(script: &str) -> Vec<(String, Vec<f64>)> {
    let RVal::TypeInstance(t) = eval(script).unwrap_or_else(|m| panic!("{script}: {m}")) else { panic!("{script}: not a fit") };
    let mut out: Vec<_> = t.fields.iter()
        .filter_map(|(k, v)| Some((k.to_string(), v.as_reals().ok()?.iter().map(|x| x.unwrap_or(-1e300)).collect())))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!out.is_empty(), "{script}: no numeric field");
    out
}

const DATA: &str = "d <- data.frame(y = c(5, 6, NA, 8, 9, 11, 10, 14, 7, 8, 9, 12),
    t = rep(c('a', 'b', 'c'), 4), s = rep(c('p', 'q', 'r', 'u'), each = 3),
    v = c(1, 4, 2, NA, 5, 3, 7, 8, 6, 9, 12, 10), w = c(2, 1, 4, 3, 6, 5, 8, 7, 9, 12, 10, 11))
    k <- d[!is.na(d$y) & !is.na(d$v), ]\n";

#[test]
fn a_fit_with_missing_values_is_the_fit_of_the_complete_rows() {
    for fit in ["aov(y ~ t, data = D)", "aov(y ~ t + v, data = D)", "lm(y ~ v + t, data = D)",
                "lmer(y ~ v + (1 | s), data = D)", "rpart(y ~ v + w, data = D)"] {
        // the one-term fits see only their own columns' missing values
        let complete = if fit.contains(" v ") { "k" } else { "d[!is.na(d$y), ]" };
        let with_na = fields(&format!("{DATA}{}", fit.replace('D', "d")));
        let without = fields(&format!("{DATA}{}", fit.replace('D', complete)));
        assert_eq!(with_na, without, "{fit}");
    }
}

#[test]
fn unbalanced_repeated_measures_use_the_multi_stratum_fit() {
    // R 4.6.2: Error: Within, t: F = 0.4935 on 2 and 5 df, p = 0.6374
    fn numbers(v: &RVal, out: &mut Vec<f64>) {
        match v {
            RVal::List(items, _) => items.iter().for_each(|(_, v)| numbers(v, out)),
            RVal::TypeInstance(t) => t.fields.values().for_each(|v| numbers(v, out)),
            v => out.extend(v.as_reals().into_iter().flatten().flatten()),
        }
    }
    let mut all = Vec::new();
    numbers(&eval(&format!("{DATA}aov(y ~ t + Error(s), data = d)")).unwrap(), &mut all);
    assert!(all.iter().any(|x| (x - 0.6374).abs() < 1e-4), "{all:?}");
}

#[test]
fn a_predictor_with_a_missing_value_stays_in_the_model() {
    let RVal::TypeInstance(t) = eval(&format!("{DATA}lm(y ~ ., data = d[, c('y', 'v', 'w')])")).unwrap() else { panic!() };
    assert_eq!(t.fields["coefficients"].as_reals().unwrap().len(), 3);
}

#[test]
fn functions_that_need_complete_input_say_so() {
    for (script, want) in [
        ("knn(matrix(c(1, NA, 3, 4), 2), matrix(1:2, 1), c(1, 2))", "no missing values"),
        ("kmeans(matrix(c(1, NA, 3, 4), 2), 1)", "NA/NaN/Inf"),
        ("prcomp(matrix(c(1, NA, 3, 4), 2))", "infinite or missing"),
        ("eigen(matrix(c(1, NaN, NaN, 4), 2))", "infinite or missing"),
        ("acf(c(1, NA, 3))", "missing values in object"),
        ("density(c(1, NA, 3))", "contains missing values"),
    ] {
        let msg = eval(script).expect_err(script);
        assert!(msg.contains(want), "{script}: {msg}");
    }
}

#[test]
fn nan_in_a_summary_does_not_stop_the_program() {
    eval("summary(data.frame(a = c(1, NaN, 3, NA)))").unwrap();
    eval("cut(c(1, 2, 3), c(0, NaN, 2, 4))").unwrap();
}
