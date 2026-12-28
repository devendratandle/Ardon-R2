//! Formula terms, model comparison and operator precedence. The expected
//! numbers are R 4.6.2's; tests/differential/cases/formula_terms.R compares
//! many more forms with R itself.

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

const DATA: &str = "d <- data.frame(y = c(5.1,4.8,6.2,5.5,4.9,5.7,6.3,5.9,7.4,6.1,6.0,6.6),
    x = rep(c(1,2,4), 4), s = rep(1:4, each = 3), g = rep(c('u','v'), 6), k = c(1,0,2,1,3,1,0,2,4,2,1,3))\n";

/// `script` on the data gives these numbers, to the digits written.
fn check(script: &str, want: &[f64]) {
    let v = eval(&format!("{DATA}{script}")).unwrap_or_else(|m| panic!("{script}: {m}"));
    let got: Vec<f64> = v.as_reals().unwrap().into_iter().map(|x| x.unwrap_or(f64::NAN)).collect();
    assert_eq!(got.len(), want.len(), "{script}: {got:?}");
    for (g, w) in got.iter().zip(want) { assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{script}: {got:?}, R {want:?}"); }
}

fn text(script: &str) -> String {
    match eval(script) { Ok(RVal::Character(v, _)) => v[0].as_deref().unwrap_or("").to_string(), other => panic!("{script}: {other:?}") }
}

#[test]
fn the_dot_is_every_other_column() {
    check("as.numeric(coef(lm(log(y) ~ ., data = d)))", &[1.508478130, 0.046135134, 0.069207247, -0.054843339, 0.001013821]);
    check("length(coef(lm(y ~ . - s, data = d)))", &[4.0]);
    check("aggregate(. ~ g, data = d, FUN = mean)$x", &[2.333333333, 2.333333333]);
}

#[test]
fn nested_terms_stay_in_the_model() {
    check("length(coef(lm(y ~ g + factor(x) %in% g, data = d)))", &[6.0]);
    assert_eq!(text(&format!("{DATA}names(coef(lm(y ~ x + g + g:x, data = d)))[4]")), "x:gv");
}

#[test]
fn anova_compares_models() {
    let three = "a <- anova(lm(y ~ x, d), lm(y ~ x + g, d), lm(y ~ x * g + s, d))\n";
    check(&format!("{three}a$Res.Df"), &[10.0, 9.0, 7.0]);
    let v = eval(&format!("{DATA}{three}round(a$F[2:3], 4)")).unwrap().as_reals().unwrap();
    assert_eq!(v, vec![Some(0.6023), Some(5.9880)]);
    let glm = "a <- anova(glm(k ~ x + g, family = poisson, data = d))\n";
    let v = eval(&format!("{DATA}{glm}round(a$Deviance[2:3], 5)")).unwrap().as_reals().unwrap();
    assert_eq!(v, vec![Some(2.72387), Some(0.20033)]);
    assert!(eval(&format!("{DATA}anova(lm(y ~ x, d), lm(k ~ x, d))")).is_err(), "different responses");
    assert!(eval(&format!("{DATA}anova(lm(y ~ x, d), lm(y ~ x, d[1:9, ]))")).is_err(), "different rows");
}

#[test]
fn a_numeric_term_in_aov_is_a_slope() {
    check("aov(y ~ x, data = d)$Df", &[1.0, 10.0]);
    check("aov(y ~ g, data = d)$Df", &[1.0, 10.0]);
}

#[test]
fn a_formula_from_a_function_never_reads_another_variable() {
    let made = "k2 <- 2; mk <- function() { k2 <- 10; y ~ I(x * k2) }\n";
    let e = eval(&format!("{DATA}{made}lm(mk(), data = d)")).unwrap_err();
    assert!(e.contains("k2"), "{e}");
    check("mk <- function() y ~ x; length(coef(lm(mk(), data = d)))", &[2.0]);
}

#[test]
fn percent_operators_bind_tighter_than_times() {
    check("c(2 * 5 %% 3, 7 * 5 %/% 2, 6 / 5 %% 3, -5 %% 3, 10 - 7 %% 4 * 2)", &[4.0, 14.0, 3.0, 1.0, 4.0]);
}

#[test]
fn deparse_keeps_the_brackets_that_matter() {
    for s in ["(a + b) * c", "-(a + b)", "(-a)^2", "-a^2", "a - (b - c)", "a - b - c", "a/(b * c)", "(a^b)^c", "a^b^c",
              "!(a & b)", "(a + b)[1]", "a:(b + 1)", "a:b + 1", "a * b %% c", "(a * b) %% c", "a^-b", "y ~ (a + b) * g", "~a + b"] {
        let got = text(&format!("deparse(quote({s}))"));
        assert_eq!(got.replace(' ', ""), s.replace(' ', ""));
    }
}
