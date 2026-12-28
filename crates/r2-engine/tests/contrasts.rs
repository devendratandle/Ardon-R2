//! What a call says about contrasts is used or refused, never ignored.
//! Values against R are in tests/differential/cases/contrasts.R.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::{R2Err, RVal};

fn eval(src: &str) -> Result<RVal, R2Err> {
    let mut e = Engine::new();
    let mut last = RVal::Null;
    for ex in Parser::parse(src).expect("parse") { last = e.eval(&ex)?; }
    Ok(last)
}
fn number(src: &str) -> f64 { eval(src).unwrap_or_else(|e| panic!("{src}: {}", e.msg)).scalar_f64().unwrap().unwrap() }
fn refused(src: &str, why: &str) { let e = eval(src).expect_err(src); assert!(e.msg.contains(why), "{src}: {}", e.msg); }

#[test]
fn coding_never_changes_the_fit() {
    let sse = number("deviance(lm(breaks ~ tension * wool, data = warpbreaks))");
    for c in ["contr.sum", "contr.helmert", "contr.poly", "contr.SAS"] {
        let own = number(&format!("deviance(lm(breaks ~ tension * wool, data = warpbreaks, contrasts = list(tension = '{c}', wool = '{c}')))"));
        assert!((own / sse - 1.0).abs() < 1e-12, "{c}");
    }
}

#[test]
fn a_pair_is_the_same_test_everywhere() {
    // the contrast (1, -1) by coefficients, by means and by Scheffe with two groups
    let d = "d <- data.frame(y = c(3, 5, 4, 9, 8, 7, 9), g = rep(c('a', 'b'), c(3, 4)));";
    let t = number(&format!("{d} t.test(y ~ g, data = d, var.equal = TRUE)$p.value"));
    for p in ["contrast(aov(y ~ g, data = d))$table[1, 7]", "contrast(lm(y ~ g, data = d), 'g', c(1, -1))$table[1, 7]",
              "ScheffeTest(aov(y ~ g, data = d), contrasts = cbind(c(1, -1)))$g[1, 4]", "TukeyHSD(aov(y ~ g, data = d))$g[1, 4]",
              "summary.lm(aov(y ~ g, data = d))$coefficients[2, 4]"] {
        assert!((number(&format!("{d} {p}")) / t - 1.0).abs() < 1e-9, "{p}");
    }
}

#[test]
fn a_coding_belongs_to_the_factor() {
    let f = "f <- factor(c('a', 'b', 'c', 'a')); contrasts(f) <- 'contr.sum';";
    assert_eq!(number(&format!("{f} contrasts(f[1:2])[3, 1]")), -1.0);
    assert_eq!(number(&format!("{f} contrasts(f) <- NULL; contrasts(f)[3, 1]")), 0.0);
    assert_eq!(number(&format!("{f} contrasts(relevel(f, 'b'))[3, 1]")), 0.0);
    // options reach only the engine that set them, and are given back
    let second = number("old <- options(contrasts = c('contr.sum', 'contr.poly')); options(old); coef(lm(breaks ~ tension, data = warpbreaks))[2]");
    assert!((second + 10.0).abs() < 1e-9, "{second}");
}

#[test]
fn what_cannot_be_done_is_refused() {
    let fit = "fit <- aov(breaks ~ wool + tension, data = warpbreaks);";
    refused(&format!("{fit} contrast(fit)"), "say which factor");
    refused(&format!("{fit} contrast(fit, 'tension', c(1, 1, 1))"), "add to 0");
    refused(&format!("{fit} contrast(fit, 'tension', c(1, -1))"), "3 means");
    refused(&format!("{fit} summary(fit, split = list(tension = 5))"), "no contrast 5");
    refused("contrast(glm(am ~ factor(cyl), data = mtcars, family = binomial), 'factor(cyl)')", "must be a fit made by lm() or aov()");
    refused("s <- aov(yield ~ N + Error(block), npk); contrast(s, 'N')", "without an Error() term");
    refused("s <- aov(yield ~ N + Error(block), npk); summary(s, split = list(N = 1))", "without an Error() term");
    refused("contrasts(iris$Species) <- cbind(c(1, 1, 1))", "singular");
    refused("lm(breaks ~ tension, data = warpbreaks, contrasts = 'contr.sum')", "named by the factors");
    refused("options(digits = 3)", "not supported yet");
    let d = "d <- data.frame(y = 1:6, a = c('p', 'p', 'q', 'q', 'q', 'p'), b = c('u', 'v', 'u', 'u', 'u', 'v'));";
    refused(&format!("{d} contrast(lm(y ~ a * b, data = d), 'a')"), "not observed");
}
