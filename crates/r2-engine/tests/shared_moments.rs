//! Functions R does not have, or prints differently, take their means and
//! covariances from the shared blocks too (`r2_stats::moments`).

use r2_engine::Engine;
use r2_parser::Parser;

fn number(source: &str) -> f64 {
    let mut e = Engine::new();
    let mut last = None;
    for s in &Parser::parse(source).expect("parse ok") { last = Some(e.eval(s).unwrap_or_else(|x| panic!("{}", x.msg))); }
    last.and_then(|v| v.scalar_f64().ok().flatten()).expect("a number")
}

const DATA: &str = "x <- 1e8 + (1:200 %% 7) / 10; y <- 1e8 + (1:200 %% 11) / 10; m <- cbind(x, y); mu <- c(1e8, 1e8);";

#[test]
fn hotelling_is_built_on_cov() {
    let t2 = number(&format!("{DATA} hotelling.test(m, mu = mu)$statistic.t2"));
    let by_hand = number(&format!("{DATA} d <- colMeans(m) - mu; 200 * sum(d * solve(cov(m), d))"));
    assert!((t2 / by_hand - 1.0).abs() < 1e-12, "{t2} against {by_hand}");
}

#[test]
fn a_large_offset_leaves_a_regression_tree_alone() {
    let fit = |shift: &str| number(&format!(
        "x <- (1:200) / 10; y <- (x > 7) + (x > 12) * 2 + {shift}; f <- rpart(cbind(x), y, type = \"regression\"); sum(abs(predict(f, cbind(x)) - y))"));
    assert!(fit("0") < 1e-9, "{}", fit("0"));
    assert!(fit("1e8") < 1e-4, "{}", fit("1e8"));
}
