//! A small function runs compiled. Its answer must be the one the interpreter
//! gives: the type, the length, and NA kept apart from NaN.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::{na, RVal, Real};

fn run(script: &str) -> RVal {
    let mut e = Engine::new();
    let mut last = RVal::Null;
    for ex in Parser::parse(script).expect("parse ok") { last = e.eval(&ex).unwrap_or_else(|x| panic!("{script}: {}", x.msg)); }
    last
}

fn gives(script: &str, want: &[Real]) {
    let RVal::Numeric(got, _) = run(script) else { panic!("{script}: not a double") };
    assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| na::same(*a, *b)), "{script}: {got:?} for {want:?}");
}

const NAN: Real = Some(f64::NAN);

/// A constant beside `max` once stopped the whole program.
#[test]
fn extremes_of_several_values_are_one_number() {
    gives("f <- function(x) max(x, 10)\nf(c(3, 20))", &[Some(20.0)]);
    gives("f <- function(x) max(0, x) * 2\nf(-3)", &[Some(0.0)]);
    gives("f <- function(x) min(x, 0) + 1\nf(5)", &[Some(1.0)]);
    gives("f <- function(x) max(x, 10)\nf(NaN)", &[NAN]);
    gives("f <- function(x, y) max(x, y)\nf(c(1, 9), c(2, 3))", &[Some(9.0)]);
    gives("top <- function(x) max(x, 10)\nf <- function(x) top(x) + 1\nf(c(3, 20))", &[Some(21.0)]);
    gives("f <- function(x) { t <- 0; for (i in 1:length(x)) t <- t + max(x[i], 5); t }\nf(c(3, 20))", &[Some(25.0)]);
}

#[test]
fn comparisons_stay_logical() {
    for f in ["x > 2", "!(x > 2)", "x > 1 & x < 5", "x == x"] {
        assert!(matches!(run(&format!("f <- function(x) {f}\nf(c(1, 3))")), RVal::Logical(..)), "{f}");
    }
}

#[test]
fn missing_values_come_through() {
    gives("f <- function(z) z * 2 + 1\nf(c(1, NA, NaN))", &[Some(3.0), None, NAN]);
    gives("f <- function(z) sum(z) / 2\nf(c(1, NA))", &[None]);
    gives("f <- function(z) (z > 2) * 1.5\nf(c(1, NA, NaN, 4))", &[Some(0.0), None, None, Some(1.5)]);
    gives("f <- function(z) z^0\nf(c(1, NA, NaN))", &[Some(1.0); 3]);
    gives("f <- function(x) { y <- numeric(length(x)); for (i in 1:length(x)) y[i] <- 2; y }\nf(c(1, NA))", &[Some(2.0); 2]);
}
