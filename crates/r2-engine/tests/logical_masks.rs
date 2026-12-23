//! Comparisons, `any`/`all`, and choosing rows, columns and cells by a mask.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::{factor_labels, RVal};

fn run(script: &str) -> Result<RVal, String> {
    let mut e = Engine::new();
    let mut last = Ok(RVal::Null);
    for ex in Parser::parse(script).expect("parse ok") {
        last = e.eval(&ex).map_err(|err| err.msg);
        if last.is_err() { break; }
    }
    last
}

fn text(script: &str) -> Vec<String> {
    let v = r2_types::cells_of(&run(script).expect("a value"));
    factor_labels(&v).unwrap().0.into_iter().map(|x| x.map_or("NA".into(), |s| s.to_string())).collect()
}

const D: &str = "d <- data.frame(a = c(1, 2, NA, 4, 5), b = c(\"p\", \"q\", \"r\", \"s\", \"t\"))\n";

#[test]
fn any_and_all_read_every_argument_and_know_na() {
    assert_eq!(text("any(FALSE, TRUE)"), ["TRUE"]);
    assert_eq!(text("all(TRUE, FALSE)"), ["FALSE"]);
    assert_eq!(text("c(any(NA), all(NA), any(c(NA, TRUE)), all(c(NA, FALSE)))"), ["NA", "NA", "TRUE", "FALSE"]);
    assert_eq!(text("c(any(NA, na.rm = TRUE), all(NA, na.rm = TRUE), any(), all())"), ["FALSE", "TRUE", "FALSE", "TRUE"]);
}

#[test]
fn a_mask_repeats_along_rows_and_columns() {
    assert_eq!(text(&format!("{D}d[c(TRUE, FALSE), \"b\"]")), ["p", "r", "t"]);
    assert_eq!(text(&format!("{D}d[, c(FALSE, TRUE)]")), ["p", "q", "r", "s", "t"]);
    assert_eq!(text("m <- matrix(1:6, 3)\nm[c(TRUE, FALSE), ]"), ["1", "3", "4", "6"]);
    assert!(run("m <- matrix(1:4, 2)\nm[c(TRUE, FALSE, TRUE), ]").unwrap_err().contains("too long"));
}

#[test]
fn a_row_whose_test_is_na_is_a_row_of_na() {
    assert_eq!(text(&format!("{D}d[d$a > 1, \"b\"]")), ["q", "NA", "s", "t"]);
    assert_eq!(text(&format!("{D}rownames(d[d$a > 1, ])")), ["2", "NA", "4", "5"]);
    assert_eq!(text("m <- matrix(1:6, 3)\nm[c(TRUE, NA, FALSE), ]"), ["1", "NA", "4", "NA"]);
    assert_eq!(text(&format!("{D}subset(d, a > 1)$b")), ["q", "s", "t"]);
}

#[test]
fn na_to_the_power_zero_is_one() {
    assert_eq!(text("c(NA^0, 1^NA, NA^2)"), ["1", "1", "NA"]);
    assert_eq!(text("(c(NA, 1:100)^0)[1:2]"), ["1", "1"]);
}

/// The stored form of a vector must not change a comparison.
#[test]
fn long_vectors_agree_with_short_ones() {
    assert_eq!(text("x <- c(NA, 1:200000) * 2\ny <- x > 6\nc(sum(y, na.rm = TRUE), sum(is.na(y)), y[4:5])"), ["199997", "1", "0", "1"]);
    assert_eq!(text("n <- 1:200000\nc(sum(n == rev(n)), sum(n >= 5L), sum(3 > n))"), ["0", "199996", "2"]);
}
