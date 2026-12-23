//! Operators on data frames, logical matrices as subscripts, and factors in
//! operators.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::{shape_of, RVal};

fn run(script: &str) -> (Result<RVal, String>, Vec<String>) {
    let mut e = Engine::new();
    let mut last = Ok(RVal::Null);
    for ex in Parser::parse(script).expect("parse ok") {
        last = e.eval(&ex).map_err(|err| err.msg);
        if last.is_err() { break; }
    }
    (last, e.drain_warnings())
}

fn nums(script: &str) -> Vec<f64> {
    run(script).0.expect("a value").as_reals().unwrap().into_iter().map(|x| x.unwrap_or(f64::NAN)).collect()
}

const D: &str = "d <- data.frame(a = 1:2, b = 3:4)\n";

#[test]
fn arithmetic_gives_a_data_frame() {
    let RVal::DataFrame(df) = run(&format!("{D}d * 2")).0.unwrap() else { panic!("a data frame") };
    assert_eq!(df.columns.iter().map(|(n, _)| n.as_ref()).collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(nums(&format!("{D}(d * c(1, 10))$b")), [3.0, 40.0]);
    assert_eq!(nums(&format!("{D}(10 - d)$a")), [9.0, 8.0]);
    assert_eq!(nums(&format!("{D}(d + 1:3)$b")), [6.0, 5.0]); // filled cell by cell
}

#[test]
fn comparison_gives_a_logical_matrix_with_names() {
    let m = run(&format!("{D}d > 1")).0.unwrap();
    assert!(matches!(m, RVal::Logical(..)));
    let s = shape_of(&m).unwrap();
    assert_eq!((s.nrow, s.ncol), (2, 2));
    assert!(s.rows.is_none());
    assert_eq!(s.cols.unwrap().len(), 2);
}

#[test]
fn a_mask_selects_and_replaces_cells() {
    assert_eq!(nums(&format!("{D}d[d > 1]")), [2.0, 3.0, 4.0]);
    assert_eq!(nums(&format!("{D}d[d > 2] <- 0\nd$b")), [0.0, 0.0]);
    assert_eq!(nums("d <- data.frame(a = c(1, NA))\nd[is.na(d)] <- 9\nd$a"), [1.0, 9.0]);
}

#[test]
fn a_factor_has_no_arithmetic() {
    let (v, w) = run("factor(c(\"u\", \"v\")) * 2");
    assert_eq!(v.unwrap().as_logicals().unwrap(), [None, None]);
    assert_eq!(w, ["Warning: '*' not meaningful for factors"]);
    assert_eq!(nums("o <- factor(c(\"lo\", \"hi\"), levels = c(\"lo\", \"hi\"), ordered = TRUE)\nas.numeric(o < \"hi\")"), [1.0, 0.0]);
}

#[test]
fn log_takes_its_base_by_position() {
    assert_eq!(nums("log(c(8, 32), 2)"), [3.0, 5.0]);
    assert_eq!(nums("f <- function(x) log(x, 2)\nf(c(8, 32))"), [3.0, 5.0]);
}
