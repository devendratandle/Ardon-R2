//! Matrices of text and logical cells, `drop = FALSE`, and the shapes that
//! `cbind`, `sapply` and `apply` build.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::{factor_labels, shape_of, RVal};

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
    let v = run(script).expect("a value");
    let cells = r2_types::cells_of(&v);
    factor_labels(&cells).unwrap().0.into_iter().map(|x| x.map_or("NA".into(), |s| s.to_string())).collect()
}

fn dims(script: &str) -> (usize, usize) {
    let s = shape_of(&run(script).expect("a value")).expect("two dimensions");
    (s.nrow, s.ncol)
}

const M: &str = "m <- matrix(c(\"a\", \"b\", \"c\", \"d\"), 2)\n";

#[test]
fn text_and_logical_data_keep_their_type() {
    assert!(matches!(run(&format!("{M}m")).unwrap(), RVal::Character(..)));
    assert!(matches!(run("matrix(NA, 2, 2)").unwrap(), RVal::Logical(..)));
    assert_eq!(text(&format!("{M}m[2, ]")), ["b", "d"]);
    assert_eq!(text(&format!("{M}t(m)")), ["a", "c", "b", "d"]);
}

#[test]
fn a_cell_takes_a_value_of_any_type() {
    assert_eq!(text(&format!("{M}m[1, 2] <- \"z\"\nm")), ["a", "b", "z", "d"]);
    assert_eq!(text("x <- matrix(1:4, 2)\nx[1, 1] <- \"a\"\nx"), ["a", "2", "3", "4"]);
    assert!(matches!(run("x <- matrix(NA, 2, 2)\nx[1, 1] <- 5\nx").unwrap(), RVal::Matrix(_)));
    // a copy made before the write is untouched
    assert_eq!(text(&format!("{M}k <- m\nm[1, 1] <- \"z\"\nk[1, 1]")), ["a"]);
    assert!(run(&format!("{M}m[3, 1] <- \"z\"")).unwrap_err().contains("out of bounds"));
}

#[test]
fn drop_false_keeps_the_shape_and_assigns_nothing() {
    assert_eq!(dims("m <- matrix(1:4, 2)\nm[1, , drop = FALSE]"), (1, 2));
    assert_eq!(text("drop <- 5\nm <- matrix(1:4, 2)\nk <- m[1, , drop = FALSE]\ndrop"), ["5"]);
    assert!(matches!(run("d <- data.frame(a = 1:2)\nd[1, \"a\", drop = FALSE]").unwrap(), RVal::DataFrame(_)));
    assert_eq!(text("d <- data.frame(a = 1:2, b = 3:4)\nd[2, \"b\"]"), ["4"]);
}

#[test]
fn binding_and_applying_build_matrices() {
    assert_eq!(text("cbind(c(\"a\", \"b\"), 1:2)"), ["a", "b", "1", "2"]);
    let s = shape_of(&run("x <- 1:2\ny <- 3:4\ncbind(x, y)").unwrap()).unwrap();
    assert_eq!(s.cols.unwrap().iter().map(|c| c.to_string()).collect::<Vec<_>>(), ["x", "y"]);
    assert_eq!(dims("sapply(1:3, function(z) c(z, z^2))"), (2, 3));
    assert_eq!(text(&format!("{M}apply(m, 1, paste, collapse = \"-\")")), ["a-c", "b-d"]);
}
