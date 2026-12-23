//! Operands of different lengths: R's recycling, its warning, and the shapes
//! that stop instead.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::RVal;

const WARNING: &str = "Warning: longer object length is not a multiple of shorter object length";

fn run(script: &str) -> (Result<RVal, String>, Vec<String>) {
    let mut e = Engine::new();
    let mut last = Ok(RVal::Null);
    for ex in Parser::parse(script).expect("parse ok") {
        last = e.eval(&ex).map_err(|err| err.msg);
        if last.is_err() { break; }
    }
    (last, e.drain_warnings())
}

fn nums(v: Result<RVal, String>) -> Vec<f64> {
    v.expect("a value").as_reals().unwrap().into_iter().map(|x| x.unwrap_or(f64::NAN)).collect()
}

#[test]
fn a_length_that_does_not_fit_recycles_with_one_warning() {
    let (v, w) = run("1:5 + 1:2");
    assert_eq!(nums(v), [2.0, 4.0, 4.0, 6.0, 6.0]);
    assert_eq!(w, [WARNING]);
    let (v, w) = run("c(1, 2, 3, 4) + c(10, 20)");
    assert_eq!(nums(v), [11.0, 22.0, 13.0, 24.0]);
    assert!(w.is_empty());
}

/// The dense kernel used for long vectors gives the bits of the short path,
/// whichever side is shorter.
#[test]
fn long_and_short_paths_agree() {
    for op in ["+", "-", "*", "/", "^", "%%"] {
        for (l, r) in [("x", "s"), ("s", "x")] {
            let head = "x <- (1:200) / 7\ns <- c(1.5, 2.25, 0.3)\n";
            let (long, w) = run(&format!("{head}{l} {op} {r}"));
            assert_eq!(w, [WARNING]);
            let long = nums(long);
            assert_eq!(long.len(), 200);
            let (one, _) = run(&format!("{head}sapply(1:200, function(i) {{ a <- x[i]; b <- s[(i - 1) %% 3 + 1]; {} {op} {} }})",
                if l == "x" { "a" } else { "b" }, if r == "x" { "a" } else { "b" }));
            assert_eq!(long.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), nums(one).iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "{l} {op} {r}");
        }
    }
}

#[test]
fn strict_stops_and_lenient_warns() {
    let (v, _) = run("strict()\n1:5 + 1:2");
    assert!(v.unwrap_err().starts_with("longer object length"));
    let (v, w) = run("strict()\nlenient()\n1:5 + 1:2");
    assert!(v.is_ok());
    assert_eq!(w, [WARNING]);
}

#[test]
fn arrays_of_different_shapes_never_pair_up() {
    for op in ["+", "%%", "==", "<", "&", "|"] {
        let (v, _) = run(&format!("matrix(1:6, 2) {op} matrix(1:6, 3)"));
        assert_eq!(v.unwrap_err(), "non-conformable arrays", "{op}");
    }
}

#[test]
fn a_data_frame_never_holds_a_short_column() {
    for (script, msg) in [
        ("data.frame(a = 1:3, b = 1:2)", "arguments imply differing number of rows: 3, 2"),
        ("d <- data.frame(a = 1:3)\nd$b <- 1:2", "replacement has 2 rows, data has 3"),
        ("d <- data.frame(a = 1:3)\nd[[\"b\"]] <- 1:4", "replacement has 4 rows, data has 3"),
        ("d <- data.frame(a = 1:3)\nd[\"b\"] <- 1:2", "replacement has 2 rows, data has 3"),
    ] {
        assert_eq!(run(script).0.unwrap_err(), msg);
    }
    let (v, _) = run("d <- data.frame(a = 1:4)\nd$b <- 1:2\nd$b");
    assert_eq!(nums(v), [1.0, 2.0, 1.0, 2.0]);
}
