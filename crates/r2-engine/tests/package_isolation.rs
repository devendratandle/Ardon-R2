//! Add-on packages run in a namespace of their own: they neither overwrite
//! nor read the user's variables, `pkg::name` works, and `detach` leaves
//! the user's objects alone.

use r2_engine::Engine;
use r2_types::RVal;
use std::sync::Once;

const DEMO: &str = r#"
rate <- 3
RATE <- 0.5
count <- 0
helper <- function(x) x * rate
scale2 <- function(x) helper(x)
centre <- function(x) x - mean(x)
bump <- function() { count <<- count + 1; count }
avg <- function(x) sum(x) / length(x)
money <- function(x) structure(list(v = x), class = "money")
summary.money <- function(object, ...) helper(object$v)
type Pt { x: numeric, y: numeric }
method norm2(p: Pt) { sqrt(helper(p$x)^2 + p$y^2) }
"#;

fn write(name: &str, exports: &str, code: &str) {
    let dir = std::env::temp_dir().join(format!("r2-package-tests-{}", std::process::id()));
    let pkg = dir.join(name);
    std::fs::create_dir_all(pkg.join("R")).unwrap();
    std::fs::write(pkg.join("package.r2"), format!("package_name <- \"{name}\"\npackage_version <- \"0.1.0\"\n{exports}\n")).unwrap();
    std::fs::write(pkg.join("R/a.r2"), code).unwrap();
    std::env::set_var("R2_PKG_DIR", dir);
}

fn engine() -> Engine {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        write("demo", r#"package_exports <- c("scale2", "centre", "bump", "money", "avg", "Pt", "norm2", "RATE")"#, DEMO);
        write("auto", "", "add3 <- function(x) x + three\nthree <- 3\n.hid <- function() 1\navg <- function(x) -1\n");
    });
    Engine::new()
}

fn run(e: &mut Engine, src: &str) -> Result<RVal, String> {
    let mut last = RVal::Null;
    for s in r2_parser::Parser::parse(src).map_err(|e| e.to_string())? { last = e.eval(&s).map_err(|e| e.msg)?; }
    Ok(last)
}

fn num(e: &mut Engine, src: &str) -> f64 {
    run(e, src).unwrap_or_else(|m| panic!("{src}: {m}")).as_reals().unwrap()[0].unwrap()
}

#[test]
fn a_package_and_the_user_do_not_touch_each_other() {
    let e = &mut engine();
    run(e, "rate <- 100; helper <- 7; count <- 50; mean <- function(x) 999; library(demo)").unwrap();
    assert_eq!(num(e, "rate"), 100.0);
    assert_eq!(num(e, "helper"), 7.0);
    assert_eq!(num(e, "scale2(2)"), 6.0, "the package reads its own rate and helper");
    assert_eq!(num(e, "centre(c(1, 3))"), -1.0, "the package calls the builtin mean");
    assert_eq!(num(e, "mean(1)"), 999.0, "the user still calls their own");
    assert_eq!(num(e, "bump(); bump()"), 2.0);
    assert_eq!(num(e, "count"), 50.0);
    assert_eq!(num(e, "RATE"), 0.5, "a package may export a constant");
}

#[test]
fn double_colon_loads_without_attaching() {
    let e = &mut engine();
    assert_eq!(num(e, "auto::add3(1)"), 4.0);
    assert!(run(e, "add3(1)").is_err(), "auto:: must not attach the package");
    assert_eq!(num(e, "demo:::helper(1)"), 3.0);
    assert!(run(e, "demo::helper(1)").unwrap_err().contains("not an exported object"));
    assert!(run(e, "auto::.hid()").is_err());
    assert!(run(e, "nosuchpackage::f(1)").unwrap_err().contains("no package"));
}

#[test]
fn detach_removes_the_package_and_nothing_else() {
    let e = &mut engine();
    run(e, "library(demo); library(auto)").unwrap();
    assert_eq!(num(e, "avg(c(1, 3))"), -1.0, "the package attached last wins");
    assert_eq!(num(e, "demo::avg(c(1, 3))"), 2.0);
    run(e, "detach(auto)").unwrap();
    assert_eq!(num(e, "avg(c(1, 3))"), 2.0, "the masked one is back");
    run(e, "scale2 <- function(x) -5; detach(demo)").unwrap();
    assert_eq!(num(e, "scale2(1)"), -5.0, "the user's function stays");
    assert!(run(e, "avg(1)").is_err());
    run(e, "library(demo)").unwrap();
    assert_eq!(num(e, "avg(c(1, 3))"), 2.0, "it can be attached again");
}

#[test]
fn methods_of_a_package_read_its_namespace() {
    let e = &mut engine();
    run(e, "rate <- 100; library(demo); p <- Pt(x = 1, y = 4)").unwrap();
    assert_eq!(num(e, "norm2(p)"), 5.0);
    assert_eq!(num(e, "demo::norm2(p)"), 5.0);
    assert_eq!(num(e, "summary(money(2))"), 6.0, "an S3 method need not be exported");
}

#[test]
fn super_assignment_leaves_packages_and_base_alone() {
    let e = &mut engine();
    run(e, "library(demo); f <- function() { RATE <<- 9; pi <<- 3 }; f()").unwrap();
    assert_eq!(num(e, "RATE + pi"), 12.0);
    assert_eq!(num(e, "demo::RATE"), 0.5);
    run(e, "rm(RATE, pi)").unwrap();
    assert_eq!(num(e, "RATE"), 0.5);
    assert!((num(e, "pi") - std::f64::consts::PI).abs() < 1e-15);
}

#[test]
fn the_packages_of_r_answer_to_double_colon() {
    let e = &mut engine();
    for (src, want) in [
        ("length(base::c(1, 2))", 2.0), ("stats::sd(c(1, 2, 3))", 1.0), ("base::pi - pi", 0.0),
        ("nrow(datasets::mtcars)", 32.0), ("utils::head(5:9, 1)", 5.0),
        ("x <- c(1, 2, 3); y <- c(2, 4, 6.5); coef(stats::lm(y ~ x))[2]", 2.25),
        ("detach(stats); stats::sd(c(1, 2, 3))", 1.0),
    ] { assert!((num(e, src) - want).abs() < 1e-12, "{src}"); }
}

#[test]
fn rm_through_do_call_keeps_functions_live() {
    let e = &mut engine();
    assert_eq!(num(e, "x <- 1; f <- function() x; z <- 0; do.call(\"rm\", list(\"z\")); x <- 2; f()"), 2.0);
}
