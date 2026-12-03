//! `match` is both R's function and R2's pattern-match expression.

use r2_parser::Parser;
use r2_types::Expr;

fn first(src: &str) -> Expr { Parser::parse(src).expect("parses").remove(0) }

#[test]
fn r_match_is_a_call() {
    match first("match(x, table, nomatch = 0)") {
        Expr::Call { func, args } => {
            assert!(matches!(*func, Expr::Symbol(ref s) if s.as_ref() == "match"));
            assert_eq!(args.len(), 3);
        }
        other => panic!("expected a call, got {other:?}"),
    }
    // passed as a function value
    assert!(matches!(first("sapply(l, match, table = t)"), Expr::Call { .. }));
}

#[test]
fn r2_match_expression_still_parses() {
    assert!(matches!(first("match (x) { 1 -> \"one\", _ -> \"other\" }"), Expr::Match { .. }));
    assert!(matches!(first("match(x)\n{ 1 -> 2 }"), Expr::Match { .. }));
}
