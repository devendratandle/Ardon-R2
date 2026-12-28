//! R source text from an `Expr`: R's deparse. One implementation for
//! `deparse()`, quoted expressions and printing a function, laid out as R
//! lays them out (Rscript, keep.source = FALSE): four-space indents, braces
//! on the opening line, `else` on its own line after a closing brace,
//! `function (x) ` with a space when a function is printed, `function(x)`
//! inside code.

use crate::{fmt_num, BinOp, Expr, FStringPart, Param, UnOp};

/// One expression as R source; a multi-line one (a block) is indented
/// from column 0.
pub fn deparse(e: &Expr) -> String { dp(e, 0) }

/// A function as `print(f)` shows it: the header line, then the body.
pub fn deparse_function(params: &[Param], body: &Expr) -> String {
    format!("function ({}) \n{}", params_text(params, 0), dp(body, 0))
}

fn params_text(params: &[Param], ind: usize) -> String {
    params.iter().map(|p| {
        if p.dots { "...".to_string() }
        else if let Some(d) = &p.default { format!("{} = {}", p.name, dp(d, ind)) }
        else { p.name.to_string() }
    }).collect::<Vec<_>>().join(", ")
}

fn binop(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+", BinOp::Sub => "-", BinOp::Mul => "*", BinOp::Div => "/",
        BinOp::Pow => "^", BinOp::Mod => "%%", BinOp::IntDiv => "%/%",
        BinOp::Eq => "==", BinOp::Ne => "!=", BinOp::Lt => "<", BinOp::Gt => ">",
        BinOp::Le => "<=", BinOp::Ge => ">=",
        BinOp::And => "&", BinOp::Or => "|",
        BinOp::AndShort => "&&", BinOp::OrShort => "||",
        BinOp::Tilde => "~", BinOp::MatMul => "%*%",
        BinOp::Colon => ":",
    }
}

fn string_lit(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"), '\t' => out.push_str("\\t"), '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// How tightly an expression binds, in the parser's order. The parser drops
/// grouping brackets, so `operand` puts back each one the tree needs.
fn level(e: &Expr) -> u8 {
    match e {
        Expr::Assign { .. } | Expr::If { .. } | Expr::For { .. } | Expr::While { .. } | Expr::Repeat { .. }
        | Expr::FuncDef { .. } | Expr::Lambda { .. } => 0,
        Expr::Pipe { .. } => 1,
        Expr::Binary { op, .. } => match op {
            BinOp::Tilde => 2,
            BinOp::Or | BinOp::OrShort => 3,
            BinOp::And | BinOp::AndShort => 4,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => 6,
            BinOp::Add | BinOp::Sub => 7,
            BinOp::Mul | BinOp::Div => 8,
            BinOp::Mod | BinOp::IntDiv | BinOp::MatMul => 9,
            BinOp::Colon => 10,
            BinOp::Pow => 12,
        },
        Expr::Unary { op: UnOp::Not, .. } => 5,
        Expr::Unary { .. } => 11,
        Expr::NumLit(n) if *n < 0.0 => 11,
        Expr::Call { func, args } if args.len() == 2 && is_infix(func) => 9,
        _ => 20,
    }
}

/// `%in%`, `%o%`, ...
fn is_infix(f: &Expr) -> bool {
    matches!(f, Expr::Symbol(s) if s.len() > 2 && s.starts_with('%') && s.ends_with('%'))
}

/// `e` beside an operator, in brackets when it binds looser than `min`.
fn operand(e: &Expr, min: u8, ind: usize) -> String {
    if level(e) < min { format!("({})", dp(e, ind)) } else { dp(e, ind) }
}

fn pad(ind: usize) -> String { " ".repeat(ind) }

/// `e` as source, where `ind` is the indent of the line it starts on (its
/// own continuation lines and closing brace use it).
fn dp(e: &Expr, ind: usize) -> String {
    match e {
        Expr::Symbol(s) => s.to_string(),
        Expr::NumLit(n) => fmt_num(*n),
        Expr::IntLit(n) => format!("{n}L"),
        Expr::StrLit(s) => string_lit(s),
        Expr::BoolLit(b) => if *b { "TRUE".into() } else { "FALSE".into() },
        Expr::NaLit => "NA".into(),
        Expr::NullLit => "NULL".into(),
        Expr::Dots => "...".into(),
        Expr::Break => "break".into(),
        Expr::Next => "next".into(),
        Expr::FStringLit(parts) => {
            let s: String = parts.iter().map(|p| match p {
                FStringPart::Literal(l) => l.clone(),
                FStringPart::Expr(x) => format!("{{{}}}", dp(x, ind)),
            }).collect();
            format!("f{}", string_lit(&s))
        }
        Expr::Unary { op, expr } => {
            let o = match op { UnOp::Neg => "-", UnOp::Pos => "+", UnOp::Not => "!" };
            let min = if matches!(op, UnOp::Not) { 5 } else { 12 };
            format!("{o}{}", operand(expr, min, ind))
        }
        Expr::Binary { op, lhs, rhs } => {
            let o = binop(*op);
            if matches!((op, lhs.as_ref()), (BinOp::Tilde, Expr::NullLit)) { return format!("~{}", operand(rhs, 3, ind)); }
            // left to right, except `^`; `a^-b` needs no brackets
            let k = level(e);
            let (left, right) = match op {
                BinOp::Pow => (k + 1, if matches!(rhs.as_ref(), Expr::Unary { op: UnOp::Neg, .. }) { 11 } else { k }),
                _ => (k, k + 1),
            };
            let (l, r) = (operand(lhs, left, ind), operand(rhs, right, ind));
            // R writes `^` and `:` without spaces (`x^2`, `1:3`)
            if matches!(op, BinOp::Pow | BinOp::Colon) { format!("{l}{o}{r}") }
            else { format!("{l} {o} {r}") }
        }
        Expr::Assign { target, value, superassign } => {
            format!("{} {} {}", dp(target, ind), if *superassign { "<<-" } else { "<-" }, dp(value, ind))
        }
        Expr::Call { func, args } => {
            if let Expr::Symbol(f) = func.as_ref() {
                // `(x)` is a call to `(`
                if f.as_ref() == "(" && args.len() == 1 { return format!("({})", dp(&args[0].value, ind)); }
                // `%in%`, `%o%`, ...: infix
                if is_infix(func) && args.len() == 2 && args.iter().all(|a| a.name.is_none()) {
                    return format!("{} {f} {}", operand(&args[0].value, 9, ind), operand(&args[1].value, 10, ind));
                }
            }
            let parts: Vec<String> = args.iter().map(|a| match &a.name {
                Some(n) => format!("{n} = {}", dp(&a.value, ind)),
                None => dp(&a.value, ind),
            }).collect();
            format!("{}({})", operand(func, 20, ind), parts.join(", "))
        }
        Expr::Index { object, indices } => {
            let parts: Vec<String> = indices.iter().map(|i| i.as_ref().map(|x| dp(x, ind)).unwrap_or_default()).collect();
            format!("{}[{}]", operand(object, 20, ind), parts.join(", "))
        }
        Expr::DblIndex { object, index } => format!("{}[[{}]]", operand(object, 20, ind), dp(index, ind)),
        Expr::Dollar { object, field } => format!("{}${field}", operand(object, 20, ind)),
        Expr::Namespace { pkg, name, internal } => format!("{pkg}{}{name}", if *internal { ":::" } else { "::" }),
        Expr::Pipe { lhs, rhs } => format!("{} |> {}", dp(lhs, ind), dp(rhs, ind)),
        Expr::Block(stmts) => {
            if stmts.is_empty() { return "{\n}".replace('\n', &format!("\n{}", pad(ind))); }
            let inner: Vec<String> = stmts.iter().map(|s| format!("{}{}", pad(ind + 4), dp(s, ind + 4))).collect();
            format!("{{\n{}\n{}}}", inner.join("\n"), pad(ind))
        }
        Expr::If { cond, then, else_ } => {
            let head = format!("if ({}) {}", dp(cond, ind), dp(then, ind));
            match else_ {
                None => head,
                // after a closing brace R puts `else` on its own line
                Some(el) if matches!(then.as_ref(), Expr::Block(_)) => format!("{head}\n{}else {}", pad(ind), dp(el, ind)),
                Some(el) => format!("{head} else {}", dp(el, ind)),
            }
        }
        Expr::For { var, iter, body } => format!("for ({var} in {}) {}", dp(iter, ind), dp(body, ind)),
        Expr::While { cond, body } => format!("while ({}) {}", dp(cond, ind), dp(body, ind)),
        Expr::Repeat { body } => format!("repeat {}", dp(body, ind)),
        Expr::FuncDef { params, body } | Expr::Lambda { params, body } => {
            format!("function({}) {}", params_text(params, ind), dp(body, ind))
        }
        Expr::Return(v) => format!("return({})", dp(v, ind)),
        Expr::Match { expr, arms } => {
            let arms: Vec<String> = arms.iter().map(|a| {
                let pats: Vec<String> = a.patterns.iter().map(|p| dp(p, ind + 4)).collect();
                format!("{}{} => {}", pad(ind + 4), pats.join(" | "), dp(&a.body, ind + 4))
            }).collect();
            format!("match ({}) {{\n{}\n{}}}", dp(expr, ind), arms.join("\n"), pad(ind))
        }
        Expr::TryCatch { body, var, catch } => format!("try {} catch ({var}) {}", dp(body, ind), dp(catch, ind)),
        Expr::TypeDef { name, .. } => format!("type {name}"),
        Expr::MethodDef(m) => format!("method {}", m.name),
    }
}
