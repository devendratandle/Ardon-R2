//! What type R's answer has. A compiled body gives doubles and nothing else,
//! so a body whose answer is TRUE/FALSE or a whole number must be interpreted.

use std::collections::HashMap;
use std::sync::Arc;

use r2_types::{BinOp, Expr, UnOp};

/// Ordered as R promotes them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Ty { Logical, Integer, Double, Unknown }

/// Whether the answer is certainly, or as far as can be told, a double when
/// every parameter is a double.
pub(crate) fn may_return_double(body: &Expr, params: &[Arc<str>]) -> bool {
    let mut vars = params.iter().map(|p| (p.clone(), Ty::Double)).collect();
    type_of(body, &mut vars) >= Ty::Double
}

/// Whether the body, outside any loop, takes `min` or `max` of several values.
/// That is one number in R however long the vectors, never one per element.
pub(crate) fn has_joint_extreme(e: &Expr) -> bool {
    use Expr::*;
    match e {
        Call { func, args } => {
            let own = args.len() > 1 && matches!(func.as_ref(), Symbol(s) if matches!(s.as_ref(), "min" | "max"));
            own || args.iter().any(|a| has_joint_extreme(&a.value))
        }
        Unary { expr, .. } => has_joint_extreme(expr),
        Binary { lhs, rhs, .. } | Pipe { lhs, rhs } => has_joint_extreme(lhs) || has_joint_extreme(rhs),
        Assign { value, .. } => has_joint_extreme(value),
        Return(v) => has_joint_extreme(v),
        If { cond, then, else_ } => has_joint_extreme(cond) || has_joint_extreme(then) || else_.as_deref().is_some_and(has_joint_extreme),
        Block(s) => s.iter().any(has_joint_extreme),
        _ => false,
    }
}

/// Whether a missing input may fail to show in the compiled result. Arithmetic
/// carries a NaN through; a test (`x > 2`, `if`), a power (`NA^0` is 1) and a
/// call to a function not known here may not.
pub fn hides_missing(e: &Expr) -> bool {
    use Expr::*;
    match e {
        NumLit(_) | IntLit(_) | BoolLit(_) | Symbol(_) => false,
        Unary { op, expr } => matches!(op, UnOp::Not) || hides_missing(expr),
        Binary { op, lhs, rhs } => !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
            || hides_missing(lhs) || hides_missing(rhs),
        Assign { value, .. } => hides_missing(value),
        Return(v) => hides_missing(v),
        Block(s) => s.iter().any(hides_missing),
        Call { func, args } => !matches!(func.as_ref(), Symbol(s) if matches!(s.as_ref(), "sum" | "mean" | "prod" | "length"
            | "sqrt" | "abs" | "exp" | "log" | "sin" | "cos" | "tan" | "tanh" | "floor" | "ceiling" | "round" | "trunc"))
            || args.iter().any(|a| hides_missing(&a.value)),
        _ => true,
    }
}

/// The type of `e`; assignments on the way are kept in `vars`, a variable
/// assigned twice having the wider type.
fn type_of(e: &Expr, vars: &mut HashMap<Arc<str>, Ty>) -> Ty {
    use Expr::*;
    match e {
        NumLit(_) => Ty::Double,
        IntLit(_) => Ty::Integer,
        BoolLit(_) | NaLit => Ty::Logical,
        Symbol(s) => vars.get(s).copied().unwrap_or(Ty::Unknown),
        Unary { op: UnOp::Not, .. } => Ty::Logical,
        Unary { expr, .. } => type_of(expr, vars).max(Ty::Integer),
        Binary { op, lhs, rhs } => {
            let wider = type_of(lhs, vars).max(type_of(rhs, vars)).max(Ty::Integer);
            match op {
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Mod | BinOp::IntDiv => wider,
                BinOp::Div | BinOp::Pow => Ty::Double,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge
                | BinOp::And | BinOp::Or | BinOp::AndShort | BinOp::OrShort => Ty::Logical,
                BinOp::Colon => Ty::Integer,
                _ => Ty::Unknown,
            }
        }
        Assign { target, value, .. } => {
            let ty = type_of(value, vars);
            let name = match target.as_ref() { Index { object, .. } => object.as_ref(), t => t };
            if let Symbol(s) = name {
                let before = vars.get(s).copied().filter(|_| matches!(target.as_ref(), Index { .. }));
                vars.insert(s.clone(), before.map_or(ty, |b| b.max(ty)));
            }
            ty
        }
        Index { object, .. } => type_of(object, vars),
        If { cond, then, else_ } => {
            type_of(cond, vars);
            let t = type_of(then, vars);
            else_.as_ref().map_or(t, |e| t.max(type_of(e, vars)))
        }
        For { var, iter, body } => {
            let ty = type_of(iter, vars);
            vars.insert(var.clone(), ty);
            loop_body(body, vars);
            Ty::Unknown
        }
        While { body, .. } | Repeat { body } => { loop_body(body, vars); Ty::Unknown }
        Block(s) => s.iter().fold(Ty::Unknown, |_, e| type_of(e, vars)),
        Return(v) => type_of(v, vars),
        Call { func, args } => {
            let name = match func.as_ref() { Symbol(s) => s.as_ref(), _ => return Ty::Unknown };
            let of_args = args.iter().map(|a| type_of(&a.value, vars)).max().unwrap_or(Ty::Unknown);
            match name {
                "sum" | "abs" | "min" | "max" | "sign" | "round" => of_args.max(Ty::Integer),
                "length" | "nrow" | "ncol" => Ty::Integer,
                "is.na" | "is.nan" | "is.finite" | "is.infinite" | "any" | "all" | "xor" => Ty::Logical,
                "numeric" | "mean" | "prod" | "sqrt" | "exp" | "log" | "sin" | "cos" | "tan" | "tanh"
                | "floor" | "ceil" | "ceiling" | "trunc" | "log2" | "log10" | "log1p" | "expm1" => Ty::Double,
                _ => Ty::Unknown,
            }
        }
        _ => Ty::Unknown,
    }
}

/// A loop runs none or many times: what it assigns widens what was there.
fn loop_body(body: &Expr, vars: &mut HashMap<Arc<str>, Ty>) {
    let before = vars.clone();
    type_of(body, vars);
    for (name, ty) in before {
        let now = vars.entry(name).or_insert(ty);
        *now = (*now).max(ty);
    }
}
