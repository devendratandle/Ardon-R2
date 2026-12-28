//! Formula resolution — turn `y ~ x` terms into data.frame columns for models.

#![allow(clippy::all)]
use std::sync::Arc;
use r2_types::*;
use crate::Engine;
use crate::formula::{fmt_expr, is_infix_in};

/// Whether a formula's right side needs R's term algebra: `*`, `:`, `^`,
/// `-`, or a 0/1 that switches the intercept.
fn needs_terms(e: &Expr) -> bool {
    match e {
        Expr::Binary { op: BinOp::Mul | BinOp::Colon | BinOp::Pow | BinOp::Sub | BinOp::Div, .. } => true,
        Expr::Binary { op: BinOp::Add, lhs, rhs } => needs_terms(lhs) || needs_terms(rhs),
        Expr::Unary { op: UnOp::Neg, .. } => true,
        Expr::NumLit(v) => *v == 0.0 || *v == 1.0,
        Expr::IntLit(v) => *v == 0 || *v == 1,
        Expr::Call { func, args } if is_paren(func) && args.len() == 1 => needs_terms(&args[0].value),
        Expr::Call { func, args } => is_infix_in(func) && args.len() == 2,
        _ => false,
    }
}

fn is_paren(f: &Expr) -> bool { matches!(f, Expr::Symbol(s) if s.as_ref() == "(") }

/// A term: its variables, in order of first appearance.
type Term = Vec<Expr>;

fn term_key(t: &Term) -> Vec<String> { let mut k: Vec<String> = t.iter().map(fmt_expr).collect(); k.sort(); k }

fn union_terms(mut a: Vec<Term>, b: Vec<Term>) -> Vec<Term> {
    for t in b { if !a.iter().any(|x| term_key(x) == term_key(&t)) { a.push(t); } }
    a
}

fn cross_terms(a: &[Term], b: &[Term]) -> Vec<Term> {
    let mut out = Vec::new();
    for x in a {
        for y in b {
            let mut t = x.clone();
            for v in y { if !t.iter().any(|w| fmt_expr(w) == fmt_expr(v)) { t.push(v.clone()); } }
            out = union_terms(out, vec![t]);
        }
    }
    out
}

/// R's terms.formula: the terms, and the intercept if the formula sets it
/// (`+ 0`, `- 1` remove it; `+ 1` keeps it; `None` = the default, kept).
struct Spec { terms: Vec<Term>, intercept: Option<bool> }

fn intercept_literal(e: &Expr) -> Option<bool> {
    match e {
        Expr::NumLit(v) if *v == 0.0 || *v == 1.0 => Some(*v == 1.0),
        Expr::IntLit(v) if *v == 0 || *v == 1 => Some(*v == 1),
        _ => None,
    }
}

/// `a*b` is `a + b + a:b`; `(a + b)^2` every product up to degree 2;
/// `a - b` drops b's terms; `0`, `-1` drop the intercept.
fn spec(e: &Expr) -> Spec {
    if let Some(i) = intercept_literal(e) { return Spec { terms: vec![], intercept: Some(i) }; }
    match e {
        Expr::Binary { op: BinOp::Add, lhs, rhs } => {
            let (a, b) = (spec(lhs), spec(rhs));
            Spec { terms: union_terms(a.terms, b.terms), intercept: b.intercept.or(a.intercept) }
        }
        Expr::Binary { op: BinOp::Sub, lhs, rhs } => {
            let (a, b) = (spec(lhs), spec(rhs));
            let drop: Vec<Vec<String>> = b.terms.iter().map(term_key).collect();
            let terms = a.terms.into_iter().filter(|t| !drop.contains(&term_key(t))).collect();
            // `- 1` removes the intercept, `- 0` puts it back.
            Spec { terms, intercept: b.intercept.map(|i| !i).or(a.intercept) }
        }
        Expr::Unary { op: UnOp::Neg, expr } => {
            let b = spec(expr);
            Spec { terms: vec![], intercept: b.intercept.map(|i| !i) }
        }
        Expr::Binary { op: BinOp::Mul, lhs, rhs } => {
            let (a, b) = (spec(lhs).terms, spec(rhs).terms);
            let ab = cross_terms(&a, &b);
            Spec { terms: union_terms(union_terms(a, b), ab), intercept: None }
        }
        // Nesting: a/b is a + a:b, b crossed with every variable of a (%in%).
        Expr::Binary { op: BinOp::Div, lhs, rhs } => {
            let a = spec(lhs).terms;
            let nested = within(&spec(rhs).terms, &a);
            Spec { terms: union_terms(a, nested), intercept: None }
        }
        Expr::Binary { op: BinOp::Colon, lhs, rhs } =>
            Spec { terms: cross_terms(&spec(lhs).terms, &spec(rhs).terms), intercept: None },
        Expr::Binary { op: BinOp::Pow, lhs, rhs } => {
            let k = match rhs.as_ref() { Expr::NumLit(v) => *v as usize, Expr::IntLit(v) => *v as usize, _ => 1 }.max(1);
            let base = spec(lhs).terms;
            let mut acc = base.clone();
            for _ in 1..k { let c = cross_terms(&acc, &base); acc = union_terms(acc, c); }
            acc.retain(|t| t.len() <= k);
            Spec { terms: acc, intercept: None }
        }
        Expr::Call { func, args } if is_paren(func) && args.len() == 1 => spec(&args[0].value),
        // `b %in% a`: b within each level of a, the term `a:b`
        Expr::Call { func, args } if is_infix_in(func) && args.len() == 2 =>
            Spec { terms: within(&spec(&args[0].value).terms, &spec(&args[1].value).terms), intercept: None },
        other => Spec { terms: vec![vec![other.clone()]], intercept: None },
    }
}

/// Each term of `inner` crossed with every variable of `outer`.
fn within(inner: &[Term], outer: &[Term]) -> Vec<Term> {
    let mut all: Term = Vec::new();
    for v in outer.iter().flatten() { if !all.iter().any(|w| fmt_expr(w) == fmt_expr(v)) { all.push(v.clone()); } }
    cross_terms(&[all], inner)
}

/// A formula's variables in order of appearance: R names an interaction's
/// parts in this order, so `x + g + g:x` has the term `x:g`.
fn variables(e: &Expr, out: &mut Vec<String>) {
    if intercept_literal(e).is_some() { return; }
    match e {
        Expr::Binary { op: BinOp::Pow, lhs, .. } => variables(lhs, out),
        Expr::Binary { op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Colon, lhs, rhs } => { variables(lhs, out); variables(rhs, out); }
        Expr::Unary { op: UnOp::Neg, expr } => variables(expr, out),
        Expr::Call { func, args } if is_paren(func) || is_infix_in(func) => for a in args { variables(&a.value, out); },
        other => { let s = fmt_expr(other); if !out.contains(&s) { out.push(s); } }
    }
}

impl Engine {
    /// One variable of a term as (name, column).
    fn formula_variable(&mut self, v: &Expr, df: &DataFrame, env: &EnvRef) -> Result<(Arc<str>, RVal), R2Err> {
        match self.resolve_formula_term(v, df, env)? {
            RVal::List(items, _) if items.len() == 1 => {
                let (n, val) = items.into_iter().next().unwrap();
                Ok((n.unwrap_or_else(|| Arc::from(fmt_expr(v).as_str())), val))
            }
            other => Ok((Arc::from(fmt_expr(v).as_str()), other)),
        }
    }

    /// A right side with interactions, as R's model frame sees it: one
    /// entry per term, ordered by degree; an interaction `a:b` is an entry
    /// whose value lists `~interaction` and then each variable's column.
    pub(crate) fn resolve_model_terms(&mut self, expr: &Expr, df: &DataFrame, env: &EnvRef) -> Result<RVal, R2Err> {
        let s = spec(expr);
        let mut terms = s.terms;
        terms.sort_by_key(|t| t.len()); // stable: R orders terms by degree
        let mut order = Vec::new();
        variables(expr, &mut order);
        for t in terms.iter_mut().filter(|t| t.len() > 1) {
            t.sort_by_key(|v| { let s = fmt_expr(v); order.iter().position(|o| *o == s) });
        }
        let mut items = Vec::new();
        for t in &terms {
            if t.len() == 1 {
                items.push(self.formula_variable(&t[0], df, env).map(|(n, v)| (Some(n), v))?);
                continue;
            }
            let mut comps = vec![(Some(Arc::from("~interaction")), RVal::Null)];
            let mut names = Vec::new();
            for v in t {
                let (n, val) = self.formula_variable(v, df, env)?;
                names.push(n.to_string());
                comps.push((Some(n), val));
            }
            items.push((Some(Arc::from(names.join(":").as_str())), RVal::list(comps)));
        }
        // `+ 0` / `- 1`: the model has no intercept column.
        if s.intercept == Some(false) {
            items.push((Some(Arc::from("~intercept")), RVal::Logical(vec![Some(false)].into(), Attrs::default())));
        }
        Ok(RVal::list(items))
    }

    pub(crate) fn resolve_formula_term(&mut self, expr: &Expr, df: &DataFrame, env: &EnvRef) -> Result<RVal, R2Err> {
        if needs_terms(expr) { return self.resolve_model_terms(expr, df, env); }
        match expr {
            Expr::Symbol(name) => {
                // Look up as column name first — preserve the name! A
                // symbol that resolves from the enclosing scope instead
                // keeps its name the same way, so `lm(y ~ x1 + x2)` labels
                // its coefficients `x1`/`x2` and not `x1`/`x2`-by-position.
                if let Some(col) = df.get_col(name) {
                    Ok(RVal::list(vec![(Some(name.clone()), col.clone())]))
                } else {
                    let v = self.eval_in(expr, env)?;
                    Ok(RVal::list(vec![(Some(name.clone()), v)]))
                }
            }
            Expr::Binary { op: BinOp::Add, lhs, rhs } => {
                let l = self.resolve_formula_term(lhs, df, env)?;
                let r = self.resolve_formula_term(rhs, df, env)?;
                // a term that is an expression is named as written, so
                // `factor(cyl)` gives coefficients `factor(cyl)6`, as in R
                let mut cols = Vec::new();
                // A term that is a call (`factor(cyl)`, `log(x)`) is named by
                // its expression, as R's model frame names it.
                match l {
                    RVal::List(items, _) => cols.extend(items),
                    other => cols.push((Some(Arc::from(fmt_expr(lhs).as_str())), other)),
                }
                match r {
                    RVal::List(items, _) => cols.extend(items),
                    other => cols.push((Some(Arc::from(fmt_expr(rhs).as_str())), other)),
                }
                Ok(RVal::list(cols))
            }
            Expr::NullLit => Ok(RVal::Null),
            // Phase S.1 — data-scope fix. For any non-trivial sub-expression
            // (Call, Binary*, Index, etc.) the bare names inside should
            // resolve against the data.frame columns FIRST, then the
            // enclosing env. Real R does this via the formula's environment;
            // we approximate by pushing all df columns into a temporary
            // scope frame for the duration of the eval. Fixes:
            //   lm(Sepal.Width ~ factor(Species), data = iris)
            //   lm(y ~ I(x^2) + log(z), data = df)
            _ => {
                // Live child env shadowing the caller's scope with the data
                // frame's columns (replaces the old side-stack frame).
                let child = Env::new_child(env.clone(), Some(".formula.env"));
                for (n, v) in &df.columns {
                    child.set(n.clone(), v.clone());
                }
                self.eval_in(expr, &child)
            }
        }
    }

    // ── Phase 2 — structured formula frame ───────────────────────────
    //
    // Splits a formula into one-or-more response columns (handling
    // `cbind(a, b, ...)` on the LHS) and one-or-more grouping terms
    // (handling `a + b` on the RHS), resolving each name against the
    // data frame. This is the "model.frame" input-adapter: it only
    // assembles named columns — it never runs any statistics. Returns
    // (responses, groups) as (name, column) pairs.
    pub(crate) fn formula_frame(
        &mut self, lhs: &Expr, rhs: &Expr, df: &DataFrame, env: &EnvRef,
    ) -> Result<(Vec<(Arc<str>, RVal)>, Vec<(Arc<str>, RVal)>), R2Err> {
        let responses = self.resolve_response_terms(lhs, df, env)?;
        let groups = self.resolve_additive_terms(rhs, df, env)?;
        Ok((responses, groups))
    }

    /// LHS responses: `cbind(y1, y2, ...)` → one entry per argument;
    /// anything else → a single response.
    pub(crate) fn resolve_response_terms(
        &mut self, lhs: &Expr, df: &DataFrame, env: &EnvRef,
    ) -> Result<Vec<(Arc<str>, RVal)>, R2Err> {
        if let Expr::Call { func, args } = lhs {
            if matches!(func.as_ref(), Expr::Symbol(s) if s.as_ref() == "cbind") {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.resolve_single_term(&a.value, df, env)?);
                }
                return Ok(out);
            }
        }
        Ok(vec![self.resolve_single_term(lhs, df, env)?])
    }

    /// RHS additive terms: split on `+` recursively into individual
    /// grouping terms.
    pub(crate) fn resolve_additive_terms(
        &mut self, rhs: &Expr, df: &DataFrame, env: &EnvRef,
    ) -> Result<Vec<(Arc<str>, RVal)>, R2Err> {
        if let Expr::Binary { op: BinOp::Add, lhs, rhs } = rhs {
            let mut l = self.resolve_additive_terms(lhs, df, env)?;
            let mut r = self.resolve_additive_terms(rhs, df, env)?;
            l.append(&mut r);
            return Ok(l);
        }
        Ok(vec![self.resolve_single_term(rhs, df, env)?])
    }

    /// Resolve one formula term (a bare column name or an expression
    /// like `factor(x)`) to a (display-name, column) pair. Bare symbols
    /// keep their column name; expressions are deparsed for the name.
    pub(crate) fn resolve_single_term(
        &mut self, expr: &Expr, df: &DataFrame, env: &EnvRef,
    ) -> Result<(Arc<str>, RVal), R2Err> {
        match self.resolve_formula_term(expr, df, env)? {
            RVal::List(mut items, _) if items.len() == 1 => {
                let (n, col) = items.remove(0);
                let name = n.unwrap_or_else(|| Arc::from(fmt_expr(expr).as_str()));
                Ok((name, col))
            }
            other => Ok((Arc::from(fmt_expr(expr).as_str()), other)),
        }
    }

    // ── Phase 1 fusion — vector⊗scalar arithmetic chains ─────────────
    //
    // `v*2+1`, `(v+1)*2`, `v*a+b+c` … evaluate as one allocation + pass
    // per operator (each binary op materialises an intermediate vector).
    // This collapses a left-leaning chain of (vector OP literal) ops into
    // a SINGLE pass over the base vector. Returns Ok(None) when the shape
    // doesn't qualify (caller falls back to the normal per-op path).
    //
    // Safety/correctness constraints (so falling back can't double-run
    // side effects, and NA semantics are preserved):
    //   * the base operand must be a Symbol (a side-effect-free lookup),
    //   * every other operand must be a numeric literal,
    //   * the base must be a dense (no-NA) numeric vector of length ≥ 64,
    //   * ≥ 2 ops (a single op already has a fast columnar path).
}
