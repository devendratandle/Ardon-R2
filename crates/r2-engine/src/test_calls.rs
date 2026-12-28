//! How the hypothesis tests are called: a formula gives them columns, and
//! the report names the data as the call wrote them. The tests themselves
//! are in `r2_stats::htest`.

use std::sync::Arc;
use r2_types::*;
use crate::formula::fmt_expr;
use crate::Engine;

/// Tests that take `y ~ g`, or `~ x + y` for `cor.test` (`t.test` has a formula reader of its own).
pub(crate) fn is_formula_test(name: &str) -> bool {
    matches!(name, "wilcox.test" | "var.test" | "ks.test" | "kruskal.test" | "bartlett.test" | "fligner.test"
        | "oneway.test" | "mood.test" | "ansari.test" | "friedman.test" | "quade.test" | "cor.test"
        | "DunnTest" | "DunnettTest" | "GamesHowellTest" | "roc" | "auc")
}

/// Tests whose result carries a report that names the data.
pub(crate) fn names_its_data(name: &str) -> bool {
    (name.ends_with(".test") || name.ends_with("Test") || name == "TukeyHSD") && (is_formula_test(name) || matches!(name, "t.test" | "chisq.test" | "shapiro.test"
        | "fisher.test" | "prop.test" | "prop.trend.test" | "binom.test" | "poisson.test" | "mcnemar.test" | "mantelhaen.test"
        | "Box.test" | "PP.test" | "pairwise.t.test" | "pairwise.wilcox.test" | "pairwise.prop.test"
        | "power.t.test" | "power.prop.test" | "power.anova.test" | "TukeyHSD" | "PostHocTest" | "ScheffeTest" | "roc.test"))
}

/// Other functions whose result says how it was made.
pub(crate) fn keeps_its_call(name: &str) -> bool { matches!(name, "dist" | "hclust" | "roc" | "randomForest" | "rf" | "svm") }

/// What a report calls the data of a formula.
pub(crate) fn data_name(said: String) -> EvalArg { hidden(".data.name", text(vec![Some(Arc::from(said))])) }

fn text(v: Vec<Option<Arc<str>>>) -> RVal { RVal::Character(v.into(), Attrs::default()) }
fn hidden(name: &str, value: RVal) -> EvalArg { EvalArg { name: Some(Arc::from(name)), value } }

impl Engine {
    /// The arguments of a call as they were written, one string for each
    /// value they give.
    pub(crate) fn written_args(&self, args: &[CallArg], env: &EnvRef) -> EvalArg {
        let mut texts = Vec::new();
        for a in args {
            if matches!(a.value, Expr::Dots) {
                if let Some(RVal::List(dots, _)) = self.lookup_dots(env) { texts.extend(dots.iter().map(|_| None)); }
            } else {
                texts.push(Some(Arc::from(deparse(&a.value))));
            }
        }
        hidden(r2_types::args::TEXTS, text(texts))
    }

    /// `test(y ~ g, data = df)`: `y`, the column `g` (and `b` of
    /// `y ~ g | b`), and what R calls such data. `y ~ 1` is one sample.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn formula_test(&mut self, fname: &str, func: &Expr, lhs: &Expr, rhs: &Expr, df: &DataFrame, args: &[CallArg],
                               env: &EnvRef) -> Result<RVal, R2Err> {
        let blocked = matches!(fname, "friedman.test" | "quade.test");
        // `~ x + y`: two columns side by side
        let two = match (fname, lhs, rhs) {
            ("cor.test", Expr::NullLit, Expr::Binary { op: BinOp::Add, lhs, rhs }) => Some((lhs.as_ref(), rhs.as_ref())),
            ("cor.test", ..) => return Err(R2Err { msg: "invalid formula: cor.test takes ~ x + y".into(), kind: ErrKind::Runtime }),
            _ => None,
        };
        let (lhs, rhs) = two.unwrap_or((lhs, rhs));
        let (group, block) = match rhs {
            Expr::Binary { op: BinOp::Or, lhs, rhs } if blocked => (Some(lhs.as_ref()), Some(rhs.as_ref())),
            _ if blocked => return Err(R2Err { msg: "incorrect specification for 'formula'".into(), kind: ErrKind::Runtime }),
            Expr::NumLit(n) if *n == 1.0 && matches!(fname, "wilcox.test" | "ks.test") => (None, None),
            g => (Some(g), None),
        };
        let mut column = |e: &Expr| -> Result<RVal, R2Err> {
            Ok(match self.resolve_formula_term(e, df, env)? {
                RVal::List(items, _) if items.len() == 1 => items[0].1.clone(),
                RVal::List(..) => return Err(R2Err { msg: format!("{fname}: the formula takes one grouping term"), kind: ErrKind::Runtime }),
                v => v,
            })
        };
        let (y, g, b) = (column(lhs)?, group.map(&mut column).transpose()?, block.map(&mut column).transpose()?);
        let mut ea = vec![EvalArg { name: None, value: y }];
        let g = match g { Some(v) if two.is_some() => { ea.push(EvalArg { name: None, value: v }); None } g => g };
        for a in args.iter().skip(1) {
            if a.name.as_deref() == Some("data") { continue; }
            // by position only the data frame can follow; the distribution of
            // ks.test(y ~ 1, "pnorm") does so too
            if a.name.is_none() && (fname != "ks.test" || matches!(a.value, Expr::Symbol(_))) { continue; }
            ea.push(EvalArg { name: a.name.clone(), value: self.eval_in(&a.value, env)? });
        }
        let mut said = fmt_expr(lhs);
        if let Some(g) = group { said += &format!("{}{}", if blocked || fname == "oneway.test" || two.is_some() { " and " } else { " by " }, fmt_expr(g)); }
        if let Some(b) = block { said += &format!(" and {}", fmt_expr(b)); }
        ea.push(data_name(said));
        if let Some(g) = g { ea.push(hidden(".group", g)); }
        if let Some(b) = b { ea.push(hidden(".block", b)); }
        let f = self.eval_in(func, env)?;
        self.call_fn(&f, &ea, env)
    }
}
