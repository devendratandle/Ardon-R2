//! The formula interface of the model and summary functions:
//! `lm(y ~ x, data = df)`, `aggregate(y ~ g, df, FUN)`, `boxplot(y ~ g,
//! df)`, `rf(y ~ ., df)`. The call is intercepted before its arguments
//! are evaluated so the formula's bare names resolve as the data frame's
//! columns; the functions themselves then receive plain values.

#![allow(clippy::all)]
use std::sync::Arc;
use r2_types::*;
use crate::Engine;
use crate::err;
use crate::formula::{expand_dot, fmt_expr, is_dot, names_in, split_error_term, split_random_effects};

impl Engine {
    /// `Ok(None)` when the first argument is not a formula or no data frame
    /// is given — the formula is then evaluated normally against the
    /// calling scope.
    pub(crate) fn formula_call(&mut self, fname: &str, func: &Expr, args: &[CallArg],
                               env: &EnvRef) -> Result<Option<RVal>, R2Err> {
        let Some(first_arg) = args.first() else { return Ok(None) };
        // The formula written in the call, or one held in a variable
        // (`f <- y ~ g; lm(f, df)`): its expression is read from the value.
        let stored: Arc<Expr>;
        let tilde: &Expr = match &first_arg.value {
            e @ Expr::Binary { op: BinOp::Tilde, .. } => e,
            Expr::Symbol(s) => {
                let Some(e) = env.lookup(s).or_else(|| self.global_env.lookup(s)).and_then(|v| formula_expr(&v)) else { return Ok(None) };
                stored = e;
                &stored
            }
            // `lm(make_formula(), data = df)`, `lm(fs$one, data = df)`: with
            // `data =` the first argument is a formula, so its value is one
            e @ (Expr::Call { .. } | Expr::Dollar { .. } | Expr::DblIndex { .. })
                if args.iter().any(|a| a.name.as_deref() == Some("data")) && fname != "boxplot" => {
                let Some(e) = formula_expr(&self.eval_in(e, env)?) else {
                    return err!(Type, "{}(): the first argument is not a formula", fname);
                };
                stored = e;
                &stored
            }
            _ => return Ok(None),
        };
        let Expr::Binary { op: BinOp::Tilde, lhs, rhs } = tilde else { return Ok(None) };
        // glm's second argument is `family`: `glm(y ~ x, poisson, df)`
        let named_family: Vec<CallArg>;
        let args = match args.iter().skip(1).position(|a| a.name.is_none()) {
            Some(k) if fname == "glm" && !args.iter().any(|a| a.name.as_deref() == Some("family"))
                && (args.iter().skip(k + 2).any(|a| a.name.is_none()) || args.iter().any(|a| a.name.as_deref() == Some("data"))) => {
                let mut v = args.to_vec();
                v[k + 1].name = Some(Arc::from("family"));
                named_family = v;
                &named_family[..]
            }
            _ => args,
        };
        // Find the data frame: `data=` by name, else R's positional
        // convention — the first UNNAMED argument after the formula (so
        // `lm(y ~ x, df)` works like `lm(y ~ x, data=df)`).
        let data_arg = args.iter().find(|a| a.name.as_ref().map(|n| n.as_ref()) == Some("data"))
            .or_else(|| args.iter().skip(1).find(|a| a.name.is_none()));
        let mut df = match data_arg {
            Some(d) => match self.eval_in(&d.value, env)? { RVal::DataFrame(df) => df, _ => return Ok(None) },
            None if fname == "aggregate" => self.formula_variables(tilde, env)?,
            None => return Ok(None),
        };
        // A formula built by a function may read that function's variables,
        // which are gone by now: refuse, never read another of the same name.
        if let Expr::Call { func: maker, .. } = &first_arg.value {
            let here = matches!(maker.as_ref(), Expr::Symbol(s) if matches!(s.as_ref(), "as.formula" | "formula" | "reformulate"));
            let mut used = Vec::new();
            names_in(tilde, &mut used);
            if let Some(n) = used.iter().find(|n| !here && !matches!(n.as_ref(), "." | "pi" | "T" | "F") && df.get_col(n).is_none()) {
                return err!(Runtime, "{}(): '{}' in the formula made by {}() is not a column of the data; add it to the data", fname, n, fmt_expr(maker));
            }
        }
        // `subset =`, in the terms of the data: the rows it is TRUE for
        let subset = args.iter().find(|a| a.name.as_deref() == Some("subset")).map(|a| a.value.clone());
        let rest: Vec<CallArg>;
        let args = match subset {
            Some(e) => {
                df = self.rows_where(df, &e, env)?;
                rest = args.iter().filter(|a| a.name.as_deref() != Some("subset")).cloned().collect();
                &rest[..]
            }
            None => args,
        };
        let df = &df;

        // `.` is every column the other side does not name. The tree
        // functions take a lone dot as a numeric matrix.
        let trees = matches!(fname, "rpart" | "rf" | "gbm" | "cv");
        let others = |side: &Expr| {
            let mut used = Vec::new();
            names_in(side, &mut used);
            df.columns.iter().map(|(n, _)| n.clone()).filter(|n| !used.contains(n)).collect::<Vec<_>>()
        };
        let whole = if trees && is_dot(rhs) { None } else { expand_dot(rhs, &sum_of(&others(lhs))) };
        let rhs = whole.as_ref().unwrap_or(rhs);
        // `aggregate(. ~ g, df, mean)`: every other column is a response
        let bound = (fname == "aggregate" && is_dot(lhs)).then(|| Expr::Call {
            func: Box::new(Expr::Symbol(Arc::from("cbind"))),
            args: others(rhs).into_iter().map(|n| CallArg { name: None, value: Expr::Symbol(n) }).collect(),
        });
        let lhs = bound.as_ref().unwrap_or(lhs);

        if fname == "aggregate" {
            return self.aggregate_formula(lhs, rhs, df, args, env).map(Some);
        }
        if fname == "boxplot" {
            if let Some(v) = self.boxplot_formula(lhs, rhs, df, args, env)? {
                return Ok(Some(v));
            }
        }
        if fname == "wilcox.test" {
            return self.two_groups_call(func, lhs, rhs, df, args, env).map(Some);
        }
        let v = if is_dot(rhs) {
            self.dot_formula_call(func, lhs, df, args, env)?
        } else {
            self.named_formula_call(func, lhs, rhs, df, args, env)?
        };
        Ok(Some(v))
    }

    /// The variables a formula names, as a data frame: `aggregate(y ~ g, FUN = mean)`.
    fn formula_variables(&mut self, tilde: &Expr, env: &EnvRef) -> Result<DataFrame, R2Err> {
        let mut used = Vec::new();
        names_in(tilde, &mut used);
        let mut columns: Vec<(Arc<str>, RVal)> = Vec::new();
        for n in used {
            if columns.iter().any(|(c, _)| *c == n) { continue; }
            let v = self.eval_in(&Expr::Symbol(n.clone()), env)?;
            if crate::recycle::is_column(&v) { columns.push((n, v)); }
        }
        Ok(DataFrame { columns, row_names: None })
    }

    /// `test(y ~ g, data = df)` for a two-sample test: the values of `y` in
    /// the first level of `g` become `x`, those in the second `y`, as R's
    /// formula methods split them. The other arguments pass through.
    fn two_groups_call(&mut self, func: &Expr, lhs: &Expr, rhs: &Expr, df: &DataFrame, args: &[CallArg],
                       env: &EnvRef) -> Result<RVal, R2Err> {
        let first = |v: RVal| match v { RVal::List(items, _) if !items.is_empty() => items[0].1.clone(), other => other };
        let y = first(self.resolve_formula_term(lhs, df, env)?);
        let g = first(self.resolve_formula_term(rhs, df, env)?);
        let Some(f) = Factor::from_values(&g) else {
            return Err(R2Err { msg: "the grouping term must be a factor, text or numbers".into(), kind: ErrKind::Runtime });
        };
        if f.levels.len() != 2 {
            return Err(R2Err { msg: "grouping factor must have exactly 2 levels".into(), kind: ErrKind::Runtime });
        }
        let values = self.as_reals(&y)?;
        let group = |k: u32| RVal::Numeric(values.iter().zip(&f.codes).filter(|(_, c)| **c == Some(k)).map(|(v, _)| *v).collect(), Attrs::default());
        let mut ea = vec![EvalArg { name: None, value: group(0) }, EvalArg { name: Some(Arc::from("y")), value: group(1) }];
        for a in args.iter().skip(1) {
            if a.name.as_deref() == Some("data") || a.name.is_none() { continue; }
            ea.push(EvalArg { name: a.name.clone(), value: self.eval_in(&a.value, env)? });
        }
        let f = self.eval_in(func, env)?;
        self.call_fn(&f, &ea, env)
    }

    /// aggregate(cbind(y1, y2) ~ g1 + g2, data = df, FUN = ...) — any
    /// number of response columns and grouping factors. The formula is
    /// purely an input adapter (formula_frame); the split-apply math (FUN
    /// per group) is the same as the non-formula call.
    fn aggregate_formula(&mut self, lhs: &Expr, rhs: &Expr, df: &DataFrame, args: &[CallArg],
                         env: &EnvRef) -> Result<RVal, R2Err> {
        let (responses, groups) = self.formula_frame(lhs, rhs, df, env)?;
        if groups.is_empty() {
            return Err(R2Err { msg: "aggregate(): formula needs at least one grouping factor on the RHS".into(), kind: ErrKind::Runtime });
        }
        if responses.is_empty() {
            return Err(R2Err { msg: "aggregate(): formula needs at least one response on the LHS".into(), kind: ErrKind::Runtime });
        }
        // Resolve FUN: named FUN=, else the next positional argument after
        // the formula and, when `data` was given by position, after it too.
        let skip = if args.iter().any(|a| a.name.as_deref() == Some("data")) { 0 } else { 1 };
        let fun_expr = args.iter().find(|a| a.name.as_deref() == Some("FUN"))
            .or_else(|| args.iter().skip(1).filter(|a| a.name.is_none()).nth(skip))
            .map(|a| &a.value);
        let f = match fun_expr {
            Some(e) => self.eval_in(e, env)?,
            None => return Err(R2Err { msg: "aggregate(): FUN is required".into(), kind: ErrKind::Runtime }),
        };
        // Extra named arguments go to FUN (e.g. na.rm = TRUE).
        let mut extra = Vec::new();
        for a in args.iter().skip(1) {
            if let Some(n) = &a.name {
                if !matches!(n.as_ref(), "data" | "FUN" | "subset" | "na.action") {
                    extra.push(EvalArg { name: Some(n.clone()), value: self.eval_in(&a.value, env)? });
                }
            }
        }
        // na.action = na.omit: a row with an NA (or NaN) in any response or
        // grouping column leaves the model frame first.
        let elem_na = r2_types::na::is_na_at;
        let n = groups.first().map_or(0, |(_, v)| rval_length(v));
        let keep: Vec<usize> = (0..n).filter(|&i| !responses.iter().chain(groups.iter()).any(|(_, v)| elem_na(v, i))).collect();
        let trim = |cols: &[(Arc<str>, RVal)]| -> Vec<(Arc<str>, RVal)> {
            if keep.len() == n { cols.to_vec() } else { cols.iter().map(|(k, v)| (k.clone(), r2_types::take(v, &keep))).collect() }
        };
        let (responses, groups) = (trim(&responses), trim(&groups));
        // The same grouping block and core as aggregate(x, by, FUN).
        r2_data::grouped::aggregate_core(self, &responses, &groups, &f, &extra, env)
    }

    /// boxplot(y ~ g, data = df): split the response by the grouping column
    /// and hand one named vector per group to the graphics boxplot (its
    /// multi-group form). `None` unless there is exactly one response and
    /// one group; other shapes take the general formula path.
    fn boxplot_formula(&mut self, lhs: &Expr, rhs: &Expr, df: &DataFrame, args: &[CallArg],
                       env: &EnvRef) -> Result<Option<RVal>, R2Err> {
        let (responses, groups) = self.formula_frame(lhs, rhs, df, env)?;
        if responses.len() != 1 || groups.len() != 1 { return Ok(None); }
        let y = self.as_reals(&responses[0].1)?;
        // Boxes in level order of as.factor(g) — R's split(y, g): numbers
        // sort numerically, a factor keeps its order and its empty levels
        // (an empty slot), NA rows are dropped.
        let Some(g) = Factor::from_values(&groups[0].1) else {
            return err!(Type, "boxplot: cannot group by {}", groups[0].1.type_name());
        };
        let mut by_level: Vec<Vec<Real>> = vec![Vec::new(); g.levels.len()];
        for (yi, c) in y.iter().zip(g.codes.iter()) {
            if let Some(c) = c { by_level[*c as usize].push(*yi); }
        }
        let mut ea: Vec<EvalArg> = g.levels.into_iter().zip(by_level)
            .map(|(lvl, vals)| EvalArg { name: Some(lvl), value: RVal::Numeric(vals.into(), Attrs::default()) })
            .collect();
        // Carry styling args (main/col/…), skip formula + data.
        for arg in args.iter().skip(1) {
            if arg.name.as_deref() == Some("data") { continue; }
            if arg.name.is_some() {
                ea.push(EvalArg { name: arg.name.clone(), value: self.eval_in(&arg.value, env)? });
            }
        }
        self.call_fn(&RVal::BuiltinFn(Arc::from("boxplot")), &ea, env).map(Some)
    }

    /// `y ~ .` for the tree functions: y is the LHS column, the predictors
    /// every OTHER numeric column, passed as (x, y).
    fn dot_formula_call(&mut self, func: &Expr, lhs: &Expr, df: &DataFrame,
                        args: &[CallArg], env: &EnvRef) -> Result<RVal, R2Err> {
        let lhs_name = match lhs {
            Expr::Symbol(s) => s.clone(),
            _ => return err!(Runtime, "formula LHS must be a column name"),
        };
        let y_col = df.get_col(&lhs_name).ok_or(R2Err{msg:format!("column '{}' not found", lhs_name),kind:ErrKind::Runtime})?;

        // Build x matrix from all OTHER numeric columns
        let nrow = df.nrow();
        let mut x_data = Vec::new();
        let mut x_names = Vec::new();
        let mut ncol = 0;
        for (cn, cv) in &df.columns {
            if cn.as_ref() == lhs_name.as_ref() { continue; }
            if let Ok(vals) = self.as_reals(cv) {
                let nums: Vec<f64> = vals.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
                if nums.len() == nrow { x_data.extend(nums); x_names.push(cn.clone()); ncol += 1; }
            }
        }
        let mut mat = Matrix::new(x_data, nrow, ncol);
        mat.col_names = Some(x_names);
        let x_mat = RVal::Matrix(mat);

        let f = self.eval_in(func, env)?;
        // For ML functions: pass (x_matrix, y_vector, ...other args)
        let mut ea = vec![
            EvalArg { name: None, value: x_mat },
            EvalArg { name: None, value: y_col.clone() },
        ];
        for a in args.iter().skip(1) {
            if a.name.as_ref().map(|n| n.as_ref()) != Some("data") {
                ea.push(EvalArg { name: a.name.clone(), value: self.eval_in(&a.value, env)? });
            }
        }
        self.call_fn(&f, &ea, env)
    }

    /// Named columns, resolved against the frame. Phase R.S.1 splits out
    /// any Error(...) stratum first so it is not treated as a predictor;
    /// Phase R.S.3 then splits out (1|group) random-effect terms, so
    /// lmer-style formulas like y ~ x + (1|subject) work cleanly.
    fn named_formula_call(&mut self, func: &Expr, lhs: &Expr, rhs: &Expr, df: &DataFrame,
                          args: &[CallArg], env: &EnvRef) -> Result<RVal, R2Err> {
        let (rhs_no_err, error_stratum_expr) = split_error_term(rhs);
        let (rhs_fixed, random_grouping_exprs) = split_random_effects(&rhs_no_err);
        let lhs_val = self.resolve_formula_term(lhs, df, env)?;
        let rhs_val = self.resolve_fixed_terms(&rhs_fixed, df, env)?;
        let mut formula_items = vec![
            (Some(Arc::from("~lhs")), lhs_val),
            (Some(Arc::from("~rhs")), rhs_val),
            (Some(Arc::from("~class")), rstr("formula")),
            (Some(Arc::from("~expr")), written(lhs, rhs)),
        ];
        if let Some(stratum_expr) = error_stratum_expr {
            // `~error`: the outer stratum (one-way repeated measures).
            // `~error_terms`: Error()'s full expansion, `subject/B` being
            // `subject + subject:B`, for the multi-stratum (split-plot) fit.
            let outer = crate::formula::unwrap_nested_error(stratum_expr.clone());
            let stratum_val = self.resolve_formula_term(&outer, df, env)?;
            formula_items.push((Some(Arc::from("~error")), stratum_val));
            let terms_val = self.resolve_model_terms(&stratum_expr, df, env)?;
            formula_items.push((Some(Arc::from("~error_terms")), terms_val));
        }
        for group_expr in &random_grouping_exprs {
            let group_val = self.resolve_formula_term(group_expr, df, env)?;
            formula_items.push((Some(Arc::from("~random_intercept")), group_val));
        }
        let formula = RVal::list(formula_items);
        let f = self.eval_in(func, env)?;
        let mut ea = vec![EvalArg { name: None, value: formula }];
        for a in args.iter().skip(1) {
            ea.push(EvalArg { name: a.name.clone(), value: self.eval_in(&a.value, env)? });
        }
        // Capture original call for `$call` field on the fitted-model
        // TypeInstance (lm/glm/aov use it).
        ea.push(call_text_arg(func, args));
        self.call_fn(&f, &ea, env)
    }
}

impl Engine {
    /// The right side of a model, random and error terms taken out: named
    /// columns read from `df`, for a fit and for `predict(newdata)` alike.
    pub(crate) fn resolve_fixed_terms(&mut self, rhs: &Expr, df: &DataFrame, env: &EnvRef) -> Result<RVal, R2Err> {
        if matches!(rhs, Expr::NullLit) { return Ok(RVal::Null); }
        Ok(match self.resolve_formula_term(rhs, df, env)? {
            // a single expression term (`y ~ factor(cyl)`) is named as written
            v @ (RVal::Numeric(..) | RVal::Integer(..) | RVal::Factor(..) | RVal::Character(..) | RVal::Logical(..)) =>
                RVal::list(vec![(Some(Arc::from(fmt_expr(rhs).as_str())), v)]),
            other => other,
        })
    }

    /// The rows of `df` where `cond`, read among its columns, is TRUE. NA is
    /// not TRUE, so its row is left out, as in R's model frame.
    fn rows_where(&mut self, df: DataFrame, cond: &Expr, env: &EnvRef) -> Result<DataFrame, R2Err> {
        let scope = Env::new_child(env.clone(), Some(".formula.env"));
        for (n, v) in &df.columns { scope.set(n.clone(), v.clone()); }
        let n = df.nrow();
        let at: Vec<usize> = match self.eval_in(cond, &scope)? {
            RVal::Null => return Ok(df),
            RVal::Logical(mask, _) => na::mask_positions(&mask.iter().copied().collect::<Vec<_>>(), n).into_iter().filter(|&i| i < n).collect(),
            other => self.as_reals(&other)?.into_iter().flatten().filter(|k| *k >= 1.0 && *k <= n as f64).map(|k| k as usize - 1).collect(),
        };
        let name = |i: usize| df.row_names.as_ref().and_then(|r| r.get(i).cloned()).unwrap_or_else(|| Arc::from((i + 1).to_string()));
        Ok(DataFrame {
            row_names: Some(at.iter().map(|&i| name(i)).collect()),
            columns: df.columns.iter().map(|(k, v)| (k.clone(), take_classed(v, &at))).collect(),
        })
    }
}

/// The formula as an expression, kept beside its columns so a model can be
/// evaluated again on other data.
fn written(lhs: &Expr, rhs: &Expr) -> RVal {
    RVal::Lang(Arc::new(Expr::Binary { op: BinOp::Tilde, lhs: Box::new(lhs.clone()), rhs: Box::new(rhs.clone()) }))
}

/// `a + b + c`, what `.` stood for.
fn sum_of(names: &[Arc<str>]) -> Expr {
    names.iter().map(|n| Expr::Symbol(n.clone()))
        .reduce(|l, r| Expr::Binary { op: BinOp::Add, lhs: Box::new(l), rhs: Box::new(r) })
        .unwrap_or(Expr::NullLit)
}

/// The call as written, deparsed, passed as `_call` so a fitted model can
/// report it in `$call`.
fn call_text_arg(func: &Expr, args: &[CallArg]) -> EvalArg {
    let call = Expr::Call { func: Box::new(func.clone()), args: args.to_vec() };
    EvalArg { name: Some(Arc::from("_call")), value: rstr(&fmt_expr(&call)) }
}

/// The expression of a formula value: an unevaluated `y ~ x` (`RVal::Lang`)
/// or a resolved formula list that kept its expression under `~expr`.
pub(crate) fn formula_expr(v: &RVal) -> Option<Arc<Expr>> {
    match v {
        RVal::Lang(e) if matches!(e.as_ref(), Expr::Binary { op: BinOp::Tilde, .. }) => Some(e.clone()),
        RVal::List(items, _) => items.iter().find(|(n, _)| n.as_deref() == Some("~expr")).and_then(|(_, v)| formula_expr(v)),
        _ => None,
    }
}
