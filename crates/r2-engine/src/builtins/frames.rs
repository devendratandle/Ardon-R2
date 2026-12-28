//! data.frame, list, factor, subset, transform, names and the glm families.

use std::collections::HashMap;
use std::sync::Arc;
use r2_types::*;
use crate::{gv, gn, Engine};
use crate::err;
use crate::recycle::{is_column, repeat_to};

/// `data.frame(...)` — every argument becomes a column, EXCEPT the ones R
/// reserves to control construction.
///
/// `stringsAsFactors` is the one that matters in practice: it appears in a
/// very large share of real R scripts written before R 4.0 changed the
/// default, and treating it as data added a spurious logical column named
/// `stringsAsFactors` to the frame. Nothing errored — the frame simply had
/// one more column than the author wrote, which then propagated into every
/// `merge`, `ncol`, `names` and column loop downstream.
///
/// Character columns stay character (R >= 4.0's default);
/// `stringsAsFactors = TRUE` makes them factors. Either way the flag never
/// becomes a column. `row.names` is
/// consumed properly, and the remaining control arguments are accepted and
/// ignored so that valid R keeps working.
pub(crate) fn bi_df(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    fn is_control(n: &str) -> bool {
        matches!(n, "stringsAsFactors" | "check.names" | "check.rows" | "fix.empty.names")
    }
    let mut cols: Vec<(Arc<str>, RVal)> = Vec::with_capacity(a.len());
    let mut row_names: Option<Vec<Arc<str>>> = None;
    for (i, arg) in a.iter().enumerate() {
        match arg.name.as_deref() {
            Some(n) if is_control(n) => continue,
            Some("row.names") => {
                row_names = match &arg.value {
                    RVal::Character(v, _) => Some(v.iter()
                        .map(|s| s.clone().unwrap_or_else(|| Arc::from("NA"))).collect()),
                    RVal::Null => None,
                    // Numeric row names are legal in R and render as their
                    // digits; do it once here rather than at every use.
                    RVal::Numeric(v, _) => Some(v.iter()
                        .map(|x| Arc::from(x.map_or("NA".to_string(), |n| format!("{n}")).as_str()))
                        .collect()),
                    RVal::Integer(v, _) => Some(v.iter()
                        .map(|x| Arc::from(x.map_or("NA".to_string(), |n| format!("{n}")).as_str()))
                        .collect()),
                    _ => None,
                };
                continue;
            }
            _ => {}
        }
        let n = arg.name.clone()
            .unwrap_or_else(|| Arc::from(format!("V{}", i + 1).as_str()));
        cols.push((n, arg.value.clone()));
    }

    // Recycle short columns to the frame's row count, as R does. Without
    // this, `data.frame(k = 1:3, g = "x")` built a frame whose `nrow()`
    // said 3 while `g` held a single element — every row-wise operation
    // then read past the end of it and silently produced NA.
    //
    // R recycles only a length that divides the rows evenly; any other is an
    // error, so that no column is ever shorter than the frame.
    let lens: Vec<usize> = cols.iter().filter(|(_, c)| !matches!(c, RVal::Null)).map(|(_, c)| r2_types::rval_length(c)).collect();
    let nrow = lens.iter().copied().max().unwrap_or(0);
    if cols.iter().all(|(_, c)| is_column(c) || matches!(c, RVal::Null)) && lens.iter().any(|&n| n == 0 && nrow > 0 || n > 0 && nrow % n != 0) {
        let mut seen: Vec<usize> = Vec::new();
        for n in lens { if !seen.contains(&n) { seen.push(n); } }
        return err!(Runtime, "arguments imply differing number of rows: {}", seen.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "));
    }
    for (_, c) in cols.iter_mut() {
        let len = r2_types::rval_length(c);
        if is_column(c) && len > 0 && len < nrow && nrow % len == 0 { *c = repeat_to(c, nrow); }
    }
    // stringsAsFactors = TRUE: character columns become factors (sorted
    // levels, as factor() gives them).
    let as_factors = gn(a, "stringsAsFactors").and_then(|v| v.as_logicals().ok())
        .and_then(|v| v.first().copied().flatten()) == Some(true);
    if as_factors {
        for (_, col) in cols.iter_mut() {
            if let RVal::Character(..) = col {
                if let Some(f) = Factor::from_values(col) { *col = RVal::Factor(f); }
            }
        }
    }
    Ok(RVal::DataFrame(DataFrame { columns: cols, row_names }))
}

pub(crate) fn bi_list(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { Ok(RVal::list(a.iter().map(|x| (x.name.clone(), x.value.clone())).collect())) }

/// `list.meta(lst)` — introspect a list's per-component shape.
///
/// Returns a list with three named fields:
///   - `$kinds`: character vector of RVal-variant tags per component
///   - `$lens`: integer vector of component lengths
///   - `$total_work`: integer scalar — aggregate work across components
///   - `$homogeneous`: character scalar (`""` if mixed types) — same kind
///                    everywhere when non-empty
///
/// User code can use this to decide whether/how to parallelize over a
/// list's components, mirroring what the engine's auto-dispatch does.
/// Maps onto `r2_types::list_meta()`.
pub(crate) fn bi_list_meta(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let lst = a.first().map(|x| &x.value).ok_or_else(|| R2Err {
        msg: "list.meta: needs a list argument".into(),
        kind: ErrKind::Runtime,
    })?;
    let items = match lst {
        RVal::List(items, _) => items.clone(),
        _ => return Err(R2Err {
            msg: format!("list.meta: not a list (got {})", lst.type_name()),
            kind: ErrKind::Type,
        }),
    };
    let meta = r2_types::list_meta(&items);
    let kinds: Vec<Character> = meta.components.iter()
        .map(|c| Some(std::sync::Arc::from(c.kind))).collect();
    let lens: Vec<Integer> = meta.components.iter()
        .map(|c| Some(c.len as i32)).collect();
    let homog = match meta.homogeneous_kind {
        Some(k) => std::sync::Arc::from(k),
        None => std::sync::Arc::from(""),
    };
    let mut fields: HashMap<Arc<str>, RVal> = HashMap::new();
    fields.insert(Arc::from("kinds"),       RVal::Character(kinds.into(), Attrs::default()));
    fields.insert(Arc::from("lens"),        RVal::Integer(lens.into(), Attrs::default()));
    fields.insert(Arc::from("total_work"),  RVal::Integer(vec![Some(meta.total_work as i32)].into(), Attrs::default()));
    fields.insert(Arc::from("homogeneous"), RVal::Character(vec![Some(homog)].into(), Attrs::default()));
    Ok(RVal::list(fields.into_iter().map(|(k, v)| (Some(k), v)).collect()))
}

/// GLM family constructors. R's `glm(..., family = binomial())` calls
/// `binomial()` as a function returning a family descriptor. Engine's
/// `bi_glm` consumes either the descriptor list or the bare string
/// `"binomial"` / `"gaussian"` / `"poisson"`. Returning a tagged list
/// keeps the call path R-compatible.
pub(crate) fn make_family(name: &'static str, link: &'static str) -> RVal {
    RVal::list(vec![
        (Some(Arc::from("family")), rstr(name)),
        (Some(Arc::from("link")), rstr(link)),
        (Some(Arc::from("~class")), rstr("family")),
    ])
}
pub(crate) fn bi_binomial(_: &mut Engine, _a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { Ok(make_family("binomial", "logit")) }
pub(crate) fn bi_gaussian(_: &mut Engine, _a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { Ok(make_family("gaussian", "identity")) }
pub(crate) fn bi_poisson(_:  &mut Engine, _a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { Ok(make_family("poisson", "log")) }

/// `subset(df, mask)` — keep rows where `mask` is TRUE.
///
/// NSE form `subset(df, x > 2)` (where `x` resolves against df columns) is
/// supported: the engine pre-processor (see `Expr::Call` dispatch above)
/// evaluates the condition expression in a child env that binds the
/// data-frame's columns as variables, then passes the resulting logical
/// vector to this builtin. Compound conditions like `subset(df, x > 1 & y < 50)`
/// work too. Integration tests live in `tests/nse_subset_transform.rs`.
pub(crate) fn bi_subset(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let df = match &gv(a, 0) {
        RVal::DataFrame(df) => df.clone(),
        _ => return err!(Type, "subset() needs a data.frame"),
    };
    let mask: Vec<bool> = e.as_logicals(&gv(a, 1))?
        .into_iter().map(|x| x == Some(true)).collect();
    if mask.len() != df.nrow() {
        return err!(Runtime, "subset: mask length ({}) != nrow ({})", mask.len(), df.nrow());
    }
    // Every column by the same rows (factors keep all their levels, as
    // R's subset does), and the rows keep their names or numbers.
    let keep: Vec<usize> = mask.iter().enumerate().filter(|(_, k)| **k).map(|(i, _)| i).collect();
    // `take` keeps only names; a column keeps its class (Date, POSIXct, ...) too.
    let keep_attrs = |c: &RVal| match (c, r2_types::take(c, &keep)) {
        (RVal::Numeric(_, at), RVal::Numeric(x, t)) => RVal::Numeric(x, Attrs { names: t.names, ..at.clone() }),
        (RVal::Integer(_, at), RVal::Integer(x, t)) => RVal::Integer(x, Attrs { names: t.names, ..at.clone() }),
        (_, t) => t,
    };
    let columns = df.columns.iter().map(|(n, c)| (n.clone(), keep_attrs(c))).collect();
    let row_names = Some(keep.iter().map(|&i| match &df.row_names {
        Some(r) => r[i].clone(),
        None => Arc::from((i + 1).to_string()),
    }).collect());
    Ok(RVal::DataFrame(DataFrame { columns, row_names }))
}

/// `transform(df, name = expr)` — append/overwrite named columns.
///
/// NSE form `transform(df, z = x + y)` is supported: the engine
/// pre-processor evaluates each `name = expr` value in a child env binding
/// df columns, so `x` and `y` resolve to the data-frame's columns rather
/// than the global env. Integration tests in `tests/nse_subset_transform.rs`.
pub(crate) fn bi_transform(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let mut df = match &gv(a, 0) {
        RVal::DataFrame(df) => df.clone(),
        _ => return err!(Type, "transform() needs a data.frame"),
    };
    for arg in a.iter().skip(1) {
        let name = match &arg.name {
            Some(n) => n.clone(),
            None => continue, // unnamed extras ignored
        };
        // Replace if column already exists, else append.
        if let Some(pos) = df.columns.iter().position(|(n, _)| n == &name) {
            df.columns[pos] = (name, arg.value.clone());
        } else {
            df.columns.push((name, arg.value.clone()));
        }
    }
    Ok(RVal::DataFrame(df))
}
pub(crate) fn bi_factor(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let x = gv(a, 0);
    let ordered = matches!(&x, RVal::Factor(f) if f.ordered);
    // Default levels of a plain vector: code straight from the values (one
    // pass over the data, labels formatted once per distinct value).
    let fast = if gn(a, "levels").is_none() && !matches!(x, RVal::Factor(_)) { Factor::from_values(&x) } else { None };
    let mut f = match fast { Some(f) => f, None => {
    let Some((labels, default_levels)) = factor_labels(&x) else {
        return err!(Type, "factor() not supported for {}", x.type_name());
    };
    // An explicit `levels = c(...)` fixes both the set and the order (so the
    // integer codes follow it); values outside it become NA. Without it the
    // levels are R's default: sorted unique values, or for a factor its
    // levels in use, in their order.
    let levels: Vec<Arc<str>> = match (gn(a, "levels"), &x) {
        (Some(lv), _) => {
            let Some((given, _)) = factor_labels(&lv) else {
                return err!(Type, "factor(): invalid 'levels' of type {}", lv.type_name());
            };
            let given: Vec<Arc<str>> = given.into_iter().flatten().collect(); // exclude = NA
            let mut seen = std::collections::HashSet::new();
            if let Some(i) = given.iter().position(|l| !seen.insert(l.clone())) {
                return err!(Runtime, "factor level [{}] is duplicated", i + 1);
            }
            given
        }
        (None, RVal::Factor(f)) => f.drop_unused().levels,
        (None, _) => default_levels,
    };
    Factor::with_levels(&labels, levels, ordered)
    } };
    if let Some(o) = gn(a, "ordered").and_then(|v| v.as_logicals().ok()).and_then(|v| v.first().copied().flatten()) {
        f.ordered = o;
    }
    // `labels =` renames the levels: one label per level, or a single
    // prefix numbered 1..k. Levels given the same label merge (R >= 3.4).
    if let Some(lab) = gn(a, "labels") {
        let given: Vec<Arc<str>> = factor_labels(&lab).map(|(l, _)| l.into_iter().flatten().collect()).unwrap_or_default();
        let k = f.levels.len();
        let names: Vec<Arc<str>> = if given.len() == k { given }
            else if given.len() == 1 && k > 1 { (1..=k).map(|i| Arc::from(format!("{}{}", given[0], i).as_str())).collect() }
            else { return err!(Runtime, "invalid 'labels'; length {} should be 1 or {}", given.len(), k) };
        let mut merged: Vec<Arc<str>> = Vec::new();
        let remap: Vec<u32> = names.iter().map(|n| match merged.iter().position(|m| m == n) {
            Some(p) => p as u32,
            None => { merged.push(n.clone()); merged.len() as u32 - 1 }
        }).collect();
        f.codes = f.codes.iter().map(|c| c.map(|c| remap[c as usize])).collect();
        f.levels = merged;
    }
    Ok(RVal::Factor(f))
}
pub(crate) fn bi_names(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    match &gv(a,0) {
        RVal::TypeInstance(i) if super::attrs::is_result_object(e, i) =>
            Ok(RVal::Character(super::attrs::field_names(i).into_iter().map(Some).collect(), Attrs::default())),
        RVal::DataFrame(df) => Ok(RVal::Character(df.columns.iter().map(|(n,_)| Some(n.clone())).collect(), Attrs::default())),
        // Named list: R returns the names, with "" for any unnamed element,
        // or NULL if the list has no names at all.
        RVal::List(items, _) => {
            if items.iter().all(|(n,_)| n.is_none()) { return Ok(RVal::Null); }
            Ok(RVal::Character(
                items.iter().map(|(n,_)| Some(n.clone().unwrap_or_else(|| std::sync::Arc::from("")))).collect(),
                Attrs::default(),
            ))
        }
        // Atomic vectors carry names in their Attrs (set via `names(v)<-`).
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Character(_, at) | RVal::Logical(_, at) => {
            match &at.names {
                Some(ns) => Ok(RVal::Character(ns.iter().map(|n| Some(n.clone())).collect(), Attrs::default())),
                None => Ok(RVal::Null),
            }
        }
        _ => Ok(RVal::Null),
    }
}
