//! `tapply`, `aggregate`, `by` and `rowsum` on the grouping block
//! (`crate::group`): R's grouping rules, R's result shapes, and FUN
//! computed by the accumulation block when it is one of R's reducers.

use crate::group::{group_rows, Groups, Reducer};

use r2_types::*;
use std::sync::Arc;

fn rt(msg: impl Into<String>) -> R2Err { R2Err { msg: msg.into(), kind: ErrKind::Runtime } }

/// Named argument `name`, else the `pos`-th unnamed one.
fn arg(a: &[EvalArg], name: &str, pos: usize) -> Option<RVal> {
    a.iter().find(|x| x.name.as_deref() == Some(name)).map(|x| x.value.clone())
        .or_else(|| a.iter().filter(|x| x.name.is_none()).nth(pos).map(|x| x.value.clone()))
}

/// The named arguments that are not the function's own: they go to FUN.
fn extras(a: &[EvalArg], own: &[&str]) -> Vec<EvalArg> {
    a.iter().filter(|x| x.name.as_deref().is_some_and(|n| !own.contains(&n) && !n.starts_with('_'))).cloned().collect()
}

/// Grouping variables: the elements of a list (or data frame), else one.
fn group_vars(v: &RVal) -> (Vec<RVal>, Vec<Option<Arc<str>>>) {
    match v {
        RVal::List(items, _) => (items.iter().map(|(_, x)| x.clone()).collect(), items.iter().map(|(n, _)| n.clone()).collect()),
        RVal::DataFrame(df) => (df.columns.iter().map(|(_, c)| c.clone()).collect(), df.columns.iter().map(|(n, _)| Some(n.clone())).collect()),
        other => (vec![other.clone()], vec![None]),
    }
}

fn groups_of(v: &RVal) -> Result<(Groups, Vec<Option<Arc<str>>>), R2Err> {
    let (vars, names) = group_vars(v);
    Ok((group_rows(&vars).map_err(rt)?, names))
}

/// FUN on each present group of `x`: the reducer block when FUN is one of
/// R's reducers (extra arguments: only na.rm), else an R call per group.
fn per_group<C: EngineCtx + ?Sized>(ctx: &mut C, func: &RVal, extra: &[EvalArg], x: &RVal, g: &Groups, env: &EnvRef)
    -> Result<Vec<RVal>, R2Err> {
    let int_in = matches!(x, RVal::Integer(..) | RVal::Logical(..));
    let vals = x.as_reals()?;
    if let Some(r) = Reducer::of(func) {
        if extra.iter().all(|e| e.name.as_deref() == Some("na.rm")) {
            let na_rm = extra.first().and_then(|e| e.value.scalar_f64().ok().flatten()).is_some_and(|v| v != 0.0);
            let int_out = r.integer_result(int_in);
            return Ok((0..g.len()).map(|k| {
                let gv: Vec<Real> = g.rows_of(k).iter().map(|&i| vals[i]).collect();
                let v = r.apply(&gv, na_rm);
                if int_out { RVal::Integer(vec![v.map(|f| f as i32)].into(), Attrs::default()) } else { RVal::Numeric(vec![v].into(), Attrs::default()) }
            }).collect());
        }
    }
    (0..g.len()).map(|k| {
        let sub = take(x, g.rows_of(k));
        let mut args = vec![EvalArg { name: None, value: sub }];
        args.extend(extra.iter().cloned());
        ctx.ctx_call_fn(func, &args, env)
    }).collect()
}

/// Scalars to one vector (integer if all are), else None.
fn simplify(vals: &[RVal]) -> Option<RVal> {
    let scalar = |v: &RVal| matches!(v, RVal::Numeric(x, _) if x.len() == 1) || matches!(v, RVal::Integer(x, _) if x.len() == 1)
        || matches!(v, RVal::Logical(x, _) if x.len() == 1 && x[0].is_none());
    if !vals.iter().all(scalar) { return None; }
    if vals.iter().all(|v| matches!(v, RVal::Integer(..) | RVal::Logical(..))) {
        let iv: Vec<Option<i32>> = vals.iter().map(|v| match v { RVal::Integer(x, _) => x[0], _ => None }).collect();
        return Some(RVal::Integer(iv.into(), Attrs::default()));
    }
    let nv: Vec<Real> = vals.iter().map(|v| match v { RVal::Numeric(x, _) => x[0], RVal::Integer(x, _) => x[0].map(f64::from), _ => None }).collect();
    Some(RVal::Numeric(nv.into(), Attrs::default()))
}

/// `tapply(X, INDEX, FUN, ...)`: one factor gives a vector over all its
/// levels (an empty level is NA), two give a matrix with dimnames.
pub fn bi_tapply<C: EngineCtx + ?Sized>(ctx: &mut C, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = arg(a, "X", 0).ok_or_else(|| rt("argument \"X\" is missing, with no default"))?;
    let index = arg(a, "INDEX", 1).ok_or_else(|| rt("argument \"INDEX\" is missing, with no default"))?;
    let func = arg(a, "FUN", 2).ok_or_else(|| rt("tapply: FUN = NULL is not supported"))?;
    let (g, _) = groups_of(&index)?;
    if g.factors.len() > 2 { return Err(rt("tapply: more than two grouping factors is not supported yet")); }
    let res = per_group(ctx, &func, &extras(a, &["X", "INDEX", "FUN", "simplify", "default"]), &x, &g, env)?;
    // spread the present groups over the full level grid
    let mut cells: Vec<RVal> = vec![RVal::Logical(vec![None].into(), Attrs::default()); g.grid() as usize];
    for (k, r) in res.into_iter().enumerate() { cells[g.keys[k] as usize] = r; }
    let levels: Vec<Vec<Arc<str>>> = g.factors.iter().map(|f| f.levels.clone()).collect();
    let Some(v) = simplify(&cells) else {
        if levels.len() == 2 { return Err(rt("tapply: non-scalar results over two factors are not supported yet")); }
        return Ok(RVal::list(levels[0].iter().cloned().map(Some).zip(cells).collect()));
    };
    if levels.len() == 1 {
        return Ok(match v {
            RVal::Numeric(x, _) => RVal::Numeric(x, Attrs { names: Some(levels[0].clone()), ..Default::default() }),
            RVal::Integer(x, _) => RVal::Integer(x, Attrs { names: Some(levels[0].clone()), ..Default::default() }),
            other => other,
        });
    }
    let data: Vec<f64> = v.as_reals()?.into_iter().map(|z| z.unwrap_or(f64::NAN)).collect();
    let mut m = Matrix::new(data, levels[0].len(), levels[1].len());
    m.row_names = Some(levels[0].clone());
    m.col_names = Some(levels[1].clone());
    Ok(RVal::Matrix(m))
}

/// The core of `aggregate` (both forms): one row per present group in R's
/// order, the grouping columns in their own type, then one column per
/// value column.
pub fn aggregate_core<C: EngineCtx + ?Sized>(ctx: &mut C, values: &[(Arc<str>, RVal)], by: &[(Arc<str>, RVal)],
    func: &RVal, extra: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let vars: Vec<RVal> = by.iter().map(|(_, v)| v.clone()).collect();
    let g = group_rows(&vars).map_err(rt)?;
    let mut cols: Vec<(Arc<str>, RVal)> = by.iter().map(|(n, v)| (n.clone(), take(v, &g.first_row))).collect();
    for (name, x) in values {
        let res = per_group(ctx, func, extra, x, &g, env)?;
        let col = simplify(&res).ok_or_else(|| rt("aggregate: FUN must return one value per group here"))?;
        cols.push((name.clone(), col));
    }
    Ok(RVal::DataFrame(DataFrame { columns: cols, row_names: None }))
}

/// `aggregate(x, by, FUN, ...)`: x a vector (column "x") or a data frame;
/// by a list (names, or Group.1, Group.2, ...).
pub fn bi_aggregate<C: EngineCtx + ?Sized>(ctx: &mut C, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = arg(a, "x", 0).ok_or_else(|| rt("argument \"x\" is missing, with no default"))?;
    let by = arg(a, "by", 1).ok_or_else(|| rt("argument \"by\" is missing, with no default"))?;
    let func = arg(a, "FUN", 2).ok_or_else(|| rt("argument \"FUN\" is missing, with no default"))?;
    let (vars, names) = group_vars(&by);
    let by_cols: Vec<(Arc<str>, RVal)> = vars.into_iter().zip(names).enumerate()
        .map(|(i, (v, n))| (n.unwrap_or_else(|| Arc::from(format!("Group.{}", i + 1).as_str())), v)).collect();
    let values: Vec<(Arc<str>, RVal)> = match &x {
        RVal::DataFrame(df) => df.columns.clone(),
        other => vec![(Arc::from("x"), other.clone())],
    };
    aggregate_core(ctx, &values, &by_cols, &func, &extras(a, &["x", "by", "FUN", "simplify", "drop"]), env)
}

/// `by(data, INDICES, FUN, ...)`: FUN on each cell of the level grid
/// (data rows for a data frame), printed as R prints a "by" object.
pub fn bi_by<C: EngineCtx + ?Sized>(ctx: &mut C, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let data = arg(a, "data", 0).ok_or_else(|| rt("argument \"data\" is missing, with no default"))?;
    let index = arg(a, "INDICES", 1).ok_or_else(|| rt("argument \"INDICES\" is missing, with no default"))?;
    let func = arg(a, "FUN", 2).ok_or_else(|| rt("argument \"FUN\" is missing, with no default"))?;
    let extra = extras(a, &["data", "INDICES", "FUN", "simplify"]);
    let (g, mut names) = groups_of(&index)?;
    if names.len() == 1 && names[0].is_none() {
        names[0] = a.iter().find(|x| x.name.as_deref() == Some("_index_expr"))
            .and_then(|x| match &x.value { RVal::Character(v, _) => v.first().cloned().flatten(), _ => None })
            .or_else(|| Some(Arc::from("INDICES")));
    }
    let mut cells: Vec<Option<RVal>> = vec![None; g.grid() as usize];
    for k in 0..g.len() {
        let rows = g.rows_of(k);
        let sub = match &data {
            RVal::DataFrame(df) => RVal::DataFrame(DataFrame {
                columns: df.columns.iter().map(|(n, c)| (n.clone(), take(c, rows))).collect(),
                row_names: Some(rows.iter().map(|&i| df.row_names.as_ref().map_or_else(|| Arc::from((i + 1).to_string().as_str()), |r| r[i].clone())).collect()),
            }),
            other => take(other, rows),
        };
        let mut args = vec![EvalArg { name: None, value: sub }];
        args.extend(extra.iter().cloned());
        cells[g.keys[k] as usize] = Some(ctx.ctx_call_fn(&func, &args, env)?);
    }
    let dash = format!("{} \n", "-".repeat(60));
    let mut report = String::new();
    let mut fields = std::collections::HashMap::new();
    for (key, cell) in cells.into_iter().enumerate() {
        if key > 0 { report.push_str(&dash); }
        let codes = g.codes_of(key as u64);
        for (vi, f) in g.factors.iter().enumerate() {
            let nm = names.get(vi).cloned().flatten().unwrap_or_else(|| Arc::from(""));
            report.push_str(&format!("{}: {}\n", nm, f.levels[codes[vi] as usize]));
        }
        let v = cell.unwrap_or_else(|| RVal::Logical(vec![None].into(), Attrs::default()));
        report.push_str(&format!("{}\n", v));
        if g.factors.len() == 1 { fields.insert(g.factors[0].levels[codes[0] as usize].clone(), v); }
    }
    fields.insert(Arc::from(".report"), RVal::Character(vec![Some(Arc::from(report.as_str()))].into(), Attrs::default()));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("by"), fields }))
}

/// `rowsum(x, group, reorder = TRUE, na.rm = FALSE)`: column sums per
/// group as R's C does them (plain double, row order), groups sorted.
pub fn bi_rowsum(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let x = arg(a, "x", 0).ok_or_else(|| rt("argument \"x\" is missing, with no default"))?;
    let group = arg(a, "group", 1).ok_or_else(|| rt("argument \"group\" is missing, with no default"))?;
    let na_rm = arg(a, "na.rm", usize::MAX).and_then(|v| v.scalar_f64().ok().flatten()).is_some_and(|v| v != 0.0);
    // the columns as doubles, NA as NaN, read in place where possible
    let as_f64 = |v: &RVal| -> Result<Vec<f64>, R2Err> {
        if let RVal::Numeric(r, _) = v { let c = r.columnar(); if c.is_dense() { return Ok(c.values().to_vec()); } }
        Ok(v.as_reals()?.into_iter().map(|z| z.unwrap_or(f64::NAN)).collect())
    };
    let (cols, col_names): (Vec<Vec<f64>>, Option<Vec<Arc<str>>>) = match &x {
        RVal::Matrix(m) => ((0..m.ncol).map(|j| m.data[j * m.nrow..(j + 1) * m.nrow].to_vec()).collect(), m.col_names.clone()),
        RVal::DataFrame(df) => (df.columns.iter().map(|(_, c)| as_f64(c)).collect::<Result<_, _>>()?, Some(df.columns.iter().map(|(n, _)| n.clone()).collect())),
        other => (vec![as_f64(other)?], None),
    };
    let f = Factor::from_values(&group).ok_or_else(|| rt(format!("cannot group by {}", group.type_name())))?;
    if cols.iter().any(|c| c.len() != f.codes.len()) { return Err(rt("incorrect length for 'group'")); }
    // the groups present, in level (sorted) order
    let mut used = vec![false; f.levels.len()];
    for c in f.codes.iter().flatten() { used[*c as usize] = true; }
    let mut out_row = vec![u32::MAX; f.levels.len()];
    let mut row_names = Vec::new();
    for (l, u) in used.iter().enumerate() { if *u { out_row[l] = row_names.len() as u32; row_names.push(f.levels[l].clone()); } }
    let nr = row_names.len();
    let mut data = vec![0.0; nr * cols.len()];
    for (j, c) in cols.iter().enumerate() {
        let out = &mut data[j * nr..(j + 1) * nr];
        // plain double sums in row order, as R's C (unique.c)
        for (i, code) in f.codes.iter().enumerate() {
            if let Some(code) = code {
                let v = c[i];
                if na_rm && v.is_nan() { continue; }
                out[out_row[*code as usize] as usize] += v;
            }
        }
    }
    let mut m = Matrix::new(data, nr, cols.len());
    m.row_names = Some(row_names);
    m.col_names = col_names;
    Ok(RVal::Matrix(m))
}
