//! R's `Find`, `Position`, `rapply`, `Vectorize`, `sweep` and `array`.

use super::args::match_args;
use super::core::{class_names, elements, is_truthy};
use crate::Engine;
use r2_types::{Attrs, EnvRef, ErrKind, EvalArg, R2Err, RVal};
use std::sync::Arc;

fn rt(msg: impl Into<String>) -> R2Err { R2Err { msg: msg.into(), kind: ErrKind::Runtime } }

fn flag(v: Option<&RVal>, d: bool) -> bool {
    match v {
        Some(RVal::Logical(l, _)) => l.first().copied().flatten().unwrap_or(d),
        Some(v) => v.scalar_f64().ok().flatten().map(|x| x != 0.0).unwrap_or(d),
        None => d,
    }
}

/// R's match.fun: a function as is; a name looked up (a closure) or a builtin.
fn match_fun(e: &Engine, f: &RVal, env: &EnvRef) -> Result<RVal, R2Err> {
    match f {
        RVal::Closure(_) | RVal::BuiltinFn(_) => Ok(f.clone()),
        RVal::Character(v, _) if v.len() == 1 => {
            let name = v[0].clone().ok_or_else(|| rt("'FUN' is NA"))?;
            match env.lookup(&name) {
                Some(c @ (RVal::Closure(_) | RVal::BuiltinFn(_))) => Ok(c),
                _ if e.registry.resolve(&name).is_some() => Ok(RVal::BuiltinFn(name)),
                _ => Err(rt(format!("object '{name}' of mode 'function' was not found"))),
            }
        }
        _ => Err(rt("'FUN' is not a function, character or symbol")),
    }
}

fn call1(e: &mut Engine, f: &RVal, x: RVal, env: &EnvRef) -> Result<RVal, R2Err> {
    e.call_fn(f, &[EvalArg { name: None, value: x }], env)
}

/// The index (0-based) of the first (last, `right`) element where f is TRUE.
fn position_of(e: &mut Engine, a: &[EvalArg], env: &EnvRef, fname: &str) -> Result<(Option<usize>, Vec<RVal>, super::args::Matched), R2Err> {
    let m = match_args(fname, a, &["f", "x", "right", "nomatch"])?;
    let f = match_fun(e, m.get("f").ok_or_else(|| rt("argument \"f\" is missing, with no default"))?, env)?;
    let els = elements(m.get("x").unwrap_or(&RVal::Null));
    let right = flag(m.get("right"), false);
    let order: Vec<usize> = if right { (0..els.len()).rev().collect() } else { (0..els.len()).collect() };
    for i in order {
        let r = call1(e, &f, els[i].clone(), env)?;
        if is_truthy(e, &r) { return Ok((Some(i), els, m)); }
    }
    Ok((None, els, m))
}

/// `Position(f, x, right = FALSE, nomatch = NA_integer_)`.
pub(crate) fn bi_position(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let (i, _, m) = position_of(e, a, env, "Position")?;
    match i {
        Some(i) => Ok(RVal::Integer(vec![Some(i as i32 + 1)].into(), Attrs::default())),
        None => Ok(m.get("nomatch").cloned().unwrap_or(RVal::Integer(vec![None].into(), Attrs::default()))),
    }
}

/// `Find(f, x, right = FALSE, nomatch = NULL)`: the element itself.
pub(crate) fn bi_find(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let (i, els, m) = position_of(e, a, env, "Find")?;
    match i {
        Some(i) => Ok(els[i].clone()),
        None => Ok(m.get("nomatch").cloned().unwrap_or(RVal::Null)),
    }
}

/// `rapply(object, f, classes = "ANY", deflt = NULL, how = "unlist", ...)`.
pub(crate) fn bi_rapply(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("rapply", a, &["object", "f", "classes", "deflt", "how", "..."])?;
    let obj = m.get("object").cloned().ok_or_else(|| rt("argument \"object\" is missing, with no default"))?;
    if !matches!(obj, RVal::List(..)) { return Err(rt("'object' must be a list or expression")); }
    let f = match_fun(e, m.get("f").ok_or_else(|| rt("argument \"f\" is missing, with no default"))?, env)?;
    let classes: Vec<String> = match m.get("classes") {
        Some(RVal::Character(v, _)) => v.iter().flatten().map(|s| s.to_string()).collect(),
        _ => vec!["ANY".into()],
    };
    let how = match m.get("how") {
        Some(RVal::Character(v, _)) => v.first().cloned().flatten().map(|s| s.to_string()).unwrap_or_else(|| "unlist".into()),
        _ => "unlist".into(),
    };
    let how = ["unlist", "replace", "list"].into_iter().find(|h| h.starts_with(how.as_str()))
        .ok_or_else(|| rt("'arg' should be one of \"unlist\", \"replace\", \"list\""))?;
    let deflt = m.get("deflt").cloned().unwrap_or(RVal::Null);
    let dots: Vec<EvalArg> = m.dots.iter().filter(|d| d.name.as_deref() != Some("_call")).cloned().collect();
    fn walk(e: &mut Engine, v: &RVal, f: &RVal, classes: &[String], how: &str, deflt: &RVal,
            dots: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
        if let RVal::List(items, at) = v {
            if !at.classes().iter().any(|c| c.as_ref() == "data.frame") || how != "unlist" {
                let mut out = Vec::with_capacity(items.len());
                for (n, x) in items { out.push((n.clone(), walk(e, x, f, classes, how, deflt, dots, env)?)); }
                return Ok(RVal::List(out.into(), at.clone()));
            }
        }
        let cls = class_names(v);
        let hit = classes.iter().any(|c| c == "ANY" || cls.iter().any(|k| k == c));
        if hit {
            let mut args = vec![EvalArg { name: None, value: v.clone() }];
            args.extend(dots.iter().cloned());
            e.call_fn(f, &args, env)
        } else if how == "replace" { Ok(v.clone()) } else { Ok(deflt.clone()) }
    }
    let r = walk(e, &obj, &f, &classes, how, &deflt, &dots, env)?;
    if how != "unlist" { return Ok(r); }
    e.call_fn(&RVal::BuiltinFn(Arc::from("unlist")), &[EvalArg { name: None, value: r }], env)
}

/// `Vectorize(FUN, vectorize.args = <all formals>, SIMPLIFY = TRUE,
/// USE.NAMES = TRUE)`: a function that calls FUN once per element of the
/// vectorised arguments (recycled), as mapply does.
pub(crate) fn bi_vectorize(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("Vectorize", a, &["FUN", "vectorize.args", "SIMPLIFY", "USE.NAMES"])?;
    let fun = match_fun(e, m.get("FUN").ok_or_else(|| rt("argument \"FUN\" is missing, with no default"))?, env)?;
    let formals: Vec<Arc<str>> = match &fun {
        RVal::Closure(c) => c.params.iter().filter(|p| !p.dots).map(|p| p.name.clone()).collect(),
        _ => Vec::new(),
    };
    let vargs: Vec<Arc<str>> = match m.get("vectorize.args") {
        Some(RVal::Character(v, _)) => {
            let v: Vec<Arc<str>> = v.iter().flatten().cloned().collect();
            if let Some(bad) = v.iter().find(|n| !formals.contains(n)) {
                return Err(rt(format!("must specify names of formal arguments for 'vectorize' ({bad})")));
            }
            v
        }
        _ => formals.clone(),
    };
    // R returns FUN itself when there is nothing to vectorise
    if vargs.is_empty() { return Ok(fun); }
    let fenv = r2_types::Env::new_child(env.clone(), None);
    let str_vec = |v: &[Arc<str>]| RVal::Character(v.iter().map(|s| Some(s.clone())).collect::<Vec<_>>().into(), Attrs::default());
    fenv.set(Arc::from(".vectorize.FUN"), fun);
    fenv.set(Arc::from(".vectorize.formals"), str_vec(&formals));
    fenv.set(Arc::from(".vectorize.args"), str_vec(&vargs));
    fenv.set(Arc::from(".vectorize.simplify"), RVal::Logical(vec![Some(flag(m.get("SIMPLIFY"), true))].into(), Attrs::default()));
    fenv.set(Arc::from(".vectorize.usenames"), RVal::Logical(vec![Some(flag(m.get("USE.NAMES"), true))].into(), Attrs::default()));
    let src = r2_parser::Parser::parse("function(...) .vectorize_call(...)").map_err(|p| rt(format!("{p}")))?;
    e.eval_in(&src[0], &fenv)
}

/// The body of a `Vectorize`d function (reads its settings from the
/// enclosing environment that `Vectorize` made).
pub(crate) fn bi_vectorize_call(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let get = |k: &str| env.lookup(k).ok_or_else(|| rt(".vectorize_call is internal to Vectorize()"));
    let fun = get(".vectorize.FUN")?;
    let names = |v: RVal| -> Vec<Arc<str>> { match v { RVal::Character(v, _) => v.iter().flatten().cloned().collect(), _ => Vec::new() } };
    let formals = names(get(".vectorize.formals")?);
    let vargs = names(get(".vectorize.args")?);
    let simplify = matches!(get(".vectorize.simplify")?, RVal::Logical(l, _) if l.first() == Some(&Some(true)));
    let usenames = matches!(get(".vectorize.usenames")?, RVal::Logical(l, _) if l.first() == Some(&Some(true)));
    // match the call's arguments to FUN's formals: names first, then position
    let args: Vec<&EvalArg> = a.iter().filter(|x| x.name.as_deref() != Some("_call")).collect();
    let mut bound: Vec<(Arc<str>, RVal)> = Vec::new();
    let mut extra: Vec<EvalArg> = Vec::new();
    for x in args.iter().filter(|x| x.name.is_some()) {
        let n = x.name.clone().unwrap();
        if formals.contains(&n) { bound.push((n, x.value.clone())); } else { extra.push((*x).clone()); }
    }
    let free_v: Vec<Arc<str>> = formals.iter().filter(|f| !bound.iter().any(|(n, _)| n == *f)).cloned().collect();
    let mut free = free_v.iter();
    for x in args.iter().filter(|x| x.name.is_none()) {
        match free.next() {
            Some(f) => bound.push((f.clone(), x.value.clone())),
            None => extra.push((*x).clone()),
        }
    }
    let is_v = |n: &Arc<str>| vargs.contains(n);
    let vecs: Vec<(Arc<str>, Vec<RVal>)> = bound.iter().filter(|(n, _)| is_v(n)).map(|(n, v)| (n.clone(), elements(v))).collect();
    let len = vecs.iter().map(|(_, v)| v.len()).max().unwrap_or(0);
    if vecs.iter().any(|(_, v)| v.is_empty()) { return Ok(RVal::list(Vec::new())); }
    let mut results = Vec::with_capacity(len);
    for i in 0..len {
        let mut call: Vec<EvalArg> = bound.iter().map(|(n, v)| {
            let value = match vecs.iter().find(|(k, _)| k == n) { Some((_, els)) => els[i % els.len()].clone(), None => v.clone() };
            EvalArg { name: Some(n.clone()), value }
        }).collect();
        call.extend(extra.iter().cloned());
        results.push(e.call_fn(&fun, &call, env)?);
    }
    // names, as mapply: the first vectorised argument's names, or its values when character
    let nm: Option<Vec<Arc<str>>> = if !usenames { None } else {
        bound.iter().find(|(n, _)| is_v(n)).and_then(|(_, v)| match v {
            RVal::Character(xs, at) => at.names.clone().or_else(|| Some(xs.iter().map(|s| s.clone().unwrap_or_else(|| Arc::from("NA"))).collect())),
            RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) => at.names.clone(),
            RVal::List(items, _) if items.iter().any(|(n, _)| n.is_some()) =>
                Some(items.iter().map(|(n, _)| n.clone().unwrap_or_else(|| Arc::from(""))).collect()),
            _ => None,
        }).filter(|n| n.len() == len)
    };
    let scalar = |r: &RVal| matches!(r, RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..) | RVal::Character(..)) && r2_types::rval_length(r) == 1;
    if simplify && !results.is_empty() && results.iter().all(scalar) {
        let args: Vec<EvalArg> = results.into_iter().map(|r| EvalArg { name: None, value: r }).collect();
        let mut v = e.call_fn(&RVal::BuiltinFn(Arc::from("c")), &args, env)?;
        if let (Some(ns), RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at)) = (nm, &mut v) {
            at.names = Some(ns);
        }
        return Ok(v);
    }
    Ok(RVal::list(results.into_iter().enumerate().map(|(i, v)| (nm.as_ref().map(|n| n[i].clone()), v)).collect()))
}

/// `sweep(x, MARGIN, STATS, FUN = "-")` on a matrix: FUN(x, STATS spread
/// along MARGIN), one call as R makes it.
pub(crate) fn bi_sweep(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("sweep", a, &["x", "MARGIN", "STATS", "FUN", "check.margin", "..."])?;
    let x = m.get("x").cloned().ok_or_else(|| rt("argument \"x\" is missing, with no default"))?;
    let (nr, nc) = match &x {
        RVal::Matrix(mx) => (mx.nrow, mx.ncol),
        RVal::DataFrame(df) => (df.nrow(), df.ncol()),
        _ => return Err(rt("sweep() needs a matrix (arrays of other ranks are not supported yet)")),
    };
    let margin = m.get("MARGIN").and_then(|v| v.scalar_f64().ok().flatten()).ok_or_else(|| rt("argument \"MARGIN\" is missing, with no default"))? as usize;
    let stats: Vec<f64> = m.get("STATS").ok_or_else(|| rt("argument \"STATS\" is missing, with no default"))?
        .as_reals()?.into_iter().map(|z| z.unwrap_or(r2_types::na::NA_CELL)).collect();
    if stats.is_empty() { return Err(rt("'STATS' has length zero")); }
    let fun = match m.get("FUN") { Some(f) => match_fun(e, f, env)?, None => RVal::BuiltinFn(Arc::from("-")) };
    let mut data = vec![0.0; nr * nc];
    for j in 0..nc {
        for i in 0..nr {
            data[j * nr + i] = match margin { 1 => stats[i % stats.len()], 2 => stats[j % stats.len()], _ => stats[(j * nr + i) % stats.len()] };
        }
    }
    let (want, axis) = match margin { 1 => (nr, "rows"), 2 => (nc, "columns"), _ => return Err(rt("'MARGIN' must be 1 or 2 for a matrix")) };
    if stats.len() != want && flag(m.get("check.margin"), true) {
        let what = if want % stats.len() == 0 { "STATS does not recycle exactly across MARGIN" } else { "length(STATS) or dim(STATS) do not match dim(x)[MARGIN]" };
        e.warnings.push(format!("Warning: {what} ({axis})"));
    }
    let mut spread = r2_types::Matrix::new(data, nr, nc);
    if let RVal::Matrix(mx) = &x { spread.row_names = mx.row_names.clone(); spread.col_names = mx.col_names.clone(); }
    let mut args = vec![EvalArg { name: None, value: x }, EvalArg { name: None, value: RVal::Matrix(spread) }];
    args.extend(m.dots.iter().filter(|d| d.name.as_deref() != Some("_call")).cloned());
    e.call_fn(&fun, &args, env)
}

/// `array(data = NA, dim = length(data), dimnames = NULL)`: two dims give a
/// matrix; other ranks a vector carrying `dim` (data recycled to prod(dim)).
pub(crate) fn bi_array(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("array", a, &["data", "dim", "dimnames"])?;
    let data = m.get("data").cloned().unwrap_or(RVal::Logical(vec![None].into(), Attrs::default()));
    let n = r2_types::rval_length(&data);
    let dim: Vec<usize> = match m.get("dim") {
        Some(d) => d.as_reals()?.into_iter().map(|z| z.unwrap_or(0.0).max(0.0) as usize).collect(),
        None => vec![n],
    };
    if dim.is_empty() { return Err(rt("'dims' cannot be of length 0")); }
    let total: usize = dim.iter().product();
    if dim.len() == 2 {
        let mut args = vec![
            EvalArg { name: None, value: data },
            EvalArg { name: Some(Arc::from("nrow")), value: RVal::Numeric(vec![Some(dim[0] as f64)].into(), Attrs::default()) },
            EvalArg { name: Some(Arc::from("ncol")), value: RVal::Numeric(vec![Some(dim[1] as f64)].into(), Attrs::default()) },
        ];
        if let Some(dn) = m.get("dimnames") { args.push(EvalArg { name: Some(Arc::from("dimnames")), value: dn.clone() }); }
        return e.call_fn(&RVal::BuiltinFn(Arc::from("matrix")), &args, env);
    }
    let idx: Vec<usize> = if n == 0 { Vec::new() } else { (0..total).map(|i| i % n).collect() };
    let mut out = if n == 0 {
        RVal::Logical(vec![None; total].into(), Attrs::default())
    } else {
        r2_types::take(&data, &idx)
    };
    if let RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) = &mut out {
        at.names = None;
        at.dim = Some(dim);
    }
    match m.get("dimnames") { Some(names) => r2_types::with_dimnames(out, names), None => Ok(out) }
}

/// `lengths(x, use.names = TRUE)`: the length of each element of a list
/// (1 for each element of an atomic vector), keeping x's names.
pub(crate) fn bi_lengths(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("lengths", a, &["x", "use.names"])?;
    let x = m.get("x").cloned().unwrap_or(RVal::Null);
    let (items, names): (Vec<RVal>, Option<Vec<Arc<str>>>) = match &x {
        RVal::List(items, _) => (items.iter().map(|(_, v)| v.clone()).collect(),
            items.iter().any(|(n, _)| n.is_some()).then(|| items.iter().map(|(n, _)| n.clone().unwrap_or_else(|| Arc::from(""))).collect())),
        RVal::DataFrame(df) => (df.columns.iter().map(|(_, c)| c.clone()).collect(), Some(df.columns.iter().map(|(n, _)| n.clone()).collect())),
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => (elements(&x), at.names.clone()),
        other => (elements(other), None),
    };
    let mut out = Vec::with_capacity(items.len());
    for v in items {
        let l = e.call_fn(&RVal::BuiltinFn(Arc::from("length")), &[EvalArg { name: None, value: v }], env)?;
        out.push(match l { RVal::Integer(v, _) => v.first().copied().flatten(), _ => None });
    }
    let names = if flag(m.get("use.names"), true) { names } else { None };
    Ok(RVal::Integer(out.into(), Attrs { names, ..Default::default() }))
}
