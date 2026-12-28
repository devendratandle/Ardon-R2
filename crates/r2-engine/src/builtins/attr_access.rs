//! attr, attributes, structure and format.

use std::sync::Arc;
use r2_types::*;
use super::core::*;
use crate::{gv, gn, val_to_str, Engine};

// ── Tier-1 attribute / format builtins ─────────────────────────────

pub(crate) fn attrs_of(v: &RVal) -> Option<&Attrs> {
    match v {
        RVal::Numeric(_, at) | RVal::Integer(_, at)
        | RVal::Character(_, at) | RVal::Logical(_, at) | RVal::List(_, at) => Some(at),
        _ => None,
    }
}
pub(crate) fn names_to_rval(names: &[Arc<str>]) -> RVal {
    RVal::Character(names.iter().cloned().map(Some).collect(), Attrs::default())
}
pub(crate) fn dim_to_rval(dim: &[usize]) -> RVal {
    rints(&dim.iter().map(|x| *x as i32).collect::<Vec<_>>())
}

pub(crate) fn bi_attr(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let v = gv(a,0);
    let which = val_to_str(&gv(a,1));
    let at = match attrs_of(&v) { Some(a) => a, None => return Ok(RVal::Null) };
    Ok(match which.as_str() {
        "names" => match &v {
            RVal::List(items, _) if items.iter().any(|(n, _)| n.is_some()) =>
                RVal::Character(items.iter().map(|(n, _)| Some(n.clone().unwrap_or_else(|| Arc::from("")))).collect(), Attrs::default()),
            _ => at.names.as_ref().map(|n| names_to_rval(n)).unwrap_or(RVal::Null),
        },
        "class" => classes_to_rval(at),
        "dim"   => at.dim.as_ref().map(|d| dim_to_rval(d)).unwrap_or(RVal::Null),
        other   => at.custom.get(&Arc::from(other)).cloned().unwrap_or(RVal::Null),
    })
}
pub(crate) fn bi_attributes(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let v = gv(a,0);
    let at = match attrs_of(&v) { Some(a) => a, None => return Ok(RVal::Null) };
    let mut items: Vec<(Option<Arc<str>>, RVal)> = Vec::new();
    if let Some(n) = &at.names { items.push((Some(Arc::from("names")), names_to_rval(n))); }
    if let RVal::List(list, _) = &v {
        if list.iter().any(|(n, _)| n.is_some()) {
            let names = list.iter().map(|(n, _)| Some(n.clone().unwrap_or_else(|| Arc::from("")))).collect();
            items.push((Some(Arc::from("names")), RVal::Character(names, Attrs::default())));
        }
    }
    if at.class.is_some() { items.push((Some(Arc::from("class")), classes_to_rval(at))); }
    if let Some(d) = &at.dim   { items.push((Some(Arc::from("dim")), dim_to_rval(d))); }
    for (k, val) in at.custom.iter().filter(|(k, _)| !k.starts_with('.')) { items.push((Some(k.clone()), val.clone())); }
    if items.is_empty() { Ok(RVal::Null) } else { Ok(RVal::list(items)) }
}
fn classes_to_rval(at: &Attrs) -> RVal {
    if at.class.is_none() { return RVal::Null; }
    RVal::Character(at.classes().into_iter().map(Some).collect(), Attrs::default())
}
pub(crate) fn set_one_attr(v: &mut RVal, name: &str, val: &RVal) {
    if let (RVal::List(items, _), "names" | ".Names") = (&mut *v, name) {
        let names = str_vec(val);
        for (i, it) in items.iter_mut().enumerate() { it.0 = names.get(i).cloned().flatten(); }
        return;
    }
    let at = match v {
        RVal::Numeric(_, a) | RVal::Integer(_, a)
        | RVal::Character(_, a) | RVal::Logical(_, a) | RVal::List(_, a) => a,
        _ => return,
    };
    if matches!(val, RVal::Null) {
        match name {
            "names" | ".Names" => at.names = None,
            "class" => at.set_classes(Vec::new()),
            "dim" => at.dim = None,
            other => { at.custom.remove(other); }
        }
        return;
    }
    match name {
        "names" | ".Names" =>
            at.names = Some(str_vec(val).into_iter().map(|o| o.unwrap_or_else(|| Arc::from(""))).collect()),
        "class" => at.set_classes(str_vec(val).into_iter().flatten().collect()),
        "dim" => if let Ok(r) = val.as_reals() {
            at.dim = Some(r.into_iter().flatten().map(|x| x as usize).collect());
        },
        other => { at.custom.insert(Arc::from(other), val.clone()); }
    }
}
pub(crate) fn bi_structure(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let mut v = gv(a,0);
    for arg in &a[1..] {
        if let Some(name) = &arg.name {
            // R accepts `.Data` as the value itself; ignore here.
            if name.as_ref() == ".Data" { continue; }
            set_one_attr(&mut v, name, &arg.value);
        }
    }
    Ok(v)
}
pub(crate) fn bi_format(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let v = gv(a,0);
    // S3-style dispatch: a Date / POSIXct value formats through the date
    // formatter (R's format.Date / format.POSIXct), so `format(d, "%Y-%m-%d")`
    // renders the calendar date instead of the raw day/second count.
    if let Some(at) = attrs_of(&v) {
        if matches!(at.class.as_deref(), Some("Date") | Some("POSIXct") | Some("POSIXt")) {
            return r2_stats::time::bi_format_time(a);
        }
    }
    let nsmall = gn(a,"nsmall").and_then(|x| e.scalar_f64(&x).ok().flatten()).unwrap_or(0.0) as usize;
    // R's `digits` (7 by default): the same significant-digit formatting
    // `print` uses — `format(pi)` is "3.141593", not every digit of the double
    let digits = gn(a,"digits").and_then(|x| e.scalar_f64(&x).ok().flatten())
        .filter(|d| *d >= 1.0).map(|d| d as usize).unwrap_or(7);
    // R's format.default: the whole vector in one format and one width —
    // numbers with common decimals (`nsmall` a minimum, not an exact
    // count), numbers and logicals right-aligned, text left-aligned; NA
    // becomes the string "NA".
    let strs: Vec<String> = match &v {
        RVal::Numeric(nv, _) => r2_types::format_reals(nv, digits, nsmall),
        // a matrix formats all its cells in one format and keeps its dim
        RVal::Matrix(mx) => {
            let cells = na::from_cells(&mx.data);
            let strs = r2_types::format_reals(&cells, digits, nsmall);
            return Ok(RVal::Character(strs.into_iter().map(|s| Some(Arc::from(s.as_str()))).collect(),
                Attrs { dim: Some(vec![mx.nrow, mx.ncol]), ..Default::default() }));
        }
        other => {
            let raw: Vec<String> = str_vec(other).into_iter().map(|s| s.map_or("NA".into(), |s| s.to_string())).collect();
            let w = raw.iter().map(|s| s.chars().count()).max().unwrap_or(0);
            let left = matches!(other, RVal::Character(..) | RVal::Factor(_));
            raw.into_iter().map(|s| if left { format!("{:<w$}", s) } else { format!("{:>w$}", s) }).collect()
        }
    };
    let names = match &v {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => at.names.clone(),
        _ => None,
    };
    // `trim = TRUE`: numbers and logicals without the common width's padding.
    let trim = matches!(v, RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..))
        && gn(a, "trim").is_some_and(|x| matches!(e.scalar_f64(&x), Ok(Some(t)) if t != 0.0));
    let strs: Vec<String> = if trim { strs.iter().map(|s| s.trim_start().to_string()).collect() } else { strs };
    Ok(RVal::Character(strs.into_iter().map(|s| Some(Arc::from(s.as_str()))).collect(),
        Attrs { names, ..Default::default() }))
}
