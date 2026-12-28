//! `data.frame(...)`: every argument becomes one or more columns, by R's
//! rules. A matrix, a data frame or a list gives a column for each of its
//! own; `p = m` names them `p.a`, `p.b`; row names come from the first
//! argument that has any; short columns are repeated.
//!
//! The arguments that control the construction (`stringsAsFactors`,
//! `check.names`, `row.names`, ...) never become columns.

use std::sync::Arc;
use r2_types::*;
use crate::{err, gn, Engine};
use crate::recycle::{is_column, repeat_to};

/// One argument as columns: the names it brings itself, and its row names.
struct Part { names: Names, columns: Vec<RVal>, rows: Names }

fn is_plain_list(v: &RVal) -> bool {
    matches!(v, RVal::List(items, at) if at.classes().is_empty()
        && !items.iter().any(|(n, _)| n.as_deref().is_some_and(|n| n.starts_with('~'))))
}

/// How many columns `v` gives.
pub(crate) fn frame_width(v: &RVal) -> usize {
    match v {
        RVal::Null => 0,
        _ if r2_data::table::is_table(v) => r2_data::table::table_ways(v) + 1,
        RVal::DataFrame(df) => df.columns.len(),
        RVal::List(items, _) if is_plain_list(v) => items.len(),
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) =>
            at.dim.as_ref().filter(|d| d.len() > 1).map_or(1, |d| d[1..].iter().product()),
        _ => shape_of(v).map_or(1, |s| s.ncol),
    }
}

/// A vector's names as row names, when they tell the rows apart.
fn vector_rows(v: &mut RVal) -> Names {
    let (RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at)) = v else { return None };
    let names = at.names.take()?;
    let distinct: std::collections::HashSet<&Arc<str>> = names.iter().collect();
    (distinct.len() == names.len()).then(|| names.to_vec())
}

fn part(v: &RVal) -> Result<Part, R2Err> {
    let of_frame = |df: DataFrame, named: bool| {
        let (names, columns): (Vec<_>, Vec<_>) = df.columns.into_iter().unzip();
        Part { names: named.then_some(names), columns, rows: df.row_names }
    };
    let as_frame = |v: &RVal| r2_data::meta::bi_as_data_frame(&[EvalArg { name: None, value: v.clone() }]);
    Ok(match v {
        RVal::Null => Part { names: None, columns: Vec::new(), rows: None },
        _ if r2_data::table::is_table(v) => of_frame(r2_data::table::table_frame(v, "Freq")?, true),
        RVal::DataFrame(df) => of_frame(df.clone(), true),
        RVal::List(items, _) if is_plain_list(v) => {
            let args: Vec<EvalArg> = items.iter().map(|(n, v)| EvalArg { name: n.clone(), value: v.clone() })
                .chain([EvalArg { name: Some(Arc::from("check.names")), value: rbool(false) }]).collect();
            of_frame(frame_of(&args)?.0, true)
        }
        _ => { let flat = array_as_matrix(v)?; let flat: &RVal = &flat; match shape_of(flat) {
            Some(s) => {
                let RVal::DataFrame(df) = as_frame(flat)? else { unreachable!("as.data.frame gives a data frame") };
                of_frame(df, s.cols.is_some())
            }
            None => { let mut v = v.clone(); let rows = vector_rows(&mut v); Part { names: None, columns: vec![v], rows } }
        } },
    })
}

/// `row.names = `: the names themselves; None for NULL.
fn given_row_names(v: &RVal) -> Names {
    let digits = |x: Option<f64>| Arc::from(x.map_or("NA".to_string(), |n| format!("{n}")).as_str());
    match v {
        RVal::Character(v, _) => Some(v.iter().map(|s| s.clone().unwrap_or_else(|| Arc::from("NA"))).collect()),
        RVal::Numeric(v, _) => Some(v.iter().map(|x| digits(*x)).collect()),
        RVal::Integer(v, _) => Some(v.iter().map(|x| digits(x.map(f64::from))).collect()),
        _ => None,
    }
}

/// The frame, and whether a short argument's row names were left out.
fn frame_of(a: &[EvalArg]) -> Result<(DataFrame, bool), R2Err> {
    let flag = |name: &str| gn(a, name).and_then(|v| v.as_logicals().ok()).and_then(|v| v.first().copied().flatten());
    let mut columns: Vec<(Arc<str>, RVal)> = Vec::with_capacity(a.len());
    let mut lens: Vec<usize> = Vec::new();
    let mut found: Names = None;
    for (i, arg) in a.iter().enumerate() {
        if arg.name.as_deref().is_some_and(|n| matches!(n, "stringsAsFactors" | "check.names" | "check.rows" | "fix.empty.names" | "row.names")) { continue; }
        let p = part(&arg.value)?;
        if found.is_none() { found = p.rows; }
        lens.push(p.columns.first().map_or(0, rval_length));
        let many = p.columns.len() > 1;
        for (j, column) in p.columns.into_iter().enumerate() {
            let own = p.names.as_ref().map(|n| n[j].clone());
            let name = match (&arg.name, own) {
                (Some(prefix), own) if many => Arc::from(format!("{prefix}.{}", own.unwrap_or_else(|| Arc::from((j + 1).to_string().as_str()))).as_str()),
                (_, Some(own)) => own,
                (Some(name), None) => name.clone(),
                (None, None) if many => Arc::from((j + 1).to_string().as_str()),
                (None, None) => Arc::from(format!("V{}", i + 1).as_str()),
            };
            columns.push((name, column));
        }
    }

    // R repeats only a length that divides the rows evenly; any other is an
    // error, so that no column is ever shorter than the frame.
    let nrow = lens.iter().copied().max().unwrap_or(0);
    if columns.iter().all(|(_, c)| is_column(c)) && lens.iter().any(|&n| n == 0 && nrow > 0 || n > 0 && nrow % n != 0) {
        let mut seen: Vec<usize> = Vec::new();
        for n in lens { if !seen.contains(&n) { seen.push(n); } }
        return err!(Runtime, "arguments imply differing number of rows: {}", seen.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "));
    }
    for (_, c) in columns.iter_mut() {
        let len = rval_length(c);
        if is_column(c) && len > 0 && len < nrow { *c = repeat_to(c, nrow); }
    }

    if flag("check.names") != Some(false) {
        let names: Vec<String> = columns.iter().map(|(n, _)| n.to_string()).collect();
        for ((n, _), valid) in columns.iter_mut().zip(r2_io::make_names(&names, true)) {
            if n.as_ref() != valid { *n = Arc::from(valid.as_str()); }
        }
    }
    let mut dropped = false;
    let row_names = match gn(a, "row.names") {
        None => { dropped = found.as_ref().is_some_and(|r| r.len() != nrow); found.filter(|_| !dropped) }
        // one name or number: the column that holds the row names
        Some(v) if nrow != 1 && rval_length(&v) == 1 => {
            let at = match &v {
                RVal::Character(s, _) => columns.iter().position(|(n, _)| Some(n) == s.first().and_then(|s| s.as_ref())),
                _ => v.scalar_f64()?.map(|k| k as usize).filter(|k| (1..=columns.len()).contains(k)).map(|k| k - 1),
            };
            let Some(at) = at else { return err!(Runtime, "row names supplied are of the wrong length") };
            let column = columns.remove(at).1;
            given_row_names(&if matches!(column, RVal::Factor(_)) { cells_of(&column) } else { column })
        }
        Some(v) => {
            let names = given_row_names(&v);
            if names.as_ref().is_some_and(|r| r.len() != nrow && !columns.is_empty()) { return err!(Runtime, "row names supplied are of the wrong length"); }
            names
        }
    };
    if flag("stringsAsFactors") == Some(true) {
        for (_, column) in columns.iter_mut() {
            if let RVal::Character(..) = column {
                if let Some(f) = Factor::from_values(column) { *column = RVal::Factor(f); }
            }
        }
    }
    Ok((DataFrame { columns, row_names }, dropped))
}

/// `as.data.frame(x)`: a vector, a list or a table by the rules above; a
/// matrix keeps R's `V1`, `V2`.
pub(crate) fn bi_as_data_frame(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let Some(x) = a.first() else { return err!(Runtime, "argument \"x\" is missing, with no default") };
    let table = r2_data::table::is_table(&x.value);
    if !table && !is_plain_list(&x.value) {
        let flat = array_as_matrix(&x.value)?;
        if !is_column(&flat) || shape_of(&flat).is_some() {
            return r2_data::meta::bi_as_data_frame(&[EvalArg { name: None, value: flat.into_owned() }]);
        }
    }
    let mut args = a.to_vec();
    if table || is_plain_list(&x.value) { args[0].name = None; }
    else { args.push(EvalArg { name: Some(Arc::from("check.names")), value: rbool(false) }); }
    if table {
        let response = match gn(a, "responseName") { Some(RVal::Character(s, _)) => s.first().cloned().flatten(), _ => None };
        let mut frame = r2_data::table::table_frame(&x.value, response.as_deref().unwrap_or("Freq"))?;
        if gn(a, "stringsAsFactors").is_some_and(|v| matches!(v.as_logicals().as_deref(), Ok([Some(false)]))) {
            for (_, c) in frame.columns.iter_mut() { if matches!(c, RVal::Factor(_)) { *c = cells_of(c); } }
        }
        args[0].value = RVal::DataFrame(frame);
        args.retain(|x| x.name.as_deref() != Some("responseName"));
    }
    Ok(RVal::DataFrame(frame_of(&args)?.0))
}

pub(crate) fn bi_df(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let (frame, dropped) = frame_of(a)?;
    if dropped { e.warnings.push("Warning: In data.frame() : row names were found from a short variable and have been discarded".into()); }
    Ok(RVal::DataFrame(frame))
}
