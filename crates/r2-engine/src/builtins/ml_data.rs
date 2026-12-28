//! scale, cummax/cummin, read.csv, and the filter/select/arrange verbs.

#![allow(clippy::needless_pass_by_value)]
#![allow(clippy::all)]
#![allow(dead_code)]

use std::sync::Arc;

use r2_types::*;

use crate::{gv, gn, val_to_str, Engine};
use crate::err;

// ── scale() — center and scale matrix columns ───────────────────────

pub(crate) fn bi_scale(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    // R promotes a plain numeric vector to an n x 1 matrix before scaling.
    let mat = match &gv(a,0) {
        RVal::Matrix(m) => m.clone(),
        v @ (RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..)) => {
            let d: Vec<f64> = e.as_reals(v)?.into_iter().map(|o| o.unwrap_or(r2_types::na::NA_CELL)).collect();
            let n = d.len();
            Matrix::new(d, n, 1)
        }
        _ => return err!(Runtime, "scale() needs a numeric vector or matrix"),
    };
    let center = gn(a,"center").and_then(|v| e.as_logicals(&v).ok()).map(|v| v[0] == Some(true)).unwrap_or(true);
    let do_scale = gn(a,"scale").and_then(|v| e.as_logicals(&v).ok()).map(|v| v[0] == Some(true)).unwrap_or(true);
    let (scaled, _, _) = mat.center_scale(center, do_scale, |sd| sd);
    let (mut scaled, _, _) = (scaled, (), ());
    scaled.col_names = None; scaled.row_names = None;
    Ok(RVal::Matrix(scaled))
}

// ── cummax, cummin ───────────────────────────────────────────────────

pub(crate) fn bi_cummax(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::summary::bi_cummax(a) }

pub(crate) fn bi_cummin(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { r2_stats::summary::bi_cummin(a) }

// ── Improved read.csv — handles quotes, various delimiters, type inference ──

pub(crate) fn bi_read_csv_v2(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let path = match &gv(a,0) {
        RVal::Character(v,_) => v.first().and_then(|s| s.as_ref()).map(|s| s.to_string()).ok_or(R2Err{msg:"NA path".into(),kind:ErrKind::Runtime})?,
        _ => return err!(Runtime, "read.csv needs path"),
    };
    let header = gn(a,"header").and_then(|v| e.as_logicals(&v).ok()).map(|v| v[0] == Some(true)).unwrap_or(true);
    let sep = gn(a,"sep").and_then(|v| match v { RVal::Character(s,_) => s.first().and_then(|s| s.as_ref()).map(|s| s.to_string()), _ => None }).unwrap_or(",".into());
    // `na.strings` replaces R2's broader default list, as R's replaces "NA"
    let na_strings: Vec<String> = match gn(a, "na.strings") {
        Some(RVal::Character(s, _)) => s.iter().flatten().map(|x| x.to_string()).collect(),
        _ => ["NA", "na", "N/A", "n/a", "", ".", "NULL", "null", "None", "none"].iter().map(|s| s.to_string()).collect(),
    };
    let na_strings: Vec<&str> = na_strings.iter().map(|s| s.as_str()).collect();
    // `dec = ","`: the decimal mark of the numbers
    let dec = match gn(a, "dec") { Some(RVal::Character(s, _)) => s.first().cloned().flatten().and_then(|d| d.chars().next()), _ => None };
    let number = |s: &str| -> Option<f64> {
        match dec { Some(d) if d != '.' => s.trim().replace(d, ".").parse().ok(), _ => s.trim().parse().ok() }
    };

    let content = r2_io::read_text_file(&path, r2_io::encoding_arg(a).as_deref())?;
    let mut lines = content.lines();

    // Parse header
    let check_names = r2_io::check_names_arg(a);
    let col_names: Vec<String> = if header {
        let raw = lines.next().map(|l| parse_csv_line(l, &sep)).unwrap_or_default();
        if check_names { r2_io::make_names(&raw, true) } else { raw }
    } else { Vec::new() };

    // Read all rows
    let mut raw_rows: Vec<Vec<String>> = Vec::new();
    for line in lines {
        if line.trim().is_empty() { continue; }
        raw_rows.push(parse_csv_line(line, &sep));
    }

    if raw_rows.is_empty() { return err!(Runtime, "empty CSV file"); }

    let ncol = col_names.len().max(raw_rows.iter().map(|r| r.len()).max().unwrap_or(0));

    // Build columns with type inference
    let mut columns = Vec::new();
    for c in 0..ncol {
        let name = if c < col_names.len() { Arc::from(col_names[c].as_str()) } else { Arc::from(format!("V{}", c+1).as_str()) };

        let col_vals: Vec<String> = raw_rows.iter().map(|r| r.get(c).cloned().unwrap_or_default()).collect();

        // Type inference: try integer → numeric → character
        let all_int = col_vals.iter().all(|s| na_strings.contains(&s.as_str()) || s.parse::<i32>().is_ok());
        let all_num = col_vals.iter().all(|s| na_strings.contains(&s.as_str()) || number(s).is_some());
        let has_num = col_vals.iter().any(|s| number(s).is_some());

        if all_int && has_num {
            let vals: Vec<Integer> = col_vals.iter().map(|s| {
                if na_strings.contains(&s.as_str()) { None } else { s.parse().ok() }
            }).collect();
            columns.push((name, RVal::Integer(vals.into(), Attrs::default())));
        } else if all_num && has_num {
            let vals: Vec<Real> = col_vals.iter().map(|s| {
                if na_strings.contains(&s.as_str()) { None } else { number(s) }
            }).collect();
            columns.push((name, RVal::Numeric(vals.into(), Attrs::default())));
        } else {
            let vals: Vec<Character> = col_vals.iter().map(|s| {
                if na_strings.contains(&s.as_str()) { None } else { Some(r2_types::intern(s)) }
            }).collect();
            columns.push((name, RVal::Character(vals.into(), Attrs::default())));
        }
    }

    // Silent, as R's read.csv is (it printed "Read n rows × m columns");
    // `dim(df)` or `str(df)` shows the size.
    Ok(RVal::DataFrame(DataFrame { columns, row_names: None }))
}

/// Parse a CSV line handling quoted fields
pub(crate) fn parse_csv_line(line: &str, sep: &str) -> Vec<String> {
    let sep_char = sep.chars().next().unwrap_or(',');
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    current.push('"'); // escaped quote
                    chars.next();
                } else {
                    in_quotes = false; // end quote
                }
            } else {
                current.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == sep_char {
            fields.push(current.trim().to_string());
            current = String::new();
        } else {
            current.push(c);
        }
    }
    fields.push(current.trim().to_string());
    fields
}

// ── DataFrame pipe-friendly operations: filter, select, mutate, arrange ──

// Phase R.2: bi_filter moved to r2-data::dplyr.
pub(crate) fn bi_filter(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_data::dplyr::bi_filter(a)
}

// Phase R.2: bi_select moved to r2-data::dplyr.
pub(crate) fn bi_select(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_data::dplyr::bi_select(a)
}

// Phase R.2: bi_arrange moved to r2-data::dplyr.
pub(crate) fn bi_arrange(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_data::dplyr::bi_arrange(a)
}

// ── Sys.getenv() — read environment variable ─────────────────────────

pub(crate) fn bi_sys_getenv(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let name = val_to_str(&gv(a,0));
    let val = std::env::var(&name).unwrap_or_default();
    Ok(rstr(&val))
}

/// `make.names(x)` — R's rule for turning strings into valid, unique
/// names; the same function `read.csv(check.names = TRUE)` applies.
pub(crate) fn bi_make_names(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let xs: Vec<String> = match &gv(a, 0) {
        RVal::Character(v, _) => v.iter().map(|c| c.as_ref().map(|s| s.to_string()).unwrap_or_else(|| "NA".into())).collect(),
        other => vec![val_to_str(other)],
    };
    let unique = gn(a, "unique").and_then(|v| match v { RVal::Logical(b, _) => b.first().copied().flatten(), _ => None }).unwrap_or(false);
    let out: Vec<Character> = r2_io::make_names(&xs, unique).into_iter().map(|s| Some(Arc::from(s.as_str()))).collect();
    Ok(RVal::Character(out.into(), Attrs::default()))
}
