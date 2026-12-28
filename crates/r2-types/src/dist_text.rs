//! How distances print: the square matrix with its upper half left out.

use crate::{shape, Attrs, RVal, Shape};
use std::sync::Arc;

/// The square matrix of a `dist` object, both halves and a zero diagonal,
/// with its labels (1, 2, ... when it has none).
pub fn dist_square(v: &RVal) -> Option<(Vec<Option<f64>>, Shape)> {
    let at = attrs(v)?;
    let n = at.custom.get("Size")?.scalar_f64().ok()?? as usize;
    let d = v.as_reals().ok()?;
    if d.len() != n * n.saturating_sub(1) / 2 { return None; }
    let mut m = vec![Some(0.0); n * n];
    let mut k = 0;
    for j in 0..n { for i in j + 1..n { m[j * n + i] = d[k]; m[i * n + j] = d[k]; k += 1; } }
    let labels: Vec<Arc<str>> = match at.custom.get("Labels") {
        Some(RVal::Character(l, _)) if l.len() == n => l.iter().map(|s| s.clone().unwrap_or_else(|| Arc::from("NA"))).collect(),
        _ => (1..=n).map(|i| Arc::from(i.to_string())).collect(),
    };
    Some((m, Shape { nrow: n, ncol: n, rows: Some(labels.clone()), cols: Some(labels) }))
}

fn attrs(v: &RVal) -> Option<&Attrs> {
    match v { RVal::Numeric(_, at) | RVal::Integer(_, at) if at.class.as_deref() == Some("dist") => Some(at), _ => None }
}

pub(crate) fn dist_text(v: &RVal) -> Option<String> {
    let at = attrs(v)?;
    let (m, s) = dist_square(v)?;
    if s.nrow < 2 { return Some("dist(0)".into()); }
    let shown = |k: &str| matches!(at.custom.get(k), Some(RVal::Logical(b, _)) if b.first() == Some(&Some(true)));
    let (diag, upper) = (shown("Diag"), shown("Upper"));
    let mut cells = crate::format_reals(&m, 7, 0);
    let n = s.nrow;
    for j in 0..n { for i in 0..n { if (i < j && !upper) || (i == j && !diag) { cells[j * n + i].clear(); } } }
    if diag || upper { return Some(shape::cells_text(&cells, &s, false)); }
    // neither the first row nor the last column has anything to show
    let cells: Vec<String> = (0..n - 1).flat_map(|j| cells[j * n + 1..(j + 1) * n].to_vec()).collect();
    let (rows, cols) = (s.rows.map(|r| r[1..].to_vec()), s.cols.map(|c| c[..n - 1].to_vec()));
    Some(shape::cells_text(&cells, &Shape { nrow: n - 1, ncol: n - 1, rows, cols }, false))
}
