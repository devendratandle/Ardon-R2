//! Two-dimensional vectors that are not a `Matrix`: logical and text cells
//! with a `dim` attribute, and a `dimnames` list when rows or columns are named.

use std::borrow::Cow;
use std::sync::Arc;

use crate::*;

pub type Names = Option<Vec<Arc<str>>>;

/// Rows, columns and their names of anything with two dimensions.
pub struct Shape { pub nrow: usize, pub ncol: usize, pub rows: Names, pub cols: Names }

fn atomic_attrs(v: &RVal) -> Option<&Attrs> {
    match v {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => Some(at),
        _ => None,
    }
}

/// The shape of a matrix, or of an atomic vector with two dimensions.
pub fn shape_of(v: &RVal) -> Option<Shape> {
    if let RVal::Matrix(m) = v {
        return Some(Shape { nrow: m.nrow, ncol: m.ncol, rows: m.row_names.clone(), cols: m.col_names.clone() });
    }
    let at = atomic_attrs(v)?;
    let &[nrow, ncol] = at.dim.as_deref()? else { return None };
    let side = |k: usize, len: usize| match at.custom.get("dimnames") {
        Some(RVal::List(dn, _)) => match dn.get(k).map(|x| &x.1) {
            Some(RVal::Character(s, _)) if s.len() == len => Some(s.iter().map(|x| x.clone().unwrap_or_else(|| Arc::from("NA"))).collect()),
            _ => None,
        },
        _ => None,
    };
    Some(Shape { nrow, ncol, rows: side(0, nrow), cols: side(1, ncol) })
}

/// An array of three or more dimensions with the names `names` gives them:
/// a list with one part for each, or NULL for none.
pub fn with_dimnames(mut v: RVal, names: &RVal) -> Result<RVal, R2Err> {
    let (RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at)) = &mut v else { return Ok(v) };
    let dim = at.dim.clone().unwrap_or_default();
    let refuse = |msg: String| Err(R2Err { msg, kind: ErrKind::Runtime });
    match names {
        RVal::Null => { at.custom.remove("dimnames"); }
        RVal::List(parts, _) if parts.len() > dim.len() => return refuse(format!("length of 'dimnames' [{}] must match that of 'dims' [{}]", parts.len(), dim.len())),
        RVal::List(parts, _) => {
            let mut sides = Vec::with_capacity(dim.len());
            for (k, &extent) in dim.iter().enumerate() {
                let (name, labels) = match parts.get(k) { Some((n, l)) => (n.clone(), dim_labels(l, extent, k + 1)?), None => (None, None) };
                sides.push((name, labels.map_or(RVal::Null, |l| RVal::Character(l.into_iter().map(Some).collect(), Attrs::default()))));
            }
            at.custom.insert(Arc::from("dimnames"), RVal::list(sides));
        }
        _ => return refuse("'dimnames' must be a list".into()),
    }
    Ok(v)
}

/// An array of three or more dimensions as the matrix a data frame makes of
/// it: the first dimension down the rows, a column for every combination of
/// the others, named `Brown.Male`. Anything else as it is.
pub fn array_as_matrix(v: &RVal) -> Result<Cow<'_, RVal>, R2Err> {
    let Some((at, dim)) = atomic_attrs(v).and_then(|at| Some((at, at.dim.as_deref().filter(|d| d.len() > 2)?))) else { return Ok(Cow::Borrowed(v)) };
    let (nrow, ncol) = (dim[0], dim[1..].iter().product());
    let (mut rows, mut cols) = (None, None);
    if let Some(RVal::List(dn, _)) = at.custom.get("dimnames") {
        let side = |k: usize| dn.get(k).map_or(Ok(None), |(_, l)| dim_labels(l, dim[k], k + 1));
        rows = side(0)?;
        let mut names = vec![String::new(); ncol];
        let mut each = 1;
        for k in 1..dim.len() {
            let labels = side(k)?.unwrap_or_else(|| (1..=dim[k]).map(|i| Arc::from(i.to_string())).collect());
            for (j, name) in names.iter_mut().enumerate() {
                if k > 1 { name.push('.'); }
                name.push_str(&labels[j / each % dim[k]]);
            }
            each *= dim[k];
        }
        cols = Some(names.into_iter().map(Arc::from).collect());
    }
    with_shape(v, Shape { nrow, ncol, rows, cols }).map(Cow::Owned)
}

/// The position of the element `want` names, by the rule of R's `$`: the
/// name itself, or else the only name that starts with it.
pub fn name_match<'a>(names: impl Iterator<Item = Option<&'a str>> + Clone, want: &str) -> Option<usize> {
    if let Some(k) = names.clone().position(|n| n == Some(want)) { return Some(k); }
    let mut near = names.enumerate().filter(|(_, n)| !want.is_empty() && n.is_some_and(|n| n.starts_with(want)));
    let k = near.next()?.0;
    near.next().is_none().then_some(k)
}

impl Shape {
    /// The attributes that give a vector this shape.
    pub fn attrs(&self) -> Attrs {
        let mut at = Attrs { dim: Some(vec![self.nrow, self.ncol]), ..Default::default() };
        if self.rows.is_some() || self.cols.is_some() {
            let side = |n: &Names| match n {
                Some(n) => RVal::Character(n.iter().cloned().map(Some).collect(), Attrs::default()),
                None => RVal::Null,
            };
            at.custom.insert(Arc::from("dimnames"), RVal::list(vec![(None, side(&self.rows)), (None, side(&self.cols))]));
        }
        at
    }

    /// `data`, column by column, as a numeric matrix of this shape.
    pub fn matrix(self, data: Vec<f64>) -> Matrix {
        let mut m = Matrix::new(data, self.nrow, self.ncol);
        m.row_names = self.rows;
        m.col_names = self.cols;
        m
    }
}

/// The elements of a matrix or a shaped vector without dim, dimnames or
/// names. A numeric matrix's NaN is NA, as everywhere in R2.
pub fn cells_of(v: &RVal) -> RVal {
    let at = Attrs::default;
    match v {
        RVal::Matrix(m) => RVal::Numeric(crate::na::from_cells(&m.data).into(), at()),
        RVal::Numeric(x, _) => RVal::Numeric(x.clone(), at()),
        RVal::Integer(x, _) => RVal::Integer(x.clone(), at()),
        RVal::Logical(x, _) => RVal::Logical(x.clone(), at()),
        RVal::Character(x, _) => RVal::Character(x.clone(), at()),
        RVal::Factor(_) => RVal::Character(factor_labels(v).map(|(l, _)| l).unwrap_or_default().into(), at()),
        other => other.clone(),
    }
}

/// `v` column by column as a matrix of shape `s`: numbers become a `Matrix`,
/// logical and text cells keep their type.
pub fn with_shape(v: &RVal, s: Shape) -> Result<RVal, R2Err> {
    if rval_length(v) != s.nrow * s.ncol {
        return Err(R2Err { msg: format!("dims [product {}] do not match the length of object [{}]", s.nrow * s.ncol, rval_length(v)), kind: ErrKind::Runtime });
    }
    Ok(match cells_of(v) {
        RVal::Logical(x, _) => RVal::Logical(x, s.attrs()),
        RVal::Character(x, _) => RVal::Character(x, s.attrs()),
        other => RVal::Matrix(s.matrix(other.as_reals()?.iter().map(|x| x.unwrap_or(crate::na::NA_CELL)).collect())),
    })
}

/// The names in one part of a `dimnames` list: NULL is none, numbers their text.
pub fn dim_labels(v: &RVal, extent: usize, side: usize) -> Result<Names, R2Err> {
    if rval_length(v) == 0 { return Ok(None); }
    let labels: Vec<Arc<str>> = factor_labels(v).map(|(l, _)| l).unwrap_or_default().into_iter()
        .map(|x| x.unwrap_or_else(|| Arc::from("NA"))).collect();
    if labels.len() != extent {
        return Err(R2Err { msg: format!("length of 'dimnames' [{side}] not equal to array extent"), kind: ErrKind::Runtime });
    }
    Ok(Some(labels))
}

/// The results of one call per column joined as R's `simplify2array` does:
/// all of one length k > 1 make a matrix of k rows. None when they do not fit.
pub fn columns_joined(results: &[RVal], joined: impl Fn() -> Result<RVal, R2Err>, cols: Names) -> Result<Option<RVal>, R2Err> {
    let atomic = |r: &RVal| matches!(r, RVal::Matrix(_)) || atomic_attrs(r).is_some_and(|a| a.classes().is_empty());
    let Some(k) = results.first().map(rval_length) else { return Ok(None) };
    if k < 2 || !results.iter().all(|r| atomic(r) && rval_length(r) == k) { return Ok(None); }
    let rows = atomic_attrs(&results[0]).and_then(|a| a.names.clone());
    with_shape(&joined()?, Shape { nrow: k, ncol: results.len(), rows, cols }).map(Some)
}

/// Logical or text cells laid out as R prints a matrix: row labels to the
/// left, numbers and logicals to the right of their column, columns wrapped
/// at 80 characters.
pub(crate) fn cells_text(cells: &[String], shape: &Shape, left: bool) -> String {
    let (nrow, ncol) = (shape.nrow, shape.ncol);
    if nrow == 0 && ncol == 0 { return "<0 x 0 matrix>".into(); }
    let wide = |s: &str| s.chars().count();
    let pad = |s: &str, w: usize, left: bool| {
        let gap = " ".repeat(w.saturating_sub(wide(s)));
        if left { format!("{s}{gap}") } else { format!("{gap}{s}") }
    };
    let labels: Vec<String> = (0..nrow).map(|i| shape.rows.as_ref().map_or_else(|| format!("[{},]", i + 1), |r| r[i].to_string())).collect();
    let heads: Vec<String> = (0..ncol).map(|j| shape.cols.as_ref().map_or_else(|| format!("[,{}]", j + 1), |c| c[j].to_string())).collect();
    let label_w = labels.iter().map(|l| wide(l)).max().unwrap_or(if shape.rows.is_none() && nrow == 0 { 4 } else { 0 });
    let widths: Vec<usize> = (0..ncol).map(|j| cells[j * nrow..(j + 1) * nrow].iter().map(|c| wide(c)).max().unwrap_or(0).max(wide(&heads[j]))).collect();
    let mut lines = Vec::new();
    let mut from = 0;
    loop {
        let mut to = from;
        let mut used = label_w;
        while to < ncol && (to == from || used + 1 + widths[to] <= 80) { used += 1 + widths[to]; to += 1; }
        let row = |label: &str, cell: &dyn Fn(usize) -> String| {
            let mut line = pad(label, label_w, shape.rows.is_some());
            for j in from..to { line.push(' '); line.push_str(&pad(&cell(j), widths[j], left)); }
            line
        };
        lines.push(row("", &|j| heads[j].clone()));
        for (i, label) in labels.iter().enumerate() { lines.push(row(label, &|j| cells[j * nrow + i].clone())); }
        from = to;
        if from >= ncol { return lines.join("\n"); }
    }
}

/// A numeric matrix from a matrix, a data frame or a vector (one column),
/// a missing value as NaN. Text is missing, with R's warning.
pub fn numeric_matrix(v: &RVal) -> Result<Matrix, R2Err> {
    if let RVal::DataFrame(df) = v {
        let mut data = Vec::with_capacity(df.nrow() * df.columns.len());
        for (_, c) in &df.columns {
            if matches!(c, RVal::Factor(_) | RVal::Character(..)) {
                na::warn("NAs introduced by coercion");
                data.extend(std::iter::repeat_n(na::NA_CELL, df.nrow()));
            } else { data.extend(c.as_reals()?.into_iter().map(na::to_cell)); }
        }
        let mut m = Matrix::new(data, df.nrow(), df.columns.len());
        m.row_names = df.row_names.clone();
        m.col_names = Some(df.columns.iter().map(|(n, _)| n.clone()).collect());
        return Ok(m);
    }
    if let RVal::Matrix(m) = v { return Ok(m.clone()); }
    let cells: Vec<f64> = v.as_reals()?.into_iter().map(na::to_cell).collect();
    if let Some(s) = shape_of(v) { return Ok(s.matrix(cells)); }
    let mut m = Matrix::new(cells, rval_length(v), 1);
    m.row_names = match v { RVal::Numeric(_, at) | RVal::Integer(_, at) => at.names.clone(), _ => None };
    Ok(m)
}

/// The result of an element-wise maths function in the shape of its input:
/// a matrix with its labels, or a vector with its names and dimensions.
pub fn math1_wrap(input: &RVal, out: Vec<Option<f64>>) -> RVal {
    match input {
        RVal::Matrix(m) => RVal::Matrix(Matrix {
            // Matrix stores dense f64 (NaN for missing), same column-major
            // order as_reals flattened, so `out` maps straight back.
            data: out.into_iter().map(|x| x.unwrap_or(crate::na::NA_CELL)).collect(),
            nrow: m.nrow,
            ncol: m.ncol,
            col_names: m.col_names.clone(),
            row_names: m.row_names.clone(),
        }),
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) => {
            let mut na = Attrs::default();
            na.names = at.names.clone();  // named vector keeps names
            na.dim = at.dim.clone();      // array keeps dim
            if let Some(dn) = at.custom.get("dimnames") {
                na.custom.insert(Arc::from("dimnames"), dn.clone());
            }
            RVal::Numeric(out.into(), na)
        }
        _ => RVal::Numeric(out.into(), Attrs::default()),
    }
}
