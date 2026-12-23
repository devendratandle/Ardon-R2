//! Two-dimensional vectors that are not a `Matrix`: logical and text cells
//! with a `dim` attribute, and a `dimnames` list when rows or columns are named.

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
    let label_w = labels.iter().map(|l| wide(l)).max().unwrap_or(0);
    let widths: Vec<usize> = (0..ncol).map(|j| cells[j * nrow..(j + 1) * nrow].iter().map(|c| wide(c)).max().unwrap_or(0).max(wide(&heads[j]))).collect();
    let mut lines = Vec::new();
    let mut from = 0;
    loop {
        let mut to = from;
        let mut used = label_w;
        while to < ncol && (to == from || used + 1 + widths[to] <= 80) { used += 1 + widths[to]; to += 1; }
        let row = |label: &str, cell: &dyn Fn(usize) -> String| {
            let mut line = pad(label, label_w, true);
            for j in from..to { line.push(' '); line.push_str(&pad(&cell(j), widths[j], left)); }
            line
        };
        lines.push(row("", &|j| heads[j].clone()));
        for (i, label) in labels.iter().enumerate() { lines.push(row(label, &|j| cells[j * nrow + i].clone())); }
        from = to;
        if from >= ncol { return lines.join("\n"); }
    }
}
