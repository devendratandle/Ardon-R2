//! Matrices of any cell type: building and binding them, their dim and
//! dimnames, and writing into them. Numbers live in a `Matrix`; logical and
//! text cells in a vector with a `dim` (see `r2_types::shape`).

use std::sync::Arc;

use r2_kernel::smath;
use r2_types::*;

use crate::{err, gn, gv, Engine};

/// Run a builtin that queues warnings, and make them the engine's.
fn warned(e: &mut Engine, f: impl FnOnce() -> Result<RVal, R2Err>) -> Result<RVal, R2Err> {
    let before = e.warnings.len();
    let out = f()?;
    super::stats::flush_na_warnings(e);
    e.signal_warning(before)?;
    Ok(out)
}

pub(crate) fn bi_matrix(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { warned(e, || r2_base::linalg_ops::bi_matrix(a)) }

/// The arguments of `cbind`/`rbind` that are bound, without its options.
fn bound(a: &[EvalArg]) -> Vec<EvalArg> {
    a.iter().filter(|x| !matches!(x.name.as_deref(), Some("deparse.level" | "stringsAsFactors" | "make.row.names"))).cloned().collect()
}
pub(crate) fn bi_cbind(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { warned(e, || r2_data::bind::bi_cbind(&bound(a))) }
pub(crate) fn bi_rbind(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { warned(e, || r2_data::bind::bi_rbind(&bound(a))) }

/// `t(x)` of numbers, logical or text cells, or a data frame.
pub(crate) fn bi_transpose(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = gv(a, 0);
    let x = if matches!(x, RVal::DataFrame(_)) { bi_as_matrix(e, a, env)? } else { x };
    if matches!(x, RVal::Matrix(_)) { return r2_base::linalg_ops::bi_transpose(&[EvalArg { name: None, value: x }]); }
    let Some(s) = shape_of(&x) else { return r2_base::linalg_ops::bi_transpose(a) };
    let from: Vec<usize> = (0..s.nrow * s.ncol).map(|k| (k % s.ncol) * s.nrow + k / s.ncol).collect();
    with_shape(&take(&cells_of(&x), &from), Shape { nrow: s.ncol, ncol: s.nrow, rows: s.cols, cols: s.rows })
}

/// `as.matrix(x)`. A data frame with any text, factor or date column gives a
/// text matrix, its numbers formatted to a common width as R does; one of
/// logical columns a logical matrix; else numbers.
pub(crate) fn bi_as_matrix(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = gv(a, 0);
    if let Some((cells, shape)) = r2_types::dist_square(&x) {
        return Ok(RVal::Matrix(shape.matrix(cells.into_iter().map(r2_types::na::to_cell).collect())));
    }
    let RVal::DataFrame(df) = &x else {
        if shape_of(&x).is_some() { return Ok(x); }
        let rows = match &x {
            RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => at.names.clone(),
            _ => None,
        };
        let cells = cells_of(&x);
        return with_shape(&cells, Shape { nrow: rval_length(&cells), ncol: 1, rows, cols: None });
    };
    let shape = Shape { nrow: df.nrow(), ncol: df.ncol(), rows: df.row_names.clone(), cols: Some(df.columns.iter().map(|(n, _)| n.clone()).collect()) };
    let plain = |c: &RVal| matches!(c, RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) if at.class.is_none());
    if df.columns.iter().all(|(_, c)| plain(c)) {
        if !df.columns.is_empty() && df.columns.iter().all(|(_, c)| matches!(c, RVal::Logical(..))) {
            let mut cells: Vec<Logical> = Vec::with_capacity(shape.nrow * shape.ncol);
            for (_, c) in &df.columns { cells.extend(c.as_logicals()?); }
            return with_shape(&RVal::Logical(cells.into(), Attrs::default()), shape);
        }
        let mut cells = Vec::with_capacity(shape.nrow * shape.ncol);
        for (_, c) in &df.columns { cells.extend(c.as_reals()?.iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL))); }
        return Ok(RVal::Matrix(shape.matrix(cells)));
    }
    let mut cells: Vec<Character> = Vec::with_capacity(shape.nrow * shape.ncol);
    for (_, c) in &df.columns {
        let text = match c {
            RVal::Character(..) | RVal::Factor(_) | RVal::Logical(..) => c.clone(),
            _ => e.call_fn(&RVal::BuiltinFn(Arc::from("format")), &[EvalArg { name: None, value: c.clone() }], env)?,
        };
        let missing = crate::ops_frame::frame_is_na(&DataFrame { columns: vec![(Arc::from("x"), c.clone())], row_names: None }).as_logicals()?;
        let labels = factor_labels(&text).map(|(l, _)| l).unwrap_or_default();
        cells.extend(labels.into_iter().zip(missing).map(|(l, na)| if na == Some(true) { None } else { l }));
    }
    with_shape(&RVal::Character(cells.into(), Attrs::default()), shape)
}

/// The `value` of a replacement function.
pub(crate) fn assigned(a: &[EvalArg]) -> RVal {
    gn(a, "value").or_else(|| a.iter().filter(|x| x.name.is_none()).nth(1).map(|x| x.value.clone())).unwrap_or(RVal::Null)
}

/// Set the names of rows (`side` 1) or columns (2) of anything with two
/// dimensions; NULL removes them.
fn set_side(x: RVal, side: usize, value: &RVal) -> Result<RVal, R2Err> {
    if let RVal::DataFrame(mut df) = x {
        if side == 1 {
            df.row_names = dim_labels(value, df.nrow(), 1)?;
        } else {
            for (c, n) in df.columns.iter_mut().zip(factor_labels(value).map(|(l, _)| l).unwrap_or_default()) {
                c.0 = n.unwrap_or_else(|| Arc::from("NA"));
            }
        }
        return Ok(RVal::DataFrame(df));
    }
    let Some(mut s) = shape_of(&x) else {
        return err!(Runtime, "attempt to set '{}' on an object with {} dimensions", if side == 1 { "rownames" } else { "colnames" },
            if side == 1 { "no" } else { "less than two" });
    };
    if side == 1 { s.rows = dim_labels(value, s.nrow, 1)?; } else { s.cols = dim_labels(value, s.ncol, 2)?; }
    Ok(match x {
        RVal::Matrix(mut m) => { m.row_names = s.rows; m.col_names = s.cols; RVal::Matrix(m) }
        // a table keeps its class
        mut v => {
            if let RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) = &mut v {
                match s.attrs().custom.remove("dimnames") {
                    Some(dn) => { at.custom.insert(Arc::from("dimnames"), dn); }
                    None => { at.custom.remove("dimnames"); }
                }
            }
            v
        }
    })
}

pub(crate) fn bi_colnames_set(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { set_side(gv(a, 0), 2, &assigned(a)) }
pub(crate) fn bi_rownames_set(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { set_side(gv(a, 0), 1, &assigned(a)) }

/// `dimnames(x) <- list(rows, cols)`; NULL removes both.
pub(crate) fn bi_dimnames_set(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let x = gv(a, 0);
    if let RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) = &x {
        if at.dim.as_ref().is_some_and(|d| d.len() > 2) { return with_dimnames(x, &assigned(a)); }
    }
    let (rows, cols) = match assigned(a) {
        RVal::Null => (RVal::Null, RVal::Null),
        RVal::List(items, _) if items.len() == 2 => (items[0].1.clone(), items[1].1.clone()),
        RVal::List(items, _) => return err!(Runtime, "length of 'dimnames' [{}] must match that of 'dims' [2]", items.len()),
        _ => return err!(Runtime, "'dimnames' must be a list"),
    };
    set_side(set_side(x, 1, &rows)?, 2, &cols)
}

/// `dim(x) <- c(nrow, ncol)`: the elements laid out column by column. Any
/// other number of dimensions is kept as an attribute; NULL gives a vector.
pub(crate) fn bi_dim_set(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let (x, value) = (gv(a, 0), assigned(a));
    let mut cells = cells_of(&x);
    if matches!(value, RVal::Null) { return Ok(cells); }
    let dim: Vec<usize> = value.as_reals()?.into_iter().map(|d| d.unwrap_or(0.0).max(0.0) as usize).collect();
    if let [nrow, ncol] = dim[..] { return with_shape(&cells, Shape { nrow, ncol, rows: None, cols: None }); }
    let total: usize = dim.iter().product();
    if dim.is_empty() { return err!(Runtime, "length-0 dimension vector is invalid"); }
    if total != rval_length(&cells) { return err!(Runtime, "dims [product {}] do not match the length of object [{}]", total, rval_length(&cells)); }
    if let RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) = &mut cells { at.dim = Some(dim); }
    Ok(cells)
}

/// Numbers with NA as NaN.
fn dense(v: &RVal) -> Result<Vec<f64>, R2Err> { Ok(v.as_reals()?.iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect()) }

/// `op` on every pair, x fastest.
fn pairs(xs: &[f64], ys: &[f64], op: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for &y in ys { out.extend(xs.iter().map(|&x| op(x, y))); }
    out
}

/// `outer(X, Y, FUN = "*")`, with the names of X and Y as dimnames. FUN is
/// called once on every pair, as in R; one that answers for a single pair
/// only is called pair by pair.
pub(crate) fn bi_outer(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let m = super::args::match_args("outer", a, &["X", "Y", "FUN", "..."])?;
    let (x, y) = (m.get("X").cloned().unwrap_or(RVal::Null), m.get("Y").cloned().unwrap_or(RVal::Null));
    let labels = |v: &RVal| match v {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => at.names.clone(),
        _ => None,
    };
    let (nx, ny) = (rval_length(&x), rval_length(&y));
    let shape = Shape { nrow: nx, ncol: ny, rows: labels(&x), cols: labels(&y) };
    let fun = match m.get("FUN") { Some(RVal::Character(s, _)) => s.first().cloned().flatten().map(|s| RVal::BuiltinFn(s)), other => other.cloned() }
        .unwrap_or_else(|| RVal::BuiltinFn(Arc::from("*")));
    if let RVal::BuiltinFn(f) = &fun {
        if matches!(f.as_ref(), "*" | "+" | "-" | "/" | "^") {
            let (xs, ys): (Vec<f64>, Vec<f64>) = (dense(&x)?, dense(&y)?);
            let data = match f.as_ref() {
                "*" => pairs(&xs, &ys, |x, y| x * y), "+" => pairs(&xs, &ys, |x, y| x + y),
                "-" => pairs(&xs, &ys, |x, y| x - y), "/" => pairs(&xs, &ys, |x, y| x / y),
                _ => pairs(&xs, &ys, smath::pow), // NA^0 and 1^NA are 1, as pow has it
            };
            return Ok(RVal::Matrix(shape.matrix(data)));
        }
    }
    let (x, y) = (cells_of(&x), cells_of(&y));
    let arg = |value: RVal| EvalArg { name: None, value };
    let more: Vec<EvalArg> = m.dots.iter().filter(|d| d.name.as_deref() != Some("_call")).cloned().collect();
    let with_more = |x: RVal, y: RVal| { let mut c = vec![arg(x), arg(y)]; c.extend(more.iter().cloned()); c };
    let all = with_more(take(&x, &(0..nx * ny).map(|k| k % nx).collect::<Vec<_>>()), take(&y, &(0..nx * ny).map(|k| k / nx).collect::<Vec<_>>()));
    let whole = e.call_fn(&fun, &all, env)?;
    if rval_length(&whole) == nx * ny { return with_shape(&whole, shape); }
    let mut parts = Vec::with_capacity(nx * ny);
    for k in 0..nx * ny { parts.push(arg(e.call_fn(&fun, &with_more(take(&x, &[k % nx]), take(&y, &[k / nx])), env)?)); }
    with_shape(&r2_data::concat::bi_c(&parts)?, shape)
}

/// The positions one subscript of a matrix selects along an axis.
pub(crate) fn axis(idx: Option<&RVal>, n: usize, names: &Names) -> Result<Vec<usize>, R2Err> {
    let Some(idx) = idx else { return Ok((0..n).collect()) };
    let (pos, new_names) = assign_positions(idx, n, names.as_deref())?;
    if !new_names.is_empty() || pos.iter().any(|p| *p >= n) { return err!(Index, "subscript out of bounds"); }
    Ok(pos)
}

impl Engine {
    /// `m[rows, cols] <- v` for a matrix of any cell type. An empty subscript
    /// takes the whole axis, and values recycle column by column. The cells
    /// widen to the type of `v`, so text turns a numeric matrix into text.
    pub(crate) fn assign_cells(&mut self, obj: &mut RVal, row: Option<&RVal>, col: Option<&RVal>, val: &RVal) -> Result<(), R2Err> {
        let Some(s) = shape_of(obj) else { return err!(Runtime, "incorrect number of subscripts on matrix"); };
        let (rows, cols) = (axis(row, s.nrow, &s.rows)?, axis(col, s.ncol, &s.cols)?);
        let len = rval_length(val);
        if rows.is_empty() || cols.is_empty() { return Ok(()); }
        if len == 0 { return err!(Runtime, "replacement has length zero"); }
        if (rows.len() * cols.len()) % len != 0 { return err!(Runtime, "number of items to replace is not a multiple of replacement length"); }
        let cells = cols.iter().flat_map(|j| rows.iter().map(move |i| j * s.nrow + i));
        let text = matches!(val, RVal::Character(..));
        if let (RVal::Matrix(m), false) = (&mut *obj, text) {
            let new = val.as_reals()?;
            for (k, at) in cells.enumerate() { m.data[at] = new[k % len].unwrap_or(r2_types::na::NA_CELL); }
            return Ok(());
        }
        let at: Vec<Real> = cells.map(|k| Some((k + 1) as f64)).collect();
        self.replace_cells(obj, &RVal::Numeric(at.into(), Attrs::default()), val)
    }

    /// `m[idx] <- v` for a matrix of any cell type, keeping its shape.
    pub(crate) fn replace_cells(&mut self, obj: &mut RVal, idx: &RVal, val: &RVal) -> Result<(), R2Err> {
        let Some(s) = shape_of(obj) else { return err!(Runtime, "incorrect number of subscripts on matrix"); };
        let new = self.replace_warned(&cells_of(obj), idx, val)?;
        if rval_length(&new) != s.nrow * s.ncol { return err!(Index, "subscript out of bounds"); }
        *obj = with_shape(&new, s)?;
        Ok(())
    }

    /// `name[i, j] <- v` written where the variable lives, for one cell and a
    /// value of the matrix's own type. False sends it down the general path.
    pub(crate) fn set_cell_in_place(&mut self, name: &Arc<str>, row: &RVal, col: &RVal, val: &RVal) -> bool {
        let (Some(i), Some(j)) = (crate::assign::one_position(row), crate::assign::one_position(col)) else { return false };
        let frame = match self.frames.last() { Some(f) => f.clone(), None => self.global_env.clone() };
        if frame.locked { return false; }
        let Ok(mut b) = frame.bindings.write() else { return false };
        let Some(slot) = b.get_mut(name.as_ref()) else { return false };
        let cell = |at: &Attrs| match at.dim.as_deref() {
            Some(&[r, c]) if i <= r && j <= c && at.class.is_none() => Some((j - 1) * r + i - 1),
            _ => None,
        };
        match (slot, val) {
            (RVal::Matrix(m), RVal::Numeric(v, _)) if v.len() == 1 && i <= m.nrow && j <= m.ncol => { let k = (j - 1) * m.nrow + i - 1; m.data[k] = v[0].unwrap_or(r2_types::na::NA_CELL); true }
            (RVal::Matrix(m), RVal::Integer(v, _)) if v.len() == 1 && i <= m.nrow && j <= m.ncol => { let k = (j - 1) * m.nrow + i - 1; m.data[k] = v[0].map_or(r2_types::na::NA_CELL, f64::from); true }
            (RVal::Logical(x, at), RVal::Logical(v, _)) if v.len() == 1 => cell(at).map(|k| (&mut **x)[k] = v[0]).is_some(),
            (RVal::Character(x, at), RVal::Character(v, _)) if v.len() == 1 => cell(at).map(|k| (&mut **x)[k] = v[0].clone()).is_some(),
            _ => false,
        }
    }
}
