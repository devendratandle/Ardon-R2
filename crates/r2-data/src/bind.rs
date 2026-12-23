//! cbind / rbind — Phase R.2 step 1.
//!
//! Both behave dual-mode:
//!   - All inputs are `data.frame` → returns a `data.frame` (column-typed,
//!     preserves names and types per column).
//!   - Otherwise → returns a `Matrix` (numeric, contiguous f64 buffer).
//!
//! Keeps r2-engine's existing semantics bit-for-bit; only the location of
//! the code changes.

use r2_types::*;
use std::borrow::Cow;
use std::sync::Arc;

fn rows_differ(a: usize, b: usize) -> R2Err {
    R2Err { msg: format!("arguments imply differing number of rows: {a}, {b}"), kind: ErrKind::Runtime }
}

fn all_dataframes(a: &[EvalArg]) -> bool {
    !a.is_empty() && a.iter().all(|x| matches!(x.value, RVal::DataFrame(_)))
}

/// One argument of a matrix `cbind`/`rbind`: its cells, and what it brings of
/// the shared side and of the side being joined.
struct Block<'a> { value: RVal, shape: Option<Shape>, name: Option<&'a Arc<str>>, names: Names, arg: usize }

/// The matrix form of `cbind` (`by_col`) and `rbind`: text if any argument is
/// text, logical if all are, else numbers. Matrices fix the shared extent, and
/// vectors recycle to it.
fn bind_cells(a: &[EvalArg], by_col: bool) -> Result<RVal, R2Err> {
    let fail = |msg: String| Err(R2Err { msg, kind: ErrKind::Runtime });
    let side = if by_col { "rows" } else { "columns" };
    let mut blocks = Vec::with_capacity(a.len());
    for (i, x) in a.iter().enumerate() {
        if matches!(x.value, RVal::Null) { continue; }
        // a factor contributes its codes, as in R
        let value = match &x.value {
            RVal::Factor(f) => RVal::Integer(f.codes.iter().map(|c| c.map(|c| c as i32 + 1)).collect(), Attrs::default()),
            v @ (RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..) | RVal::Character(..) | RVal::Matrix(_)) => v.clone(),
            v => return Err(R2Err { msg: format!("cbind/rbind: cannot coerce {} to a matrix", v.type_name()), kind: ErrKind::Type }),
        };
        let names = match &value {
            RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => at.names.clone(),
            _ => None,
        };
        blocks.push(Block { shape: shape_of(&value), value, name: x.name.as_ref(), names, arg: i + 1 });
    }
    if blocks.is_empty() { return Ok(RVal::Null); }
    let shared = |s: &Shape| if by_col { s.nrow } else { s.ncol };
    let mut fixed = None;
    for b in &blocks {
        let Some(s) = &b.shape else { continue };
        match fixed {
            Some(e) if e != shared(s) => return fail(format!("number of {side} of matrices must match (see arg {})", b.arg)),
            _ => fixed = Some(shared(s)),
        }
    }
    let extent = fixed.unwrap_or_else(|| blocks.iter().map(|b| rval_length(&b.value)).max().unwrap_or(0));
    // an empty vector drops out unless everything is empty
    blocks.retain(|b| b.shape.is_some() || extent == 0 || rval_length(&b.value) > 0);
    let mut own = None; // names of the shared side: a matrix's, else a vector's
    let mut joined: Vec<Arc<str>> = Vec::new();
    let (mut widths, mut any_names) = (Vec::with_capacity(blocks.len()), false);
    for b in &blocks {
        let (width, along, across) = match &b.shape {
            Some(s) if by_col => (s.ncol, s.cols.clone(), s.rows.clone()),
            Some(s) => (s.nrow, s.rows.clone(), s.cols.clone()),
            None => {
                let n = rval_length(&b.value);
                if n > 0 && extent % n != 0 { r2_types::na::warn(format!("number of {side} of result is not a multiple of vector length (arg {})", b.arg)); }
                (1, b.name.map(|n| vec![n.clone()]), b.names.clone().filter(|n| n.len() == extent))
            }
        };
        if own.is_none() { own = across; }
        any_names |= along.is_some();
        joined.extend(along.unwrap_or_else(|| vec![Arc::from(""); width]));
        widths.push(width);
    }
    let total: usize = widths.iter().sum();
    let joined = any_names.then_some(joined);
    let shape = if by_col { Shape { nrow: extent, ncol: total, rows: own, cols: joined } } else { Shape { nrow: total, ncol: extent, rows: joined, cols: own } };
    macro_rules! laid { ($parts:expr) => {{
        let parts = $parts;
        let mut out = Vec::with_capacity(extent * total);
        if by_col {
            for (p, w) in parts.iter().zip(&widths) { 
                if p.len() == extent * w { out.extend_from_slice(p); }
                else if !p.is_empty() { out.extend((0..extent * w).map(|k| p[k % p.len()].clone())); }
            }
        } else {
            for j in 0..extent {
                for ((p, w), b) in parts.iter().zip(&widths).zip(&blocks) {
                    if b.shape.is_some() { out.extend_from_slice(&p[j * w..(j + 1) * w]); } else { out.push(p[j % p.len()].clone()); }
                }
            }
        }
        out
    }} }
    if blocks.iter().any(|b| matches!(b.value, RVal::Character(..))) {
        let cells: Vec<Character> = laid!(blocks.iter().map(|b| labels_of(&cells_of(&b.value))).collect::<Vec<_>>());
        return with_shape(&RVal::Character(cells.into(), Attrs::default()), shape);
    }
    if blocks.iter().all(|b| matches!(b.value, RVal::Logical(..))) {
        let cells: Vec<Logical> = laid!(blocks.iter().map(|b| b.value.as_logicals()).collect::<Result<Vec<_>, _>>()?);
        return with_shape(&RVal::Logical(cells.into(), Attrs::default()), shape);
    }
    // numbers go straight from a matrix's own cells
    let parts: Vec<Cow<[f64]>> = blocks.iter().map(|b| Ok(match &b.value {
        RVal::Matrix(m) => Cow::Borrowed(&m.data[..]),
        v => Cow::Owned(v.as_reals()?.iter().map(|x| x.unwrap_or(f64::NAN)).collect()),
    })).collect::<Result<_, R2Err>>()?;
    Ok(RVal::Matrix(shape.matrix(laid!(parts))))
}

/// rbind — stack rows. data.frame path stacks per-column with type checks;
/// matrix path stacks blocks (vectors become 1-row 1-col-per-element matrices).
/// A column's values as text: a factor's labels, numbers as R prints them.
fn labels_of(v: &RVal) -> Vec<Option<Arc<str>>> {
    match v {
        RVal::Factor(f) => f.codes.iter().map(|c| c.and_then(|k| f.levels.get(k as usize).cloned())).collect(),
        RVal::Character(c, _) => c.to_vec(),
        other => factor_labels(other).map(|(l, _)| l).unwrap_or_default(),
    }
}

/// `f` followed by `more`; a label it has not seen becomes a new level.
fn extend_factor(f: &Factor, more: &[Option<Arc<str>>]) -> Factor {
    let mut out = f.clone();
    for label in more {
        let code = label.as_ref().map(|l| match out.levels.iter().position(|x| x == l) {
            Some(k) => k as u32,
            None => { out.levels.push(l.clone()); (out.levels.len() - 1) as u32 }
        });
        out.codes.push(code);
    }
    out
}

pub fn bi_rbind(a: &[EvalArg]) -> Result<RVal, R2Err> {
    if a.is_empty() {
        return Err(R2Err { msg: "rbind: needs at least one argument".into(), kind: ErrKind::Runtime });
    }

    if all_dataframes(a) {
        let mut iter = a.iter();
        let first = match &iter.next().unwrap().value {
            RVal::DataFrame(df) => df.clone(),
            _ => unreachable!(),
        };
        let ncol = first.ncol();
        let mut columns: Vec<(Arc<str>, RVal)> = first.columns.clone();
        for arg in iter {
            let df = match &arg.value {
                RVal::DataFrame(df) => df.clone(),
                _ => unreachable!(),
            };
            if df.ncol() != ncol {
                return Err(R2Err {
                    msg: format!("rbind: column count mismatch ({} vs {})", ncol, df.ncol()),
                    kind: ErrKind::Runtime,
                });
            }
            // R matches the columns by name when both frames have the same names
            let same_names = columns.iter().all(|(n, _)| df.columns.iter().any(|(m, _)| m == n));
            for i in 0..ncol {
                let (cur_name, cur_col) = columns[i].clone();
                let (name, col2) = if same_names {
                    df.columns.iter().find(|(m, _)| *m == cur_name).expect("checked above")
                } else {
                    &df.columns[i]
                };
                let merged = match (&cur_col, col2) {
                    (RVal::Numeric(v1, _),   RVal::Numeric(v2, _))   => { let mut v = v1.as_vec().clone(); v.extend(v2.as_vec()); RVal::Numeric(v.into(), Attrs::default()) }
                    (RVal::Integer(v1, _),   RVal::Integer(v2, _))   => { let mut v = v1.as_vec().clone(); v.extend(v2.as_vec()); RVal::Integer(v.into(), Attrs::default()) }
                    (RVal::Numeric(_, _) | RVal::Integer(_, _), RVal::Numeric(_, _) | RVal::Integer(_, _)) => {
                        let mut v = cur_col.as_reals()?; v.extend(col2.as_reals()?); RVal::Numeric(v.into(), Attrs::default())
                    }
                    (RVal::Character(v1, _), RVal::Character(v2, _)) => { let mut v = v1.clone(); v.extend(v2.clone());  RVal::Character(v, Attrs::default()) }
                    (RVal::Logical(v1, _),   RVal::Logical(v2, _))   => { let mut v = v1.as_vec().clone(); v.extend(v2.as_vec()); RVal::Logical(v.into(), Attrs::default()) }
                    // a factor takes the other factor's levels after its own, or
                    // new text values as levels in order of appearance
                    (RVal::Factor(f), other) => {
                        let mut f = f.clone();
                        if let RVal::Factor(g) = other {
                            for l in &g.levels { if !f.levels.contains(l) { f.levels.push(l.clone()); } }
                        }
                        RVal::Factor(extend_factor(&f, &labels_of(other)))
                    }
                    (RVal::Character(v1, _), RVal::Factor(_)) => { let mut v = v1.clone(); v.extend(labels_of(col2)); RVal::Character(v, Attrs::default()) }
                    _ => return Err(R2Err {
                        msg: format!("rbind: incompatible column types at '{}'", name),
                        kind: ErrKind::Type,
                    }),
                };
                columns[i] = (cur_name, merged);
            }
        }
        return Ok(RVal::DataFrame(DataFrame { columns, row_names: None }));
    }

    bind_cells(a, false)
}

/// cbind — append columns. data.frame path concatenates columns;
/// matrix path stacks blocks side-by-side, preserving column names.
pub fn bi_cbind(a: &[EvalArg]) -> Result<RVal, R2Err> {
    if a.is_empty() {
        return Err(R2Err { msg: "cbind: needs at least one argument".into(), kind: ErrKind::Runtime });
    }

    // data.frame path: if ANY argument is a data.frame, the result is a
    // data.frame — non-df args (vectors) are appended as new columns
    // (named by their argument name, else V<n>). R's `cbind(df, x=...)`.
    if a.iter().any(|x| matches!(&x.value, RVal::DataFrame(_))) {
        let nrow = a.iter().find_map(|x| match &x.value {
            RVal::DataFrame(d) => Some(d.nrow()), _ => None,
        }).unwrap_or(0);
        let mut columns: Vec<(Arc<str>, RVal)> = Vec::new();
        for arg in a {
            match &arg.value {
                RVal::DataFrame(df) => {
                    if df.nrow() != nrow {
                        return Err(rows_differ(nrow, df.nrow()));
                    }
                    columns.extend(df.columns.clone());
                }
                RVal::Null => {}
                RVal::Matrix(m) => {
                    if m.nrow != nrow { return Err(rows_differ(nrow, m.nrow)); }
                    for j in 0..m.ncol {
                        let name = m.col_names.as_ref().map_or_else(|| Arc::from((j + 1).to_string().as_str()), |c| c[j].clone());
                        let col: Vec<Real> = m.data[j * nrow..(j + 1) * nrow].iter().map(|x| if x.is_nan() { None } else { Some(*x) }).collect();
                        columns.push((name, RVal::Numeric(col.into(), Attrs::default())));
                    }
                }
                other => {
                    let name = arg.name.clone()
                        .unwrap_or_else(|| Arc::from(format!("V{}", columns.len() + 1).as_str()));
                    // a length that fits the rows repeats; any other is an error
                    let len = rval_length(other);
                    let column = if len == nrow { other.clone() }
                        else if len == 0 || nrow % len != 0 { return Err(rows_differ(nrow, len)) }
                        else { take_classed(other, &(0..nrow).map(|i| i % len).collect::<Vec<_>>()) };
                    columns.push((name, column));
                }
            }
        }
        let row_names = a.iter().find_map(|x| match &x.value { RVal::DataFrame(d) => d.row_names.clone(), _ => None });
        return Ok(RVal::DataFrame(DataFrame { columns, row_names }));
    }

    bind_cells(a, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnum_args(vs: &[f64]) -> Vec<EvalArg> {
        vec![EvalArg {
            name: None,
            value: RVal::Numeric(vs.iter().map(|x| Some(*x)).collect(), Attrs::default()),
        }]
    }

    #[test]
    fn cbind_two_vectors_makes_2col_matrix() {
        let a = vec![
            EvalArg { name: None, value: RVal::Numeric(vec![Some(1.0), Some(2.0), Some(3.0)].into(), Attrs::default()) },
            EvalArg { name: None, value: RVal::Numeric(vec![Some(4.0), Some(5.0), Some(6.0)].into(), Attrs::default()) }.into(),
        ];
        let r = bi_cbind(&a).expect("ok");
        match r {
            RVal::Matrix(m) => {
                assert_eq!(m.nrow, 3);
                assert_eq!(m.ncol, 2);
                assert_eq!(*m.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            }
            other => panic!("expected Matrix, got {:?}", other.type_name()),
        }
    }

    #[test]
    fn rbind_matrices_must_agree_and_vectors_recycle() {
        let matrix = |ncol| EvalArg { name: None, value: RVal::Matrix(Matrix::new(vec![1.0; 2 * ncol], 2, ncol)) };
        let e = bi_rbind(&[matrix(2), matrix(3)]).unwrap_err();
        assert!(e.msg.contains("number of columns of matrices must match (see arg 2)"), "{}", e.msg);

        let vector = |v: &[f64]| EvalArg { name: None, value: RVal::Numeric(v.iter().map(|x| Some(*x)).collect(), Attrs::default()) };
        match bi_rbind(&[vector(&[1.0, 2.0]), vector(&[3.0, 4.0, 5.0])]).unwrap() {
            RVal::Matrix(m) => {
                assert_eq!((m.nrow, m.ncol), (2, 3));
                assert_eq!(*m.data, vec![1.0, 3.0, 2.0, 4.0, 1.0, 5.0]);
            }
            other => panic!("expected a matrix, got {}", other.type_name()),
        }
    }

    #[test]
    fn cbind_single_arg_round_trip() {
        let r = bi_cbind(&rnum_args(&[1.0, 2.0, 3.0])).expect("ok");
        match r {
            RVal::Matrix(m) => assert_eq!(m.ncol, 1),
            other => panic!("expected Matrix, got {:?}", other.type_name()),
        }
    }
}
