//! Subscripting / extraction methods — `[`, `[[`, `$`, matrix and
//! data.frame indexing, positive/negative subscript resolution. Extracted
//! from lib.rs as a second `impl Engine` block.

#![allow(clippy::all)]
use std::sync::Arc;
use r2_types::*;
use crate::Engine;
use crate::err;
use crate::ops_frame::frame_masked;

impl Engine {
    pub(crate) fn index_obj(&self, obj: &RVal, idx: &[Option<RVal>]) -> Result<RVal, R2Err> {
        if idx.len()==1 {
            if let Some(i) = &idx[0] {
                // 1D indexing of a Matrix → column-major linear access, returning a Numeric vector
                if let RVal::Matrix(m) = obj {
                    // `m[m > 2]`: a mask of the matrix's own size, nothing missing
                    if let RVal::Logical(mask, _) = i {
                        if mask.len() == m.data.len() && mask.iter().all(|b| b.is_some()) {
                            let out = r2_kernel::pick(&m.data, mask);
                            if !out.iter().any(|v| v.is_nan()) { return Ok(RVal::Numeric(Reals::from_dense_f64(out), Attrs::default())); }
                        }
                    }
                    let out: Vec<Real> = self.selection(obj, i)?.iter().map(|c| {
                        c.and_then(|k| Some(m.data[k]).filter(|v| !v.is_nan()))
                    }).collect();
                    return Ok(RVal::Numeric(out.into(), Attrs::default()));
                }
                // `fit[c("a", "b")]` on a model's components (a list goes through
                // index_1d): the named elements, as a list; an absent one is NULL.
                if let (RVal::TypeInstance(_), RVal::Character(names, _)) = (obj, i) {
                    let pick = |n: &str| -> RVal { match obj {
                        RVal::List(items, _) => items.iter().find(|(k, _)| k.as_deref() == Some(n)).map(|(_, v)| v.clone()),
                        RVal::TypeInstance(t) => t.fields.get(n).cloned(),
                        _ => None,
                    }.unwrap_or(RVal::Null) };
                    return Ok(RVal::list(names.iter().map(|n| {
                        let n = n.clone().unwrap_or_else(|| Arc::from("NA"));
                        let v = pick(&n);
                        let found = !matches!(v, RVal::Null);
                        (if found { Some(n) } else { None }, v) // R names an absent element NA
                    }).collect()));
                }
                // Single-bracket on a data.frame selects COLUMNS (by name,
                // position, or logical mask) and returns a data.frame — R's
                // `df[cols]` semantics, distinct from `df[[col]]`.
                if let RVal::DataFrame(df) = obj {
                    if let Some(cells) = frame_masked(df, i) { return Ok(cells); }
                    return self.df_select_cols(df, i);
                }
                return self.index_1d(obj, i);
            }
        }
        if idx.len()==2 {
            if let RVal::DataFrame(df) = obj { return self.index_df(df, &idx[0], &idx[1], None); }
            if let RVal::Matrix(m) = obj { return self.index_matrix(m, &idx[0], &idx[1]); }
            if let Some(r) = self.index_shaped(obj, &idx[0], &idx[1]) { return r; }
        }
        err!(Runtime, "invalid indexing")
    }

    /// `x[i, j, drop = ]`: with FALSE one row or column stays two-dimensional.
    pub(crate) fn index_kept(&self, obj: &RVal, row: &Option<RVal>, col: &Option<RVal>, drop: bool) -> Result<RVal, R2Err> {
        if let RVal::DataFrame(df) = obj { return self.index_df(df, row, col, Some(drop)); }
        let Some(s) = shape_of(obj).filter(|_| !drop) else { return self.index_obj(obj, &[row.clone(), col.clone()]) };
        let rows = crate::builtins::cells::axis(row.as_ref(), s.nrow, &s.rows)?;
        let cols = crate::builtins::cells::axis(col.as_ref(), s.ncol, &s.cols)?;
        let at: Vec<usize> = cols.iter().flat_map(|j| rows.iter().map(move |i| j * s.nrow + i)).collect();
        let pick = |n: &Names, keep: &[usize]| n.as_ref().map(|n| keep.iter().map(|&k| n[k].clone()).collect::<Vec<_>>());
        with_shape(&take(&cells_of(obj), &at), Shape { nrow: rows.len(), ncol: cols.len(), rows: pick(&s.rows, &rows), cols: pick(&s.cols, &cols) })
    }

    /// `g[i, j]` of a logical or character vector with two dimensions: the
    /// matrix of positions is indexed as a matrix, and the elements at the
    /// positions it keeps are taken, keeping the shape when it stays 2-D.
    fn index_shaped(&self, obj: &RVal, row: &Option<RVal>, col: &Option<RVal>) -> Option<Result<RVal, R2Err>> {
        let Shape { nrow, ncol, rows, cols } = shape_of(obj)?;
        let mut positions = Matrix::new((0..nrow * ncol).map(|k| k as f64).collect(), nrow, ncol);
        // dimnames let a table be read by label: t["6", "4"]
        positions.row_names = rows;
        positions.col_names = cols;
        let picked = match self.index_matrix(&positions, row, col) { Ok(v) => v, Err(e) => return Some(Err(e)) };
        let (keep, at) = match &picked {
            RVal::Matrix(m) => (m.data.iter().map(|k| (!k.is_nan()).then_some(*k as usize)).collect::<Vec<_>>(), shape_of(&picked).map(|s| s.attrs())),
            other => (other.as_reals().ok()?.iter().map(|k| k.map(|k| k as usize)).collect(), match other { RVal::Numeric(_, at) if at.names.is_some() => Some(Attrs { names: at.names.clone(), ..Default::default() }), _ => None }),
        };
        Some(select(obj, &keep).map(|v| match (v, at) {
            (RVal::Logical(x, _), Some(d)) => RVal::Logical(x, d),
            (RVal::Character(x, _), Some(d)) => RVal::Character(x, d),
            (RVal::Integer(x, _), Some(d)) => RVal::Integer(x, d),
            (RVal::Numeric(x, _), Some(d)) => RVal::Numeric(x, d),
            (v, _) => v,
        }))
    }
    /// `df[cols]` — select columns by name / position / logical mask,
    /// returning a data.frame.
    fn df_select_cols(&self, df: &DataFrame, idx: &RVal) -> Result<RVal, R2Err> {
        let cols: Vec<(Arc<str>, RVal)> = match idx {
            RVal::Character(names, _) => {
                let mut out = Vec::new();
                for nm in names.iter().flatten() {
                    match df.get_col(nm.as_ref()) {
                        Some(v) => out.push((nm.clone(), v.clone())),
                        None => return err!(Runtime, "undefined columns selected: '{}'", nm),
                    }
                }
                out
            }
            RVal::Logical(mask, _) => df.columns.iter().enumerate()
                .filter(|(i, _)| mask.get(*i).and_then(|m| *m) == Some(true))
                .map(|(_, c)| c.clone()).collect(),
            _ => {
                let pos = self.as_reals(idx)?;
                pos.iter().filter_map(|p| p.and_then(|v| {
                    let i = v as usize;
                    if i >= 1 { df.columns.get(i - 1).cloned() } else { None }
                })).collect()
            }
        };
        Ok(RVal::DataFrame(DataFrame { columns: cols, row_names: df.row_names.clone() }))
    }
    /// `x[[i]]` — extract a single list/data.frame element (by name or
    /// position) or a single atomic element.
    pub(crate) fn dbl_index(&self, obj: &RVal, idx: &RVal) -> Result<RVal, R2Err> {
        match obj {
            RVal::List(items, _) => {
                if let RVal::Character(cv, _) = idx {
                    if let Some(Some(name)) = cv.first() {
                        for (n, v) in items { if n.as_deref() == Some(name.as_ref()) { return Ok(v.clone()); } }
                        return err!(Runtime, "subscript out of bounds: '{}'", name);
                    }
                }
                let i = self.as_reals(idx)?.first().copied().flatten().unwrap_or(0.0) as usize;
                items.get(i.wrapping_sub(1)).map(|(_, v)| v.clone())
                    .ok_or_else(|| R2Err { msg: "subscript out of bounds".into(), kind: ErrKind::Runtime })
            }
            // `fit[["coefficients"]]`: a model object's component by name,
            // as `fit$coefficients` (R's fitted models are lists).
            RVal::TypeInstance(inst) if matches!(idx, RVal::Character(..)) => {
                let RVal::Character(cv, _) = idx else { unreachable!() };
                let name = cv.first().cloned().flatten().unwrap_or_else(|| Arc::from(""));
                inst.fields.get(name.as_ref()).cloned().ok_or_else(|| R2Err {
                    msg: format!("subscript out of bounds: '{name}'"), kind: ErrKind::Runtime })
            }
            RVal::DataFrame(df) => {
                if let RVal::Character(cv, _) = idx {
                    if let Some(Some(name)) = cv.first() {
                        return df.get_col(name.as_ref()).cloned()
                            .ok_or_else(|| R2Err { msg: format!("undefined column '{}'", name), kind: ErrKind::Runtime });
                    }
                }
                let i = self.as_reals(idx)?.first().copied().flatten().unwrap_or(0.0) as usize;
                df.columns.get(i.wrapping_sub(1)).map(|(_, v)| v.clone())
                    .ok_or_else(|| R2Err { msg: "subscript out of bounds".into(), kind: ErrKind::Runtime })
            }
            // a result read as the list it is in R: `a[["F value"]]`, `fit[[1]]`
            RVal::TypeInstance(inst) => {
                let names = crate::builtins::attrs::field_names(inst);
                let name = match idx {
                    RVal::Character(cv, _) => cv.first().cloned().flatten(),
                    _ => {
                        let i = self.as_reals(idx)?.first().copied().flatten().unwrap_or(0.0) as usize;
                        names.get(i.wrapping_sub(1)).cloned()
                    }
                };
                name.and_then(|n| inst.fields.get(&n).cloned())
                    .ok_or_else(|| R2Err { msg: "subscript out of bounds".into(), kind: ErrKind::Runtime })
            }
            _ => {
                // `v[["name"]]` on a named atomic vector: resolve the name
                // against the names attribute (R drops names on `[[`).
                if let RVal::Character(cv, _) = idx {
                    if let Some(Some(name)) = cv.first() {
                        let names = match obj {
                            RVal::Numeric(_, at) | RVal::Character(_, at)
                            | RVal::Integer(_, at) | RVal::Logical(_, at) => at.names.clone(),
                            _ => None,
                        };
                        let pos = names.as_ref().and_then(|ns| {
                            ns.iter().position(|n| n.as_ref() == name.as_ref())
                        });
                        return match pos {
                            Some(p) => self.index_obj(obj, &[Some(rnum(p as f64 + 1.0))]).map(without_names),
                            None => err!(Runtime, "subscript out of bounds: '{}'", name),
                        };
                    }
                }
                let i = self.as_reals(idx)?.first().copied().flatten().unwrap_or(0.0);
                self.index_obj(obj, &[Some(rnum(i))]).map(without_names)
            }
        }
    }
    /// Resolve a numeric subscript to 0-based kept positions. Supports R's
    /// NEGATIVE (exclusion) indexing: all-negative → keep everything except
    /// those positions; otherwise positive 1-based selection.
    pub(crate) fn resolve_subscript(&self, idx: &RVal, n: usize) -> Result<Vec<usize>, R2Err> {
        if let RVal::Logical(mask, _) = idx {
            return Ok(mask_positions(mask, n).into_iter().filter(|&i| i != ABSENT).collect());
        }
        let pos = self.as_reals(idx)?;
        let any_neg = pos.iter().any(|p| matches!(p, Some(v) if *v < 0.0));
        Ok(if any_neg {
            let excl: std::collections::HashSet<usize> = pos.iter()
                .filter_map(|p| p.and_then(|v| { let k = (-v) as usize; if k >= 1 && k <= n { Some(k - 1) } else { None } }))
                .collect();
            (0..n).filter(|i| !excl.contains(i)).collect()
        } else {
            pos.iter().filter_map(|p| p.and_then(|v| { let i = v as usize; if i >= 1 && i <= n { Some(i - 1) } else { None } })).collect()
        })
    }

    fn index_matrix(&self, m: &Matrix, row: &Option<RVal>, col: &Option<RVal>) -> Result<RVal, R2Err> {
        // Resolve rows
        // a label reads the row or column of that name: m["r1", "c2"]
        let by_name = |idx: &RVal, names: &Option<Vec<Arc<str>>>, side: &str| -> Option<Result<Vec<usize>, R2Err>> {
            let RVal::Character(keys, _) = idx else { return None };
            Some(keys.iter().map(|k| {
                let k = k.as_deref().unwrap_or("NA");
                names.as_ref().and_then(|ns| ns.iter().position(|n| n.as_ref() == k))
                    .ok_or_else(|| R2Err { msg: format!("subscript out of bounds: no {} named '{}'", side, k), kind: ErrKind::Index })
            }).collect())
        };
        if let Some(r) = row.as_ref().and_then(|i| by_name(i, &m.row_names, "row")) {
            let rows = r?;
            let cols = match col { Some(c) => match by_name(c, &m.col_names, "column") { Some(c) => c?, None => self.resolve_subscript(c, m.ncol)? }, None => (0..m.ncol).collect() };
            let pos = |v: &[usize]| RVal::Numeric(v.iter().map(|i| Some(*i as f64 + 1.0)).collect(), Attrs::default());
            return self.index_matrix(m, &Some(pos(&rows)), &Some(pos(&cols)));
        }
        if let Some(c) = col.as_ref().and_then(|i| by_name(i, &m.col_names, "column")) {
            let cols = c?;
            let pos = RVal::Numeric(cols.iter().map(|i| Some(*i as f64 + 1.0)).collect(), Attrs::default());
            return self.index_matrix(m, row, &Some(pos));
        }
        let keep_rows: Vec<usize> = match row {
            None => (0..m.nrow).collect(),
            Some(RVal::Logical(mask, _)) if mask.len() > m.nrow => return err!(Index, "(subscript) logical subscript too long"),
            Some(RVal::Logical(mask, _)) => mask_positions(mask, m.nrow),
            Some(idx) => self.resolve_subscript(idx, m.nrow)?,
        };
        // Resolve columns
        let keep_cols: Vec<usize> = match col {
            None => (0..m.ncol).collect(),
            Some(RVal::Logical(mask, _)) if mask.len() > m.ncol => return err!(Index, "(subscript) logical subscript too long"),
            Some(RVal::Logical(mask, _)) => mask_positions(mask, m.ncol),
            Some(idx) => self.resolve_subscript(idx, m.ncol)?,
        };
        let cell = |i: usize, j: usize| if i == ABSENT || j == ABSENT { f64::NAN } else { m.data[j * m.nrow + i] };
        let labels = |ns: &Vec<Arc<str>>, keep: &[usize]| -> Vec<Arc<str>> {
            keep.iter().map(|&k| ns.get(k).cloned().unwrap_or_else(|| Arc::from("<NA>"))).collect()
        };
        // Single element → scalar Numeric
        if keep_rows.len() == 1 && keep_cols.len() == 1 {
            let v = cell(keep_rows[0], keep_cols[0]);
            return Ok(RVal::Numeric(vec![if v.is_nan() { None } else { Some(v) }].into(), Attrs::default()));
        }
        // Single column or single row → drop to vector (R's default `drop=TRUE`),
        // named by the other dimension's names, as R names it
        let named = |names: &Option<Vec<Arc<str>>>, keep: &[usize]| Attrs {
            names: names.as_ref().map(|ns| labels(ns, keep)),
            ..Default::default()
        };
        if keep_cols.len() == 1 {
            let j = keep_cols[0];
            let out: Vec<Real> = keep_rows.iter().map(|&i| {
                let v = cell(i, j);
                if v.is_nan() { None } else { Some(v) }
            }).collect();
            return Ok(RVal::Numeric(out.into(), named(&m.row_names, &keep_rows)));
        }
        if keep_rows.len() == 1 {
            let i = keep_rows[0];
            let out: Vec<Real> = keep_cols.iter().map(|&j| {
                let v = cell(i, j);
                if v.is_nan() { None } else { Some(v) }
            }).collect();
            return Ok(RVal::Numeric(out.into(), named(&m.col_names, &keep_cols)));
        }
        // General submatrix → Matrix (column-major)
        let mut data = Vec::with_capacity(keep_rows.len() * keep_cols.len());
        for &j in &keep_cols {
            for &i in &keep_rows {
                data.push(cell(i, j));
            }
        }
        let mut out = Matrix::new(data, keep_rows.len(), keep_cols.len());
        if let Some(cn) = &m.col_names {
            out.col_names = Some(labels(cn, &keep_cols));
        }
        if let Some(rn) = &m.row_names {
            out.row_names = Some(labels(rn, &keep_rows));
        }
        Ok(RVal::Matrix(out))
    }
    /// `x[i]`. Names and lists take the general route through a selection; an
    /// unnamed vector stays on the direct one, which is the hot path.
    fn index_1d(&self, obj: &RVal, idx: &RVal) -> Result<RVal, R2Err> {
        let keeps_attrs = match obj {
            RVal::List(..) => true,
            RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Character(_, at) | RVal::Logical(_, at) => {
                at.names.is_some() || matches!(at.class.as_deref(), Some("Date" | "POSIXct"))
            }
            _ => false,
        };
        let plain_mask = match idx {
            RVal::Logical(mask, _) => mask.len() == r2_types::rval_length(obj) && mask.iter().all(|m| m.is_some()),
            _ => true,
        };
        if keeps_attrs || !plain_mask || matches!(idx, RVal::Character(..)) {
            let chosen = self.selection(obj, idx)?;
            return select(obj, &chosen);
        }
        self.index_plain(obj, idx)
    }

    /// The 0-based elements `idx` chooses, in order; `None` is an NA or a position
    /// past the end, which give NA.
    fn selection(&self, obj: &RVal, idx: &RVal) -> Result<Vec<Option<usize>>, R2Err> {
        let n = r2_types::rval_length(obj);
        match idx {
            RVal::Character(keys, _) => {
                let names = element_names(obj);
                Ok(keys.iter().map(|k| {
                    let (k, names) = (k.as_ref()?, names.as_ref()?);
                    names.iter().position(|nm| nm == k)
                }).collect())
            }
            RVal::Logical(mask, _) => {
                if mask.is_empty() { return Ok(Vec::new()); }
                let mut out = Vec::new();
                for i in 0..n.max(mask.len()) {
                    match mask[i % mask.len()] {
                        Some(true) => out.push(if i < n { Some(i) } else { None }),
                        Some(false) => {}
                        None => out.push(None),
                    }
                }
                Ok(out)
            }
            RVal::Factor(f) => Ok(f.codes.iter().map(|c| c.map(|k| k as usize).filter(|&k| k < n)).collect()),
            _ => {
                let pos = self.as_reals(idx)?;
                if pos.iter().any(|p| matches!(p, Some(v) if *v < 0.0)) {
                    return Ok(self.resolve_subscript(idx, n)?.into_iter().map(Some).collect());
                }
                Ok(pos.iter().filter(|p| !matches!(p, Some(v) if *v < 1.0)).map(|p| {
                    p.map(|v| v as usize - 1).filter(|&k| k < n)
                }).collect())
            }
        }
    }

    fn index_plain(&self, obj: &RVal, idx: &RVal) -> Result<RVal, R2Err> { match idx { RVal::Logical(mask,_) => self.logical_sub(obj,mask), RVal::Factor(f) => { let pos: Vec<Real> = f.codes.iter().map(|&c| c.map(|i| i as f64 + 1.0)).collect(); self.pos_sub(obj, &pos) } _ => { let pos = self.as_reals(idx)?; if pos.iter().any(|p| matches!(p, Some(v) if *v < 0.0)) { let keep = self.resolve_subscript(idx, r2_types::rval_length(obj))?; let pos1: Vec<Real> = keep.iter().map(|&i| Some((i+1) as f64)).collect(); self.pos_sub(obj, &pos1) } else { self.pos_sub(obj,&pos) } } } }
    fn pos_sub(&self, obj: &RVal, pos: &[Real]) -> Result<RVal, R2Err> { match obj { RVal::Numeric(v,_) => { let mut r = Vec::new(); for p in pos { match p { Some(i) => { let i = *i as usize; if i==0 { continue; } if i>v.len() { r.push(None); } else { r.push(v[i-1]); } } None => r.push(None), } } Ok(RVal::Numeric(r.into(), Attrs::default())) } RVal::Character(v,_) => { let mut r = Vec::new(); for p in pos { match p { Some(i) => { let i = *i as usize; if i==0 { continue; } if i>v.len() { r.push(None); } else { r.push(v[i-1].clone()); } } None => r.push(None), } } Ok(RVal::Character(r.into(), Attrs::default())) } RVal::Integer(v,_) => { let mut r = Vec::new(); for p in pos { match p { Some(i) => { let i = *i as usize; if i==0 { continue; } if i>v.len() { r.push(None); } else { r.push(v[i-1]); } } None => r.push(None), } } Ok(RVal::Integer(r.into(), Attrs::default())) } RVal::Logical(v,_) => { let mut r = Vec::new(); for p in pos { match p { Some(i) => { let i = *i as usize; if i==0 { continue; } if i>v.len() { r.push(None); } else { r.push(v[i-1]); } } None => r.push(None), } } Ok(RVal::Logical(r.into(), Attrs::default())) } RVal::Factor(fc) => { let mut codes = Vec::new(); for p in pos { match p { Some(i) => { let i = *i as usize; if i==0||i>fc.codes.len() { codes.push(None); } else { codes.push(fc.codes[i-1]); } } None => codes.push(None), } } let mut nf = fc.clone(); nf.codes = codes; Ok(RVal::Factor(nf)) } RVal::Single(..)|RVal::Raw(..)|RVal::List(..)|RVal::DataFrame(..)|RVal::Matrix(..)|RVal::Tensor(..)|RVal::Formula(..)|RVal::Closure(..)|RVal::BuiltinFn(..)|RVal::Lang(..)|RVal::TypeDef(..)|RVal::TypeInstance(..)|RVal::Null|RVal::Env(..) => err!(Index,"cannot subset {}",obj.type_name()), } }
    fn logical_sub(&self, obj: &RVal, mask: &[Logical]) -> Result<RVal, R2Err> { match obj {
        RVal::Numeric(v,_) => Ok(RVal::Numeric(match v.dense_form() {
            Some(c) if c.is_dense() => Reals::from_dense_f64(r2_kernel::pick(c.values(), mask)),
            _ => r2_kernel::pick::<Real>(v, mask).into(),
        }, Attrs::default())),
        RVal::Integer(v,_) => Ok(RVal::Integer(match v.dense_form() {
            Some(c) if c.is_dense() => Ints::from_dense_i32(r2_kernel::pick(c.values(), mask)),
            _ => r2_kernel::pick::<Integer>(v, mask).into(),
        }, Attrs::default())),
        RVal::Character(v,_) => Ok(RVal::Character(v.iter().zip(mask.iter().chain(std::iter::repeat(&None))).filter_map(|(val,m)| if *m==Some(true) { Some(val.clone()) } else { None }).collect(), Attrs::default())), RVal::Logical(v,_) => Ok(RVal::Logical(v.iter().zip(mask.iter().chain(std::iter::repeat(&None))).filter_map(|(val,m)| if *m==Some(true) { Some(*val) } else { None }).collect(), Attrs::default())), RVal::Factor(fc) => { let mut nf = fc.clone(); nf.codes = fc.codes.iter().zip(mask.iter().chain(std::iter::repeat(&None))).filter_map(|(c,m)| if *m==Some(true) { Some(*c) } else { None }).collect(); Ok(RVal::Factor(nf)) }, RVal::Single(..)|RVal::Raw(..)|RVal::List(..)|RVal::DataFrame(..)|RVal::Matrix(..)|RVal::Tensor(..)|RVal::Formula(..)|RVal::Closure(..)|RVal::BuiltinFn(..)|RVal::Lang(..)|RVal::TypeDef(..)|RVal::TypeInstance(..)|RVal::Null|RVal::Env(..) => err!(Index,"logical subset not impl for {}",obj.type_name()) } }
    fn index_df(&self, df: &DataFrame, row: &Option<RVal>, col: &Option<RVal>, drop: Option<bool>) -> Result<RVal, R2Err> {
        // Determine which rows to keep
        let nrow = df.nrow();
        let keep_rows: Vec<usize> = match row {
            None => (0..nrow).collect(), // all rows
            Some(RVal::Logical(mask, _)) => {
                mask_positions(mask, nrow) // a row whose test is NA comes out as a row of NA
            }
            Some(idx) => self.resolve_subscript(idx, nrow)?,
        };

        // Determine which columns to keep
        let ncol = df.ncol();
        let keep_cols: Vec<usize> = match col {
            None => (0..ncol).collect(), // all columns
            Some(RVal::Character(names, _)) => {
                names.iter().filter_map(|n| n.as_ref().and_then(|name| {
                    df.columns.iter().position(|(cn, _)| cn.as_ref() == name.as_ref())
                })).collect()
            }
            Some(idx) => self.resolve_subscript(idx, ncol)?,
        };

        // one column drops to a vector, unless `drop = FALSE`
        if drop.unwrap_or(keep_cols.len() == 1) {
            if let [c] = keep_cols[..] {
                let column = &df.columns[c].1;
                return Ok(if row.is_none() { column.clone() } else { self.subset_col_by_rows(column, &keep_rows) });
            }
        }

        // Build new DataFrame
        let new_cols: Vec<(Arc<str>, RVal)> = keep_cols.iter().map(|&ci| {
            let (name, col) = &df.columns[ci];
            let new_col = self.subset_col_by_rows(col, &keep_rows);
            (name.clone(), new_col)
        }).collect();

        // the rows keep their names, "153" for the 153rd, as in R
        // and the rows of NA are called NA, NA.1, NA.2
        let mut absent = 0;
        let mut label = |i: usize, own: &dyn Fn(usize) -> Arc<str>| -> Arc<str> {
            if i != ABSENT { return own(i); }
            absent += 1;
            if absent == 1 { Arc::from("NA") } else { Arc::from(format!("NA.{}", absent - 1)) }
        };
        let row_names = match (&df.row_names, row.is_some()) {
            (Some(rn), _) => Some(keep_rows.iter().map(|&i| label(i, &|i| rn[i].clone())).collect()),
            (None, true) if keep_rows.iter().enumerate().any(|(k, &i)| k != i) =>
                Some(keep_rows.iter().map(|&i| label(i, &|i| Arc::from((i + 1).to_string()))).collect()),
            _ => None,
        };
        Ok(RVal::DataFrame(DataFrame { columns: new_cols, row_names }))
    }

    fn subset_col_by_rows(&self, col: &RVal, rows: &[usize]) -> RVal {
        match col {
            RVal::Numeric(v, at) => RVal::Numeric(rows.iter().map(|&r| v.get(r).copied().unwrap_or(None)).collect(), class_only(at)),
            RVal::Integer(v, at) => RVal::Integer(rows.iter().map(|&r| v.get(r).copied().unwrap_or(None)).collect(), class_only(at)),
            RVal::Character(v, at) => RVal::Character(rows.iter().map(|&r| v.get(r).cloned().unwrap_or(None)).collect(), class_only(at)),
            RVal::Logical(v, at) => RVal::Logical(rows.iter().map(|&r| v.get(r).copied().unwrap_or(None)).collect(), class_only(at)),
            // Factor columns must be row-filtered too (else `iris[mask,]`
            // leaves Species at full length and breaks `~ Species` etc.).
            RVal::Factor(f) => {
                let mut nf = f.clone();
                nf.codes = rows.iter().map(|&r| f.codes.get(r).copied().unwrap_or(None)).collect();
                RVal::Factor(nf)
            }
            // Non-atomic / non-column types aren't normal df columns; clone
            // as-is. Listed explicitly (no `_`) so a NEW atomic vector type
            // is a compile error here — the old silent `_ => clone()` is what
            // left factor columns un-filtered (length 100 vs 150).
            RVal::Single(..)|RVal::Raw(..)|RVal::List(..)|RVal::DataFrame(..)|RVal::Matrix(..)
            |RVal::Tensor(..)|RVal::Formula(..)|RVal::Closure(..)|RVal::BuiltinFn(..)|RVal::Lang(..)
            |RVal::TypeDef(..)|RVal::TypeInstance(..)|RVal::Null|RVal::Env(..) => col.clone(),
        }
    }
    pub(crate) fn dollar(&self, obj: &RVal, field: &str) -> Result<RVal, R2Err> { match obj { RVal::DataFrame(df) => df.get_col(field).cloned().ok_or(R2Err{msg:format!("column '{}' not found",field),kind:ErrKind::Runtime}), RVal::List(items, _) => { for (n,v) in items { if n.as_ref().map(|s| s.as_ref())==Some(field) { return Ok(v.clone()); } } err!(Runtime,"'{}' not in list",field) } RVal::TypeInstance(inst) => inst.fields.get(field).cloned().ok_or(R2Err{msg:format!("field '{}' not found",field),kind:ErrKind::Runtime}), _ => err!(Runtime,"$ applied to {}",obj.type_name()), } }
    // Phase R.1 step 2: coercion methods extracted to RVal methods in
    // r2-types. Engine wrappers retained so existing call sites
    // (`e.as_reals(arg)`, `e.scalar_f64(arg)`) keep working unchanged.
    // New code can call `arg.as_reals()` / `arg.scalar_f64()` directly,
    // bypassing the engine — required by domain crates that don't see
    // the `Engine` type (r2-stats, r2-ml).
}

/// A vector's names, or a list's when any of its elements has one.
fn element_names(obj: &RVal) -> Option<Vec<Arc<str>>> {
    match obj {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Character(_, at) | RVal::Logical(_, at) => at.names.clone(),
        RVal::List(items, _) if items.iter().any(|(n, _)| n.is_some()) => {
            Some(items.iter().map(|(n, _)| n.clone().unwrap_or_else(|| Arc::from(""))).collect())
        }
        _ => None,
    }
}

/// Stands for a row or column whose test is NA: its cells are NA.
const ABSENT: usize = usize::MAX;

/// The 0-based positions along an axis of `n` where `mask` is TRUE, the mask
/// repeated to fill the axis; `ABSENT` where it is NA.
fn mask_positions(mask: &[Logical], n: usize) -> Vec<usize> {
    if mask.is_empty() { return Vec::new(); }
    let pick = |(i, m): (usize, &Logical)| match m { Some(true) => Some(i), Some(false) => None, None => Some(ABSENT) };
    if mask.len() >= n { return mask[..n].iter().enumerate().filter_map(pick).collect(); }
    mask.iter().cycle().take(n).enumerate().filter_map(pick).collect()
}

/// What `[` keeps of a vector's attributes: its names, with `<NA>` for what was
/// not there, and the class of a date (R's `[.Date` and `[.POSIXct`).
fn kept_attrs(at: &Attrs, chosen: &[Option<usize>]) -> Attrs {
    let names = at.names.as_ref().map(|ns| {
        chosen.iter().map(|c| c.and_then(|k| ns.get(k).cloned()).unwrap_or_else(|| Arc::from("<NA>"))).collect()
    });
    let class = at.class.as_ref().filter(|c| matches!(c.as_ref(), "Date" | "POSIXct")).cloned();
    Attrs { names, class, ..Default::default() }
}

fn select(obj: &RVal, chosen: &[Option<usize>]) -> Result<RVal, R2Err> {
    Ok(match obj {
        RVal::Numeric(v, at) => RVal::Numeric(chosen.iter().map(|c| c.and_then(|k| v[k])).collect(), kept_attrs(at, chosen)),
        RVal::Integer(v, at) => RVal::Integer(chosen.iter().map(|c| c.and_then(|k| v[k])).collect(), kept_attrs(at, chosen)),
        RVal::Logical(v, at) => RVal::Logical(chosen.iter().map(|c| c.and_then(|k| v[k])).collect(), kept_attrs(at, chosen)),
        RVal::Character(v, at) => RVal::Character(chosen.iter().map(|c| c.and_then(|k| v[k].clone())).collect(), kept_attrs(at, chosen)),
        RVal::Factor(f) => {
            let mut out = f.clone();
            out.codes = chosen.iter().map(|c| c.and_then(|k| f.codes[k])).collect();
            RVal::Factor(out)
        }
        RVal::List(items, _) => {
            let named = items.iter().any(|(n, _)| n.is_some());
            RVal::list(chosen.iter().map(|c| match c {
                Some(k) => items[*k].clone(),
                None => (named.then(|| Arc::from("<NA>")), RVal::Null),
            }).collect())
        }
        other => return err!(Index, "cannot subset {}", other.type_name()),
    })
}

/// `[[` gives the element itself, without the name `[` keeps.
fn without_names(mut v: RVal) -> RVal {
    if let RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Character(_, at) | RVal::Logical(_, at) = &mut v {
        at.names = None;
    }
    v
}

/// A column's class stays with the rows taken: a Date column stays one.
fn class_only(at: &Attrs) -> Attrs {
    let mut out = Attrs::default();
    out.set_classes(at.classes());
    out
}
