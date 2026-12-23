//! Element assignment — `x[i]<-`, `x[[i]]<-`, `x$f<-` (companion to indexing.rs).

#![allow(clippy::all)]
use std::sync::Arc;
use r2_types::*;
use crate::Engine;
use crate::recycle::{column_of, is_column, repeat_to, slice_of};
use crate::err;

impl Engine {
    /// `target <- value` (and `<<-` when `superassign`): a variable, an
    /// element (`x[i]`, `m[i, j]`, `x[[i]]`, `x$f`) or a replacement call
    /// (`names(x) <- v`). An assignment evaluates to the assigned value.
    pub(crate) fn eval_assign(&mut self, target: &Expr, value: &Expr, superassign: bool,
                              env: &EnvRef) -> Result<RVal, R2Err> {
        let val = self.eval_in(value, env)?;
        self.assign_to(target, val.clone(), superassign, env)?;
        Ok(val)
    }

    /// Store `val` into `target`. An element target reads its object,
    /// replaces the element and stores the object back into its own target
    /// the same way, so nested forms work: `df$a[2] <- v` stores `df$a`
    /// with element 2 replaced back into `df`, and `names(x)[2] <- "b"`
    /// goes through `names<-`.
    fn assign_to(&mut self, target: &Expr, val: RVal, superassign: bool, env: &EnvRef) -> Result<(), R2Err> {
        match target {
            Expr::Symbol(name) => {
                if matches!(name.as_ref(), "TRUE"|"FALSE") { return err!(Runtime, "cannot assign to the reserved constant '{}'", name); }
                self.note_s3_name(name, &val);
                if superassign { self.super_assign(name.clone(), val); }
                else { self.scope_insert(name.clone(), val); }
                Ok(())
            }
            // A quoted name is a name, as in R: `"+.money" <- function(e1, e2) ...`
            Expr::StrLit(s) => {
                let name: Arc<str> = Arc::from(s.as_ref());
                self.assign_to(&Expr::Symbol(name), val, superassign, env)
            }
            // Literals are not valid targets (e.g. `1 <- x`).
            Expr::NumLit(_) | Expr::IntLit(_) | Expr::BoolLit(_)
            | Expr::NullLit | Expr::NaLit =>
                err!(Runtime, "cannot assign to a literal value"),
            // `name[i] <- scalar` on a local vector: written in place
            Expr::Index { object, indices } if !superassign && indices.len() == 1 && indices[0].is_some()
                && matches!(object.as_ref(), Expr::Symbol(_)) => {
                let Expr::Symbol(name) = object.as_ref() else { unreachable!() };
                let idx = self.eval_in(indices[0].as_ref().unwrap(), env)?;
                if self.set_elem_in_place(name, &idx, &val) { return Ok(()); }
                let mut obj = self.eval_in(object, env)?;
                self.assign_index(&mut obj, &idx, &val)?;
                self.assign_to(object, obj, superassign, env)
            }
            Expr::DblIndex { object, index } if !superassign && matches!(object.as_ref(), Expr::Symbol(_)) => {
                let Expr::Symbol(name) = object.as_ref() else { unreachable!() };
                let idx = self.eval_in(index, env)?;
                if self.set_elem_in_place(name, &idx, &val) { return Ok(()); }
                let mut obj = self.eval_in(object, env)?;
                self.assign_dbl_index(&mut obj, &idx, &val)?;
                self.assign_to(object, obj, superassign, env)
            }
            Expr::Index { object, indices } => {
                let mut obj = self.eval_in(object, env)?;
                match indices.len() {
                    0 | 1 => {
                        // `x[] <- v` fills every element (the parser may give
                        // `x[]` no subscript at all, or one empty one).
                        let idx = match indices.first() {
                            Some(Some(e)) => self.eval_in(e, env)?,
                            _ => RVal::Logical(vec![Some(true)].into(), Attrs::default()),
                        };
                        self.assign_index(&mut obj, &idx, &val)?;
                    }
                    2 => {
                        // `m[i, j] <- v` / `df[i, j] <- v`; an empty subscript
                        // (None) selects the whole axis.
                        let ri = match &indices[0] { Some(e) => Some(self.eval_in(e, env)?), None => None };
                        let ci = match &indices[1] { Some(e) => Some(self.eval_in(e, env)?), None => None };
                        self.assign_matrix_index(&mut obj, ri.as_ref(), ci.as_ref(), &val)?;
                    }
                    _ => return err!(Runtime, "only one- and two-subscript assignment is supported"),
                }
                self.assign_to(object, obj, superassign, env)
            }
            Expr::DblIndex { object, index } => {
                let mut obj = self.eval_in(object, env)?;
                let idx = self.eval_in(index, env)?;
                self.assign_dbl_index(&mut obj, &idx, &val)?;
                self.assign_to(object, obj, superassign, env)
            }
            Expr::Dollar { object, field } => {
                let mut obj = self.eval_in(object, env)?;
                self.assign_dollar(&mut obj, field, &val)?;
                self.assign_to(object, obj, superassign, env)
            }
            // Replacement function: `fname(obj, ...) <- value` calls the
            // setter `fname<-`(obj, ..., value = value) — names(x)<-,
            // colnames(df)<-, rownames(df)<-, levels(f)<-, ...
            Expr::Call { func, args } => {
                if let (Expr::Symbol(fname), Some(first)) = (func.as_ref(), args.first()) {
                    let setter = format!("{}<-", fname);
                    if let Some((f, _)) = self.registry.resolve(&setter) {
                        let obj_val = self.eval_in(&first.value, env)?;
                        let mut ea = vec![EvalArg { name: None, value: obj_val }];
                        for extra in &args[1..] {
                            ea.push(EvalArg { name: extra.name.clone(), value: self.eval_in(&extra.value, env)? });
                        }
                        ea.push(EvalArg { name: Some(Arc::from("value")), value: val });
                        let new_obj = f(self, &ea, env)?;
                        return self.assign_to(&first.value, new_obj, superassign, env);
                    }
                    return err!(Runtime, "could not find function \"{}\"", setter);
                }
                err!(Runtime, "invalid assignment target")
            }
            _ => err!(Runtime, "invalid assignment target"),
        }
    }

    /// `name[k] <- v` written into the variable where it lives (the current
    /// frame), so the frame holds the only reference and copy-on-write
    /// writes in place: a loop filling a vector is O(n), not O(n^2).
    /// Only the plain case: an unclassed vector, one in-range positive
    /// index, a length-one value of the same type (numbers into doubles may
    /// be integer or logical). Anything else returns false for the general
    /// path, which gives R's coercions, growth and dispatch.
    fn set_elem_in_place(&mut self, name: &Arc<str>, idx: &RVal, val: &RVal) -> bool {
        let k = match idx {
            RVal::Numeric(v, at) if v.len() == 1 && at.names.is_none() => match v[0] {
                Some(f) if f >= 1.0 && f.is_finite() => f as usize,
                _ => return false,
            },
            RVal::Integer(v, at) if v.len() == 1 && at.names.is_none() => match v[0] {
                Some(i) if i >= 1 => i as usize,
                _ => return false,
            },
            _ => return false,
        };
        let frame = match self.frames.last() { Some(f) => f.clone(), None => self.global_env.clone() };
        if frame.locked { return false; }
        let mut b = match frame.bindings.write() { Ok(b) => b, Err(_) => return false };
        let Some(slot) = b.get_mut(name.as_ref()) else { return false };
        let plain = |at: &Attrs| at.classes().is_empty();
        match (slot, val) {
            (RVal::Numeric(x, at), RVal::Numeric(v, _)) if v.len() == 1 && k <= x.len() && plain(at) => { (&mut **x)[k - 1] = v[0]; true }
            (RVal::Numeric(x, at), RVal::Integer(v, _)) if v.len() == 1 && k <= x.len() && plain(at) => { (&mut **x)[k - 1] = v[0].map(|i| i as f64); true }
            (RVal::Numeric(x, at), RVal::Logical(v, _)) if v.len() == 1 && k <= x.len() && plain(at) => { (&mut **x)[k - 1] = v[0].map(|b| b as i32 as f64); true }
            (RVal::Integer(x, at), RVal::Integer(v, _)) if v.len() == 1 && k <= x.len() && plain(at) => { (&mut **x)[k - 1] = v[0]; true }
            (RVal::Logical(x, at), RVal::Logical(v, _)) if v.len() == 1 && k <= x.len() && plain(at) => { (&mut **x)[k - 1] = v[0]; true }
            (RVal::Character(x, at), RVal::Character(v, _)) if v.len() == 1 && k <= x.len() && plain(at) => { (&mut **x)[k - 1] = v[0].clone(); true }
            _ => false,
        }
    }

    /// `replace_elems`, with the warning it queues made the engine's.
    fn replace_warned(&mut self, obj: &RVal, idx: &RVal, val: &RVal) -> Result<RVal, R2Err> {
        let before = self.warnings.len();
        let out = replace_elems(obj, idx, val)?;
        crate::builtins::stats::flush_na_warnings(self);
        self.signal_warning(before)?;
        Ok(out)
    }

    /// `obj[idx] <- val`. Vectors, factors and lists follow
    /// `r2_types::replace_elems`; a matrix replaces within its cells; a
    /// data frame replaces (or adds) whole columns.
    pub(crate) fn assign_index(&mut self, obj: &mut RVal, idx: &RVal, val: &RVal) -> Result<(), R2Err> {
        match obj {
            RVal::Matrix(m) => {
                let cells = RVal::Numeric(m.data.iter().map(|x| if x.is_nan() { None } else { Some(*x) }).collect::<Vec<Real>>().into(), Attrs::default());
                let RVal::Numeric(new, _) = self.replace_warned(&cells, idx, val)? else {
                    return err!(Runtime, "a numeric matrix can only take numbers");
                };
                if new.len() != m.data.len() { return err!(Index, "subscript out of bounds"); }
                m.data = new.iter().map(|x| x.unwrap_or(f64::NAN)).collect();
                Ok(())
            }
            RVal::DataFrame(df) => {
                if crate::ops_frame::assign_masked(df, idx, val)? { return Ok(()); }
                let names: Vec<Arc<str>> = df.columns.iter().map(|(n, _)| n.clone()).collect();
                let (pos, new_names) = assign_positions(idx, names.len(), Some(&names))?;
                let nrow = df.nrow();
                let share = if df.columns.is_empty() { None } else { column_shares(val, nrow, nrow, pos.len())? };
                for (k, &p) in pos.iter().enumerate() {
                    let col = match val {
                        RVal::DataFrame(src) => src.columns[k % src.columns.len().max(1)].1.clone(),
                        RVal::List(items, _) => items[k % items.len().max(1)].1.clone(),
                        other => share.as_ref().map_or_else(|| other.clone(), |s| s[k].clone()),
                    };
                    if p < df.columns.len() { df.columns[p].1 = col; }
                    else if let Some((_, nm)) = new_names.iter().find(|(q, _)| *q == p) { df.columns.push((nm.clone(), col)); }
                    else { df.columns.push((Arc::from(format!("V{}", p + 1).as_str()), col)); }
                }
                Ok(())
            }
            _ => { *obj = self.replace_warned(obj, idx, val)?; Ok(()) }
        }
    }

    /// `m[rows, cols] <- v` — matrix element/row/column assignment. An
    /// empty subscript (`None`) selects the whole axis. Values recycle
    /// column-major over the selected submatrix (R semantics).
    pub(crate) fn assign_matrix_index(&mut self, obj: &mut RVal, row: Option<&RVal>, col: Option<&RVal>, val: &RVal) -> Result<(), R2Err> {
        let sel = |axis: Option<&RVal>, n: usize, this: &Self| -> Result<Vec<usize>, R2Err> {
            match axis {
                None => Ok((0..n).collect()),
                Some(RVal::Logical(mask, _)) => Ok(mask.iter().enumerate()
                    .filter_map(|(i, b)| if *b == Some(true) { Some(i) } else { None }).collect()),
                Some(idx) => this.resolve_subscript(idx, n),
            }
        };
        if let RVal::Matrix(m) = obj {
            let new_vals = self.as_reals(val)?;
            let keep_rows = sel(row, m.nrow, self)?;
            let keep_cols = sel(col, m.ncol, self)?;
            if new_vals.is_empty() { return err!(Runtime, "replacement has length zero"); }
            if (keep_rows.len() * keep_cols.len()) % new_vals.len() != 0 {
                return err!(Runtime, "number of items to replace is not a multiple of replacement length");
            }
            let mut k = 0usize;
            for &j in &keep_cols {
                for &i in &keep_rows {
                    let v = new_vals[k % new_vals.len()];
                    m.data[j * m.nrow + i] = v.unwrap_or(f64::NAN);
                    k += 1;
                }
            }
            Ok(())
        } else if let RVal::DataFrame(df) = obj {
            // `df[i, j] <- v`: each selected column takes its share of `v`
            // (column by column, recycled), rows as in `x[i] <- v`.
            let nrow = df.nrow();
            let names: Vec<Arc<str>> = df.columns.iter().map(|(n, _)| n.clone()).collect();
            let (cols, new_cols) = match col {
                Some(c) => assign_positions(c, names.len(), Some(&names))?,
                None => ((0..names.len()).collect(), Vec::new()),
            };
            let rows: Vec<usize> = match row {
                Some(r) => assign_positions(r, nrow, None)?.0,
                None => (0..nrow).collect(),
            };
            let row_idx = RVal::Numeric(rows.iter().map(|r| Some((*r + 1) as f64)).collect::<Vec<Real>>().into(), Attrs::default());
            let vlen = rval_length(val);
            if vlen == 0 { return err!(Runtime, "replacement has length zero"); }
            let shares = if rows.is_empty() { None } else { column_shares(val, rows.len(), nrow, cols.len())? };
            for (k, &p) in cols.iter().enumerate() {
                // a data frame or a list gives each column its own element,
                // as `d[1, ] <- list(5, "b", "z")` does
                let chunk = match val {
                    RVal::DataFrame(src) => src.columns[k % src.columns.len().max(1)].1.clone(),
                    RVal::List(items, _) => items[k % items.len()].1.clone(),
                    other => shares.as_ref().map_or_else(|| other.clone(), |s| s[k].clone()),
                };
                let slot = if p < df.columns.len() { p } else {
                    let nm = new_cols.iter().find(|(q, _)| *q == p).map(|(_, n)| n.clone())
                        .unwrap_or_else(|| Arc::from(format!("V{}", p + 1).as_str()));
                    df.columns.push((nm, RVal::Logical(vec![None; nrow].into(), Attrs::default())));
                    df.columns.len() - 1
                };
                df.columns[slot].1 = replace_elems(&df.columns[slot].1, &row_idx, &chunk)?;
            }
            Ok(())
        } else {
            err!(Runtime, "two-subscript assignment not supported for {}", obj.type_name())
        }
    }

    /// `obj[[idx]] <- val`: one element. On a list or data frame a name
    /// selects (or adds) the element and `NULL` removes it.
    pub(crate) fn assign_dbl_index(&mut self, obj: &mut RVal, idx: &RVal, val: &RVal) -> Result<(), R2Err> {
        match (&*obj, idx) {
            (RVal::List(_, _) | RVal::DataFrame(_), RVal::Character(k, _)) => {
                let Some(field) = k.first().cloned().flatten() else { return err!(Runtime, "[[ ]] with a missing name"); };
                self.assign_dollar(obj, &field, val)
            }
            (RVal::List(items, _), _) => {
                let i = self.scalar_f64(idx)?.unwrap_or(1.0) as usize;
                if i == 0 { return err!(Runtime, "index 0 is not valid"); }
                let mut items = items.clone();
                if matches!(val, RVal::Null) {
                    if i <= items.len() { items.remove(i - 1); }
                } else {
                    while items.len() < i { items.push((None, RVal::Null)); }
                    items[i - 1].1 = val.clone();
                }
                *obj = RVal::list(items);
                Ok(())
            }
            (RVal::DataFrame(df), _) => {
                let i = self.scalar_f64(idx)?.unwrap_or(1.0) as usize;
                match df.columns.get(i.wrapping_sub(1)) {
                    Some((name, _)) => { let name = name.clone(); self.assign_dollar(obj, &name, val) }
                    None => err!(Index, "subscript out of bounds"),
                }
            }
            _ => {
                if rval_length(val) != 1 { return err!(Runtime, "more elements supplied than there are to replace"); }
                self.assign_index(obj, idx, val)
            }
        }
    }

    pub(crate) fn assign_dollar(&mut self, obj: &mut RVal, field: &str, val: &RVal) -> Result<(), R2Err> {
        match obj {
            RVal::DataFrame(df) => {
                // Replace or add a column (a scalar recycles to every row);
                // `NULL` removes it.
                let pos = df.columns.iter().position(|(n, _)| n.as_ref() == field);
                if matches!(val, RVal::Null) {
                    if let Some(p) = pos { df.columns.remove(p); }
                    return Ok(());
                }
                let col = if df.columns.is_empty() { val.clone() } else { column_of(val, df.nrow())? };
                match pos {
                    Some(p) => df.columns[p].1 = col,
                    None => df.columns.push((Arc::from(field), col)),
                }
                Ok(())
            }
            RVal::List(items, _) => {
                let pos = items.iter().position(|(n, _)| n.as_ref().map(|s| s.as_ref()) == Some(field));
                match (pos, val) {
                    (Some(p), RVal::Null) => { items.remove(p); }
                    (None, RVal::Null) => {}
                    (Some(p), _) => items[p].1 = val.clone(),
                    (None, _) => items.push((Some(Arc::from(field)), val.clone())),
                }
                Ok(())
            }
            RVal::TypeInstance(inst) => {
                inst.fields.insert(Arc::from(field), val.clone());
                Ok(())
            }
            _ => err!(Runtime, "$ assignment not supported for {}", obj.type_name()),
        }
    }
}

/// An atomic value shared out over `cols` whole or partial columns of `rows`
/// rows each, column by column and recycled, as `d[i, j] <- v` stores it. A
/// length that does not fill them evenly is an error. `None` for a list or a
/// data frame, which gives each column its own element.
fn column_shares(val: &RVal, rows: usize, nrow: usize, cols: usize) -> Result<Option<Vec<RVal>>, R2Err> {
    if !is_column(val) { return Ok(None); }
    let (len, need) = (rval_length(val), rows * cols);
    if cols == 1 && (len == 0 || len > rows || rows % len != 0) && len != rows {
        return err!(Runtime, "replacement has {len} {}, data has {nrow}", if len == 1 { "row" } else { "rows" });
    }
    if len == 0 || (len < need && need % len != 0) {
        return err!(Runtime, "replacement has {len} {}, need {need}", if len == 1 { "item" } else { "items" });
    }
    if len == rows && cols == 1 { return Ok(Some(vec![val.clone()])); }
    let whole = repeat_to(val, need.max(len));
    Ok(Some((0..cols).map(|k| slice_of(&whole, k * rows, rows)).collect()))
}
