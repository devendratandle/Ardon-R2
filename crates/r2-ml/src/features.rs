//! What a learner reads from its call: a response, and predictors that are
//! numbers or categories. One reader for `y ~ x + z, data`, `y ~ ., data`
//! and `x, y`, and for the `newdata` of a prediction.

use r2_types::{na, Attrs, DataFrame, EvalArg, Factor, R2Err, RVal};
use std::sync::Arc;

/// The code of a category that is missing or was not seen in fitting.
pub const NO_LEVEL: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub enum Column {
    Number(Vec<f64>),
    Levels { codes: Vec<u32>, labels: Vec<Arc<str>>, ordered: bool },
}

impl Column {
    /// Text, factors and logicals are categories; the rest are numbers.
    pub fn of(v: &RVal) -> Result<Column, R2Err> {
        if matches!(v, RVal::Factor(_) | RVal::Character(..)) {
            if let Some(f) = Factor::from_values(v) {
                let f = f.drop_unused();
                return Ok(Column::from_factor(f));
            }
        }
        Ok(Column::Number(v.as_reals()?.into_iter().map(na::to_cell).collect()))
    }
    fn from_factor(f: Factor) -> Column { Column::Levels { codes: f.codes.iter().map(|c| c.unwrap_or(NO_LEVEL)).collect(), labels: f.levels, ordered: f.ordered } }
    pub fn len(&self) -> usize { match self { Column::Number(v) => v.len(), Column::Levels { codes, .. } => codes.len() } }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn missing(&self, i: usize) -> bool { match self { Column::Number(v) => v[i].is_nan(), Column::Levels { codes, .. } => codes[i] == NO_LEVEL } }
    pub fn keep(&mut self, rows: &[usize]) {
        match self {
            Column::Number(v) => *v = rows.iter().map(|&i| v[i]).collect(),
            Column::Levels { codes, .. } => *codes = rows.iter().map(|&i| codes[i]).collect(),
        }
    }
    pub fn labels(&self) -> Option<&[Arc<str>]> { match self { Column::Levels { labels, .. } => Some(labels), _ => None } }
    /// A category for each distinct value, for a response given as numbers.
    pub fn as_levels(self) -> Column {
        match self {
            Column::Number(v) => {
                let v = RVal::Numeric(na::from_cells(&v).into(), Attrs::default());
                Column::from_factor(Factor::from_values(&v).unwrap_or_else(|| Factor::with_levels(&[], Vec::new(), false)))
            }
            c => c,
        }
    }
    /// Numbers for a response given as classes: 1 for the first.
    pub fn as_numbers(self) -> Column {
        match self { Column::Levels { codes, .. } => Column::Number(codes.iter().map(|c| f64::from(*c) + 1.0).collect()), c => c }
    }
}

/// Predictors by name, all of one length.
#[derive(Clone, Debug, Default)]
pub struct Features { pub names: Vec<Arc<str>>, pub cols: Vec<Column>, pub rows: usize }

pub struct Learning { pub x: Features, pub y: Column, pub yname: String }

fn refuse<T>(msg: String) -> Result<T, R2Err> { Err(R2Err { msg, kind: r2_types::ErrKind::Runtime }) }

type Named = (Option<Arc<str>>, RVal);

impl Features {
    fn push(&mut self, fname: &str, name: &str, v: &RVal) -> Result<(), R2Err> {
        if let RVal::Matrix(m) = v {
            for j in 0..m.ncol {
                let own = m.col_names.as_ref().and_then(|c| c.get(j)).cloned().unwrap_or_else(|| Arc::from(format!("{name}{}", j + 1)));
                self.add(fname, own, Column::Number(m.data[j * m.nrow..(j + 1) * m.nrow].to_vec()))?;
            }
            return Ok(());
        }
        self.add(fname, Arc::from(name), Column::of(v)?)
    }
    fn add(&mut self, fname: &str, name: Arc<str>, c: Column) -> Result<(), R2Err> {
        if self.cols.is_empty() { self.rows = c.len(); }
        if c.len() != self.rows { return refuse(format!("{fname}: variable lengths differ (found for '{name}')")); }
        self.names.push(name);
        self.cols.push(c);
        Ok(())
    }
    /// The columns of a data frame or matrix; a matrix without names has
    /// V1, V2, ...
    pub fn of(fname: &str, v: &RVal) -> Result<Features, R2Err> {
        let mut x = Features::default();
        match v {
            RVal::DataFrame(df) => for (n, c) in &df.columns { x.push(fname, n, c)?; },
            RVal::Matrix(_) => x.push(fname, "V", v)?,
            v => { let m = r2_types::numeric_matrix(v)?; x.push(fname, "V", &RVal::Matrix(m))? }
        }
        Ok(x)
    }
    pub fn missing(&self, i: usize) -> bool { self.cols.iter().any(|c| c.missing(i)) }
    pub fn keep(&mut self, rows: &[usize]) { for c in &mut self.cols { c.keep(rows); } self.rows = rows.len(); }

    /// The predictors of a fit, by name, from `newdata`, categories coded as
    /// in the fit. A category the fit did not see is refused.
    pub fn like(&self, fname: &str, newdata: &RVal) -> Result<Features, R2Err> {
        let given = Features::of(fname, newdata)?;
        let by_place = !matches!(newdata, RVal::DataFrame(_)) && given.names.iter().all(|n| !self.names.contains(n));
        let mut out = Features { rows: given.rows, ..Default::default() };
        for (j, (name, c)) in self.names.iter().zip(&self.cols).enumerate() {
            let at = if by_place { Some(j).filter(|j| *j < given.cols.len()) } else { given.names.iter().position(|n| n == name) };
            let Some(at) = at else { return refuse(format!("{fname}: object '{name}' not found in 'newdata'")) };
            let new = match (c, &given.cols[at]) {
                (Column::Number(_), Column::Number(v)) => Column::Number(v.clone()),
                (Column::Levels { labels, ordered, .. }, Column::Levels { codes, labels: own, .. }) => {
                    let mut place = Vec::new();
                    for l in own {
                        let Some(p) = labels.iter().position(|m| m == l) else { return refuse(format!("{fname}: '{name}' has a level the fit did not see: {l}")) };
                        place.push(p as u32);
                    }
                    Column::Levels { codes: codes.iter().map(|c| place.get(*c as usize).copied().unwrap_or(NO_LEVEL)).collect(), labels: labels.clone(), ordered: *ordered }
                }
                _ => return refuse(format!("{fname}: '{name}' is not of the type it had in the fit")),
            };
            out.names.push(name.clone());
            out.cols.push(new);
        }
        Ok(out)
    }

    /// What a prediction needs of the fit's predictors, as a value: NULL for
    /// a number, the levels for a category.
    pub fn frame(&self) -> RVal {
        RVal::list(self.names.iter().zip(&self.cols).map(|(n, c)| (Some(n.clone()), match c.labels() {
            Some(l) => RVal::Character(l.iter().cloned().map(Some).collect(), Attrs::default()), None => RVal::Null })).collect())
    }
    pub fn from_frame(v: &RVal) -> Features {
        let mut x = Features::default();
        if let RVal::List(items, _) = v {
            for (n, l) in items {
                x.names.push(n.clone().unwrap_or_else(|| Arc::from("")));
                x.cols.push(match l { RVal::Character(l, _) => Column::Levels { codes: Vec::new(), labels: l.iter().flatten().cloned().collect(), ordered: false }, _ => Column::Number(Vec::new()) });
            }
        }
        x
    }

    /// The columns of a linear method, their names, and which are
    /// indicators: numbers as they are, a category as an indicator for each
    /// level but its first. A model without a constant wants the first
    /// category `whole`, as R's `y ~ x - 1` has it.
    pub fn numeric(&self, whole: bool) -> (Vec<Vec<f64>>, Vec<String>, Vec<bool>) {
        let (mut cols, mut names, mut indicator) = (Vec::new(), Vec::new(), Vec::new());
        for (n, c) in self.names.iter().zip(&self.cols) {
            match c {
                Column::Number(v) => { cols.push(v.clone()); names.push(n.to_string()); indicator.push(false); }
                Column::Levels { codes, labels, .. } => for (l, label) in labels.iter().enumerate().skip(usize::from(!whole || indicator.contains(&true))) {
                    indicator.push(true);
                    cols.push(codes.iter().map(|c| if *c == NO_LEVEL { na::NA_CELL } else { f64::from(*c as usize == l) }).collect());
                    names.push(format!("{n}{label}"));
                },
            }
        }
        (cols, names, indicator)
    }
}

/// A column that came as itself or as a list of one, with its name.
fn only(v: &RVal, or: &str) -> (String, RVal) {
    match v {
        RVal::List(i, _) if !i.is_empty() => (i[0].0.as_deref().unwrap_or(or).to_string(), i[0].1.clone()),
        v => (or.to_string(), v.clone()),
    }
}

/// The response and predictors of a call, rows with a missing value left
/// out (`na.omit`). A call without a response has an empty `y`.
pub fn learning(fname: &str, a: &[EvalArg]) -> Result<Learning, R2Err> {
    let named = |k: &str| a.iter().find(|x| x.name.as_deref() == Some(k)).map(|x| &x.value);
    let mut places = a.iter().filter(|x| x.name.is_none()).map(|x| &x.value);
    let Some(first) = named("formula").or_else(|| named("x")).or_else(|| places.next()) else { return refuse(format!("{fname}: no data given")) };
    let formula: Option<&[Named]> = match first {
        RVal::List(items, _) if items.iter().any(|(n, _)| n.as_deref() == Some("~rhs")) => Some(items),
        _ => None,
    };
    let (mut x, y, yname);
    if let Some(items) = formula {
        let part = |k: &str| items.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| v);
        let lhs = part("~lhs").filter(|v| !matches!(v, RVal::Null)).map(|v| only(v, "y"));
        let data: Option<&DataFrame> = match named("data").or_else(|| places.next()) { Some(RVal::DataFrame(df)) => Some(df), _ => None };
        x = Features::default();
        let terms: Vec<&Named> = match part("~rhs") { Some(RVal::List(t, _)) => t.iter().filter(|(n, _)| !n.as_deref().is_some_and(|s| s.starts_with('~'))).collect(), _ => Vec::new() };
        if !terms.is_empty() {
            for (n, v) in terms {
                if matches!(v, RVal::List(i, _) if i.first().and_then(|x| x.0.as_deref()) == Some("~interaction")) { return refuse(format!("{fname}: interactions are found by the method itself; name the variables with +")); }
                let (own, v) = only(v, n.as_deref().unwrap_or("x"));
                x.push(fname, &own, &v)?;
            }
        } else if let Some(v) = part("~rhs").filter(|v| !matches!(v, RVal::List(..) | RVal::Null)) {
            x.push(fname, "x", v)?;
        } else if let Some(df) = data {
            // y ~ . : every other column
            let own = lhs.as_ref().map(|l| l.0.as_str());
            for (n, c) in df.columns.iter().filter(|(n, _)| Some(n.as_ref()) != own) { x.push(fname, n, c)?; }
        }
        (yname, y) = match lhs { Some((n, v)) => (n, Column::of(&v)?), None => (String::new(), Column::Number(Vec::new())) };
    } else {
        x = Features::of(fname, first)?;
        y = match named("y").or_else(|| places.next()) { Some(RVal::Null) | None => Column::Number(Vec::new()), Some(v) => Column::of(v)? };
        yname = "y".to_string();
    }
    if x.cols.is_empty() { return refuse(format!("{fname}: no predictor columns found")); }
    let mut y = y;
    if !y.is_empty() && y.len() != x.rows { return refuse(format!("{fname}: the response has {} values and the predictors {} rows", y.len(), x.rows)); }
    let whole: Vec<usize> = (0..x.rows).filter(|&i| !x.missing(i) && (y.is_empty() || !y.missing(i))).collect();
    if whole.is_empty() { return refuse(format!("{fname}: no complete rows")); }
    if whole.len() < x.rows { x.keep(&whole); if !y.is_empty() { y.keep(&whole); } }
    Ok(Learning { x, y, yname })
}
