//! `table()` — frequency counts. Phase R.7.
//!
//! Counts occurrences of each level of `as.factor(x)`, as a named
//! `Integer` vector of class "table" (printed with its header line).

use std::borrow::Cow;
use r2_types::na::{self, CountNa};
use r2_types::{DataFrame, Attrs, ErrKind, EvalArg, Factor, Integer, R2Err, RVal};
use std::sync::Arc;

#[inline]
fn first_arg(a: &[EvalArg]) -> RVal {
    a.first().map(|x| x.value.clone()).unwrap_or(RVal::Null)
}

/// Arguments that are options, not variables to count.
const OPTIONS: [&str; 4] = ["dnn", "useNA", "exclude", "deparse.level"];

fn levels_of(x: &RVal, count: CountNa) -> Result<Factor, R2Err> {
    // neither NA nor NaN is counted, unless asked for
    // (R then keeps NaN a level of its own, before <NA>)
    let x = if count == CountNa::No { na::nan_as_na(x) } else { Cow::Borrowed(x) };
    Factor::from_values(&x).map(|f| na::level_for_na(f, count)).ok_or_else(|| R2Err {
        msg: "table() works with character, numeric, logical, or factor vectors. Try as.factor() first".into(),
        kind: ErrKind::Runtime,
    })
}

/// A two-way table: counts with the first variable down the rows, as an
/// integer matrix of class "table" whose dimnames carry the levels and are
/// named after the variables (`table(cyl = ..., gear = ...)`).
fn two_way(a: &EvalArg, b: &EvalArg, dnn: Option<&RVal>, count: CountNa) -> Result<RVal, R2Err> {
    let (fa, fb) = (levels_of(&a.value, count)?, levels_of(&b.value, count)?);
    if fa.codes.len() != fb.codes.len() {
        return Err(R2Err { msg: "all arguments must have the same length".into(), kind: ErrKind::Runtime });
    }
    let (r, c) = (fa.levels.len(), fb.levels.len());
    let mut counts = vec![0i32; r * c];
    for (x, y) in fa.codes.iter().zip(&fb.codes) {
        if let (Some(i), Some(j)) = (x, y) { counts[*j as usize * r + *i as usize] += 1; }
    }
    let given = |k: usize| -> Arc<str> {
        match dnn {
            Some(RVal::Character(d, _)) => d.get(k).cloned().flatten().unwrap_or_else(|| Arc::from("")),
            _ => [a, b][k].name.clone().unwrap_or_else(|| Arc::from("")),
        }
    };
    let labels = |f: &Factor| RVal::Character(f.levels.iter().cloned().map(Some).collect(), Attrs::default());
    let mut attrs = Attrs { dim: Some(vec![r, c]), class: Some(Arc::from("table")), ..Default::default() };
    attrs.custom.insert(Arc::from("dimnames"), RVal::list(vec![(Some(given(0)), labels(&fa)), (Some(given(1)), labels(&fb))]));
    Ok(RVal::Integer(counts.into_iter().map(Some).collect::<Vec<_>>().into(), attrs))
}

pub fn bi_table(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let vars: Vec<&EvalArg> = a.iter().filter(|x| !x.name.as_deref().is_some_and(|n| OPTIONS.contains(&n))).collect();
    let count = na::count_na(a)?;
    let dnn_arg = a.iter().find(|x| x.name.as_deref() == Some("dnn")).map(|x| &x.value);
    match vars.as_slice() {
        [x, y] => return two_way(x, y, dnn_arg, count),
        [_, _, _, ..] => return Err(R2Err { msg: "table() counts one or two variables here".into(), kind: ErrKind::Runtime }),
        _ => {}
    }
    let x = vars.first().map(|v| v.value.clone()).unwrap_or_else(|| first_arg(a));
    // One count per level of as.factor(x): sorted like R (numbers
    // numerically), NA counted only when asked for, a factor's unused levels counted as 0.
    let f = levels_of(&x, count)?;
    let mut counts = vec![0usize; f.levels.len()];
    for c in f.codes.iter().flatten() { counts[*c as usize] += 1; }
    let vals: Vec<Integer> = counts.iter().map(|v| Some(*v as i32)).collect();
    let mut attrs = Attrs::default();
    attrs.names = Some(f.levels).filter(|l| !l.is_empty());
    // A value of class "table": printed (with its header line) only when
    // auto-printed or print()ed, never while computing.
    attrs.class = Some(Arc::from("table"));
    // the header line: dnn =, else the variable's name (`table(x)` prints "x")
    let dnn = dnn_arg.cloned().or_else(|| vars.first().and_then(|v| v.name.clone())
        .map(|n| RVal::Character(vec![Some(n)].into(), Attrs::default())));
    if let Some(d) = dnn { attrs.custom.insert(Arc::from("dnn"), d); }
    Ok(RVal::Integer(vals.into(), attrs))
}

/// A table of counts or of numbers (`Titanic`, `table(x) / n`), in any
/// number of dimensions.
pub fn is_table(v: &RVal) -> bool {
    matches!(v, RVal::Integer(_, at) | RVal::Numeric(_, at) if at.classes().iter().any(|c| &**c == "table"))
}

/// How many variables a table counts.
pub fn table_ways(v: &RVal) -> usize {
    match v { RVal::Integer(_, at) | RVal::Numeric(_, at) => at.dim.as_ref().map_or(1, |d| d.len()), _ => 0 }
}

/// Names for the `n` levels of a dimension that has none, as R makes them:
/// A to Z, then A.1 to Z.1.
fn made_levels(n: usize) -> Vec<Arc<str>> {
    (0..n).map(|i| {
        let letter = (b'A' + (i % 26) as u8) as char;
        Arc::from(if i < 26 { letter.to_string() } else { format!("{letter}.{}", i / 26) })
    }).collect()
}

/// A table as a data frame: a factor for each variable, and the cells as
/// column `response` (R's `Freq`), with a row for every combination of
/// levels, the first variable fastest.
pub fn table_frame(v: &RVal, response: &str) -> Result<DataFrame, R2Err> {
    let (len, at, cells) = match v {
        RVal::Integer(x, at) => (x.len(), at, RVal::Integer(x.clone(), Attrs::default())),
        RVal::Numeric(x, at) => (x.len(), at, RVal::Numeric(x.clone(), Attrs::default())),
        _ => return Err(R2Err { msg: "not a table".into(), kind: ErrKind::Type }),
    };
    let dim = at.dim.as_ref().map_or_else(|| vec![len], |d| d.to_vec());
    let text = |v: Option<&RVal>| match v {
        Some(RVal::Character(s, _)) => s.iter().map(|x| x.clone().unwrap_or_else(|| Arc::from(""))).collect(),
        _ => Vec::new(),
    };
    let mut vars: Vec<(Arc<str>, Vec<Arc<str>>)> = match at.custom.get("dimnames") {
        Some(RVal::List(d, _)) => d.iter().map(|(n, l)| (n.clone().unwrap_or_else(|| Arc::from("")), text(Some(l)))).collect(),
        _ => vec![(text(at.custom.get("dnn")).first().cloned().unwrap_or_else(|| Arc::from("")), at.names.clone().unwrap_or_default())],
    };
    vars.resize(dim.len(), (Arc::from(""), Vec::new()));
    for ((_, levels), &n) in vars.iter_mut().zip(&dim) { if levels.len() != n { *levels = made_levels(n); } }
    let (mut columns, mut each) = (Vec::new(), 1);
    for (k, (name, levels)) in vars.into_iter().enumerate() {
        let name = if name.is_empty() { Arc::from(format!("Var{}", k + 1).as_str()) } else { name };
        let codes = (0..len).map(|i| Some((i / each % levels.len()) as _)).collect();
        each *= levels.len();
        columns.push((name, RVal::Factor(Factor { codes, levels, ordered: false, contrasts: None })));
    }
    columns.push((Arc::from(response), cells));
    Ok(DataFrame { columns, row_names: None })
}

#[cfg(test)]
mod tests {
    use super::*;


    fn evarg(v: RVal) -> EvalArg { EvalArg { name: None, value: v } }

    #[test]
    fn table_counts_character_levels() {
        let xs = RVal::Character(
            vec![Some(Arc::from("a")), Some(Arc::from("b")), Some(Arc::from("a"))].into(),
            Attrs::default(),
        );
        let r = bi_table(&[evarg(xs)]).unwrap();
        match r {
            RVal::Integer(v, attrs) => {
                let counts: Vec<i32> = v.iter().filter_map(|x| *x).collect();
                assert_eq!(counts, vec![2, 1]);
                let names = attrs.names.unwrap();
                assert_eq!(names[0].as_ref(), "a");
                assert_eq!(names[1].as_ref(), "b");
            }
            _ => panic!("table() must return Integer with names"),
        }
    }
}
