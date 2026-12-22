//! Vector functions whose result lines up with their input: `union`,
//! `intersect`, `setdiff`, `outer`, `ave`, `combn`, `substring`; and `diag<-`.
//!
//! None of them drops a missing value. NA is an ordinary member of a set
//! and an ordinary position in a vector; dropping one shifts every value
//! after it, which is a wrong answer and not a missing one.

use r2_kernel::smath;
use std::collections::{BTreeMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

use r2_types::*;

use crate::err;
use crate::{gn, gv, Engine};

use super::core::str_vec;

#[derive(Clone, Copy)] pub(crate) enum SetOp { Union, Intersect, Diff }

/// The two sets in R's common type: text, else logical, integer or double.
enum Sets {
    Chr(Vec<Option<Arc<str>>>, Vec<Option<Arc<str>>>),
    Lgl(Vec<Option<bool>>, Vec<Option<bool>>),
    Int(Vec<Option<i32>>, Vec<Option<i32>>),
    Num(Vec<Real>, Vec<Real>),
}

fn common(e: &mut Engine, x: &RVal, y: &RVal) -> Result<Sets, R2Err> {
    let both = |f: fn(&RVal) -> bool| f(x) && f(y);
    if [x, y].iter().any(|v| matches!(v, RVal::Character(..) | RVal::Factor(..))) {
        return Ok(Sets::Chr(str_vec(x).into_iter().collect(), str_vec(y).into_iter().collect()));
    }
    if both(|v| matches!(v, RVal::Logical(..) | RVal::Null)) {
        return Ok(Sets::Lgl(e.as_logicals(x)?, e.as_logicals(y)?));
    }
    let (xs, ys) = (e.as_reals(x)?, e.as_reals(y)?);
    if both(|v| matches!(v, RVal::Integer(..) | RVal::Logical(..) | RVal::Null)) {
        let int = |v: Vec<Real>| v.into_iter().map(|x| x.map(|x| x as i32)).collect();
        return Ok(Sets::Int(int(xs), int(ys)));
    }
    Ok(Sets::Num(xs, ys))
}

/// Positions of the result in `x` followed by `y`, each value once. `key`
/// makes equal values equal keys (NA, NaN and the zeros included).
fn select<T, K: Eq + Hash>(x: &[T], y: &[T], op: SetOp, key: impl Fn(&T) -> K) -> Vec<usize> {
    let mut seen: HashSet<K> = HashSet::new();
    match op {
        SetOp::Union => x.iter().chain(y).enumerate().filter(|(_, v)| seen.insert(key(v))).map(|(i, _)| i).collect(),
        SetOp::Intersect | SetOp::Diff => {
            let table: HashSet<K> = y.iter().map(&key).collect();
            let want = matches!(op, SetOp::Intersect);
            x.iter().enumerate().filter(|(_, v)| table.contains(&key(v)) == want && seen.insert(key(v))).map(|(i, _)| i).collect()
        }
    }
}

fn pick<T: Clone>(x: &[T], y: &[T], at: &[usize]) -> Vec<T> {
    at.iter().map(|&i| if i < x.len() { x[i].clone() } else { y[i - x.len()].clone() }).collect()
}

/// NA, NaN (any payload) and the two zeros each as one value.
fn real_key(x: &Real) -> Option<u64> {
    x.map(|v| if v.is_nan() { f64::NAN.to_bits() } else if v == 0.0 { 0 } else { v.to_bits() })
}

pub(crate) fn set_op(e: &mut Engine, a: &[EvalArg], op: SetOp) -> Result<RVal, R2Err> {
    let (x, y) = (gv(a, 0), gv(a, 1));
    if matches!((&x, &y), (RVal::Null, RVal::Null)) { return Ok(RVal::Null); }
    let at = Attrs::default();
    let sets = common(e, &x, &y)?;
    // setdiff only ever takes values of `x`, and keeps its type
    if let (SetOp::Diff, RVal::Integer(v, _)) = (op, &x) {
        let keep = match &sets {
            Sets::Chr(x, y) => select(x, y, op, Clone::clone),
            Sets::Lgl(x, y) => select(x, y, op, |v| *v),
            Sets::Int(x, y) => select(x, y, op, |v| *v),
            Sets::Num(x, y) => select(x, y, op, real_key),
        };
        return Ok(RVal::Integer(keep.iter().map(|&i| v[i]).collect::<Vec<_>>().into(), at));
    }
    Ok(match sets {
        Sets::Chr(x, y) => RVal::Character(pick(&x, &y, &select(&x, &y, op, Clone::clone)).into(), at),
        Sets::Lgl(x, y) => RVal::Logical(pick(&x, &y, &select(&x, &y, op, |v| *v)).into(), at),
        Sets::Int(x, y) => RVal::Integer(pick(&x, &y, &select(&x, &y, op, |v| *v)).into(), at),
        Sets::Num(x, y) => RVal::Numeric(pick(&x, &y, &select(&x, &y, op, real_key)).into(), at),
    })
}
pub(crate) fn bi_union(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { set_op(e, a, SetOp::Union) }
pub(crate) fn bi_intersect(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { set_op(e, a, SetOp::Intersect) }
pub(crate) fn bi_setdiff(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { set_op(e, a, SetOp::Diff) }

/// `outer(X, Y, FUN = "*")`. A matrix holds NA as NaN.
pub(crate) fn bi_outer(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let xs = e.as_reals(&gv(a, 0))?;
    let ys = e.as_reals(&gv(a, 1))?;
    let fun = gn(a, "FUN").or_else(|| if a.len() > 2 && a[2].name.is_none() { Some(gv(a, 2)) } else { None });
    let (m, n) = (xs.len(), ys.len());
    let op: Option<char> = match &fun {
        Some(RVal::Character(cv, _)) => cv.first().and_then(|o| o.as_ref()).and_then(|s| s.chars().next()),
        None => Some('*'),
        _ => None,
    };
    let mut data = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            let (x, y) = (xs[i].unwrap_or(f64::NAN), ys[j].unwrap_or(f64::NAN));
            data[j * m + i] = match op {
                Some('*') => x * y,
                Some('+') => x + y,
                Some('-') => x - y,
                Some('/') => x / y,
                // NA^0 and 1^NA are 1, as powf has it
                Some('^') => smath::pow(x, y),
                _ => {
                    // FUN is a function value: apply it element by element.
                    let arg = |v: Real| EvalArg { name: None, value: RVal::Numeric(vec![v].into(), Attrs::default()) };
                    let r = e.call_fn(fun.as_ref().unwrap(), &[arg(xs[i]), arg(ys[j])], env)?;
                    e.scalar_f64(&r)?.unwrap_or(f64::NAN)
                }
            };
        }
    }
    Ok(RVal::Matrix(Matrix::new(data, m, n)))
}

/// `ave(x, ..., FUN = mean)`: each element replaced by `FUN` of its group,
/// the groups being the combinations of the factors in `...`. `FUN` may
/// give one value or one per element. An element whose group is missing
/// keeps its own value.
pub(crate) fn bi_ave(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let x = gn(a, "x").unwrap_or_else(|| gv(a, 0));
    let mut out = e.as_reals(&x)?;
    let n = out.len();
    let skip = if gn(a, "x").is_some() { 0 } else { 1 };
    let mut groups: BTreeMap<Vec<u32>, Vec<usize>> = BTreeMap::new();
    let factors: Vec<Factor> = a.iter().filter(|g| g.name.is_none()).skip(skip)
        .map(|g| Factor::from_values(&g.value).filter(|f| !f.codes.is_empty())
            .ok_or_else(|| R2Err { msg: "ave: a grouping variable must be a factor, text or numbers".into(), kind: ErrKind::Runtime }))
        .collect::<Result<_, _>>()?;
    for i in 0..n {
        let key: Option<Vec<u32>> = factors.iter().map(|f| f.codes[i % f.codes.len()].map(|c| c as u32)).collect();
        if let Some(key) = key { groups.entry(key).or_default().push(i); }
    }
    let fun = gn(a, "FUN");
    let mut whole = matches!(x, RVal::Integer(..));
    for at in groups.values() {
        let value = take(&x, at);
        let arg = [EvalArg { name: None, value }];
        let r = match &fun { Some(f) => e.call_fn(f, &arg, env)?, None => r2_stats::bi_mean(&arg)? };
        whole &= matches!(r, RVal::Integer(..) | RVal::Logical(..));
        let r = e.as_reals(&r)?;
        if r.is_empty() { return err!(Runtime, "replacement has length zero"); }
        for (k, &i) in at.iter().enumerate() { out[i] = r[k % r.len()]; }
    }
    let attrs = match &x { RVal::Numeric(_, at) | RVal::Integer(_, at) => at.clone(), _ => Attrs::default() };
    Ok(if whole { RVal::Integer(out.into_iter().map(|v| v.map(|v| v as i32)).collect::<Vec<_>>().into(), attrs) }
       else { RVal::Numeric(out.into(), attrs) })
}

/// `combn(x, m)`: the combinations as columns; a single number `n` is `1:n`.
pub(crate) fn bi_combn(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let xr: Vec<f64> = e.as_reals(&gv(a, 0))?.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect();
    let x: Vec<f64> = if xr.len() == 1 && !xr[0].is_nan() { (1..=xr[0] as i64).map(|i| i as f64).collect() } else { xr };
    let m = e.scalar_f64(&gv(a, 1))?.unwrap_or(2.0) as usize;
    let n = x.len();
    if m == 0 || m > n { return err!(Runtime, "combn(): need 1 <= m <= length(x)"); }
    let mut data: Vec<f64> = Vec::new();
    let mut idx: Vec<usize> = (0..m).collect();
    loop {
        data.extend(idx.iter().map(|&i| x[i]));
        let Some(i) = (0..m).rev().find(|&i| idx[i] != n - m + i) else { break };
        idx[i] += 1;
        for j in (i + 1)..m { idx[j] = idx[j - 1] + 1; }
    }
    let ncol = data.len() / m;
    Ok(RVal::Matrix(Matrix::new(data, m, ncol)))
}

/// `substring(text, first, last = 1000000L)`, all three recycled to the
/// longest; a missing text or bound gives NA.
pub(crate) fn bi_substring(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let arg = |name: &str, pos: usize| gn(a, name)
        .or_else(|| a.iter().filter(|e| e.name.is_none()).nth(pos).map(|e| e.value.clone()));
    let x = str_vec(&arg("text", 0).unwrap_or(RVal::Null));
    let first = match arg("first", 1) { Some(v) => e.as_reals(&v)?, None => vec![Some(1.0)] };
    let last = match arg("last", 2) { Some(v) => e.as_reals(&v)?, None => vec![Some(1e6)] };
    if x.is_empty() || first.is_empty() || last.is_empty() {
        return Ok(RVal::Character(Vec::<Option<Arc<str>>>::new().into(), Attrs::default()));
    }
    let n = x.len().max(first.len()).max(last.len());
    let out: Vec<Option<Arc<str>>> = (0..n).map(|i| {
        let s = x[i % x.len()].as_ref()?;
        let (f, l) = (first[i % first.len()]?, last[i % last.len()]?);
        if f.is_nan() || l.is_nan() { return None; }
        let (f, l) = (f.max(1.0) as usize, l as usize);
        Some(Arc::from(s.chars().skip(f - 1).take((l + 1).saturating_sub(f)).collect::<String>().as_str()))
    }).collect();
    Ok(RVal::Character(out.into(), Attrs::default()))
}

/// `diag(m) <- value`: the main diagonal, `value` of length 1 (recycled) or
/// `min(nrow, ncol)`, as R requires.
pub(crate) fn bi_diag_set(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let RVal::Matrix(mut m) = gv(a, 0) else { return err!(Type, "only matrix diagonals can be replaced") };
    let value = gn(a, "value").or_else(|| a.iter().filter(|x| x.name.is_none()).nth(1).map(|x| x.value.clone()))
        .unwrap_or(RVal::Null).as_reals()?;
    let k = m.nrow.min(m.ncol);
    if value.len() != 1 && value.len() != k { return err!(Runtime, "replacement diagonal has wrong length"); }
    for i in 0..k {
        m.data[i * m.nrow + i] = value[i % value.len()].unwrap_or(f64::NAN);
    }
    Ok(RVal::Matrix(m))
}
