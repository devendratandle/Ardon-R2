//! What the fitted models share: their fields as R values, classes and
//! class shares as answers, the table of right and wrong ones, and
//! `predict` for each.

use crate::features::Column;
use r2_stats::htest::input::{refuse, Input};
use r2_stats::htest::object;
use r2_types::{na, Attrs, EvalArg, Factor, Matrix, R2Err, RVal, Real, TypeInstance};
use std::sync::Arc;

pub(crate) fn numbers(v: &[f64]) -> RVal { RVal::Numeric(na::from_cells(v).into(), Attrs::default()) }
pub(crate) fn integers(v: impl Iterator<Item = usize>) -> RVal { RVal::Integer(v.map(|i| Some(i as i32)).collect(), Attrs::default()) }
pub(crate) fn words(v: &[Arc<str>]) -> RVal { RVal::Character(v.iter().cloned().map(Some).collect(), Attrs::default()) }
pub(crate) fn word(s: &str) -> RVal { words(&[Arc::from(s)]) }

/// The call of a fit: as it was written with a formula, or by its arguments.
pub(crate) fn call_of(a: &[EvalArg], q: &Input, fname: &str, formals: &[&'static str]) -> String {
    match a.iter().find(|x| x.name.as_deref() == Some("_call")).map(|x| &x.value) {
        Some(RVal::Character(s, _)) => s.first().cloned().flatten().unwrap_or_default().to_string(),
        _ => q.call(fname, formals),
    }
}

/// A matrix by columns, with names.
pub(crate) fn matrix<S: AsRef<str>>(data: Vec<f64>, rows: usize, row_names: Option<Vec<Arc<str>>>, columns: &[S]) -> RVal {
    let mut m = Matrix::new(data, rows, columns.len());
    m.row_names = row_names;
    m.col_names = Some(columns.iter().map(|c| Arc::from(c.as_ref())).collect());
    RVal::Matrix(m)
}

pub(crate) fn field(fit: &TypeInstance, k: &str) -> Result<RVal, R2Err> {
    match fit.fields.get(k) { Some(v) => Ok(v.clone()), None => refuse(format!("the object has no '{k}'")) }
}

/// The classes a fit tells apart; none when it predicts a number.
pub(crate) fn levels_of(fit: &TypeInstance) -> Option<Vec<Arc<str>>> {
    match fit.fields.get("levels") { Some(RVal::Character(l, _)) => Some(l.iter().flatten().cloned().collect()), _ => None }
}

/// Predictions: numbers as they are, class numbers (from 0) as a factor.
pub(crate) fn classes(v: &[Real], labels: Option<&[Arc<str>]>) -> RVal {
    match labels {
        Some(l) => RVal::Factor(Factor { codes: v.iter().map(|c| c.map(|c| c as u32)).collect(), levels: l.to_vec(), ordered: false, contrasts: None }),
        None => RVal::Numeric(v.to_vec().into(), Attrs::default()),
    }
}

/// Rows of votes as each class's share of them.
pub(crate) fn shares(votes: &[Option<Vec<f64>>], labels: &[Arc<str>]) -> RVal {
    let column = |c: usize| votes.iter().map(move |v| match v { Some(v) => v[c] / v.iter().sum::<f64>(), None => na::NA_CELL });
    matrix((0..labels.len()).flat_map(column).collect(), votes.len(), Some((1..=votes.len()).map(|i| Arc::from(i.to_string())).collect()), labels)
}

/// The place of the largest vote, the first of equals.
pub(crate) fn winner(v: &[f64]) -> usize { let mut b = 0; for (i, x) in v.iter().enumerate() { if *x > v[b] { b = i; } } b }

/// How many of each true class (rows) were given each class (columns).
pub(crate) fn confusion(truth: &[u32], given: &[Option<usize>], k: usize) -> Vec<f64> {
    let mut m = vec![0.0; k * k];
    for (t, g) in truth.iter().zip(given) { if let Some(g) = g { m[g * k + *t as usize] += 1.0; } }
    m
}

/// `confusion.matrix(predicted, actual)`: how many of each class were given
/// each class, with the precision, recall and F1 of each.
pub fn bi_confusion_matrix(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("confusion.matrix", a, &["predicted", "actual"])?;
    let read = |k: &str| match q.value(k) { Some(v) => Column::of(v), None => refuse(format!("argument \"{k}\" is missing, with no default")) };
    let (given, truth) = (read("predicted")?, read("actual")?);
    if given.len() != truth.len() { return refuse("confusion.matrix: lengths must match"); }
    // every class either names: the numbers in order, or the actual's levels
    // and then any other
    let labels: Vec<Arc<str>> = match (&given, &truth) {
        (Column::Number(g), Column::Number(t)) => Column::Number(g.iter().chain(t).copied().collect()).as_levels().labels().unwrap_or(&[]).to_vec(),
        _ => Vec::new(),
    };
    let (given, truth) = (given.as_levels(), truth.as_levels());
    let mut all = labels;
    for l in [&truth, &given].iter().flat_map(|c| c.labels().unwrap_or(&[])) { if !all.contains(l) { all.push(l.clone()); } }
    let places = |c: &Column| -> Vec<Option<usize>> {
        let Column::Levels { codes, labels, .. } = c else { return Vec::new() };
        codes.iter().map(|c| labels.get(*c as usize).and_then(|l| all.iter().position(|m| m == l))).collect()
    };
    // a case with either label missing leaves whole
    let (g, t): (Vec<Option<usize>>, Vec<u32>) = places(&given).into_iter().zip(places(&truth)).filter_map(|(g, t)| Some((Some(g?), t? as u32))).unzip();
    let k = all.len();
    let m = confusion(&t, &g, k);
    let right: f64 = (0..k).map(|c| m[c * k + c]).sum();
    let share = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let each: Vec<[f64; 3]> = (0..k).map(|c| {
        let hit = m[c * k + c];
        let (p, r) = (share(hit, m[c * k..(c + 1) * k].iter().sum()), share(hit, (0..k).map(|g| m[g * k + c]).sum()));
        [p, r, share(2.0 * p * r, p + r)]
    }).collect();
    let table = matrix(m, k, Some(all.clone()), &all);
    let by_class = matrix((0..3).flat_map(|j| each.iter().map(move |e| e[j])).collect(), k, Some(all.clone()), &["Precision", "Recall", "F1"]);
    let accuracy = share(right, t.len() as f64);
    soutln!("\nConfusion Matrix (rows actual, columns predicted):\n{table}\nAccuracy: {right}/{} ({}%)\n\n{by_class}", t.len(), r2_types::fmt_num(accuracy * 100.0));
    Ok(object("confusion", vec![("accuracy", numbers(&[accuracy])), ("matrix", table), ("byClass", by_class)]))
}

/// `predict(fit, newdata, type)` for the models of this crate; `None` for
/// another's.
pub fn predict(fit: &TypeInstance, a: &[EvalArg]) -> Option<Result<RVal, R2Err>> {
    let f = match fit.type_name.as_ref() {
        "rpart" => crate::trees::single::predict,
        "randomForest" => crate::trees::forest::predict,
        "gbm" => crate::trees::boost::predict,
        "nnet" => crate::network::predict,
        "svm" => crate::svm::predict,
        _ => return None,
    };
    Some(Input::read("predict", a, &["object", "newdata", "type", "..."]).and_then(|q| f(fit, q.value("newdata"), &q)))
}
