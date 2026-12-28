//! `cv`: how well a model predicts rows it was not fitted to.

use crate::features::{learning, Column, Features, Learning};
use crate::model::{numbers, word};
use crate::trees::forest::{plant, vote, Plan};
use crate::trees::grow::{Limits, Target};
use r2_stats::htest::input::{refuse, Input};
use r2_stats::htest::object;
use r2_stats::moments::{mean, var};
use r2_stats::rng::next_random;
use r2_types::{fmt_num, EvalArg, R2Err, RVal};

/// Predictions for `test` from a least-squares fit to `train`.
fn linear(train: &Features, y: &[f64], test: &Features) -> Result<Vec<f64>, R2Err> {
    let mut x = vec![1.0; train.rows];
    let (cols, ..) = train.numeric(false);
    for c in &cols { x.extend(c); }
    let b = match r2_linalg::dlsq_fused(train.rows, cols.len() + 1, &x, y) { Ok(b) => b, Err(e) => return refuse(format!("cv: the linear fit failed: {e}")) };
    let (cols, ..) = test.numeric(false);
    Ok((0..test.rows).map(|i| b[0] + cols.iter().zip(&b[1..]).map(|(c, b)| c[i] * b).sum::<f64>()).collect())
}

/// `cv(formula, data, model = "lm", k = 5)`, or `cv(x, y)`: the rows are
/// shuffled into `k` folds and each is predicted from the others.
pub fn bi_cv(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("cv", a, &["x", "y", "formula", "data", "model", "k", "ntree", "na.action", "subset"])?;
    let Learning { x, y, .. } = learning("cv", a)?;
    let model = q.choice("model", &["lm", "rf", "randomForest"])?;
    let (n, k) = (x.rows, q.number("k")?.unwrap_or(5.0) as usize);
    if y.is_empty() { return refuse("cv: a response is needed"); }
    if k < 2 || k > n { return refuse("cv: k must be between 2 and nrow"); }
    if model == "lm" && y.labels().is_some() { return refuse("cv: model \"lm\" needs a response of numbers; use model = \"rf\" for classes"); }
    let measure = if y.labels().is_some() { "error rate" } else { "MSE" };
    soutln!("{k}-fold cross-validation (model: {model})");
    let order = crate::trees::draw(n, n, false, next_random);
    let trees = q.number("ntree")?.unwrap_or(100.0).max(1.0) as usize;
    let part = |c: &Column, rows: &[usize]| { let mut c = c.clone(); c.keep(rows); c };
    let mut found = Vec::new();
    for fold in 0..k {
        let (test, train): (Vec<_>, Vec<_>) = (0..n).partition(|i| i * k / n == fold);
        let rows = |of: Vec<usize>| { let mut r: Vec<usize> = of.into_iter().map(|i| order[i] as usize).collect(); r.sort_unstable(); r };
        let (test, train) = (rows(test), rows(train));
        let (mut seen, mut unseen) = (x.clone(), x.clone());
        seen.keep(&train);
        unseen.keep(&test);
        let (ys, yt) = (part(&y, &train), part(&y, &test));
        let forest = |t: Target, classes: usize, tries: usize, node: usize| {
            let plan = Plan { trees, draw: train.len(), replace: true, importance: false, limits: Limits { tries: tries.max(1), min_split: node + 1, ..Default::default() } };
            vote(&plant(&seen, t, &plan).into_iter().map(|p| p.tree).collect::<Vec<_>>(), &unseen, classes).into_iter().flatten()
        };
        let p = x.cols.len();
        let e = match (&ys, &yt) {
            (Column::Levels { codes, labels, .. }, Column::Levels { codes: truth, .. }) => {
                let k = labels.len();
                mean(&forest(Target::Class { codes, k }, k, p.isqrt(), 1).zip(truth).map(|(v, t)| f64::from(crate::model::winner(&v) != *t as usize)).collect::<Vec<_>>())
            }
            (Column::Number(ys), Column::Number(yt)) => {
                let given: Vec<f64> = if model == "lm" { linear(&seen, ys, &unseen)? } else { forest(Target::Number(ys), 0, p / 3, 5).map(|v| v[0]).collect() };
                mean(&given.iter().zip(yt).map(|(g, y)| (g - y).powi(2)).collect::<Vec<_>>())
            }
            _ => return refuse("cv: the response is not of one type"),
        };
        soutln!("  Fold {}: {measure} = {}", fold + 1, fmt_num(e));
        found.push(e);
    }
    let (avg, sd) = (mean(&found), var(&found).sqrt());
    soutln!("\nAverage {measure}: {} (±{})", fmt_num(avg), fmt_num(sd));
    Ok(object("cv", vec![("mse", numbers(&found)), ("mean.mse", numbers(&[avg])), ("sd.mse", numbers(&[sd])), ("measure", word(measure)), ("k", numbers(&[k as f64]))]))
}
