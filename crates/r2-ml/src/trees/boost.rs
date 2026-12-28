//! Gradient boosting: small trees added one by one, each fitted to what the
//! ones before it left over.

use super::grow::{grow, Limits, Target, Tree, MAX_LEVELS};
use super::{draw, each_row, load, store};
use crate::features::{learning, Column, Features};
use crate::model::{classes, field, integers, levels_of, matrix, numbers, word, words};
use r2_kernel::smath;
use r2_stats::htest::input::{refuse, Input};
use r2_stats::htest::object;
use r2_stats::moments::{centred1_dense, mean};
use r2_stats::rng::next_random;
use r2_types::{fmt_num, EvalArg, R2Err, RVal, TypeInstance};

fn chance(f: f64) -> f64 { 1.0 / (1.0 + smath::exp(-f)) }

#[derive(Clone, Copy, PartialEq)]
enum Loss { Squared, Huber, Logistic }

impl Loss {
    /// What is left over at `f`: the loss's slope there, turned round.
    fn left(self, y: f64, f: f64) -> f64 {
        match self { Loss::Squared => y - f, Loss::Huber => (y - f).clamp(-1.0, 1.0), Loss::Logistic => y - chance(f) }
    }
    fn at(self, y: f64, f: f64) -> f64 {
        match self {
            Loss::Logistic => { let p = chance(f).clamp(1e-15, 1.0 - 1e-15); -(y * smath::ln(p) + (1.0 - y) * smath::ln(1.0 - p)) }
            _ => (y - f).powi(2),
        }
    }
}

const FORMALS: [&str; 16] = ["x", "y", "formula", "data", "ntrees", "learning_rate", "eta", "max_depth", "min_samples", "subsample", "loss", "na.action", "subset", "n.trees", "shrinkage", "interaction.depth"];

/// `gbm(formula, data, ntrees = 100, learning_rate = 0.1, max_depth = 3)`.
pub fn bi_gbm(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("gbm", a, &FORMALS)?;
    let l = learning("gbm", a)?;
    if l.y.is_empty() { return refuse("gbm: a response is needed"); }
    if let Some(n) = super::single::too_many_levels(&l.x) { return refuse(format!("gbm: '{n}' has more than {MAX_LEVELS} levels")); }
    let labels = l.y.labels().map(<[_]>::to_vec);
    let loss_name = if labels.is_some() && q.value("loss").is_none() { "logistic" } else { q.choice("loss", &["squared", "huber", "logistic", "bernoulli", "ls"])? };
    let loss = match loss_name { "logistic" | "bernoulli" => Loss::Logistic, "huber" => Loss::Huber, _ => Loss::Squared };
    let y: Vec<f64> = match &l.y {
        Column::Number(v) => v.clone(),
        Column::Levels { codes, labels, .. } if labels.len() == 2 && loss == Loss::Logistic => codes.iter().map(|c| f64::from(*c)).collect(),
        _ => return refuse("gbm: a response of classes must have two of them, with loss = \"logistic\""),
    };
    if loss == Loss::Logistic && y.iter().any(|v| !(0.0..=1.0).contains(v)) { return refuse("gbm: loss = \"logistic\" needs a response of 0 and 1"); }
    let number = |keys: &[&str], or: f64| -> Result<f64, R2Err> { for k in keys { if let Some(v) = q.number(k)? { return Ok(v); } } Ok(or) };
    let (count, rate, part) = (number(&["ntrees", "n.trees"], 100.0)? as usize, number(&["learning_rate", "eta", "shrinkage"], 0.1)?, number(&["subsample"], 0.8)?);
    let depth = number(&["max_depth", "interaction.depth"], 3.0)? as usize;
    if count < 1 || !(part > 0.0 && part <= 1.0) { return refuse("gbm: 'ntrees' must be 1 or more, and 'subsample' over 0 and at most 1"); }
    let limits = Limits { depth, min_split: number(&["min_samples"], 5.0)? as usize + 1, ..Default::default() };

    let m = l.x.rows;
    let start = match loss { Loss::Logistic => { let p = mean(&y).clamp(1e-10, 1.0 - 1e-10); smath::ln(p / (1.0 - p)) } _ => mean(&y) };
    let mut f = vec![start; m];
    let (mut trees, mut losses): (Vec<Tree>, Vec<f64>) = Default::default();
    soutln!("Gradient Boosted Trees: {count} trees, lr={rate}, depth={depth}, loss={loss_name}");
    for _ in 0..count {
        let left: Vec<f64> = y.iter().zip(&f).map(|(y, f)| loss.left(*y, *f)).collect();
        let rows = draw(m, ((m as f64 * part) as usize).max(1), false, next_random);
        let t = grow(&l.x, Target::Number(&left), rows, limits, || 0.0);
        for (f, step) in f.iter_mut().zip(each_row(&l.x, 1, |i| t.predict(&l.x, i))) { *f += rate * step.unwrap_or(0.0); }
        trees.push(t);
        losses.push(mean(&y.iter().zip(&f).map(|(y, f)| loss.at(*y, *f)).collect::<Vec<_>>()));
    }
    let given: Vec<Option<f64>> = f.iter().map(|f| Some(if loss == Loss::Logistic { f64::from(*f > 0.0) } else { *f })).collect();
    if loss == Loss::Logistic {
        let right = given.iter().zip(&y).filter(|(g, y)| g.is_some_and(|g| g == **y)).count();
        soutln!("Training accuracy: {right}/{m} ({}%)", fmt_num(right as f64 / m as f64 * 100.0));
    } else {
        let mse = y.iter().zip(&f).map(|(y, f)| (y - f).powi(2)).sum::<f64>() / m as f64;
        soutln!("Training MSE: {},  R²: {}", fmt_num(mse), fmt_num(1.0 - mse * m as f64 / centred1_dense(&y).2));
    }
    let p = l.x.cols.len();
    let mut share = vec![0.0; p];
    for t in &trees { for (s, g) in share.iter_mut().zip(t.gains(p)) { *s += g; } }
    let all: f64 = share.iter().sum();
    if all > 0.0 { for s in &mut share { *s /= all; } }
    let mut order: Vec<usize> = (0..p).filter(|&j| share[j] > 0.0).collect();
    order.sort_by(|a, b| share[*b].total_cmp(&share[*a]));
    if !order.is_empty() { soutln!("\nRelative influence:"); }
    for j in order.iter().take(10) { soutln!("  {}: {}%", l.x.names[*j], fmt_num(share[*j] * 100.0)); }
    let influence = match numbers(&share) { RVal::Numeric(v, mut at) => { at.names = Some(l.x.names.clone()); RVal::Numeric(v, at) } v => v };
    Ok(object("gbm", vec![("predictions", classes(&given, labels.as_deref())), ("f.values", numbers(&f)), ("ntrees", integers([count].into_iter())), ("learning_rate", numbers(&[rate])),
        ("loss", word(loss_name)), ("train.loss", numbers(&losses)), ("importance", influence), ("xnames", words(&l.x.names)), ("levels", labels.as_deref().map_or(RVal::Null, words)),
        (".start", numbers(&[start])), (".trees", store(&trees)), (".features", l.x.frame())]))
}

/// `predict(fit, newdata, type)`: "response" (a number, or the class),
/// "link" the sum of the trees, "prob" the chance of the second class.
pub(crate) fn predict(fit: &TypeInstance, newdata: Option<&RVal>, q: &Input) -> Result<RVal, R2Err> {
    let labels = levels_of(fit);
    let kind = q.choice("type", &["response", "class", "link", "prob"])?;
    let one = |k: &str| -> Result<f64, R2Err> { Ok(field(fit, k)?.scalar_f64()?.unwrap_or(0.0)) };
    let logistic = matches!(fit.fields.get("loss"), Some(RVal::Character(s, _)) if matches!(s.first().and_then(|s| s.as_deref()), Some("logistic" | "bernoulli")));
    let f: Vec<Option<f64>> = match newdata {
        None => field(fit, "f.values")?.as_reals()?,
        Some(d) => {
            let x = Features::from_frame(&field(fit, ".features")?).like("predict", d)?;
            let (trees, start, rate) = (load("predict", fit.fields.get(".trees"))?, one(".start")?, one("learning_rate")?);
            each_row(&x, trees.len(), |i| trees.iter().fold(start, |f, t| f + rate * t.predict(&x, i)))
        }
    };
    Ok(match kind {
        "prob" if !logistic => return refuse("predict: only loss = \"logistic\" gives chances"),
        "prob" => { let p: Vec<Option<f64>> = f.iter().map(|f| f.map(chance)).collect(); match &labels {
            Some(l) => matrix(p.iter().map(|p| r2_types::na::to_cell(p.map(|p| 1.0 - p))).chain(p.iter().map(|p| r2_types::na::to_cell(*p))).collect(), p.len(), None, l),
            None => classes(&p, None),
        } }
        "link" => classes(&f, None),
        _ if logistic => classes(&f.iter().map(|f| f.map(|f| f64::from(f > 0.0))).collect::<Vec<_>>(), labels.as_deref()),
        _ => classes(&f, None),
    })
}
