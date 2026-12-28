//! Random forests (Breiman): each tree on its own draw of the rows, a few
//! predictors tried at each node, and the rows a tree did not see its test.

use super::grow::{grow, Limits, Target, Tree, MAX_LEVELS};
use super::{draw, each_row, load, store};
use crate::features::{learning, Features};
use crate::model::{call_of, classes, confusion, field, integers, levels_of, matrix, numbers, shares, winner, word, words};
use r2_stats::htest::input::{refuse, Input};
use r2_stats::htest::object;
use r2_stats::moments::{centred1_dense, mean};
use r2_stats::rng::{next_random, parallel_random};
use r2_types::{fmt_num, EvalArg, Matrix, R2Err, RVal, TypeInstance};
use std::sync::Arc;

pub struct Plan { pub trees: usize, pub draw: usize, pub replace: bool, pub limits: Limits, pub importance: bool }

/// A tree, the rows it did not see with its answers for them, and for each
/// predictor what shuffling it cost: by class and over all, or in squares.
pub struct Planted { pub tree: Tree, pub unseen: Vec<(u32, f64)>, cost: Vec<Vec<f64>> }

pub fn plant(x: &Features, y: Target, plan: &Plan) -> Vec<Planted> {
    // One draw from the session stream seeds every tree's own stream, so
    // set.seed reproduces the forest and two forests in a row differ.
    let base = (next_random() * 9_007_199_254_740_992.0) as u64;
    r2_kernel::par_for(r2_oracle::Op::TreeBuild, plan.trees, |t| {
        let mut seed = base.wrapping_add((t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut random = || parallel_random(&mut seed);
        let rows = draw(x.rows, plan.draw, plan.replace, &mut random);
        let mut seen = vec![false; x.rows];
        for &r in &rows { seen[r as usize] = true; }
        let tree = grow(x, y, rows, plan.limits, &mut random);
        let unseen: Vec<(u32, f64)> = (0..x.rows).filter(|&i| !seen[i]).map(|i| (i as u32, tree.predict(x, i))).collect();
        let cost = if plan.importance { shuffled(x, y, &tree, &unseen, &mut random) } else { Vec::new() };
        Planted { tree, unseen, cost }
    })
}

/// What a tree loses on its unseen rows when each predictor is shuffled
/// among them.
fn shuffled(x: &Features, y: Target, tree: &Tree, unseen: &[(u32, f64)], mut random: impl FnMut() -> f64) -> Vec<Vec<f64>> {
    let used = tree.splits(x.cols.len());
    let k = match y { Target::Class { k, .. } => k, _ => 0 };
    (0..x.cols.len()).map(|f| {
        let mut lost = vec![0.0; k + 1];
        if used[f] == 0.0 || unseen.is_empty() { return lost; }
        let other = draw(unseen.len(), unseen.len(), false, &mut random);
        let mut of = vec![0.0; k + 1];
        for ((i, was), o) in unseen.iter().zip(other) {
            let (i, o) = (*i as usize, unseen[o as usize].0 as usize);
            let now = tree.value[tree.leaf_by(x, |g| if g == f { o } else { i })];
            let (group, d) = match y {
                Target::Class { codes, .. } => { let t = f64::from(codes[i]); (codes[i] as usize, f64::from(*was == t) - f64::from(now == t)) }
                Target::Number(v) => (0, (now - v[i]).powi(2) - (was - v[i]).powi(2)),
            };
            for g in [group, k] { lost[g] += d; of[g] += 1.0; if k == 0 { break; } }
        }
        for (l, n) in lost.iter_mut().zip(of) { if n > 0.0 { *l /= n; } }
        lost
    }).collect()
}

/// The importance of each predictor: what shuffling it costs, when that was
/// asked for, and what its splits gained; with the standard errors of the
/// first.
fn importance(x: &Features, forest: &[Planted], labels: Option<&[Arc<str>]>, by_shuffle: bool) -> (RVal, RVal) {
    let (p, n) = (x.cols.len(), forest.len() as f64);
    let (mut data, mut se, mut names): (Vec<f64>, Vec<f64>, Vec<String>) = Default::default();
    if by_shuffle {
        match labels { Some(l) => { names.extend(l.iter().map(|l| l.to_string())); names.push("MeanDecreaseAccuracy".into()); } None => names.push("%IncMSE".into()) }
        for g in 0..names.len() { for f in 0..p {
            let (_, m, ss) = centred1_dense(&forest.iter().map(|t| t.cost[f][g]).collect::<Vec<_>>());
            data.push(m);
            se.push((ss / n / n).sqrt());
        } }
    }
    let row_names = Some(x.names.clone());
    let errors = if by_shuffle { matrix(se, p, row_names.clone(), &names) } else { RVal::Null };
    let mut gains = vec![0.0; p];
    for t in forest { for (g, v) in gains.iter_mut().zip(t.tree.gains(p)) { *g += v / n; } }
    data.extend(gains);
    names.push(if labels.is_some() { "MeanDecreaseGini" } else { "IncNodePurity" }.into());
    (matrix(data, p, row_names, &names), errors)
}

const FORMALS: [&str; 17] = ["x", "y", "formula", "data", "ntree", "mtry", "replace", "sampsize", "nodesize", "maxnodes", "importance", "na.action", "subset", "ntrees", "max_depth", "type", "keep.forest"];

/// `randomForest(formula, data, ntree = 500, mtry, nodesize, importance)`,
/// or `randomForest(x, y)`; `rf` is the same by its older name.
pub fn bi_random_forest(a: &[EvalArg]) -> Result<RVal, R2Err> {
    const NAME: &str = "randomForest";
    let q = Input::read(NAME, a, &FORMALS)?;
    let l = learning(NAME, a)?;
    if l.y.is_empty() { return refuse("randomForest: a response is needed; forests without one are not available"); }
    if let Some(n) = super::single::too_many_levels(&l.x) { return refuse(format!("Can not handle categorical predictors with more than {MAX_LEVELS} categories ('{n}')")); }
    let class = if q.value("type").is_some() { q.choice("type", &["classification", "regression"])? == "classification" } else { l.y.labels().is_some() };
    let y = if class { l.y.as_levels() } else { l.y.as_numbers() };
    let (target, labels) = (Target::of(&y), y.labels());
    if labels.is_some_and(|l| l.len() < 2) { return refuse("Need at least two classes to do classification."); }
    let (n, p) = (l.x.rows, l.x.cols.len());
    let count = |k: &str, or: usize| -> Result<usize, R2Err> { match q.number(k)? { Some(v) if v >= 1.0 => Ok(v as usize), Some(_) => refuse(format!("randomForest: '{k}' must be 1 or more")), None => Ok(or) } };
    let trees = count("ntree", count("ntrees", 500)?)?;
    let tries = count("mtry", if class { p.isqrt() } else { p / 3 }.max(1))?.min(p);
    let replace = q.flag("replace", true);
    let size = count("sampsize", if replace { n } else { (0.632 * n as f64).ceil() as usize })?;
    if size > n { return refuse("sampsize too large"); }
    let plan = Plan { trees, draw: size, replace, importance: q.flag("importance", false),
        limits: Limits { depth: count("max_depth", usize::MAX)?, min_split: count("nodesize", if class { 1 } else { 5 })? + 1, tries, leaves: count("maxnodes", usize::MAX)?, ..Default::default() } };
    let forest = plant(&l.x, target, &plan);

    let call = call_of(a, &q, NAME, &FORMALS);
    soutln!("\nCall:\n {call} \n               Type of random forest: {}\n                     Number of trees: {trees}\nNo. of variables tried at each split: {tries}\n",
        if class { "classification" } else { "regression" });
    let (by_gain, errors) = importance(&l.x, &forest, labels, plan.importance);
    let mut parts = vec![("call", word(&call)), ("type", word(if class { "classification" } else { "regression" }))];
    parts.extend(match target {
        Target::Class { codes, k } => {
            let l = labels.unwrap_or(&[]);
            let mut votes = vec![vec![0.0; k]; n];
            let mut rate = vec![0.0; trees * (k + 1)];
            let given = |votes: &[Vec<f64>]| votes.iter().map(|v| v.iter().any(|x| *x > 0.0).then(|| winner(v))).collect::<Vec<_>>();
            let error = |m: &[f64], c: usize| { let of: f64 = (0..k).map(|g| m[g * k + c]).sum(); (of - m[c * k + c], of) };
            for (t, planted) in forest.iter().enumerate() {
                for (i, v) in &planted.unseen { votes[*i as usize][*v as usize] += 1.0; }
                let m = confusion(codes, &given(&votes), k);
                let each: Vec<(f64, f64)> = (0..k).map(|c| error(&m, c)).collect();
                rate[t] = each.iter().map(|e| e.0).sum::<f64>() / each.iter().map(|e| e.1).sum::<f64>();
                for (c, e) in each.iter().enumerate() { rate[(c + 1) * trees + t] = e.0 / e.1; }
            }
            let given = given(&votes);
            let mut table = confusion(codes, &given, k);
            let by_class: Vec<f64> = (0..k).map(|c| { let (wrong, of) = error(&table, c); wrong / of }).collect();
            table.extend(by_class);
            let mut heads: Vec<Arc<str>> = l.to_vec();
            heads.push(Arc::from("class.error"));
            let table = matrix(table, k, Some(l.to_vec()), &heads);
            soutln!("        OOB estimate of  error rate: {}%\nConfusion matrix:\n{table}", fmt_num((rate[trees - 1] * 1e4).round_ties_even() / 100.0));
            let heads: Vec<Arc<str>> = std::iter::once(Arc::from("OOB")).chain(l.iter().cloned()).collect();
            let votes: Vec<Option<Vec<f64>>> = votes.into_iter().map(|v| v.iter().any(|x| *x > 0.0).then_some(v)).collect();
            vec![("predicted", classes(&given.iter().map(|g| g.map(|g| g as f64)).collect::<Vec<_>>(), labels)), ("err.rate", matrix(rate, trees, None, &heads)), ("confusion", table), ("votes", shares(&votes, l))]
        }
        Target::Number(v) => {
            let (mut sum, mut times, mut mse) = (vec![0.0; n], vec![0.0; n], Vec::new());
            for planted in &forest {
                for (i, a) in &planted.unseen { sum[*i as usize] += a; times[*i as usize] += 1.0; }
                let e: Vec<f64> = (0..n).filter(|&i| times[i] > 0.0).map(|i| (v[i] - sum[i] / times[i]).powi(2)).collect();
                mse.push(mean(&e));
            }
            let spread = centred1_dense(v).2 / n as f64;
            let rsq: Vec<f64> = mse.iter().map(|m| 1.0 - m / spread).collect();
            soutln!("          Mean of squared residuals: {}\n                    % Var explained: {}", fmt_num(mse[trees - 1]), fmt_num((rsq[trees - 1] * 1e4).round_ties_even() / 100.0));
            vec![("predicted", classes(&(0..n).map(|i| (times[i] > 0.0).then(|| sum[i] / times[i])).collect::<Vec<_>>(), None)), ("mse", numbers(&mse)), ("rsq", numbers(&rsq))]
        }
    });
    let grown: Vec<Tree> = forest.into_iter().map(|t| t.tree).collect();
    parts.extend([("importance", by_gain), ("importanceSD", errors), ("ntree", integers([trees].into_iter())), ("mtry", integers([tries].into_iter())),
        ("levels", labels.map_or(RVal::Null, words)), (".trees", store(&grown)), (".features", l.x.frame())]);
    Ok(object(NAME, parts))
}

/// The trees' votes for each row, or their mean.
pub fn vote(trees: &[Tree], x: &Features, classes: usize) -> Vec<Option<Vec<f64>>> {
    each_row(x, trees.len(), |i| {
        let mut v = vec![0.0; classes.max(1)];
        for t in trees { let a = t.predict(x, i); if classes == 0 { v[0] += a / trees.len() as f64; } else { v[a as usize] += 1.0; } }
        v
    })
}

/// `predict(forest, newdata, type)`: without `newdata`, each row by the
/// trees that did not see it.
pub(crate) fn predict(fit: &TypeInstance, newdata: Option<&RVal>, q: &Input) -> Result<RVal, R2Err> {
    let labels = levels_of(fit);
    let kind = q.choice("type", &["response", "class", "prob", "vote"])?;
    if labels.is_none() && kind != "response" { return refuse("predict: a regression forest has no classes"); }
    let by_share = matches!(kind, "prob" | "vote");
    let Some(newdata) = newdata else { return field(fit, if by_share { "votes" } else { "predicted" }) };
    let x = Features::from_frame(&field(fit, ".features")?).like("predict", newdata)?;
    let trees = load("predict", fit.fields.get(".trees"))?;
    let votes = vote(&trees, &x, labels.as_ref().map_or(0, Vec::len));
    Ok(match &labels {
        Some(l) if by_share => shares(&votes, l),
        Some(_) => classes(&votes.iter().map(|v| v.as_ref().map(|v| winner(v) as f64)).collect::<Vec<_>>(), labels.as_deref()),
        None => classes(&votes.iter().map(|v| v.as_ref().map(|v| v[0])).collect::<Vec<_>>(), None),
    })
}

/// `importance(forest, scale = TRUE)`: the shuffled costs over their
/// standard errors, and the gains.
pub fn bi_importance(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("importance", a, &["x", "scale", "..."])?;
    let Some(RVal::TypeInstance(fit)) = q.value("x").filter(|v| matches!(v, RVal::TypeInstance(i) if i.type_name.as_ref() == "randomForest")) else { return refuse("importance: needs a forest made by randomForest()") };
    let (RVal::Matrix(mut m), se) = (field(fit, "importance")?, field(fit, "importanceSD")?) else { return refuse("importance: the forest has none") };
    if let (RVal::Matrix(Matrix { data, .. }), true) = (&se, q.flag("scale", true)) {
        for (v, s) in m.data.iter_mut().zip(data) { if *s > f64::EPSILON { *v /= s; } }
    }
    Ok(RVal::Matrix(m))
}
