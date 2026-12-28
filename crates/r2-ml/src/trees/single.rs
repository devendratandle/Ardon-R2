//! `rpart`: one tree, cut back to the splits worth their complexity.

use super::grow::{grow, Limits, Target, Tree, MAX_LEVELS};
use super::{each_row, load, store};
use crate::features::{learning, Column, Features};
use crate::model::{classes, field, integers, levels_of, matrix, numbers, words};
use r2_stats::htest::input::{refuse, Input};
use r2_stats::htest::object;
use r2_types::format_reals;
use r2_types::{DataFrame, EvalArg, R2Err, RVal, TypeInstance};
use std::sync::Arc;

const CONTROLS: [&str; 6] = ["minsplit", "minbucket", "cp", "maxdepth", "max_depth", "min_samples"];

/// `rpart.control(minsplit = 20, minbucket = round(minsplit/3), cp = 0.01, maxdepth = 30)`.
pub fn bi_rpart_control(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("rpart.control", a, &CONTROLS[..4])?;
    let c = Control::read(&[&q])?;
    Ok(RVal::list([("minsplit", c.minsplit), ("minbucket", c.minbucket), ("cp", c.cp), ("maxdepth", c.maxdepth)].map(|(k, v)| (Some(Arc::from(k)), numbers(&[v]))).to_vec()))
}

struct Control { minsplit: f64, minbucket: f64, cp: f64, maxdepth: f64 }

impl Control {
    /// The first of `from` that gives each option.
    fn read(from: &[&Input]) -> Result<Control, R2Err> {
        let get = |k: &str| -> Result<Option<f64>, R2Err> { for q in from { if let Some(v) = q.number(k)? { return Ok(Some(v)); } } Ok(None) };
        let (split, bucket) = (get("minsplit")?.or(get("min_samples")?.map(|v| v + 1.0)), get("minbucket")?);
        let minsplit = split.or(bucket.map(|b| b * 3.0)).unwrap_or(20.0);
        let c = Control { minsplit, minbucket: bucket.unwrap_or((minsplit / 3.0).round_ties_even()), cp: get("cp")?.unwrap_or(0.01), maxdepth: get("maxdepth")?.or(get("max_depth")?).unwrap_or(30.0) };
        if [c.minsplit, c.minbucket, c.cp, c.maxdepth].iter().any(|v| v.is_nan()) || c.maxdepth < 0.0 { return refuse("rpart: the control values must be numbers"); }
        Ok(c)
    }
}

/// What splitting each node is worth: the loss a split saves for each leaf
/// it adds, a child that would go no later than its parent going with it
/// (Breiman's weakest link, as rpart counts it). Splits worth `alpha` or
/// less are taken back.
fn prune(t: &mut Tree, alpha: f64) -> Vec<f64> {
    let n = t.feature.len();
    let (mut worth, mut under, mut splits) = (vec![alpha; n], t.loss.clone(), vec![0.0; n]);
    for i in (0..n).rev() {
        if t.feature[i] < 0 { continue; }
        let (l, r) = (t.child[i] as usize, t.child[i] as usize + 1);
        let (first, second) = if worth[r] > worth[l] { (l, r) } else { (r, l) };
        let mut sides = [(under[first], splits[first]), (under[second], splits[second])];
        let cost = |s: &[(f64, f64); 2]| (t.loss[i] - (s[0].0 + s[1].0)) / (s[0].1 + s[1].1 + 1.0);
        if cost(&sides) > worth[first] {
            sides[0] = (t.loss[first], 0.0);
            if cost(&sides) > worth[second] { sides[1] = (t.loss[second], 0.0); }
        }
        worth[i] = cost(&sides);
        if worth[i] <= alpha { t.feature[i] = -1; worth[i] = alpha; } else {
            // what is left under a node once the children it outlasts are gone
            under[i] = sides[0].0 + sides[1].0;
            splits[i] = sides[0].1 + sides[1].1 + 1.0;
        }
    }
    for i in 0..n { if t.feature[i] >= 0 { for c in [0, 1] { let c = t.child[i] as usize + c; worth[c] = worth[c].min(worth[i]); } } }
    worth
}

/// The nodes in the order they print, with rpart's number for each: the side
/// with the lower mean (or class) comes first.
fn walk(t: &Tree, k: usize) -> Vec<(usize, u64)> {
    let level = |i: usize| if k == 0 { t.value[i] } else { t.counts[i * k..(i + 1) * k].iter().enumerate().map(|(c, n)| c as f64 * n).sum::<f64>() / t.n[i] };
    let (mut open, mut out) = (vec![(0, 1)], Vec::new());
    while let Some((i, id)) = open.pop() {
        out.push((i, id));
        if t.feature[i] >= 0 {
            let c = t.child[i] as usize;
            let (a, b) = if level(c) <= level(c + 1) { (c, c + 1) } else { (c + 1, c) };
            open.extend([(b, 2 * id + 1), (a, 2 * id)]);
        }
    }
    out
}

/// "Start>=8.5" or "Type=Large,Van": how a node's rows were chosen.
fn rule(t: &Tree, x: &Features, seen: &[u64], node: usize) -> String {
    let Some(p) = (0..t.feature.len()).find(|&p| t.feature[p] >= 0 && t.child[p] as usize <= node && node <= t.child[p] as usize + 1) else { return "root".into() };
    let (f, left) = (t.feature[p] as usize, node == t.child[p] as usize);
    match &x.cols[f] {
        Column::Number(_) => format!("{}{}{}", x.names[f], if left { "< " } else { ">=" }, r2_strings::c_format_g(t.at[p], Some(7), false)),
        Column::Levels { labels, .. } => {
            let on = |l: usize| seen[p] >> l & 1 == 1 && (t.at[p] as u64) >> l & 1 == u64::from(left);
            let set: Vec<&str> = labels.iter().enumerate().filter(|(l, _)| on(*l)).map(|(_, l)| l.as_ref()).collect();
            format!("{}={}", x.names[f], set.join(","))
        }
    }
}

/// `format(signif(v, 7))`.
fn rounded(v: &[f64]) -> Vec<String> {
    format_reals(&v.iter().map(|v| Some(format!("{v:.6e}").parse().unwrap_or(*v))).collect::<Vec<_>>(), 7, 0)
}

fn print(t: &Tree, x: &Features, labels: Option<&[Arc<str>]>, nodes: &[(usize, u64)]) {
    let of = |v: &[f64]| nodes.iter().map(|n| v[n.0]).collect::<Vec<f64>>();
    let ids = format_reals(&nodes.iter().map(|n| Some(n.1 as f64)).collect::<Vec<_>>(), 7, 0);
    let (loss, value) = (rounded(&of(&t.loss)), match labels {
        None => rounded(&of(&t.value)),
        Some(l) => {
            let k = l.len();
            let share: Vec<_> = nodes.iter().flat_map(|n| (0..k).map(|c| Some(t.counts[n.0 * k + c] / t.n[n.0]))).collect();
            // five classes or more are given two digits each
            let share: Vec<String> = if k < 5 { format_reals(&share, 7, 7) } else { share.iter().flatten().map(|s| r2_strings::c_format_g(*s, Some(2), false)).collect() };
            nodes.iter().zip(share.chunks(k)).map(|(n, s)| format!("{} ({})", l[t.value[n.0] as usize], s.join(" "))).collect()
        }
    });
    // the levels each node has rows of
    let mut seen = vec![0u64; t.feature.len()];
    for i in 0..x.rows { t.path(x, |_| i, |n, f| if let Column::Levels { codes, .. } = &x.cols[f] { seen[n] |= 1 << codes[i]; }); }
    soutln!("n= {} \n\nnode), split, n, {}\n      * denotes terminal node\n", t.n[0], if labels.is_some() { "loss, yval, (yprob)" } else { "deviance, yval" });
    for (j, &(i, id)) in nodes.iter().enumerate() {
        soutln!("{}{}) {} {} {} {} {}", "  ".repeat(id.ilog2() as usize), ids[j], rule(t, x, &seen, i), t.n[i], loss[j], value[j], if t.feature[i] < 0 { "*" } else { " " });
    }
}

const FORMALS: [&str; 21] = ["x", "y", "formula", "data", "method", "control", "type", "minsplit", "minbucket", "cp", "maxdepth", "max_depth", "min_samples",
    "na.action", "xval", "maxcompete", "maxsurrogate", "usesurrogate", "surrogatestyle", "subset", "model"];

/// `rpart(formula, data, method, control)`, or `rpart(x, y)`: a tree of
/// classes for a factor or text, of means for numbers.
pub fn bi_rpart(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("rpart", a, &FORMALS)?;
    let given = match q.value("control") {
        Some(RVal::List(items, _)) => items.iter().filter(|(n, _)| n.as_deref().is_some_and(|n| CONTROLS.contains(&n))).map(|(n, v)| EvalArg { name: n.clone(), value: v.clone() }).collect(),
        _ => Vec::new(),
    };
    let c = Control::read(&[&q, &Input::read("rpart.control", &given, &CONTROLS)?])?;
    let l = learning("rpart", a)?;
    if l.y.is_empty() { return refuse("rpart: a response is needed"); }
    let class = match (q.value("method").is_some(), q.value("type").is_some()) {
        (true, _) => q.choice("method", &["class", "anova"])? == "class",
        (_, true) => q.choice("type", &["classification", "regression", "class", "anova"])?.starts_with("class"),
        _ => l.y.labels().is_some(),
    };
    if let Some(n) = too_many_levels(&l.x) { return refuse(format!("rpart: '{n}' has more than {MAX_LEVELS} levels")); }
    let y = if class { l.y.as_levels() } else { l.y.as_numbers() };
    let limits = Limits { depth: c.maxdepth as usize, min_split: c.minsplit as usize, min_leaf: c.minbucket as usize, below: true, ..Default::default() };
    let mut t = grow(&l.x, Target::of(&y), (0..l.x.rows as u32).collect(), limits, || 0.0);
    let all = t.loss[0];
    let worth: Vec<f64> = prune(&mut t, c.cp * all).iter().map(|w| if all > 0.0 { w / all } else { c.cp }).collect();
    let labels = y.labels();
    let nodes = walk(&t, labels.map_or(0, <[_]>::len));
    print(&t, &l.x, labels, &nodes);

    let of = |v: &[f64]| numbers(&nodes.iter().map(|n| v[n.0]).collect::<Vec<f64>>());
    let used: Vec<Arc<str>> = nodes.iter().map(|n| if t.feature[n.0] < 0 { Arc::from("<leaf>") } else { l.x.names[t.feature[n.0] as usize].clone() }).collect();
    let value = if class { numbers(&nodes.iter().map(|n| t.value[n.0] + 1.0).collect::<Vec<_>>()) } else { of(&t.value) };
    let frame = DataFrame { columns: vec![("var", words(&used)), ("n", integers(nodes.iter().map(|n| t.n[n.0] as usize))), ("wt", of(&t.n)), ("dev", of(&t.loss)), ("yval", value), ("complexity", of(&worth))]
        .into_iter().map(|(k, v)| (Arc::from(k), v)).collect(), row_names: Some(nodes.iter().map(|n| Arc::from(n.1.to_string())).collect()) };

    // the trees a rising price of a split leaves, from none to all
    let split: Vec<usize> = nodes.iter().map(|n| n.0).filter(|&i| t.feature[i] >= 0).collect();
    let mut prices: Vec<f64> = split.iter().map(|&i| worth[i]).collect();
    prices.sort_by(|a, b| b.total_cmp(a));
    prices.dedup();
    prices.push(c.cp);
    let rows: Vec<[f64; 3]> = prices.iter().map(|&p| {
        let kept = |i: usize| t.feature[i] >= 0 && worth[i] > p;
        // a leaf of the smaller tree: not split, under a split that is kept
        let left: f64 = (0..t.feature.len()).filter(|&i| !kept(i) && (i == 0 || split.iter().any(|&s| kept(s) && (t.child[s] as usize == i || t.child[s] as usize + 1 == i)))).map(|i| t.loss[i]).sum();
        [p, split.iter().filter(|&&i| kept(i)).count() as f64, if all > 0.0 { left / all } else { 0.0 }]
    }).collect();
    let table = matrix((0..3).flat_map(|j| rows.iter().map(move |r| r[j])).collect(), rows.len(),
        Some((1..=rows.len()).map(|i| Arc::from(i.to_string())).collect()), &["CP", "nsplit", "rel error"]);

    let fitted: Vec<Option<f64>> = (0..l.x.rows).map(|i| Some(t.predict(&l.x, i))).collect();
    Ok(object("rpart", vec![("frame", RVal::DataFrame(frame)), ("cptable", table), ("method", words(&[Arc::from(if class { "class" } else { "anova" })])),
        ("predictions", classes(&fitted, labels)), ("levels", labels.map_or(RVal::Null, words)), (".trees", store(&[t])), (".features", l.x.frame())]))
}

/// The first predictor a tree cannot divide.
pub(super) fn too_many_levels(x: &Features) -> Option<&str> {
    x.names.iter().zip(&x.cols).find(|(_, c)| c.labels().is_some_and(|l| l.len() > MAX_LEVELS)).map(|(n, _)| n.as_ref())
}


/// `predict(tree, newdata, type)`: the class or mean of the leaf, or with
/// "prob" each class's share there.
pub(crate) fn predict(fit: &TypeInstance, newdata: Option<&RVal>, q: &Input) -> Result<RVal, R2Err> {
    let labels = levels_of(fit);
    let kind = q.choice("type", &["", "class", "prob", "vector", "response"])?;
    let Some(newdata) = newdata else {
        if kind == "prob" { return refuse("predict: type = \"prob\" needs 'newdata'"); }
        return field(fit, "predictions");
    };
    let x = Features::from_frame(&field(fit, ".features")?).like("predict", newdata)?;
    let t = &load("predict", fit.fields.get(".trees"))?[0];
    let leaf = each_row(&x, 1, |i| t.leaf(&x, i));
    match (&labels, kind) {
        (Some(l), "prob") => Ok(crate::model::shares(&leaf.iter().map(|n| n.map(|n| t.counts[n * l.len()..(n + 1) * l.len()].to_vec())).collect::<Vec<_>>(), l)),
        (None, "prob" | "class") => refuse("predict: a tree of means has no classes"),
        _ => Ok(classes(&leaf.iter().map(|n| n.map(|n| t.value[n])).collect::<Vec<_>>(), labels.as_deref())),
    }
}
