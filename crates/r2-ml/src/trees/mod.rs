//! Tree models: `rpart`, `randomForest` (and `rf`), `gbm`. Each is
//! [`grow::grow`] with its own way of choosing rows, predictors and a
//! response; [`store`] and [`load`] keep the trees in the fitted object.

pub mod boost;
pub mod forest;
pub mod grow;
pub mod single;

use crate::features::Features;
use grow::Tree;
use r2_stats::htest::input::refuse;
use r2_types::{na, Attrs, R2Err, RVal};
use std::sync::Arc;

fn numbers(v: impl Iterator<Item = f64>) -> RVal { RVal::Numeric(na::from_cells(&v.collect::<Vec<_>>()).into(), Attrs::default()) }

/// Trees one after another, `at` where each begins.
pub(crate) fn store(trees: &[Tree]) -> RVal {
    let mut begin = vec![0.0];
    for t in trees { begin.push(begin[begin.len() - 1] + t.feature.len() as f64); }
    let part = |f: fn(&Tree) -> &Vec<f64>| numbers(trees.iter().flat_map(|t| f(t).iter().copied()));
    let named = |k: &str, v: RVal| (Some(Arc::from(k)), v);
    RVal::list(vec![named("begin", numbers(begin.into_iter())), named("feature", numbers(trees.iter().flat_map(|t| t.feature.iter().map(|f| f64::from(*f))))),
        named("at", part(|t| &t.at)), named("child", numbers(trees.iter().flat_map(|t| t.child.iter().map(|c| f64::from(*c))))),
        named("value", part(|t| &t.value)), named("counts", part(|t| &t.counts))])
}

/// The trees of a fitted object, with what a prediction needs.
pub(crate) fn load(fname: &str, v: Option<&RVal>) -> Result<Vec<Tree>, R2Err> {
    let Some(RVal::List(items, _)) = v else { return refuse(format!("{fname}: the object holds no trees")) };
    let get = |k: &str| -> Result<Vec<f64>, R2Err> {
        match items.iter().find(|(n, _)| n.as_deref() == Some(k)) { Some((_, v)) => Ok(v.as_reals()?.into_iter().map(na::to_cell).collect()), None => refuse(format!("{fname}: the object holds no trees")) }
    };
    let (begin, feature, at, child, value, counts) = (get("begin")?, get("feature")?, get("at")?, get("child")?, get("value")?, get("counts")?);
    let k = counts.len() / value.len().max(1);
    Ok(begin.windows(2).map(|w| {
        let r = w[0] as usize..w[1] as usize;
        Tree { feature: feature[r.clone()].iter().map(|f| *f as i32).collect(), at: at[r.clone()].to_vec(), child: child[r.clone()].iter().map(|c| *c as u32).collect(),
            value: value[r.clone()].to_vec(), counts: counts[r.start * k..r.end * k].to_vec(), ..Default::default() }
    }).collect())
}

/// `f` for each row, in parallel when the trees make it worth it; a row with
/// a missing predictor has no answer.
pub(crate) fn each_row<T: Send>(x: &Features, trees: usize, f: impl Fn(usize) -> T + Send + Sync) -> Vec<Option<T>> {
    r2_kernel::par_for_shaped(r2_oracle::Op::PerPointDistance, r2_oracle::Shape::nmk(x.rows, trees, 16), x.rows, |i| (!x.missing(i)).then(|| f(i)))
}

/// `n` rows of `of`, drawn with or without replacement.
pub(crate) fn draw(of: usize, n: usize, replace: bool, mut random: impl FnMut() -> f64) -> Vec<u32> {
    let mut pick = |k: usize| ((random() * k as f64) as usize).min(k - 1);
    if replace { return (0..n).map(|_| pick(of) as u32).collect(); }
    let mut all: Vec<u32> = (0..of as u32).collect();
    for i in 0..n.min(of) { let j = i + pick(of - i); all.swap(i, j); }
    all.truncate(n);
    all
}
