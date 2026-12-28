//! One classification or regression tree, grown by the best split of each
//! node: the block under `rpart`, `randomForest`, `rf` and `gbm`. A split
//! divides a number at a threshold and a category into two sets of levels.

use crate::features::{Column, Features, NO_LEVEL};
use std::cmp::Ordering;

/// What a tree predicts.
#[derive(Clone, Copy)]
pub enum Target<'a> { Class { codes: &'a [u32], k: usize }, Number(&'a [f64]) }

impl<'a> Target<'a> {
    pub fn of(y: &'a Column) -> Self {
        match y { Column::Levels { codes, labels, .. } => Target::Class { codes, k: labels.len() }, Column::Number(v) => Target::Number(v) }
    }
}

/// When to stop splitting, and how many predictors to try at each node.
/// `below`: a number equal to the threshold goes right, as in rpart, and
/// not left, as in randomForest.
#[derive(Clone, Copy)]
pub struct Limits { pub depth: usize, pub min_split: usize, pub min_leaf: usize, pub tries: usize, pub leaves: usize, pub below: bool }

impl Default for Limits {
    fn default() -> Self { Limits { depth: usize::MAX, min_split: 2, min_leaf: 1, tries: usize::MAX, leaves: usize::MAX, below: false } }
}

/// Running totals of the response over a set of rows. `score` is the part of
/// the response's squares that the set's mean (or class shares) explains, so
/// what a split gains is the score of its sides less that of the whole.
#[derive(Clone)]
struct Tally<'a> { y: Target<'a>, counts: Vec<f64>, squares: f64, sum: f64, n: f64 }

impl<'a> Tally<'a> {
    fn new(y: Target<'a>) -> Self { Tally { y, counts: vec![0.0; match y { Target::Class { k, .. } => k, _ => 0 }], squares: 0.0, sum: 0.0, n: 0.0 } }
    fn of(y: Target<'a>, rows: &[u32]) -> Self { let mut t = Tally::new(y); for &i in rows { t.add(i); } t }
    #[inline]
    fn add(&mut self, i: u32) {
        self.n += 1.0;
        match self.y {
            Target::Class { codes, .. } => { let c = &mut self.counts[codes[i as usize] as usize]; self.squares += 2.0 * *c + 1.0; *c += 1.0; }
            Target::Number(v) => self.sum += v[i as usize],
        }
    }
    #[inline]
    fn remove(&mut self, i: u32) {
        self.n -= 1.0;
        match self.y {
            Target::Class { codes, .. } => { let c = &mut self.counts[codes[i as usize] as usize]; self.squares -= 2.0 * *c - 1.0; *c -= 1.0; }
            Target::Number(v) => self.sum -= v[i as usize],
        }
    }
    /// Move a whole level's rows in or out.
    fn merge(&mut self, o: &Tally, sign: f64) {
        self.n += sign * o.n;
        self.sum += sign * o.sum;
        for (c, d) in self.counts.iter_mut().zip(&o.counts) { *c += sign * d; }
        self.squares = self.counts.iter().map(|c| c * c).sum();
    }
    #[inline]
    fn score(&self) -> f64 {
        if self.n == 0.0 { return 0.0; }
        match self.y { Target::Class { .. } => self.squares / self.n, Target::Number(_) => self.sum * self.sum / self.n }
    }
    /// The class most rows have, the first of equals; or the mean.
    fn value(&self) -> f64 {
        match self.y {
            Target::Class { .. } => { let mut b = 0; for (i, c) in self.counts.iter().enumerate() { if *c > self.counts[b] { b = i; } } b as f64 }
            Target::Number(_) => self.sum / self.n,
        }
    }
}

/// Nodes in the order they were made, the root first. A split's sides are
/// `child` and `child + 1`; a leaf has `feature` -1. `at` is a number's
/// threshold (at or below goes left), or the levels that go left, one bit
/// each.
#[derive(Clone, Default, Debug)]
pub struct Tree {
    pub feature: Vec<i32>, pub at: Vec<f64>, pub child: Vec<u32>, pub value: Vec<f64>, pub n: Vec<f64>, pub gain: Vec<f64>,
    /// Rows the node's class is wrong for, or squares about its mean.
    pub loss: Vec<f64>,
    /// For classes, how many rows of each a node holds (`k` to a node).
    pub counts: Vec<f64>,
}

/// More levels than this do not fit in the bits of a number.
pub const MAX_LEVELS: usize = 53;

#[inline]
pub fn goes_left(c: &Column, i: usize, at: f64) -> bool {
    match c {
        Column::Number(v) => v[i] <= at,
        Column::Levels { codes, .. } => codes[i] != NO_LEVEL && (at as u64) >> codes[i] & 1 == 1,
    }
}

impl Tree {
    fn push(&mut self, t: &Tally, rows: &[u32]) {
        let v = t.value();
        self.loss.push(match t.y { Target::Class { .. } => t.n - t.counts[v as usize], Target::Number(y) => rows.iter().map(|&i| (y[i as usize] - v).powi(2)).sum() });
        self.feature.push(-1);
        self.at.push(0.0);
        self.child.push(0);
        self.value.push(v);
        self.n.push(t.n);
        self.gain.push(0.0);
        self.counts.extend(&t.counts);
    }
    /// The leaf row `i` falls into.
    pub fn leaf(&self, x: &Features, i: usize) -> usize { self.leaf_by(x, |_| i) }
    /// The leaf of a row made of others: `row(f)` gives predictor `f`.
    #[inline]
    pub fn leaf_by(&self, x: &Features, row: impl Fn(usize) -> usize) -> usize { self.path(x, row, |_, _| ()) }
    /// [`Tree::leaf_by`], telling `pass` each split on the way and its predictor.
    #[inline]
    pub fn path(&self, x: &Features, row: impl Fn(usize) -> usize, mut pass: impl FnMut(usize, usize)) -> usize {
        let mut at = 0;
        while self.feature[at] >= 0 {
            let f = self.feature[at] as usize;
            pass(at, f);
            let left = goes_left(&x.cols[f], row(f), self.at[at]);
            at = self.child[at] as usize + usize::from(!left);
        }
        at
    }
    pub fn predict(&self, x: &Features, i: usize) -> f64 { self.value[self.leaf(x, i)] }
    /// What each predictor's splits gained, summed.
    pub fn gains(&self, features: usize) -> Vec<f64> {
        let mut g = vec![0.0; features];
        for (f, v) in self.feature.iter().zip(&self.gain) { if *f >= 0 { g[*f as usize] += v; } }
        g
    }
    pub fn splits(&self, features: usize) -> Vec<f64> {
        let mut g = vec![0.0; features];
        for f in &self.feature { if *f >= 0 { g[*f as usize] += 1.0; } }
        g
    }
}

/// The best split found so far: its gain, predictor and rule.
#[derive(Clone, Copy)]
struct Best { gain: f64, feature: usize, at: f64 }

struct Search<'a> { x: &'a Features, y: Target<'a>, min_leaf: f64, below: bool, sorted: Vec<(f64, u32)> }

impl Search<'_> {
    /// A gain counts only beyond the rounding of the scores it comes from.
    fn better(gain: f64, best: &Option<Best>, scale: f64) -> bool { gain > best.map_or(0.0, |b| b.gain) + 1e-12 * scale }

    fn number(&mut self, f: usize, v: &[f64], rows: &[u32], whole: &Tally, best: &mut Option<Best>) {
        self.sorted.clear();
        self.sorted.extend(rows.iter().map(|&i| (v[i as usize], i)));
        self.sorted.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
        let (mut left, mut right, own) = (Tally::new(self.y), whole.clone(), whole.score());
        for w in self.sorted.windows(2) {
            left.add(w[0].1);
            right.remove(w[0].1);
            if w[0].0 == w[1].0 || left.n < self.min_leaf || right.n < self.min_leaf { continue; }
            let gain = left.score() + right.score() - own;
            if Self::better(gain, best, own) {
                let mut mid = w[0].0 + (w[1].0 - w[0].0) / 2.0;
                if self.below { mid = mid.next_down().max(w[0].0); }
                *best = Some(Best { gain, feature: f, at: if mid < w[1].0 { mid } else { w[0].0 } });
            }
        }
    }

    /// Levels in order of their mean, or of a class's share, hold the best
    /// two sets as a cut (Fisher). That is exact for a number and for two
    /// classes; with more classes every division of a few levels is tried,
    /// and of many levels the cuts in the order of each class.
    /// Ordered levels divide only in their own order.
    fn levels(&mut self, f: usize, (codes, ordered): (&[u32], bool), rows: &[u32], whole: &Tally, best: &mut Option<Best>) {
        let mut by: Vec<Option<Tally>> = Vec::new();
        for &i in rows {
            let c = codes[i as usize] as usize;
            if c >= by.len() { by.resize(c + 1, None); }
            by[c].get_or_insert_with(|| Tally::new(self.y)).add(i);
        }
        let mut present: Vec<(usize, Tally)> = by.into_iter().enumerate().filter_map(|(l, t)| Some((l, t?))).collect();
        if present.len() < 2 { return; }
        let own = whole.score();
        let classes = whole.counts.len();
        if classes > 2 && present.len() <= 10 && !ordered {
            for set in 1u64..1 << (present.len() - 1) {
                let (mut left, mut right) = (Tally::new(self.y), whole.clone());
                let mut at = 0u64;
                for (b, (l, t)) in present.iter().enumerate() { if set >> b & 1 == 1 { left.merge(t, 1.0); right.merge(t, -1.0); at |= 1 << l; } }
                if left.n < self.min_leaf || right.n < self.min_leaf { continue; }
                let gain = left.score() + right.score() - own;
                if Self::better(gain, best, own) { *best = Some(Best { gain, feature: f, at: at as f64 }); }
            }
            return;
        }
        let orders = if classes > 2 && !ordered { classes } else { 1 };
        for c in 0..orders {
            // two classes: by the share of the second
            let c = if classes == 2 { 1 } else { c };
            let key = |t: &Tally| if classes == 0 { t.sum / t.n } else { t.counts[c] / t.n };
            if !ordered { present.sort_by(|a, b| key(&a.1).total_cmp(&key(&b.1))); }
            let (mut left, mut right) = (Tally::new(self.y), whole.clone());
            let mut at = 0u64;
            for (l, t) in &present[..present.len() - 1] {
                left.merge(t, 1.0);
                right.merge(t, -1.0);
                at |= 1 << l;
                if left.n < self.min_leaf || right.n < self.min_leaf { continue; }
                let gain = left.score() + right.score() - own;
                if Self::better(gain, best, own) { *best = Some(Best { gain, feature: f, at: at as f64 }); }
            }
        }
    }
}

/// Grow a tree on `rows` (a row may be there more than once), trying
/// `limits.tries` predictors chosen by `random` at each node.
pub fn grow(x: &Features, y: Target, rows: Vec<u32>, limits: Limits, random: impl FnMut() -> f64) -> Tree {
    let Target::Number(v) = y else { return divide(x, y, rows, limits, random) };
    // about the mean, where sums keep their digits when y is large beside
    // its spread
    let centre = rows.iter().map(|&i| v[i as usize]).sum::<f64>() / rows.len().max(1) as f64;
    let about: Vec<f64> = v.iter().map(|y| y - centre).collect();
    let mut t = divide(x, Target::Number(&about), rows, limits, random);
    for v in &mut t.value { *v += centre; }
    t
}

fn divide(x: &Features, y: Target, mut rows: Vec<u32>, limits: Limits, mut random: impl FnMut() -> f64) -> Tree {
    let p = x.cols.len();
    let mut search = Search { x, y, min_leaf: limits.min_leaf.max(1) as f64, below: limits.below, sorted: Vec::with_capacity(rows.len()) };
    let mut tree = Tree::default();
    let mut order: Vec<usize> = (0..p).collect();
    // each node's rows are a stretch of `rows`, divided in place
    let mut open = std::collections::VecDeque::from([(0usize, 0usize, rows.len(), 0usize)]);
    tree.push(&Tally::of(y, &rows), &rows);
    let (mut leaves, mut spare) = (1, Vec::new());
    while let Some((node, from, to, depth)) = open.pop_front() {
        let own = &rows[from..to];
        if own.len() < limits.min_split.max(2) || depth >= limits.depth || leaves >= limits.leaves { continue; }
        let whole = Tally::of(y, own);
        if whole.counts.iter().any(|c| *c == whole.n) { continue; }
        let mut best = None;
        let tries = limits.tries.min(p);
        for t in 0..tries {
            if tries < p { let j = t + ((random() * (p - t) as f64) as usize).min(p - t - 1); order.swap(t, j); }
            let f = order[t];
            match &search.x.cols[f] {
                Column::Number(v) => search.number(f, v, own, &whole, &mut best),
                Column::Levels { codes, ordered, .. } => search.levels(f, (codes, *ordered), own, &whole, &mut best),
            }
        }
        let Some(mut b) = best else { continue };
        // those that go left first, each side in the order it had
        spare.clear();
        let mut cut = from;
        for i in from..to {
            let r = rows[i];
            if goes_left(&x.cols[b.feature], r as usize, b.at) { rows[cut] = r; cut += 1; } else { spare.push(r); }
        }
        rows[cut..to].copy_from_slice(&spare);
        if let Column::Levels { codes, labels, .. } = &x.cols[b.feature] {
            // a level with no rows here goes with most of them
            let seen = rows[from..to].iter().fold(0u64, |s, &r| s | 1 << codes[r as usize]);
            let all = (1u64 << labels.len()) - 1;
            if cut - from > to - cut { b.at = (b.at as u64 | (all & !seen)) as f64; }
        }
        let child = tree.feature.len();
        tree.feature[node] = b.feature as i32;
        tree.at[node] = b.at;
        tree.child[node] = child as u32;
        tree.gain[node] = b.gain;
        for side in [&rows[from..cut], &rows[cut..to]] { tree.push(&Tally::of(y, side), side); }
        open.push_back((child, from, cut, depth + 1));
        open.push_back((child + 1, cut, to, depth + 1));
        leaves += 1;
    }
    tree
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    fn features(cols: Vec<Column>) -> Features { Features { names: cols.iter().map(|_| Arc::from("x")).collect(), rows: cols[0].len(), cols } }

    #[test]
    fn a_step_is_found_at_its_middle() {
        let x = features(vec![Column::Number(vec![5.0, 1.0, 2.0, 6.0]), Column::Number(vec![1.0; 4])]);
        let t = grow(&x, Target::Number(&[10.0, 0.0, 0.0, 10.0]), vec![0, 1, 2, 3], Limits::default(), || 0.0);
        assert_eq!((t.feature[0], t.at[0], t.gain[0]), (0, 3.5, 100.0));
        assert_eq!(t.feature.len(), 3);
        assert_eq!([0, 1].map(|i| t.predict(&x, i)), [10.0, 0.0]);
    }

    #[test]
    fn categories_divide_into_sets() {
        // levels 0 and 2 against 1 and 3, which no threshold on the code can do
        let x = features(vec![Column::Levels { codes: vec![0, 1, 2, 3, 0, 1, 2, 3], labels: ["a", "b", "c", "d"].map(Arc::from).to_vec(), ordered: false }]);
        let t = grow(&x, Target::Class { codes: &[1, 0, 1, 0, 1, 0, 1, 0], k: 2 }, (0..8).collect(), Limits::default(), || 0.0);
        assert_eq!(t.feature.len(), 3);
        assert_eq!(t.at[0], 10.0);
        let t = grow(&x, Target::Class { codes: &[2, 0, 1, 0, 2, 0, 1, 0], k: 3 }, (0..8).collect(), Limits::default(), || 0.0);
        assert!((0..8).all(|i| t.predict(&x, i) == [2.0, 0.0, 1.0, 0.0][i % 4]));
    }
}
