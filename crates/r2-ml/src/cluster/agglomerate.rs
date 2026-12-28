//! Hierarchical clustering: the two nearest clusters merge until one is
//! left. Distances to a merged cluster follow from the distances to its two
//! parts (Lance and Williams), so the data are not needed again. Nearest
//! neighbours are kept and searched as in F. Murtagh's algorithm, which R
//! uses, so equal distances merge in R's order.

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Linkage { WardD, Single, Complete, Average, Mcquitty, Median, Centroid, WardD2 }

pub const LINKAGES: [(&str, Linkage); 8] = [("ward.D", Linkage::WardD), ("single", Linkage::Single), ("complete", Linkage::Complete), ("average", Linkage::Average),
    ("mcquitty", Linkage::Mcquitty), ("median", Linkage::Median), ("centroid", Linkage::Centroid), ("ward.D2", Linkage::WardD2)];

/// A tree of merges. In `merge` a negative number is an observation, a
/// positive one the merge of that step.
pub struct Tree { pub merge: Vec<(i64, i64)>, pub height: Vec<f64>, pub order: Vec<usize> }

/// Where the pair i < j stands in a lower triangle stored by columns.
#[inline]
fn at(n: usize, i: usize, j: usize) -> usize { i * (2 * n - i - 1) / 2 + j - i - 1 }

/// The first nearest still-separate cluster after `i`.
fn nearest(n: usize, i: usize, d: &[f64], live: &[bool]) -> (f64, usize) {
    let (mut least, mut who) = (f64::INFINITY, i);
    let row = &d[at(n, i, i + 1)..];
    for j in i + 1..n { if live[j] && row[j - i - 1] < least { least = row[j - i - 1]; who = j; } }
    (least, who)
}

/// Merge `n` observations with distances `d` (a lower triangle by columns),
/// each standing for `size` of them.
pub fn agglomerate(n: usize, mut d: Vec<f64>, mut size: Vec<f64>, linkage: Linkage) -> Tree {
    if linkage == Linkage::WardD2 { for v in &mut d { *v *= *v; } }
    let mut live = vec![true; n];
    let mut near: Vec<(f64, usize)> = (0..n - 1).map(|i| nearest(n, i, &d, &live)).collect();
    let (mut pairs, mut height) = (Vec::with_capacity(n - 1), Vec::with_capacity(n - 1));
    for _ in 1..n {
        let (mut least, mut i) = (f64::INFINITY, 0);
        for k in 0..n - 1 { if live[k] && near[k].0 < least { least = near[k].0; i = k; } }
        let j = near[i].1; // always the later of the two
        pairs.push((i, j));
        height.push(if linkage == Linkage::WardD2 { least.sqrt() } else { least });
        live[j] = false;
        let (a, b, dij) = (size[i], size[j], d[at(n, i, j)]);
        let mut best = (f64::INFINITY, i);
        for k in 0..n {
            if !live[k] || k == i { continue; }
            let here = at(n, i.min(k), i.max(k));
            let (x, y) = (d[here], d[at(n, j.min(k), j.max(k))]);
            let v = match linkage {
                Linkage::WardD | Linkage::WardD2 => ((a + size[k]) * x + (b + size[k]) * y - size[k] * dij) / (a + b + size[k]),
                Linkage::Single => x.min(y),
                Linkage::Complete => x.max(y),
                Linkage::Average => (a * x + b * y) / (a + b),
                Linkage::Mcquitty => (x + y) / 2.0,
                Linkage::Median => ((x + y) - dij / 2.0) / 2.0,
                Linkage::Centroid => (a * x + b * y - a * b * dij / (a + b)) / (a + b),
            };
            d[here] = v;
            if i < k { if v < best.0 { best = (v, k); } }
            // a centroid may come nearer to an earlier cluster than its neighbour
            else if v < near[k].0 { near[k] = (v, i); }
        }
        size[i] = a + b;
        if i < n - 1 { near[i] = best; }
        for k in 0..n - 1 { if live[k] && k != i && (near[k].1 == i || near[k].1 == j) { near[k] = nearest(n, k, &d, &live); } }
    }
    tree(n, &pairs, height)
}

/// R's form of the merges, and the order that draws them without crossings.
fn tree(n: usize, pairs: &[(usize, usize)], height: Vec<f64>) -> Tree {
    // the step in which each cluster, known by its first member, was last made
    let mut made: Vec<i64> = (1..=n as i64).map(|i| -i).collect();
    let mut merge = Vec::with_capacity(pairs.len());
    for (step, &(i, j)) in pairs.iter().enumerate() {
        let (a, b) = (made[i], made[j]);
        merge.push(if a > 0 && (b < 0 || a > b) { (b, a) } else { (a, b) });
        made[i] = step as i64 + 1;
    }
    let mut order = Vec::with_capacity(n);
    let mut stack = vec![merge.len() as i64];
    while let Some(t) = stack.pop() {
        if t < 0 { order.push((-t) as usize); continue; }
        let (a, b) = merge[t as usize - 1];
        stack.push(b);
        stack.push(a);
    }
    Tree { merge, height, order }
}

/// The members of each merge, as positions from 0.
pub fn members(merge: &[(i64, i64)]) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut all: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(merge.len());
    for &(a, b) in merge {
        let part = |t: i64| if t < 0 { vec![(-t) as usize - 1] } else { let (x, y) = &all[t as usize - 1]; x.iter().chain(y).copied().collect() };
        let pair = (part(a), part(b));
        all.push(pair);
    }
    all
}

/// Every observation's cluster when the tree is cut into `k`, numbered in
/// the order the clusters first appear.
pub fn cut(merge: &[(i64, i64)], k: usize) -> Vec<usize> {
    let n = merge.len() + 1;
    // each observation points up to the merge it is in, up to the cut
    let mut up = vec![0usize; n + merge.len()];
    for (s, &(a, b)) in merge.iter().enumerate().take(n - k) {
        for t in [a, b] { up[if t < 0 { (-t) as usize - 1 } else { n + t as usize - 1 }] = n + s; }
    }
    let mut top: Vec<usize> = (0..up.len()).collect();
    for i in (0..up.len()).rev() { if up[i] > 0 { top[i] = top[up[i]]; } }
    let mut number = vec![0usize; up.len()];
    let mut next = 0;
    (0..n).map(|i| { let t = top[i]; if number[t] == 0 { next += 1; number[t] = next; } number[t] }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    // points 0, 1, 3, 7 on a line
    fn line() -> Vec<f64> { vec![1.0, 3.0, 7.0, 2.0, 6.0, 4.0] }

    #[test]
    fn linkages_on_a_line() {
        let h = |l| agglomerate(4, line(), vec![1.0; 4], l).height;
        assert_eq!(h(Linkage::Single), [1.0, 2.0, 4.0]);
        assert_eq!(h(Linkage::Complete), [1.0, 3.0, 7.0]);
        assert_eq!(h(Linkage::Average), [1.0, 2.5, 17.0 / 3.0]);
    }

    #[test]
    fn a_cut_numbers_clusters_as_they_appear() {
        let t = agglomerate(4, line(), vec![1.0; 4], Linkage::Complete);
        assert_eq!(t.merge, [(-1, -2), (-3, 1), (-4, 2)]);
        assert_eq!(t.order, [4, 3, 1, 2]);
        assert_eq!(cut(&t.merge, 1), [1, 1, 1, 1]);
        assert_eq!(cut(&t.merge, 2), [1, 1, 1, 2]);
        assert_eq!(cut(&t.merge, 3), [1, 1, 2, 3]);
        assert_eq!(cut(&t.merge, 4), [1, 2, 3, 4]);
    }
}
