//! Numeric-key fast path for `merge`.
//!
//! When every key column on both sides is double or integer, each cell
//! becomes one `u64` whose unsigned order is R's sort order (NaN after
//! +Inf, NA last). Equal keys have equal codes: `-0 == 0` and integer `1`
//! equals double `1`, as in R's `match`. Both sides are put in key order by
//! an LSD radix sort (stable, so equal keys keep row order) and joined by
//! one merge walk, which yields the pairs already sorted — the old path
//! sorted every output pair with a comparator that allocated twice per
//! comparison. No key is ever formatted as a string.

use r2_types::RVal;
use std::cmp::Ordering;

const NA_CODE: u64 = u64::MAX;
const NAN_CODE: u64 = u64::MAX - 1;

#[inline]
fn f64_code(x: f64) -> u64 {
    if x.is_nan() { return NAN_CODE; }
    let b = (if x == 0.0 { 0.0f64 } else { x }).to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

/// One key column as order codes, or `None` if it is not numeric.
fn column_codes(col: &RVal) -> Option<Vec<u64>> {
    match col {
        RVal::Numeric(v, _) => {
            let c = v.columnar();
            Some(if c.is_dense() {
                c.values().iter().map(|&x| f64_code(x)).collect()
            } else {
                (0..c.len()).map(|i| c.get(i).map_or(NA_CODE, f64_code)).collect()
            })
        }
        RVal::Integer(v, _) => {
            let c = v.columnar();
            Some(if c.is_dense() {
                c.values().iter().map(|&n| f64_code(n as f64)).collect()
            } else {
                (0..c.len()).map(|i| c.get(i).map_or(NA_CODE, |n| f64_code(n as f64))).collect()
            })
        }
        _ => None,
    }
}

/// Codes for every key column of both frames, when all of them are numeric.
pub(crate) fn numeric_keys(kx: &[&RVal], ky: &[&RVal]) -> Option<(Vec<Vec<u64>>, Vec<Vec<u64>>)> {
    let (mut cx, mut cy) = (Vec::new(), Vec::new());
    for (x, y) in kx.iter().zip(ky) {
        match (x, y) {
            (RVal::Numeric(..) | RVal::Integer(..), RVal::Numeric(..) | RVal::Integer(..)) => {
                cx.push(column_codes(x)?);
                cy.push(column_codes(y)?);
            }
            (RVal::Character(a, _), RVal::Character(b, _)) => {
                let (p, q) = chr_pair_codes(a, b);
                cx.push(p);
                cy.push(q);
            }
            _ => return None,
        }
    }
    Some((cx, cy))
}

/// A pair of character key columns as order codes: each distinct string
/// (keyed through `StrIds`, pooled strings by pointer) coded by its rank in
/// R's collation order over both columns; NA keeps `NA_CODE`.
fn chr_pair_codes(a: &[r2_types::Character], b: &[r2_types::Character]) -> (Vec<u64>, Vec<u64>) {
    let mut ids = r2_types::StrIds::default();
    let (ia, ib) = (ids.ids(a), ids.ids(b));
    let keys: Vec<_> = ids.uniq.iter().map(|s| r2_types::collation_key(s)).collect();
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&p, &q| keys[p].cmp(&keys[q]));
    let mut rank = vec![0u64; keys.len()];
    for (r, &u) in order.iter().enumerate() { rank[u] = r as u64; }
    let code = |v: Vec<Option<u32>>| v.into_iter().map(|i| i.map_or(NA_CODE, |i| rank[i as usize])).collect();
    (code(ia), code(ib))
}

/// Row order by composite key: LSD radix, last key column first. Each
/// column is gathered once into contiguous (code, row) pairs, then up to
/// eight byte passes run on them; a pass whose byte is the same for every
/// row (the high bytes of small keys) is skipped.
#[cfg(test)]
pub(crate) fn radix_order(keys: &[Vec<u64>], n: usize) -> Vec<u32> { radix_sort(keys, n).0 }

/// `radix_order` plus the first key column's codes in that order, so a
/// one-column join walks its keys sequentially instead of gathering them.
fn radix_sort(keys: &[Vec<u64>], n: usize) -> (Vec<u32>, Vec<u64>) {
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut a: Vec<(u64, u32)> = Vec::with_capacity(n);
    let mut b: Vec<(u64, u32)> = vec![(0, 0); n];
    for col in keys.iter().rev() {
        a.clear();
        a.extend(order.iter().map(|&r| (col[r as usize], r)));
        let mut hist = vec![[0usize; 256]; 8];
        for &(k, _) in &a {
            for (p, h) in hist.iter_mut().enumerate() { h[((k >> (8 * p)) & 0xff) as usize] += 1; }
        }
        for (p, h) in hist.iter().enumerate() {
            if h.iter().any(|&c| c == n) { continue; }
            let mut pos = [0usize; 256];
            let mut s = 0;
            for d in 0..256 { pos[d] = s; s += h[d]; }
            for &e in &a {
                let d = ((e.0 >> (8 * p)) & 0xff) as usize;
                b[pos[d]] = e;
                pos[d] += 1;
            }
            std::mem::swap(&mut a, &mut b);
        }
        for (o, &(_, r)) in order.iter_mut().zip(&a) { *o = r; }
    }
    let first = a.iter().map(|e| e.0).collect();
    (order, first)
}

#[inline]
fn cmp_rows(x: &[Vec<u64>], i: u32, y: &[Vec<u64>], j: u32) -> Ordering {
    for (cx, cy) in x.iter().zip(y) {
        let o = cx[i as usize].cmp(&cy[j as usize]);
        if o != Ordering::Equal { return o; }
    }
    Ordering::Equal
}

/// "No row on this side" in a join index vector. Indices are `u32`, a
/// quarter of `Option<usize>`'s 16 bytes, for the walk and every gather.
pub(crate) const NO_ROW: u32 = u32::MAX;

#[inline]
pub(crate) fn opt(r: u32) -> Option<usize> { if r == NO_ROW { None } else { Some(r as usize) } }

/// Sort-merge join. Returns the left and right row of each output row
/// (`NO_ROW` = the unmatched side of an outer join), in key order when
/// `sort`, else in R's `sort = FALSE` order.
pub(crate) fn join(
    kx: &[Vec<u64>], ky: &[Vec<u64>], n1: usize, n2: usize,
    all_x: bool, all_y: bool, sort: bool,
) -> (Vec<u32>, Vec<u32>) {
    let (lo, sx) = radix_sort(kx, n1);
    let (ro, sy) = radix_sort(ky, n2);
    // One key column: compare the sorted codes in sequence. Several: by row.
    let one = kx.len() == 1;
    let lr = |a: usize, b: usize| if one { sx[a].cmp(&sy[b]) } else { cmp_rows(kx, lo[a], ky, ro[b]) };
    let ll = |p: usize, q: usize| if one { sx[p] == sx[q] } else { cmp_rows(kx, lo[p], kx, lo[q]) == Ordering::Equal };
    let rr = |p: usize, q: usize| if one { sy[p] == sy[q] } else { cmp_rows(ky, ro[p], ky, ro[q]) == Ordering::Equal };
    let mut li: Vec<u32> = Vec::with_capacity(n1.max(n2));
    let mut ri: Vec<u32> = Vec::with_capacity(n1.max(n2));
    let mut group: Vec<u32> = Vec::new();
    let (mut a, mut b) = (0usize, 0usize);
    while a < n1 || b < n2 {
        if !sort { group.resize(li.len(), NO_ROW); }
        let o = if a == n1 { Ordering::Greater } else if b == n2 { Ordering::Less }
                else { lr(a, b) };
        match o {
            Ordering::Less => {
                if all_x { li.push(lo[a]); ri.push(NO_ROW); }
                a += 1;
            }
            Ordering::Greater => {
                if all_y { li.push(NO_ROW); ri.push(ro[b]); }
                b += 1;
            }
            Ordering::Equal => {
                let mut ae = a + 1;
                while ae < n1 && ll(ae, a) { ae += 1; }
                let mut be = b + 1;
                while be < n2 && rr(be, b) { be += 1; }
                if be == b + 1 {
                    // One right row per key (a lookup table): bulk copy.
                    li.extend_from_slice(&lo[a..ae]);
                    ri.resize(li.len(), ro[b]);
                } else {
                    for &i in &lo[a..ae] {
                        for &j in &ro[b..be] { li.push(i); ri.push(j); }
                    }
                }
                // Stable radix: lo[a] is the group's first left row.
                if !sort { group.resize(li.len(), lo[a]); }
                a = ae;
                b = be;
            }
        }
    }
    if !sort {
        group.resize(li.len(), NO_ROW);
        unsorted_order(&mut li, &mut ri, &group);
    }
    (li, ri)
}

/// R's `sort = FALSE` order: matched rows grouped by key, groups in order
/// of their first left row; then left-only rows; then right-only rows.
fn unsorted_order(li: &mut Vec<u32>, ri: &mut Vec<u32>, group: &[u32]) {
    let mut p: Vec<(u8, u32, u32, u32)> = li.iter().zip(ri.iter()).zip(group)
        .map(|((&l, &r), &g)| match (l != NO_ROW, r != NO_ROW) {
            (true, true) => (0, g, l, r),
            (true, false) => (1, l, l, r),
            (false, true) => (2, r, l, r),
            (false, false) => (3, 0, l, r),
        })
        .collect();
    p.sort_unstable();
    *li = p.iter().map(|q| q.2).collect();
    *ri = p.iter().map(|q| q.3).collect();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_follow_r_order() {
        let v = [f64::NEG_INFINITY, -2.5, -0.0, 0.0, 1e-300, 3.0, f64::INFINITY, f64::NAN];
        let c: Vec<u64> = v.iter().map(|&x| f64_code(x)).collect();
        assert_eq!(c[2], c[3], "-0 and 0 are one key");
        for w in c.windows(2) { assert!(w[0] <= w[1]); }
        assert!(f64_code(f64::NAN) < NA_CODE);
    }

    #[test]
    fn radix_is_stable_and_sorted() {
        let k = vec![vec![5u64, 1, 5, 300, 1, 70000, 2]];
        assert_eq!(radix_order(&k, 7), vec![1, 4, 6, 0, 2, 3, 5]);
        let k2 = vec![vec![1u64, 0, 1, 0], vec![9u64, 9, 3, 3]];
        assert_eq!(radix_order(&k2, 4), vec![3, 1, 2, 0]);
    }

    #[test]
    fn outer_join_order() {
        let kx = vec![vec![f64_code(3.0), f64_code(1.0), f64_code(2.0)]];
        let ky = vec![vec![f64_code(2.0), f64_code(4.0), f64_code(2.0)]];
        let (l, r) = join(&kx, &ky, 3, 3, true, true, true);
        let (l, r): (Vec<_>, Vec<_>) = (l.into_iter().map(opt).collect(), r.into_iter().map(opt).collect());
        assert_eq!(l, vec![Some(1), Some(2), Some(2), Some(0), None]);
        assert_eq!(r, vec![None, Some(0), Some(2), None, Some(1)]);
        let (l, r) = join(&kx, &ky, 3, 3, true, true, false);
        let (l, r): (Vec<_>, Vec<_>) = (l.into_iter().map(opt).collect(), r.into_iter().map(opt).collect());
        // R: matched groups first, then left-only, then right-only.
        assert_eq!(l, vec![Some(2), Some(2), Some(0), Some(1), None]);
        assert_eq!(r, vec![Some(0), Some(2), None, None, Some(1)]);
    }
}
