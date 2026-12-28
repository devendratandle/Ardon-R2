//! Orderings as R defines them: string collation, the element comparison
//! behind `sort` / `order` / `rank`, and the exact-equality key behind
//! `unique` / `duplicated`. Every builtin that orders or de-duplicates a
//! vector goes through here, so they agree with each other.

use crate::{Attrs, Character, Factor, Integer, Logical, RVal, Real};
use std::cmp::Ordering;
use std::sync::Arc;

/// Punctuation in the order R's `sort()` puts it on Windows (and in
/// English locales generally): all of it before digits, digits before
/// letters.
const SYMBOL_ORDER: &str = "'- !\"#$%&()*,./:;?@[\\]^_`{|}~+<=>";

/// A lowercase letter's base letter(s) and its accent class (0 = none):
/// `é` is `e` + acute; `œ` and `ß` are `oe` and `ss`, with no accent, as in R.
fn base_letter(c: char) -> (&'static str, u8) {
    match c {
        'à' => ("a", 1), 'á' => ("a", 2), 'â' => ("a", 3), 'ã' => ("a", 4), 'ä' => ("a", 5), 'å' => ("a", 6),
        'æ' => ("ae", 0), 'ç' => ("c", 7),
        'è' => ("e", 1), 'é' => ("e", 2), 'ê' => ("e", 3), 'ë' => ("e", 5),
        'ì' => ("i", 1), 'í' => ("i", 2), 'î' => ("i", 3), 'ï' => ("i", 5),
        'ñ' => ("n", 4),
        'ò' => ("o", 1), 'ó' => ("o", 2), 'ô' => ("o", 3), 'õ' => ("o", 4), 'ö' => ("o", 5), 'ø' => ("o", 8),
        'œ' => ("oe", 0), 'ß' => ("ss", 0),
        'ù' => ("u", 1), 'ú' => ("u", 2), 'û' => ("u", 3), 'ü' => ("u", 5),
        'ý' => ("y", 2), 'ÿ' => ("y", 5),
        _ => ("", 0),
    }
}

/// A string's sort key under `str_collate`: compared field by field —
/// base characters, then accents, then case, then the raw text — so
/// sorting by the key is sorting by `str_collate`. Build it once per
/// element when sorting many strings.
#[derive(PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct CollationKey {
    base: Vec<u32>,
    accent: Vec<u8>,
    upper: Vec<bool>,
    raw: Box<str>,
}

pub fn collation_key(s: &str) -> CollationKey {
    let (mut base, mut accent, mut upper) = (Vec::new(), Vec::new(), Vec::new());
    for c in s.chars() {
        let up = c.is_uppercase();
        let lc = c.to_lowercase().next().unwrap_or(c);
        let (letters, acc) = base_letter(lc);
        let mut push = |b: char| {
            base.push(match SYMBOL_ORDER.find(b) {
                Some(i) => 1 + i as u32,
                None if b.is_ascii_digit() => 100 + b as u32,
                None if b.is_ascii_control() => 0,
                None => 1000 + b as u32,
            });
            accent.push(acc);
            upper.push(up);
        };
        if letters.is_empty() { push(lc) } else { letters.chars().for_each(&mut push) }
    }
    CollationKey { base, accent, upper, raw: s.into() }
}

/// R's string order in the locale R runs in on Windows and in English
/// UTF-8 locales (`English_*.utf8`, `en_US.UTF-8`) — not the C locale's
/// byte order. Compared level by level: first the base characters
/// (punctuation < digits < letters, letters case- and accent-blind), then
/// accents (`e` before `é`), then case (lowercase first):
/// `"a" "A" "b" "B"`, `"naive" "Naive" "naïve"`, `"a-c" "ab"`. Identical
/// strings are the only ones that compare equal.
pub fn str_collate(a: &str, b: &str) -> Ordering {
    if a == b { return Ordering::Equal; }
    collation_key(a).cmp(&collation_key(b))
}

/// One atomic vector seen as sortable elements. NA — and for doubles NaN
/// — is "missing": R's sort drops it and order puts it last.
pub enum SortCol<'a> {
    Num(&'a [Real]),
    Int(&'a [Integer]),
    Lgl(&'a [Logical]),
    /// Strings carry their collation keys, built once.
    Str(&'a [Character], Vec<Option<CollationKey>>),
    /// A factor sorts by its codes, i.e. in level order.
    Fac(&'a [Option<u32>]),
}

impl<'a> SortCol<'a> {
    pub fn new(v: &'a RVal) -> Option<SortCol<'a>> {
        Some(match v {
            RVal::Numeric(x, _) => SortCol::Num(x),
            RVal::Integer(x, _) => SortCol::Int(x),
            RVal::Logical(x, _) => SortCol::Lgl(x),
            RVal::Character(x, _) => SortCol::Str(x, x.iter().map(|e| e.as_deref().map(collation_key)).collect()),
            RVal::Factor(f) => SortCol::Fac(&f.codes),
            _ => return None,
        })
    }

    pub fn len(&self) -> usize {
        match self {
            SortCol::Num(x) => x.len(), SortCol::Int(x) => x.len(), SortCol::Lgl(x) => x.len(),
            SortCol::Str(x, _) => x.len(), SortCol::Fac(x) => x.len(),
        }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    pub fn is_na(&self, i: usize) -> bool {
        match self {
            SortCol::Num(x) => x[i].map_or(true, f64::is_nan),
            SortCol::Int(x) => x[i].is_none(),
            SortCol::Lgl(x) => x[i].is_none(),
            SortCol::Str(x, _) => x[i].is_none(),
            SortCol::Fac(x) => x[i].is_none(),
        }
    }

    /// Compare two non-missing elements.
    pub fn cmp(&self, i: usize, j: usize) -> Ordering {
        match self {
            SortCol::Num(x) => x[i].partial_cmp(&x[j]).unwrap_or(Ordering::Equal),
            SortCol::Int(x) => x[i].cmp(&x[j]),
            SortCol::Lgl(x) => x[i].cmp(&x[j]),
            SortCol::Str(_, keys) => keys[i].cmp(&keys[j]),
            SortCol::Fac(x) => x[i].cmp(&x[j]),
        }
    }
}

/// Where missing values go: R's `na.last = TRUE / FALSE / NA`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum NaLast { Last, First, Remove }

/// `order(k1, k2, ..., decreasing, na.last)` as 0-based indices: a stable
/// sort by the first key, ties broken by the next. Missing values are
/// placed by `na_last` whatever `decreasing` says, as in R.
pub fn order_indices(keys: &[SortCol], decreasing: bool, na_last: NaLast) -> Vec<usize> {
    if let [key @ (SortCol::Num(_) | SortCol::Int(_))] = keys {
        return order_numeric(key, decreasing, na_last);
    }
    let n = keys.first().map_or(0, SortCol::len);
    let mut idx: Vec<usize> = (0..n).collect();
    if na_last == NaLast::Remove {
        idx.retain(|&i| !keys.iter().any(|k| k.is_na(i)));
    }
    idx.sort_by(|&i, &j| {
        for k in keys {
            let ord = match (k.is_na(i), k.is_na(j)) {
                (true, true) => Ordering::Equal,
                (true, false) => if na_last == NaLast::First { Ordering::Less } else { Ordering::Greater },
                (false, true) => if na_last == NaLast::First { Ordering::Greater } else { Ordering::Less },
                (false, false) => if decreasing { k.cmp(j, i) } else { k.cmp(i, j) },
            };
            if ord != Ordering::Equal { return ord; }
        }
        Ordering::Equal
    });
    idx
}

/// The common case — one numeric or integer key — without the per-
/// comparison NA checks and dispatch of the general path (which made
/// `sort()` of 1e6 doubles 6.6x slower than R): sort (value, position)
/// pairs, ties by position (stable, as R), then place the missing values.
fn order_numeric(key: &SortCol, decreasing: bool, na_last: NaLast) -> Vec<usize> {
    let n = key.len();
    let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(n);
    let mut missing: Vec<usize> = Vec::new();
    for i in 0..n {
        let v = match key {
            SortCol::Num(x) => x[i].filter(|v| !v.is_nan()),
            SortCol::Int(x) => x[i].map(f64::from),
            _ => unreachable!("order_numeric takes numeric keys"),
        };
        match v { Some(v) => pairs.push((v, i)), None => missing.push(i) }
    }
    // R's radix order: stable, ties keep their positions. -0 and 0 are
    // equal in R, so -0 is keyed as 0.
    let mut keyed: Vec<(u64, usize)> = pairs.iter().map(|&(v, i)| {
        let k = order_key(if v == 0.0 { 0.0 } else { v });
        (if decreasing { !k } else { k }, i)
    }).collect();
    radix_sort(&mut keyed);
    let mut idx: Vec<usize> = keyed.into_iter().map(|(_, i)| i).collect();
    match na_last {
        NaLast::Remove => {}
        NaLast::Last => idx.extend(missing),
        NaLast::First => { missing.extend(idx); idx = missing; }
    }
    idx
}


/// A double as an unsigned key in the same order (NaN never reaches here):
/// positives flip the sign bit, negatives flip every bit.
#[inline]
fn order_key(v: f64) -> u64 {
    let b = v.to_bits();
    if b >> 63 == 1 { !b } else { b ^ (1 << 63) }
}

/// Stable LSD radix sort of (key, position) pairs by key: 11-bit digits,
/// all six histograms in one pass, a pass skipped when every key has the
/// same digit there (the high digits of doubles in a narrow range).
fn radix_sort(v: &mut Vec<(u64, usize)>) {
    const BITS: u32 = 11;
    const PASSES: usize = 6; // 66 >= 64 bits
    const B: usize = 1 << BITS;
    let n = v.len();
    if n < 2 { return; }
    let mut hist = vec![[0usize; B]; PASSES];
    for &(k, _) in v.iter() {
        for (p, h) in hist.iter_mut().enumerate() { h[((k >> (BITS as usize * p)) as usize) & (B - 1)] += 1; }
    }
    let mut tmp: Vec<(u64, usize)> = vec![(0, 0); n];
    for (p, h) in hist.iter().enumerate() {
        if h.iter().any(|&c| c == n) { continue; } // one digit value: nothing moves
        let mut pos = [0usize; B];
        let mut s = 0;
        for d in 0..B { pos[d] = s; s += h[d]; }
        let shift = BITS as usize * p;
        for &e in v.iter() {
            let d = ((e.0 >> shift) as usize) & (B - 1);
            tmp[pos[d]] = e;
            pos[d] += 1;
        }
        std::mem::swap(v, &mut tmp);
    }
}
/// `x[idx]` for an atomic vector or factor, keeping its type and
/// reordering its names. Other attributes are dropped, as R's `sort`
/// and `unique` do.
pub fn take(v: &RVal, idx: &[usize]) -> RVal {
    let names = |at: &Attrs| {
        let mut out = Attrs::default();
        out.names = at.names.as_ref().map(|ns| idx.iter().map(|&i| ns[i].clone()).collect());
        out
    };
    match v {
        RVal::Numeric(x, at) => RVal::Numeric(idx.iter().map(|&i| x[i]).collect::<Vec<Real>>().into(), names(at)),
        RVal::Integer(x, at) => RVal::Integer(idx.iter().map(|&i| x[i]).collect::<Vec<Integer>>().into(), names(at)),
        RVal::Logical(x, at) => RVal::Logical(idx.iter().map(|&i| x[i]).collect::<Vec<Logical>>().into(), names(at)),
        RVal::Character(x, at) => RVal::Character(idx.iter().map(|&i| x[i].clone()).collect(), names(at)),
        RVal::Factor(f) => RVal::Factor(Factor {
            codes: idx.iter().map(|&i| f.codes[i]).collect(), levels: f.levels.clone(), ordered: f.ordered, contrasts: f.contrasts.clone(),
        }),
        other => other.clone(),
    }
}

/// `take`, keeping the class too: a Date column stays a Date.
pub fn take_classed(v: &RVal, idx: &[usize]) -> RVal {
    let mut out = take(v, idx);
    if let (RVal::Numeric(_, from) | RVal::Integer(_, from) | RVal::Logical(_, from) | RVal::Character(_, from),
            RVal::Numeric(_, to) | RVal::Integer(_, to) | RVal::Logical(_, to) | RVal::Character(_, to)) = (v, &mut out) {
        to.class = from.class.clone();
        to.custom = from.custom.clone();
        to.custom.remove("dimnames");
    }
    out
}

/// Exact identity of one element for `unique` / `duplicated` / `match`:
/// NA and NaN are distinct values, `0 == -0`, and doubles compare by value
/// (R uses no tolerance).
#[derive(PartialEq, Eq, Hash, Clone, Debug)]
pub enum ElemKey {
    Na,
    NaN,
    Num(u64),
    Int(i32),
    Lgl(bool),
    Str(Arc<str>),
}

/// The `ElemKey` of every element, or `None` for a non-atomic value.
pub fn elem_keys(v: &RVal) -> Option<Vec<ElemKey>> {
    Some(match v {
        RVal::Numeric(x, _) => x.iter().map(|e| match e {
            None => ElemKey::Na,
            Some(d) if d.is_nan() => ElemKey::NaN,
            Some(d) => ElemKey::Num(if *d == 0.0 { 0 } else { d.to_bits() }),
        }).collect(),
        RVal::Integer(x, _) => x.iter().map(|e| e.map_or(ElemKey::Na, ElemKey::Int)).collect(),
        RVal::Logical(x, _) => x.iter().map(|e| e.map_or(ElemKey::Na, ElemKey::Lgl)).collect(),
        RVal::Character(x, _) => x.iter().map(|e| e.clone().map_or(ElemKey::Na, ElemKey::Str)).collect(),
        RVal::Factor(f) => f.codes.iter().map(|c| c.map_or(ElemKey::Na, |c| ElemKey::Int(c as i32))).collect(),
        _ => return None,
    })
}

/// `duplicated(x)`: whether each element equals an earlier one.
pub fn duplicated_mask(keys: &[ElemKey]) -> Vec<bool> {
    let mut seen: crate::intern::FxSet<&ElemKey> = crate::intern::FxSet::default();
    keys.iter().map(|k| !seen.insert(k)).collect()
}

/// `duplicated(x)` for any atomic vector: strings keyed through `StrIds`
/// (pointer first), everything else through its `ElemKey`. NA is a value.
pub fn duplicated_of(v: &RVal) -> Option<Vec<bool>> {
    if let RVal::Character(x, _) = v {
        let mut ids = crate::StrIds::default();
        let mut seen: Vec<bool> = Vec::new();
        let mut na_seen = false;
        return Some(x.iter().map(|e| match e {
            None => { let d = na_seen; na_seen = true; d }
            Some(s) => {
                let i = ids.id(s) as usize;
                if i == seen.len() { seen.push(false); }
                let d = seen[i];
                seen[i] = true;
                d
            }
        }).collect());
    }
    Some(duplicated_mask(&elem_keys(v)?))
}

/// A double as a match key: 0 and -0 one value, NaN its own value.
#[inline]
fn match_key(d: f64) -> u64 { if d == 0.0 { 0 } else if d.is_nan() { f64::NAN.to_bits() } else { d.to_bits() } }

/// R's `match(x, table)`: the first position in `table` of each element of
/// `x` (0-based), `None` for no match. NA matches NA, NaN matches NaN. If
/// either side is character or a factor both compare as strings (R's
/// coercion); otherwise as numbers. `None` for a non-atomic argument.
pub fn match_positions(x: &RVal, table: &RVal) -> Option<Vec<Option<usize>>> {
    let stringy = |v: &RVal| matches!(v, RVal::Character(..) | RVal::Factor(..));
    if stringy(x) || stringy(table) {
        // a character vector is read in place; others become labels once
        let labels = |v: &RVal| -> Option<crate::Strs> {
            match v { RVal::Character(c, _) => Some(c.clone()), other => Some(crate::factor_labels(other)?.0.into()) }
        };
        let (tl, xl) = (labels(table)?, labels(x)?);
        let mut ids = crate::StrIds::default();
        let mut first: Vec<usize> = Vec::new();
        let mut na_at: Option<usize> = None;
        for (j, e) in tl.iter().enumerate() {
            match e {
                None => { na_at.get_or_insert(j); }
                Some(s) => { if ids.id(s) as usize == first.len() { first.push(j); } }
            }
        }
        return Some(xl.iter().map(|e| match e {
            None => na_at,
            Some(s) => ids.find(s).map(|i| first[i as usize]),
        }).collect());
    }
    let reals = |v: &RVal| -> Option<Vec<Real>> {
        match v {
            RVal::Numeric(r, _) => Some(r.to_vec()),
            RVal::Integer(r, _) => Some(r.iter().map(|z| z.map(f64::from)).collect()),
            RVal::Logical(r, _) => Some(r.iter().map(|z| z.map(|b| if b { 1.0 } else { 0.0 })).collect()),
            RVal::Null => Some(Vec::new()),
            _ => None,
        }
    };
    let (t, xs) = (reals(table)?, reals(x)?);
    let mut first: crate::intern::FxMap<u64, usize> = crate::intern::FxMap::default();
    let mut na_at: Option<usize> = None;
    for (j, e) in t.iter().enumerate() {
        match e { None => { na_at.get_or_insert(j); } Some(d) => { first.entry(match_key(*d)).or_insert(j); } }
    }
    Some(xs.iter().map(|e| match e { None => na_at, Some(d) => first.get(&match_key(*d)).copied() }).collect())
}

/// An NA-free numeric or integer vector as doubles, read in place when it is
/// already a dense double column.
fn dense_f64(v: &RVal) -> Option<std::borrow::Cow<'_, [f64]>> {
    match v {
        RVal::Numeric(r, _) if r.columnar().is_dense() => Some(std::borrow::Cow::Owned(r.columnar().values().to_vec())),
        RVal::Integer(r, _) => {
            let c = r.columnar();
            c.is_dense().then(|| std::borrow::Cow::Owned(c.values().iter().map(|&i| i as f64).collect()))
        }
        _ => None,
    }
}

/// `match(x, table)` for two NA-free numeric/integer vectors, without the
/// boxed `Option` round trips: 1-based positions, 0 for no match. Whole-
/// number tables with a compact range use a direct index (one array read
/// per element); others a hash of the bits (0 and -0 one key, NaN its own).
/// `None` when either side is not such a vector (callers fall back).
pub fn match_dense(x: &RVal, table: &RVal) -> Option<Vec<i32>> {
    let (xs, ts) = (dense_f64(x)?, dense_f64(table)?);
    if ts.is_empty() { return Some(vec![0; xs.len()]); }
    let whole = |v: f64| v == v.trunc() && v.abs() < 2147483648.0;
    if ts.iter().all(|&v| whole(v)) {
        let (lo, hi) = ts.iter().fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        let span = (hi - lo) as usize + 1;
        if span <= 4 * ts.len() + 4096 {
            let mut pos = vec![0i32; span];
            for (j, &v) in ts.iter().enumerate().rev() { pos[(v - lo) as usize] = j as i32 + 1; }
            return Some(xs.iter().map(|&v| if v >= lo && v <= hi && v == v.trunc() { pos[(v - lo) as usize] } else { 0 }).collect());
        }
    }
    let mut first: crate::intern::FxMap<u64, i32> = crate::intern::FxMap::default();
    for (j, &v) in ts.iter().enumerate() { first.entry(match_key(v)).or_insert(j as i32 + 1); }
    Some(xs.iter().map(|&v| first.get(&match_key(v)).copied().unwrap_or(0)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collation_matches_r_on_windows() {
        // Each expected order is R 4.6.2's sort() on Windows. R on Linux
        // orders punctuation its own way; R2 gives this order everywhere.
        let sorted = |v: &[&'static str]| { let mut v = v.to_vec(); v.sort_by(|a, b| str_collate(a, b)); v };
        assert_eq!(sorted(&["B", "a", "A", "b", "ab", "Aa"]), ["a", "A", "Aa", "ab", "b", "B"]);
        assert_eq!(sorted(&["item_3", "Item4", "item 1", "item-2"]), ["item-2", "item 1", "item_3", "Item4"]);
        assert_eq!(sorted(&["a-c", "ab", "a-b", "A-b", "aB", "Ab"]), ["a-b", "A-b", "a-c", "ab", "aB", "Ab"]);
        assert_eq!(sorted(&["naïve", "Naive", "nb", "ñ", "n", "naive"]), ["n", "ñ", "naive", "Naive", "naïve", "nb"]);
        assert_eq!(sorted(&["œ", "oe", "ø", "o", "st", "ß", "ss"]), ["o", "ø", "oe", "œ", "ss", "ß", "st"]);
        assert_eq!(sorted(&["SS", "Ss", "ß", "sS"]), ["ß", "sS", "Ss", "SS"]);
    }

    #[test]
    fn order_puts_missing_last_even_when_decreasing() {
        let x = RVal::Numeric(vec![Some(2.0), None, Some(f64::NAN), Some(3.0), Some(1.0)].into(), Attrs::default());
        let k = [SortCol::new(&x).unwrap()];
        assert_eq!(order_indices(&k, false, NaLast::Last), [4, 0, 3, 1, 2]);
        assert_eq!(order_indices(&k, true, NaLast::Last), [3, 0, 4, 1, 2]);
        assert_eq!(order_indices(&k, false, NaLast::Remove), [4, 0, 3]);
    }

    #[test]
    fn keys_separate_na_from_nan_and_merge_signed_zero() {
        let x = RVal::Numeric(vec![None, Some(f64::NAN), Some(0.0), Some(-0.0), None].into(), Attrs::default());
        assert_eq!(duplicated_mask(&elem_keys(&x).unwrap()), [false, false, false, true, true]);
    }
}
