//! `unlist(x, recursive = TRUE, use.names = TRUE)`, after R's bind.c: the
//! result type is the highest leaf type (logical < integer < double <
//! character), factors combine into a factor, and names follow R's
//! `NewExtractNames` / `namesCount` rules (`a.b`, `a1 a2`, a lone `a`).

use super::args::match_args;
use super::core::{elements, str_vec};
use crate::Engine;
use r2_types::{Attrs, EnvRef, EvalArg, Factor, R2Err, RVal};
use std::sync::Arc;

/// The children of a list-like value with their names ("" when unnamed).
fn children(v: &RVal) -> Option<Vec<(Arc<str>, RVal)>> {
    let blank = || Arc::from("");
    match v {
        RVal::List(items, _) => Some(items.iter().map(|(n, x)| (n.clone().unwrap_or_else(blank), x.clone())).collect()),
        RVal::DataFrame(df) => Some(df.columns.iter().map(|(n, x)| (n.clone(), x.clone())).collect()),
        _ => None,
    }
}

fn is_atomic(v: &RVal) -> bool {
    matches!(v, RVal::Numeric(..) | RVal::Integer(..) | RVal::Logical(..) | RVal::Character(..) | RVal::Factor(..) | RVal::Matrix(..))
}

/// An atomic leaf's length and element names.
fn atomic_names(v: &RVal) -> (usize, Option<Vec<Arc<str>>>) {
    let n = r2_types::rval_length(v);
    match v {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => (n, at.names.clone()),
        _ => (n, None),
    }
}

/// R's `namesCount`, capped at 2: how many unnamed leaves sit under a tag.
fn names_count(v: &RVal, recurse: bool, count: &mut usize) {
    match children(v) {
        Some(items) if recurse => {
            for (n, x) in items {
                if *count > 1 { break; }
                if n.is_empty() { names_count(&x, recurse, count); }
            }
        }
        Some(items) => *count = (*count + items.len()).min(2),
        None if matches!(v, RVal::Null) => {}
        None if is_atomic(v) => *count = (*count + atomic_names(v).0).min(2),
        None => *count = (*count + 1).min(2),
    }
}

fn new_name(base: &str, tag: &str, seqno: usize, count: usize) -> Arc<str> {
    match (base.is_empty(), tag.is_empty()) {
        (false, false) => Arc::from(format!("{base}.{tag}").as_str()),
        (false, true) if count == 1 => Arc::from(base),
        (false, true) => Arc::from(format!("{base}{seqno}").as_str()),
        (true, false) => Arc::from(tag),
        (true, true) => Arc::from(""),
    }
}

struct Names { seqno: usize, count: usize, out: Vec<Arc<str>> }

/// R's `NewExtractNames`: one name per element the value contributes.
fn extract(v: &RVal, base: &str, tag: &str, recurse: bool, nd: &mut Names) {
    let own_base;
    let (saved_seq, saved_count) = (nd.seqno, nd.count);
    let base: &str = if tag.is_empty() { base } else {
        own_base = if base.is_empty() { tag.to_string() } else { format!("{base}.{tag}") };
        nd.count = 0;
        names_count(v, recurse, &mut nd.count);
        nd.seqno = 0;
        &own_base
    };
    match children(v) {
        Some(items) if recurse => for (n, x) in &items { extract(x, base, n, recurse, nd); },
        Some(items) => for (n, _) in &items { nd.seqno += 1; nd.out.push(new_name(base, n, nd.seqno, nd.count)); },
        None if matches!(v, RVal::Null) => {}
        None if is_atomic(v) => {
            let (len, names) = atomic_names(v);
            for i in 0..len {
                nd.seqno += 1;
                let t = names.as_ref().map(|n| n[i].clone()).unwrap_or_else(|| Arc::from(""));
                nd.out.push(new_name(base, &t, nd.seqno, nd.count));
            }
        }
        None => { nd.seqno += 1; nd.out.push(new_name(base, "", nd.seqno, nd.count)); }
    }
    if !tag.is_empty() { nd.count = saved_count; nd.seqno += saved_seq; }
}

/// The values the result is built from: atomic leaves, or (for a list
/// result) single elements.
fn leaves(v: &RVal, recurse: bool, depth: usize, out: &mut Vec<RVal>) {
    match children(v) {
        Some(items) if recurse || depth == 0 => for (_, x) in items { leaves(&x, recurse, depth + 1, out) },
        Some(items) => out.extend(items.into_iter().map(|(_, x)| x)),
        None if matches!(v, RVal::Null) => {}
        None => out.push(v.clone()),
    }
}

fn rank(v: &RVal) -> u8 {
    match v {
        RVal::Logical(..) => 1,
        RVal::Integer(..) | RVal::Factor(..) => 2,
        RVal::Numeric(..) | RVal::Matrix(..) => 3,
        RVal::Character(..) => 4,
        _ => 5,
    }
}

/// A leaf with factors as their integer codes and matrices as doubles.
fn plain(v: &RVal) -> RVal {
    match v {
        RVal::Factor(f) => RVal::Integer(f.codes.iter().map(|c| c.map(|i| i as i32 + 1)).collect::<Vec<_>>().into(), Attrs::default()),
        RVal::Matrix(m) => RVal::Numeric(m.data.iter().map(|&x| Some(x)).collect::<Vec<_>>().into(), Attrs::default()),
        other => other.clone(),
    }
}

fn combine(leaves: &[RVal]) -> RVal {
    if !leaves.is_empty() && leaves.iter().all(|l| matches!(l, RVal::Factor(_))) {
        let mut levels: Vec<Arc<str>> = Vec::new();
        let mut codes = Vec::new();
        for l in leaves {
            if let RVal::Factor(f) = l {
                for c in &f.codes {
                    codes.push(c.map(|i| {
                        let lv = &f.levels[i as usize];
                        match levels.iter().position(|x| x == lv) {
                            Some(p) => p as u32,
                            None => { levels.push(lv.clone()); (levels.len() - 1) as u32 }
                        }
                    }));
                }
            }
        }
        return RVal::Factor(Factor { codes, levels, ordered: false });
    }
    let leaves: Vec<RVal> = leaves.iter().map(plain).collect();
    let d = Attrs::default;
    match leaves.iter().map(rank).max().unwrap_or(0) {
        0 => RVal::Null,
        1 => RVal::Logical(leaves.iter().flat_map(|l| match l { RVal::Logical(v, _) => v.to_vec(), _ => Vec::new() }).collect::<Vec<_>>().into(), d()),
        2 => RVal::Integer(leaves.iter().flat_map(|l| match l {
            RVal::Integer(v, _) => v.to_vec(),
            RVal::Logical(v, _) => v.iter().map(|b| b.map(|b| b as i32)).collect(),
            _ => Vec::new(),
        }).collect::<Vec<_>>().into(), d()),
        3 => RVal::Numeric(leaves.iter().flat_map(|l| match l {
            RVal::Numeric(v, _) => v.to_vec(),
            RVal::Integer(v, _) => v.iter().map(|x| x.map(|x| x as f64)).collect(),
            RVal::Logical(v, _) => v.iter().map(|b| b.map(|b| b as i32 as f64)).collect(),
            _ => Vec::new(),
        }).collect::<Vec<_>>().into(), d()),
        _ => RVal::Character(leaves.iter().flat_map(str_vec).collect::<Vec<_>>().into(), d()),
    }
}

pub(crate) fn bi_unlist(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let m = match_args("unlist", a, &["x", "recursive", "use.names"])?;
    let x = m.get("x").cloned().unwrap_or(RVal::Null);
    let flag = |k: &str| !matches!(m.get(k), Some(RVal::Logical(l, _)) if l.first() == Some(&Some(false)));
    let (recurse, use_names) = (flag("recursive"), flag("use.names"));
    let Some(_) = children(&x) else { return Ok(x) };
    let mut ls = Vec::new();
    leaves(&x, recurse, 0, &mut ls);
    // a list result when a leaf is not atomic (a function, or a list kept by recursive = FALSE)
    let as_list = ls.iter().any(|l| !is_atomic(l))
        || (!recurse && children(&x).unwrap_or_default().iter().any(|(_, v)| children(v).is_some()));
    let names = use_names.then(|| {
        let mut nd = Names { seqno: 0, count: 0, out: Vec::new() };
        for (n, v) in children(&x).unwrap_or_default() {
            nd.seqno = 0;
            nd.count = 0;
            extract(&v, "", &n, recurse, &mut nd);
        }
        nd.out
    }).filter(|n| n.iter().any(|s| !s.is_empty()));
    if as_list {
        let els: Vec<RVal> = ls.iter().flat_map(|l| if is_atomic(l) { elements(&plain(l)) } else { vec![l.clone()] }).collect();
        let names = names.filter(|n| n.len() == els.len());
        return Ok(RVal::list(els.into_iter().enumerate().map(|(i, v)| (names.as_ref().map(|n| n[i].clone()), v)).collect()));
    }
    let mut out = combine(&ls);
    let len = r2_types::rval_length(&out);
    if let (Some(ns), RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at)) = (names, &mut out) {
        if ns.len() == len { at.names = Some(ns); }
    }
    Ok(out)
}
