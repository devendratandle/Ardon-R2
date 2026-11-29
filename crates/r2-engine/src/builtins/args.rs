//! Layer 6 block (docs/ARCHITECTURE.md, decision 11): R's argument
//! matching, written once. A builtin states its formals in R's order,
//! `...` included; arguments match as R matches them:
//!
//! 1. exact names;
//! 2. unique partial names, for formals before `...` only;
//! 3. position, for the remaining formals before `...`;
//! 4. everything left goes to `...`.
//!
//! Formals after `...` (`lower`, `tol`, ...) match only by their full name.
//! This replaces each builtin's own `gv`/`gn` reading, which disagreed on
//! whether named arguments count toward position (uniroot took
//! `interval` as its lower bound that way).

use r2_types::{ErrKind, EvalArg, R2Err, RVal};
use std::collections::HashMap;

pub(crate) struct Matched {
    by_name: HashMap<&'static str, RVal>,
    pub dots: Vec<EvalArg>,
}

impl Matched {
    pub fn get(&self, name: &str) -> Option<&RVal> { self.by_name.get(name) }
    #[allow(dead_code)] // block API; the first callers read values with get()
    pub fn has(&self, name: &str) -> bool { self.by_name.contains_key(name) }
}

pub(crate) fn match_args(fname: &str, a: &[EvalArg], formals: &[&'static str]) -> Result<Matched, R2Err> {
    let dots_at = formals.iter().position(|f| *f == "...").unwrap_or(formals.len());
    let mut by_name: HashMap<&'static str, RVal> = HashMap::new();
    let mut used = vec![false; a.len()];
    let dup = |name: &str| R2Err {
        msg: format!("{fname}: formal argument \"{name}\" matched by multiple actual arguments"), kind: ErrKind::Runtime };
    // 1. exact
    for (i, x) in a.iter().enumerate() {
        let Some(n) = x.name.as_deref() else { continue };
        if let Some(f) = formals.iter().find(|f| **f == n && **f != "...") {
            if by_name.contains_key(f) { return Err(dup(f)); }
            by_name.insert(f, x.value.clone());
            used[i] = true;
        }
    }
    // 2. partial, before `...`
    for (i, x) in a.iter().enumerate() {
        if used[i] { continue; }
        let Some(n) = x.name.as_deref() else { continue };
        let hits: Vec<&&'static str> = formals[..dots_at].iter()
            .filter(|f| f.starts_with(n) && !by_name.contains_key(**f)).collect();
        if hits.len() == 1 {
            by_name.insert(hits[0], x.value.clone());
            used[i] = true;
        }
    }
    // 3. position, before `...`
    let free_list: Vec<&'static str> = formals[..dots_at].iter().copied().filter(|f| !by_name.contains_key(f)).collect();
    let mut free = free_list.into_iter();
    for (i, x) in a.iter().enumerate() {
        if used[i] || x.name.is_some() { continue; }
        match free.next() {
            Some(f) => { by_name.insert(f, x.value.clone()); used[i] = true; }
            None => break,
        }
    }
    // 4. the rest
    let dots: Vec<EvalArg> = a.iter().zip(&used).filter(|(_, u)| !**u).map(|(x, _)| x.clone()).collect();
    if dots_at == formals.len() {
        if let Some(x) = dots.iter().find(|x| x.name.as_deref() != Some("_call")) {
            return Err(R2Err { msg: format!("{fname}: unused argument{}",
                x.name.as_deref().map(|n| format!(" ({n})")).unwrap_or_default()), kind: ErrKind::Runtime });
        }
    }
    Ok(Matched { by_name, dots })
}

#[cfg(test)]
mod tests {
    use super::*;
    use r2_types::rnum;
    use std::sync::Arc;

    fn pos(v: f64) -> EvalArg { EvalArg { name: None, value: rnum(v) } }
    fn nm(n: &str, v: f64) -> EvalArg { EvalArg { name: Some(Arc::from(n)), value: rnum(v) } }

    #[test]
    fn r_matching_rules() {
        let f = ["f", "interval", "...", "lower", "upper", "tol"];
        // positional fills f and interval; extras go to dots
        let m = match_args("uniroot", &[pos(1.0), pos(2.0), pos(3.0)], &f).unwrap();
        assert!(m.has("f") && m.has("interval") && m.dots.len() == 1);
        // named before positional; `lower` only by its full name
        let m = match_args("uniroot", &[nm("lower", 0.0), pos(1.0), nm("int", 9.0), nm("tol", 1e-9)], &f).unwrap();
        assert_eq!(m.get("lower").unwrap().scalar_f64().unwrap(), Some(0.0));
        assert_eq!(m.get("interval").unwrap().scalar_f64().unwrap(), Some(9.0));
        assert!(m.has("f") && m.has("tol"));
        let m = match_args("uniroot", &[pos(1.0), nm("low", 0.0)], &f).unwrap();
        assert!(!m.has("lower") && m.dots.len() == 1, "after ... only exact names match");
    }
}
