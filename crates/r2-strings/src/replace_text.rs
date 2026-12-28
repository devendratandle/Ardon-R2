//! `sub()` and `gsub()`: one replacement, two reaches (the first match, or
//! every match).

use std::sync::Arc;
use r2_types::{factor_labels, EvalArg, R2Err, RVal, Character};
use crate::{compile_pattern, fixed_arg, flag, gv, ignore_case_arg, type_err, val_to_str};

#[derive(Clone, Copy, PartialEq)]
enum Case { Same, Upper, Lower }

/// A piece of R's replacement text: `\1`..`\9` stand for a group, `\\` and
/// any other `\c` for the character itself. With `perl = TRUE`, `\U`, `\L`
/// and `\E` change the case of what follows.
enum Piece { Text(String), Group(usize), Case(Case) }

fn pieces(replacement: &str, perl: bool) -> Vec<Piece> {
    let (mut out, mut text) = (Vec::new(), String::new());
    let mut chars = replacement.chars();
    while let Some(c) = chars.next() {
        if c != '\\' { text.push(c); continue; }
        let special = match chars.next() {
            Some(d @ '1'..='9') => Piece::Group(d as usize - '0' as usize),
            Some('U') if perl => Piece::Case(Case::Upper),
            Some('L') if perl => Piece::Case(Case::Lower),
            Some('E') if perl => Piece::Case(Case::Same),
            Some(other) => { text.push(other); continue; }
            None => continue,
        };
        if !text.is_empty() { out.push(Piece::Text(std::mem::take(&mut text))); }
        out.push(special);
    }
    if !text.is_empty() { out.push(Piece::Text(text)); }
    out
}

#[cfg(feature = "regex")]
fn expand(pieces: &[Piece], found: &regex_lite::Captures) -> String {
    let (mut out, mut case) = (String::new(), Case::Same);
    for p in pieces {
        let s = match p {
            Piece::Text(t) => t.as_str(),
            Piece::Group(k) => found.get(*k).map_or("", |m| m.as_str()),
            Piece::Case(c) => { case = *c; continue; }
        };
        match case {
            Case::Same => out.push_str(s),
            Case::Upper => out.push_str(&s.to_uppercase()),
            Case::Lower => out.push_str(&s.to_lowercase()),
        }
    }
    out
}

/// The text of a pattern or a replacement; None when it is NA.
fn one_text(v: &RVal) -> Option<String> {
    match v {
        RVal::Character(c, _) => c.first().cloned().flatten().map(|s| s.to_string()),
        other => Some(val_to_str(other)),
    }
}

fn replaced(a: &[EvalArg], every: bool) -> Result<RVal, R2Err> {
    let x = gv(a, 2);
    // text keeps its names; numbers and factors are read as text
    let (cells, attrs) = match &x {
        RVal::Character(v, at) => (v.clone(), at.clone()),
        RVal::Null => (Vec::new().into(), Default::default()),
        other => match factor_labels(other) {
            Some((labels, _)) => (labels.into(), Default::default()),
            None => return Err(type_err("sub() and gsub() need a character vector")),
        },
    };
    let (Some(pattern), Some(replacement)) = (one_text(&gv(a, 0)), one_text(&gv(a, 1))) else {
        return Ok(RVal::Character(cells.iter().map(|_| None).collect(), attrs));
    };
    let re = compile_pattern(&pattern, fixed_arg(a), ignore_case_arg(a))?;
    let pieces = pieces(&replacement, flag(a, "perl"));
    let limit = if every { 0 } else { 1 };
    let change = |s: &str| match &re {
        #[cfg(feature = "regex")]
        Some(re) => re.replacen(s, limit, |found: &regex_lite::Captures| expand(&pieces, found)).into_owned(),
        #[cfg(not(feature = "regex"))]
        Some(_) => unreachable!("no pattern compiles without the regex feature"),
        None if every => s.replace(&pattern, &replacement),
        None => s.replacen(&pattern, &replacement, limit),
    };
    let out: Vec<Character> = cells.iter().map(|c| c.as_ref().map(|s| Arc::from(change(s).as_str()))).collect();
    Ok(RVal::Character(out.into(), attrs))
}

pub fn bi_sub(a: &[EvalArg]) -> Result<RVal, R2Err> { replaced(a, false) }

pub fn bi_gsub(a: &[EvalArg]) -> Result<RVal, R2Err> { replaced(a, true) }
