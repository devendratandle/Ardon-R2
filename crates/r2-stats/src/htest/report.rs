//! The result of a hypothesis test and its printed report, once for every
//! test: the fields of R's `htest` and the layout of its `print` method.

use super::*;
use r2_types::{na, Attrs, RVal, TypeInstance};
use std::collections::HashMap;

/// A confidence interval and its level.
pub(super) struct Interval { pub lo: f64, pub hi: f64, pub level: f64 }

/// A test's findings. An empty part is one the test does not have.
#[derive(Default)]
pub(super) struct HTest {
    pub statistic: Vec<(String, f64)>,
    pub parameter: Vec<(String, f64)>,
    pub p: f64,
    pub interval: Option<Interval>,
    pub estimate: Vec<(String, f64)>,
    pub null: Vec<(String, f64)>,
    pub alternative: Option<String>,
    pub method: String,
    pub data: String,
    /// What only this test returns.
    pub extra: Vec<(&'static str, RVal)>,
    /// R's own order for the fields, where the test departs from the usual
    /// one; fields it does not name follow. A `parameter` it names but the
    /// test lacks is NULL.
    pub order: &'static [&'static str],
}

pub(super) fn one(name: &str, v: f64) -> Vec<(String, f64)> { vec![(name.to_string(), v)] }

/// Values to `digits` significant digits in their common format, as R's
/// `format()` writes them.
pub(super) fn format_all(v: &[f64], digits: usize) -> Vec<String> {
    r2_types::format_reals(&na::from_cells(v), digits, 0)
}
pub(super) fn format_one(v: f64, digits: usize) -> String { format_all(&[v], digits).remove(0) }

/// R's `format.pval`: values under machine precision as "<2e-16", those
/// under 0.0001 (0.001 to one digit) and the others each in their own common
/// format.
pub(super) fn format_pvals(p: &[f64], digits: usize, missing: &str) -> Vec<String> {
    let mut out: Vec<String> = p.iter().map(|v| if v.is_nan() { missing.to_string() } else { String::new() }).collect();
    let shown = |v: &f64| !v.is_nan() && *v >= f64::EPSILON;
    let least = if digits > 1 { 1e-4 } else { 1e-3 };
    for small in [true, false] {
        let which: Vec<usize> = (0..p.len()).filter(|&i| shown(&p[i]) && (p[i] < least) == small).collect();
        for (i, s) in which.iter().zip(format_all(&which.iter().map(|&i| p[i]).collect::<Vec<_>>(), digits)) { out[*i] = s; }
    }
    if p.iter().any(|v| *v < f64::EPSILON) {
        let mut d = digits.saturating_sub(2).max(1);
        let widest = p.iter().zip(&out).filter(|(v, _)| shown(v)).map(|(_, s)| s.len()).max();
        let sep = match widest {
            Some(nc) => {
                if d > 1 && d + 6 > nc { d = nc.saturating_sub(7).max(1); }
                if d == 1 && nc <= 6 { "" } else { " " }
            }
            None => if d == 1 { "" } else { " " },
        };
        let eps = format!("<{sep}{}", format_one(f64::EPSILON, d));
        for (v, s) in p.iter().zip(out.iter_mut()) { if *v < f64::EPSILON { *s = eps.clone(); } }
    }
    out
}

/// Lines under 72 characters, broken at spaces (R's `strwrap`).
fn wrap(text: &str) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in text.split_whitespace() {
        let last = lines.len() - 1;
        if !lines[last].is_empty() && lines[last].chars().count() + 1 + word.chars().count() >= 72 { lines.push(String::new()); }
        let line = lines.last_mut().expect("at least one line");
        if !line.is_empty() { line.push(' '); }
        line.push_str(word);
    }
    lines
}

fn labelled(v: &[(String, f64)]) -> RVal {
    named(&v.iter().map(|x| x.1).collect::<Vec<_>>(), &v.iter().map(|x| x.0.as_str()).collect::<Vec<_>>())
}

/// Numbers under their names, as R prints a named vector.
fn print_labelled(v: &[(String, f64)]) { soutln!("{}", labelled(v)); }

impl HTest {
    fn print(&self) {
        soutln!();
        for line in self.method.split('\n').flat_map(wrap) { soutln!("\t{line}"); }
        soutln!();
        soutln!("data:  {}", self.data);
        let mut found = Vec::new();
        for part in [&self.statistic, &self.parameter] {
            let shown = format_all(&part.iter().map(|x| x.1).collect::<Vec<_>>(), 5);
            found.extend(part.iter().zip(shown).map(|((n, _), s)| format!("{n} = {s}")));
        }
        let p = format_pvals(&[self.p], 4, if na::is_na_cell(self.p) { "NA" } else { "NaN" }).remove(0);
        found.push(if p.starts_with('<') { format!("p-value {p}") } else { format!("p-value = {p}") });
        for line in wrap(&found.join(", ")) { soutln!("{line}"); }
        if let Some(alt) = &self.alternative {
            match &self.null[..] {
                [] => soutln!("alternative hypothesis: {alt}"),
                [(name, v)] => {
                    let words = [Tail::Two, Tail::Less, Tail::Greater].into_iter().find(|t| t.name() == alt).map_or(alt.clone(), |t| t.words().to_string());
                    soutln!("alternative hypothesis: true {name} is {words} {}", format_one(*v, 7));
                }
                several => { soutln!("alternative hypothesis: {alt}\nnull values:"); print_labelled(several); }
            }
        }
        if let Some(i) = &self.interval {
            soutln!("{} percent confidence interval:\n {}", format_one(100.0 * i.level, 3), format_all(&[i.lo, i.hi], 7).join(" "));
        }
        if !self.estimate.is_empty() { soutln!("sample estimates:"); print_labelled(&self.estimate); }
        soutln!();
    }

    /// Print the report (the engine keeps it on the result) and return the
    /// `htest` object.
    pub(super) fn finish(self) -> RVal {
        self.print();
        let mut parts: Vec<(&str, RVal)> = Vec::new();
        for (name, part) in [("statistic", &self.statistic), ("parameter", &self.parameter)] {
            if !part.is_empty() { parts.push((name, labelled(part))); }
        }
        parts.push(("p.value", RVal::Numeric(vec![na::from_cell(self.p)].into(), Attrs::default())));
        if let Some(i) = &self.interval {
            let mut at = Attrs::default();
            at.custom.insert(Arc::from("conf.level"), rnum(i.level));
            parts.push(("conf.int", RVal::Numeric(na::from_cells(&[i.lo, i.hi]).into(), at)));
        }
        for (name, part) in [("estimate", &self.estimate), ("null.value", &self.null)] {
            if !part.is_empty() { parts.push((name, labelled(part))); }
        }
        if let Some(alt) = &self.alternative { parts.push(("alternative", rstr(alt))); }
        parts.push(("method", rstr(&self.method)));
        parts.push(("data.name", rstr(&self.data)));
        parts.extend(self.extra);
        if self.order.contains(&"parameter") && !parts.iter().any(|p| p.0 == "parameter") { parts.push(("parameter", RVal::Null)); }
        if !self.order.is_empty() { parts.sort_by_key(|p| self.order.iter().position(|n| *n == p.0).unwrap_or(self.order.len())); }
        object("htest", parts)
    }
}

/// An object of `class` whose fields keep the order given.
pub(super) fn object(class: &str, parts: Vec<(&str, RVal)>) -> RVal {
    let order = RVal::Character(parts.iter().map(|(n, _)| Some(Arc::from(*n))).collect(), Attrs::default());
    let mut fields: HashMap<Arc<str>, RVal> = parts.into_iter().map(|(n, v)| (Arc::from(n), v)).collect();
    fields.insert(Arc::from(".order"), order);
    RVal::TypeInstance(TypeInstance { type_name: Arc::from(class), fields })
}
