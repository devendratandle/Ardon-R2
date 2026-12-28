//! `apriori`: item sets that are bought together often, and the rules they
//! make. A set is counted by laying the items' rows, one bit each, over
//! one another.

use crate::features::{Column, NO_LEVEL};
use crate::model::{integers, numbers, words};
use r2_stats::htest::input::{refuse, Input};
use r2_types::{DataFrame, EvalArg, R2Err, RVal};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Items by name, and which of the `n` baskets hold each.
struct Baskets { items: Vec<Arc<str>>, held: Vec<Vec<u64>>, n: usize }

impl Baskets {
    fn new(n: usize) -> Self { Baskets { items: Vec::new(), held: Vec::new(), n } }
    fn item(&mut self, name: Arc<str>) -> usize { self.items.push(name); self.held.push(vec![0; self.n.div_ceil(64)]); self.items.len() - 1 }
    fn put(&mut self, item: usize, basket: usize) { self.held[item][basket / 64] |= 1 << (basket % 64); }

    /// A list of baskets, a matrix or data frame of yes and no (a column for
    /// each item), or a data frame of categories (an item for each level).
    fn read(v: &RVal) -> Result<Baskets, R2Err> {
        match v {
            RVal::List(baskets, _) => {
                let mut b = Baskets::new(baskets.len());
                let mut found: BTreeMap<Arc<str>, Vec<usize>> = BTreeMap::new();
                for (i, (_, basket)) in baskets.iter().enumerate() {
                    let Some(f) = r2_types::Factor::from_values(basket) else { return refuse("apriori: each basket must be a vector of items") };
                    for c in f.codes.iter().flatten() { found.entry(f.levels[*c as usize].clone()).or_default().push(i); }
                }
                for (name, rows) in found { let it = b.item(name); for r in rows { b.put(it, r); } }
                Ok(b)
            }
            RVal::Matrix(m) => {
                let mut b = Baskets::new(m.nrow);
                for j in 0..m.ncol {
                    let it = b.item(m.col_names.as_ref().map_or_else(|| Arc::from((j + 1).to_string()), |c| c[j].clone()));
                    for i in 0..m.nrow { let x = m.get(i, j); if x != 0.0 && !x.is_nan() { b.put(it, i); } }
                }
                Ok(b)
            }
            RVal::DataFrame(df) => {
                let mut b = Baskets::new(df.nrow());
                for (name, v) in &df.columns {
                    if let RVal::Logical(x, _) = v {
                        let it = b.item(name.clone());
                        for (i, x) in x.iter().enumerate() { if *x == Some(true) { b.put(it, i); } }
                        continue;
                    }
                    let Column::Levels { codes, labels, .. } = Column::of(v)? else { return refuse(format!("apriori: column '{name}' is numeric; cut() it into categories first")) };
                    let first = b.items.len();
                    for l in &labels { b.item(Arc::from(format!("{name}={l}"))); }
                    for (i, c) in codes.iter().enumerate() { if *c != NO_LEVEL { b.put(first + *c as usize, i); } }
                }
                Ok(b)
            }
            _ => refuse("apriori: needs a list of baskets, a data frame of categories, or a yes/no matrix"),
        }
    }
}

/// Every set of at most `longest` items in at least `least` baskets, with
/// its count: sets that share all but their last item are joined.
fn frequent(b: &Baskets, least: usize, longest: usize) -> Vec<(Vec<u32>, usize)> {
    let count = |h: &[u64]| h.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    let mut level: Vec<(Vec<u32>, Vec<u64>, usize)> = b.held.iter().enumerate().map(|(i, h)| (vec![i as u32], h.clone(), count(h))).filter(|s| s.2 >= least).collect();
    let mut out = Vec::new();
    for size in 1.. {
        out.extend(level.iter().map(|s| (s.0.clone(), s.2)));
        if size >= longest || level.is_empty() { break; }
        let joined = r2_kernel::par_for_shaped(r2_oracle::Op::PerPointDistance, r2_oracle::Shape::nmk(level.len(), 16, b.n / 64 + 1), level.len(), |i| {
            let (set, held, _) = &level[i];
            level[i + 1..].iter().take_while(|o| o.0[..size - 1] == set[..size - 1]).filter_map(|o| {
                let both: Vec<u64> = held.iter().zip(&o.1).map(|(a, b)| a & b).collect();
                let n = count(&both);
                (n >= least).then(|| { let mut s = set.clone(); s.push(o.0[size - 1]); (s, both, n) })
            }).collect::<Vec<_>>()
        });
        level = joined.into_iter().flatten().collect();
    }
    out
}

/// `apriori(data, parameter = list(support = 0.1, confidence = 0.8, minlen
/// = 1, maxlen = 10, target = "rules"), appearance)`: the rules as a data
/// frame, one item on the right of each.
pub fn bi_apriori(a: &[EvalArg]) -> Result<RVal, R2Err> {
    const OPTIONS: [&str; 5] = ["support", "confidence", "minlen", "maxlen", "target"];
    let q = Input::read("apriori", a, &["data", "parameter", "appearance", "control", "support", "confidence", "minlen", "maxlen", "target"])?;
    let given: Vec<EvalArg> = match q.value("parameter") { Some(RVal::List(o, _)) => o.iter().map(|(n, v)| EvalArg { name: n.clone(), value: v.clone() }).collect(), _ => Vec::new() };
    let inner = Input::read("apriori", &given, &OPTIONS)?;
    let number = |k: &str, or: f64| -> Result<f64, R2Err> { Ok(q.number(k)?.or(inner.number(k)?).unwrap_or(or)) };
    let (support, confidence) = (number("support", 0.1)?, number("confidence", 0.8)?);
    let (shortest, longest) = (number("minlen", 1.0)?.max(1.0) as usize, number("maxlen", 10.0)? as usize);
    if !(0.0..=1.0).contains(&support) || !(0.0..=1.0).contains(&confidence) { return refuse("apriori: support and confidence must be between 0 and 1"); }
    if longest < shortest { return refuse("apriori: 'maxlen' must be at least 'minlen'"); }
    let target = if q.value("target").is_some() { &q } else { &inner }.choice("target", &["rules", "frequent itemsets", "itemsets"])?;
    let Some(data) = q.value("data") else { return refuse("argument \"data\" is missing, with no default") };
    let b = Baskets::read(data)?;
    let n = b.n as f64;
    // a set in no basket is never frequent
    let least = ((support * n * (1.0 - 1e-12)).ceil() as usize).max(1);
    let sets = frequent(&b, least, longest);
    let said = |s: &[u32]| Arc::<str>::from(format!("{{{}}}", s.iter().map(|i| b.items[*i as usize].as_ref()).collect::<Vec<_>>().join(",")));
    let frame = |columns: Vec<(&str, RVal)>| Ok(RVal::DataFrame(DataFrame { columns: columns.into_iter().map(|(k, v)| (Arc::from(k), v)).collect(), row_names: None }));
    if target != "rules" {
        let sets: Vec<&(Vec<u32>, usize)> = sets.iter().filter(|s| s.0.len() >= shortest).collect();
        return frame(vec![("items", words(&sets.iter().map(|s| said(&s.0)).collect::<Vec<_>>())), ("support", numbers(&sets.iter().map(|s| s.1 as f64 / n).collect::<Vec<_>>())), ("count", integers(sets.iter().map(|s| s.1)))]);
    }
    let sides = Sides::read(q.value("appearance"), &b.items)?;
    let counts: HashMap<&[u32], usize> = sets.iter().map(|s| (&s.0[..], s.1)).collect();
    let (mut lhs, mut rhs, mut figures): (Vec<Arc<str>>, Vec<Arc<str>>, Vec<[f64; 5]>) = Default::default();
    for (set, count) in sets.iter().filter(|s| s.0.len() >= shortest) {
        for (at, item) in set.iter().enumerate() {
            let left: Vec<u32> = set.iter().filter(|i| *i != item).copied().collect();
            if !sides.right[*item as usize] || left.iter().any(|i| !sides.left[*i as usize]) { continue; }
            let of = if left.is_empty() { b.n } else { counts[&left[..]] } as f64;
            let sure = *count as f64 / of;
            if sure < confidence * (1.0 - 1e-12) { continue; }
            lhs.push(said(&left));
            rhs.push(said(&set[at..=at]));
            figures.push([*count as f64 / n, sure, of / n, sure / (counts[&set[at..=at]] as f64 / n), *count as f64]);
        }
    }
    let column = |k: usize| numbers(&figures.iter().map(|f| f[k]).collect::<Vec<_>>());
    frame(vec![("lhs", words(&lhs)), ("rhs", words(&rhs)), ("support", column(0)), ("confidence", column(1)), ("coverage", column(2)), ("lift", column(3)), ("count", integers(figures.iter().map(|f| f[4] as usize)))])
}

/// `inspect(rules)`: the rules, to be shown.
pub fn bi_inspect(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("inspect", a, &["x", "..."])?;
    match q.value("x") { Some(v) => Ok(v.clone()), None => refuse("argument \"x\" is missing, with no default") }
}

/// Which items may stand on each side of a rule.
struct Sides { left: Vec<bool>, right: Vec<bool> }

impl Sides {
    /// `appearance = list(lhs =, rhs =, both =, none =, default =)`.
    fn read(v: Option<&RVal>, items: &[Arc<str>]) -> Result<Sides, R2Err> {
        let given: &[(Option<Arc<str>>, RVal)] = match v { Some(RVal::List(g, _)) => g, None => &[], _ => return refuse("apriori: 'appearance' must be a list") };
        let list = |v: &RVal| -> Vec<Arc<str>> { match v { RVal::Character(s, _) => s.iter().flatten().cloned().collect(), _ => Vec::new() } };
        let on = |side: &str| -> Result<(bool, bool), R2Err> { Ok(match side { "lhs" => (true, false), "rhs" => (false, true), "both" => (true, true), "none" => (false, false), s => return refuse(format!("apriori: unknown appearance '{s}'")) }) };
        // items named for one side only leave the other to the rest
        let named = |k: &str| given.iter().any(|(n, _)| n.as_deref() == Some(k));
        let rest = match given.iter().find(|(n, _)| n.as_deref() == Some("default")) {
            Some((_, v)) => on(list(v).first().map_or("both", |s| s))?,
            None if named("rhs") && !named("lhs") => (true, false),
            None if named("lhs") && !named("rhs") => (false, true),
            None => (true, true),
        };
        let mut s = Sides { left: vec![rest.0; items.len()], right: vec![rest.1; items.len()] };
        for (n, v) in given.iter().filter(|(n, _)| n.as_deref() != Some("default")) {
            let (l, r) = on(n.as_deref().unwrap_or(""))?;
            for want in list(v) {
                let Some(i) = items.iter().position(|i| *i == want) else { return refuse(format!("apriori: no item is called '{want}'")) };
                (s.left[i], s.right[i]) = (l, r);
            }
        }
        Ok(s)
    }
}
