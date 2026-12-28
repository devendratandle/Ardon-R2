//! What a hypothesis test reads: its options, and its data as one sample,
//! two samples or k groups, given as vectors, as a list of samples or by a
//! formula. Each reader also says what the data are called, as R's reports do.

use super::options::Tail;
use super::*;
use r2_types::args::{match_args, Matched};
use r2_types::{na, EvalArg, Factor, R2Err, RVal, Real};

/// The engine's names for the parts of `y ~ g | b`: the grouping column, the
/// blocks, and what the data are called.
const GROUP: &str = ".group";
const BLOCK: &str = ".block";
const DATA_NAME: &str = ".data.name";

pub struct Input { m: Matched }

pub fn refuse<T>(msg: impl Into<String>) -> Result<T, R2Err> { Err(runtime_err(msg.into())) }

impl Input {
    pub fn read(fname: &str, a: &[EvalArg], formals: &[&'static str]) -> Result<Input, R2Err> {
        Ok(Input { m: match_args(fname, a, formals)? })
    }
    /// The argument, unless it is absent or NULL.
    pub fn value(&self, name: &str) -> Option<&RVal> { self.m.get(name).filter(|v| !matches!(v, RVal::Null)) }
    pub fn text(&self, name: &str) -> String { self.m.text(name) }
    pub fn dots(&self) -> &[EvalArg] { &self.m.dots }

    pub fn flag(&self, name: &str, default: bool) -> bool { self.flag_if(name).unwrap_or(default) }
    pub fn flag_if(&self, name: &str) -> Option<bool> {
        self.value(name).and_then(|v| v.as_logicals().ok()).and_then(|v| v.first().copied().flatten())
    }
    /// One number, or `None` when the argument was not given.
    pub fn number(&self, name: &str) -> Result<Option<f64>, R2Err> {
        let Some(v) = self.value(name) else { return Ok(None) };
        let v = v.as_reals()?;
        match v[..] { [x] => Ok(Some(na::to_cell(x))), _ => refuse(format!("'{name}' must be a single number")) }
    }
    pub fn reals(&self, name: &str) -> Result<Vec<Real>, R2Err> {
        match self.value(name) {
            Some(v) => v.as_reals(),
            None => refuse(format!("argument \"{name}\" is missing, with no default")),
        }
    }
    /// `conf.level =`, a number between 0 and 1.
    pub fn conf(&self) -> Result<f64, R2Err> {
        let c = self.number("conf.level")?.unwrap_or(0.95);
        if c > 0.0 && c < 1.0 { Ok(c) } else { refuse("'conf.level' must be a single number between 0 and 1") }
    }
    /// The call as R's `match.call` writes it: the arguments given, each by
    /// its full name.
    pub fn call(&self, fname: &str, formals: &[&'static str]) -> String {
        let given: Vec<String> = formals.iter().filter(|f| self.m.has(f)).map(|f| format!("{f} = {}", self.text(f))).collect();
        format!("{fname}({})", given.join(", "))
    }
    /// One of the words an argument may take, which may be shortened; the
    /// first when it was not given (R's `match.arg`).
    pub fn choice(&self, name: &str, words: &[&'static str]) -> Result<&'static str, R2Err> {
        let Some(v) = self.value(name) else { return Ok(words[0]) };
        let given = match v { RVal::Character(s, _) => s.first().cloned().flatten(), _ => None };
        let Some(given) = given else { return refuse(format!("'{name}' must be a character string")) };
        words.iter().find(|w| **w == given.as_ref())
            .or_else(|| words.iter().find(|w| !given.is_empty() && w.starts_with(given.as_ref())))
            .copied()
            .ok_or_else(|| runtime_err(format!("'arg' should be one of {}",
                words.iter().map(|w| format!("‘{w}’")).collect::<Vec<_>>().join(", "))))
    }
    pub fn tail(&self) -> Result<Tail, R2Err> {
        Ok(match self.choice("alternative", &["two.sided", "less", "greater"])? {
            "less" => Tail::Less, "greater" => Tail::Greater, _ => Tail::Two,
        })
    }
    /// An option R has and R2 does not yet: refused, not ignored.
    pub fn not_yet(&self, fname: &str, name: &str) -> Result<(), R2Err> {
        if self.flag(name, false) { refuse(format!("{fname}: {name} = TRUE is not available yet")) } else { Ok(()) }
    }

    /// What the data are called: by the formula, or as `written` says.
    pub fn data_name(&self, written: impl FnOnce() -> String) -> String {
        match self.m.hidden(DATA_NAME) {
            Some(RVal::Character(s, _)) => s.first().cloned().flatten().map(|s| s.to_string()).unwrap_or_default(),
            _ => written(),
        }
    }
    /// "x and y", as the call wrote them.
    pub fn pair_name(&self, a: &str, b: &str) -> String {
        self.data_name(|| format!("{} and {}", self.text(a), self.text(b)))
    }

    /// The levels of the formula's grouping column, when it has one.
    pub fn formula_levels(&self) -> Option<Vec<String>> {
        let f = Factor::from_values(self.m.hidden(GROUP)?)?.drop_unused();
        Some(f.levels.iter().map(|l| l.to_string()).collect())
    }
    pub fn formula_block(&self) -> Option<&RVal> { self.m.hidden(BLOCK) }
    pub fn formula_group(&self) -> Option<&RVal> { self.m.hidden(GROUP) }

    /// Two samples, missing values left out: `x` and `y`, or `x` split by a
    /// formula's two groups.
    pub fn two_samples(&self) -> Result<(Vec<f64>, Vec<f64>), R2Err> {
        if let Some(g) = self.m.hidden(GROUP) {
            let mut s = split(&self.reals("x")?, g)?;
            if s.len() != 2 { return refuse("grouping factor must have exactly 2 levels"); }
            let y = s.pop().unwrap_or_default();
            return Ok((s.pop().unwrap_or_default(), y));
        }
        Ok((na::present(&self.reals("x")?), na::present(&self.reals("y")?)))
    }

    /// k samples, missing values left out: a list of them, `x` split by `g`,
    /// or by a formula's groups; and what the data are called.
    pub fn groups(&self) -> Result<(Vec<Vec<f64>>, String), R2Err> { let (_, s, data) = self.labelled_groups()?; Ok((s, data)) }

    /// [`Input::groups`] with the samples' names first.
    #[allow(clippy::type_complexity)]
    pub fn labelled_groups(&self) -> Result<(Vec<String>, Vec<Vec<f64>>, String), R2Err> {
        let columns: Vec<(String, RVal)> = match self.value("x") {
            Some(RVal::List(items, _)) => items.iter().enumerate().map(|(i, (n, v))| (n.as_deref().map_or((i + 1).to_string(), str::to_string), v.clone())).collect(),
            Some(RVal::DataFrame(df)) => df.columns.iter().map(|(n, v)| (n.to_string(), v.clone())).collect(),
            _ => {
                let x = self.reals("x")?;
                let Some(g) = self.m.hidden(GROUP).or_else(|| self.value("g")) else {
                    return refuse("argument \"g\" is missing, with no default");
                };
                let (labels, s): (Vec<_>, Vec<_>) = split_labelled(&x, g)?.into_iter().unzip();
                if s.len() < 2 { return refuse("all observations are in the same group"); }
                return Ok((labels, s, self.pair_name("x", "g")));
            }
        };
        if columns.len() < 2 { return refuse("'x' must be a list with at least 2 elements"); }
        if self.value("g").is_some() { na::warn("'x' is a list, so ignoring argument 'g'"); }
        let s = columns.iter().map(|c| na::present_in(&c.1)).collect::<Result<Vec<_>, _>>()?;
        if s.iter().any(Vec::is_empty) { return refuse("all groups must contain data"); }
        Ok((columns.into_iter().map(|c| c.0).collect(), s, self.text("x")))
    }
}

/// The values of `x` by the levels of `g` in use, rows with either missing
/// left out.
pub fn split(x: &[Real], g: &RVal) -> Result<Vec<Vec<f64>>, R2Err> { Ok(split_labelled(x, g)?.into_iter().map(|s| s.1).collect()) }

/// [`split`], each sample with its level.
pub fn split_labelled(x: &[Real], g: &RVal) -> Result<Vec<(String, Vec<f64>)>, R2Err> {
    let Some(f) = Factor::from_values(g) else { return refuse("the grouping term must be a factor, text or numbers") };
    if f.codes.len() != x.len() { return refuse("'x' and 'g' must have the same length"); }
    let mut s: Vec<(String, Vec<f64>)> = f.levels.iter().map(|l| (l.to_string(), Vec::new())).collect();
    for (v, c) in x.iter().zip(&f.codes) {
        if let (false, Some(c)) = (na::is_missing(*v), c) { s[*c as usize].1.push(na::to_cell(*v)); }
    }
    s.retain(|v| !v.1.is_empty());
    Ok(s)
}
