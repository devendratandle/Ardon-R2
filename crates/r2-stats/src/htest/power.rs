//! Power and sample size: `power.t.test`, `power.prop.test`,
//! `power.anova.test`. Each has one formula for the power; the quantity left
//! out is the root that gives the power asked for.

use super::input::{refuse, Input};
use super::report::{format_one, object};
use super::spread::f_upper_quantile;
use super::*;
use crate::dist::{phi_upper, qnorm_approx};
use crate::noncentral;
use r2_numerics::zeroin;
use r2_types::{na, EvalArg, R2Err, RVal};

/// R's default `tol`.
const TOL: f64 = 0.000_122_070_312_5;

/// The root of `f` between `lo` and `hi`; where they do not enclose it, `lo`
/// is moved towards `floor` and `hi` upwards.
fn root(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64, floor: f64, tol: f64) -> Result<f64, R2Err> {
    let (mut fl, mut fh) = (f(lo), f(hi));
    for _ in 0..200 {
        if fl * fh <= 0.0 { break; }
        // the end nearer to 0 is on the root's side
        if fl.abs() < fh.abs() { lo = (lo + floor) / 2.0; fl = f(lo); } else { hi *= 2.0; fh = f(hi); }
    }
    if fl.is_nan() || fh.is_nan() || fl * fh > 0.0 { return refuse("no value gives this power"); }
    let z = zeroin(|x| Ok::<f64, R2Err>(f(x)), lo, hi, fl, fh, tol, 1000)?;
    Ok(z.root)
}

/// The quantities of a power calculation, exactly one of them left out.
struct Known { names: Vec<&'static str>, values: Vec<f64>, missing: usize }

impl Known {
    /// `defaults` are for quantities that were not mentioned at all; one
    /// given as NULL is the one to find.
    fn read(q: &Input, a: &[EvalArg], names: &[&'static str], defaults: &[(&str, f64)]) -> Result<Known, R2Err> {
        let named_null = |n: &str| a.iter().any(|x| x.name.as_deref() == Some(n) && matches!(x.value, RVal::Null));
        let mut values = Vec::new();
        for n in names {
            let default = defaults.iter().find(|d| d.0 == *n).filter(|_| !named_null(n)).map(|d| d.1);
            values.push(q.number(n)?.or(default));
        }
        let gone: Vec<usize> = (0..names.len()).filter(|&i| values[i].is_none()).collect();
        let [missing] = gone[..] else {
            let quoted: Vec<String> = names.iter().map(|n| format!("'{n}'")).collect();
            let (last, rest) = quoted.split_last().expect("names");
            return refuse(format!("exactly one of {}, and {last} must be NULL", rest.join(", ")));
        };
        for n in ["sig.level", "power"] {
            let v = names.iter().position(|m| *m == n).and_then(|i| values[i]);
            if v.is_some_and(|v| !(0.0..=1.0).contains(&v)) { return refuse(format!("'{n}' must be numeric in [0, 1]")); }
        }
        Ok(Known { names: names.to_vec(), values: values.into_iter().map(|v| v.unwrap_or(na::NA_CELL)).collect(), missing })
    }
    fn at(&self, name: &str) -> usize { self.names.iter().position(|n| *n == name).expect("a known name") }
    fn get(&self, name: &str) -> f64 { self.values[self.at(name)] }

    /// Fill in the missing one: `power` of the values, and per quantity the
    /// range to search with its floor.
    fn solve(&mut self, power: impl Fn(&[f64]) -> f64, range: impl Fn(&str, &Known) -> (f64, f64, f64), tol: f64) -> Result<(), R2Err> {
        let at = self.missing;
        self.values[at] = if self.names[at] == "power" { power(&self.values) } else {
            let (lo, hi, floor) = range(self.names[at], self);
            let wanted = self.get("power");
            root(|x| { let mut v = self.values.clone(); v[at] = x; power(&v) - wanted }, lo, hi, floor, tol)?
        };
        Ok(())
    }

    fn finish(self, method: String, alternative: Option<&str>, note: Option<&str>) -> RVal {
        soutln!("\n     {method} \n");
        for (n, v) in self.names.iter().zip(&self.values) { soutln!("{n:>15} = {}", format_one(*v, 7)); }
        if let Some(a) = alternative { soutln!("{:>15} = {a}", "alternative"); }
        match note { Some(n) => soutln!("\nNOTE: {n}\n"), None => soutln!() }
        let mut parts: Vec<(&str, RVal)> = self.names.iter().zip(&self.values).map(|(n, v)| (*n, rnum(*v))).collect();
        if let Some(a) = alternative { parts.push(("alternative", rstr(a))); }
        if let Some(n) = note { parts.push(("note", rstr(n))); }
        parts.push(("method", rstr(&method)));
        object("power.htest", parts)
    }
}

/// The search range of a significance level.
const LEVELS: (f64, f64, f64) = (1e-10, 1.0 - 1e-10, 0.0);

/// `power.t.test(n, delta, sd = 1, sig.level = 0.05, power, type, alternative,
/// strict = FALSE)`.
pub fn bi_power_t_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("power.t.test", a, &["n", "delta", "sd", "sig.level", "power", "type", "alternative", "strict", "tol"])?;
    let kind = q.choice("type", &["two.sample", "one.sample", "paired"])?;
    let alternative = q.choice("alternative", &["two.sided", "one.sided"])?;
    let mut k = Known::read(&q, a, &["n", "delta", "sd", "sig.level", "power"], &[("sd", 1.0), ("sig.level", 0.05)])?;
    let sides = if alternative == "two.sided" { 2.0 } else { 1.0 };
    if sides == 2.0 { k.values[1] = k.values[1].abs(); }
    let samples = if kind == "two.sample" { 2.0 } else { 1.0 };
    let strict = q.flag("strict", false) && sides == 2.0;
    let power = |v: &[f64]| {
        let nu = (v[0] - 1.0).max(1e-7) * samples;
        let ncp = (v[0] / samples).sqrt() * v[1] / v[2];
        let c = -qt(v[3] / sides, nu);
        noncentral::t(c, nu, ncp).1 + if strict { noncentral::t(-c, nu, ncp).0 } else { 0.0 }
    };
    let range = |name: &str, k: &Known| match name {
        "n" => (2.0, 1e7, 1.0),
        "delta" => (k.get("sd") * 1e-7, k.get("sd") * 1e7, 0.0),
        "sd" => (k.get("delta") * 1e-7, k.get("delta") * 1e7, 0.0),
        _ => LEVELS,
    };
    k.solve(power, range, q.number("tol")?.unwrap_or(TOL))?;
    let (which, note) = match kind {
        "two.sample" => ("Two-sample", Some("n is number in *each* group")),
        "paired" => ("Paired", Some("n is number of *pairs*, sd is std.dev. of *differences* within pairs")),
        _ => ("One-sample", None),
    };
    Ok(k.finish(format!("{which} t test power calculation"), Some(alternative), note))
}

/// `power.prop.test(n, p1, p2, sig.level = 0.05, power, alternative,
/// strict = FALSE)`.
pub fn bi_power_prop_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("power.prop.test", a, &["n", "p1", "p2", "sig.level", "power", "alternative", "strict", "tol"])?;
    let alternative = q.choice("alternative", &["two.sided", "one.sided"])?;
    let mut k = Known::read(&q, a, &["n", "p1", "p2", "sig.level", "power"], &[("sig.level", 0.05)])?;
    let sides = if alternative == "two.sided" { 2.0 } else { 1.0 };
    let strict = q.flag("strict", false) && sides == 2.0;
    let power = |v: &[f64]| {
        let (p1, p2) = (v[1], v[2]);
        let c = -qnorm_approx(v[3] / sides) * ((p1 + p2) * (1.0 - (p1 + p2) / 2.0)).sqrt();
        let (d, s) = (v[0].sqrt() * (p1 - p2).abs(), (p1 * (1.0 - p1) + p2 * (1.0 - p2)).sqrt());
        phi_upper((c - d) / s) + if strict { phi_upper((c + d) / s) } else { 0.0 }
    };
    let range = |name: &str, k: &Known| match name {
        "n" => (1.0, 1e7, 0.0),
        "p1" => (0.0, k.get("p2"), 0.0),
        "p2" => (k.get("p1"), 1.0, k.get("p1")),
        _ => LEVELS,
    };
    k.solve(power, range, q.number("tol")?.unwrap_or(TOL))?;
    if k.names[k.missing] == "p2" && k.get("p2") > 1.0 { na::warn("No p2 in [p1, 1] can be found to achieve the desired power"); }
    Ok(k.finish("Two-sample comparison of proportions power calculation".into(), Some(alternative), Some("n is number in *each* group")))
}

/// `power.anova.test(groups, n, between.var, within.var, sig.level = 0.05,
/// power)`.
pub fn bi_power_anova_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let names = ["groups", "n", "between.var", "within.var", "sig.level", "power"];
    let q = Input::read("power.anova.test", a, &names)?;
    let mut k = Known::read(&q, a, &names, &[("sig.level", 0.05)])?;
    if k.get("groups") < 2.0 { return refuse("number of groups must be at least 2"); }
    if k.get("n") < 2.0 { return refuse("number of observations in each group must be at least 2"); }
    let power = |v: &[f64]| {
        let (d1, d2) = (v[0] - 1.0, (v[1] - 1.0) * v[0]);
        noncentral::f(f_upper_quantile(v[4], d1, d2), d1, d2, d1 * v[1] * v[2] / v[3]).1
    };
    let range = |name: &str, k: &Known| match name {
        "groups" => (2.0, 100.0, 2.0),
        "n" => (2.0, 1e5, 2.0),
        "within.var" => (k.get("between.var") * 1e-7, k.get("between.var") * 1e7, 0.0),
        "between.var" => (k.get("within.var") * 1e-7, k.get("within.var") * 1e7, 0.0),
        _ => LEVELS,
    };
    k.solve(power, range, TOL)?;
    Ok(k.finish("Balanced one-way analysis of variance power calculation".into(), None, Some("n is number in each group")))
}
