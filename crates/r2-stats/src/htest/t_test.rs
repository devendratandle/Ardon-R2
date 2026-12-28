//! `t.test`: one sample, two samples (Welch's or with a pooled variance) and
//! pairs. Beyond R, `id =` or `Error(subject)` in the formula pairs the rows
//! by subject, and a paired result carries the correlation of the pairs as
//! `$cor`.

use super::input::{refuse, Input};
use super::options::{t_result, TOptions, TResult};
use super::report::{one, HTest, Interval};
use super::*;
use crate::moments::{centred1_dense, centred2_dense};
use r2_types::{na, EvalArg, Factor, R2Err, RVal, Real};

/// The parts of a formula the engine evaluated: `y`, the groups, and the
/// subjects of an `Error()` term.
fn formula_parts(v: &RVal) -> Option<(RVal, RVal, Option<RVal>)> {
    let RVal::List(items, _) = v else { return None };
    // a column may come as a list of one, under its name
    let part = |name: &str| items.iter().find(|(n, _)| n.as_deref() == Some(name)).map(|(_, v)| match v {
        RVal::List(one, _) if !one.is_empty() => one[0].1.clone(),
        v => v.clone(),
    });
    let is_formula = items.iter().any(|(n, v)| n.as_deref() == Some("~class")
        && matches!(v, RVal::Character(c, _) if c.first().cloned().flatten().as_deref() == Some("formula")));
    if !is_formula { return None; }
    Some((part("~lhs")?, part("~rhs")?, part("~error")))
}

/// A test before the data are named.
fn found(estimate: f64, se: f64, df: f64, size: f64, o: &TOptions) -> Result<HTest, R2Err> {
    let TResult { t, p, lo, hi } = t_result(estimate, se, df, size, o)?;
    Ok(HTest {
        statistic: one("t", t), parameter: one("df", df), p, interval: Some(Interval { lo, hi, level: o.conf }),
        alternative: Some(o.tail.name().into()), order: &ORDER,
        extra: vec![("stderr", rnum(se)), ("conf.level", rnum(o.conf))], ..Default::default()
    })
}
const ORDER: [&str; 10] = ["statistic", "parameter", "p.value", "conf.int", "estimate", "null.value", "stderr", "alternative", "method", "data.name"];

fn one_sample(x: &[f64], o: &TOptions) -> Result<HTest, R2Err> {
    let (n, mean, ss) = centred1_dense(x);
    if n < 2 { return refuse("not enough 'x' observations"); }
    let n = n as f64;
    let t = found(mean, (ss / (n - 1.0) / n).sqrt(), n - 1.0, mean.abs(), o)?;
    Ok(HTest { estimate: one("mean of x", mean), null: one("mean", o.mu), method: "One Sample t-test".into(), ..t })
}

/// Two samples; `mu` is the difference under test, which moves the statistic
/// and not the interval.
fn two_samples(x: &[f64], y: &[f64], levels: Option<&[String; 2]>, equal: bool, o: &TOptions) -> Result<HTest, R2Err> {
    let ((nx, mx, sx), (ny, my, sy)) = (centred1_dense(x), centred1_dense(y));
    if nx < 1 || (!equal && nx < 2) { return refuse("not enough 'x' observations"); }
    if ny < 1 || (!equal && ny < 2) { return refuse("not enough 'y' observations"); }
    if equal && nx + ny < 3 { return refuse("not enough observations"); }
    let (nx, ny) = (nx as f64, ny as f64);
    let (se, df) = if equal {
        let df = nx + ny - 2.0;
        (((sx + sy) / df * (1.0 / nx + 1.0 / ny)).sqrt(), df)
    } else {
        let (u, v) = (sx / (nx - 1.0) / nx, sy / (ny - 1.0) / ny);
        ((u + v).sqrt(), (u + v).powi(2) / (u * u / (nx - 1.0) + v * v / (ny - 1.0)))
    };
    let mut t = found(mx - my, se, df, mx.abs().max(my.abs()), o)?;
    let null = match levels {
        None => {
            t.estimate = vec![("mean of x".into(), mx), ("mean of y".into(), my)];
            "difference in means".to_string()
        }
        Some([a, b]) => {
            t.estimate = vec![(format!("mean in group {a}"), mx), (format!("mean in group {b}"), my)];
            t.extra.extend([("group1", rstr(a)), ("group2", rstr(b))]);
            format!("difference in means between group {a} and group {b}")
        }
    };
    Ok(HTest { null: one(&null, o.mu), method: if equal { " Two Sample t-test" } else { "Welch Two Sample t-test" }.into(), ..t })
}

fn paired(x: &[f64], y: &[f64], levels: Option<&[String; 2]>, o: &TOptions) -> Result<HTest, R2Err> {
    if x.len() != y.len() { return refuse(format!("t.test(paired = TRUE): the two samples have different lengths ({} and {})", x.len(), y.len())); }
    if x.len() < 2 { return refuse("not enough 'x' observations"); }
    let mut t = one_sample(&x.iter().zip(y).map(|(x, y)| x - y).collect::<Vec<_>>(), o)?;
    t.extra.push(("cor", rnum(centred2_dense(x, y).cor())));
    if let Some([a, b]) = levels { t.extra.extend([("group1", rstr(a)), ("group2", rstr(b))]); }
    Ok(HTest { estimate: one("mean difference", t.estimate[0].1), null: one("mean difference", o.mu), method: "Paired t-test".into(), ..t })
}

/// A pair for each subject from its value in each group; `side` says which
/// group a row is in. With no groups the first row of a subject is the first
/// of the pair. A subject lacking a side is left out.
fn by_subject(y: &[f64], side: Option<&[Option<u32>]>, id: &Factor) -> Result<(Vec<f64>, Vec<f64>), R2Err> {
    let mut pairs = vec![[None; 2]; id.levels.len()];
    for (i, (v, who)) in y.iter().zip(&id.codes).enumerate() {
        let Some(who) = who.map(|w| w as usize) else { continue };
        let at = match side {
            Some(s) => match s[i] { Some(s) => s as usize, None => continue },
            None => usize::from(pairs[who][0].is_some()),
        };
        if pairs[who][at].replace(*v).is_some() {
            return refuse(format!("t.test: subject '{}' has more than one value for a side of its pair", id.levels[who]));
        }
    }
    let used = pairs.iter().filter(|p| **p != [None; 2]).count();
    let (x, z): (Vec<f64>, Vec<f64>) = pairs.iter().filter_map(|p| p[0].zip(p[1])).unzip();
    if x.len() < used { na::warn(&format!("{} subject(s) without both values were left out", used - x.len())); }
    if x.len() < 2 { return refuse("t.test: at least 2 subjects with both values are needed"); }
    Ok((x, z))
}

/// `t.test(x, y, alternative, mu = 0, paired = FALSE, var.equal = FALSE,
/// conf.level = 0.95, id)` or `t.test(y ~ g, data)`.
pub fn bi_t_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("t.test", a, &["x", "y", "alternative", "mu", "paired", "var.equal", "conf.level", "...", "id"])?;
    let mu = q.number("mu")?.unwrap_or(0.0);
    if mu.is_nan() { return refuse("'mu' must be a single number"); }
    let o = TOptions { mu, conf: q.conf()?, tail: q.tail()? };
    let (pairs, equal) = (q.flag("paired", false), q.flag("var.equal", false));
    let Some(x) = q.value("x") else { return refuse("argument \"x\" is missing, with no default") };
    if let Some((y, g, error)) = formula_parts(x) {
        let t = from_formula(&y.as_reals()?, &g, q.value("id").cloned().or(error), pairs, equal, &o)?;
        return Ok(HTest { data: q.data_name(|| q.text("x").replace(" ~ ", " by ")), ..t }.finish());
    }
    let (t, data) = match q.value("y") {
        // a pair goes when either half is missing
        Some(y) if pairs => {
            let (x, y) = (x.as_reals()?, y.as_reals()?);
            if x.len() != y.len() { return refuse(format!("t.test(paired = TRUE): x and y have different lengths ({} and {})", x.len(), y.len())); }
            let (x, y) = na::complete_pairs(&x, &y);
            (paired(&x, &y, None, &o)?, q.pair_name("x", "y"))
        }
        Some(y) => (two_samples(&na::present_in(x)?, &na::present_in(y)?, None, equal, &o)?, q.pair_name("x", "y")),
        None if pairs => return refuse("'y' is missing for paired test"),
        None => (one_sample(&na::present_in(x)?, &o)?, q.text("x")),
    };
    Ok(HTest { data, ..t }.finish())
}

/// The test of `y ~ g`. A row whose response is missing goes from every
/// column, so the rows stay together.
fn from_formula(y: &[Real], g: &RVal, id: Option<RVal>, pairs: bool, equal: bool, o: &TOptions) -> Result<HTest, R2Err> {
    let keep: Vec<usize> = (0..y.len()).filter(|&i| !na::is_missing(y[i])).collect();
    let values: Vec<f64> = keep.iter().map(|&i| na::to_cell(y[i])).collect();
    let column = |v: &RVal, what: &str| -> Result<Factor, R2Err> {
        let Some(f) = Factor::from_values(v) else { return refuse(format!("t.test: the {what} must be a factor, text or numbers")) };
        if f.codes.len() != y.len() { return refuse(format!("t.test: the {what} must have one value for each row ({} and {})", f.codes.len(), y.len())); }
        Ok(Factor { codes: keep.iter().map(|&i| f.codes[i]).collect(), levels: f.levels, ordered: false }.drop_unused())
    };
    let id = id.map(|v| column(&v, "subject")).transpose()?;
    if matches!(g, RVal::Null) || matches!(g, RVal::Numeric(v, _) if v.len() == 1 && y.len() > 1) {
        // y ~ 1, or y ~ Error(subject)
        return match id {
            None if !pairs => one_sample(&values, o),
            Some(id) if pairs => { let (x, z) = by_subject(&values, None, &id)?; paired(&x, &z, None, o) }
            Some(_) => refuse("t.test(y ~ Error(subject)) needs paired = TRUE"),
            None => refuse("'y' is missing for paired test"),
        };
    }
    let g = column(g, "groups")?;
    if g.levels.len() != 2 { return refuse(format!("grouping factor must have exactly 2 levels, not {}", g.levels.len())); }
    let levels = [g.levels[0].to_string(), g.levels[1].to_string()];
    if let (true, Some(id)) = (pairs, &id) {
        let (x, z) = by_subject(&values, Some(&g.codes), id)?;
        return paired(&x, &z, Some(&levels), o);
    }
    let of = |k: u32| values.iter().zip(&g.codes).filter(|(_, c)| **c == Some(k)).map(|(v, _)| *v).collect::<Vec<f64>>();
    let (x, z) = (of(0), of(1));
    if pairs { paired(&x, &z, Some(&levels), o) } else { two_samples(&x, &z, Some(&levels), equal, o) }
}
