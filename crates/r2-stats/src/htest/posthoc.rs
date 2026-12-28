//! Comparisons of pairs of means after an analysis of variance, and the
//! tests of pairs that go with other designs: unequal variances
//! (Games-Howell), ranks (Dunn) and a control group (Dunnett).
//!
//! They are one test. Every pair has the t statistic of a t test, its
//! difference over its standard error (`samples.rs`); the procedures differ
//! only in what that t is judged by, which is [`Judge`].

use super::adjust::{adjust, METHODS};
use super::input::{refuse, Input};
use super::options::Tail;
use super::report::{format_all, format_one, format_pvals, object};
use super::samples::{pooled, pooled_ranks, rank_variance, se_contrast, se_shared, welch, Sample};
use super::*;
use crate::dist::phi_upper;
use crate::term_means::{fitted_means, FittedMeans, TermMeans};
use crate::tukey::{largest_contrast, range_quantile, studentized_range, upper_quantile};
use r2_types::{EvalArg, Matrix, R2Err, RVal};

const SQRT_2: f64 = std::f64::consts::SQRT_2;

/// One comparison: the difference, its interval and its p-value.
#[derive(Clone, Copy)]
pub(super) struct Pair { pub diff: f64, pub lo: f64, pub hi: f64, pub p: f64 }

/// What the t statistic of a pair is judged by.
pub(super) enum Judge {
    /// Student's t: each pair on its own (Fisher's LSD).
    Alone,
    /// Student's t, for so many pairs at once.
    Bonferroni(f64),
    /// The largest of all contrasts among k means.
    Scheffe(f64),
    /// The largest of the pairs of k means, whose range is sqrt(2) |t|.
    Range(f64),
    /// The largest of the contrasts with one control.
    Control { lambda: Vec<f64>, tail: Tail },
}

impl Judge {
    fn p(&self, t: f64, df: f64) -> f64 {
        match self {
            Judge::Alone => 2.0 * t_cdf(-t.abs(), df),
            Judge::Bonferroni(pairs) => (pairs * Judge::Alone.p(t, df)).min(1.0),
            Judge::Scheffe(k) => f_sf(t * t / (k - 1.0), k - 1.0, df),
            Judge::Range(k) => studentized_range(t.abs() * SQRT_2, *k, df, 1.0).1,
            Judge::Control { lambda, tail } => largest_contrast(match tail { Tail::Two => t.abs(), Tail::Less => -t, Tail::Greater => t }, lambda, df, *tail == Tail::Two).1,
        }
    }
    /// The t whose p-value is `alpha`: the half width of an interval in
    /// standard errors.
    pub(super) fn critical(&self, alpha: f64, df: f64) -> f64 {
        match self {
            Judge::Alone => -qt(alpha / 2.0, df),
            Judge::Bonferroni(pairs) => Judge::Alone.critical(alpha / pairs, df),
            Judge::Scheffe(k) => ((k - 1.0) * super::spread::f_upper_quantile(alpha, k - 1.0, df)).sqrt(),
            Judge::Range(k) => range_quantile(alpha, *k, df, 1.0) / SQRT_2,
            Judge::Control { lambda, tail } => {
                let two = *tail == Tail::Two;
                upper_quantile(alpha, if two { 0.0 } else { -40.0 }, |t| largest_contrast(t, lambda, df, two))
            }
        }
    }
    /// A pair from its difference and standard error, given the critical t.
    pub(super) fn pair(&self, diff: f64, se: f64, df: f64, critical: f64) -> Pair {
        let one_sided = |t: Tail| matches!(self, Judge::Control { tail, .. } if *tail == t);
        Pair {
            diff, p: self.p(diff / se, df),
            lo: if one_sided(Tail::Less) { f64::NEG_INFINITY } else { diff - critical * se },
            hi: if one_sided(Tail::Greater) { f64::INFINITY } else { diff + critical * se },
        }
    }
}

/// The comparisons of one term, in rows named "b-a".
struct Compared { term: String, rows: Vec<String>, pairs: Vec<Pair>, of: Vec<(usize, usize)>, labels: Vec<String>, means: Vec<f64> }

/// Every pair of `labels`, the later minus the earlier, first against the
/// first, as the lower triangle of a table reads.
pub(super) fn every_pair(k: usize) -> Vec<(usize, usize)> { (0..k).flat_map(|j| (j + 1..k).map(move |i| (i, j))).collect() }

impl Compared {
    fn new(term: &str, labels: &[String], means: &[f64], of: Vec<(usize, usize)>, pairs: Vec<Pair>) -> Compared {
        let rows = of.iter().map(|&(i, j)| format!("{}-{}", labels[i], labels[j])).collect();
        Compared { term: term.to_string(), rows, pairs, of, labels: labels.to_vec(), means: means.to_vec() }
    }
    /// The comparisons as a matrix, one column for each of `cols`.
    fn matrix(&self, cols: &[&str], intervals: bool, p: impl Fn(f64) -> f64) -> Matrix {
        let mut v: Vec<f64> = self.pairs.iter().map(|c| c.diff).collect();
        if intervals { v.extend(self.pairs.iter().map(|c| c.lo)); v.extend(self.pairs.iter().map(|c| c.hi)); }
        v.extend(self.pairs.iter().map(|c| p(c.p)));
        let mut m = Matrix::new(v, self.rows.len(), cols.len());
        m.row_names = Some(self.rows.iter().map(|s| Arc::from(s.as_str())).collect());
        m.col_names = Some(cols.iter().map(|s| Arc::from(*s)).collect());
        m
    }
}

/// The result: a matrix for each term, and what `cld` needs to read it.
fn result(class: &str, all: Vec<Compared>, cols: &[&str], intervals: bool, more: Vec<(&str, RVal)>) -> RVal {
    // contrasts of several means say nothing about each pair
    let groups: Vec<_> = all.iter().filter(|c| !c.of.is_empty()).map(|c| {
        let k = c.labels.len();
        let mut p = Matrix::new(vec![1.0; k * k], k, k);
        for (&(i, j), v) in c.of.iter().zip(&c.pairs) { p.data[j * k + i] = v.p; p.data[i * k + j] = v.p; }
        let labels: Vec<&str> = c.labels.iter().map(|s| s.as_str()).collect();
        (Some(Arc::from(c.term.as_str())), RVal::list(vec![(Some(Arc::from("means")), named(&c.means, &labels)), (Some(Arc::from("p")), RVal::Matrix(p))]))
    }).collect();
    let mut parts: Vec<(&str, RVal)> = all.iter().map(|c| (c.term.as_str(), RVal::Matrix(c.matrix(cols, intervals, |p| p)))).collect();
    parts.extend(more);
    let RVal::TypeInstance(mut inst) = object(class, parts) else { return RVal::Null };
    if !groups.is_empty() { inst.fields.insert(Arc::from(".groups"), RVal::list(groups)); }
    RVal::TypeInstance(inst)
}

/// The means of the fit `aov` returned, for the terms `which` names.
fn means_of(fname: &str, q: &Input) -> Result<(FittedMeans, String), R2Err> {
    let Some(RVal::TypeInstance(fit)) = q.value("x").filter(|v| matches!(v, RVal::TypeInstance(i) if i.type_name.as_ref() == "aov")) else {
        return refuse(format!("{fname}: 'x' must be a fit made by aov()"));
    };
    let Some(formula) = fit.fields.get(".formula") else { return refuse(format!("{fname}: a fit with an Error() term has no single residual variance to compare means by")) };
    let mut m = fitted_means(formula)?;
    if m.terms.is_empty() { return refuse("no factors in the fitted model"); }
    match q.value("which") {
        None => {}
        Some(RVal::Character(w, _)) => {
            let mut chosen = Vec::new();
            for name in w.iter().flatten() {
                match m.terms.iter().position(|t| t.term == name.as_ref()) {
                    Some(i) => chosen.push(m.terms.remove(i)),
                    None => return refuse(format!("{fname}: the fit has no factor term '{name}'")),
                }
            }
            m.terms = chosen;
        }
        Some(v) => {
            let at: Vec<usize> = v.as_reals()?.into_iter().flatten().map(|i| i as usize).collect();
            if at.iter().any(|&i| i == 0 || i > m.terms.len()) { return refuse("'which' specified no factors"); }
            let mut i = 0;
            m.terms.retain(|_| { i += 1; at.contains(&i) });
        }
    }
    if m.resid_df < 1.0 { return refuse(format!("{fname}: no residual degrees of freedom")); }
    let call = match fit.fields.get("call") { Some(RVal::Character(s, _)) => s.first().cloned().flatten().map(|s| s.to_string()), _ => None }.unwrap_or_default();
    let call = if call.is_empty() { "aov(y, group)".to_string() } else { call };
    // R names the formula in a matched call
    let call = match call.strip_prefix("aov(") { Some(rest) if !rest.starts_with("formula") => format!("aov(formula = {rest}"), _ => call };
    Ok((m, call))
}

/// The pairs `of` a term's means, with the variance `ms` they share.
fn compared(t: &TermMeans, of: Vec<(usize, usize)>, ms: f64, df: f64, judge: &Judge, conf: f64) -> Compared {
    let critical = judge.critical(1.0 - conf, df);
    let pairs = of.iter().map(|&(i, j)| judge.pair(t.means[i] - t.means[j], se_shared(ms, t.n[i], t.n[j]), df, critical)).collect();
    Compared::new(&t.term, &t.labels, &t.means, of, pairs)
}

/// Tukey's honest significant differences (Tukey-Kramer for unequal sizes).
fn hsd(t: &TermMeans, ms: f64, df: f64, conf: f64) -> Compared {
    compared(t, every_pair(t.means.len()), ms, df, &Judge::Range(t.means.len() as f64), conf)
}

fn reorder(t: &TermMeans) -> TermMeans {
    let mut o: Vec<usize> = (0..t.means.len()).collect();
    o.sort_by(|&i, &j| t.means[i].total_cmp(&t.means[j]));
    TermMeans { term: t.term.clone(), labels: o.iter().map(|&i| t.labels[i].clone()).collect(), means: o.iter().map(|&i| t.means[i]).collect(), n: o.iter().map(|&i| t.n[i]).collect() }
}

/// `TukeyHSD(x, which, ordered = FALSE, conf.level = 0.95)`.
pub fn bi_tukey_hsd(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("TukeyHSD", a, &["x", "which", "ordered", "conf.level", "..."])?;
    let (conf, ordered) = (q.conf()?, q.flag("ordered", false));
    let (m, call) = means_of("TukeyHSD", &q)?;
    if m.resid_df < 2.0 { return refuse("TukeyHSD: the studentized range needs 2 residual degrees of freedom"); }
    let ms = m.resid_ss / m.resid_df;
    let all: Vec<Compared> = m.terms.iter().map(|t| if ordered { hsd(&reorder(t), ms, m.resid_df, conf) } else { hsd(t, ms, m.resid_df, conf) }).collect();
    let cols = ["diff", "lwr", "upr", "p adj"];
    soutln!("  Tukey multiple comparisons of means\n    {}% family-wise confidence level", format_one(100.0 * conf, 7));
    if ordered { soutln!("    factor levels have been ordered"); }
    soutln!("\nFit: {call}\n");
    for c in &all {
        let name = if c.term.contains(|ch: char| !ch.is_alphanumeric() && ch != '.' && ch != '_') { format!("`{}`", c.term) } else { c.term.clone() };
        soutln!("${name}\n{}\n", RVal::Matrix(c.matrix(&cols, true, |p| (p * 1e7).round_ties_even() / 1e7)));
    }
    Ok(result("TukeyHSD", all, &cols, true, vec![]))
}

/// The comparisons under a title: differences and limits to 5 digits,
/// p-values with their stars.
fn print_compared(title: &str, conf: Option<f64>, all: &[Compared], cols: &[&str]) {
    soutln!("\n  Posthoc multiple comparisons of means : {title}");
    if let Some(c) = conf { soutln!("    {}% family-wise confidence level", format_one(100.0 * c, 7)); }
    for c in all {
        soutln!("\n${}", c.term);
        let mut text: Vec<Vec<String>> = Vec::new();
        let mut column = |get: &dyn Fn(&Pair) -> f64| text.push(format_all(&c.pairs.iter().map(get).collect::<Vec<_>>(), 5));
        column(&|p| p.diff);
        if conf.is_some() { column(&|p| p.lo); column(&|p| p.hi); }
        text.push(format_pvals(&c.pairs.iter().map(|p| p.p).collect::<Vec<_>>(), 4, "NA"));
        let label = c.rows.iter().map(|r| r.chars().count()).max().unwrap_or(0);
        let width: Vec<usize> = text.iter().zip(cols).map(|(t, n)| t.iter().map(|s| s.trim().len()).max().unwrap_or(0).max(n.len())).collect();
        soutln!("{:label$}{}", "", cols.iter().zip(&width).map(|(n, w)| format!(" {n:>w$}")).collect::<String>());
        for (r, name) in c.rows.iter().enumerate() {
            soutln!("{name:<label$}{} {}", text.iter().zip(&width).map(|(t, w)| format!(" {:>w$}", t[r].trim())).collect::<String>(), signif_stars(c.pairs[r].p));
        }
    }
    soutln!("---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n");
}

const WITH_INTERVAL: [&str; 4] = ["diff", "lwr.ci", "upr.ci", "pval"];

/// `PostHocTest(x, which, method, conf.level = 0.95)`: every pair of means by
/// one of six procedures.
pub fn bi_post_hoc_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("PostHocTest", a, &["x", "which", "method", "conf.level", "..."])?;
    let method = q.choice("method", &["hsd", "bonferroni", "lsd", "scheffe", "newmankeuls", "duncan"])?;
    post_hoc("PostHocTest", &q, method)
}

/// Scheffe's judgement of the contrasts given in place of the pairs.
fn contrasted(t: &TermMeans, given: &RVal, ms: f64, df: f64, judge: &Judge, conf: f64) -> Result<Compared, R2Err> {
    let critical = judge.critical(1.0 - conf, df);
    let (rows, pairs) = super::contrast::weights(given, &t.labels)?.into_iter().map(|(name, w)| {
        let diff = w.iter().zip(&t.means).map(|(w, m)| w * m).sum();
        (name, judge.pair(diff, se_contrast(ms, w.iter().copied().zip(t.n.iter().copied())), df, critical))
    }).unzip();
    Ok(Compared { term: t.term.clone(), rows, pairs, of: Vec::new(), labels: t.labels.clone(), means: t.means.clone() })
}

/// `ScheffeTest(x, which, contrasts, conf.level = 0.95)`: every pair, or the
/// contrasts in the columns of a matrix.
pub fn bi_scheffe_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    post_hoc("ScheffeTest", &Input::read("ScheffeTest", a, &["x", "which", "contrasts", "conf.level", "..."])?, "scheffe")
}

fn post_hoc(fname: &str, q: &Input, method: &str) -> Result<RVal, R2Err> {
    let conf = q.conf()?;
    let (m, _) = means_of(fname, q)?;
    let (df, ms) = (m.resid_df, m.resid_ss / m.resid_df);
    let ranges = matches!(method, "hsd" | "newmankeuls" | "duncan");
    if ranges && df < 2.0 { return refuse(format!("{fname}: the studentized range needs 2 residual degrees of freedom")); }
    let given = if fname == "ScheffeTest" { q.value("contrasts") } else { None };
    let all: Vec<Compared> = m.terms.iter().map(|t| Ok(match method {
        "scheffe" if given.is_some() => contrasted(t, given.unwrap_or(&RVal::Null), ms, df, &Judge::Scheffe(t.means.len() as f64), conf)?,
        "hsd" => hsd(t, ms, df, conf),
        "newmankeuls" | "duncan" => stepwise(t, ms, df, method == "duncan"),
        _ => {
            let k = t.means.len() as f64;
            let of = every_pair(t.means.len());
            let judge = match method { "scheffe" => Judge::Scheffe(k), "bonferroni" => Judge::Bonferroni(of.len() as f64), _ => Judge::Alone };
            compared(t, of, ms, df, &judge, conf)
        }
    })).collect::<Result<_, R2Err>>()?;
    let title = match method {
        "hsd" => "Tukey HSD", "bonferroni" => "Bonferroni", "lsd" => "Fisher LSD", "scheffe" => "Scheffe Test",
        "newmankeuls" => "Newman-Keuls", _ => "Duncan's new multiple range test",
    };
    let stepwise = matches!(method, "newmankeuls" | "duncan");
    let cols: &[&str] = if stepwise { &["diff", "pval"] } else { &WITH_INTERVAL };
    print_compared(title, (!stepwise).then_some(conf), &all, cols);
    Ok(result("PostHocTest", all, cols, !stepwise, vec![]))
}

/// Newman-Keuls and Duncan: a pair is judged by the range of the ordered
/// means it spans, and never differs when a wider range about it does not.
fn stepwise(t: &TermMeans, ms: f64, df: f64, duncan: bool) -> Compared {
    let k = t.means.len();
    let o = reorder(t);
    let mut p = vec![0.0f64; k * k];
    for span in (1..k).rev() {
        for lo in 0..k - span {
            let hi = lo + span;
            let q = (o.means[hi] - o.means[lo]) / se_shared(ms, o.n[lo], o.n[hi]) * SQRT_2;
            let (inside, outside) = studentized_range(q, span as f64 + 1.0, df, 1.0);
            // Duncan's protection level: 1 - (1 - alpha)^(means spanned - 1)
            let own = if !duncan { outside } else if outside < 0.5 { -(((-outside).ln_1p()) / span as f64).exp_m1() } else { 1.0 - inside.powf(1.0 / span as f64) };
            let wider = [(lo > 0).then(|| p[(lo.wrapping_sub(1)) * k + hi]), (hi + 1 < k).then(|| p[lo * k + hi + 1])];
            p[lo * k + hi] = wider.into_iter().flatten().fold(own, f64::max);
        }
    }
    let place: Vec<usize> = t.labels.iter().map(|l| o.labels.iter().position(|m| m == l).unwrap_or(0)).collect();
    let of = every_pair(k);
    let pairs = of.iter().map(|&(i, j)| {
        let (a, b) = (place[i].min(place[j]), place[i].max(place[j]));
        Pair { diff: t.means[i] - t.means[j], lo: f64::NAN, hi: f64::NAN, p: p[a * k + b] }
    }).collect();
    Compared::new(&t.term, &t.labels, &t.means, of, pairs)
}


fn data_name(name: &str) -> Vec<(&'static str, RVal)> { vec![("data.name", rstr(name))] }

/// `GamesHowellTest(x, g, conf.level = 0.95)`: pairs of means whose variances
/// differ, each pair with its own standard error and degrees of freedom.
pub fn bi_games_howell_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("GamesHowellTest", a, &["x", "g", "conf.level", "..."])?;
    let conf = q.conf()?;
    let (labels, s, data) = q.labelled_groups()?;
    if s.iter().any(|v| v.len() < 2) { return refuse("GamesHowellTest: every group needs at least 2 values"); }
    let judge = Judge::Range(s.len() as f64);
    let each = Sample::all(&s);
    let of = every_pair(s.len());
    let mut pairs = Vec::new();
    for &(i, j) in &of {
        let (diff, (se, df)) = (each[i].mean - each[j].mean, welch(&each[i], &each[j]));
        if df < 2.0 { return refuse(format!("GamesHowellTest: {} and {} have too few values to compare", labels[i], labels[j])); }
        pairs.push(judge.pair(diff, se, df, judge.critical(1.0 - conf, df)));
    }
    let c = vec![Compared::new(&data, &labels, &each.iter().map(|e| e.mean).collect::<Vec<_>>(), of, pairs)];
    print_compared("Games-Howell Test", Some(conf), &c, &WITH_INTERVAL);
    Ok(result("PostHocTest", c, &WITH_INTERVAL, true, data_name(&data)))
}

/// `DunnTest(x, g, method = "holm", alternative)`: pairs of mean ranks after
/// a Kruskal-Wallis test, with its correction for ties.
pub fn bi_dunn_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("DunnTest", a, &["x", "g", "method", "alternative", "..."])?;
    let (method, tail) = (q.choice("method", &METHODS)?, q.tail()?);
    let (labels, s, data) = q.labelled_groups()?;
    let (ranks, ties) = pooled_ranks(&s);
    let spread = rank_variance(ranks.iter().map(Vec::len).sum::<usize>() as f64, &ties);
    let means: Vec<f64> = ranks.iter().map(|r| Sample::of(r).mean).collect();
    let of = every_pair(s.len());
    let found: Vec<(f64, f64)> = of.iter().map(|&(i, j)| {
        let d = means[i] - means[j];
        let z = d / se_shared(spread, s[i].len() as f64, s[j].len() as f64);
        (d, match tail { Tail::Two => 2.0 * phi_upper(z.abs()), Tail::Less => phi_upper(-z), Tail::Greater => phi_upper(z) })
    }).collect();
    let p = adjust(&found.iter().map(|f| f.1).collect::<Vec<_>>(), method, found.len() as f64);
    let pairs = found.iter().zip(p).map(|(f, p)| Pair { diff: f.0, lo: f64::NAN, hi: f64::NAN, p }).collect();
    let cols = ["mean.rank.diff", "pval"];
    let c = vec![Compared::new(&data, &labels, &means, of, pairs)];
    print_compared(&format!("Dunn's test of multiple comparisons using rank sums ({method})"), None, &c, &cols);
    Ok(result("PostHocTest", c, &cols, false, data_name(&data)))
}

/// `DunnettTest(x, g, control, alternative, conf.level = 0.95)`: each group
/// against the control, the first level unless named.
pub fn bi_dunnett_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("DunnettTest", a, &["x", "g", "control", "conf.level", "alternative", "..."])?;
    let (conf, tail) = (q.conf()?, q.tail()?);
    let (labels, s, data) = q.labelled_groups()?;
    let control = match q.value("control") {
        None => 0,
        Some(v) => {
            let name = match v { RVal::Character(c, _) => c.first().cloned().flatten().map(|s| s.to_string()), v => v.scalar_f64()?.map(r2_types::fmt_num) }.unwrap_or_default();
            match labels.iter().position(|l| *l == name) { Some(i) => i, None => return refuse(format!("DunnettTest: no group is called '{name}'")) }
        }
    };
    let each = Sample::all(&s);
    let (ms, df) = pooled(&each);
    if df < 1.0 { return refuse("DunnettTest: no residual degrees of freedom"); }
    let n0 = each[control].n;
    let of: Vec<(usize, usize)> = (0..s.len()).filter(|&i| i != control).map(|i| (i, control)).collect();
    let lambda = of.iter().map(|&(i, _)| (each[i].n / (each[i].n + n0)).sqrt()).collect();
    let means = TermMeans { term: labels[control].clone(), means: each.iter().map(|e| e.mean).collect(), n: each.iter().map(|e| e.n).collect(), labels };
    let c = vec![compared(&means, of, ms, df, &Judge::Control { lambda, tail }, conf)];
    print_compared("Dunnett's test for comparing several treatments with a control", Some(conf), &c, &WITH_INTERVAL);
    Ok(result("DunnettTest", c, &WITH_INTERVAL, true, data_name(&data)))
}

/// Letters for groups: two groups share one unless `differ` says they differ
/// (Piepho's insert-and-absorb). Letters follow the order of the groups.
fn letters(k: usize, differ: impl Fn(usize, usize) -> bool) -> Vec<String> {
    let mut sets: Vec<Vec<bool>> = vec![vec![true; k]];
    for (i, j) in every_pair(k).into_iter().filter(|&(i, j)| differ(i, j)) {
        let mut next: Vec<Vec<bool>> = Vec::new();
        for s in sets {
            if !(s[i] && s[j]) { next.push(s); continue; }
            for out in [i, j] { let mut t = s.clone(); t[out] = false; next.push(t); }
        }
        // a set inside another says nothing more
        let inside = |a: &[bool], b: &[bool]| a.iter().zip(b).all(|(x, y)| !x || *y);
        sets = (0..next.len()).filter(|&x| !(0..next.len()).any(|y| x != y && inside(&next[x], &next[y]) && (y < x || next[x] != next[y]))).map(|x| next[x].clone()).collect();
    }
    sets.sort_by_key(|s| (s.iter().position(|v| *v), std::cmp::Reverse(s.iter().rposition(|v| *v))));
    let letter = |n: usize| { let c = (b'a' + (n % 26) as u8) as char; if n < 26 { c.to_string() } else { format!("{c}{}", n / 26) } };
    (0..k).map(|g| sets.iter().enumerate().filter(|(_, s)| s[g]).map(|(n, _)| letter(n)).collect()).collect()
}

/// `cld(object, level = 0.05, decreasing = FALSE)`: the compact letter
/// display of a post-hoc test. Groups that share a letter do not differ.
pub fn bi_cld(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("cld", a, &["object", "level", "decreasing", "..."])?;
    let (level, decreasing) = (q.number("level")?.unwrap_or(0.05), q.flag("decreasing", false));
    let groups = match q.value("object") { Some(RVal::TypeInstance(i)) if i.type_name.as_ref() != "DunnettTest" => i.fields.get(".groups").cloned(), _ => None };
    let Some(RVal::List(terms, _)) = groups else { return refuse("cld: 'object' must be the result of a test of every pair of means, such as TukeyHSD()") };
    let mut out = Vec::new();
    for (name, v) in &terms {
        let RVal::List(parts, _) = v else { continue };
        let (Some((_, means)), Some((_, RVal::Matrix(p)))) = (parts.first(), parts.get(1)) else { continue };
        let labels = match means { RVal::Numeric(_, at) => at.names.clone().unwrap_or_default(), _ => Vec::new() };
        let m = means.as_reals()?;
        let mut o: Vec<usize> = (0..m.len()).collect();
        o.sort_by(|&i, &j| { let c = r2_types::na::to_cell(m[i]).total_cmp(&r2_types::na::to_cell(m[j])); if decreasing { c.reverse() } else { c } });
        let by_order = letters(m.len(), |i, j| p.get(o[i], o[j]) < level);
        let mut text = vec![None; m.len()];
        for (l, &i) in by_order.into_iter().zip(&o) { text[i] = Some(Arc::from(l.as_str())); }
        out.push((name.clone(), RVal::Character(text.into(), Attrs { names: Some(labels), ..Default::default() })));
    }
    if out.len() == 1 { return Ok(out.remove(0).1); }
    Ok(RVal::list(out))
}

#[cfg(test)]
mod tests {
    use super::letters;
    #[test]
    fn groups_share_a_letter_unless_they_differ() {
        // 1 differs from 3 and 4, 2 from 4
        let d = |i: usize, j: usize| matches!((i.min(j), i.max(j)), (0, 2) | (0, 3) | (1, 3));
        assert_eq!(letters(4, d), ["a", "ab", "bc", "c"]);
        assert_eq!(letters(3, |_, _| false), ["a", "a", "a"]);
        assert_eq!(letters(3, |_, _| true), ["a", "b", "c"]);
    }
}
