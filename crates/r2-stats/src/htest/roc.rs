//! ROC curves. The area under the curve is the chance that a case scores
//! above a control, which is Wilcoxon's rank sum over the number of pairs;
//! its variance is DeLong's, from the same ranks.

use super::input::{refuse, Input};
use super::report::{format_one, object, one, HTest};
use super::samples::{pooled_ranks, welch_parts, Sample};
use super::spread::p_of;
use super::*;
use crate::dist::{phi, phi_upper, qnorm_approx};
use crate::moments::centred2_dense;
use r2_types::{na, DataFrame, EvalArg, R2Err, RVal, TypeInstance};

/// Scores with cases taken to be the higher ones.
struct Scores { cases: Vec<f64>, controls: Vec<f64> }

/// The area, and each observation's share in it: the part of the other
/// group it is ranked against correctly.
struct Area { auc: f64, by_case: Vec<f64>, by_control: Vec<f64> }

impl Scores {
    fn area(&self) -> Area {
        let (m, n) = (self.cases.len() as f64, self.controls.len() as f64);
        let (all, _) = pooled_ranks(&[self.cases.clone(), self.controls.clone()]);
        // a rank among all, less the rank in its own group, counts the others below
        let below = |all: &[f64], own: &[f64]| -> Vec<f64> {
            let (own, _) = super::wilcox::midranks(own);
            all.iter().zip(own).map(|(a, o)| a - o).collect()
        };
        let by_case: Vec<f64> = below(&all[0], &self.cases).iter().map(|c| c / n).collect();
        let by_control = below(&all[1], &self.controls).iter().map(|c| 1.0 - c / m).collect();
        Area { auc: Sample::of(&by_case).mean, by_case, by_control }
    }
}

impl Area {
    /// DeLong's variance of the area.
    fn var(&self) -> f64 { Sample::of(&self.by_case).var_mean() + Sample::of(&self.by_control).var_mean() }
}

struct Curve { threshold: Vec<f64>, sensitivity: Vec<f64>, specificity: Vec<f64> }

/// The curve at a threshold below every score, between each two, and above
/// them; `falling` when low scores mark a case.
fn curve(s: &Scores, falling: bool) -> Curve {
    let sorted = |v: &[f64]| { let mut v = v.to_vec(); v.sort_by(f64::total_cmp); v };
    let (cases, controls) = (sorted(&s.cases), sorted(&s.controls));
    let mut all = sorted(&[&cases[..], &controls[..]].concat());
    all.dedup();
    let mut c = Curve { threshold: vec![f64::NEG_INFINITY], sensitivity: vec![1.0], specificity: vec![0.0] };
    for (i, v) in all.iter().enumerate() {
        c.threshold.push(all.get(i + 1).map_or(f64::INFINITY, |w| v + (w - v) / 2.0));
        let up_to = |g: &[f64]| g.partition_point(|x| x <= v) as f64 / g.len() as f64;
        c.sensitivity.push(1.0 - up_to(&cases));
        c.specificity.push(up_to(&controls));
    }
    if falling {
        // the scores were turned about 0; turn the thresholds back
        for v in &mut c.threshold { *v = -*v; }
        for v in [&mut c.threshold, &mut c.sensitivity, &mut c.specificity] { v.reverse(); }
    }
    c
}

/// Reads `response, predictor` (or `response ~ predictor`) into scores.
struct Read { scores: Scores, falling: bool, levels: [String; 2], text: String }

fn read(fname: &str, q: &Input) -> Result<Read, R2Err> {
    let Some(response) = q.value("response") else { return refuse("argument \"response\" is missing, with no default") };
    let score = match q.formula_group() { Some(p) => p.as_reals()?, None => q.reals("predictor")? };
    let mut by = super::input::split_labelled(&score, response)?;
    if let Some(RVal::Character(l, _)) = q.value("levels") {
        by = l.iter().flatten().filter_map(|l| by.iter().find(|b| b.0 == l.as_ref()).cloned()).collect();
    }
    let [(control, controls), (case, cases)] = &by[..] else { return refuse(format!("{fname}: 'response' must have two levels, controls and cases")) };
    let falling = match q.choice("direction", &["auto", "<", ">"])? {
        "<" => false, ">" => true,
        _ => super::k_samples::median_of(controls) > super::k_samples::median_of(cases),
    };
    let turned = |v: &[f64]| if falling { v.iter().map(|x| -x).collect() } else { v.to_vec() };
    let (x, y) = match q.formula_group() { Some(_) => ("predictor".to_string(), "response".to_string()), None => (q.text("predictor"), q.text("response")) };
    let text = format!("Data: {x} in {} controls ({y} {control}) {} {} cases ({y} {case}).", controls.len(), if falling { ">" } else { "<" }, cases.len());
    Ok(Read { scores: Scores { cases: turned(cases), controls: turned(controls) }, falling, levels: [control.clone(), case.clone()], text })
}

const FORMALS: [&str; 5] = ["response", "predictor", "levels", "direction", "..."];

/// `roc(response, predictor, levels, direction = "auto")`.
pub fn bi_roc(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("roc", a, &FORMALS)?;
    let r = read("roc", &q)?;
    let (area, c) = (r.scores.area(), curve(&r.scores, r.falling));
    let call = q.call("roc", &FORMALS[..4]);
    soutln!("\nCall:\n{call}\n\n{}\nArea under the curve: {}", r.text, format_one(area.auc, 4));
    let given = |v: &[f64]| rnums(&if r.falling { v.iter().map(|x| -x).collect() } else { v.to_vec() });
    Ok(object("roc", vec![("auc", rnum(area.auc)), ("thresholds", rnums(&c.threshold)), ("sensitivities", rnums(&c.sensitivity)), ("specificities", rnums(&c.specificity)),
        ("direction", rstr(if r.falling { ">" } else { "<" })), ("cases", given(&r.scores.cases)), ("controls", given(&r.scores.controls)),
        ("levels", RVal::Character(r.levels.iter().map(|l| Some(Arc::from(l.as_str()))).collect(), Attrs::default())), ("call", rstr(&call))]))
}

/// The scores kept in a `roc` object.
fn scores_of(fname: &str, v: Option<&RVal>) -> Result<Scores, R2Err> {
    let Some(RVal::TypeInstance(i)) = v.filter(|v| matches!(v, RVal::TypeInstance(i) if i.type_name.as_ref() == "roc")) else { return refuse(format!("{fname}: needs a curve made by roc()")) };
    let falling = matches!(i.fields.get("direction"), Some(RVal::Character(d, _)) if d.first().cloned().flatten().as_deref() == Some(">"));
    let get = |k: &str| -> Result<Vec<f64>, R2Err> {
        let v = i.fields.get(k).unwrap_or(&RVal::Null).as_reals()?.into_iter().map(na::to_cell);
        Ok(if falling { v.map(|x| -x).collect() } else { v.collect() })
    };
    Ok(Scores { cases: get("cases")?, controls: get("controls")? })
}

/// A curve given, or made from `response, predictor`.
fn any_scores(fname: &str, a: &[EvalArg], more: &[&'static str]) -> Result<(Scores, Input), R2Err> {
    let q = Input::read(fname, a, &[&FORMALS[..4], more, &["..."]].concat())?;
    let s = match q.value("response") { Some(RVal::TypeInstance(_)) => scores_of(fname, q.value("response"))?, _ => read(fname, &q)?.scores };
    Ok((s, q))
}

/// `auc(roc)` or `auc(response, predictor)`: the area under the curve.
pub fn bi_auc(a: &[EvalArg]) -> Result<RVal, R2Err> { Ok(rnum(any_scores("auc", a, &[])?.0.area().auc)) }

/// `ci.auc(roc, conf.level = 0.95)`: the lower limit, the area, the upper
/// limit, by DeLong's variance.
pub fn bi_ci_auc(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (s, q) = any_scores("ci.auc", a, &["conf.level"])?;
    let area = s.area();
    let half = qnorm_approx(0.5 + q.conf()? / 2.0) * area.var().sqrt();
    Ok(named(&[(area.auc - half).max(0.0), area.auc, (area.auc + half).min(1.0)], &["lower", "auc", "upper"]))
}

/// `coords(roc, x = "best")`: thresholds with their specificity and
/// sensitivity; the best has the largest sum of the two (Youden).
pub fn bi_coords(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("coords", a, &["roc", "x", "..."])?;
    let s = scores_of("coords", q.value("roc"))?;
    let falling = matches!(q.value("roc"), Some(RVal::TypeInstance(TypeInstance { fields, .. })) if matches!(fields.get("direction"), Some(RVal::Character(d, _)) if d.first().cloned().flatten().as_deref() == Some(">")));
    let c = curve(&s, falling);
    let youden: Vec<f64> = c.sensitivity.iter().zip(&c.specificity).map(|(a, b)| a + b).collect();
    let rows: Vec<[f64; 3]> = match q.value("x") {
        Some(RVal::Numeric(..) | RVal::Integer(..)) => q.reals("x")?.into_iter().map(na::to_cell).map(|t| {
            // a score is called a case at or beyond the threshold
            let part = |v: &[f64], hit: bool| v.iter().filter(|x| (if falling { -**x <= t } else { **x >= t }) == hit).count() as f64 / v.len() as f64;
            [t, part(&s.controls, false), part(&s.cases, true)]
        }).collect(),
        _ => {
            let all = q.value("x").is_some() && q.choice("x", &["best", "all"])? == "all";
            let top = youden.iter().copied().fold(0.0, f64::max);
            (0..youden.len()).filter(|&i| all || youden[i] > top - 1e-12).map(|i| [c.threshold[i], c.specificity[i], c.sensitivity[i]]).collect()
        }
    };
    let column = |k: usize| rnums(&rows.iter().map(|r| r[k]).collect::<Vec<_>>());
    Ok(RVal::DataFrame(DataFrame { columns: vec![(Arc::from("threshold"), column(0)), (Arc::from("specificity"), column(1)), (Arc::from("sensitivity"), column(2))], row_names: None }))
}

/// `roc.test(roc1, roc2, paired, alternative)`: DeLong's test of two areas,
/// of the same cases and controls when `paired` (the default when their
/// numbers agree).
pub fn bi_roc_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("roc.test", a, &["roc1", "roc2", "paired", "alternative", "..."])?;
    let (r, s) = (scores_of("roc.test", q.value("roc1"))?, scores_of("roc.test", q.value("roc2"))?);
    let same = r.cases.len() == s.cases.len() && r.controls.len() == s.controls.len();
    let paired = q.flag("paired", same);
    if paired && !same { return refuse("roc.test: paired curves need the same cases and controls"); }
    let (x, y, tail) = (r.area(), s.area(), q.tail()?);
    let data = q.pair_name("roc1", "roc2");
    let base = HTest {
        estimate: vec![("AUC of roc1".into(), x.auc), ("AUC of roc2".into(), y.auc)], null: one("difference in AUC", 0.0),
        alternative: Some(tail.name().into()), data, ..Default::default()
    };
    if paired {
        let covary = |a: &[f64], b: &[f64]| { let n = a.len() as f64; centred2_dense(a, b).sxy() / (n - 1.0) / n };
        let var = x.var() + y.var() - 2.0 * (covary(&x.by_case, &y.by_case) + covary(&x.by_control, &y.by_control));
        let z = (x.auc - y.auc) / var.sqrt();
        return Ok(HTest { statistic: one("Z", z), p: p_of(tail, phi(z), phi_upper(z)), method: "DeLong's test for two correlated ROC curves".into(), ..base }.finish());
    }
    let size = |s: &Scores| (s.cases.len() + s.controls.len()) as f64 - 1.0;
    let (se, df) = welch_parts((x.var(), size(&r)), (y.var(), size(&s)));
    let d = (x.auc - y.auc) / se;
    Ok(HTest { statistic: one("D", d), parameter: one("df", df), p: p_of(tail, t_cdf(d, df), t_cdf(-d, df)), method: "DeLong's test for two ROC curves".into(), ..base }.finish())
}
