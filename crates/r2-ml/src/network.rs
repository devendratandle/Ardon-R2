//! `nnet`: a network with one hidden layer, fitted by BFGS (the block under
//! `optim`), as R's nnet package fits it.

use crate::features::{learning, Column, Features};
use crate::model::{classes, field, integers, levels_of, matrix, numbers, winner, words};
use r2_kernel::smath;
use r2_numerics::optim::{optim, Control, Method, Problem};
use r2_stats::htest::input::{refuse, Input};
use r2_stats::htest::object;
use r2_stats::rng::next_random;
use r2_types::{fmt_num, na, EvalArg, Matrix, R2Err, RVal, TypeInstance};
use std::sync::Arc;

/// What the output units give, and what is made small.
#[derive(Clone, Copy, PartialEq)]
enum Output { Logistic, Entropy, Linear, Softmax }

const OUTPUTS: [(&str, Output); 4] = [("logistic", Output::Logistic), ("entropy", Output::Entropy), ("linear", Output::Linear), ("softmax", Output::Softmax)];

#[derive(Clone, Copy)]
struct Net { inputs: usize, hidden: usize, outputs: usize, skip: bool, output: Output }

/// The logistic curve, flat beyond 15 as nnet has it.
fn logistic(x: f64) -> f64 { if x < -15.0 { 0.0 } else if x > 15.0 { 1.0 } else { 1.0 / (1.0 + smath::exp(-x)) } }

/// `t log(o / t)`, a chance of 0 for what happened costing 1000.
fn surprise(t: f64, o: f64) -> f64 { if t <= 0.0 { 0.0 } else if o > 0.0 { -t * smath::ln(o / t) } else { 1000.0 } }

impl Net {
    /// Weights into an output unit: its constant, the hidden units, and with
    /// `skip` the inputs.
    fn into_output(&self) -> usize { 1 + self.hidden + if self.skip { self.inputs } else { 0 } }
    fn weights(&self) -> usize { self.hidden * (1 + self.inputs) + self.outputs * self.into_output() }

    fn forward(&self, w: &[f64], x: &[f64], hidden: &mut [f64], out: &mut [f64]) {
        let sum = |w: &[f64], v: &[f64]| w.iter().zip(v).map(|(w, v)| w * v).sum::<f64>();
        let (first, last) = w.split_at(self.hidden * (1 + self.inputs));
        for (h, w) in hidden.iter_mut().zip(first.chunks_exact(1 + self.inputs)) { *h = logistic(w[0] + sum(&w[1..], x)); }
        for (o, w) in out.iter_mut().zip(last.chunks_exact(self.into_output())) {
            *o = w[0] + sum(&w[1..1 + self.hidden], hidden) + if self.skip { sum(&w[1 + self.hidden..], x) } else { 0.0 };
        }
        match self.output {
            Output::Logistic | Output::Entropy => for o in out { *o = logistic(*o); },
            Output::Softmax => {
                let top = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for o in out.iter_mut() { *o = smath::exp(*o - top); }
                let all: f64 = out.iter().sum();
                for o in out { *o /= all; }
            }
            Output::Linear => {}
        }
    }

    /// What one row costs, its slopes added to `g`.
    fn row(&self, w: &[f64], x: &[f64], y: &[f64], hidden: &mut [f64], out: &mut [f64], back: &mut [f64], g: Option<&mut [f64]>) -> f64 {
        self.forward(w, x, hidden, out);
        let cost = y.iter().zip(out.iter()).map(|(&t, &o)| match self.output {
            Output::Entropy => surprise(t, o) + surprise(1.0 - t, 1.0 - o),
            Output::Softmax => surprise(t, o),
            _ => (o - t) * (o - t),
        }).sum();
        let Some(g) = g else { return cost };
        back.fill(0.0);
        let (first, last) = g.split_at_mut(self.hidden * (1 + self.inputs));
        let k = self.into_output();
        for (j, (g, w)) in last.chunks_exact_mut(k).zip(w[first.len()..].chunks_exact(k)).enumerate() {
            let e = out[j] - y[j];
            let d = match self.output { Output::Logistic => 2.0 * e * out[j] * (1.0 - out[j]), Output::Linear => 2.0 * e, _ => e };
            g[0] += d;
            for ((g, h), (b, w)) in g[1..].iter_mut().zip(hidden.iter()).zip(back.iter_mut().zip(&w[1..])) { *g += d * h; *b += d * w; }
            if self.skip { for (g, x) in g[1 + self.hidden..].iter_mut().zip(x) { *g += d * x; } }
        }
        for ((g, h), b) in first.chunks_exact_mut(1 + self.inputs).zip(hidden.iter()).zip(back.iter()) {
            let d = b * h * (1.0 - h);
            g[0] += d;
            for (g, x) in g[1..].iter_mut().zip(x) { *g += d * x; }
        }
        cost
    }
}

/// The fit as the optimiser sees it; `x` and `y` by rows.
struct Fit<'a> { net: Net, x: &'a [f64], y: &'a [f64], decay: f64 }

/// Rows summed at a time: the sum does not depend on the number of threads.
const BLOCK: usize = 512;

impl Fit<'_> {
    fn cost(&self, w: &[f64], slopes: bool) -> (f64, Vec<f64>) {
        let (n, p, k) = (self.net, self.net.inputs, self.net.outputs);
        let rows = self.y.len() / k;
        let parts = r2_kernel::par_for_shaped(r2_oracle::Op::PerPointDistance, r2_oracle::Shape::nm(rows, w.len()), rows.div_ceil(BLOCK), |b| {
            let (mut h, mut o, mut back, mut g) = (vec![0.0; n.hidden], vec![0.0; k], vec![0.0; n.hidden], vec![0.0; if slopes { w.len() } else { 0 }]);
            let cost: f64 = (b * BLOCK..rows.min((b + 1) * BLOCK)).map(|i| n.row(w, &self.x[i * p..(i + 1) * p], &self.y[i * k..(i + 1) * k], &mut h, &mut o, &mut back, slopes.then_some(&mut g[..]))).sum();
            (cost, g)
        });
        let mut g: Vec<f64> = if slopes { w.iter().map(|w| 2.0 * self.decay * w).collect() } else { Vec::new() };
        let mut cost = self.decay * w.iter().map(|w| w * w).sum::<f64>();
        for (c, part) in parts { cost += c; for (g, p) in g.iter_mut().zip(part) { *g += p; } }
        (cost, g)
    }
}

impl Problem for Fit<'_> {
    type Error = String;
    fn value(&mut self, w: &[f64]) -> Result<f64, String> { Ok(self.cost(w, false).0) }
    fn gradient(&mut self, w: &[f64]) -> Option<Result<Vec<f64>, String>> { Some(Ok(self.cost(w, true).1)) }
    fn error(&self, msg: String) -> String { msg }
    fn has_gradient(&self) -> bool { true }
}

fn by_rows(cols: &[Vec<f64>], rows: usize) -> Vec<f64> { (0..rows).flat_map(|i| cols.iter().map(move |c| c[i])).collect() }

/// The outputs for each row, by columns; a row with a missing input has none.
fn outputs(net: Net, w: &[f64], cols: &[Vec<f64>], rows: usize) -> Vec<f64> {
    let x = by_rows(cols, rows);
    let mut all = vec![na::NA_CELL; rows * net.outputs];
    let (mut h, mut o) = (vec![0.0; net.hidden], vec![0.0; net.outputs]);
    for (i, x) in x.chunks_exact(net.inputs).enumerate().filter(|(_, x)| !x.iter().any(|v| v.is_nan())) {
        net.forward(w, x, &mut h, &mut o);
        for (j, o) in o.iter().enumerate() { all[j * rows + i] = *o; }
    }
    all
}

const FORMALS: [&str; 20] = ["x", "y", "formula", "data", "size", "Wts", "linout", "entropy", "softmax", "skip", "rang", "decay", "maxit", "trace", "MaxNWts", "abstol", "reltol", "na.action", "subset", "Hess"];

/// `nnet(formula, data, size, decay = 0, maxit = 100, linout, skip)`, or
/// `nnet(x, y, size)`: classes by entropy or softmax, numbers by squares.
pub fn bi_nnet(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("nnet", a, &FORMALS)?;
    q.not_yet("nnet", "Hess")?;
    let l = learning("nnet", a)?;
    if l.y.is_empty() { return refuse("nnet: a response is needed"); }
    let Some(hidden) = q.number("size")? else { return refuse("argument \"size\" is missing, with no default") };
    let labels = l.y.labels().map(<[_]>::to_vec);
    let flags = (q.flag("linout", false), q.flag("entropy", false), q.flag("softmax", false));
    let output = match (&labels, flags) {
        (Some(l), _) if l.len() < 2 => return refuse("nnet: the response has one class"),
        (Some(l), _) => if l.len() == 2 { Output::Entropy } else { Output::Softmax },
        (_, (true, true, _)) => return refuse("entropy fit only for logistic units"),
        (_, (_, _, true)) => return refuse("'softmax = TRUE' requires at least two response categories"),
        (_, (true, ..)) => Output::Linear,
        (_, (_, true, _)) => Output::Entropy,
        _ => Output::Logistic,
    };
    let rows = l.x.rows;
    let y: Vec<f64> = match &l.y {
        Column::Number(v) => v.clone(),
        Column::Levels { codes, labels, .. } if labels.len() == 2 => codes.iter().map(|c| f64::from(*c)).collect(),
        Column::Levels { codes, labels, .. } => codes.iter().flat_map(|c| (0..labels.len()).map(move |l| f64::from(*c as usize == l))).collect(),
    };
    let (cols, names, _) = l.x.numeric(false);
    let net = Net { inputs: cols.len(), hidden: hidden.max(0.0) as usize, outputs: y.len() / rows, skip: q.flag("skip", false), output };
    let count = net.weights();
    if net.hidden == 0 && !net.skip { return refuse("nnet: size = 0 needs skip = TRUE"); }
    if count as f64 > q.number("MaxNWts")?.unwrap_or(1000.0) { return refuse(format!("too many ({count}) weights")); }
    let start = match q.value("Wts") {
        Some(_) => q.reals("Wts")?.into_iter().map(na::to_cell).collect(),
        None => { let r = q.number("rang")?.unwrap_or(0.7); (0..count).map(|_| if r > 0.0 { -r + 2.0 * r * next_random() } else { 0.0 }).collect::<Vec<f64>>() }
    };
    if start.len() != count { return refuse("weights vector of incorrect length"); }
    let decay = q.number("decay")?.unwrap_or(0.0);
    let mut control = Control::new(count, Method::Bfgs);
    control.maxit = q.number("maxit")?.unwrap_or(100.0).max(0.0) as usize;
    control.abstol = q.number("abstol")?.unwrap_or(1e-4);
    control.reltol = q.number("reltol")?.unwrap_or(1e-8);
    let x = by_rows(&cols, rows);
    let best = match optim(&mut Fit { net, x: &x, y: &y, decay }, &start, Method::Bfgs, &control) { Ok(b) => b, Err(e) => return refuse(format!("nnet: {e}")) };

    soutln!("a {}-{}-{} network with {count} weights", net.inputs, net.hidden, net.outputs);
    if q.value("formula").is_some() || matches!(q.value("x"), Some(RVal::List(..))) { soutln!("inputs: {} \noutput(s): {} ", names.join(" "), l.yname); }
    soutln!("options were -{}{}{}", if net.skip { " skip-layer connections " } else { "" },
        match output { Output::Linear => " linear output units ", Output::Entropy => " entropy fitting ", Output::Softmax => " softmax modelling ", Output::Logistic => "" },
        if decay > 0.0 { format!(" decay={}", fmt_num(decay)) } else { String::new() });
    let fitted = outputs(net, &best.par, &cols, rows);
    let left: Vec<f64> = fitted.iter().enumerate().map(|(i, f)| y[(i % rows) * net.outputs + i / rows] - f).collect();
    let heads = labels.as_deref().filter(|l| l.len() > 2);
    let shape = |v: Vec<f64>| table(v, rows, net.outputs, heads);
    Ok(object("nnet", vec![("n", integers([net.inputs, net.hidden, net.outputs].into_iter())), ("wts", numbers(&best.par)), ("value", numbers(&[best.value])), ("convergence", integers([best.fail as usize].into_iter())),
        ("decay", numbers(&[decay])), ("fitted.values", shape(fitted)), ("residuals", shape(left)), ("coefnames", words(&names.iter().map(|n| Arc::from(n.as_str())).collect::<Vec<_>>())),
        ("levels", labels.as_deref().map_or(RVal::Null, words)), (".skip", integers([usize::from(net.skip)].into_iter())),
        (".output", crate::model::word(OUTPUTS.iter().find(|o| o.1 == output).map_or("", |o| o.0))), (".features", l.x.frame())]))
}

fn table(v: Vec<f64>, rows: usize, k: usize, heads: Option<&[Arc<str>]>) -> RVal {
    match heads { Some(l) => matrix(v, rows, None, l), None => RVal::Matrix(Matrix::new(v, rows, k)) }
}

/// `predict(net, newdata, type)`: "raw" the outputs, "class" the classes.
pub(crate) fn predict(fit: &TypeInstance, newdata: Option<&RVal>, q: &Input) -> Result<RVal, R2Err> {
    let labels = levels_of(fit);
    let kind = q.choice("type", &["raw", "class"])?;
    let raw = match newdata {
        None => field(fit, "fitted.values")?,
        Some(d) => {
            let x = Features::from_frame(&field(fit, ".features")?).like("predict", d)?;
            let list = |k: &str| -> Result<Vec<f64>, R2Err> { Ok(field(fit, k)?.as_reals()?.into_iter().map(na::to_cell).collect()) };
            let n = list("n")?;
            let said = field(fit, ".output")?;
            let output = OUTPUTS.iter().find(|o| matches!(&said, RVal::Character(s, _) if s.first().and_then(|s| s.as_deref()) == Some(o.0))).map_or(Output::Logistic, |o| o.1);
            let net = Net { inputs: n[0] as usize, hidden: n[1] as usize, outputs: n[2] as usize, skip: list(".skip")?[0] > 0.0, output };
            table(outputs(net, &list("wts")?, &x.numeric(false).0, x.rows), x.rows, net.outputs, labels.as_deref().filter(|l| l.len() > 2))
        }
    };
    if kind == "raw" { return Ok(raw); }
    let (Some(l), RVal::Matrix(m)) = (&labels, &raw) else { return refuse("inappropriate fit for class") };
    let pick = |i: usize| { let r: Vec<f64> = (0..m.ncol).map(|j| m.get(i, j)).collect(); (!r[0].is_nan()).then(|| if r.len() > 1 { winner(&r) } else { usize::from(r[0] > 0.5) } as f64) };
    Ok(classes(&(0..m.nrow).map(pick).collect::<Vec<_>>(), Some(l)))
}
