//! `svm`: support vector machines, for classes two at a time and for
//! numbers within a margin. Both are one quadratic problem, solved by
//! sequential minimal optimisation with the working pairs of Fan, Chen and
//! Lin (2005), as in LIBSVM.

use crate::features::{learning, Column, Features};
use crate::model::{call_of, classes, field, integers, levels_of, matrix, numbers, winner, word, words};
use r2_kernel::smath;
use r2_stats::htest::input::{refuse, Input};
use r2_stats::htest::object;
use r2_stats::moments::centred1_dense;
use r2_types::{fmt_num, na, EvalArg, Matrix, R2Err, RVal, TypeInstance};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Kernel { kind: &'static str, gamma: f64, coef0: f64, degree: f64 }
const KERNELS: [&str; 4] = ["radial", "linear", "polynomial", "sigmoid"];

impl Kernel {
    fn of(&self, a: &[f64], b: &[f64]) -> f64 {
        let dot = || a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        match self.kind {
            "linear" => dot(),
            "polynomial" => (self.gamma * dot() + self.coef0).powi(self.degree as i32),
            "sigmoid" => smath::tanh(self.gamma * dot() + self.coef0),
            _ => smath::exp(-self.gamma * a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>()),
        }
    }
}

/// Rows of the kernel matrix, the latest kept.
struct Rows<'a> { x: &'a [f64], p: usize, of: &'a [usize], kernel: Kernel, kept: HashMap<usize, Arc<Vec<f64>>>, order: VecDeque<usize>, room: usize }

impl Rows<'_> {
    fn row(&mut self, i: usize) -> Arc<Vec<f64>> {
        if let Some(r) = self.kept.get(&i) { return r.clone(); }
        if self.order.len() >= self.room { if let Some(old) = self.order.pop_front() { self.kept.remove(&old); } }
        let at = |i: usize| &self.x[self.of[i] * self.p..(self.of[i] + 1) * self.p];
        let r = Arc::new((0..self.of.len()).map(|j| self.kernel.of(at(i), at(j))).collect::<Vec<f64>>());
        self.kept.insert(i, r.clone());
        self.order.push_back(i);
        r
    }
}

/// One variable: its row of data, its side, its linear cost and its bound.
struct Variable { row: usize, side: f64, linear: f64, bound: f64 }

/// Minimise `a'Qa/2 + linear'a` with `side'a = 0` and `0 <= a <= bound`,
/// `Q_ij = side_i side_j K_ij`. Gives `a` and the constant of the decision.
fn solve(v: &[Variable], rows: &mut Rows, tolerance: f64) -> (Vec<f64>, f64) {
    const TINY: f64 = 1e-12;
    let n = v.len();
    let own: Vec<f64> = (0..rows.of.len()).map(|i| { let r = &rows.x[rows.of[i] * rows.p..(rows.of[i] + 1) * rows.p]; rows.kernel.of(r, r) }).collect();
    let mut a = vec![0.0; n];
    let mut slope: Vec<f64> = v.iter().map(|v| v.linear).collect();
    for _ in 0..(100 * n).max(10_000_000) {
        // the variable that breaks its condition most, on the side that may rise
        let (mut i, mut top) = (usize::MAX, f64::NEG_INFINITY);
        for t in 0..n {
            let free = if v[t].side > 0.0 { a[t] < v[t].bound } else { a[t] > 0.0 };
            if free && -v[t].side * slope[t] >= top { top = -v[t].side * slope[t]; i = t; }
        }
        if i == usize::MAX { break; }
        let ki = rows.row(v[i].row);
        // its partner: the one the pair gains most with
        let (mut j, mut low, mut most) = (usize::MAX, f64::INFINITY, 0.0);
        for t in 0..n {
            let free = if v[t].side > 0.0 { a[t] > 0.0 } else { a[t] < v[t].bound };
            if !free { continue; }
            let s = -v[t].side * slope[t];
            low = low.min(s);
            let gap = top - s;
            if gap > 0.0 {
                let bend = (own[v[i].row] + own[v[t].row] - 2.0 * ki[v[t].row]).max(TINY);
                let gain = gap * gap / bend;
                if gain >= most { most = gain; j = t; }
            }
        }
        if top - low < tolerance || j == usize::MAX { break; }
        let kj = rows.row(v[j].row);
        let bend = (own[v[i].row] + own[v[j].row] - 2.0 * ki[v[j].row]).max(TINY);
        let (was_i, was_j) = (a[i], a[j]);
        // along `side_i a_i + side_j a_j` constant, as far as the bounds let it
        let step = (-v[i].side * slope[i] + v[j].side * slope[j]) / bend;
        let room = |t: usize, up: bool| if up == (v[t].side > 0.0) { v[t].bound - a[t] } else { a[t] };
        let (ri, rj) = (room(i, true), room(j, false));
        let step = step.min(ri).min(rj);
        a[i] += v[i].side * step;
        a[j] -= v[j].side * step;
        // on a bound, exactly
        if step == ri { a[i] = if v[i].side > 0.0 { v[i].bound } else { 0.0 }; }
        if step == rj { a[j] = if v[j].side > 0.0 { 0.0 } else { v[j].bound }; }
        let (di, dj) = ((a[i] - was_i) * v[i].side, (a[j] - was_j) * v[j].side);
        for (s, t) in slope.iter_mut().zip(v) { *s += t.side * (di * ki[t.row] + dj * kj[t.row]); }
    }
    let (mut above, mut below, mut sum, mut free) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
    for t in 0..n {
        let s = v[t].side * slope[t];
        if a[t] >= v[t].bound { if v[t].side < 0.0 { above = above.min(s) } else { below = below.max(s) } }
        else if a[t] <= 0.0 { if v[t].side > 0.0 { above = above.min(s) } else { below = below.max(s) } }
        else { sum += s; free += 1; }
    }
    (a, if free > 0 { sum / free as f64 } else { (above + below) / 2.0 })
}

/// A machine: the rows that support it with their weights, and its constant.
struct Machine { weights: Vec<(usize, f64)>, rho: f64 }

struct Setting { kernel: Kernel, tolerance: f64, room: usize }

fn machine(x: &[f64], p: usize, of: &[usize], v: &[Variable], s: &Setting) -> Machine {
    let room = (s.room / (8 * of.len().max(1))).max(2);
    let (a, rho) = solve(v, &mut Rows { x, p, of, kernel: s.kernel, kept: HashMap::new(), order: VecDeque::new(), room }, s.tolerance);
    let mut w = vec![0.0; of.len()];
    for (v, a) in v.iter().zip(a) { w[v.row] += v.side * a; }
    Machine { weights: of.iter().copied().zip(w).filter(|w| w.1 != 0.0).collect(), rho }
}

/// The decision value of every machine for a row of data.
fn decide(row: &[f64], support: &[f64], weights: &Matrix, rho: &[f64], kernel: Kernel) -> Vec<f64> {
    let k: Vec<f64> = support.chunks_exact(row.len()).map(|s| kernel.of(s, row)).collect();
    rho.iter().enumerate().map(|(m, r)| weights.data[m * weights.nrow..(m + 1) * weights.nrow].iter().zip(&k).map(|(w, k)| w * k).sum::<f64>() - r).collect()
}

/// The class most machines choose; `order` is that of the pairs.
fn elect(d: &[f64], order: &[usize]) -> usize {
    let mut votes = vec![0.0; order.len()];
    for ((i, j), d) in pairs(order.len()).zip(d) { votes[if *d > 0.0 { i } else { j }] += 1.0; }
    order[winner(&votes)]
}

fn pairs(k: usize) -> impl Iterator<Item = (usize, usize)> { (0..k).flat_map(move |i| (i + 1..k).map(move |j| (i, j))) }

/// Middle and spread of each column: indicators, and columns that do not
/// vary, are left as they are.
fn scaling(cols: &[Vec<f64>], indicator: &[bool], on: bool) -> Vec<(f64, f64)> {
    cols.iter().zip(indicator).map(|(c, indicator)| {
        let (_, m, ss) = centred1_dense(c);
        let sd = (ss / (c.len() as f64 - 1.0)).sqrt();
        if on && !indicator && !(sd > 0.0) { na::warn("svm: a constant column cannot be scaled"); }
        if on && !indicator && sd > 0.0 { (m, sd) } else { (0.0, 1.0) }
    }).collect()
}

fn scaled(cols: &[Vec<f64>], by: &[(f64, f64)], rows: usize) -> Vec<f64> {
    (0..rows).flat_map(|i| cols.iter().zip(by).map(move |(c, (m, s))| (c[i] - m) / s)).collect()
}

const FORMALS: [&str; 19] = ["x", "y", "formula", "data", "scale", "type", "kernel", "degree", "gamma", "coef0", "cost", "class.weights", "cachesize", "tolerance", "epsilon", "shrinking", "probability", "na.action", "subset"];

/// `svm(formula, data, kernel = "radial", cost = 1, gamma = 1/ncol,
/// epsilon = 0.1, scale = TRUE)`, or `svm(x, y)`.
pub fn bi_svm(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("svm", a, &FORMALS)?;
    q.not_yet("svm", "probability")?;
    let l = learning("svm", a)?;
    if l.y.is_empty() { return refuse("svm: a response is needed; one-class machines are not available yet"); }
    let class = if q.value("type").is_some() { q.choice("type", &["C-classification", "eps-regression"])? == "C-classification" } else { l.y.labels().is_some() };
    let y = if class { l.y.as_levels() } else { l.y.as_numbers() };
    let (cols, names, indicator) = l.x.numeric(true);
    let (n, p) = (l.x.rows, cols.len());
    let number = |k: &str, or: f64| -> Result<f64, R2Err> { Ok(q.number(k)?.unwrap_or(or)) };
    let kernel = Kernel { kind: q.choice("kernel", &KERNELS)?, gamma: number("gamma", 1.0 / p as f64)?, coef0: number("coef0", 0.0)?, degree: number("degree", 3.0)? };
    let (cost, epsilon) = (number("cost", 1.0)?, number("epsilon", 0.1)?);
    if !(cost > 0.0) || !(epsilon >= 0.0) { return refuse("svm: 'cost' must be over 0 and 'epsilon' 0 or more"); }
    let setting = Setting { kernel, tolerance: number("tolerance", 0.001)?.max(1e-12), room: (number("cachesize", 40.0)?.max(1.0) * 1e6) as usize };
    let scale = q.flag("scale", true);
    let by = scaling(&cols, &indicator, scale);
    let x = scaled(&cols, &by, n);

    let (machines, order, y_by): (Vec<Machine>, Vec<usize>, (f64, f64)) = match &y {
        Column::Levels { codes, labels, .. } => {
            if labels.len() < 2 { return refuse("svm: the response needs two classes or more"); }
            let mut each = vec![cost; labels.len()];
            if let Some(w) = q.value("class.weights") {
                let RVal::Numeric(_, at) = w else { return refuse("svm: 'class.weights' must be numbers named by class") };
                for (name, v) in at.names.iter().flatten().zip(q.reals("class.weights")?) {
                    match labels.iter().position(|l| l == name) { Some(c) => each[c] = cost * na::to_cell(v), None => return refuse(format!("svm: no class is called '{name}'")) }
                }
            }
            // classes in the order they are first met
            let mut order: Vec<usize> = Vec::new();
            for c in codes { if !order.contains(&(*c as usize)) { order.push(*c as usize); } }
            let pair: Vec<(usize, usize)> = pairs(order.len()).map(|(i, j)| (order[i], order[j])).collect();
            let fit = |m: usize| {
                let of: Vec<usize> = [pair[m].0, pair[m].1].iter().flat_map(|c| (0..n).filter(move |&i| codes[i] as usize == *c)).collect();
                let v: Vec<Variable> = of.iter().enumerate().map(|(row, &i)| { let first = codes[i] as usize == pair[m].0; Variable { row, side: if first { 1.0 } else { -1.0 }, linear: -1.0, bound: each[codes[i] as usize] } }).collect();
                machine(&x, p, &of, &v, &setting)
            };
            (r2_kernel::par_for(r2_oracle::Op::KFoldCV, pair.len(), fit), order, (0.0, 1.0))
        }
        Column::Number(y) => {
            let y_by = scaling(std::slice::from_ref(y), &[false], scale)[0];
            let of: Vec<usize> = (0..n).collect();
            // a weight above and a weight below for each row
            let v: Vec<Variable> = [1.0, -1.0].iter().flat_map(|&side| y.iter().enumerate().map(move |(row, y)| Variable { row, side, linear: epsilon - side * (y - y_by.0) / y_by.1, bound: cost })).collect();
            (vec![machine(&x, p, &of, &v, &setting)], Vec::new(), y_by)
        }
    };

    let mut index: Vec<usize> = machines.iter().flat_map(|m| m.weights.iter().map(|w| w.0)).collect();
    index.sort_unstable();
    index.dedup();
    if let Column::Levels { codes, .. } = &y { index.sort_by_key(|&i| order.iter().position(|c| *c == codes[i] as usize)); }
    let place: HashMap<usize, usize> = index.iter().enumerate().map(|(k, i)| (*i, k)).collect();
    let mut weights = Matrix::new(vec![0.0; index.len() * machines.len()], index.len(), machines.len());
    for (m, one) in machines.iter().enumerate() { for (i, w) in &one.weights { weights.data[m * index.len() + place[i]] = *w; } }
    let rho: Vec<f64> = machines.iter().map(|m| m.rho).collect();
    let support: Vec<f64> = index.iter().flat_map(|&i| x[i * p..(i + 1) * p].iter().copied()).collect();
    let by_class: Vec<usize> = match &y { Column::Levels { codes, .. } => order.iter().map(|c| index.iter().filter(|&&i| codes[i] as usize == *c).count()).collect(), _ => vec![index.len()] };

    let call = call_of(a, &q, "svm", &FORMALS);
    let kind = if class { "C-classification" } else { "eps-regression" };
    soutln!("\nCall:\n{call}\n\n\nParameters:\n   SVM-Type:  {kind} \n SVM-Kernel:  {} \n       cost:  {} ", kernel.kind, fmt_num(cost));
    if kernel.kind == "polynomial" { soutln!("     degree:  {} ", fmt_num(kernel.degree)); }
    if !class { soutln!("      gamma:  {} ", fmt_num(kernel.gamma)); }
    if matches!(kernel.kind, "polynomial" | "sigmoid") { soutln!("     coef.0:  {} ", fmt_num(kernel.coef0)); }
    if !class { soutln!("    epsilon:  {} ", fmt_num(epsilon)); }
    soutln!("\n\nNumber of Support Vectors:  {}\n", index.len());

    let labels = y.labels();
    let mut sv = Matrix::new((0..p).flat_map(|j| support.iter().skip(j).step_by(p.max(1)).copied()).collect(), index.len(), p);
    sv.col_names = Some(names.iter().map(|n| Arc::from(n.as_str())).collect());
    sv.row_names = Some(index.iter().map(|i| Arc::from((i + 1).to_string())).collect());
    let mut parts = vec![("call", word(&call)), ("type", word(kind)), ("kernel", word(kernel.kind)), ("cost", numbers(&[cost])), ("degree", numbers(&[kernel.degree])), ("gamma", numbers(&[kernel.gamma])), ("coef0", numbers(&[kernel.coef0])),
        ("epsilon", numbers(&[epsilon])), ("tot.nSV", integers([index.len()].into_iter())), ("nSV", integers(by_class.into_iter())), ("SV", RVal::Matrix(sv)), ("index", integers(index.iter().map(|i| i + 1))),
        ("coefs", RVal::Matrix(weights)), ("rho", numbers(&rho)), ("levels", labels.map_or(RVal::Null, words)), (".classes", integers(order.iter().copied())),
        (".middle", numbers(&by.iter().chain([&y_by]).map(|b| b.0).collect::<Vec<_>>())), (".spread", numbers(&by.iter().chain([&y_by]).map(|b| b.1).collect::<Vec<_>>())), (".features", l.x.frame())];
    let machine = Fitted::read(&parts)?;
    parts.push(("fitted", machine.answer(&machine.decisions(&l.x))));
    Ok(object("svm", parts))
}

/// What a prediction needs of a fit.
struct Fitted { kernel: Kernel, support: Vec<f64>, weights: Matrix, rho: Vec<f64>, order: Vec<usize>, labels: Option<Vec<Arc<str>>>, by: Vec<(f64, f64)> }

impl Fitted {
    fn read(parts: &[(&str, RVal)]) -> Result<Fitted, R2Err> {
        let get = |k: &str| parts.iter().find(|p| p.0 == k).map(|p| &p.1);
        let list = |k: &str| -> Result<Vec<f64>, R2Err> { match get(k) { Some(v) => Ok(v.as_reals()?.into_iter().map(na::to_cell).collect()), None => refuse(format!("the object has no '{k}'")) } };
        let kind = KERNELS.iter().find(|k| matches!(get("kernel"), Some(RVal::Character(s, _)) if s.first().and_then(|s| s.as_deref()) == Some(**k))).copied().unwrap_or("radial");
        let (Some(RVal::Matrix(sv)), Some(RVal::Matrix(weights))) = (get("SV"), get("coefs")) else { return refuse("predict: the machine has no support vectors") };
        Ok(Fitted {
            kernel: Kernel { kind, gamma: list("gamma")?[0], coef0: list("coef0")?[0], degree: list("degree")?[0] },
            support: (0..sv.nrow).flat_map(|i| (0..sv.ncol).map(move |j| sv.get(i, j))).collect(),
            weights: weights.clone(), rho: list("rho")?, order: list(".classes")?.into_iter().map(|c| c as usize).collect(),
            labels: match get("levels") { Some(RVal::Character(l, _)) => Some(l.iter().flatten().cloned().collect()), _ => None },
            by: list(".middle")?.into_iter().zip(list(".spread")?).collect(),
        })
    }
    fn decisions(&self, x: &Features) -> Vec<Option<Vec<f64>>> {
        let (cols, ..) = x.numeric(true);
        let (p, rows) = (cols.len(), scaled(&cols, &self.by, x.rows));
        crate::trees::each_row(x, self.weights.nrow.max(1), |i| decide(&rows[i * p..(i + 1) * p], &self.support, &self.weights, &self.rho, self.kernel))
    }
    fn answer(&self, d: &[Option<Vec<f64>>]) -> RVal {
        let (middle, spread) = self.by[self.by.len() - 1];
        let one = |d: &Vec<f64>| if self.labels.is_some() { elect(d, &self.order) as f64 } else { d[0] * spread + middle };
        classes(&d.iter().map(|d| d.as_ref().map(one)).collect::<Vec<_>>(), self.labels.as_deref())
    }
}

/// `predict(machine, newdata, type)`: classes or numbers; "decision" the
/// decision values, a column for each pair of classes.
pub(crate) fn predict(fit: &TypeInstance, newdata: Option<&RVal>, q: &Input) -> Result<RVal, R2Err> {
    let by_decision = q.choice("type", &["response", "class", "decision"])? == "decision";
    let Some(newdata) = newdata else { return if by_decision { refuse("predict: type = \"decision\" needs 'newdata'") } else { field(fit, "fitted") } };
    let parts: Vec<(&str, RVal)> = fit.fields.iter().map(|(k, v)| (k.as_ref(), v.clone())).collect();
    let m = Fitted::read(&parts)?;
    let d = m.decisions(&Features::from_frame(&field(fit, ".features")?).like("predict", newdata)?);
    if !by_decision { return Ok(m.answer(&d)); }
    let heads: Vec<String> = match levels_of(fit) { Some(l) => pairs(m.order.len()).map(|(i, j)| format!("{}/{}", l[m.order[i]], l[m.order[j]])).collect(), None => vec!["decision".into()] };
    Ok(matrix((0..heads.len()).flat_map(|c| d.iter().map(move |d| d.as_ref().map_or(na::NA_CELL, |d| d[c]))).collect(), d.len(), None, &heads))
}
