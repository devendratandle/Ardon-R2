//! Clustering by distances: `dist`, `as.dist`, `hclust`, `cutree`,
//! `cophenetic`, and the lines of a dendrogram.

pub mod agglomerate;
pub mod distances;

use agglomerate::{agglomerate, cut, members, LINKAGES};
use distances::{distances, Metric, METRICS};
use r2_stats::htest::input::{refuse, Input};
use r2_stats::htest::object;
use r2_types::{na, numeric_matrix as matrix_of, Attrs, EvalArg, Matrix, R2Err, RVal, TypeInstance};
use std::sync::Arc;

type Names = Option<Vec<Arc<str>>>;

fn text(s: &str) -> RVal { RVal::Character(vec![Some(Arc::from(s))].into(), Attrs::default()) }
fn logical(b: bool) -> RVal { RVal::Logical(vec![Some(b)].into(), Attrs::default()) }
fn numbers(v: &[f64]) -> RVal { RVal::Numeric(na::from_cells(v).into(), Attrs::default()) }
fn integers(v: impl Iterator<Item = usize>, names: Names) -> RVal {
    RVal::Integer(v.map(|i| Some(i as i32)).collect(), Attrs { names, ..Default::default() })
}
fn words(v: &[Arc<str>]) -> RVal { RVal::Character(v.iter().cloned().map(Some).collect(), Attrs::default()) }


/// A `dist` object of `n` items.
fn dist_object(d: &[f64], n: usize, labels: &Names, diag: bool, upper: bool, more: Vec<(&str, RVal)>) -> RVal {
    let mut at = Attrs { class: Some(Arc::from("dist")), ..Default::default() };
    let mut set = |k: &str, v: RVal| { at.custom.insert(Arc::from(k), v); };
    set("Size", integers(std::iter::once(n), None));
    if let Some(l) = labels { set("Labels", words(l)); }
    set("Diag", logical(diag));
    set("Upper", logical(upper));
    for (k, v) in more { set(k, v); }
    RVal::Numeric(na::from_cells(d).into(), at)
}

/// The distances, number of items and labels of a `dist` object.
fn read_dist(fname: &str, v: Option<&RVal>) -> Result<(Vec<f64>, usize, Names, Option<RVal>), R2Err> {
    let Some(v @ (RVal::Numeric(_, at) | RVal::Integer(_, at))) = v else { return refuse(format!("{fname}: needs distances, as dist() makes them")) };
    let n = match at.custom.get("Size") { Some(s) => s.scalar_f64()?.unwrap_or(0.0) as usize, None => return refuse(format!("{fname}: invalid dissimilarities; use dist() or as.dist() first")) };
    let labels = match at.custom.get("Labels") { Some(RVal::Character(l, _)) => Some(l.iter().flatten().cloned().collect()), _ => None };
    let d: Vec<f64> = v.as_reals()?.into_iter().map(na::to_cell).collect();
    if d.len() != n * n.saturating_sub(1) / 2 { return refuse(format!("{fname}: dissimilarities of improper length")); }
    Ok((d, n, labels, at.custom.get("method").cloned()))
}

/// `dist(x, method = "euclidean", diag = FALSE, upper = FALSE, p = 2)`.
pub fn bi_dist(a: &[EvalArg]) -> Result<RVal, R2Err> {
    const FORMALS: [&str; 5] = ["x", "method", "diag", "upper", "p"];
    let q = Input::read("dist", a, &FORMALS)?;
    let Some(x) = q.value("x") else { return refuse("argument \"x\" is missing, with no default") };
    let method = q.choice("method", &METRICS)?;
    let p = q.number("p")?.unwrap_or(2.0);
    if method == "minkowski" && !(p > 0.0 && p.is_finite()) { return refuse("distance(): invalid p"); }
    let m = matrix_of(x)?;
    let mut more = vec![("method", text(method)), ("call", text(&q.call("dist", &FORMALS)))];
    if method == "minkowski" { more.push(("p", numbers(&[p]))); }
    Ok(dist_object(&distances(&m, Metric::named(method, p)), m.nrow, &m.row_names, q.flag("diag", false), q.flag("upper", false), more))
}

/// `as.dist(m, diag = FALSE, upper = FALSE)`: the lower triangle of a square matrix.
pub fn bi_as_dist(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("as.dist", a, &["m", "diag", "upper"])?;
    let Some(v) = q.value("m") else { return refuse("argument \"m\" is missing, with no default") };
    if read_dist("as.dist", Some(v)).is_ok() { return Ok(v.clone()); }
    let m = matrix_of(v)?;
    if m.nrow != m.ncol { return refuse("as.dist: 'm' must be a square matrix"); }
    let d: Vec<f64> = (0..m.ncol).flat_map(|j| m.data[j * m.nrow + j + 1..(j + 1) * m.nrow].iter().copied()).collect();
    let labels = m.row_names.clone().or_else(|| m.col_names.clone());
    Ok(dist_object(&d, m.nrow, &labels, q.flag("diag", false), q.flag("upper", false), vec![]))
}

/// `hclust(d, method = "complete", members = NULL)`.
pub fn bi_hclust(a: &[EvalArg]) -> Result<RVal, R2Err> {
    const FORMALS: [&str; 3] = ["d", "method", "members"];
    let q = Input::read("hclust", a, &FORMALS)?;
    let words_: Vec<&'static str> = ["complete"].into_iter().chain(LINKAGES.iter().map(|l| l.0)).collect();
    let given = match q.value("method") { Some(RVal::Character(s, _)) => s.first().cloned().flatten(), _ => None };
    // "ward" was R's name for ward.D
    let method = if given.as_deref() == Some("ward") { "ward.D" } else { q.choice("method", &words_)? };
    let linkage = LINKAGES.iter().find(|l| l.0 == method).map_or(agglomerate::Linkage::Complete, |l| l.1);
    let (d, n, labels, dist_method) = read_dist("hclust", q.value("d"))?;
    if n < 2 { return refuse("must have n >= 2 objects to cluster"); }
    if d.iter().any(|v| !v.is_finite()) { return refuse("hclust: the distances have missing or infinite values"); }
    let size = match q.value("members") { Some(v) => v.as_reals()?.into_iter().map(na::to_cell).collect(), None => vec![1.0; n] };
    if size.len() != n { return refuse("invalid length of members"); }
    let t = agglomerate(n, d, size, linkage);
    let call = q.call("hclust", &FORMALS);
    soutln!("\nCall:\n{call}\n\nCluster method   : {method} ");
    if let Some(RVal::Character(m, _)) = &dist_method { soutln!("Distance         : {} ", m.first().cloned().flatten().unwrap_or_default()); }
    soutln!("Number of objects: {n} \n");
    let merge = Matrix::new(t.merge.iter().map(|m| m.0 as f64).chain(t.merge.iter().map(|m| m.1 as f64)).collect(), n - 1, 2);
    Ok(object("hclust", vec![("merge", RVal::Matrix(merge)), ("height", numbers(&t.height)), ("order", integers(t.order.iter().copied(), None)),
        ("labels", labels.as_deref().map_or(RVal::Null, words)), ("method", text(method)), ("call", text(&call)), ("dist.method", dist_method.unwrap_or(RVal::Null))]))
}

/// The parts of an `hclust` result.
struct Read { merge: Vec<(i64, i64)>, height: Vec<f64>, order: Vec<usize>, labels: Names }

fn read_tree(fname: &str, v: Option<&RVal>) -> Result<Read, R2Err> {
    let field = |k: &str| match v {
        Some(RVal::TypeInstance(i)) => i.fields.get(k).cloned(),
        Some(RVal::List(items, _)) => items.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|x| x.1.clone()),
        _ => None,
    };
    let (Some(m), Some(h)) = (field("merge"), field("height")) else { return refuse(format!("{fname}: needs a tree, as hclust() makes it")) };
    let (m, height) = (matrix_of(&m)?, h.as_reals()?.into_iter().map(na::to_cell).collect());
    let merge: Vec<(i64, i64)> = (0..m.nrow).map(|i| (m.get(i, 0) as i64, m.get(i, 1) as i64)).collect();
    if merge.iter().enumerate().any(|(s, &(a, b))| [a, b].iter().any(|&t| t == 0 || t > s as i64 || t < -(m.nrow as i64) - 1)) { return refuse(format!("{fname}: invalid 'merge' component")); }
    let order = match field("order") { Some(o) => o.as_reals()?.into_iter().map(|v| na::to_cell(v) as usize).collect(), None => Vec::new() };
    let labels = match field("labels") { Some(RVal::Character(l, _)) => Some(l.iter().flatten().cloned().collect()), _ => None };
    Ok(Read { merge, height, order, labels })
}

/// `cutree(tree, k = NULL, h = NULL)`: clusters by number, or by height.
pub fn bi_cutree(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("cutree", a, &["tree", "k", "h"])?;
    let t = read_tree("cutree", q.value("tree"))?;
    let n = t.merge.len() + 1;
    let (k, heads): (Vec<usize>, Vec<f64>) = match (q.value("k"), q.value("h")) {
        (Some(_), _) => { let k: Vec<f64> = q.reals("k")?.into_iter().map(na::to_cell).collect(); (k.iter().map(|v| *v as usize).collect(), k) }
        (None, Some(_)) => {
            if t.height.windows(2).any(|w| w[1] < w[0]) { return refuse("the 'height' component of 'tree' is not sorted (increasingly)"); }
            let h: Vec<f64> = q.reals("h")?.into_iter().map(na::to_cell).collect();
            (h.iter().map(|h| n - t.height.iter().take_while(|v| *v <= h).count()).collect(), h)
        }
        _ => return refuse("either 'k' or 'h' must be specified"),
    };
    if k.iter().any(|k| *k < 1 || *k > n) { return refuse(format!("elements of 'k' must be between 1 and {n}")); }
    if let [k] = k[..] { return Ok(integers(cut(&t.merge, k).into_iter(), t.labels)); }
    let mut m = Matrix::new(k.iter().flat_map(|k| cut(&t.merge, *k)).map(|c| c as f64).collect(), n, k.len());
    m.row_names = t.labels;
    m.col_names = Some(heads.iter().map(|h| Arc::from(r2_types::fmt_num(*h))).collect());
    Ok(RVal::Matrix(m))
}

/// `cophenetic(x)`: the height at which each pair joins, as distances.
pub fn bi_cophenetic(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("cophenetic", a, &["x"])?;
    let t = read_tree("cophenetic", q.value("x"))?;
    let n = t.merge.len() + 1;
    let mut d = vec![0.0; n * (n - 1) / 2];
    for ((a, b), h) in members(&t.merge).iter().zip(&t.height) {
        for &i in a { for &j in b { let (i, j) = (i.min(j), i.max(j)); d[i * (2 * n - i - 1) / 2 + j - i - 1] = *h; } }
    }
    Ok(dist_object(&d, n, &t.labels, false, false, vec![]))
}

/// A dendrogram: its lines (NaN lifts the pen), and where each leaf's label
/// goes.
pub struct Drawing { pub x: Vec<f64>, pub y: Vec<f64>, pub leaves: Vec<(f64, f64, String)> }

/// The drawing of an `hclust` tree; leaves hang `hang` of the height below
/// their merge, or reach 0 when it is negative.
pub fn dendrogram(tree: &TypeInstance, hang: f64) -> Result<Drawing, R2Err> {
    let t = read_tree("plot", Some(&RVal::TypeInstance(tree.clone())))?;
    let n = t.merge.len() + 1;
    let mut place = vec![0.0; n];
    for (i, o) in t.order.iter().enumerate() { if let Some(p) = place.get_mut(o.wrapping_sub(1)) { *p = i as f64 + 1.0; } }
    let (top, low) = (t.height.iter().copied().fold(0.0, f64::max), t.height.iter().copied().fold(f64::INFINITY, f64::min));
    let drop = hang * (top - low.min(0.0));
    let mut d = Drawing { x: Vec::new(), y: Vec::new(), leaves: Vec::new() };
    let mut middle: Vec<f64> = Vec::new();
    for (&(a, b), &h) in t.merge.iter().zip(&t.height) {
        let mut end = |m: i64| if m > 0 { (middle[m as usize - 1], t.height[m as usize - 1]) } else {
            let i = (-m) as usize - 1;
            let foot = if hang < 0.0 { 0.0 } else { h - drop };
            d.leaves.push((place[i], foot, t.labels.as_ref().map_or((i + 1).to_string(), |l| l[i].to_string())));
            (place[i], foot)
        };
        let ((x1, y1), (x2, y2)) = (end(a), end(b));
        d.x.extend([x1, x1, x2, x2, na::NA_CELL]);
        d.y.extend([y1, h, h, y2, na::NA_CELL]);
        middle.push((x1 + x2) / 2.0);
    }
    Ok(d)
}

/// The boxes round `k` clusters of a drawn tree, from left to right:
/// left, right and top.
pub fn boxes(tree: &RVal, k: usize) -> Result<Vec<(f64, f64, f64)>, R2Err> {
    let t = read_tree("rect.hclust", Some(tree))?;
    let n = t.merge.len() + 1;
    if k < 2 || k > n { return refuse(format!("k must be between 2 and {n}")); }
    let top = (t.height[n - k] + if n > k { t.height[n - k - 1] } else { 0.0 }) / 2.0;
    let cluster = cut(&t.merge, k);
    let mut out: Vec<(f64, f64, f64)> = Vec::new();
    let mut last = 0;
    for (i, &o) in t.order.iter().enumerate() {
        let c = cluster[o - 1];
        if c != last { out.push((i as f64 + 0.66, 0.0, top)); last = c; }
        if let Some(b) = out.last_mut() { b.1 = i as f64 + 1.33; }
    }
    Ok(out)
}
