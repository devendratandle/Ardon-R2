//! `chisq.test`, and the tables of counts it shares with `fisher.test` and
//! `mcnemar.test`.

use super::input::{refuse, Input};
use super::k_samples::chi_squared;
use super::report::HTest;
use super::*;
use r2_types::shape_of;
use r2_types::{na, EvalArg, Factor, Matrix, R2Err, RVal};

/// A two-way table as column-major counts: a numeric matrix, or a vector
/// with a two-element `dim` (what `table(a, b)` returns). Like R, a table
/// with one row or one column is left to the goodness-of-fit path.
pub(super) fn two_way_counts(v: &RVal) -> Option<(Vec<f64>, usize, usize)> {
    let (data, nr, nc) = match v {
        RVal::Matrix(m) => (m.data.to_vec(), m.nrow, m.ncol),
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) => match at.dim.as_deref() {
            Some(&[r, c]) => (v.as_reals().ok()?.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect(), r, c),
            _ => return None,
        },
        _ => return None,
    };
    (nr > 1 && nc > 1 && data.len() == nr * nc).then_some((data, nr, nc))
}

/// `chisq.test(x, y)`: R's `table(factor(x[ok]), factor(y[ok]))` — pairs
/// with an NA dropped, then levels nobody uses.
pub(super) fn cross_counts(x: &RVal, y: &RVal) -> Result<(Vec<f64>, usize, usize), R2Err> {
    let (Some(fx), Some(fy)) = (Factor::from_values(x), Factor::from_values(y)) else {
        return Err(runtime_err("chisq.test: 'x' and 'y' must be vectors or factors".into()));
    };
    if fx.codes.len() != fy.codes.len() {
        return Err(runtime_err("'x' and 'y' must have the same length".into()));
    }
    let (lr, lc) = (fx.levels.len(), fy.levels.len());
    let mut t = vec![0.0; lr * lc];
    for (r, c) in fx.codes.iter().zip(&fy.codes) {
        if let (Some(r), Some(c)) = (r, c) { t[*c as usize * lr + *r as usize] += 1.0; }
    }
    let rows: Vec<usize> = (0..lr).filter(|&r| (0..lc).any(|c| t[c * lr + r] > 0.0)).collect();
    let cols: Vec<usize> = (0..lc).filter(|&c| (0..lr).any(|r| t[c * lr + r] > 0.0)).collect();
    if rows.len() < 2 || cols.len() < 2 {
        return Err(runtime_err("'x' and 'y' must have at least 2 levels".into()));
    }
    let kept = cols.iter().flat_map(|&c| rows.iter().map(|&r| t[c * lr + r]).collect::<Vec<_>>()).collect();
    Ok((kept, rows.len(), cols.len()))
}

/// A count is a known number, not below 0. R refuses a table with any other
/// entry; dropping it would test another table.
pub(super) fn check_counts(v: &[f64]) -> Result<(), R2Err> {
    if v.iter().all(|c| c.is_finite() && *c >= 0.0) { return Ok(()); }
    Err(runtime_err("all entries of 'x' must be nonnegative and finite".into()))
}

/// The dimnames of a two-way table, or of the table two factors make.
fn table_names(x: &RVal, y: Option<&RVal>) -> [Option<Vec<Arc<str>>>; 2] {
    match (shape_of(x), y) {
        (Some(s), _) => [s.rows, s.cols],
        (None, Some(y)) => {
            // the levels that `cross_counts` keeps
            let (Some(f), Some(g)) = (Factor::from_values(x), Factor::from_values(y)) else { return [None, None] };
            let both = |a: &Factor, b: &Factor| Factor {
                codes: a.codes.iter().zip(&b.codes).map(|(a, b)| b.and(*a)).collect(), levels: a.levels.clone(), ordered: false, contrasts: None }.drop_unused();
            [Some(both(&f, &g).levels.to_vec()), Some(both(&g, &f).levels.to_vec())]
        }
        _ => [None, None],
    }
}

/// `chisq.test(x, y, correct = TRUE, p, rescale.p = FALSE)`.
pub fn bi_chisq_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("chisq.test", a, &["x", "y", "correct", "p", "rescale.p", "simulate.p.value", "B"])?;
    q.not_yet("chisq.test", "simulate.p.value")?;
    let Some(x) = q.value("x") else { return refuse("argument \"x\" is missing, with no default") };
    let y = q.value("y");
    let (table, data) = match (two_way_counts(x), y) {
        (Some(t), _) => (Some(t), q.text("x")),
        (None, Some(y)) => (Some(cross_counts(x, y)?), q.pair_name("x", "y")),
        _ => (None, q.text("x")),
    };
    // observed counts, expected ones, and the variance of their difference
    let (obs, expected, var, df, method, shape): (Vec<f64>, Vec<f64>, Vec<f64>, _, _, _) = match table {
        Some((obs, nr, nc)) => {
            check_counts(&obs)?;
            let n: f64 = obs.iter().sum();
            let row: Vec<f64> = (0..nr).map(|r| obs.iter().skip(r).step_by(nr).sum()).collect();
            let col: Vec<f64> = obs.chunks(nr).map(|c| c.iter().sum()).collect();
            let each = |f: &dyn Fn(f64, f64) -> f64| col.iter().flat_map(|c| row.iter().map(|r| f(*r, *c)).collect::<Vec<_>>()).collect::<Vec<f64>>();
            let expected = each(&|r, c| r * c / n);
            let var = each(&|r, c| c * r * (n - r) * (n - c) / (n * n * n));
            (obs, expected, var, ((nr - 1) * (nc - 1)) as f64, "Pearson's Chi-squared test", Some((nr, nc)))
        }
        None => {
            let obs: Vec<f64> = x.as_reals()?.into_iter().map(na::to_cell).collect();
            check_counts(&obs)?;
            if obs.len() < 2 { return refuse("'x' must at least have 2 elements"); }
            let n: f64 = obs.iter().sum();
            let k = obs.len() as f64;
            let mut p = match q.value("p") { Some(p) => p.as_reals()?.into_iter().map(na::to_cell).collect(), None => vec![1.0 / k; obs.len()] };
            if p.len() != obs.len() { return refuse("'x' and 'p' must have the same number of elements"); }
            if p.iter().any(|p| p.is_nan() || *p < 0.0) { return refuse("probabilities must be non-negative."); }
            let total: f64 = p.iter().sum();
            if (total - 1.0).abs() > f64::EPSILON.sqrt() {
                if !q.flag("rescale.p", false) { return refuse("probabilities must sum to 1."); }
                for p in &mut p { *p /= total; }
            }
            let (expected, var) = p.iter().map(|p| (n * p, n * p * (1.0 - p))).unzip();
            (obs, expected, var, k - 1.0, "Chi-squared test for given probabilities", None)
        }
    };
    if obs.iter().sum::<f64>() == 0.0 { return refuse("at least one entry of 'x' must be positive"); }
    // Yates' half, for a 2 x 2 table only: every difference there is the same
    let corrected = shape == Some((2, 2)) && q.flag("correct", true);
    let yates = if corrected { obs.iter().zip(&expected).fold(0.5f64, |m, (o, e)| m.min((o - e).abs())) } else { 0.0 };
    let stat: f64 = obs.iter().zip(&expected).map(|(o, e)| ((o - e).abs() - yates).powi(2) / e).sum();
    if expected.iter().any(|e| *e < 5.0) { na::warn("Chi-squared approximation may be incorrect"); }

    let names = table_names(x, y);
    let shaped = |v: Vec<f64>| match (shape, x) {
        (Some((nr, nc)), _) => { let mut m = Matrix::new(v, nr, nc); [m.row_names, m.col_names] = names.clone(); RVal::Matrix(m) }
        (None, RVal::Numeric(_, at) | RVal::Integer(_, at)) =>
            RVal::Numeric(na::from_cells(&v).into(), Attrs { names: at.names.clone(), ..Default::default() }),
        _ => rnums(&v),
    };
    let over = |v: &[f64]| obs.iter().zip(&expected).zip(v).map(|((o, e), v)| (o - e) / v.sqrt()).collect::<Vec<f64>>();
    let extra = vec![("residuals", shaped(over(&expected))), ("stdres", shaped(over(&var))), ("observed", shaped(obs.clone())), ("expected", shaped(expected.clone()))];
    Ok(HTest {
        method: format!("{method}{}", if corrected { " with Yates' continuity correction" } else { "" }), data, extra, order: &ORDER,
        ..chi_squared("X-squared", stat, df)
    }.finish())
}
const ORDER: [&str; 9] = ["statistic", "parameter", "p.value", "method", "data.name", "observed", "expected", "residuals", "stdres"];
