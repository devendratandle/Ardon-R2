//! Tests on an unreplicated complete block design, one value per group in
//! every block: `friedman.test` and `quade.test`.

use super::input::{refuse, Input};
use super::k_samples::chi_squared;
use super::report::{one, HTest};
use super::wilcox::midranks;
use super::*;
use r2_types::{na, EvalArg, Factor, R2Err, RVal};

/// The values block by block, blocks with a missing value left out; the
/// number of groups; and what the data are called.
fn blocks(fname: &str, a: &[EvalArg]) -> Result<(Vec<Vec<f64>>, usize, String), R2Err> {
    let q = Input::read(fname, a, &["y", "groups", "blocks", "..."])?;
    let complete = |rows: Vec<Vec<f64>>| rows.into_iter().filter(|r| r.iter().all(|v| !v.is_nan())).collect::<Vec<_>>();
    if let Some(RVal::Matrix(m)) = q.value("y") {
        let rows = (0..m.nrow).map(|r| (0..m.ncol).map(|c| m.data[c * m.nrow + r]).collect()).collect();
        return Ok((complete(rows), m.ncol, q.text("y")));
    }
    let y = q.reals("y")?;
    let factor = |v: Option<&RVal>| v.and_then(Factor::from_values).map(|f| f.drop_unused());
    let (Some(g), Some(b)) = (factor(q.formula_group().or_else(|| q.value("groups"))), factor(q.formula_block().or_else(|| q.value("blocks")))) else {
        return refuse(format!("{fname}: give a matrix, or 'y' with 'groups' and 'blocks'"));
    };
    if g.codes.len() != y.len() || b.codes.len() != y.len() { return refuse("'y', 'groups' and 'blocks' must have the same length"); }
    let k = g.levels.len();
    let mut cells: Vec<Vec<Option<f64>>> = vec![vec![None; k]; b.levels.len()];
    for ((v, g), b) in y.iter().zip(&g.codes).zip(&b.codes) {
        let (Some(g), Some(b)) = (g, b) else { return refuse("NAs are not allowed in 'groups' or 'blocks'") };
        if cells[*b as usize][*g as usize].replace(na::to_cell(*v)).is_some() { return refuse("not an unreplicated complete block design"); }
    }
    let rows = cells.into_iter().map(|r| r.into_iter().collect::<Option<Vec<f64>>>()).collect::<Option<Vec<_>>>();
    let Some(rows) = rows else { return refuse("not an unreplicated complete block design") };
    let data = q.data_name(|| format!("{}, {} and {}", q.text("y"), q.text("groups"), q.text("blocks")));
    Ok((complete(rows), k, data))
}

fn column_sums(rows: &[Vec<f64>], k: usize) -> Vec<f64> { (0..k).map(|c| rows.iter().map(|r| r[c]).sum()).collect() }

/// `friedman.test(y, groups, blocks)`: rank sums within blocks.
pub fn bi_friedman_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (rows, k, data) = blocks("friedman.test", a)?;
    let ranked: Vec<_> = rows.iter().map(|r| midranks(r)).collect();
    let (n, kf) = (rows.len() as f64, k as f64);
    let ties: f64 = ranked.iter().flat_map(|r| &r.1).map(|t| t * t * t - t).sum();
    let ranks: Vec<Vec<f64>> = ranked.into_iter().map(|r| r.0).collect();
    let off: f64 = column_sums(&ranks, k).iter().map(|s| (s - n * (kf + 1.0) / 2.0).powi(2)).sum();
    let r = chi_squared("Friedman chi-squared", 12.0 * off / (n * kf * (kf + 1.0) - ties / (kf - 1.0)), kf - 1.0);
    Ok(HTest { method: "Friedman rank sum test".into(), data, ..r }.finish())
}

/// `quade.test(y, groups, blocks)`: ranks within blocks, weighted by the rank
/// of each block's range.
pub fn bi_quade_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (rows, k, data) = blocks("quade.test", a)?;
    let (b, kf) = (rows.len() as f64, k as f64);
    let range = |r: &Vec<f64>| r.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v)) - r.iter().fold(f64::INFINITY, |m, v| m.min(*v));
    let weight = midranks(&rows.iter().map(range).collect::<Vec<_>>()).0;
    let s: Vec<Vec<f64>> = rows.iter().zip(&weight)
        .map(|(r, q)| midranks(r).0.into_iter().map(|r| q * (r - (kf + 1.0) / 2.0)).collect()).collect();
    let all: f64 = s.iter().flatten().map(|v| v * v).sum();
    let between = column_sums(&s, k).iter().map(|v| v * v).sum::<f64>() / b;
    let (f, df, p) = if all == between {
        // every block ranks the groups alike
        let orders: f64 = (1..=k).map(|v| v as f64).product();
        (f64::NAN, (na::NA_CELL, na::NA_CELL), orders.powf(1.0 - b))
    } else {
        let (f, df) = ((b - 1.0) * between / (all - between), (kf - 1.0, (b - 1.0) * (kf - 1.0)));
        (f, df, f_sf(f, df.0, df.1))
    };
    Ok(HTest {
        statistic: one("Quade F", f), parameter: vec![("num df".into(), df.0), ("denom df".into(), df.1)], p,
        method: "Quade test".into(), data, ..Default::default()
    }.finish())
}
