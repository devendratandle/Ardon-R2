//! `fisher.test`: the exact test of a table with its margins fixed. A 2 x 2
//! table also has an odds ratio (`odds.rs`); a larger one is counted out
//! column by column.

use super::input::{refuse, Input};
use super::odds::Tilted;
use super::report::HTest;
use super::tables::{check_counts, cross_counts, two_way_counts};
use r2_kernel::smath;
use r2_types::{EvalArg, R2Err, RVal};
use std::collections::{BTreeMap, HashMap};

pub fn bi_fisher_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let q = Input::read("fisher.test", a, &["x", "y", "workspace", "hybrid", "hybridPars", "control", "or",
        "alternative", "conf.int", "conf.level", "simulate.p.value", "B"])?;
    q.not_yet("fisher.test", "simulate.p.value")?;
    q.not_yet("fisher.test", "hybrid")?;
    let Some(x) = q.value("x") else { return refuse("argument \"x\" is missing, with no default") };
    let ((cells, nr, nc), data) = match (two_way_counts(x), q.value("y")) {
        (Some(t), _) => (t, q.text("x")),
        (None, Some(y)) => (cross_counts(x, y)?, q.pair_name("x", "y")),
        _ if matches!(x, RVal::Matrix(_)) => return refuse("'x' must have at least 2 rows and columns"),
        _ => return refuse("if 'x' is not a matrix, 'y' must be given"),
    };
    check_counts(&cells)?;
    let cells: Vec<f64> = cells.iter().map(|c| c.round()).collect();
    let (tail, method) = (q.tail()?, "Fisher's Exact Test for Count Data".to_string());
    let mut t = if nr == 2 && nc == 2 {
        let null = q.number("or")?.unwrap_or(1.0);
        if null.is_nan() || null < 0.0 { return refuse("'or' must be a single number between 0 and Inf"); }
        // by column: a c b d
        let law = Tilted::table(cells[0] + cells[1], cells[2] + cells[3], cells[0] + cells[2]);
        law.test(cells[0], null, tail, q.conf()?)
    } else {
        HTest { p: Columns::p_value(&cells, nr)?, alternative: Some("two.sided".into()), ..Default::default() }
    };
    if !q.flag("conf.int", true) { t.interval = None; }
    Ok(HTest { method, data, ..t }.finish())
}

/// The tables with the margins of the given one, column by column. What is
/// left of the row totals, sorted, is the state: tables that reach the same
/// state share everything after it.
struct Columns {
    /// column totals, the ones still to fill at the front
    cols: Vec<u32>,
    ln_fact: Vec<f64>,
    /// ln of the least and the largest weight of any way to finish, by
    /// (columns left, state)
    range: HashMap<(usize, Vec<u32>), (f64, f64)>,
}

/// More partial tables than this take longer than anyone waits.
const MOST: usize = 5_000_000;

impl Columns {
    /// The probability of a table no likelier than the one observed. A
    /// table's weight is the product of 1 / n! over its cells.
    fn p_value(cells: &[f64], nr: usize) -> Result<f64, R2Err> {
        let total: f64 = cells.iter().sum();
        if total > 1e6 { return refuse("fisher.test: the counts are too large for the exact test; use chisq.test"); }
        let mut ln_fact = vec![0.0f64; total as usize + 1];
        for i in 1..ln_fact.len() { ln_fact[i] = ln_fact[i - 1] + smath::ln(i as f64); }
        let observed: f64 = -cells.iter().map(|c| ln_fact[*c as usize]).sum::<f64>();
        let mut rows: Vec<u32> = (0..nr).map(|r| cells.iter().skip(r).step_by(nr).sum::<f64>() as u32).filter(|t| *t > 0).collect();
        let mut cols: Vec<u32> = cells.chunks(nr).map(|c| c.iter().sum::<f64>() as u32).filter(|t| *t > 0).collect();
        // the longer side as columns: states are then short
        if rows.len() > cols.len() { std::mem::swap(&mut rows, &mut cols); }
        rows.sort_unstable();
        cols.sort_unstable();
        let every: f64 = rows.iter().chain(&cols).map(|t| ln_fact[*t as usize]).sum::<f64>() - ln_fact[total as usize];
        let limit = observed + 1e-7;
        let mut s = Columns { cols, ln_fact, range: HashMap::new() };
        // per state, the weights of the ways to reach it (ln, rounded to a
        // key) with how many ways, as a sum of weights
        let mut layer: HashMap<Vec<u32>, BTreeMap<i64, (f64, f64)>> = HashMap::new();
        layer.insert(rows, BTreeMap::from([(0, (0.0, 1.0))]));
        let mut p = 0.0;
        for left in (1..=s.cols.len()).rev() {
            let mut next: HashMap<Vec<u32>, BTreeMap<i64, (f64, f64)>> = HashMap::new();
            let mut held = 0usize;
            for (state, ways) in layer {
                for (rest, step, times) in s.fills(&state, s.cols[left - 1]) {
                    let (least, most) = s.finish(left - 1, &rest)?;
                    let finish_all = s.finish_sum(left - 1, &rest);
                    for (w, many) in ways.values() {
                        let w = w + step;
                        let many = many * times;
                        if w + most <= limit {
                            // however it goes on, it is no likelier
                            p += many * smath::exp(w + finish_all + every);
                        } else if w + least <= limit {
                            let slot = next.entry(rest.clone()).or_default().entry((w * 1e9).round() as i64).or_insert_with(|| { held += 1; (w, 0.0) });
                            slot.1 += many;
                        }
                    }
                }
                if held > MOST { return refuse("fisher.test: the table is too large for the exact test; use chisq.test"); }
            }
            layer = next;
        }
        Ok(p.min(1.0))
    }

    /// The ways to take one column of `size` from the row totals: what is
    /// left (sorted), the ln weight, and how many ways give that.
    fn fills(&self, state: &[u32], size: u32) -> Vec<(Vec<u32>, f64, f64)> {
        let mut found: HashMap<(Vec<u32>, i64), (f64, f64)> = HashMap::new();
        let mut taken = vec![0u32; state.len()];
        let after: Vec<u32> = (0..=state.len()).map(|i| state[i..].iter().sum()).collect();
        self.fill(state, &after, 0, size, 0.0, &mut taken, &mut found);
        found.into_iter().map(|((rest, _), (w, n))| (rest, w, n)).collect()
    }
    #[allow(clippy::too_many_arguments)]
    fn fill(&self, state: &[u32], after: &[u32], i: usize, size: u32, w: f64, taken: &mut Vec<u32>, found: &mut HashMap<(Vec<u32>, i64), (f64, f64)>) {
        if i == state.len() {
            let mut rest: Vec<u32> = state.iter().zip(&*taken).map(|(s, t)| s - t).collect();
            rest.sort_unstable();
            found.entry((rest, (w * 1e9).round() as i64)).or_insert((w, 0.0)).1 += 1.0;
            return;
        }
        // what the later rows cannot take must be taken here
        for t in size.saturating_sub(after[i + 1])..=size.min(state[i]) {
            taken[i] = t;
            self.fill(state, after, i + 1, size - t, w - self.ln_fact[t as usize], taken, found);
        }
    }

    /// The least and the largest ln weight of any way to fill `left` columns.
    fn finish(&mut self, left: usize, state: &[u32]) -> Result<(f64, f64), R2Err> {
        if left == 0 { return Ok((0.0, 0.0)); }
        if left == 1 { let w = -state.iter().map(|t| self.ln_fact[*t as usize]).sum::<f64>(); return Ok((w, w)); }
        let key = (left, state.to_vec());
        if let Some(r) = self.range.get(&key) { return Ok(*r); }
        if self.range.len() > MOST { return refuse("fisher.test: the table is too large for the exact test; use chisq.test"); }
        let mut r = (f64::INFINITY, f64::NEG_INFINITY);
        for (rest, w, _) in self.fills(state, self.cols[left - 1]) {
            let (lo, hi) = self.finish(left - 1, &rest)?;
            r = (r.0.min(w + lo), r.1.max(w + hi));
        }
        self.range.insert(key, r);
        Ok(r)
    }
    /// ln of the total weight of every way to fill `left` columns.
    fn finish_sum(&self, left: usize, state: &[u32]) -> f64 {
        let total: u32 = state.iter().sum();
        self.ln_fact[total as usize]
            - state.iter().map(|t| self.ln_fact[*t as usize]).sum::<f64>()
            - self.cols[..left].iter().map(|t| self.ln_fact[*t as usize]).sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R 4.6.2: the job satisfaction table of ?fisher.test, p = 0.7826849
    #[test]
    fn a_larger_table_is_counted_out() {
        let job = [1.0, 2.0, 1.0, 0.0, 3.0, 3.0, 6.0, 1.0, 10.0, 10.0, 14.0, 9.0, 6.0, 7.0, 12.0, 11.0];
        assert!((Columns::p_value(&job, 4).unwrap() - 0.782_684_9).abs() < 1e-7);
    }
}
