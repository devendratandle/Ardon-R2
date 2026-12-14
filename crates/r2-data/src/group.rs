//! The grouping block: one implementation of "split rows by one or more
//! grouping variables" for `tapply`, `aggregate` (both forms) and `by`
//! (`rowsum` and `factor` code through `Factor::from_values`), with R's rules —
//!
//! * every grouping variable is taken as a factor (`as.factor`: levels
//!   sorted, a factor keeps its own levels), and a row with an NA in any
//!   of them belongs to no group;
//! * groups are numbered by their combined level codes with the FIRST
//!   variable varying fastest (R's `aggregate` order and `tapply` layout);
//! * a group remembers its first row, so result columns can carry the
//!   grouping values in their original type.
//!
//! When FUN is one of R's built-in reducers (`mean`, `sum`, `length`,
//! `min`, `max`, `var`, `sd`, `median`, `prod`) it is computed here per group
//! on the L1 accumulation block (R's long-double arithmetic) instead of an
//! R-level call per group: the same values, without the call overhead.

use r2_types::{Factor, Real, RVal};

/// Rows split into groups.
pub struct Groups {
    /// One factor per grouping variable.
    pub factors: Vec<Factor>,
    /// The groups present, in R's order; each is its combined key
    /// (first variable fastest).
    pub keys: Vec<u64>,
    /// First row of each group (for the grouping columns).
    pub first_row: Vec<usize>,
    /// Rows of group g: `rows[starts[g]..starts[g + 1]]`, in row order.
    pub starts: Vec<usize>,
    pub rows: Vec<usize>,
    /// The group of each row (`None`: an NA in a grouping variable).
    pub row_group: Vec<Option<u32>>,
}

impl Groups {
    pub fn len(&self) -> usize { self.keys.len() }
    pub fn is_empty(&self) -> bool { self.keys.is_empty() }
    pub fn rows_of(&self, g: usize) -> &[usize] { &self.rows[self.starts[g]..self.starts[g + 1]] }
    /// The level codes of a group's combined key, one per variable.
    pub fn codes_of(&self, key: u64) -> Vec<u32> {
        let mut k = key;
        self.factors.iter().map(|f| { let n = f.levels.len().max(1) as u64; let c = (k % n) as u32; k /= n; c }).collect()
    }
    /// The size of the full level grid (all combinations).
    pub fn grid(&self) -> u64 { self.factors.iter().map(|f| f.levels.len() as u64).product() }
}

/// Group `n` rows by `vars` (each of length n). `Err` names a variable
/// that cannot be a factor.
pub fn group_rows(vars: &[RVal]) -> Result<Groups, String> {
    let factors: Vec<Factor> = vars.iter()
        .map(|v| Factor::from_values(v).ok_or_else(|| format!("cannot group by {}", v.type_name())))
        .collect::<Result<_, _>>()?;
    let n = factors.first().map_or(0, |f| f.codes.len());
    if factors.iter().any(|f| f.codes.len() != n) { return Err("arguments must have same length".into()); }
    let mut space: u64 = 1;
    for f in &factors {
        space = space.checked_mul(f.levels.len().max(1) as u64).ok_or("too many grouping combinations")?;
    }
    // combined key per row, first variable fastest
    let row_key: Vec<Option<u64>> = (0..n).map(|i| {
        let mut key = 0u64;
        let mut mult = 1u64;
        for f in &factors {
            key += f.codes[i]? as u64 * mult;
            mult *= f.levels.len().max(1) as u64;
        }
        Some(key)
    }).collect();
    // the keys present, ascending; key -> group id
    let (keys, id_of): (Vec<u64>, Box<dyn Fn(u64) -> u32>) = if space <= (4 * n as u64).max(1 << 16) {
        let mut seen = vec![false; space as usize];
        for k in row_key.iter().flatten() { seen[*k as usize] = true; }
        let keys: Vec<u64> = (0..space).filter(|&k| seen[k as usize]).collect();
        let mut id = vec![u32::MAX; space as usize];
        for (g, &k) in keys.iter().enumerate() { id[k as usize] = g as u32; }
        (keys, Box::new(move |k| id[k as usize]))
    } else {
        let mut keys: Vec<u64> = row_key.iter().flatten().copied().collect();
        keys.sort_unstable();
        keys.dedup();
        let map: std::collections::HashMap<u64, u32> = keys.iter().enumerate().map(|(g, &k)| (k, g as u32)).collect();
        (keys, Box::new(move |k| map[&k]))
    };
    let row_group: Vec<Option<u32>> = row_key.iter().map(|k| k.map(&id_of)).collect();
    // CSR rows per group, in row order
    let ng = keys.len();
    let mut count = vec![0usize; ng + 1];
    let mut first_row = vec![usize::MAX; ng];
    for (i, g) in row_group.iter().enumerate() {
        if let Some(g) = g {
            count[*g as usize + 1] += 1;
            if first_row[*g as usize] == usize::MAX { first_row[*g as usize] = i; }
        }
    }
    for g in 0..ng { count[g + 1] += count[g]; }
    let starts = count.clone();
    let mut pos = count;
    let mut rows = vec![0usize; starts[ng]];
    for (i, g) in row_group.iter().enumerate() {
        if let Some(g) = g { rows[pos[*g as usize]] = i; pos[*g as usize] += 1; }
    }
    Ok(Groups { factors, keys, first_row, starts, rows, row_group })
}

/// R's built-in reducers that the block computes itself.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Reducer { Mean, Sum, Length, Min, Max, Var, Sd, Median, Prod }

impl Reducer {
    /// The reducer for a FUN given as a builtin, if it is one of these.
    pub fn of(f: &RVal) -> Option<Reducer> {
        let RVal::BuiltinFn(name) = f else { return None };
        Some(match name.as_ref() {
            "mean" => Reducer::Mean, "sum" => Reducer::Sum, "length" => Reducer::Length,
            "min" => Reducer::Min, "max" => Reducer::Max, "var" => Reducer::Var, "sd" => Reducer::Sd,
            "median" => Reducer::Median, "prod" => Reducer::Prod,
            _ => return None,
        })
    }

    /// Whether the result is an integer for integer data (R's sum/min/max
    /// of integers; length always).
    pub fn integer_result(self, integer_input: bool) -> bool {
        self == Reducer::Length || (integer_input && matches!(self, Reducer::Sum | Reducer::Min | Reducer::Max))
    }

    /// One group's value, as R's FUN would give it. `vals` are the group's
    /// values in row order (None = NA).
    pub fn apply(self, vals: &[Real], na_rm: bool) -> Real {
        if self == Reducer::Length { return Some(vals.len() as f64); }
        // r2_types::na rules: na.rm drops NA and NaN; kept, NA wins over NaN,
        // and var/sd/median of a missing value are NA.
        use r2_types::na::{clean_reals, Clean, Na};
        let dense: Vec<f64> = match clean_reals(vals, if na_rm { Na::Remove } else { Na::Keep }) {
            Clean::Values(v) => v.into_owned(),
            Clean::Missing(_) if matches!(self, Reducer::Var | Reducer::Sd | Reducer::Median) => return None,
            Clean::Missing(m) => return m,
        };
        use r2_arrow::rsum;
        match self {
            Reducer::Mean => if dense.is_empty() { Some(f64::NAN) } else { Some(rsum::mean(&dense)) },
            Reducer::Sum => Some(rsum::sum(&dense)),
            Reducer::Prod => Some(rsum::prod(&dense)),
            Reducer::Var => if dense.len() < 2 { None } else { Some(rsum::var(&dense)) },
            Reducer::Sd => if dense.len() < 2 { None } else { Some(rsum::var(&dense).sqrt()) },
            Reducer::Min => Some(dense.iter().copied().fold(f64::INFINITY, |a, b| if b.is_nan() || a.is_nan() { f64::NAN } else { a.min(b) })),
            Reducer::Max => Some(dense.iter().copied().fold(f64::NEG_INFINITY, |a, b| if b.is_nan() || a.is_nan() { f64::NAN } else { a.max(b) })),
            Reducer::Median => {
                if dense.is_empty() { return None; }
                if dense.iter().any(|v| v.is_nan()) { return None; }
                let mut s = dense;
                s.sort_unstable_by(|a, b| a.total_cmp(b));
                let m = s.len();
                Some(if m % 2 == 1 { s[m / 2] } else { rsum::mean(&s[m / 2 - 1..=m / 2]) })
            }
            Reducer::Length => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use r2_types::Attrs;
    use std::sync::Arc;

    fn chr(v: &[&str]) -> RVal { RVal::Character(v.iter().map(|s| Some(Arc::from(*s))).collect(), Attrs::default()) }
    fn num(v: &[f64]) -> RVal { RVal::Numeric(v.iter().map(|x| Some(*x)).collect::<Vec<_>>().into(), Attrs::default()) }

    #[test]
    fn first_variable_fastest_and_na_dropped() {
        let g = chr(&["b", "a", "b", "a", "c", "a"]);
        let h = RVal::Numeric(vec![Some(1.0), Some(1.0), Some(2.0), Some(2.0), Some(1.0), None].into(), Attrs::default());
        let gr = group_rows(&[g, h]).unwrap();
        // groups present: (a,1) (b,1) (c,1) (a,2) (b,2); row 5 has NA
        assert_eq!(gr.len(), 5);
        let firsts: Vec<usize> = gr.first_row.clone();
        assert_eq!(firsts, vec![1, 0, 4, 3, 2]);
        assert_eq!(gr.row_group[5], None);
        assert_eq!(gr.rows_of(0), &[1]);
    }

    #[test]
    fn reducers_match_the_block() {
        let gr = group_rows(&[num(&[2.0, 1.0, 2.0, 1.0])]).unwrap();
        assert_eq!(gr.len(), 2);
        let x: Vec<Real> = vec![Some(0.1), Some(0.2), Some(0.3), None];
        let vals: Vec<Real> = gr.rows_of(1).iter().map(|&i| x[i]).collect();
        assert_eq!(Reducer::Mean.apply(&vals, false), Some(0.2));
        let vals0: Vec<Real> = gr.rows_of(0).iter().map(|&i| x[i]).collect();
        assert_eq!(Reducer::Sum.apply(&vals0, false), None);
        assert_eq!(Reducer::Sum.apply(&vals0, true), Some(0.2));
        assert_eq!(Reducer::Length.apply(&vals0, false), Some(2.0));
    }
}
