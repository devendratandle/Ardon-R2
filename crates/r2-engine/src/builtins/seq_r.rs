//! R's `seq.default(from = 1, to = 1, by, length.out, along.with)`.
//! Elements are `from + i*by` (never a running sum, so no drift), and the
//! result is integer exactly where R's is.

use super::args::match_args;
use crate::{err, Engine};
use r2_types::{rval_length, Attrs, ErrKind, EvalArg, R2Err, RVal};

fn ints(v: Vec<f64>) -> RVal {
    RVal::Integer(v.into_iter().map(|x| Some(x as i32)).collect::<Vec<_>>().into(), Attrs::default())
}
fn nums(v: Vec<f64>) -> RVal {
    RVal::Numeric(v.into_iter().map(Some).collect::<Vec<_>>().into(), Attrs::default())
}
fn whole(x: f64) -> bool { x == x.trunc() && x.abs() <= i32::MAX as f64 }

/// `from:to` as R's `:` makes it: integer when `from` is a whole number.
fn colon(f: f64, t: f64) -> RVal {
    let k = ((t - f).abs() + 1e-10).floor() as usize;
    let s = if t >= f { 1.0 } else { -1.0 };
    let v: Vec<f64> = (0..=k).map(|i| f + s * i as f64).collect();
    if whole(f) && v.iter().all(|x| whole(*x)) { ints(v) } else { nums(v) }
}

pub(crate) fn seq_default(e: &mut Engine, a: &[EvalArg]) -> Result<RVal, R2Err> {
    let m = match_args("seq", a, &["from", "to", "by", "length.out", "along.with"])?;
    let is_int = |k: &str| matches!(m.get(k), Some(RVal::Integer(..)));
    let num = |k: &str| -> Result<Option<f64>, R2Err> {
        let Some(v) = m.get(k) else { return Ok(None) };
        match e.scalar_f64(v)? {
            Some(x) if x.is_finite() => Ok(Some(x)),
            _ => err!(Runtime, "'{}' must be a finite number", k),
        }
    };
    let len: Option<usize> = match m.get("along.with") {
        Some(v) => Some(rval_length(v)),
        None => match num("length.out")? {
            Some(l) if l < 0.0 => return err!(Runtime, "'length.out' must be a non-negative number"),
            l => l.map(|l| l.ceil() as usize),
        },
    };
    // seq(n) is 1:n; seq(v) for a longer v is seq_along(v)
    if let (Some(f), false, false, None) = (m.get("from"), m.has("to"), m.has("by"), len) {
        if rval_length(f) != 1 { return Ok(ints((1..=rval_length(f)).map(|i| i as f64).collect())); }
        let n = num("from")?.unwrap_or(1.0);
        return Ok(colon(1.0, n.trunc()));
    }
    let (from, to, by) = (num("from")?, num("to")?, num("by")?);
    let Some(n) = len else {
        let (f, t) = (from.unwrap_or(1.0), to.unwrap_or(1.0));
        let Some(b) = by else { return Ok(colon(f, t)) };
        let del = t - f;
        if del == 0.0 && t == 0.0 { return Ok(if is_int("to") { ints(vec![0.0]) } else { nums(vec![0.0]) }); }
        let q = del / b;
        if !q.is_finite() { return err!(Runtime, "invalid '(to - from)/by' in seq(.)"); }
        if q < 0.0 { return err!(Runtime, "wrong sign in 'by' argument"); }
        if q > i32::MAX as f64 { return err!(Runtime, "'by' argument is much too small"); }
        let k = (q + 1e-10).floor() as usize;
        let v: Vec<f64> = (0..=k).map(|i| f + i as f64 * b).collect();
        return Ok(if is_int("from") && is_int("to") && is_int("by") { ints(v) } else { nums(v) });
    };
    if from.is_none() && to.is_none() && by.is_none() {
        return Ok(ints((1..=n).map(|i| i as f64).collect()));
    }
    let v: Vec<f64> = match (from, to, by) {
        (Some(_), Some(_), Some(_)) => return err!(Runtime, "too many arguments"),
        _ if n == 0 => Vec::new(),
        (Some(f), Some(_), None) if n == 1 => vec![f],
        (Some(f), Some(t), None) => {
            let b = (t - f) / (n as f64 - 1.0);
            (0..n).map(|i| if i == n - 1 { t } else { f + i as f64 * b }).collect()
        }
        (None, Some(t), b) => { let b = b.unwrap_or(1.0); (0..n).map(|i| t - (n - 1 - i) as f64 * b).collect() }
        (f, None, b) => { let (f, b) = (f.unwrap_or(1.0), b.unwrap_or(1.0)); (0..n).map(|i| f + i as f64 * b).collect() }
    };
    Ok(if to.is_none() && is_int("from") && is_int("by") { ints(v) } else { nums(v) })
}
