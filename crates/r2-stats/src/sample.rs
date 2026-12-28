//! `sample(x, size, replace = FALSE, prob = NULL)` as R's do_sample
//! (src/main/random.c, R >= 3.6), so it reproduces R's draws after
//! `set.seed`: rejection-sampled indices (`mt::unif_index`), a partial
//! Fisher-Yates without replacement, and R's ProbSampleReplace /
//! ProbSampleNoReplace (with its `revsort` heapsort, whose order of equal
//! probabilities decides which element is drawn) when `prob` is given.
//! With replacement R switches to Walker's alias method once more than 200
//! probabilities are non-negligible; R2 keeps the linear search there, the
//! same distribution but not R's stream.

use crate::mt::unif_index;
use crate::rng::{with_stream, Stream};
use r2_types::{Attrs, ErrKind, EvalArg, R2Err, RVal};

fn err(msg: &str) -> R2Err { R2Err { msg: format!("sample: {msg}"), kind: ErrKind::Runtime } }

/// The i-th positional argument or the one named `name`.
fn arg<'a>(a: &'a [EvalArg], i: usize, name: &str) -> Option<&'a RVal> {
    a.iter().find(|x| x.name.as_deref() == Some(name)).map(|x| &x.value)
        .or_else(|| a.iter().filter(|x| x.name.is_none()).nth(i).map(|x| &x.value))
}

/// R's revsort: `p` into descending order by heapsort, `perm` alongside.
fn revsort(p: &mut [f64], perm: &mut [usize]) {
    let n = p.len();
    if n <= 1 { return; }
    // 1-based heapsort, as in R's sort.c.
    let (a, ib) = (p, perm);
    let mut l = (n >> 1) + 1;
    let mut ir = n;
    loop {
        let (ra, ii);
        if l > 1 {
            l -= 1;
            ra = a[l - 1];
            ii = ib[l - 1];
        } else {
            ra = a[ir - 1];
            ii = ib[ir - 1];
            a[ir - 1] = a[0];
            ib[ir - 1] = ib[0];
            ir -= 1;
            if ir == 1 { a[0] = ra; ib[0] = ii; return; }
        }
        let mut i = l;
        let mut j = l << 1;
        while j <= ir {
            if j < ir && a[j - 1] > a[j] { j += 1; }
            if ra > a[j - 1] {
                a[i - 1] = a[j - 1];
                ib[i - 1] = ib[j - 1];
                i = j;
                j += i;
            } else {
                j = ir + 1;
            }
        }
        a[i - 1] = ra;
        ib[i - 1] = ii;
    }
}

/// 0-based indices into a population of `n`.
fn indices(n: usize, k: usize, replace: bool, prob: Option<Vec<f64>>, r: &mut Stream) -> Result<Vec<usize>, R2Err> {
    let Some(mut p) = prob else {
        if !replace && k > n { return Err(err("cannot take a sample larger than the population when 'replace = FALSE'")); }
        if replace || k < 2 {
            return Ok((0..k).map(|_| unif_index(n as f64, r) as usize).collect());
        }
        let mut x: Vec<usize> = (0..n).collect();
        let mut m = n;
        return Ok((0..k).map(|_| {
            let j = unif_index(m as f64, r) as usize;
            let v = x[j];
            m -= 1;
            x[j] = x[m];
            v
        }).collect());
    };
    if p.len() != n { return Err(err("incorrect number of probabilities")); }
    // FixupProb: finite, non-negative, scaled to sum 1.
    if p.iter().any(|v| !v.is_finite() || *v < 0.0) { return Err(err("NA or negative probability")); }
    let sum: f64 = p.iter().sum();
    let npos = p.iter().filter(|v| **v > 0.0).count();
    if npos == 0 || (!replace && k > npos) { return Err(err("too few positive probabilities")); }
    for v in p.iter_mut() { *v /= sum; }
    let mut perm: Vec<usize> = (0..n).collect();
    revsort(&mut p, &mut perm);
    if replace {
        for i in 1..n { p[i] += p[i - 1]; }
        return Ok((0..k).map(|_| {
            let u = r.unif();
            let j = (0..n - 1).find(|&j| u <= p[j]).unwrap_or(n - 1);
            perm[j]
        }).collect());
    }
    let mut total = 1.0;
    let mut n1 = n - 1;
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let rt = total * r.unif();
        let mut mass = 0.0;
        let mut j = 0;
        while j < n1 {
            mass += p[j];
            if rt <= mass { break; }
            j += 1;
        }
        out.push(perm[j]);
        total -= p[j];
        p.remove(j);
        perm.remove(j);
        n1 = n1.saturating_sub(1);
    }
    Ok(out)
}

/// Elements of `x` at `idx`, keeping its type.
fn pick(x: &RVal, idx: &[usize]) -> Result<RVal, R2Err> {
    Ok(match x {
        RVal::Numeric(v, _) => RVal::Numeric(idx.iter().map(|&i| v[i]).collect::<Vec<_>>().into(), Attrs::default()),
        RVal::Integer(v, _) => RVal::Integer(idx.iter().map(|&i| v[i]).collect::<Vec<_>>().into(), Attrs::default()),
        RVal::Character(v, _) => RVal::Character(idx.iter().map(|&i| v[i].clone()).collect(), Attrs::default()),
        RVal::Logical(v, _) => RVal::Logical(idx.iter().map(|&i| v[i]).collect::<Vec<_>>().into(), Attrs::default()),
        RVal::Factor(f) => RVal::Factor(r2_types::Factor {
            codes: idx.iter().map(|&i| f.codes[i]).collect(), levels: f.levels.clone(), ordered: f.ordered, contrasts: f.contrasts.clone() }),
        RVal::List(items, _) => RVal::list(idx.iter().map(|&i| items[i].clone()).collect()),
        other => return Err(err(&format!("cannot sample from {}", other.type_name()))),
    })
}

pub fn bi_sample(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let x = arg(a, 0, "x").cloned().unwrap_or(RVal::Null);
    let len = r2_types::rval_length(&x);
    // sample(n) with one number n >= 1 is sample.int(n): the integers 1..n.
    let int_pop = match &x {
        RVal::Numeric(v, _) if len == 1 => v[0].filter(|n| n.is_finite() && *n >= 1.0),
        RVal::Integer(v, _) if len == 1 => v[0].filter(|n| *n >= 1).map(|n| n as f64),
        _ => None,
    };
    let n = int_pop.map(|v| v.floor() as usize).unwrap_or(len);
    let size = match arg(a, 1, "size") {
        None | Some(RVal::Null) => n,
        Some(v) => v.scalar_f64()?.filter(|s| *s >= 0.0 && s.is_finite())
            .ok_or_else(|| err("invalid 'size' argument"))? as usize,
    };
    let replace = match arg(a, 2, "replace") {
        Some(RVal::Logical(v, _)) => v.first().copied().flatten().unwrap_or(false),
        Some(v) => v.scalar_f64().ok().flatten().map(|f| f != 0.0).unwrap_or(false),
        None => false,
    };
    let prob = match arg(a, 3, "prob") {
        None | Some(RVal::Null) => None,
        Some(v) => Some(v.as_reals()?.iter().map(|p| p.unwrap_or(r2_types::na::NA_CELL)).collect()),
    };
    if n == 0 && size > 0 { return Err(err("cannot take a sample larger than the population when 'replace = FALSE'")); }
    let idx = with_stream(|r| indices(n, size, replace, prob, r))?;
    if int_pop.is_some() {
        return Ok(RVal::Integer(idx.iter().map(|&i| Some(i as i32 + 1)).collect::<Vec<_>>().into(), Attrs::default()));
    }
    pick(&x, &idx)
}
