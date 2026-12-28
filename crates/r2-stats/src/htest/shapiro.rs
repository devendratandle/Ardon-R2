//! `shapiro.test()`: the Shapiro-Wilk W and its p-value by Royston's
//! algorithm AS R94 (Applied Statistics 44, 1995), as in R.

use r2_kernel::smath;
use super::*;
use r2_types::{na, rnum, EvalArg, R2Err, RVal, TypeInstance};
use std::collections::HashMap;
use std::sync::Arc;
use crate::dist::{phi_upper, qnorm_approx};

fn poly(c: &[f64], x: f64) -> f64 { c.iter().rev().fold(0.0, |s, &k| s * x + k) }

/// The weights of the upper half of the ordered sample, largest first; the
/// lower half has the same with a minus sign.
fn weights(n: usize) -> Vec<f64> {
    if n == 3 { return vec![std::f64::consts::FRAC_1_SQRT_2]; }
    let m: Vec<f64> = (1..=n / 2).map(|i| qnorm_approx((i as f64 - 0.375) / (n as f64 + 0.25))).collect();
    let sum2 = 2.0 * m.iter().map(|v| v * v).sum::<f64>();
    let (norm, rsn) = (sum2.sqrt(), 1.0 / (n as f64).sqrt());
    let a1 = poly(&[0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056], rsn) - m[0] / norm;
    let mut a = vec![a1];
    let mut left = (sum2 - 2.0 * m[0] * m[0], 1.0 - 2.0 * a1 * a1);
    if n > 5 {
        let a2 = poly(&[0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633], rsn) - m[1] / norm;
        a.push(a2);
        left = (left.0 - 2.0 * m[1] * m[1], left.1 - 2.0 * a2 * a2);
    }
    let scale = (left.0 / left.1).sqrt();
    for v in &m[a.len()..] { a.push(-v / scale); }
    a
}

/// W and its p-value for a sorted sample of 3 or more values, not all equal.
fn shapiro_wilk(x: &[f64]) -> (f64, f64) {
    let (n, a) = (x.len(), weights(x.len()));
    let range = x[n - 1] - x[0];
    let mean = x.iter().map(|v| v / range).sum::<f64>() / n as f64;
    let (mut saa, mut sxx, mut sax) = (0.0, 0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let k = i.min(n - 1 - i);
        let w = if 2 * i + 1 == n { 0.0 } else if 2 * i < n { -a[k] } else { a[k] };
        let d = v / range - mean;
        saa += w * w;
        sxx += d * d;
        sax += w * d;
    }
    // 1 - W, free of the cancellation when W is near 1
    let root = (saa * sxx).sqrt();
    let w1 = (root - sax) * (root + sax) / (saa * sxx);
    let w = 1.0 - w1;
    if n == 3 {
        let p = 6.0 / std::f64::consts::PI * (smath::asin(w.sqrt()) - smath::asin(0.75f64.sqrt()));
        return (w, p.max(0.0));
    }
    let size = n as f64;
    let mut y = smath::ln(w1);
    let (mean, sd) = if n <= 11 {
        let gamma = poly(&[-2.273, 0.459], size);
        if y >= gamma { return (w, 1e-99); }
        y = -smath::ln(gamma - y);
        (poly(&[0.544, -0.39978, 0.025054, -6.714e-4], size),
         smath::exp(poly(&[1.3822, -0.77857, 0.062767, -0.0020322], size)))
    } else {
        let l = smath::ln(size);
        (poly(&[-1.5861, -0.31082, -0.083751, 0.0038915], l), smath::exp(poly(&[-0.4803, -0.082676, 0.0030302], l)))
    };
    (w, phi_upper((y - mean) / sd))
}

pub fn bi_shapiro_test(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let mut x = na::present_in(&first(a))?;
    if !(3..=5000).contains(&x.len()) { return Err(runtime_err("sample size must be between 3 and 5000".into())); }
    x.sort_by(f64::total_cmp);
    if x[0] == x[x.len() - 1] { return Err(runtime_err("all 'x' values are identical".into())); }
    let (w, p) = shapiro_wilk(&x);

    soutln!("\n  Shapiro-Wilk normality test\n");
    soutln!("W = {}, p-value = {}", fmt_n(w), fmt_pval(p));

    let mut fields = HashMap::new();
    fields.insert(Arc::from("statistic"), rnum(w));
    fields.insert(Arc::from("p.value"), rnum(p));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("shapiro.test"), fields }))
}
