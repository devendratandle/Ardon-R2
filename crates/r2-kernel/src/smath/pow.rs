#![allow(clippy::excessive_precision)]
//! pow(x, y) = e^(y ln x). ln x is carried to ~2^-70 relative so that
//! y ln x (up to ~745) keeps its last bits, then e^t of that double-double
//! is rounded once: the result is within ~0.51 ulp.
//!
//! Both halves are table-driven, as fast libms are: ln through 182 points
//! c = 1 + i/256 (r = m invc - 1 exact in one step), e^t through 2^(j/128).
//! The tables are computed once, at first use, in double-double from
//! their series (dd.rs); nothing is typed in by hand. Special values as
//! C99 Annex F.

use super::Madd;
use crate::dd::{self, d, Dd, LN2};
use std::sync::OnceLock;

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

#[inline(always)]
fn nearest(t: f64) -> f64 { const M: f64 = 6_755_399_441_055_744.0; (t + M) - M }

/// ln table points: c = 1 + i/256 for i = -75..=106, at index i + 75.
/// ln table: z in [0.70703125, 1.4140625) (x scaled by 2^-k) cut by the top
/// 8 bits of (bits(x) - LN_OFF) into 256 pieces, 1.0 on a boundary.
pub(super) const LN_N: usize = 256;
pub(super) const LN_OFF: u64 = 0x3FE6_A000_0000_0000;

pub(super) struct Tables {
    /// 1/c rounded to 8 significant bits: m invc - 1 is then exact.
    pub(super) invc: [f64; LN_N],
    /// -ln(invc) exactly as stored (not ln c): the rounding of invc cancels.
    pub(super) ln_c: [Dd; LN_N],
    /// (invc, ln_c hi, ln_c lo, 0) per piece: the vector kernels load one
    /// record a lane and transpose, cheaper than three gathers.
    pub(super) ln_rec: [Rec; LN_N],
    /// e^x: (bits(2^(j/128)) - (j << 45), its relative tail): adding k << 45
    /// to the first gives 2^(k/128) rounded, scaled, in one integer step.
    pub(super) exp_rec: [Rec2; 128],
}

/// Four doubles on a 32-byte boundary (one AVX load).
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(super) struct Rec(pub(super) [f64; 4]);

/// Two doubles on a 16-byte boundary (one SSE load).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub(super) struct Rec2(pub(super) [f64; 2]);

/// ln(c) for c in [0.7, 1.43], every term of 2 atanh((c-1)/(c+1)) in
/// double-double (init only).
fn ln_slow(c: f64) -> Dd {
    let s = dd::div(d(c - 1.0), dd::two_sum(c, 1.0));
    let s2 = dd::mul(s, s);
    let (mut sum, mut p) = (s, s);
    for k in 1..40 {
        p = dd::mul(p, s2);
        sum = dd::add(sum, dd::div(p, d((2 * k + 1) as f64)));
    }
    dd::scale(sum, 1)
}

/// e^x for |x| < 0.7 by Taylor in double-double (init only).
fn exp_slow(x: Dd) -> Dd {
    let (mut sum, mut term) = (d(1.0), d(1.0));
    for i in 1..40 {
        term = dd::div(dd::mul(term, x), d(i as f64));
        sum = dd::add(sum, term);
    }
    sum
}

pub(super) fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let invc: [f64; LN_N] = std::array::from_fn(|i| {
            let lo = f64::from_bits(LN_OFF + ((i as u64) << 44));
            let hi = f64::from_bits(LN_OFF + ((i as u64 + 1) << 44));
            let v = 2.0 / (lo + hi); // 1 / (the middle of the piece)
            let s = if v >= 1.0 { 128.0 } else { 256.0 }; // 8 significant bits
            nearest(v * s) / s
        });
        let ln_c: [Dd; LN_N] = std::array::from_fn(|i| dd::neg(ln_slow(invc[i])));
        let exp2: [Dd; 128] = std::array::from_fn(|j| exp_slow(dd::mul(LN2, d(j as f64 / 128.0))));
        Tables {
            invc,
            ln_c,
            ln_rec: std::array::from_fn(|i| Rec([invc[i], ln_c[i].hi, ln_c[i].lo, 0.0])),
            exp_rec: std::array::from_fn(|j| Rec2([
                f64::from_bits(exp2[j].hi.to_bits().wrapping_sub((j as u64) << 45)),
                exp2[j].lo / exp2[j].hi])),
        }
    })
}

// ln 2 with 32 significant bits in the high part: k LN2_HI is exact.
pub(super) const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
pub(super) const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;

/// ln x for positive finite x as hi + lo (lo not folded into hi: |lo| <
/// 2^-20), ~2^-70 relative, no division.
/// The index and the exponent come from the bits by integer steps (a short
/// chain); z within 0.002 of c and invc = 1/c to 8 bits give |r| < 0.0054,
/// so r = z invc - 1 is one exact double (lsb 2^-60, |r| < 2^-7); ln(1 + r)
/// by its series, r^2/2 carried in two parts.
#[inline(always)]
fn ln_dd<M: Madd>(x: f64, t: &Tables) -> (f64, f64) {
    let (x, k0) = if x < f64::MIN_POSITIVE { (x * 18_014_398_509_481_984.0, -54.0) } else { (x, 0.0) };
    let ix = x.to_bits();
    let tmp = ix.wrapping_sub(LN_OFF);
    let idx = ((tmp >> 44) & 0xFF) as usize;
    let k = ((tmp as i64) >> 52) as f64 + k0;
    let z = f64::from_bits(ix.wrapping_sub(tmp & 0xFFF0_0000_0000_0000));
    let r = M::mad_short(z, t.invc[idx], -1.0);
    let (q, qe) = M::two_prod(r, r);
    let (hq, hqe) = (-0.5 * q, -0.5 * qe);
    // r^3 (1/3 - r/4 + ... - r^7/10) by Estrin: truncation below 2^-75
    let r4 = q * q;
    let pl = (M::fma(r, -0.25, 1.0 / 3.0) + q * M::fma(r, -1.0 / 6.0, 0.2))
        + r4 * (M::fma(r, -0.125, 1.0 / 7.0) + q * M::fma(r, -0.1, 1.0 / 9.0));
    let tail = r * q * pl;
    let lc = t.ln_c[idx];
    // two independent sums, then one: a short chain
    let (a, ae) = two_sum(k * LN2_HI, lc.hi);
    let s = r + hq; // |hq| < |r|: the fast form
    let se = hq - (s - r);
    let (c, ce) = two_sum(a, s);
    let lo = (k * LN2_LO + lc.lo) + (ae + ce) + (se + hqe + tail);
    (c, lo) // |lo| < 2^-20: the reduction of e^(y ln x) takes it whole
}

/// 1.5 * 2^52: adding it rounds to an integer held in the low mantissa bits.
pub(super) const SHIFT: f64 = 6_755_399_441_055_744.0;
pub(super) const INV_L: f64 = 184.664_965_233_787_313_536_8; // 128 / ln 2
pub(super) const L1: f64 = 6.931_471_803_691_238_164_90e-01 / 128.0; // ln2/128, 32 significant bits: kk L1 is exact
pub(super) const L2: f64 = 1.908_214_929_270_587_700_02e-10 / 128.0;

/// e^(x + lo) as (bits of s, tmp, k): k = 128 e + j and e^(x + lo) =
/// s (1 + tmp), s = 2^(j/128) 2^e (the caller rescales outside the normal
/// range). x = kk ln2/128 + r, |r| <= ln2/256; with LO the small part enters
/// r whole (|lo| < 2^-20; its rounding costs 2^-62). e^r - 1 by its series
/// to r^5 (truncation below 2^-60). tab_avx2.rs is these steps four wide.
#[inline(always)]
pub(super) fn exp_parts<M: Madd, const LO: bool>(x: f64, lo: f64, t: &Tables) -> (u64, f64, i64) {
    let ks = M::fma(x, INV_L, SHIFT);
    let k = ks.to_bits() as i64 - SHIFT.to_bits() as i64;
    let kk = ks - SHIFT;
    let r = M::fma(-kk, L2, M::fma(-kk, L1, x)); // the inner one is exact
    let r = if LO { r + lo } else { r };
    let rec = t.exp_rec[(k & 127) as usize].0;
    let r2 = r * r;
    let p = r2 * (M::fma(r, 1.0 / 6.0, 0.5) + r2 * M::fma(r, 1.0 / 120.0, 1.0 / 24.0));
    (rec[0].to_bits().wrapping_add((k as u64) << 45), (rec[1] + r) + p, k)
}

/// s (1 + tmp) from `exp_parts`, rounded once while 2^e is normal and
/// finite (`normal`), else through a rescaling that keeps it so.
#[inline(always)]
pub(super) fn exp_finish<M: Madd>(sb: u64, tmp: f64, k: i64, normal: bool) -> f64 {
    if normal { let s = f64::from_bits(sb); return M::fma(s, tmp, s); }
    if k > 0 {
        let s = f64::from_bits(sb.wrapping_sub(1 << 52)); // 2^(e-1): finite
        M::fma(s, tmp, s) * 2.0
    } else {
        // subnormal result: s 2^1000 normal, the last product rounds once more
        let s = f64::from_bits(sb.wrapping_add(1000 << 52));
        M::fma(s, tmp, s) * f64::from_bits((1023 - 1000) << 52)
    }
}

/// e^(hi + lo), |lo| < 2^-20, rounded once in the normal range.
#[inline(always)]
fn exp_dd<M: Madd>(hi: f64, lo: f64, t: &Tables) -> f64 {
    if hi > 709.79 { return f64::INFINITY; }
    if hi < -745.2 { return 0.0; }
    let (sb, tmp, k) = exp_parts::<M, true>(hi, lo, t);
    exp_finish::<M>(sb, tmp, k, hi.abs() < 708.0)
}

const TWO52: f64 = 4_503_599_627_370_496.0;

/// y a whole number: past 2^52 every double is; below, adding 2^52 rounds
/// to an integer (no `trunc`, a library call without SSE4.1).
#[inline(always)]
fn is_integer(y: f64) -> bool { let a = y.abs(); a >= TWO52 || (a + TWO52) - TWO52 == a }

/// y an odd integer (every double past 2^53 is even).
#[inline(always)]
fn odd_integer(y: f64) -> bool { is_integer(y) && y.abs() < 2.0 * TWO52 && !is_integer(y * 0.5) }

#[inline(always)]
pub(crate) fn pow<M: Madd>(x: f64, y: f64) -> f64 {
    // the common case first: x positive and normal, y finite
    let fast = x.to_bits().wrapping_sub(0x0010_0000_0000_0000) < 0x7FE0_0000_0000_0000
        && (y.to_bits() & 0x7FF0_0000_0000_0000) != 0x7FF0_0000_0000_0000;
    if fast {
        if y == 2.0 { return x * x; }
        if x == 1.0 { return 1.0; } // exactly, for every y
        if y == 1.0 { return x; }
        if y == 0.5 { return x.sqrt(); }
        let t = tables();
        let (lh, ll) = ln_dd::<M>(x, t);
        let (ph, pe) = M::two_prod(y, lh);
        return exp_dd::<M>(ph, pe + y * ll, t);
    }
    if y == 0.0 || x == 1.0 { return 1.0; }
    if x.is_nan() || y.is_nan() { return x + y; }
    if y == 1.0 { return x; }
    if y == 2.0 { return x * x; }
    if y.is_infinite() {
        let a = x.abs();
        return if a == 1.0 { 1.0 } else if (a > 1.0) == (y > 0.0) { f64::INFINITY } else { 0.0 };
    }
    let odd = odd_integer(y);
    if x == 0.0 || x.is_infinite() {
        // |x|^y is 0 or Inf; the sign of x survives an odd integer y
        let big = (x == 0.0) == (y < 0.0);
        let mag = if big { f64::INFINITY } else { 0.0 };
        return if odd && x.is_sign_negative() { -mag } else { mag };
    }
    if x < 0.0 && !is_integer(y) { return f64::NAN; }
    let a = x.abs();
    if y == 0.5 { return a.sqrt(); }
    if y == -1.0 { return 1.0 / x; }
    let t = tables();
    let (lh, ll) = ln_dd::<M>(a, t);
    let (ph, pe) = M::two_prod(y, lh);
    let v = exp_dd::<M>(ph, pe + y * ll, t);
    if x < 0.0 && odd { -v } else { v }
}

/// sqrt(x^2 + y^2) without overflow or underflow, ~0.5 ulp: the sum of
/// squares exact as two doubles, then one Newton correction of its sqrt.
/// hypot(+-Inf, NaN) is Inf (C99).
#[inline(always)]
pub(crate) fn hypot<M: Madd>(x: f64, y: f64) -> f64 {
    let (a, b) = (x.abs(), y.abs());
    let (a, b) = if a >= b { (a, b) } else { (b, a) };
    // the common case: the squares neither overflow nor underflow (false
    // for a NaN, an infinity and a zero)
    if a < 1e150 && b > 1e-150 { return hypot_core::<M>(a, b); }
    if a.is_infinite() || b.is_infinite() { return f64::INFINITY; }
    if a.is_nan() || b.is_nan() { return x + y; }
    if b == 0.0 { return a; }
    // scale by a power of two (exact) into the safe range, and back
    let e = ((a.to_bits() >> 52) as i32 - 1023).clamp(-1000, 1000);
    hypot_core::<M>(a * dd::pow2(-e), b * dd::pow2(-e)) * dd::pow2(e)
}

#[inline(always)]
fn hypot_core<M: Madd>(a: f64, b: f64) -> f64 {
    let (p, pe) = M::two_prod(a, a);
    let (q, qe) = M::two_prod(b, b);
    let (s, se) = two_sum(p, q);
    let se = se + pe + qe;
    let h = s.sqrt();
    let (hh, he) = M::two_prod(h, h);
    h + (((s - hh) - he) + se) / (2.0 * h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_hold_their_identities() {
        let t = tables();
        // every entry: e^(-ln_c) is invc, and 2^(64/128) squared is 2
        for i in 0..LN_N {
            let back = exp_slow(dd::neg(t.ln_c[i]));
            assert!((back.hi - t.invc[i] + back.lo).abs() < 1e-30, "entry {i}");
            assert_eq!(t.invc[i], (t.invc[i] * 256.0).round() / 256.0, "8 bits at {i}");
        }
        // the e^x record of j = 64 (exponent shift undone) squared is 2
        let [sb, tail] = t.exp_rec[64].0;
        let h = f64::from_bits(sb.to_bits() + (64 << 45));
        let s = dd::mul(dd::two_sum(h, h * tail), dd::two_sum(h, h * tail));
        assert!((s.hi - 2.0 + s.lo).abs() < 1e-30);
    }
}


#[cfg(test)]
mod bench {
    use super::*;
    use super::super::Fused;
    #[test]
    #[ignore]
    #[cfg(target_arch = "x86_64")] // the timed loops are x86 FMA builds
    fn bench_pow_parts() {
        let xs: Vec<f64> = (0..2_000_000).map(|i| 0.1 + i as f64 * 2.5e-5).collect();
        let t = tables();
        let time = |name: &str, f: &dyn Fn(f64) -> f64| {
            let s = std::time::Instant::now();
            let mut acc = 0.0;
            for &x in &xs { acc += f(std::hint::black_box(x)); }
            std::hint::black_box(acc);
            eprintln!("PART {name:8} {:5.1} ns", s.elapsed().as_nanos() as f64 / xs.len() as f64);
        };
        for _ in 0..2 {
            time("tables", &|x| t.exp_rec[(x as usize) & 63].0[0] + tables().invc[0]);
            time("ln_ddP", &|x| ln_dd::<super::super::Plain>(x, t).0);
            time("exp_ddP", &|x| exp_dd::<super::super::Plain>(x, 1e-17, t));
            time("pow2", &|x| dd::pow2((x as i32) & 511));
            time("exp_dd", &|x| exp_dd::<Fused>(x, 1e-17, t));
            time("odd", &|x| odd_integer(x) as u8 as f64);
            time("powF", &|x| pow::<Fused>(x, 1.37));
            time("powP", &|x| pow::<super::super::Plain>(x, 1.37));
        }
        #[target_feature(enable = "fma")]
        unsafe fn inl_pow(xs: &[f64]) -> f64 { let mut a = 0.0; for &x in xs { a += pow::<Fused>(std::hint::black_box(x), 1.37); } a }
        #[target_feature(enable = "fma")]
        unsafe fn inl_ln(xs: &[f64]) -> f64 { let t = tables(); let mut a = 0.0; for &x in xs { a += ln_dd::<Fused>(std::hint::black_box(x), t).0; } a }
        #[target_feature(enable = "fma")]
        unsafe fn inl_exp(xs: &[f64]) -> f64 { let t = tables(); let mut a = 0.0; for &x in xs { a += exp_dd::<Fused>(std::hint::black_box(x), 1e-17, t); } a }
        for _ in 0..2 {
            for (n, f) in [("inl pow", inl_pow as unsafe fn(&[f64]) -> f64), ("inl ln", inl_ln), ("inl exp", inl_exp)] {
                let s = std::time::Instant::now();
                std::hint::black_box(unsafe { f(&xs) });
                eprintln!("PART {n:8} {:5.1} ns", s.elapsed().as_nanos() as f64 / xs.len() as f64);
            }
        }
    }
}
