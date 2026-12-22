//! ln x, table-driven, no division: pow.rs's 256 points with invc = 1/c to
//! 8 bits, so r = z invc - 1 is one exact double; ln x = k ln2 + ln(1/invc)
//! + ln(1 + r), the last by its series to r^8 (|r| < 0.0054). Each piece's
//! ln(1/invc) is 0 (the pieces next to 1, where invc rounds to 1) or larger
//! than any of its |r|, so the two leading sums are the fast exact form.
//! Error under 0.51 ulp (smath_tests.rs measures it on both paths).

use super::pow::{tables, LN2_HI, LN2_LO, LN_OFF};
use super::Madd;

/// ln x for x positive, normal, finite; `k0` the exponent of a prescale.
#[inline(always)]
pub(super) fn core<M: Madd>(x: f64, k0: f64) -> f64 { core_cc::<M, false>(x, k0, 0.0) }

/// ln(x + cc) with cc below half an ulp of x (CC): the correction cc / x,
/// from invc 2^-k (1 - r) for 1/x (relative error r^2, on a term of 2^-53).
#[inline(always)]
fn core_cc<M: Madd, const CC: bool>(x: f64, k0: f64, cc: f64) -> f64 {
    let t = tables();
    let ix = x.to_bits();
    let tmp = ix.wrapping_sub(LN_OFF);
    let idx = ((tmp >> 44) & 0xFF) as usize;
    let ki = (tmp as i64) >> 52;
    let k = ki as f64 + k0;
    let z = f64::from_bits(ix.wrapping_sub(tmp & 0xFFF0_0000_0000_0000));
    let r = M::mad_short(z, t.invc[idx], -1.0);
    // -r^2/2 + r^3/3 - ... - r^8/8, Estrin
    let q = r * r;
    let p = (M::fma(r, 1.0 / 3.0, -0.5) + q * M::fma(r, 0.2, -0.25))
        + (q * q) * (M::fma(r, 1.0 / 7.0, -1.0 / 6.0) + q * -0.125);
    let lc = t.ln_c[idx];
    let kh = k * LN2_HI; // exact: 11 + 32 bits
    let a = kh + lc.hi;
    let ae = lc.hi - (a - kh); // |kh| >= |lc| or kh = 0
    let s = a + r;
    let se = r - (s - a); // |a| >= |r| or a = 0
    let lo = ((k * LN2_LO + lc.lo) + (ae + se)) + q * p;
    if !CC { return s + lo; }
    let inv = f64::from_bits(((1023 - ki) as u64) << 52); // 2^-k (k0 = 0 here)
    s + (lo + ((cc * t.invc[idx]) * inv) * (1.0 - r))
}

/// ln(1 + x): u = 1 + x rounded and its error cc exact, then ln(u + cc).
#[inline(always)]
pub(crate) fn log1p<M: Madd>(x: f64) -> f64 {
    if x > -1.0 && x < 9_007_199_254_740_992.0 && x != 0.0 {
        let u = 1.0 + x;
        let bb = u - 1.0;
        let cc = (1.0 - (u - bb)) + (x - bb); // 1 + x = u + cc exactly
        return core_cc::<M, true>(u, 0.0, cc);
    }
    if x == 0.0 || x.is_nan() { return x + x; } // keeps -0
    if x == -1.0 { return f64::NEG_INFINITY; }
    if x < -1.0 { return f64::NAN; }
    ln::<M>(x) // past 2^53 ln(1 + x) and ln x agree to far below an ulp
}

#[inline(always)]
pub(crate) fn ln<M: Madd>(x: f64) -> f64 {
    if x.to_bits().wrapping_sub(0x0010_0000_0000_0000) < 0x7FE0_0000_0000_0000 { return core::<M>(x, 0.0); }
    if x.is_nan() { return x + x; }
    if x == 0.0 { return f64::NEG_INFINITY; }
    if x < 0.0 { return f64::NAN; }
    if x == f64::INFINITY { return x; }
    core::<M>(x * 18_014_398_509_481_984.0, -54.0) // subnormal: scale by 2^54
}

#[cfg(test)]
mod tests {
    use super::super::pow::{tables, LN_N, LN_OFF};

    /// The fast sums need, per piece, ln(1/invc) = 0 or |ln(1/invc)| >= |r|.
    #[test]
    fn every_piece_allows_the_fast_sums() {
        let t = tables();
        for i in 0..LN_N {
            let lo = f64::from_bits(LN_OFF + ((i as u64) << 44));
            let hi = f64::from_bits(LN_OFF + ((i as u64 + 1) << 44));
            let rmax = (lo * t.invc[i] - 1.0).abs().max((hi * t.invc[i] - 1.0).abs());
            assert!(rmax < 0.0078, "piece {i}: |r| up to {rmax}"); // r exact needs |r| < 2^-7
            let l = t.ln_c[i].hi;
            assert!(l == 0.0 || l.abs() >= rmax, "piece {i}: ln c {l:e} against |r| {rmax:e}");
        }
    }
}
