//! The table-driven kernels four lanes at a time (AVX2 + FMA). x^y: pow.rs's fast path written out
//! operation for operation, so every lane has the bits the scalar
//! `smath::pow` gives on an FMA machine. A group with a lane off that path
//! (x not positive normal, y not finite, a shortcut value, |y ln x| >= 708)
//! goes through the scalar function element by element.

use super::pow::{tables, Tables, INV_L, L1, L2, LN2_HI, LN2_LO, LN_OFF, SHIFT};
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn set(v: f64) -> __m256d { _mm256_set1_pd(v) }

#[inline(always)]
unsafe fn two_sum(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
    let s = _mm256_add_pd(a, b);
    let bb = _mm256_sub_pd(s, a);
    (s, _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(s, bb)), _mm256_sub_pd(b, bb)))
}

/// (invc, ln_c hi, ln_c lo) of four lanes: one 32-byte record a lane, then
/// a 4x4 transpose (three gathers cost more where gathers are slow).
#[inline(always)]
unsafe fn ln_rows(t: &Tables, idx: __m256i) -> (__m256d, __m256d, __m256d) {
    let (a, b) = (_mm256_castsi256_si128(idx), _mm256_extracti128_si256::<1>(idx));
    let row = |i: i64| _mm256_load_pd(t.ln_rec.as_ptr().add(i as usize) as *const f64);
    let (r0, r1) = (row(_mm_cvtsi128_si64(a)), row(_mm_extract_epi64::<1>(a)));
    let (r2, r3) = (row(_mm_cvtsi128_si64(b)), row(_mm_extract_epi64::<1>(b)));
    let (t0, t1) = (_mm256_unpacklo_pd(r0, r1), _mm256_unpackhi_pd(r0, r1)); // (inv, inv, lo, lo), (hi, hi, 0, 0)
    let (t2, t3) = (_mm256_unpacklo_pd(r2, r3), _mm256_unpackhi_pd(r2, r3));
    (_mm256_permute2f128_pd::<0x20>(t0, t2), _mm256_permute2f128_pd::<0x20>(t1, t3), _mm256_permute2f128_pd::<0x31>(t0, t2))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn pow4(x: __m256d, y: __m256d, t: &Tables) -> Option<__m256d> {
    let ax = _mm256_andnot_pd(set(-0.0), y);
    let ok = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(x, set(f64::MIN_POSITIVE), _CMP_GE_OQ), _mm256_cmp_pd(x, set(f64::MAX), _CMP_LE_OQ)),
        _mm256_cmp_pd(ax, set(f64::MAX), _CMP_LE_OQ));
    let short = _mm256_or_pd(
        _mm256_or_pd(_mm256_cmp_pd(y, set(2.0), _CMP_EQ_OQ), _mm256_cmp_pd(y, set(1.0), _CMP_EQ_OQ)),
        _mm256_or_pd(_mm256_cmp_pd(y, set(0.5), _CMP_EQ_OQ), _mm256_cmp_pd(x, set(1.0), _CMP_EQ_OQ)));
    if _mm256_movemask_pd(_mm256_andnot_pd(short, ok)) != 0xF { return None; }

    // ln x as lh + ll (pow.rs ln_dd)
    let (k, z, idx, _) = split(x);
    let (invc, lch, lcl) = ln_rows(t, idx);
    let r = _mm256_fmadd_pd(z, invc, set(-1.0));
    let q = _mm256_mul_pd(r, r);
    let qe = _mm256_fmsub_pd(r, r, q);
    let (hq, hqe) = (_mm256_mul_pd(set(-0.5), q), _mm256_mul_pd(set(-0.5), qe));
    let r4 = _mm256_mul_pd(q, q);
    let pa = _mm256_add_pd(_mm256_fmadd_pd(r, set(-0.25), set(1.0 / 3.0)),
        _mm256_mul_pd(q, _mm256_fmadd_pd(r, set(-1.0 / 6.0), set(0.2))));
    let pb = _mm256_add_pd(_mm256_fmadd_pd(r, set(-0.125), set(1.0 / 7.0)),
        _mm256_mul_pd(q, _mm256_fmadd_pd(r, set(-0.1), set(1.0 / 9.0))));
    let pl = _mm256_add_pd(pa, _mm256_mul_pd(r4, pb));
    let tail = _mm256_mul_pd(_mm256_mul_pd(r, q), pl);
    let (a, ae) = two_sum(_mm256_mul_pd(k, set(LN2_HI)), lch);
    let s = _mm256_add_pd(r, hq);
    let se = _mm256_sub_pd(hq, _mm256_sub_pd(s, r));
    let (c, ce) = two_sum(a, s);
    let lo = _mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(k, set(LN2_LO)), lcl), _mm256_add_pd(ae, ce)),
        _mm256_add_pd(_mm256_add_pd(se, hqe), tail));

    // y ln x as ph + plo (lo is not folded into c: the reduction takes it)
    let ph = _mm256_mul_pd(y, c);
    let plo = _mm256_add_pd(_mm256_fmsub_pd(y, c, ph), _mm256_mul_pd(y, lo));
    let aph = _mm256_andnot_pd(set(-0.0), ph);
    if _mm256_movemask_pd(_mm256_cmp_pd(aph, set(708.0), _CMP_LT_OQ)) != 0xF { return None; }
    Some(exp_core4::<true>(t, ph, plo))
}

/// out[i] = x[i]^y[i] (y broadcast when `y.len() == 1`).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn pow_slice(x: &[f64], y: &[f64], out: &mut [f64]) {
    let t = tables();
    let n = out.len();
    let ys = y.len() == 1;
    let yv = |i: usize| if ys { set(y[0]) } else { _mm256_loadu_pd(y.as_ptr().add(i)) };
    let yi = |i: usize| if ys { y[0] } else { y[i] };
    let mut i = 0;
    while i + 4 <= n {
        match pow4(_mm256_loadu_pd(x.as_ptr().add(i)), yv(i), t) {
            Some(v) => _mm256_storeu_pd(out.as_mut_ptr().add(i), v),
            None => for j in i..i + 4 { out[j] = super::pow(x[j], yi(j)); },
        }
        i += 4;
    }
    for j in i..n { out[j] = super::pow(x[j], yi(j)); }
}

/// (k, z, idx) of logtab.rs/pow.rs: x = 2^k z, the piece of z in the table.
#[inline(always)]
unsafe fn split(x: __m256d) -> (__m256d, __m256d, __m256i, __m256i) {
    let ix = _mm256_castpd_si256(x);
    let tmp = _mm256_sub_epi64(ix, _mm256_set1_epi64x(LN_OFF as i64));
    let idx = _mm256_and_si256(_mm256_srli_epi64(tmp, 44), _mm256_set1_epi64x(0xFF));
    // k = tmp >> 52 (arithmetic): biased by 1023 so a logical shift serves
    let kb = _mm256_srli_epi64(_mm256_add_epi64(tmp, _mm256_set1_epi64x(1023 << 52)), 52);
    let two52 = set(4_503_599_627_370_496.0);
    let k = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(kb, _mm256_castpd_si256(two52))), two52), set(1023.0));
    let top = _mm256_set1_epi64x(0xFFF0_0000_0000_0000u64 as i64);
    (k, _mm256_castsi256_pd(_mm256_sub_epi64(ix, _mm256_and_si256(tmp, top))), idx, kb)
}

/// ln of four lanes (logtab.rs `core`), or None when a lane is not
/// positive, normal and finite.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn ln4(x: __m256d) -> Option<__m256d> {
    let inside = _mm256_and_pd(_mm256_cmp_pd(x, set(f64::MIN_POSITIVE), _CMP_GE_OQ), _mm256_cmp_pd(x, set(f64::MAX), _CMP_LE_OQ));
    if _mm256_movemask_pd(inside) != 0xF { return None; }
    Some(ln_core4::<false>(x, set(0.0)))
}

/// logtab.rs `core_cc`, four lanes: ln(x + cc) (CC) or ln x.
#[inline(always)]
unsafe fn ln_core4<const CC: bool>(x: __m256d, cc: __m256d) -> __m256d {
    let t = tables();
    let (k, z, idx, kb) = split(x);
    let (invc, lch, lcl) = ln_rows(t, idx);
    let r = _mm256_fmadd_pd(z, invc, set(-1.0));
    let q = _mm256_mul_pd(r, r);
    let pa = _mm256_add_pd(_mm256_fmadd_pd(r, set(1.0 / 3.0), set(-0.5)), _mm256_mul_pd(q, _mm256_fmadd_pd(r, set(0.2), set(-0.25))));
    let pb = _mm256_add_pd(_mm256_fmadd_pd(r, set(1.0 / 7.0), set(-1.0 / 6.0)), _mm256_mul_pd(q, set(-0.125)));
    let p = _mm256_add_pd(pa, _mm256_mul_pd(_mm256_mul_pd(q, q), pb));
    let kh = _mm256_mul_pd(k, set(LN2_HI));
    let a = _mm256_add_pd(kh, lch);
    let ae = _mm256_sub_pd(lch, _mm256_sub_pd(a, kh));
    let s = _mm256_add_pd(a, r);
    let se = _mm256_sub_pd(r, _mm256_sub_pd(s, a));
    let lo = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(k, set(LN2_LO)), lcl), _mm256_add_pd(ae, se)), _mm256_mul_pd(q, p));
    if !CC { return _mm256_add_pd(s, lo); }
    // 2^-k: 1023 - k = 2046 - (k + 1023)
    let inv = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_sub_epi64(_mm256_set1_epi64x(2046), kb), 52));
    let corr = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(cc, invc), inv), _mm256_sub_pd(set(1.0), r));
    _mm256_add_pd(s, _mm256_add_pd(lo, corr))
}

/// log1p of four lanes (logtab.rs `log1p`), or None when a lane is outside
/// (-1, 2^53) or zero.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn log1p4(x: __m256d) -> Option<__m256d> {
    let inside = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(x, set(-1.0), _CMP_GT_OQ), _mm256_cmp_pd(x, set(9_007_199_254_740_992.0), _CMP_LT_OQ)),
        _mm256_cmp_pd(x, set(0.0), _CMP_NEQ_OQ));
    if _mm256_movemask_pd(inside) != 0xF { return None; }
    let u = _mm256_add_pd(set(1.0), x);
    let bb = _mm256_sub_pd(u, set(1.0));
    let cc = _mm256_add_pd(_mm256_sub_pd(set(1.0), _mm256_sub_pd(u, bb)), _mm256_sub_pd(x, bb));
    Some(ln_core4::<true>(u, cc))
}

/// e^(x + lo) of four lanes in the normal range: pow.rs `exp_parts` and
/// `exp_finish` step for step. One 16-byte record a lane, transposed.
#[inline(always)]
unsafe fn exp_core4<const LO: bool>(t: &Tables, x: __m256d, lo: __m256d) -> __m256d {
    let ks = _mm256_fmadd_pd(x, set(INV_L), set(SHIFT));
    let k = _mm256_sub_epi64(_mm256_castpd_si256(ks), _mm256_set1_epi64x(SHIFT.to_bits() as i64));
    let kk = _mm256_sub_pd(ks, set(SHIFT));
    let r = _mm256_fnmadd_pd(kk, set(L2), _mm256_fnmadd_pd(kk, set(L1), x));
    let r = if LO { _mm256_add_pd(r, lo) } else { r };
    let idx = _mm256_and_si256(k, _mm256_set1_epi64x(127));
    let (a, b) = (_mm256_castsi256_si128(idx), _mm256_extracti128_si256::<1>(idx));
    let row = |i: i64| _mm_load_pd(t.exp_rec.as_ptr().add(i as usize) as *const f64);
    let r02 = _mm256_set_m128d(row(_mm_cvtsi128_si64(b)), row(_mm_cvtsi128_si64(a))); // (s0, t0, s2, t2)
    let r13 = _mm256_set_m128d(row(_mm_extract_epi64::<1>(b)), row(_mm_extract_epi64::<1>(a)));
    let (sj, tail) = (_mm256_unpacklo_pd(r02, r13), _mm256_unpackhi_pd(r02, r13));
    let r2 = _mm256_mul_pd(r, r);
    let p = _mm256_mul_pd(r2, _mm256_add_pd(_mm256_fmadd_pd(r, set(1.0 / 6.0), set(0.5)),
        _mm256_mul_pd(r2, _mm256_fmadd_pd(r, set(1.0 / 120.0), set(1.0 / 24.0)))));
    let tmp = _mm256_add_pd(_mm256_add_pd(tail, r), p);
    let s = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(sj), _mm256_slli_epi64::<45>(k)));
    _mm256_fmadd_pd(s, tmp, s)
}

/// e^x of four lanes (explog.rs `exp` inside [-708, 709]), or None when a
/// lane is outside (NaN included).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn exp4(x: __m256d) -> Option<__m256d> {
    let inside = _mm256_and_pd(_mm256_cmp_pd(x, set(-708.0), _CMP_GE_OQ), _mm256_cmp_pd(x, set(709.0), _CMP_LE_OQ));
    if _mm256_movemask_pd(inside) != 0xF { return None; }
    Some(exp_core4::<false>(tables(), x, _mm256_setzero_pd()))
}
