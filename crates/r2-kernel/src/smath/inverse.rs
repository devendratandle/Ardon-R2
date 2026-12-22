#![allow(clippy::approx_constant, clippy::excessive_precision)] // fdlibm split constants, exact on purpose
//! asin, acos, atan (fdlibm e_asin.c, e_acos.c, s_atan.c: the vector
//! kernels' algorithms one lane wide).

use super::Madd;

const PIO2_HI: f64 = 1.570_796_326_794_896_558_00e+00;
const PIO2_LO: f64 = 6.123_233_995_736_766_035_87e-17;
const PIO4_HI: f64 = 7.853_981_633_974_482_789_99e-01;
const PI: f64 = 3.141_592_653_589_793_116_00e+00;

#[inline(always)]
fn hi_word(x: f64) -> f64 { f64::from_bits(x.to_bits() & 0xFFFF_FFFF_0000_0000) }

/// fdlibm's rational R(z) for asin/acos.
#[inline(always)]
fn acos_r<M: Madd>(z: f64) -> f64 {
    let p = z * M::fma(z, M::fma(z, M::fma(z, M::fma(z,
        M::fma(z, 3.479_331_075_960_211_675_70e-05, 7.915_349_942_898_145_321_76e-04),
        -4.005_553_450_067_941_140_27e-02), 2.012_125_321_348_629_258_81e-01),
        -3.255_658_186_224_009_154_05e-01), 1.666_666_666_666_666_574_15e-01);
    let q = M::fma(z, M::fma(z, M::fma(z, M::fma(z,
        7.703_815_055_590_193_527_91e-02, -6.882_839_716_054_532_930_30e-01),
        2.020_945_760_233_505_694_71e+00), -2.403_394_911_734_414_218_78e+00), 1.0);
    p / q
}

#[inline(always)]
pub(crate) fn acos<M: Madd>(x: f64) -> f64 {
    let a = x.abs();
    if !(a < 1.0) {
        return if a == 1.0 { if x > 0.0 { 0.0 } else { PI + 2.0 * PIO2_LO } } else { (x - x) / (x - x) };
    }
    if a < 0.5 {
        let r = acos_r::<M>(x * x);
        return PIO2_HI - (x - (PIO2_LO - x * r));
    }
    let z = (1.0 - a) * 0.5;
    let r = acos_r::<M>(z);
    let s = z.sqrt();
    if x < 0.0 { return PI - 2.0 * (s + (r * s - PIO2_LO)); }
    let df = hi_word(s);
    let cc = (z - df * df) / (s + df);
    2.0 * (df + (r * s + cc))
}

#[inline(always)]
pub(crate) fn asin<M: Madd>(x: f64) -> f64 {
    let a = x.abs();
    if !(a < 1.0) {
        return if a == 1.0 { x * PIO2_HI + x * PIO2_LO } else { (x - x) / (x - x) };
    }
    if a < 1e-8 { return x; }
    if a < 0.5 { return M::fma(x, acos_r::<M>(x * x), x); }
    let t = (1.0 - a) * 0.5;
    let r = acos_r::<M>(t);
    let s = t.sqrt();
    let v = if a >= 0.975 {
        PIO2_HI - (2.0 * (s + s * r) - PIO2_LO)
    } else {
        let df = hi_word(s);
        let cc = (t - df * df) / (s + df);
        let p = (2.0 * s) * r - (PIO2_LO - 2.0 * cc);
        PIO4_HI - (p - (PIO4_HI - 2.0 * df))
    };
    if x < 0.0 { -v } else { v }
}

const ATAN_HI: [f64; 4] = [4.636_476_090_008_060_935_15e-01, 7.853_981_633_974_482_789_99e-01,
    9.827_937_232_473_290_540_82e-01, 1.570_796_326_794_896_558_00e+00];
const ATAN_LO: [f64; 4] = [2.269_877_745_296_168_709_24e-17, 3.061_616_997_868_383_017_93e-17,
    1.390_331_103_123_099_845_16e-17, 6.123_233_995_736_766_035_87e-17];
const AT: [f64; 11] = [3.333_333_333_333_293_180_27e-01, -1.999_999_999_987_648_324_76e-01,
    1.428_571_427_250_346_637_11e-01, -1.111_111_040_546_235_578_80e-01,
    9.090_887_133_436_506_561_96e-02, -7.691_876_205_044_829_994_95e-02,
    6.661_073_137_387_531_206_69e-02, -5.833_570_133_790_573_486_45e-02,
    4.976_877_994_615_932_360_17e-02, -3.653_157_274_421_691_552_70e-02,
    1.628_582_011_536_578_236_23e-02];

/// atan(t) for t > 0 (fdlibm s_atan.c, vmath_trig.rs atan_pos with corr 0).
#[inline(always)]
fn atan_pos<M: Madd>(t: f64) -> f64 {
    let (num, den, hi, lo) = if t < 0.4375 { (t, 1.0, 0.0, 0.0) }
        else if t < 0.6875 { (2.0 * t - 1.0, 2.0 + t, ATAN_HI[0], ATAN_LO[0]) }
        else if t < 1.1875 { (t - 1.0, t + 1.0, ATAN_HI[1], ATAN_LO[1]) }
        else if t < 2.4375 { (t - 1.5, 1.0 + 1.5 * t, ATAN_HI[2], ATAN_LO[2]) }
        else { (-1.0, t, ATAN_HI[3], ATAN_LO[3]) };
    let x = num / den;
    let z = x * x;
    let w = z * z;
    let s1 = z * M::fma(w, M::fma(w, M::fma(w, M::fma(w, M::fma(w, AT[10], AT[8]), AT[6]), AT[4]), AT[2]), AT[0]);
    let s2 = w * M::fma(w, M::fma(w, M::fma(w, M::fma(w, AT[9], AT[7]), AT[5]), AT[3]), AT[1]);
    let xs = x * (s1 + s2) - lo;
    hi - (xs - x)
}

#[inline(always)]
pub(crate) fn atan<M: Madd>(x: f64) -> f64 {
    let a = x.abs();
    if a < 1e-18 || x.is_nan() { return x; } // atan x - x below half an ulp; keeps -0
    let v = atan_pos::<M>(a);
    if x < 0.0 { -v } else { v }
}

