#![allow(clippy::approx_constant, clippy::excessive_precision)] // fdlibm split constants, exact on purpose
//! sin, cos, tan: the vector kernels' algorithms (vmath_trig.rs ksin/kcos,
//! vmath_more.rs tan4) one lane wide, for |x| <= 1e6 with the same
//! three-part pi/2 reduction; past that the exact reduction in pio2.rs.

use super::pio2::reduce_huge;
use super::Madd;

const INVPIO2: f64 = 6.366_197_723_675_813_824_33e-01;
const P1: f64 = 1.570_796_326_734_125_614_17e+00;
const P2: f64 = 6.077_100_506_303_965_976_60e-11;
const P3: f64 = 2.022_266_248_711_166_455_80e-21;
const P3T: f64 = 8.478_427_660_368_899_569_97e-32;


#[inline(always)]
fn hi_word(x: f64) -> f64 { f64::from_bits(x.to_bits() & 0xFFFF_FFFF_0000_0000) }

/// (n mod 4, y, yt) with x - n pi/2 = y + yt; |x| <= 1e6 by three-part
/// Cody-Waite (n P1, n P2 exact), any finite x beyond by pio2.rs.
#[inline(always)]
fn reduce<M: Madd>(x: f64) -> (u32, f64, f64) {
    if x.abs() > 1e6 { return reduce_huge(x); }
    // n = nearest(x 2/pi); n mod 4 read from the shifted sum's low bits
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    let ns = x * INVPIO2 + SHIFT;
    let n = ns - SHIFT;
    let t = M::fma(-n, P1, x);
    let w = n * P2;
    let hi = t - w;
    let bb = hi - t;
    let e = (t - (hi - bb)) + ((0.0 - w) - bb);
    let lo = (e - n * P3) - n * P3T;
    let y = hi + lo;
    let yt = (hi - y) + lo;
    ((ns.to_bits() & 3) as u32, y, yt)
}

#[inline(always)]
fn ksin<M: Madd>(y: f64, yt: f64) -> f64 {
    let z = y * y;
    let v = z * y;
    let r = M::fma(z, M::fma(z, M::fma(z, M::fma(z,
        1.589_690_995_211_550_102_21e-10, -2.505_076_025_340_686_341_95e-08),
        2.755_731_370_707_006_767_89e-06), -1.984_126_982_985_794_931_34e-04),
        8.333_333_333_322_489_461_24e-03);
    let a = 0.5 * yt - v * r;
    let b = z * a - yt;
    y - (b - v * -1.666_666_666_666_663_243_48e-01)
}

#[inline(always)]
fn kcos<M: Madd>(y: f64, yt: f64) -> f64 {
    let z = y * y;
    let r = z * M::fma(z, M::fma(z, M::fma(z, M::fma(z,
        M::fma(z, -1.135_964_755_778_819_482_65e-11, 2.087_572_321_298_174_827_90e-09),
        -2.755_731_435_139_066_330_35e-07), 2.480_158_728_947_672_941_78e-05),
        -1.388_888_888_887_410_957_49e-03), 4.166_666_666_666_660_190_37e-02);
    let ay = y.abs();
    let qx = if ay < 0.3 { 0.0 } else if ay > 0.781_25 { 0.281_25 } else { hi_word(ay) * 0.25 };
    let hz = 0.5 * z - qx;
    (1.0 - qx) - (hz - (z * r - y * yt))
}

/// sin when `shift` is 0, cos when 1 (cos x = sin(x + pi/2)).
#[inline(always)]
fn sincos<M: Madd>(x: f64, shift: u32) -> f64 {
    let (n, y, yt) = reduce::<M>(x);
    let q = (n + shift) & 3;
    let v = if q & 1 == 1 { kcos::<M>(y, yt) } else { ksin::<M>(y, yt) };
    if q & 2 == 2 { -v } else { v }
}

#[inline(always)]
pub(crate) fn sin<M: Madd>(x: f64) -> f64 {
    if x.abs() < 1e-8 { return x; } // sin x - x is below half an ulp; keeps -0
    if !x.is_finite() { return x - x; } // NaN, and NaN for +-Inf
    sincos::<M>(x, 0)
}

#[inline(always)]
pub(crate) fn cos<M: Madd>(x: f64) -> f64 {
    if x.abs() < 1e-8 { return 1.0; }
    if !x.is_finite() { return x - x; }
    sincos::<M>(x, 1)
}

const T: [f64; 13] = [3.333_333_333_333_340_919_86e-01, 1.333_333_333_332_012_426_99e-01,
    5.396_825_397_622_605_213_77e-02, 2.186_948_829_485_954_245_99e-02, 8.863_239_823_599_300_057_37e-03,
    3.592_079_107_591_312_353_56e-03, 1.456_209_454_325_290_255_16e-03, 5.880_412_408_202_640_968_74e-04,
    2.464_631_348_184_699_068_12e-04, 7.817_944_429_395_570_923_00e-05, 7.140_724_913_826_081_903_05e-05,
    -1.855_863_748_552_754_566_54e-05, 2.590_730_518_636_337_128_84e-05];
const PIO4: f64 = 7.853_981_633_974_482_789_99e-01;
const PIO4LO: f64 = 3.061_616_997_868_383_017_93e-17;

#[inline(always)]
pub(crate) fn tan<M: Madd>(x: f64) -> f64 {
    if x.abs() < 1e-8 { return x; }
    if !x.is_finite() { return x - x; }
    let (n, y, yt) = reduce::<M>(x);
    let odd = n & 1 == 1;
    let iy = if odd { -1.0 } else { 1.0 };
    // |y| >= 0.6744: tan(pi/4 - y') form on the absolute value.
    let big = y.abs() >= f64::from_bits(0x3FE5_9428_0000_0000);
    let neg = y.is_sign_negative();
    let (xx, yy) = if big {
        let yta = if neg { -yt } else { yt };
        ((PIO4 - y.abs()) + (PIO4LO - yta), 0.0)
    } else { (y, yt) };
    let z = xx * xx;
    let w = z * z;
    let r = M::fma(w, M::fma(w, M::fma(w, M::fma(w, M::fma(w, T[11], T[9]), T[7]), T[5]), T[3]), T[1]);
    let v = z * M::fma(w, M::fma(w, M::fma(w, M::fma(w, M::fma(w, T[12], T[10]), T[8]), T[6]), T[4]), T[2]);
    let s = z * xx;
    let r = yy + z * (s * (r + v) + yy);
    let r = M::fma(T[0], s, r);
    let ww = xx + r;
    if big {
        let frac = (ww * ww) / (ww + iy) - r;
        let mag = iy - 2.0 * (xx - frac);
        return if neg { -mag } else { mag };
    }
    if !odd { return ww; }
    // -1/(x + r) carried in two pieces
    let zz = hi_word(ww);
    let vv = r - (zz - xx);
    let a = -1.0 / ww;
    let t = hi_word(a);
    let ss = M::fma(t, zz, 1.0);
    M::fma(a, M::fma(t, vv, ss), t)
}
