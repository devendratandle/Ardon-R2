//! R2's own scalar maths ("smath"): one value in, one value out, no system
//! maths library.
//!
//! Each function is written once, generic over how a multiply-add is done
//! (`Madd`): fused (one rounding) where the CPU has FMA — x86-64 with FMA
//! detected at run time, and every aarch64 — and as plain `a * b + c`
//! (fdlibm's own form, two roundings) elsewhere. Both are under 1 ulp from
//! the true value; between an FMA and a non-FMA machine the last bit may
//! differ (maintainer decision 2026-12-22: fastest per machine).
//!
//! On an FMA machine the fused path is the vector kernels' algorithm step
//! for step, so a value gets the same bits alone or inside a vector.
//! Special values follow C99 Annex F, as R gets them from its libm.

// `(x - x) / (x - x)` is how fdlibm raises NaN; pi/2 is split into exact parts.
#![allow(clippy::eq_op, clippy::approx_constant)]

mod explog;
mod inverse;
mod pio2;
mod logtab;
mod pow;
#[cfg(target_arch = "x86_64")]
mod tab_avx2;
#[cfg(target_arch = "x86_64")]
pub(crate) use tab_avx2::{exp4 as exp4_avx2, ln4 as ln4_avx2, log1p4 as log1p4_avx2};
mod trig;

/// How `a * b + c` is formed.
pub(crate) trait Madd {
    fn fma(a: f64, b: f64, c: f64) -> f64;
    /// a * b exactly, as (product, error).
    fn two_prod(a: f64, b: f64) -> (f64, f64);
    /// a * b + c exactly, where b has at most 26 significant bits, a * b is
    /// within a factor 2 of -c and the exact result is a double.
    fn mad_short(a: f64, b: f64, c: f64) -> f64;
}

/// One rounding (the FMA instruction; only inside FMA-enabled code).
pub(crate) struct Fused;
/// Two roundings, as fdlibm writes it.
pub(crate) struct Plain;

impl Madd for Fused {
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }
    #[inline(always)]
    fn two_prod(a: f64, b: f64) -> (f64, f64) { let p = a * b; (p, a.mul_add(b, -p)) }
    #[inline(always)]
    fn mad_short(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }
}
impl Madd for Plain {
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 { a * b + c }
    #[inline(always)]
    fn two_prod(a: f64, b: f64) -> (f64, f64) {
        // Dekker: split each factor into 26-bit halves
        let split = |v: f64| { let t = 134_217_729.0 * v; let h = t - (t - v); (h, v - h) };
        let p = a * b;
        let ((ah, al), (bh, bl)) = (split(a), split(b));
        (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
    }
    #[inline(always)]
    fn mad_short(a: f64, b: f64, c: f64) -> f64 {
        // a = ah + al (26 + 27 bits): ah b and al b exact, ah b + c exact
        // (Sterbenz), and the last sum is the exact, representable result
        let t = 134_217_729.0 * a;
        let ah = t - (t - a);
        (ah * b + c) + (a - ah) * b
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_fma() -> bool { std::is_x86_feature_detected!("fma") }

/// A public entry point: the fused body compiled with FMA enabled (x86-64,
/// picked at run time), always fused on aarch64, plain elsewhere.
macro_rules! entry {
    ($(#[$m:meta])* $name:ident => $md:ident :: $f:ident) => {
        $(#[$m])*
        #[inline]
        pub fn $name(x: f64) -> f64 {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "fma")]
                unsafe fn fused(x: f64) -> f64 { $md::$f::<Fused>(x) }
                // out of line too: inlined, it would make every caller save
                // and restore xmm6-15 (Windows) on each call, FMA or not
                #[inline(never)]
                fn plain(x: f64) -> f64 { $md::$f::<Plain>(x) }
                // SAFETY: FMA was detected at run time.
                if has_fma() { unsafe { fused(x) } } else { plain(x) }
            }
            #[cfg(target_arch = "aarch64")]
            { $md::$f::<Fused>(x) }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            { $md::$f::<Plain>(x) }
        }
    };
}

entry!(/// e^x.
    exp => explog::exp);
entry!(/// Natural logarithm.
    ln => logtab::ln);
entry!(/// Base-2 logarithm; exact at powers of two.
    log2 => explog::log2);
entry!(/// Base-10 logarithm.
    log10 => explog::log10);
entry!(/// e^x - 1, accurate near 0.
    expm1 => explog::expm1);
entry!(/// ln(1 + x), accurate near 0.
    log1p => logtab::log1p);
entry!(/// Sine (radians), any finite argument reduced exactly.
    sin => trig::sin);
entry!(/// Cosine (radians).
    cos => trig::cos);
entry!(/// Tangent (radians).
    tan => trig::tan);
entry!(/// Arcsine, in [-pi/2, pi/2].
    asin => inverse::asin);
entry!(/// Arccosine, in [0, pi].
    acos => inverse::acos);
entry!(/// Arctangent, in (-pi/2, pi/2).
    atan => inverse::atan);

macro_rules! entry2 {
    ($(#[$m:meta])* $name:ident => $md:ident :: $f:ident) => {
        $(#[$m])*
        #[inline]
        pub fn $name(x: f64, y: f64) -> f64 {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "fma")]
                unsafe fn fused(x: f64, y: f64) -> f64 { $md::$f::<Fused>(x, y) }
                #[inline(never)]
                fn plain(x: f64, y: f64) -> f64 { $md::$f::<Plain>(x, y) }
                // SAFETY: FMA was detected at run time.
                if has_fma() { unsafe { fused(x, y) } } else { plain(x, y) }
            }
            #[cfg(target_arch = "aarch64")]
            { $md::$f::<Fused>(x, y) }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            { $md::$f::<Plain>(x, y) }
        }
    };
}

entry2!(/// x^y (C99 Annex F special values), within ~0.51 ulp.
    pow => pow::pow);

/// out[i] = x[i]^y[i], with `y` of length 1 standing for every element.
/// Four lanes at a time where the CPU has AVX2 and FMA, with the bits of
/// `pow` element by element either way.
pub fn pow_slice(x: &[f64], y: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert!(x.len() == n && (y.len() == n || y.len() == 1), "pow_slice: lengths");
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static AVX2: OnceLock<bool> = OnceLock::new();
        if *AVX2.get_or_init(|| has_fma() && std::is_x86_feature_detected!("avx2")) {
            // SAFETY: AVX2 and FMA were detected at run time.
            return unsafe { tab_avx2::pow_slice(x, y, out) };
        }
    }
    for i in 0..n { out[i] = pow(x[i], if y.len() == 1 { y[0] } else { y[i] }); }
}
entry2!(/// sqrt(x^2 + y^2) without overflow or underflow.
    hypot => pow::hypot);

/// atan(y / x) in the right quadrant (double-double, scalar_hyper.rs).
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 { crate::scalar_hyper::atan2(y, x) }

/// `x^n` for an integer `n`. Use it, not `f64::powi`, when the base is a
/// constant: LLVM turns `10f64.powi(k)` into a call to the system `pow`.
#[inline]
pub fn powi(x: f64, n: i32) -> f64 { pow(x, n as f64) }

// The hyperbolics: R2's own double-double forms (scalar_hyper.rs and
// scalar_math.rs), here so that every scalar maths call has one home.
/// Hyperbolic sine.
#[inline]
pub fn sinh(x: f64) -> f64 { crate::scalar_hyper::sinh(x) }
/// Hyperbolic cosine.
#[inline]
pub fn cosh(x: f64) -> f64 { crate::scalar_hyper::cosh(x) }
/// Hyperbolic tangent.
#[inline]
pub fn tanh(x: f64) -> f64 { crate::scalar_hyper::tanh(x) }
/// Inverse hyperbolic sine.
#[inline]
pub fn asinh(x: f64) -> f64 { crate::scalar_math::asinh(x) }
/// Inverse hyperbolic cosine.
#[inline]
pub fn acosh(x: f64) -> f64 { crate::scalar_math::acosh(x) }
/// Inverse hyperbolic tangent.
#[inline]
pub fn atanh(x: f64) -> f64 { crate::scalar_math::atanh(x) }

#[cfg(test)]
pub(crate) use explog::{exp as exp_g, expm1 as expm1_g, log10 as log10_g, log2 as log2_g};
#[cfg(test)]
pub(crate) use logtab::{ln as ln_g, log1p as log1p_g};
#[cfg(test)]
pub(crate) use inverse::{acos as acos_g, asin as asin_g, atan as atan_g};
#[cfg(test)]
pub(crate) use trig::{cos as cos_g, sin as sin_g, tan as tan_g};
#[cfg(test)]
pub(crate) use pow::{hypot as hypot_g, pow as pow_g};
