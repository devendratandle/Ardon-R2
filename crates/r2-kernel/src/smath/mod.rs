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

mod explog;

/// How `a * b + c` is formed.
pub(crate) trait Madd {
    fn fma(a: f64, b: f64, c: f64) -> f64;
}

/// One rounding (the FMA instruction; only inside FMA-enabled code).
pub(crate) struct Fused;
/// Two roundings, as fdlibm writes it.
pub(crate) struct Plain;

impl Madd for Fused {
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }
}
impl Madd for Plain {
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 { a * b + c }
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
                // SAFETY: FMA was detected at run time.
                if has_fma() { unsafe { fused(x) } } else { $md::$f::<Plain>(x) }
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
    ln => explog::ln);
entry!(/// Base-2 logarithm; exact at powers of two.
    log2 => explog::log2);
entry!(/// Base-10 logarithm.
    log10 => explog::log10);

#[cfg(test)]
pub(crate) use explog::{exp as exp_g, ln as ln_g, log10 as log10_g, log2 as log2_g};
