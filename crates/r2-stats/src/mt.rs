//! R's default random number generator, so `set.seed(k)` gives the numbers
//! R gives: Mersenne-Twister (Matsumoto and Nishimura) seeded the way R's
//! RNG.c seeds it, `unif_rand` with R's fixup into (0, 1), `norm_rand` by
//! inversion (R's default `normal.kind`), `exp_rand` by Ahrens and Dieter
//! (1972), and `unif_index` by rejection on random bits (R >= 3.6's default
//! `sample.kind`). Ported from R's src/main/RNG.c and src/nmath/{snorm,
//! sexp}.c (GPL-2 or later).

use r2_kernel::smath;
use crate::rng::next_random;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER: u32 = 0x8000_0000;
const LOWER: u32 = 0x7fff_ffff;
const I2_32M1: f64 = 2.328_306_437_080_797e-10; // 1 / (2^32 - 1)

/// The state, and the 624 draws made from it at the last regeneration.
#[derive(Clone)]
pub struct Mt { mt: [u32; N], mti: usize, out: [f64; N] }

impl Mt {
    /// `set.seed(seed)`: 50 scrambling steps of the LCG s -> 69069 s + 1,
    /// then 625 more fill R's seed vector (the first slot is the position,
    /// which FixupSeeds sets to 624 so the first draw regenerates).
    pub fn from_seed(seed: i32) -> Mt {
        let mut s = seed as u32;
        for _ in 0..50 { s = s.wrapping_mul(69069).wrapping_add(1); }
        s = s.wrapping_mul(69069).wrapping_add(1); // the position slot
        let mut mt = [0u32; N];
        for v in mt.iter_mut() { s = s.wrapping_mul(69069).wrapping_add(1); *v = s; }
        Mt { mt, mti: N, out: [0.0; N] }
    }

    /// The next 624 states, and the draws they give, a block at a time so
    /// the compiler can vectorise both.
    #[inline(never)]
    fn regenerate(&mut self) {
        let mag = |y: u32| (y & 1).wrapping_neg() & MATRIX_A;
        for kk in 0..N - M {
            let y = (self.mt[kk] & UPPER) | (self.mt[kk + 1] & LOWER);
            self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ mag(y);
        }
        for kk in N - M..N - 1 {
            let y = (self.mt[kk] & UPPER) | (self.mt[kk + 1] & LOWER);
            self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ mag(y);
        }
        let y = (self.mt[N - 1] & UPPER) | (self.mt[0] & LOWER);
        self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ mag(y);
        self.mti = 0;
        for (o, &s) in self.out.iter_mut().zip(&self.mt) {
            let mut y = s;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            y ^= y >> 18;
            // [0, 1); R's fixup_rand moves a 0 inside. The largest value,
            // 1 - 2^-32, needs none.
            let x = y as f64 * 2.328_306_436_538_696_3e-10;
            *o = if x <= 0.0 { 0.5 * I2_32M1 } else { x };
        }
    }

    /// R's unif_rand: a draw strictly inside (0, 1).
    #[inline]
    pub fn unif(&mut self) -> f64 {
        if self.mti >= N { self.regenerate(); }
        let x = self.out[self.mti];
        self.mti += 1;
        x
    }

    /// A 64-bit digest of the state, for callers that seed their own
    /// streams from R2's (random forests, parallel workers).
    fn digest(&self) -> u64 {
        let i = self.mti % N;
        ((self.mt[i] as u64) << 32 | self.mt[(i + 1) % N] as u64) ^ (self.mti as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}

/// The session's stream. R2 starts as if `set.seed(12345)` had run, so a
/// script without `set.seed` is reproducible too (R seeds from the clock).
static STATE: Mutex<Option<Mt>> = Mutex::new(None);

/// Bumped by every R-level draw and by set.seed (see the C section below).
static VERSION: AtomicU64 = AtomicU64::new(0);

fn peek<R>(f: impl FnOnce(&mut Mt) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(|| Mt::from_seed(12345)))
}

fn with<R>(f: impl FnOnce(&mut Mt) -> R) -> R {
    VERSION.fetch_add(1, Ordering::Relaxed);
    peek(f)
}

pub fn set_seed(seed: i32) {
    VERSION.fetch_add(1, Ordering::Relaxed);
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Mt::from_seed(seed));
}
pub fn unif_rand() -> f64 {
    match HELD.with(|h| h.borrow_mut().as_mut().map(Mt::unif)) {
        Some(u) => u,
        None => with(Mt::unif),
    }
}

thread_local! {
    /// The session's stream while this thread holds it (see [`hold`]).
    static HELD: std::cell::RefCell<Option<Mt>> = const { std::cell::RefCell::new(None) };
}

/// Run `f`, a generator's loop, with the session's stream in this thread's
/// hands: one lock for the whole vector, where a lock for each draw cost more
/// than the draw. `f` must only draw (`unif_rand` and what is built on it):
/// other threads wait, and `set_seed` or `digest` inside it would wait forever.
pub(crate) fn hold<R>(f: impl FnOnce() -> R) -> R {
    if HELD.with(|h| h.borrow().is_some()) { return f(); }
    /// Puts the stream back, also when `f` panics.
    struct Back(std::sync::MutexGuard<'static, Option<Mt>>);
    impl Drop for Back {
        fn drop(&mut self) { *self.0 = HELD.with(|h| h.borrow_mut().take()); }
    }
    VERSION.fetch_add(1, Ordering::Relaxed);
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.take().unwrap_or_else(|| Mt::from_seed(12345));
    HELD.with(|h| *h.borrow_mut() = Some(m));
    let _back = Back(g);
    f()
}
pub fn digest() -> u64 { peek(|m| m.digest()) }

// ── A compiled routine's draws (R's GetRNGstate ... PutRNGstate) ──────
//
// R keeps two states: .Random.seed, which every R-level function loads and
// saves, and the live C table. A routine such as optim's SANN loads the
// table once and draws from it; an R-level draw in between (an `rnorm` in
// the objective or the candidate generator) reloads .Random.seed into the
// table, discarding the routine's draws since; the routine's final
// PutRNGstate saves the table. STATE here is .Random.seed; C_LIVE the table
// with the VERSION it was last synced at. Blocks use it through
// [`RngSection`], never directly.

static C_LIVE: Mutex<Option<(Mt, u64)>> = Mutex::new(None);

fn c_begin() {
    let m = peek(|m| m.clone());
    *C_LIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some((m, VERSION.load(Ordering::Relaxed)));
}

fn c_unif() -> f64 {
    let v = VERSION.load(Ordering::Relaxed);
    let mut g = C_LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((m, sync)) = g.as_mut() else { drop(g); return unif_rand() };
    if *sync != v { *m = peek(|s| s.clone()); *sync = v; }
    m.unif()
}

fn c_end() {
    if let Some((m, sync)) = C_LIVE.lock().unwrap_or_else(|e| e.into_inner()).take() {
        if sync == VERSION.load(Ordering::Relaxed) {
            *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(m);
        }
    }
}

fn c_abort() { C_LIVE.lock().unwrap_or_else(|e| e.into_inner()).take(); }

/// The RNG block for any compiled routine that draws random numbers while
/// it may call back into R code (optimisers, resampling with a user
/// statistic, simulations with user callbacks): `begin` is R's GetRNGstate,
/// `finish` its PutRNGstate. Dropped without `finish` (the routine stopped
/// with an error), the section's draws are discarded, as R never reaches
/// PutRNGstate. One section at a time.
pub struct RngSection { done: bool }

impl RngSection {
    pub fn begin() -> RngSection { c_begin(); RngSection { done: false } }
    /// unif_rand on the live table.
    pub fn unif(&mut self) -> f64 { c_unif() }
    /// norm_rand (inversion) on the live table.
    pub fn norm(&mut self) -> f64 { norm_from(c_unif) }
    /// exp_rand (Ahrens-Dieter) on the live table.
    pub fn exp(&mut self) -> f64 { exp_from(c_unif) }
    /// PutRNGstate: the section's state becomes .Random.seed.
    pub fn finish(mut self) { self.done = true; c_end(); }
}

impl Drop for RngSection {
    fn drop(&mut self) { if !self.done { c_abort(); } }
}

/// A standard normal by inversion: two uniforms make a 2^27-scaled value,
/// then qnorm (R's snorm.c, INVERSION).
pub fn norm_rand() -> f64 { norm_from(next_random) }

/// The probability `norm_rand` inverts, for a caller that draws the whole
/// vector first and inverts it afterwards.
pub(crate) fn norm_prob() -> f64 { norm_prob_from(next_random) }

fn norm_prob_from(mut u: impl FnMut() -> f64) -> f64 {
    const BIG: f64 = 134_217_728.0;
    let a = u();
    ((BIG * a).trunc() + u()) / BIG
}

fn norm_from(u: impl FnMut() -> f64) -> f64 { crate::dist::qnorm_approx(norm_prob_from(u)) }

/// A standard exponential (Ahrens and Dieter 1972, R's sexp.c).
pub fn exp_rand() -> f64 { exp_from(next_random) }

fn exp_from(mut next: impl FnMut() -> f64) -> f64 {
    const Q: [f64; 16] = [std::f64::consts::LN_2, 0.9333736875190459, 0.9888777961838675,
        0.9984959252914960040, 0.9998292811061389, 0.9999833164100727, 0.9999985508586767,
        0.9999998906925558, 0.9999999924734159, 0.9999999995283275, 0.9999999999728814,
        0.9999999999985598, 0.9999999999999289, 0.9999999999999968, 0.9999999999999999, 1.0];
    let mut a = 0.0;
    let mut u = next();
    while u <= 0.0 || u >= 1.0 { u = next(); }
    loop {
        u += u;
        if u > 1.0 { break; }
        a += Q[0];
    }
    u -= 1.0;
    if u <= Q[0] { return a + u; }
    let mut i = 0;
    let mut umin = next();
    loop {
        let ustar = next();
        if umin > ustar { umin = ustar; }
        i += 1;
        if u <= Q[i] { break; }
    }
    a + umin * Q[0]
}

/// R_unif_index: a uniform integer in [0, dn), by rejection on the next
/// power of two (sample.kind = "Rejection").
pub fn unif_index(dn: f64) -> f64 {
    if dn <= 0.0 { return 0.0; }
    // ceil(log2(dn)); a population of 2^31 or more needs the logarithm
    let bits = if dn < 2_147_483_648.0 { 32 - (dn.ceil() as u32 - 1).leading_zeros() as i32 } else { smath::log2(dn).ceil() as i32 };
    loop {
        let mut v: i64 = 0;
        let mut n = 0;
        while n <= bits {
            let v1 = (next_random() * 65536.0).floor() as i64;
            v = 65536 * v + v1;
            n += 16;
        }
        let dv = (v & ((1i64 << bits) - 1)) as f64;
        if dn > dv { return dv; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// set.seed(42); runif(3) in R 4.5.3.
    #[test]
    fn matches_r_runif() {
        let mut m = Mt::from_seed(42);
        let got: Vec<f64> = (0..3).map(|_| m.unif()).collect();
        let want = [0.914_806_043_496_355_5, 0.937_075_413_297_861_8, 0.286_139_534_786_343_57];
        for (g, w) in got.iter().zip(&want) { assert!((g - w).abs() < 1e-15, "{g} vs {w}"); }
    }
}

#[cfg(test)]
mod section_tests {
    use super::*;

    /// One test fn: the session stream is process-global.
    #[test]
    fn section_follows_r() {
        // finished: the same draws as R-level ones, and the stream moves on
        set_seed(42);
        let plain: Vec<f64> = (0..3).map(|_| unif_rand()).collect();
        let after_plain = unif_rand();
        set_seed(42);
        let mut s = RngSection::begin();
        let drawn: Vec<f64> = (0..3).map(|_| s.unif()).collect();
        s.finish();
        assert_eq!(plain, drawn);
        assert_eq!(unif_rand(), after_plain);
        // dropped (an error): .Random.seed is untouched
        set_seed(7);
        let first = unif_rand();
        set_seed(7);
        { let mut s = RngSection::begin(); s.unif(); s.unif(); }
        assert_eq!(unif_rand(), first);
        // an R-level draw inside the section reloads .Random.seed
        set_seed(9);
        let a = unif_rand();
        let b = unif_rand();
        set_seed(9);
        let mut s = RngSection::begin();
        assert_eq!(s.unif(), a);   // live table draws a
        assert_eq!(unif_rand(), a); // R-level: reloads the seed, draws a again
        assert_eq!(s.unif(), b);   // the table now follows the reloaded state
        s.finish();
        // held for a whole loop, also nested: the same draws, and the stream
        // moves on; a panic inside puts the stream back
        set_seed(42);
        let held: Vec<f64> = hold(|| (0..3).map(|_| hold(unif_rand)).collect());
        assert_eq!(held, plain);
        assert_eq!(unif_rand(), after_plain);
        set_seed(42);
        assert!(std::panic::catch_unwind(|| hold(|| { unif_rand(); panic!("stop") })).is_err());
        assert_eq!(unif_rand(), plain[1]);
    }
}
