//! R's default random number generator, so `set.seed(k)` gives the numbers
//! R gives: Mersenne-Twister (Matsumoto and Nishimura) seeded the way R's
//! RNG.c seeds it, `unif_rand` with R's fixup into (0, 1), `norm_rand` by
//! inversion (R's default `normal.kind`), `exp_rand` by Ahrens and Dieter
//! (1972), and `unif_index` by rejection on random bits (R >= 3.6's default
//! `sample.kind`). Ported from R's src/main/RNG.c and src/nmath/{snorm,
//! sexp}.c (GPL-2 or later).

use crate::rng::next_random;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER: u32 = 0x8000_0000;
const LOWER: u32 = 0x7fff_ffff;
const I2_32M1: f64 = 2.328_306_437_080_797e-10; // 1 / (2^32 - 1)

#[derive(Clone)]
pub struct Mt { mt: [u32; N], mti: usize }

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
        Mt { mt, mti: N }
    }

    fn genrand(&mut self) -> f64 {
        if self.mti >= N {
            let mag = |y: u32| if y & 1 == 1 { MATRIX_A } else { 0 };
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
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y as f64 * 2.328_306_436_538_696_3e-10 // [0, 1)
    }

    /// R's unif_rand: a draw strictly inside (0, 1).
    pub fn unif(&mut self) -> f64 {
        let x = self.genrand();
        if x <= 0.0 { 0.5 * I2_32M1 } else if 1.0 - x <= 0.0 { 1.0 - 0.5 * I2_32M1 } else { x }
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
pub fn unif_rand() -> f64 { with(Mt::unif) }
pub fn digest() -> u64 { peek(|m| m.digest()) }

// ── A compiled routine's draws (R's GetRNGstate ... PutRNGstate) ──────
//
// R keeps two states: .Random.seed, which every R-level function loads and
// saves, and the live C table. A routine such as optim's SANN loads the
// table once and draws from it; an R-level draw in between (an `rnorm` in
// the objective or the candidate generator) reloads .Random.seed into the
// table, discarding the routine's draws since; the routine's final
// PutRNGstate saves the table. STATE here is .Random.seed; C_LIVE the table
// with the VERSION it was last synced at.

static C_LIVE: Mutex<Option<(Mt, u64)>> = Mutex::new(None);

/// GetRNGstate at the start of a compiled routine.
pub fn c_begin() {
    let m = peek(|m| m.clone());
    *C_LIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some((m, VERSION.load(Ordering::Relaxed)));
}

/// unif_rand inside the routine.
pub fn c_unif() -> f64 {
    let v = VERSION.load(Ordering::Relaxed);
    let mut g = C_LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((m, sync)) = g.as_mut() else { drop(g); return unif_rand() };
    if *sync != v { *m = peek(|s| s.clone()); *sync = v; }
    m.unif()
}

/// norm_rand inside the routine (inversion, as `norm_rand`).
pub fn c_norm() -> f64 {
    const BIG: f64 = 134_217_728.0;
    let u = c_unif();
    let u = (BIG * u).trunc() + c_unif();
    crate::dist::qnorm_approx(u / BIG)
}

/// PutRNGstate at the end: the table becomes .Random.seed, unless R-level
/// draws came after the routine's last draw (then they are already it).
pub fn c_end() {
    if let Some((m, sync)) = C_LIVE.lock().unwrap_or_else(|e| e.into_inner()).take() {
        if sync == VERSION.load(Ordering::Relaxed) {
            *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(m);
        }
    }
}

/// The routine stopped with an error: R never reaches PutRNGstate.
pub fn c_abort() { C_LIVE.lock().unwrap_or_else(|e| e.into_inner()).take(); }

/// A standard normal by inversion: two uniforms make a 2^27-scaled value,
/// then qnorm (R's snorm.c, INVERSION).
pub fn norm_rand() -> f64 {
    const BIG: f64 = 134_217_728.0;
    let u = next_random();
    let u = (BIG * u).trunc() + next_random();
    crate::dist::qnorm_approx(u / BIG)
}

/// A standard exponential (Ahrens and Dieter 1972, R's sexp.c).
pub fn exp_rand() -> f64 {
    const Q: [f64; 16] = [0.6931471805599453, 0.9333736875190459, 0.9888777961838675,
        0.9984959252914960040, 0.9998292811061389, 0.9999833164100727, 0.9999985508586767,
        0.9999998906925558, 0.9999999924734159, 0.9999999995283275, 0.9999999999728814,
        0.9999999999985598, 0.9999999999999289, 0.9999999999999968, 0.9999999999999999, 1.0];
    let mut a = 0.0;
    let mut u = next_random();
    while u <= 0.0 || u >= 1.0 { u = next_random(); }
    loop {
        u += u;
        if u > 1.0 { break; }
        a += Q[0];
    }
    u -= 1.0;
    if u <= Q[0] { return a + u; }
    let mut i = 0;
    let mut umin = next_random();
    loop {
        let ustar = next_random();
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
    let bits = dn.log2().ceil() as i32;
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
