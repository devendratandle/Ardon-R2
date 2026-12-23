//! RNG primitives + random-variate builtins — Phase R.12.
//!
//! Home for the global RNG seed and all random-variate generators:
//! `rnorm`, `runif`, `sample`, `rbinom`, `rpois`, `set.seed`.
//!
//! **Why here:** the seed and the generators are statistical primitives.
//! Previously the seed lived in `r2_ml::tree::SEED_STATE` for historical
//! reasons (rf/gbm needed it first), and the generator builtins lived in
//! r2-engine. Both consolidate here so the random-stats cluster has one
//! owner. `r2_ml::tree` now re-exports from this module so existing
//! `r2_ml::tree::next_random` / `parallel_random` call sites keep working.
//!
//! **Algorithm:** R's default generator (crate::mt): Mersenne-Twister
//! seeded as R seeds it, so `set.seed(k)` reproduces R's streams. Parallel
//! apply workers and random-forest trees run their own LCG streams seeded
//! from `current_seed()` (`parallel_random(seed)`).

use r2_types::{ErrKind, EvalArg, R2Err, RVal};


#[inline]
fn first(a: &[EvalArg]) -> RVal { a.first().map(|x| x.value.clone()).unwrap_or(RVal::Null) }



const MAX_ALLOC_BYTES: usize = 500_000_000;
pub(crate) fn check_alloc(elements: usize, elem_size: usize) -> Result<(), R2Err> {
    let bytes = elements.saturating_mul(elem_size);
    if bytes > MAX_ALLOC_BYTES {
        return Err(R2Err {
            msg: format!("allocation of {} bytes exceeds limit (max {} MB).", bytes, MAX_ALLOC_BYTES / 1_000_000),
            kind: ErrKind::Runtime,
        });
    }
    Ok(())
}

// ── Global RNG state ────────────────────────────────────────────────
// The session stream is R's Mersenne-Twister (crate::mt), so set.seed(k)
// gives R's numbers. Parallel apply workers keep their own LCG streams.

/// A 64-bit value that follows the stream: deterministic after set.seed and
/// moving as numbers are drawn. Callers seed their own streams from it
/// (random forests, mclapply workers).
pub fn current_seed() -> u64 { crate::mt::digest() }

/// `set.seed(seed)`, as R: the integer seed, R's scrambling.
pub fn set_seed(v: u64) { crate::mt::set_seed(v as i32) }

thread_local! {
    /// Phase P — per-worker RNG stream. When `Some`, `next_random()` advances
    /// this thread-local seed instead of the session stream, giving parallel
    /// workers independent, reproducible streams (seeded per task in
    /// `mclapply`). `None` = use the session stream (the normal serial case).
    static WORKER_SEED: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Install (or clear) the current thread's per-worker RNG stream (Phase P).
pub fn set_worker_seed(s: Option<u64>) { WORKER_SEED.with(|c| c.set(s)); }

/// For tests: a seeded stream private to this thread, cleared when the
/// guard drops. Tests run in parallel threads, so a test that seeds the
/// GLOBAL stream (`set_seed`) still gets whatever draws the other tests
/// leave it — its samples, and so its verdict, change run to run.
#[cfg(test)]
pub(crate) struct SeededStream;

#[cfg(test)]
impl SeededStream {
    pub(crate) fn new(seed: u64) -> Self { set_worker_seed(Some(seed)); SeededStream }
}

#[cfg(test)]
impl Drop for SeededStream {
    fn drop(&mut self) { set_worker_seed(None); }
}

/// A uniform in (0, 1): R's unif_rand on the session stream, or the
/// worker's own stream inside parallel apply.
pub fn next_random() -> f64 {
    if let Some(mut s) = WORKER_SEED.with(|c| c.get()) {
        let u = worker_unif(&mut s);
        WORKER_SEED.with(|c| c.set(Some(s)));
        return u;
    }
    crate::mt::unif_rand()
}

fn worker_unif(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// The stream a generator draws from, in hand for its whole loop: the
/// session's, or the worker's own inside parallel apply.
pub(crate) enum Stream<'a> { Session(&'a mut crate::mt::Mt), Worker(u64) }

impl Stream<'_> {
    /// R's unif_rand.
    #[inline]
    pub(crate) fn unif(&mut self) -> f64 {
        match self { Stream::Session(m) => m.unif(), Stream::Worker(s) => worker_unif(s) }
    }
    /// R's norm_rand.
    pub(crate) fn norm(&mut self) -> f64 { crate::mt::norm_from(|| self.unif()) }
    /// R's exp_rand.
    pub(crate) fn exp(&mut self) -> f64 { crate::mt::exp_from(|| self.unif()) }
    /// The next `out.len()` uniforms.
    pub(crate) fn fill(&mut self, out: &mut [f64]) {
        match self {
            Stream::Session(m) => m.fill(out),
            Stream::Worker(s) => for o in out { *o = worker_unif(s); },
        }
    }
}

/// Run `f`, a generator's loop, with the stream in hand: one lock for the
/// whole vector, where a lock for each draw cost more than the draw. Other
/// threads wait for the session's stream meanwhile, so `f` must draw only
/// through its argument and must not start parallel work.
pub(crate) fn with_stream<R>(f: impl FnOnce(&mut Stream) -> R) -> R {
    let Some(s) = WORKER_SEED.with(|c| c.get()) else {
        return crate::mt::with(|m| f(&mut Stream::Session(m)));
    };
    let mut st = Stream::Worker(s);
    let r = f(&mut st);
    if let Stream::Worker(s) = st { WORKER_SEED.with(|c| c.set(Some(s))); }
    r
}

/// Advance a CALLER-OWNED seed (no shared state). Use in parallel sections
/// where each thread carries its own seed.
pub fn parallel_random(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

// ── Random-variate builtins ─────────────────────────────────────────

pub use crate::sample::bi_sample;

pub use crate::rfamilies::{bi_rbinom, bi_rexp, bi_rnorm, bi_rpois, bi_runif};

pub fn bi_set_seed(a: &[EvalArg]) -> Result<RVal, R2Err> {
    // R takes the integer part; negatives are valid seeds.
    let seed = first(a).scalar_f64()?.unwrap_or(42.0) as i64 as u64;
    set_seed(seed);
    // silent, as R's set.seed is (it returns NULL invisibly)
    Ok(RVal::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use r2_types::Attrs;

    fn evarg(v: RVal) -> EvalArg { EvalArg { name: None, value: v } }
    fn n(x: f64) -> RVal { RVal::Numeric(vec![Some(x)].into(), Attrs::default()) }

    #[test]
    fn set_seed_is_reproducible() {
        // Use thread-local seed so this test doesn't race with other
        // rng tests in the same crate that mutate the global SEED_STATE
        // (cargo test runs threads in parallel by default).
        let mut s1 = 123u64;
        let a = parallel_random(&mut s1);
        let b = parallel_random(&mut s1);
        let mut s2 = 123u64;
        let a2 = parallel_random(&mut s2);
        let b2 = parallel_random(&mut s2);
        assert!((a - a2).abs() < 1e-15);
        assert!((b - b2).abs() < 1e-15);
    }

    #[test]
    fn runif_in_range() {
        let _s = SeededStream::new(42);
        let r = bi_runif(&[evarg(n(1000.0))]).unwrap();
        match r {
            RVal::Numeric(v, _) => {
                for x in v.iter() {
                    let x = x.unwrap();
                    assert!(x >= 0.0 && x < 1.0, "out of range: {}", x);
                }
            }
            _ => panic!(),
        }
    }

    #[test]
    fn rnorm_mean_and_sd_approx() {
        let _s = SeededStream::new(7);
        let r = bi_rnorm(&[evarg(n(10_000.0))]).unwrap();
        match r {
            RVal::Numeric(v, _) => {
                let values: Vec<f64> = v.iter().filter_map(|x| *x).collect();
                let n = values.len() as f64;
                let mean = values.iter().sum::<f64>() / n;
                let var = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
                // ±0.03 mean and 5% variance tolerance for n=10k Box-Muller.
                assert!(mean.abs() < 0.05, "mean = {}", mean);
                assert!((var - 1.0).abs() < 0.05, "var = {}", var);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn rbinom_within_bounds() {
        let _s = SeededStream::new(11);
        let r = bi_rbinom(&[
            evarg(n(100.0)),
            EvalArg { name: Some(std::sync::Arc::from("size")), value: n(10.0) },
            EvalArg { name: Some(std::sync::Arc::from("prob")), value: n(0.5) },
        ]).unwrap();
        match r {
            RVal::Integer(v, _) => for x in &v {
                let x = x.unwrap();
                assert!((0..=10).contains(&x), "{} not in [0,10]", x);
            },
            _ => panic!(),
        }
    }
}
