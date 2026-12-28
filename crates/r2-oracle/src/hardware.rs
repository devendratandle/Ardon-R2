//! The machine R2 runs on, asked in one place: cores, memory, and what the
//! processor can run. Everything else calls this and never asks the hardware
//! itself (`tests/hardware_in_one_place.rs`).
//!
//! Asked at every start, never stored: it takes microseconds, and a stored
//! answer would be wrong, or crash R2, once the program is copied to another
//! PC or the PC is changed.
//!
//! `R2_SIMD` lowers the answer, so any PC can run the code an older one
//! would: `sse2`, `avx`, `fma`, `avx2` or `avx512`, each with all before it.
//! `R2_NO_SIMD` (set to anything) is `sse2`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

const KNOWN: u8 = 1;
const AVX: u8 = 2;
const FMA: u8 = 4;
const AVX2: u8 = 8;
const AVX512: u8 = 16;

static FOUND: AtomicU8 = AtomicU8::new(0);

/// AVX: four doubles at a time, no integer lanes.
#[inline]
pub fn avx() -> bool { has(AVX) }
/// Fused multiply-add.
#[inline]
pub fn fma() -> bool { has(FMA) }
/// AVX2, for code that must not fuse (the same bits either way).
#[inline]
pub fn avx2() -> bool { has(AVX2) }
/// AVX2 and FMA together: what the wide kernels need.
#[inline]
pub fn avx2_fma() -> bool { has(AVX2 | FMA) }
/// AVX-512F, with AVX2 and FMA.
#[inline]
pub fn avx512() -> bool { has(AVX512 | AVX2 | FMA) }

#[inline]
fn has(wanted: u8) -> bool {
    let found = FOUND.load(Relaxed);
    let found = if found == 0 { ask() } else { found };
    found & wanted == wanted
}

/// Ask the hardware once; later calls read the answer.
#[cold]
fn ask() -> u8 {
    let limit = if std::env::var_os("R2_NO_SIMD").is_some() { Some("sse2".into()) } else { std::env::var("R2_SIMD").ok() };
    let found = KNOWN | (hardware() & allowed(limit.as_deref()));
    FOUND.store(found, Relaxed);
    found
}

/// The features a limit leaves; an unknown word limits nothing.
fn allowed(limit: Option<&str>) -> u8 {
    match limit {
        Some("sse2") => 0,
        Some("avx") => AVX,
        Some("fma") => AVX | FMA,
        Some("avx2") => AVX | FMA | AVX2,
        _ => AVX | FMA | AVX2 | AVX512,
    }
}

#[cfg(target_arch = "x86_64")]
fn hardware() -> u8 {
    let bit = |yes: bool, b: u8| if yes { b } else { 0 };
    bit(std::is_x86_feature_detected!("avx"), AVX)
        | bit(std::is_x86_feature_detected!("fma"), FMA)
        | bit(std::is_x86_feature_detected!("avx2"), AVX2)
        | bit(std::is_x86_feature_detected!("avx512f"), AVX512)
}
#[cfg(not(target_arch = "x86_64"))]
fn hardware() -> u8 { 0 }

/// Snapshot of the deployment hardware. Built once at process start via
/// [`hw()`]; subsequent calls return the same cached struct.
#[derive(Debug, Clone, Copy)]
pub struct Hw {
    /// Number of available logical cores (via `std::thread::available_parallelism`).
    /// Falls back to 1 if the OS doesn't report it.
    pub cores: usize,
    /// True if the CPU advertises FMA3 / AVX2. (x86 only — false on ARM
    /// since we don't yet detect SVE/NEON features.)
    pub has_fma: bool,
    pub has_avx2: bool,
    pub has_avx512: bool,
    /// User-hinted RAM in MB via `R2_RAM_MB` env var, else 0 (unknown).
    /// Not detected yet.
    pub ram_mb_hint: usize,
    /// Architecture name: "x86_64", "aarch64", etc.
    pub arch: &'static str,
    /// OS name: "linux", "windows", "macos", etc.
    pub os: &'static str,
}

impl Hw {
    fn detect() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        let (has_fma, has_avx2, has_avx512) = (fma(), avx2(), avx512());

        let ram_mb_hint: usize = std::env::var("R2_RAM_MB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        Hw {
            cores,
            has_fma,
            has_avx2,
            has_avx512,
            ram_mb_hint,
            arch: std::env::consts::ARCH,
            os: std::env::consts::OS,
        }
    }
}

/// Returns the cached hardware snapshot. First call probes; subsequent
/// calls return the same value (O(1) load). Safe to call from any thread.
pub fn hw() -> &'static Hw {
    use std::sync::OnceLock;
    static HW: OnceLock<Hw> = OnceLock::new();
    HW.get_or_init(Hw::detect)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_keeps_what_comes_before_it() {
        assert_eq!(allowed(Some("sse2")), 0);
        assert_eq!(allowed(Some("avx")), AVX);
        assert_eq!(allowed(Some("fma")), AVX | FMA);
        assert_eq!(allowed(Some("avx2")), AVX | FMA | AVX2);
        assert_eq!(allowed(None), allowed(Some("avx512")));
    }

    #[test]
    fn wide_kernels_need_both() {
        assert_eq!(avx2_fma(), avx2() && fma());
        assert!(!avx512() || avx2_fma());
    }
}
