//! The random-number side of the block architecture for dependency-free
//! blocks: a routine that draws (SANN, resampling, simulation) asks its
//! caller for a `RandomSource`. In R2 the caller hands over an
//! `r2_stats::mt::RngSection`, so the draws are R's stream with R's
//! GetRNGstate / PutRNGstate behaviour; tests hand over their own.

/// R's three basic generators.
pub trait RandomSource {
    /// unif_rand: uniform on (0, 1).
    fn unif_rand(&mut self) -> f64;
    /// norm_rand: standard normal.
    fn norm_rand(&mut self) -> f64;
    /// exp_rand: standard exponential.
    fn exp_rand(&mut self) -> f64;
}
