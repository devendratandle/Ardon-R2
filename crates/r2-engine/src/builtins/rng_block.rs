//! The RNG block's engine side: R2's session stream in a compiled
//! section (`r2_stats::mt::RngSection`: R's GetRNGstate / PutRNGstate) as
//! the `RandomSource` the dependency-free blocks draw through. Any builtin
//! whose block draws random numbers while calling back into R code opens
//! one, hands it to the block, and calls `finish` on success; on an error
//! the section is dropped and its draws discarded, as in R.

use r2_numerics::random::RandomSource;
use r2_stats::mt::RngSection;

pub(crate) struct Section(RngSection);

impl Section {
    pub(crate) fn begin() -> Section { Section(RngSection::begin()) }
    pub(crate) fn finish(self) { self.0.finish() }
}

impl RandomSource for Section {
    fn unif_rand(&mut self) -> f64 { self.0.unif() }
    fn norm_rand(&mut self) -> f64 { self.0.norm() }
    fn exp_rand(&mut self) -> f64 { self.0.exp() }
}
