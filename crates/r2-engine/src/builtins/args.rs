//! R's argument matching for the engine's builtins. The rules live in
//! `r2_types::args`, where the statistics crate reads them too.

pub(crate) use r2_types::args::match_args;
#[allow(unused_imports)] // named by the helpers that take a matched call
pub(crate) use r2_types::args::Matched;
