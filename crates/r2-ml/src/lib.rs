//! Machine learning: trees, forests, boosting, k-means, k-nearest
//! neighbours, naive Bayes, principal components, cross-validation.
//! `dispatch` holds the builtins, `tree` and `data` what they share.

// Routed output macros — see r2_types::out. Send formatted output to the
// GUI/CLI sink instead of raw stdout (a windowed GUI has no console).
macro_rules! soutln {
    () => { $crate::__rout("\n") };
    ($($arg:tt)*) => { $crate::__rout(&format!("{}\n", format_args!($($arg)*))) };
}
#[allow(unused_macros)]
macro_rules! sout {
    ($($arg:tt)*) => { $crate::__rout(&format!("{}", format_args!($($arg)*))) };
}
#[doc(hidden)]
pub fn __rout(s: &str) { r2_types::out::rout(s); }

pub mod tree;
pub mod data;
pub mod dispatch;

