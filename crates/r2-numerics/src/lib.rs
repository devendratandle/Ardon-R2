#![cfg_attr(test, allow(clippy::disallowed_methods))] // tests measure against std's maths
//! Layer 4 of R2's block architecture (docs/ARCHITECTURE.md, decision 11):
//! the numerical algorithms R keeps in `R_ext/Applic.h`, written once here
//! and called by every routine that needs them (`uniroot`, `optimize`,
//! REML fitting, MLE, ...), by the interpreter and the JIT alike.
//!
//! Each function takes the objective as a closure returning
//! `Result<f64, E>`, so an R function that errors stops the search with its
//! own error.

pub mod brent;
pub mod lbfgsb;
pub mod nlm;
pub mod port;
pub mod optim;
pub mod quadpack;
pub mod random;

pub use brent::{fmin, zeroin, Zero};
pub use quadpack::{dqagi, dqags, Integral};
