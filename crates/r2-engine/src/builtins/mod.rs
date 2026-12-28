//! Builtin function shims, grouped by domain. Each submodule
//! exposes `pub(crate) fn bi_*(&mut Engine, &[EvalArg], &EnvRef) ->
//! Result<RVal, R2Err>` functions that get registered into the
//! function table in `crate::Engine::new` and friends.
//!
//! The split exists to keep `lib.rs` browsable. Engine logic
//! (struct, eval, registry, package layer) stays in `lib.rs`;
//! call-site bodies that just dispatch into a sibling crate
//! (r2-graphics, r2-stats, etc.) live here.
//!
//! Migration policy: move one cohesive domain at a time, verify the
//! build, ship. Never carry incomplete moves across a commit.

pub(crate) mod cells;
pub(crate) mod contrasts;
pub(crate) mod core;
pub(crate) mod data_apply;
pub(crate) mod predict;
pub(crate) mod sys_models;
pub(crate) mod install;
pub(crate) mod fit_reads;
pub(crate) mod attrs;
pub(crate) mod ml_data;
pub(crate) mod matrix_ops;
pub(crate) mod on_disk;
pub(crate) mod memory_gpu;
pub(crate) mod parallel;
pub(crate) mod qr;
pub(crate) mod help;
pub(crate) mod session;
pub(crate) mod internal;
pub(crate) mod data;
pub(crate) mod graphics;
pub(crate) mod io;
pub(crate) mod llm;
pub(crate) mod llm_train;
pub(crate) mod llm_inspect;
pub(crate) mod ml;
pub(crate) mod stats;
pub(crate) mod strings;
pub(crate) mod lang;
pub(crate) mod coerce;
pub(crate) mod special_maths;
pub(crate) mod attr_access;
pub(crate) mod frames;
pub(crate) mod data_frame;
pub(crate) mod describe;
pub(crate) mod math_extra;
pub(crate) mod env_access;
pub(crate) mod args;
pub(crate) mod numerics;
pub(crate) mod optim_r;
pub(crate) mod nlminb_r;
pub(crate) mod functional_r;
pub(crate) mod unlist_r;
pub(crate) mod seq_r;
pub(crate) mod vectors;
pub(crate) mod rng_block;
pub(crate) mod summary;
