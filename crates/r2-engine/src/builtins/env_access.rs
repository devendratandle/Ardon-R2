//! `get(x, envir)` and `assign(x, value, envir)`: name a variable by a
//! string. `envir` defaults to the calling environment, as in R.

use crate::Engine;
use r2_types::{EnvRef, ErrKind, EvalArg, R2Err, RVal};
use std::sync::Arc;

fn named<'a>(a: &'a [EvalArg], n: &str) -> Option<&'a RVal> {
    a.iter().find(|x| x.name.as_deref() == Some(n)).map(|x| &x.value)
}

/// The i-th unnamed argument, or the one called `n`.
fn arg<'a>(a: &'a [EvalArg], i: usize, n: &str) -> Option<&'a RVal> {
    named(a, n).or_else(|| a.iter().filter(|x| x.name.is_none()).nth(i).map(|x| &x.value))
}

fn name_of(a: &[EvalArg], what: &str) -> Result<String, R2Err> {
    match arg(a, 0, "x") {
        Some(RVal::Character(v, _)) if v.len() == 1 && v[0].is_some() => Ok(v[0].as_ref().unwrap().to_string()),
        _ => Err(R2Err { msg: format!("{what}: invalid first argument, must be a single string"), kind: ErrKind::Type }),
    }
}

fn envir(a: &[EvalArg], env: &EnvRef) -> EnvRef {
    match named(a, "envir").or_else(|| named(a, "pos")) {
        Some(RVal::Env(e)) => e.clone(),
        _ => env.clone(),
    }
}

pub(crate) fn bi_get(e: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let name = name_of(a, "get")?;
    let from = envir(a, env);
    if let Some(v) = from.lookup(&name).or_else(|| e.global_env.lookup(&name)) {
        return e.force_binding(&name, v, &from);
    }
    if e.registry.resolve(&name).is_some() { return Ok(RVal::BuiltinFn(Arc::from(name.as_str()))); }
    Err(R2Err { msg: format!("object '{name}' not found"), kind: ErrKind::Runtime })
}

pub(crate) fn bi_assign(_: &mut Engine, a: &[EvalArg], env: &EnvRef) -> Result<RVal, R2Err> {
    let name = name_of(a, "assign")?;
    let value = arg(a, 1, "value").cloned().unwrap_or(RVal::Null);
    envir(a, env).set(Arc::from(name.as_str()), value.clone());
    Ok(value)
}

