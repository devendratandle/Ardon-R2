//! Fresh native code run at once on many threads. On ARM the instruction
//! cache is not kept in step with new code by the processor, so code that is
//! compiled on one thread and run on another is the case to hold.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::{JitHandle, JitKind, RVal};
use std::sync::{mpsc, Arc};

fn compiled(source: &str) -> Arc<dyn JitHandle> {
    let mut e = Engine::new();
    let f = e.eval(&Parser::parse(source).expect("parse ok")[0]).unwrap_or_else(|x| panic!("{}", x.msg));
    let RVal::Closure(c) = f else { panic!("not a function: {source}") };
    r2_jit::try_compile_closure(&c).unwrap_or_else(|| panic!("not compiled: {source}"))
}

#[test]
fn code_compiled_on_one_thread_runs_on_others() {
    if !r2_jit::JIT_SUPPORTED { return; }
    const THREADS: usize = 8;
    std::thread::scope(|s| {
        let runners: Vec<_> = (0..THREADS).map(|_| {
            let (tx, rx) = mpsc::channel::<(f64, Arc<dyn JitHandle>)>();
            s.spawn(move || for (k, f) in rx {
                let x: Vec<f64> = (0..101).map(|i| i as f64 / 4.0).collect();
                let mut out = vec![0.0; x.len()];
                assert_eq!(f.kind(), JitKind::VectorMap);
                assert!(f.try_call_vec_map(&x, &mut out));
                for (x, y) in x.iter().zip(&out) { assert_eq!(*y, x * k + x.sqrt(), "x = {x}, k = {k}"); }
            });
            tx
        }).collect();
        for k in 1..=400 {
            let f = compiled(&format!("function(x) x * {k} + sqrt(x)"));
            for tx in &runners { tx.send((k as f64, f.clone())).expect("a runner stopped"); }
        }
    });
}

#[test]
fn every_thread_compiles_and_runs_its_own() {
    std::thread::scope(|s| for t in 1..=8 {
        s.spawn(move || {
            let mut e = Engine::new();
            for k in 1..=100 {
                let src = format!("(function(n) {{ s <- 0; for (i in 1:n) s <- s + i * {k}; s }})({})", 10 * t);
                let v = e.eval(&Parser::parse(&src).expect("parse ok")[0]).unwrap_or_else(|x| panic!("{}", x.msg));
                let n = (10 * t) as f64;
                assert_eq!(v.scalar_f64().ok().flatten(), Some(k as f64 * n * (n + 1.0) / 2.0), "thread {t}, k = {k}");
            }
        });
    });
}
