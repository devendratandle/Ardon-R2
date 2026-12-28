//! The training recipe beyond constant-rate Adam: schedule, clipping,
//! decay mask. Each is off by default, so the first test pins that
//! turning nothing on changes nothing.
use super::*;
use crate::optim::LrSchedule;

fn tiny() -> Config {
    Config { dim: 16, n_heads: 4, n_kv_heads: 2, n_layers: 2, vocab: 10,
             ffn_hidden: 32, max_seq: 16, rope_base: 10000.0, eps: 1e-5 }
}
fn batch() -> Vec<(Vec<usize>, Vec<usize>)> {
    vec![(vec![1, 2, 3, 4], vec![2, 3, 4, 5]), (vec![5, 6, 7, 8], vec![6, 7, 8, 9])]
}

#[test]
fn a_clip_that_never_binds_is_bit_identical_to_no_clip() {
    let mut a = Trainer::new(tiny(), 0.02, 3).unwrap();
    let mut b = Trainer::new(tiny(), 0.02, 3).unwrap();
    b.clip = Some(1e30);
    for _ in 0..5 { a.train_step(&batch()).unwrap(); b.train_step(&batch()).unwrap(); }
    assert_eq!(a.params, b.params);
    assert!(a.last_grad_norm.is_none() && b.last_grad_norm.is_some());
}

#[test]
fn the_recorded_norm_is_the_norm_of_the_gradients() {
    let t = Trainer::new(tiny(), 0.02, 3).unwrap();
    let (_, _, grads) = t.loss_logits_grads(&batch()).unwrap();
    let want = grads.iter().flatten().map(|&g| g as f64 * g as f64).sum::<f64>().sqrt();
    let mut c = Trainer::new(tiny(), 0.02, 3).unwrap();
    c.clip = Some(1e30);
    c.train_step(&batch()).unwrap();
    let got = c.last_grad_norm.unwrap() as f64;
    assert!((got - want).abs() <= 1e-5 * want, "norm {got} vs {want}");
}

#[test]
fn a_binding_clip_changes_the_trajectory_and_still_trains() {
    let mut a = Trainer::new(tiny(), 0.02, 3).unwrap();
    let mut b = Trainer::new(tiny(), 0.02, 3).unwrap();
    b.clip = Some(1e-3);
    let first = b.train_step(&batch()).unwrap();
    a.train_step(&batch()).unwrap();
    let mut last = first;
    for _ in 0..60 { a.train_step(&batch()).unwrap(); last = b.train_step(&batch()).unwrap(); }
    assert_ne!(a.params, b.params, "a clip far below the norm must change the updates");
    assert!(last < first, "clipped training must still descend: {first} -> {last}");
}

#[test]
fn the_schedule_drives_the_rate_step_by_step() {
    let mut t = Trainer::new(tiny(), 0.02, 3).unwrap();
    let s = LrSchedule { base: 0.02, min: 0.002, warmup: 2, total: 6 };
    t.sched = Some(s);
    for k in 0..8u64 {
        t.train_step(&batch()).unwrap();
        assert_eq!(t.opt.lr, s.at(k), "step {k}");
    }
}

#[test]
fn decay_skips_exactly_the_norm_gains() {
    let t = Trainer::new(tiny(), 0.02, 3).unwrap();
    let mask = t.decay_mask();
    for (i, p) in t.params.iter().enumerate() {
        // norms are the blocks initialised to exactly 1.0
        let is_norm = p.iter().all(|&x| x == 1.0);
        assert_eq!(mask[i], !is_norm, "block {i}");
    }
    // and with decay on, a norm gain moves exactly as it would without
    let mut a = Trainer::new(tiny(), 0.02, 3).unwrap();
    let mut b = Trainer::new(tiny(), 0.02, 3).unwrap();
    b.opt.weight_decay = 0.5;
    a.train_step(&batch()).unwrap();
    b.train_step(&batch()).unwrap();
    for i in 0..a.params.len() {
        if Trainer::is_norm_block(i) { assert_eq!(a.params[i], b.params[i], "norm block {i}"); }
        else { assert_ne!(a.params[i], b.params[i], "matrix block {i} must decay"); }
    }
}
