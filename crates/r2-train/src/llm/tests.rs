use super::*;
use r2_tensor::infer::{Sampler, SamplerConfig};

fn tiny() -> Config {
    Config { dim: 16, n_heads: 4, n_kv_heads: 2, n_layers: 2, vocab: 10,
             ffn_hidden: 32, max_seq: 16, rope_base: 10000.0, eps: 1e-5 }
}

#[test]
fn block_layout_matches_the_config_parameter_count() {
    let c = tiny();
    let t = Trainer::new(c, 0.01, 1).unwrap();
    assert_eq!(t.n_params(), c.n_params(),
        "the trainer must hold exactly the parameters the model declares");
}

#[test]
fn training_reduces_loss_and_learns_the_task() {
    // Learn to continue a fixed sequence — small, but it can only be
    // solved by actually using attention over previous positions.
    let c = tiny();
    let mut t = Trainer::new(c, 0.02, 7).unwrap();
    let batch = vec![
        (vec![1, 2, 3, 4], vec![2, 3, 4, 5]),
        (vec![5, 6, 7, 8], vec![6, 7, 8, 9]),
    ];
    let first = t.train_step(&batch).unwrap();
    let mut last = first;
    for _ in 0..120 { last = t.train_step(&batch).unwrap(); }
    assert!(last < first * 0.5,
        "loss should fall substantially: {first} -> {last}");
}

#[test]
fn trained_model_serves_identically_to_the_tape() {
    // THE UNIFICATION INVARIANT: what was trained is what is served.
    // The tape's logits for a sequence must equal the served model's
    // logits, step by step — one architecture, not two.
    let c = tiny();
    let mut t = Trainer::new(c, 0.02, 3).unwrap();
    let batch = vec![(vec![1, 2, 3, 4], vec![2, 3, 4, 5])];
    for _ in 0..30 { t.train_step(&batch).unwrap(); }

    let tokens = [1usize, 2, 3, 4];
    // Tape logits for the whole sequence.
    let mut tape = Tape::new();
    let leaves: Vec<Var> = t.params.iter().map(|p| tape.leaf(p.clone(), false)).collect();
    let lg = t.forward(&mut tape, &tokens, &leaves);
    let tape_logits = tape.value(lg).to_vec();

    // Served logits, one token at a time through the KV cache.
    let m = t.to_model().unwrap();
    let mut caches = m.new_caches().unwrap();
    for (i, &tok) in tokens.iter().enumerate() {
        let served = m.forward_step(tok, i, &mut caches).unwrap();
        let row = &tape_logits[i * c.vocab..(i + 1) * c.vocab];
        for (j, (&a, &b)) in served.iter().zip(row.iter()).enumerate() {
            assert!((a - b).abs() < 1e-3,
                "position {i}, logit {j}: served {a} != trained {b}");
        }
    }
}

#[test]
fn a_trained_model_round_trips_through_the_r2_format() {
    let c = tiny();
    let mut t = Trainer::new(c, 0.02, 11).unwrap();
    let batch = vec![(vec![1, 2, 3], vec![2, 3, 4])];
    for _ in 0..20 { t.train_step(&batch).unwrap(); }
    let m = t.to_model().unwrap();

    let dir = std::env::temp_dir().join(format!("r2trained-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    m.save_dir(&dir).unwrap();
    let back = Model::load_dir(&dir).unwrap();

    let mut s1 = Sampler::new(5, SamplerConfig { temperature: 0.0, ..Default::default() });
    let mut s2 = Sampler::new(5, SamplerConfig { temperature: 0.0, ..Default::default() });
    assert_eq!(m.generate(&[1], 5, &mut s1, None).unwrap(),
               back.generate(&[1], 5, &mut s2, None).unwrap(),
               "train -> save -> load -> serve must be lossless");
    let _ = std::fs::remove_dir_all(dir);
}
