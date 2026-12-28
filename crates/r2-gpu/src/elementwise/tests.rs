use super::*;
use r2_autograd::Tape;

fn mk(n: usize, ph: f32) -> Vec<f32> { (0..n).map(|i| ((i as f32) * 0.37 + ph).sin() * 0.9).collect() }
fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0.0f32, |s, v| s.max(v.abs())).max(1.0);
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * scale, "{what}[{i}]: gpu {a} vs cpu {b}");
    }
}

/// The device's RoPE table is the CPU tape's, value for value.
#[test]
fn rope_table_matches_the_cpu() {
    for &(per, hd, base) in &[(64usize, 64usize, 10000.0f32), (256, 64, 10000.0), (8, 32, 500000.0)] {
        let flat: Vec<f32> = r2_tensor::ops::rope_table(per, hd, base).into_iter().flat_map(|(c, s)| [c, s]).collect();
        let ours = rope_table(per, hd, base);
        assert!(ours.iter().zip(&flat).all(|(a, b)| a.to_bits() == b.to_bits()) && ours.len() == flat.len(),
                "table differs at period {per}, head_dim {hd}");
    }
}

/// Every kernel against the tape, forward value and every gradient,
/// with accumulate-onto-existing exercised for the backward arms.
#[test]
fn elementwise_kernels_match_the_tape() {
    if gpu().is_none() { eprintln!("no GPU adapter; skipped"); return; }
    kernels_match_the_tape(Dtype::F32, 1.0);
}

/// The same kernels with every activation-role buffer stored f16:
/// inputs are rounded to f16 on the host first so the tape sees the
/// same numbers, and the tolerance is one f16 ULP of an output (2^-10
/// relative: this adapter's f32 -> f16 store truncates rather than
/// rounds to nearest, so the bound is a whole ULP, not half).
#[test]
fn elementwise_kernels_match_the_tape_in_f16_storage() {
    if gpu().map(|g| g.f16) != Some(true) { eprintln!("no f16 on this adapter; skipped"); return; }
    kernels_match_the_tape(Dtype::F16, 110.0);
}

fn kernels_match_the_tape(dt: Dtype, tol_x: f32) {
    use crate::half::{f16_to_f32, f32_to_f16};
    let close = |got: &[f32], want: &[f32], tol: f32, what: &str| close(got, want, tol * tol_x, what);
    // activations in `dt`, rounded on the host when dt is f16
    let mk = |n: usize, ph: f32| -> Vec<f32> {
        let v = mk(n, ph);
        if dt == Dtype::F16 { v.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect() } else { v }
    };
    let up = |v: &[f32]| Tensor::upload_as(v, dt).unwrap();
    let zeros = |n: usize| Tensor::zeros_as(n, dt).unwrap();
    let (rows, d) = (37usize, 96usize);
    let x = mk(rows * d, 0.0); let w = mk(d, 1.0); let b = mk(rows * d, 2.0); let g = mk(rows * d, 3.0);
    // norm weights and the residual stream stay f32 in the trainer; x plays the residual here
    let (tx, tw, tb, tg) = (Tensor::upload(&x).unwrap(), Tensor::upload(&w).unwrap(), up(&b), up(&g));
    let y = zeros(rows * d);

    // rmsnorm
    let mut tape = Tape::new();
    let (vx, vw) = (tape.leaf(x.clone(), true), tape.leaf(w.clone(), true));
    let vy = tape.rmsnorm(vx, vw, d, 1e-5);
    tape.backward_from(vy, &g);
    assert!(rmsnorm_fwd(&tx, &tw, &y, rows, d, 1e-5));
    close(&y.download(), tape.value(vy), 1e-5, "rmsnorm");
    let (gx, gw, ri) = (Tensor::upload(&b).unwrap(), Tensor::upload(&w).unwrap(), Tensor::zeros(rmsnorm_scratch_len(rows, d)).unwrap());
    assert!(rmsnorm_bwd(&tx, &tw, &tg, &gx, &gw, &ri, rows, d, 1e-5, false, false));
    let want_gx: Vec<f32> = tape.grad(vx).iter().zip(&b).map(|(a, c)| a + c).collect();
    let want_gw: Vec<f32> = tape.grad(vw).iter().zip(&w).map(|(a, c)| a + c).collect();
    close(&gx.download(), &want_gx, 2e-5, "rmsnorm dx (accumulate)");
    close(&gw.download(), &want_gw, 2e-5, "rmsnorm dw (accumulate)");

    // silu, mul, add
    for (op, name) in [(Flat::Silu, "silu"), (Flat::Mul, "mul"), (Flat::Add, "add")] {
        let mut tape = Tape::new();
        let (va, vb) = (tape.leaf(x.clone(), true), tape.leaf(b.clone(), true));
        let vy = match op { Flat::Silu => tape.silu(va), Flat::Mul => tape.mul(va, vb), _ => tape.add(va, vb) };
        tape.backward_from(vy, &g);
        assert!(flat_fwd(op, &tx, &tb, &y, rows * d));
        close(&y.download(), tape.value(vy), 1e-5, name);
        let (ga, gb) = (zeros(rows * d), zeros(rows * d));
        assert!(flat_bwd(op, &tx, &tb, &tg, Some((&ga, true)), if matches!(op, Flat::Silu) { None } else { Some((&gb, true)) }, rows * d));
        close(&ga.download(), tape.grad(va), 2e-5, &format!("{name} da"));
        if !matches!(op, Flat::Silu) { close(&gb.download(), tape.grad(vb), 2e-5, &format!("{name} db")); }
    }
    // the same flat ops with A stored in `dt` too (gate, up, sg, act are all `dt` in the trainer)
    let txd = up(&x);
    for (op, name) in [(Flat::Silu, "silu(dt)"), (Flat::Mul, "mul(dt)")] {
        let mut tape = Tape::new();
        let (va, vb) = (tape.leaf(x.clone(), true), tape.leaf(b.clone(), true));
        let vy = if matches!(op, Flat::Silu) { tape.silu(va) } else { tape.mul(va, vb) };
        tape.backward_from(vy, &g);
        assert!(flat_fwd(op, &txd, &tb, &y, rows * d));
        close(&y.download(), tape.value(vy), 1e-5, name);
        let ga = zeros(rows * d);
        assert!(flat_bwd(op, &txd, &tb, &tg, Some((&ga, true)), None, rows * d));
        close(&ga.download(), tape.grad(va), 2e-5, &format!("{name} da"));
    }
    // the cast: f32 -> dt -> f32 round-trips to the rounded input
    assert!(flat_fwd(Flat::Copy, &tx, &tx, &y, rows * d));
    close(&y.download(), &x, 0.0, "copy/cast");
    // the overflow flag: clean data leaves it, one inf sets it
    let flag = Tensor::zeros(4).unwrap();
    assert!(nonfinite_flag(&tb, &flag, 2, rows * d));
    assert_eq!(flag.download(), vec![0.0; 4], "clean data must not raise the flag");
    let mut bad = b.clone(); bad[rows * d / 2] = f32::INFINITY;
    let tbad = up(&bad);
    assert!(nonfinite_flag(&tbad, &flag, 2, rows * d));
    assert_eq!(flag.download(), vec![0.0, 0.0, 1.0, 0.0], "an inf must raise the flag at `at`");
    if dt == Dtype::F16 {
        // an overflowing store saturates on this adapter: that must be flagged too
        let flag = Tensor::zeros(1).unwrap();
        let sat = Tensor::zeros_as(4, Dtype::F16).unwrap();
        assert!(flat_fwd(Flat::Copy, &Tensor::upload(&[1.0, 1e30, 2.0, 3.0]).unwrap(), &tx, &sat, 4));
        assert!(nonfinite_flag(&sat, &flag, 0, 4));
        assert_eq!(flag.download(), vec![1.0], "a saturated f16 must raise the flag");
    }
    // silu*mul fused forward
    assert!(flat_fwd(Flat::SiluMul, &tx, &tb, &y, rows * d));
    let want: Vec<f32> = x.iter().zip(&b).map(|(a, c)| a / (1.0 + (-a).exp()) * c).collect();
    close(&y.download(), &want, 1e-5, "silu*mul");

    // rope: rows = 5 sequences of 8, 3 heads of 32
    let (nseq, seq, nh, hd) = (5usize, 8usize, 3usize, 32usize);
    let xr = mk(nseq * seq * nh * hd, 0.4);
    let gr = mk(nseq * seq * nh * hd, 1.4);
    let mut tape = Tape::new();
    let vx = tape.leaf(xr.clone(), true);
    let vy = tape.rope_seq(vx, nseq * seq, seq, nh, hd, 10000.0);
    tape.backward_from(vy, &gr);
    let (txr, tgr) = (up(&xr), up(&gr));
    let yr = zeros(xr.len());
    assert!(rope_fwd(&txr, &yr, nseq * seq, seq, nh, hd, 10000.0));
    // with the host table there is no device transcendental left: in f32
    // storage the GPU's RoPE is the tape's, bit for bit
    let rope_tol = if dt == Dtype::F32 { 0.0 } else { 2e-5 };
    close(&yr.download(), tape.value(vy), rope_tol, "rope");
    assert!(rope_bwd(&tgr, &yr, nseq * seq, seq, nh, hd, 10000.0, true));
    close(&yr.download(), tape.grad(vx), rope_tol, "rope dx");

    // softmax cross-entropy: 19 rows of vocab 300
    let (r, v) = (19usize, 300usize);
    let logits = mk(r * v, 0.7);
    let targets: Vec<usize> = (0..r).map(|i| (i * 37) % v).collect();
    let mut tape = Tape::new();
    let vl = tape.leaf(logits.clone(), true);
    let loss = tape.softmax_ce(vl, v, targets.clone());
    tape.backward_from(loss, &[1.0]);
    let tl = Tensor::upload(&logits).unwrap();
    let ids = upload_ids(&targets).unwrap();
    let (lse, lossv) = (Tensor::zeros(r).unwrap(), Tensor::zeros(r).unwrap());
    assert!(softmax_ce_fwd(&tl, &ids, &lse, &lossv, r, v));
    let mean = lossv.download().iter().sum::<f32>() / r as f32;
    assert!((mean - tape.value(loss)[0]).abs() < 1e-4, "loss {mean} vs {}", tape.value(loss)[0]);
    let gl = zeros(r * v);
    assert!(softmax_ce_bwd(&tl, &ids, &lse, &gl, r, v, 1.0 / r as f32, true));
    close(&gl.download(), tape.grad(vl), 2e-5, "softmax_ce dx");

    // embedding: vocab 50, 24 tokens, d 16
    let (vocab, n, de) = (50usize, 24usize, 16usize);
    let table = mk(vocab * de, 0.1);
    let toks: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % vocab).collect();
    let ge = mk(n * de, 2.2);
    let mut tape = Tape::new();
    let vt = tape.leaf(table.clone(), true);
    let ve = tape.embed(vt, &toks, de);
    tape.backward_from(ve, &ge);
    let (tt, tids, ye) = (up(&table), upload_ids(&toks).unwrap(), Tensor::zeros(n * de).unwrap());
    assert!(embed_fwd(&tt, &tids, &ye, n, de));
    close(&ye.download(), tape.value(ve), 0.0, "embed");
    let idx = TokenIndex::build(&toks, vocab).unwrap();
    let gt = Tensor::zeros(vocab * de).unwrap();
    assert!(embed_bwd(&Tensor::upload(&ge).unwrap(), &idx, &gt, vocab, de, true));
    close(&gt.download(), tape.grad(vt), 1e-6, "embed dtable");
}
