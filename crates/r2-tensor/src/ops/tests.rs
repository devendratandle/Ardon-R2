use super::*;

/// The vectorised `exp` must match the scalar one closely enough that
/// no downstream gradient notices. Checked across the whole range the
/// clamp admits, plus the awkward values.
#[test]
fn exp_r2_is_bit_identical_to_the_vector_lanes_and_close_to_exp() {
    // 2^20 values across the whole clamped range, in a length divisible
    // by 8 so EVERY value goes through an AVX2 lane (where there is one)
    let n = 1 << 20;
    let xs: Vec<f32> = (0..n).map(|i| -90.0 + 180.0 * i as f32 / n as f32).collect();
    let mut lanes = vec![0.0f32; n];
    exp_shift_sum(&xs, 0.0, &mut lanes);
    let (mut off, mut worst) = (0usize, 0u64);
    for (&x, &l) in xs.iter().zip(&lanes) {
        let s = exp_r2(x);
        if s.to_bits() != l.to_bits() { off += 1; }
        // accuracy inside the unclamped range (exp8 clamps above
        // 88.376 by design — every caller subtracts the row max first)
        if s > 0.0 && x <= 88.3 {
            let want = (x as f64).exp() as f32;
            let d = (s.to_bits() as i64 - want.to_bits() as i64).unsigned_abs();
            worst = worst.max(d);
        }
    }
    assert_eq!(off, 0, "{off} of {n} vector lanes differ from exp_r2");
    assert!(worst <= 2, "exp_r2 is {worst} ULP from the correctly rounded exp");
}

#[test]
fn log_r2_is_within_2_ulp_of_log() {
    let n = 1 << 20;
    let mut worst = (0u64, 0.0f32);
    for i in 0..n {
        // log-uniform over 2^-100 .. 2^100, plus the neighbourhood of 1
        let x = if i % 2 == 0 { 2f32.powf(-100.0 + 200.0 * i as f32 / n as f32) }
                else { 0.5 + 1.5 * i as f32 / n as f32 };
        let (got, want) = (log_r2(x), (x as f64).ln() as f32);
        let d = (got.to_bits() as i32 as i64 - want.to_bits() as i32 as i64).unsigned_abs();
        // near log(x) = 0 the result is tiny and ULPs are fine-grained;
        // judge there by absolute error instead
        let d = if want.abs() < 1e-3 { if (got - want).abs() <= 2.0 * f32::EPSILON * 1e-3 { 0 } else { d } } else { d };
        if d > worst.0 { worst = (d, x); }
    }
    assert!(worst.0 <= 2, "log_r2 is {} ULP off at x = {}", worst.0, worst.1);
    assert_eq!(log_r2(1.0), 0.0);
    assert_eq!(log_r2(0.0), f32::NEG_INFINITY);
    assert_eq!(log_r2(f32::INFINITY), f32::INFINITY);
    assert!(log_r2(-1.0).is_nan() && log_r2(f32::NAN).is_nan());
}

#[test]
fn vectorised_exp_matches_scalar() {
    let mut xs: Vec<f32> = Vec::new();
    let mut v = -88.0f32;
    while v <= 88.0 { xs.push(v); v += 0.0173; }
    xs.extend_from_slice(&[0.0, -0.0, 1.0, -1.0, 1e-8, -1e-8, 88.3, -88.3,
                           -87.0, -87.4, -100.0, -1000.0, f32::NEG_INFINITY,
                           f32::MIN_POSITIVE, 0.6931472, -0.6931472]);
    let mut got = vec![0.0f32; xs.len()];
    // `exp_shift_sum` with m = 0 is plain exp, and it exercises both
    // the vector body and the scalar tail. Its SUM is not checked here
    // — summing exp(x) up to x = 88 overflows f32 by construction, and
    // every real caller subtracts the row max first precisely so that
    // it cannot. The sum is checked below on a bounded range instead.
    exp_shift_sum(&xs, 0.0, &mut got);
    let mut worst = 0.0f64;
    for (&x, &g) in xs.iter().zip(&got) {
        let want = x.exp();
        if want < f32::MIN_POSITIVE {
            // Below the normal range the kernel flushes to zero rather
            // than producing subnormals — stated, and checked.
            assert_eq!(g, 0.0, "exp({x}) should flush to zero, got {g}");
            continue;
        }
        let rel = ((g as f64 - want as f64) / want as f64).abs();
        if rel > worst { worst = rel; }
    }
    // ~1 ULP for f32 is 1.2e-7; allow a small multiple of it.
    assert!(worst < 1e-6, "vectorised exp is {worst:.3e} off the scalar one");

    // And the returned sum, on a range where it cannot overflow —
    // which is what a softmax always hands it.
    let row: Vec<f32> = (0..1000).map(|i| ((i as f32) * 0.019).sin() * 12.0).collect();
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut out = vec![0.0f32; row.len()];
    let got_sum = exp_shift_sum(&row, m, &mut out);
    let want_sum: f32 = row.iter().map(|v| (v - m).exp()).sum();
    assert!((got_sum - want_sum).abs() <= 1e-4 * want_sum,
            "exp_shift_sum total {got_sum} vs {want_sum}");
    assert!((exp_shift_sum_only(&row, m) - want_sum).abs() <= 1e-4 * want_sum,
            "exp_shift_sum_only disagrees with exp_shift_sum");
}

/// `silu_into` and `silu_bwd` must agree with the scalar definitions,
/// including on a length that is not a multiple of the vector width.
#[test]
fn vectorised_silu_matches_scalar() {
    let v: Vec<f32> = (0..101).map(|i| (i as f32 - 50.0) * 0.37).collect();
    let g: Vec<f32> = (0..101).map(|i| ((i as f32) * 0.11).sin()).collect();
    let mut fwd = vec![0.0f32; v.len()];
    silu_into(&v, &mut fwd);
    for (i, (&a, &b)) in fwd.iter().zip(&v).enumerate() {
        let want = silu(b);
        assert!((a - want).abs() <= 1e-6 * (1.0 + want.abs()),
                "silu_into[{i}]: {a} vs {want}");
    }
    let mut got = vec![0.0f32; v.len()];
    silu_bwd(&v, &g, &mut got);
    for (i, ((&gg, &vv), &go)) in g.iter().zip(&v).zip(&got).enumerate() {
        let s = 1.0 / (1.0 + exp_r2(-vv));
        let want = gg * (s + vv * s * (1.0 - s));
        assert!((go - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "silu_bwd[{i}]: {go} vs {want}");
    }
}

/// The cross-entropy gradient row, against the definition — and it
/// ACCUMULATES, which a caller folding two terms together relies on.
#[test]
fn vectorised_softmax_ce_grad_matches_scalar() {
    let d = 97usize;
    let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.23).sin() * 3.0).collect();
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + x.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
    let (t, inv) = (17usize, 0.25f32);
    let mut got = vec![1.0f32; d];
    softmax_ce_grad(&x, lse, t, inv, &mut got);
    for j in 0..d {
        let want = 1.0 + inv * ((x[j] - lse).exp() - if j == t { 1.0 } else { 0.0 });
        assert!((got[j] - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "softmax_ce_grad[{j}]: {} vs {want}", got[j]);
    }
}


#[test]
fn matmul_identity_and_known() {
    // [[1,2],[3,4]] · I = itself
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let id = vec![1.0, 0.0, 0.0, 1.0];
    assert_eq!(matmul(&a, &id, 2, 2, 2), a);
    // [1,2,3]·[4,5,6]^T style: (1×3)·(3×1) = 32
    let r = matmul(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 1, 3, 1);
    assert_eq!(r, vec![32.0]);
}

#[test]
fn softmax_sums_to_one_and_stable() {
    let out = softmax(&[1.0, 2.0, 3.0], 3);
    assert!((out.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    // stable on large inputs (no overflow)
    let big = softmax(&[1000.0, 1001.0, 1002.0], 3);
    assert!(big.iter().all(|v| v.is_finite()));
    assert!((big.iter().sum::<f32>() - 1.0).abs() < 1e-6);
}

#[test]
fn rmsnorm_unit_weight_normalizes() {
    let x = vec![3.0, 4.0]; // rms = sqrt((9+16)/2) = 3.5355
    let w = vec![1.0, 1.0];
    let y = rmsnorm(&x, &w, 0.0);
    let rms_out = ((y[0] * y[0] + y[1] * y[1]) / 2.0).sqrt();
    assert!((rms_out - 1.0).abs() < 1e-5, "rms {}", rms_out);
}

#[test]
fn silu_and_swiglu_known() {
    assert!((silu(0.0)).abs() < 1e-7);           // silu(0)=0
    assert!((silu(1.0) - 0.7310586).abs() < 1e-5); // 1*sigmoid(1)
    let g = swiglu(&[0.0, 1.0], &[2.0, 3.0]);
    assert!((g[0]).abs() < 1e-6 && (g[1] - 0.7310586 * 3.0).abs() < 1e-4);
}

#[test]
fn rope_preserves_norm() {
    // Rotation is orthogonal → preserves the vector norm.
    let mut x = vec![1.0, 2.0, 3.0, 4.0];
    let n0 = x.iter().map(|v| v * v).sum::<f32>();
    rope_inplace(&mut x, 5, 10000.0);
    let n1 = x.iter().map(|v| v * v).sum::<f32>();
    assert!((n0 - n1).abs() < 1e-4, "norm {} vs {}", n0, n1);
    // pos 0 is identity
    let mut y = vec![1.0, 2.0, 3.0, 4.0];
    rope_inplace(&mut y, 0, 10000.0);
    assert_eq!(y, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn embed_gathers_rows() {
    let table = vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0]; // 3 vocab × 2
    let out = embed(&table, &[2, 0], 2);
    assert_eq!(out, vec![30.0, 31.0, 10.0, 11.0]);
}

/// An element's silu' must not depend on whether it lands in an AVX2
/// lane or the scalar tail (the row length mod 8). The tail used to
/// round differently on 0.50% of all f32 inputs; this pins it on
/// 2^20 random bit patterns — every class of float, NaN and infinities
/// included — plus the first input `numerics_exhaustive` caught, in
/// both the assign and the accumulate form, with g != 1.
#[test]
fn silu_bwd_tail_is_bit_identical_to_the_lanes() {
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut xs: Vec<f32> = (0..1 << 20).map(|_| f32::from_bits(next() as u32)).collect();
    xs[0] = 1.192_092_9e-7;
    let gs: Vec<f32> = (0..xs.len()).map(|i| 0.5 + (i % 7) as f32 * 0.37).collect();
    for accumulate in [false, true] {
        let init: Vec<f32> = (0..xs.len()).map(|i| (i % 5) as f32 * 0.25 - 0.5).collect();
        let mut lanes = init.clone();
        silu_bwd_acc(&xs, &gs, &mut lanes, accumulate);
        for i in 0..xs.len() {
            let mut one = [init[i]];
            silu_bwd_acc(&xs[i..i + 1], &gs[i..i + 1], &mut one, accumulate);
            let (a, b) = (lanes[i], one[0]);
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "x = {:e}, accumulate {accumulate}: lane {a:e} vs tail {b:e}", xs[i]);
        }
    }
}
