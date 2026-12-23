//! Exactness where a plain double accumulation is not, R's IEEE answers
//! for specials, and the scalar path giving the AVX path's bits.

use super::*;

#[test]
fn exact_where_plain_sum_is_not() {
    assert_eq!(sum(&[0.1; 10]), 1.0); // plain: 0.9999999999999999
    assert_eq!(sum(&[1e16, 1.0, -1e16]), 1.0);
    assert_eq!(sum(&[1.0, 1e100, 1.0, -1e100]), 2.0);
    // 50002 x 1e16 and 50001 x (2 - 1e16): exactly 1e16 + 100002
    let v: Vec<f64> = (0..100_003).map(|i| if i % 2 == 0 { 1e16 } else { -1e16 + 2.0 }).collect();
    assert_eq!(sum(&v), 1e16 + 100_002.0);
}

#[test]
fn ieee_specials_as_r() {
    assert_eq!(sum(&[1.0, f64::INFINITY]), f64::INFINITY);
    assert!(sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
    assert!(sum(&[1.0, f64::NAN]).is_nan());
    assert_eq!(sum(&[]), 0.0);
    assert!(mean(&[]).is_nan());
    assert!(prod(&[f64::INFINITY, 0.0]).is_nan());
    assert_eq!(prod(&[-2.0, f64::INFINITY]), f64::NEG_INFINITY);
    assert_eq!(prod(&[]), 1.0);
}

#[test]
fn mean_is_correctly_rounded() {
    assert_eq!(mean(&[1e16, 1.0, 1.0]), 3333333333333334.0); // (1e16 + 2) / 3, exact
    assert_eq!(mean(&[0.1, 0.2, 0.3]), 0.2);
}

/// Long double's range: 1e300 * 1e300 * 1e-300 is 1e300 in R, Inf in doubles.
#[test]
fn prod_in_extended_range() {
    assert_eq!(prod(&[1e300, 1e300, 1e-300]), 1.0000000000000002e300); // R gives the same
    assert_eq!(prod(&[1e-300, 1e-300, 1e300]), 1e-300);
    assert_eq!(prod(&[1e200, 1e200]), f64::INFINITY);
    // 3 * fl(1/3) = 1 - 2^-54 exactly: a tie, to even
    let p = prod(&[3.0, 1.0 / 3.0]);
    assert_eq!(p, 1.0);
}

#[test]
fn cumulative_runs() {
    let x = vec![0.1; 1_000_000];
    let mut o = vec![0.0; x.len()];
    cumsum(&x, &mut o);
    assert_eq!(o[9], 1.0);
    // exactly 100000.0000000000055..., nearest double 1e5 (R's x87 run drifts
    // to 100000.00000000087, ~60 ulp)
    assert_eq!(o[999_999], 100000.0);
    let mut o = vec![0.0; 3];
    cumsum(&[1e16, 1.0, 1.0], &mut o);
    assert_eq!(o, vec![1e16, 1e16, 1e16 + 2.0]);
    let mut o = vec![0.0; 4];
    cumprod(&[1e300, 1e300, 1e-300, 0.0], &mut o);
    assert_eq!(o, vec![1e300, f64::INFINITY, 1.0000000000000002e300, 0.0]);
}

#[test]
fn var_cov_cor() {
    let x: Vec<f64> = (1..=10).map(f64::from).collect();
    assert_eq!(var(&x), 55.0 / 6.0);
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    assert_eq!(cor(&x, &y), 0.99999999999999978); // R gives the same
    assert!(var(&[1.0]).is_nan());
    // shifted data: the two-pass form keeps every digit
    let z: Vec<f64> = x.iter().map(|v| v + 1e9).collect();
    assert_eq!(var(&z), 55.0 / 6.0);
}

#[test]
fn scalar_path_gives_avx_bits() {
    let xs: Vec<f64> = (0..1003).map(|i| ((i * 7919) % 1000) as f64 * 1.0000001e-3 - 0.37).collect();
    let s = 0.123456789;
    let (a, b, c) = simd::scalar_parts(&xs, s, &xs);
    assert_eq!(a.to_bits(), sum(&xs).to_bits());
    assert_eq!(b.to_bits(), correction(&xs, s).value().to_bits());
    assert_eq!(c.to_bits(), cross(&xs, &xs, s, s).value().to_bits());
}

/// The masked sum (validity bits, no copy) equals the sum of the values
/// present, for patterns with full bytes, partial bytes and a tail.
#[test]
fn masked_sum_matches_filtered() {
    let n: usize = 1003;
    let xs: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 * 0.37e-3 + 1e8 * ((i % 3) as f64 - 1.0)).collect();
    let mut bits = vec![0u8; n.div_ceil(8)];
    for i in 0..n { if i % 17 != 3 && !(200..264).contains(&i) { bits[i / 8] |= 1 << (i % 8); } }
    let kept: Vec<f64> = (0..n).filter(|&i| (bits[i / 8] >> (i % 8)) & 1 == 1).map(|i| xs[i]).collect();
    assert_eq!(sum_valid(&xs, &bits), sum(&kept));
}

/// The masked mean equals the mean of the values present, to the bit, at
/// lengths around its buffer and with no value present.
#[test]
fn masked_mean_matches_filtered() {
    for n in [1usize, 7, 8, 9, 2047, 2048, 2049, 5000, 20_011] {
        for gap in [2usize, 17, 1000, usize::MAX] {
            let xs: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 * 0.37e-3 + 1e8 * ((i % 3) as f64 - 1.0)).collect();
            let mut bits = vec![0u8; n.div_ceil(8)];
            for i in 0..n { if i % gap != 1 { bits[i / 8] |= 1 << (i % 8); } }
            let kept: Vec<f64> = (0..n).filter(|i| i % gap != 1).map(|i| xs[i]).collect();
            assert_eq!(mean_valid(&xs, &bits).to_bits(), mean(&kept).to_bits(), "n {n} gap {gap}");
        }
    }
    // values of every size and sign, many short vectors
    let mut state = 1u64;
    let mut next = || { state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); state >> 11 };
    for round in 0..20_000 {
        let n = 3 + (next() % 60) as usize;
        let xs: Vec<f64> = (0..n).map(|_| (next() as f64 - 4.5e15) * 2f64.powi((next() % 40) as i32 - 60)).collect();
        let bits: Vec<u8> = (0..n.div_ceil(8)).map(|_| next() as u8 | 1).collect();
        let kept: Vec<f64> = (0..n).filter(|&i| (bits[i / 8] >> (i % 8)) & 1 == 1).map(|i| xs[i]).collect();
        assert_eq!(mean_valid(&xs, &bits).to_bits(), mean(&kept).to_bits(), "round {round}");
    }
    assert!(mean_valid(&[1.0, 2.0], &[0]).is_nan());
}
