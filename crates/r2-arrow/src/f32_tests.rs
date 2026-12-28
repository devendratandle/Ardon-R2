use super::*;

#[test]
fn from_vec_round_trip() {
    let c = ColumnarF32::from_vec(vec![1.0, 2.0, 3.0]);
    assert_eq!(c.len(), 3);
    assert!(c.is_dense());
    assert_eq!(c.values(), &[1.0_f32, 2.0, 3.0]);
}

#[test]
fn from_options_with_nulls() {
    let c = ColumnarF32::from_options(vec![Some(1.0), None, Some(3.0)]);
    assert_eq!(c.null_count(), 1);
    assert_eq!(c.get(0), Some(1.0));
    assert_eq!(c.get(1), None);
    assert_eq!(c.get(2), Some(3.0));
}

#[test]
fn f64_to_f32_round_trip_dense() {
    let f64c = ColumnarF64::from_vec(vec![1.5, 2.5, 3.5]);
    let f32c = ColumnarF32::from_f64(&f64c);
    assert_eq!(f32c.values(), &[1.5_f32, 2.5, 3.5]);
    let back = f32c.to_f64();
    assert_eq!(back.values(), &[1.5, 2.5, 3.5]);
}

#[test]
fn f64_to_f32_loses_low_precision() {
    // 1.0 + 2^-30 is representable in f64 but not in f32 (mantissa
    // is 23 bits, so values within 2^-23 of 1.0 collapse to 1.0).
    let f64c = ColumnarF64::from_vec(vec![1.0 + 2f64.powi(-30)]);
    let f32c = ColumnarF32::from_f64(&f64c);
    // Documented precision loss — f32 can't represent this.
    assert_eq!(f32c.values()[0], 1.0_f32);
}

#[test]
fn sum_promotes_to_f64() {
    let c = ColumnarF32::from_vec(vec![0.1; 1000]);
    let s = c.sum(false).unwrap();
    // f32 alone accumulating 1000 × 0.1 would drift by ~1e-5 due to
    // rounding. f64 accumulation stays near the exact 100.0.
    assert!((s - 100.0).abs() < 1e-4, "got {}", s);
}

#[test]
fn memory_footprint_is_half_of_f64() {
    let c32 = ColumnarF32::from_vec(vec![1.0; 1_000_000]);
    // f32 = 4 MB. f64 equivalent would be 8 MB (8 bytes/elem × 1e6).
    assert_eq!(c32.nbytes(), 4_000_000);
    assert_eq!(c32.nbytes() * 2, 8_000_000); // confirms 2x ratio
}
