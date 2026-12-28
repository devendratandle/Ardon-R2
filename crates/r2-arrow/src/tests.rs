use super::*;

#[test]
fn dense_round_trip() {
    let c = ColumnarF64::from_vec(vec![1.0, 2.0, 3.0]);
    assert_eq!(c.len(), 3);
    assert!(c.is_dense());
    assert_eq!(c.null_count(), 0);
    assert_eq!(c.get(0), Some(1.0));
    assert_eq!(c.get(2), Some(3.0));
    assert_eq!(c.values(), &[1.0, 2.0, 3.0]);
}

#[test]
fn from_options_with_nulls() {
    let c = ColumnarF64::from_options(vec![Some(1.0), None, Some(3.0), None, Some(5.0)]);
    assert_eq!(c.len(), 5);
    assert!(!c.is_dense());
    assert_eq!(c.null_count(), 2);
    assert_eq!(c.get(0), Some(1.0));
    assert_eq!(c.get(1), None);
    assert_eq!(c.get(2), Some(3.0));
    assert_eq!(c.get(3), None);
    assert_eq!(c.get(4), Some(5.0));
}

#[test]
fn round_trip_options() {
    let original = vec![Some(1.5), None, Some(2.5), None, Some(3.5)];
    let c = ColumnarF64::from_options(original.clone());
    let back = c.to_options();
    assert_eq!(back, original);
}

#[test]
fn dense_no_bitmap_allocated() {
    let c = ColumnarF64::from_options(vec![Some(1.0), Some(2.0), Some(3.0)]);
    assert!(c.is_dense());
    assert!(c.valid_bits().is_none(), "fully-valid columns should not allocate a bitmap");
}

#[test]
fn empty_column() {
    let c = ColumnarF64::new();
    assert_eq!(c.len(), 0);
    assert!(c.is_empty());
    assert!(c.is_dense());
}
