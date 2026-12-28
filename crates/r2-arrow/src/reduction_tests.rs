use super::*;

#[test]
fn dense_sum_uses_contiguous_slice() {
    let c = ColumnarF64::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(c.sum(false), Some(10.0));
    assert_eq!(c.mean(false), Some(2.5));
    assert_eq!(c.min(false), Some(1.0));
    assert_eq!(c.max(false), Some(4.0));
}

#[test]
fn null_propagates_without_na_rm() {
    let c = ColumnarF64::from_options(vec![Some(1.0), None, Some(3.0)]);
    assert_eq!(c.sum(false), None);
    assert_eq!(c.mean(false), None);
}

#[test]
fn na_rm_skips_nulls() {
    let c = ColumnarF64::from_options(vec![Some(1.0), None, Some(3.0), None, Some(5.0)]);
    assert_eq!(c.sum(true), Some(9.0));
    assert_eq!(c.mean(true), Some(3.0));
    assert_eq!(c.min(true), Some(1.0));
    assert_eq!(c.max(true), Some(5.0));
}
