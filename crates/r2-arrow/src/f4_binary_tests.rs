use super::*;

#[test]
fn dense_add_is_pointwise() {
    let a = ColumnarF64::from_vec(vec![1.0, 2.0, 3.0]);
    let b = ColumnarF64::from_vec(vec![10.0, 20.0, 30.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.to_options(), vec![Some(11.0), Some(22.0), Some(33.0)]);
    assert!(c.valid_bits().is_none(), "dense × dense should stay dense");
}

#[test]
fn nulls_propagate_via_bitmap_and() {
    let a = ColumnarF64::from_options(vec![Some(1.0), None, Some(3.0), Some(4.0)]);
    let b = ColumnarF64::from_options(vec![Some(10.0), Some(20.0), None, Some(40.0)]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.to_options(), vec![Some(11.0), None, None, Some(44.0)]);
    assert_eq!(c.null_count(), 2);
}

#[test]
fn scalar_op_preserves_null_pattern() {
    let a = ColumnarF64::from_options(vec![Some(1.0), None, Some(3.0)]);
    let c = a.binary_scalar(ArrowBinaryOp::Mul, 2.0);
    assert_eq!(c.to_options(), vec![Some(2.0), None, Some(6.0)]);
}

#[test]
fn length_mismatch_errors() {
    let a = ColumnarF64::from_vec(vec![1.0, 2.0]);
    let b = ColumnarF64::from_vec(vec![1.0, 2.0, 3.0]);
    assert!(a.add(&b).is_err());
}

#[test]
fn div_by_zero_yields_inf_not_panic() {
    let a = ColumnarF64::from_vec(vec![1.0]);
    let b = ColumnarF64::from_vec(vec![0.0]);
    let c = a.div(&b).unwrap();
    assert!(c.to_options()[0].unwrap().is_infinite());
}

#[test]
fn all_six_ops() {
    let a = ColumnarF64::from_vec(vec![6.0]);
    let b = ColumnarF64::from_vec(vec![2.0]);
    assert_eq!(a.binary(ArrowBinaryOp::Add, &b).unwrap().to_options(), vec![Some(8.0)]);
    assert_eq!(a.binary(ArrowBinaryOp::Sub, &b).unwrap().to_options(), vec![Some(4.0)]);
    assert_eq!(a.binary(ArrowBinaryOp::Mul, &b).unwrap().to_options(), vec![Some(12.0)]);
    assert_eq!(a.binary(ArrowBinaryOp::Div, &b).unwrap().to_options(), vec![Some(3.0)]);
    assert_eq!(a.binary(ArrowBinaryOp::Mod, &b).unwrap().to_options(), vec![Some(0.0)]);
}
