use super::*;

fn expr_int(n: i32) -> Expr { Expr::IntLit(n) }
fn expr_num(n: f64) -> Expr { Expr::NumLit(n) }
fn expr_sym(s: &str) -> Expr { Expr::Symbol(Arc::from(s)) }
fn expr_add(l: Expr, r: Expr) -> Expr { Expr::Binary { op: BinOp::Add, lhs: Box::new(l), rhs: Box::new(r) } }

#[test]
fn lower_literal() {
    let f = lower_program(&[expr_num(3.14)], "test");
    assert!(validate(&f).is_ok());
    assert_eq!(f.blocks[0].insts.len(), 1);
    assert!(matches!(f.blocks[0].insts[0], IrInst::Const { value: IrConst::Real(_), .. }));
}

#[test]
fn lower_arithmetic() {
    let prog = vec![expr_add(expr_num(1.0), expr_int(2))];
    let f = lower_program(&prog, "add");
    assert!(validate(&f).is_ok());
    // Two consts + one binary
    assert_eq!(f.blocks[0].insts.len(), 3);
    assert!(matches!(f.blocks[0].insts.last().unwrap(), IrInst::Binary { .. }));
    // Result type promotes Int + Real → Real
    let last = f.blocks[0].insts.last().unwrap();
    assert_eq!(last.ty().elem, infer::IrElem::Real);
}

#[test]
fn lower_assignment_and_use() {
    let prog = vec![
        Expr::Assign { target: Box::new(expr_sym("x")), value: Box::new(expr_num(5.0)), superassign: false },
        expr_add(expr_sym("x"), expr_num(2.0)),
    ];
    let f = lower_program(&prog, "use_x");
    assert!(validate(&f).is_ok());
    // Const(5.0) → Const(2.0) → Binary
    let last = f.blocks[0].insts.last().unwrap();
    assert!(matches!(last, IrInst::Binary { .. }));
}

#[test]
fn lower_if_emits_phi() {
    let prog = vec![Expr::If {
        cond: Box::new(Expr::BoolLit(true)),
        then: Box::new(expr_num(1.0)),
        else_: Some(Box::new(expr_num(2.0))),
    }];
    let f = lower_program(&prog, "iff");
    assert!(validate(&f).is_ok());
    // Should have at least 4 blocks: entry, then, else, join.
    assert!(f.blocks.len() >= 4);
    // Final block should contain a Phi.
    let join = f.blocks.last().unwrap();
    assert!(join.insts.iter().any(|i| matches!(i, IrInst::Phi { .. })));
}

#[test]
fn lower_internal_call_is_intrinsic() {
    // .Internal("matmul", a, b) → Intrinsic
    let prog = vec![Expr::Call {
        func: Box::new(expr_sym(".Internal")),
        args: vec![
            CallArg { name: None, value: Expr::StrLit("matmul".into()) },
            CallArg { name: None, value: expr_sym("a") },
            CallArg { name: None, value: expr_sym("b") },
        ],
    }];
    let f = lower_program(&prog, "intr");
    assert!(validate(&f).is_ok());
    let has_intr = f.blocks.iter().flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::Intrinsic { name, .. } if name.as_ref() == "matmul"));
    assert!(has_intr, "expected an Intrinsic with name 'matmul'");
}

#[test]
fn lower_while_creates_loop_blocks() {
    let prog = vec![Expr::While {
        cond: Box::new(Expr::BoolLit(true)),
        body: Box::new(Expr::Block(vec![expr_num(1.0)])),
    }];
    let f = lower_program(&prog, "loop");
    assert!(validate(&f).is_ok());
    // head + body + exit + entry-and-trailing = at least 4 blocks
    assert!(f.blocks.len() >= 4);
}

#[test]
fn validator_catches_unterminated_block() {
    // Hand-build a malformed function.
    let bad = IrFunc {
        name: Arc::from("bad"),
        params: vec![],
        return_type: IrType::null(),
        blocks: vec![IrBlock { id: BlockId(0), insts: vec![], term: IrTerm::Unreachable }],
        vreg_types: vec![],
        entry: BlockId(0),
    };
    let res = validate(&bad);
    assert!(matches!(res, Err(_)));
}

#[test]
fn pretty_print_produces_text() {
    let f = lower_program(&[expr_add(expr_num(1.0), expr_num(2.0))], "add");
    let s = print_func(&f);
    assert!(s.contains("func @add"));
    assert!(s.contains("bin Add"));
    assert!(s.contains("return"));
}
