//! Checks a lowered function and prints one, for tests and debugging.

use super::*;

// ── Validator ────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum ValidationError {
    UnterminatedBlock(BlockId),
    UseBeforeDef { block: BlockId, vreg: VReg },
    UnknownBlock(BlockId),
    UnknownVReg(VReg),
}

pub fn validate(f: &IrFunc) -> Result<(), Vec<ValidationError>> {
    let mut errs = Vec::new();
    let max_vreg = f.vreg_types.len() as u32;
    let known_blocks: std::collections::HashSet<u32> = f.blocks.iter().map(|b| b.id.0).collect();

    for blk in &f.blocks {
        if matches!(blk.term, IrTerm::Unreachable) { errs.push(ValidationError::UnterminatedBlock(blk.id)); }
        // Track which VRegs are defined at this point (not strict cross-block analysis;
        // good enough for Phase B sanity).
        let mut defined = std::collections::HashSet::new();
        for inst in &blk.insts {
            let used: Vec<VReg> = match inst {
                IrInst::Unary { src, .. } => vec![*src],
                IrInst::Binary { lhs, rhs, .. } => vec![*lhs, *rhs],
                IrInst::Call { args, .. } | IrInst::Intrinsic { args, .. } => args.clone(),
                IrInst::Phi { sources, .. } => sources.iter().map(|(_, v)| *v).collect(),
                IrInst::Load { base, index, .. } => vec![*base, *index],
                IrInst::Store { base, index, value, .. } => vec![*base, *index, *value],
                IrInst::Const { .. } => vec![],
            };
            for u in used {
                if u.0 >= max_vreg { errs.push(ValidationError::UnknownVReg(u)); }
                // For Phi we trust the SSA shape; for everything else require local def
                // (or out-of-block predecessor — left to a stricter pass later).
            }
            defined.insert(inst.dst().0);
        }
        match &blk.term {
            IrTerm::Jump(b) => if !known_blocks.contains(&b.0) { errs.push(ValidationError::UnknownBlock(*b)); }
            IrTerm::Branch { then_blk, else_blk, .. } => {
                if !known_blocks.contains(&then_blk.0) { errs.push(ValidationError::UnknownBlock(*then_blk)); }
                if !known_blocks.contains(&else_blk.0) { errs.push(ValidationError::UnknownBlock(*else_blk)); }
            }
            _ => {}
        }
    }

    if errs.is_empty() { Ok(()) } else { Err(errs) }
}

// ── Pretty-printer (debug-friendly, also used in tests) ──────────────

pub fn print_func(f: &IrFunc) -> String {
    let mut s = String::new();
    s.push_str(&format!("func @{}() -> {:?} {{\n", f.name, f.return_type));
    for blk in &f.blocks {
        s.push_str(&format!("  {}:\n", blk.id));
        for inst in &blk.insts {
            s.push_str(&format!("    {}\n", print_inst(inst)));
        }
        s.push_str(&format!("    {}\n", print_term(&blk.term)));
    }
    s.push_str("}\n");
    s
}

fn print_inst(i: &IrInst) -> String {
    match i {
        IrInst::Const { dst, value, .. } => format!("{} = const {:?}", dst, value),
        IrInst::Unary { dst, op, src, .. } => format!("{} = unary {:?} {}", dst, op, src),
        IrInst::Binary { dst, op, lhs, rhs, .. } => format!("{} = bin {:?} {}, {}", dst, op, lhs, rhs),
        IrInst::Call { dst, name, args, .. } => format!("{} = call @{}({})", dst, name, args.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")),
        IrInst::Intrinsic { dst, name, args, .. } => format!("{} = intrinsic @{}({})", dst, name, args.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")),
        IrInst::Phi { dst, sources, .. } => format!("{} = phi [{}]", dst, sources.iter().map(|(b, v)| format!("{} from {}", v, b)).collect::<Vec<_>>().join(", ")),
        IrInst::Load { dst, base, index, .. } => format!("{} = load {}[{}]", dst, base, index),
        IrInst::Store { dst, base, index, value, .. } => format!("{} = store {}[{}] <- {}", dst, base, index, value),
    }
}

fn print_term(t: &IrTerm) -> String {
    match t {
        IrTerm::Return(None) => "return".into(),
        IrTerm::Return(Some(r)) => format!("return {}", r),
        IrTerm::Jump(b) => format!("jump {}", b),
        IrTerm::Branch { cond, then_blk, else_blk } => format!("br {} ? {} : {}", cond, then_blk, else_blk),
        IrTerm::Unreachable => "unreachable".into(),
    }
}

