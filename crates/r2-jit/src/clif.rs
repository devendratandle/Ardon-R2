//! Small adapters to Cranelift's instruction builder, shared by every
//! code generator, so one place follows its interface.

use cranelift::prelude::{TrapCode, Value};
use cranelift_codegen::ir::BlockArg;

/// The trap for a point the generated code never reaches.
pub(crate) const UNREACHABLE: TrapCode = TrapCode::unwrap_user(1);

/// Values as the arguments of a jump to a block.
pub(crate) fn block_args(values: &[Value]) -> Vec<BlockArg> {
    values.iter().copied().map(BlockArg::from).collect()
}
