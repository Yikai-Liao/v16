// SPDX-License-Identifier: MIT
//! Pure Python-free stratified multi-block SSA CFG IR, verifier, and reference oracle.

#![forbid(unsafe_code)]

mod algebra;
mod eval;
mod graph;
mod op;
mod rep;
mod verify;

pub use algebra::{
    BinaryOp, CmpPred, Math1, Math2, UnaryOp, cast_result_type, eval_binary, eval_cast,
    eval_unary, py_divmod_f64, py_divmod_i64, py_floordiv_f64, py_mod_f64,
};
pub use cranelift_entity::EntityRef;
pub use eval::{EvalExit, eval_reference};
pub use graph::{Block, Inst, PrimGraph, Terminator};
pub use op::{OpCategory, OpEffect, PRIM_OP_NAMES, PrimOp, PrimOpKind, PrimVisitor};
pub use rep::{BlockId, ConstVal, InstId, Val, ValRep, ValType, ValueId};
pub use verify::{VerifyErr, verify_graph};
