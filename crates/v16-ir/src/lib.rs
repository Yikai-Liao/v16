// SPDX-License-Identifier: MIT
//! Pure Python-free stratified multi-block SSA CFG IR, verifier, and reference oracle.

#![forbid(unsafe_code)]

mod algebra;
mod cfg_opt;
mod cfi;
mod eval;
mod graph;
mod op;
mod opt;
mod rep;
pub mod stdlib_math;
mod verify;

pub use algebra::{
    BinaryOp, CmpPred, F64_I64_MAX_BITS, F64_I64_MIN_BITS, UnaryOp, cast_result_type, eval_binary,
    eval_cast, eval_unary, py_divmod_f64, py_divmod_i64, py_floordiv_f64, py_mod_f64,
};
pub use cfg_opt::{dce, prune_cfg};
pub use cfi::{PrologueCfi, SavedReg};
pub use cranelift_entity::EntityRef;
pub use eval::{EvalExit, EvalVal, eval_reference, eval_reference_checked};
pub use graph::{Block, Inst, PrimGraph, Terminator};
pub use op::{OpCategory, OpEffect, PRIM_OP_NAMES, PrimOp, PrimOpKind, PrimVisitor};
pub use opt::{OptStats, const_fold, gvn, licm, lower_domain_guards, optimize_graph};
pub use rep::{BlockId, ConstVal, InstId, Val, ValRep, ValType, ValueId};
pub use stdlib_math::{Math1, Math2, MathGuard, py_pow_f64};
pub use verify::{VerifyErr, guards_in_loops, verify_graph};
