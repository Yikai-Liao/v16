// SPDX-License-Identifier: MIT
//! Non-exec Miri strict-provenance tests for AArch64 IR verify, regalloc, and decode-verify.

use v16_codegen::{TargetArch, compile_graph};
use v16_ir::{BinaryOp, CmpPred, Math1, PrimGraph, Terminator, UnaryOp, ValType};

#[test]
fn aarch64_scalar_loop_compiles() {
    let mut g = PrimGraph::new(vec![ValType::I64]);
    let entry = g.entry;
    let n = g.param(entry, 0);
    let zero = g.const_i64(entry, 0);
    let one = g.const_i64(entry, 1);

    let hdr = g.add_block();
    let i_phi = g.add_block_param(hdr, ValType::I64);
    let acc_phi = g.add_block_param(hdr, ValType::I64);
    let body = g.add_block();
    let exit = g.add_block();

    g.set_term(
        entry,
        Terminator::Jump {
            target: hdr,
            args: vec![zero, zero],
        },
    );
    let cond = g.compare(hdr, CmpPred::Lt, i_phi, n);
    g.set_term(
        hdr,
        Terminator::BranchIf {
            cond,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let next_acc = g.binary(body, BinaryOp::Add, acc_phi, i_phi);
    let next_i = g.binary(body, BinaryOp::Add, i_phi, one);
    g.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: vec![next_i, next_acc],
        },
    );
    g.set_term(exit, Terminator::Return(acc_phi));

    let art = compile_graph(&g, TargetArch::AArch64).expect("aarch64 loop");
    assert!(!art.code().is_empty());
    assert_eq!(art.code().len() % 4, 0);
}

#[test]
fn aarch64_float_tuple_compiles() {
    let mut g = PrimGraph::new(vec![ValType::F64, ValType::F64]);
    let entry = g.entry;
    let a = g.param(entry, 0);
    let b = g.param(entry, 1);
    let s = g.binary(entry, BinaryOp::Add, a, b);
    let r = g.unary(entry, UnaryOp::Math(Math1::Sqrt), s);
    g.set_term(entry, Terminator::ReturnTuple(vec![s, r].into()));

    let art = compile_graph(&g, TargetArch::AArch64).expect("aarch64 float tuple");
    assert!(!art.code().is_empty());
    assert_eq!(art.code().len() % 4, 0);
}

#[test]
fn aarch64_rejects_entry_pred() {
    let mut g = PrimGraph::new(vec![]);
    let entry = g.entry;
    g.set_term(
        entry,
        Terminator::Jump {
            target: entry,
            args: vec![],
        },
    );
    let res = compile_graph(&g, TargetArch::AArch64);
    assert!(
        res.is_err(),
        "expected AArch64 rejection of entry self-edge CFG, got {res:?}"
    );
}
