// SPDX-License-Identifier: MIT
//! Integration tests for `v16_ir` op purity metadata and reference evaluator semantics.

use cranelift_entity::EntityRef;
use v16_ir::{
    BinaryOp, CmpPred, EvalExit, EvalVal, Math1, PrimGraph, PrimOp, Terminator, UnaryOp, Val,
    ValType, ValueId, eval_reference, eval_reference_checked,
};

#[test]
fn purity_matches_deopt_free_ops() {
    let v = ValueId::new(0);
    let un = |op| PrimOp::Unary { op, val: v };
    let bin = |op| PrimOp::Binary { op, lhs: v, rhs: v };
    let cases = [
        (un(UnaryOp::BitNot), ValType::I64, true),
        (un(UnaryOp::Neg), ValType::F64, true),
        (un(UnaryOp::Neg), ValType::I64, false),
        (un(UnaryOp::Math(Math1::Sqrt)), ValType::F64, false),
        (bin(BinaryOp::BitXor), ValType::I64, true),
        (bin(BinaryOp::Add), ValType::F64, true),
        (bin(BinaryOp::Add), ValType::I64, false),
        (bin(BinaryOp::Div), ValType::F64, false),
        (
            PrimOp::Cast {
                to: ValType::F64,
                val: v,
            },
            ValType::I64,
            true,
        ),
        (
            PrimOp::Cast {
                to: ValType::I64,
                val: v,
            },
            ValType::F64,
            false,
        ),
        (PrimOp::SafepointPoll {}, ValType::I64, false),
    ];
    for (op, ty, expected) in cases {
        assert_eq!(op.is_pure_for_operands(ty), expected, "{op:?} ({ty:?})");
    }
}

#[test]
fn return_pair_and_safepoint_exit() {
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::F64]);
    let e = g.entry;
    let a = g.param(e, 0);
    let b = g.param(e, 1);
    g.set_term(e, Terminator::ReturnPair(b, a));
    match eval_reference(&g, &[Val::I64(7), Val::F64(-0.0)], 32).expect("pair eval") {
        EvalVal::Pair(x, y) => {
            assert!(x.bit_eq(Val::F64(-0.0)));
            assert!(y.bit_eq(Val::I64(7)));
        }
        EvalVal::Single(_) => panic!("expected pair"),
    }

    let mut lp = PrimGraph::new_i64(1);
    let le = lp.entry;
    let n = lp.param(le, 0);
    let z = lp.const_i64(le, 0);
    let one = lp.const_i64(le, 1);
    let hdr = lp.add_block();
    let body = lp.add_block();
    let exit = lp.add_block();
    let i = lp.add_block_param(hdr, ValType::I64);
    lp.set_term(
        le,
        Terminator::Jump {
            target: hdr,
            args: vec![z],
        },
    );
    let cond = lp.compare(hdr, CmpPred::Lt, i, n);
    lp.set_term(
        hdr,
        Terminator::BranchIf {
            cond,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let _ = lp.safepoint(body);
    let ni = lp.binary(body, BinaryOp::Add, i, one);
    lp.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: vec![ni],
        },
    );
    lp.set_term(exit, Terminator::Return(i));

    let mut polls = 0usize;
    let res = eval_reference_checked(&lp, &[Val::I64(10)], 200, || {
        polls += 1;
        polls == 3
    });
    assert_eq!(res.unwrap_err(), EvalExit::Safepoint);
    assert_eq!(polls, 3);
}
