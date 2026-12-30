// SPDX-License-Identifier: MIT
//! Integration tests for `v16_ir` op purity metadata and reference evaluator semantics.

use cranelift_entity::EntityRef;
use v16_ir::{
    BinaryOp, CmpPred, EvalExit, EvalVal, Math1, Math2, PrimGraph, PrimOp, Terminator, UnaryOp,
    Val, ValType, ValueId, VerifyErr, eval_reference, eval_reference_checked, verify_graph,
};

#[test]
fn py_hypot_matches_cpython_315_bits() {
    let cases = [
        (667.0 * 0.0001, 0.5, 0x3fe02448db0ef503),
        (1112.0 * 0.0001, 0.5, 0x3fe064133cc56f89),
        (5e-324, 0.5, 0x3fe0000000000000),
        (f64::MAX, 0.0, 0x7fefffffffffffff),
    ];
    for (x, y, expected) in cases {
        assert_eq!(v16_ir::py_hypot_f64(x, y).to_bits(), expected);
    }
    assert_eq!(v16_ir::py_hypot_f64(f64::INFINITY, f64::NAN), f64::INFINITY);
    assert!(v16_ir::py_hypot_f64(f64::NAN, 1.0).is_nan());
    assert_eq!(v16_ir::py_hypot_f64(-0.0, -0.0).to_bits(), 0.0f64.to_bits());
}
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
    g.set_term(e, Terminator::ReturnTuple(Box::new([b, a])));
    match eval_reference(&g, &[Val::I64(7), Val::F64(-0.0)], 32).expect("tuple eval") {
        EvalVal::Tuple(vs) => {
            assert_eq!(vs.len(), 2);
            assert!(vs[0].bit_eq(Val::F64(-0.0)));
            assert!(vs[1].bit_eq(Val::I64(7)));
        }
        EvalVal::Single(_) => panic!("expected tuple"),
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

#[test]
fn exp_copysign_purity_eval_and_tuple_verifier() {
    let v = ValueId::new(0);
    assert_eq!(Math1::COUNT, 27);
    assert_eq!(Math2::COUNT, 4);
    for &m1 in Math1::ALL {
        assert_eq!(
            PrimOp::Unary {
                op: UnaryOp::Math(m1),
                val: v
            }
            .is_pure_for_operands(ValType::F64),
            m1.is_pure()
        );
    }
    for &m2 in Math2::ALL {
        assert_eq!(
            PrimOp::Binary {
                op: BinaryOp::Math(m2),
                lhs: v,
                rhs: v
            }
            .is_pure_for_operands(ValType::F64),
            m2.is_pure()
        );
    }
    assert!(v16_ir::py_pow_f64(0.0, -1.0).is_none());
    assert!(v16_ir::py_pow_f64(-2.0, 0.5).is_none());
    assert!(v16_ir::py_pow_f64(1e308, 2.0).is_none());
    assert_eq!(
        v16_ir::py_pow_f64(-0.0, f64::NEG_INFINITY),
        Some(f64::INFINITY)
    );
    assert_eq!(v16_ir::py_pow_f64(-1.0, f64::INFINITY), Some(1.0));
    assert_eq!(v16_ir::py_pow_f64(1.0, f64::NAN), Some(1.0));
    assert_eq!(v16_ir::py_pow_f64(f64::NAN, 0.0), Some(1.0));

    // ReturnTuple with arity < 2 must be rejected by verify_graph.
    let mut bad = PrimGraph::new_i64(1);
    let p = bad.param(bad.entry, 0);
    bad.set_term(bad.entry, Terminator::ReturnTuple(Box::new([p])));
    assert_eq!(verify_graph(&bad), Err(VerifyErr::ReturnTypeMismatch));

    // Exp boundary: 709.78271289338397 is finite, nextafter overflows -> Deopt(1).
    let mut eg = PrimGraph::new(vec![ValType::F64]);
    let ex = eg.param(eg.entry, 0);
    let er = eg.unary(eg.entry, UnaryOp::Math(Math1::Exp), ex);
    eg.set_term(eg.entry, Terminator::Return(er));
    assert_eq!(verify_graph(&eg), Ok(()));
    assert!(
        eval_reference(&eg, &[Val::F64(709.782_712_893_384)], 16)
            .unwrap()
            .unwrap_single()
            .ty()
            == ValType::F64
    );
    assert_eq!(
        eval_reference(&eg, &[Val::F64(f64::from_bits(0x4086_2E42_FEFA_39F0))], 16).unwrap_err(),
        EvalExit::Deopt(1)
    );
    assert!(
        eval_reference(&eg, &[Val::F64(f64::INFINITY)], 16)
            .unwrap()
            .unwrap_single()
            .bit_eq(Val::F64(f64::INFINITY))
    );
    assert!(
        eval_reference(&eg, &[Val::F64(f64::NEG_INFINITY)], 16)
            .unwrap()
            .unwrap_single()
            .bit_eq(Val::F64(0.0))
    );

    // ReturnTuple(3) with Math2::Copysign signed-zero preservation.
    let mut tg = PrimGraph::new(vec![ValType::F64, ValType::F64, ValType::Bool]);
    let (a, b, c) = (
        tg.param(tg.entry, 0),
        tg.param(tg.entry, 1),
        tg.param(tg.entry, 2),
    );
    let cs = tg.binary(tg.entry, BinaryOp::Math(Math2::Copysign), a, b);
    tg.set_term(tg.entry, Terminator::ReturnTuple(Box::new([a, cs, c])));
    assert_eq!(verify_graph(&tg), Ok(()));
    match eval_reference(&tg, &[Val::F64(0.0), Val::F64(-1.0), Val::Bool(true)], 16)
        .expect("tuple3")
    {
        EvalVal::Tuple(vs) => {
            assert_eq!(vs.len(), 3);
            assert!(vs[0].bit_eq(Val::F64(0.0)));
            assert!(vs[1].bit_eq(Val::F64(-0.0)));
            assert!(vs[2].bit_eq(Val::Bool(true)));
        }
        EvalVal::Single(_) => panic!("expected tuple"),
    }
}
