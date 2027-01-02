// SPDX-License-Identifier: MIT
//! Integration tests for `v16_ir` op purity metadata and reference evaluator semantics.

use cranelift_entity::EntityRef;
use v16_ir::{
    BinaryOp, CmpPred, EvalExit, EvalVal, Math1, Math2, PrimGraph, PrimOp, Terminator, UnaryOp,
    Val, ValType, ValueId, VerifyErr, eval_reference, eval_reference_checked, optimize_graph,
    verify_graph,
};

#[test]
fn licm_hoists_const_divisor_only() {
    let mut g = PrimGraph::new_i64(3);
    let entry = g.entry;
    let (x, d, n) = (g.param(entry, 0), g.param(entry, 1), g.param(entry, 2));
    let zero = g.const_i64(entry, 0);
    let one = g.const_i64(entry, 1);
    let good = g.const_i64(entry, 4093);
    let shift = g.const_i64(entry, 3);
    let minus_one = g.const_i64(entry, -1);
    let header = g.add_block();
    let body = g.add_block();
    let exit = g.add_block();
    let i = g.add_block_param(header, ValType::I64);
    let acc = g.add_block_param(header, ValType::I64);
    g.set_term(
        entry,
        Terminator::Jump {
            target: header,
            args: vec![zero, zero],
        },
    );
    let cond = g.compare(header, CmpPred::Lt, i, n);
    g.set_term(
        header,
        Terminator::BranchIf {
            cond,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let rem_good = g.binary(body, BinaryOp::Mod, x, good);
    let shr = g.binary(body, BinaryOp::Shr, x, shift);
    let rem_neg_one = g.binary(body, BinaryOp::Mod, x, minus_one);
    let rem_dynamic = g.binary(body, BinaryOp::Mod, x, d);
    let rem_zero = g.binary(body, BinaryOp::Mod, x, zero);
    let acc1 = g.binary(body, BinaryOp::Add, acc, rem_good);
    let acc2 = g.binary(body, BinaryOp::Add, acc1, shr);
    let acc3 = g.binary(body, BinaryOp::Add, acc2, rem_neg_one);
    let acc4 = g.binary(body, BinaryOp::Add, acc3, rem_dynamic);
    let next_acc = g.binary(body, BinaryOp::Add, acc4, rem_zero);
    let next = g.binary(body, BinaryOp::Add, i, one);
    g.set_term(
        body,
        Terminator::Jump {
            target: header,
            args: vec![next, next_acc],
        },
    );
    g.set_term(exit, Terminator::Return(acc));

    optimize_graph(&mut g);
    let inst_block = |value: ValueId| {
        g.blocks.iter().find_map(|(block_id, block)| {
            block
                .insts
                .iter()
                .any(|&inst| {
                    g.insts[inst]
                        .result
                        .is_some_and(|(result, _)| result == value)
                })
                .then_some(block_id)
        })
    };
    assert_eq!(inst_block(rem_good), Some(entry), "rem_good block");
    assert_eq!(inst_block(shr), Some(entry), "shr block");
    // Guarded `rem_zero` folds to `Terminator::Deopt` inside `body` (never hoisted).
    assert_eq!(inst_block(rem_zero), None, "rem_zero must be eliminated");
    let terms: Vec<_> = g
        .blocks
        .iter()
        .map(|(b, blk)| (b, blk.term.clone()))
        .collect();
    assert!(
        g.blocks
            .values()
            .any(|b| b.term == Terminator::Deopt { reason: 1 }),
        "missing Deopt(1) terminator; remaining terminators={terms:?}"
    );
    let neg_one_bb = inst_block(rem_neg_one);
    assert!(
        neg_one_bb.is_some_and(|b| b != entry),
        "rem_neg_one expected outside {entry:?}, got {neg_one_bb:?}"
    );
    let dyn_bb = inst_block(rem_dynamic);
    assert!(
        dyn_bb.is_some_and(|b| b != entry),
        "rem_dynamic expected outside {entry:?}, got {dyn_bb:?}"
    );
    assert_eq!(
        eval_reference(&g, &[Val::I64(5), Val::I64(2), Val::I64(0)], 64)
            .expect("zero trip")
            .unwrap_single()
            .to_bits(),
        0
    );
    assert_eq!(
        eval_reference(&g, &[Val::I64(5), Val::I64(2), Val::I64(1)], 64).unwrap_err(),
        EvalExit::Deopt(1)
    );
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
        (
            PrimOp::Guard {
                cond: v,
                invert: false,
                reason: 1,
            },
            ValType::Bool,
            false,
        ),
        (PrimOp::SafepointPoll {}, ValType::I64, false),
    ];
    for (op, ty, expected) in cases {
        assert_eq!(op.is_pure_for_operands(ty), expected, "{op:?} ({ty:?})");
    }
}

#[test]
fn guard_type_and_purity() {
    let mut g = PrimGraph::new_i64(1);
    let x = g.param(g.entry, 0);
    assert_eq!(
        g.op_result_type(&PrimOp::Guard {
            cond: x,
            invert: false,
            reason: 1
        }),
        Err("guard cond must be bool")
    );
    let c = g.const_bool(g.entry, true);
    g.guard(g.entry, c, 7);
    g.set_term(g.entry, Terminator::Return(x));
    assert_eq!(verify_graph(&g), Ok(()));
    assert_eq!(
        eval_reference(&g, &[Val::I64(42)], 16)
            .expect("ok")
            .unwrap_single()
            .to_bits(),
        42
    );
    let mut gf = PrimGraph::new_i64(1);
    let fx = gf.param(gf.entry, 0);
    let f = gf.const_bool(gf.entry, false);
    gf.guard(gf.entry, f, 9);
    gf.set_term(gf.entry, Terminator::Return(fx));
    assert_eq!(verify_graph(&gf), Ok(()));
    assert_eq!(
        eval_reference(&gf, &[Val::I64(42)], 16).unwrap_err(),
        EvalExit::Deopt(9)
    );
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
fn exp_copysign_purity_and_tuple() {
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

#[test]
fn verify_rejects_malformed_graphs() {
    let mut empty = PrimGraph::new(vec![]);
    empty.blocks.clear();
    assert_eq!(verify_graph(&empty), Err(VerifyErr::Empty));

    let mut bad_entry = PrimGraph::new_i64(1);
    let be = bad_entry.entry;
    bad_entry.add_block_param(be, ValType::I64);
    let bp = bad_entry.param(be, 0);
    bad_entry.set_term(be, Terminator::Return(bp));
    assert_eq!(verify_graph(&bad_entry), Err(VerifyErr::BadEntry));

    let mut entry_pred = PrimGraph::new_i64(1);
    let ee = entry_pred.entry;
    entry_pred.set_term(
        ee,
        Terminator::Jump {
            target: ee,
            args: vec![],
        },
    );
    assert_eq!(verify_graph(&entry_pred), Err(VerifyErr::EntryHasPreds));

    let mut arity = PrimGraph::new_i64(1);
    let ae = arity.entry;
    let ap = arity.param(ae, 0);
    let ab = arity.add_block();
    let abp = arity.add_block_param(ab, ValType::I64);
    arity.set_term(
        ae,
        Terminator::Jump {
            target: ab,
            args: vec![],
        },
    );
    arity.set_term(ab, Terminator::Return(abp));
    assert_eq!(
        verify_graph(&arity),
        Err(VerifyErr::ArityMismatch { from: ae, to: ab })
    );
    let _ = ap;

    let mut dom = PrimGraph::new_i64(2);
    let (da, db) = (dom.param(dom.entry, 0), dom.param(dom.entry, 1));
    let dc = dom.compare(dom.entry, CmpPred::Lt, da, db);
    let (dt, df) = (dom.add_block(), dom.add_block());
    let dt_val = dom.binary(dt, BinaryOp::Add, da, db);
    dom.set_term(
        dom.entry,
        Terminator::BranchIf {
            cond: dc,
            then_bb: dt,
            then_args: vec![],
            else_bb: df,
            else_args: vec![],
        },
    );
    dom.set_term(dt, Terminator::Return(dt_val));
    dom.set_term(df, Terminator::Return(dt_val));
    assert_eq!(
        verify_graph(&dom),
        Err(VerifyErr::NotDominated {
            use_bb: df,
            val: dt_val
        })
    );

    let mut unreach = PrimGraph::new_i64(1);
    let up = unreach.param(unreach.entry, 0);
    let orphan = unreach.add_block();
    unreach.set_term(unreach.entry, Terminator::Return(up));
    unreach.set_term(orphan, Terminator::Return(up));
    assert_eq!(
        verify_graph(&unreach),
        Err(VerifyErr::UnreachableBlock(orphan))
    );

    let mut bad_param = PrimGraph::new_i64(1);
    let bad_p = bad_param.param(bad_param.entry, 0);
    let pi = bad_param.blocks[bad_param.entry].insts[0];
    bad_param.insts[pi].op = PrimOp::Param { index: 3 };
    bad_param.set_term(bad_param.entry, Terminator::Return(bad_p));
    assert!(matches!(
        verify_graph(&bad_param),
        Err(VerifyErr::BadParam { index: 3, .. })
    ));

    let mut dup_inst = PrimGraph::new_i64(1);
    let dp = dup_inst.param(dup_inst.entry, 0);
    let first_iid = dup_inst.blocks[dup_inst.entry].insts[0];
    dup_inst.blocks[dup_inst.entry].insts.push(first_iid);
    dup_inst.set_term(dup_inst.entry, Terminator::Return(dp));
    assert_eq!(
        verify_graph(&dup_inst),
        Err(VerifyErr::DuplicateInst(first_iid))
    );

    let mut bad_ty = PrimGraph::new(vec![ValType::I64, ValType::Bool]);
    let (ti, tb) = (bad_ty.param(bad_ty.entry, 0), bad_ty.param(bad_ty.entry, 1));
    let iid = bad_ty.blocks[bad_ty.entry].insts[0];
    let mut bad_inst = bad_ty.insts[iid];
    bad_inst.op = PrimOp::Binary {
        op: BinaryOp::Add,
        lhs: ti,
        rhs: tb,
    };
    let bi = bad_ty.insts.push(bad_inst);
    bad_ty.blocks[bad_ty.entry].insts.push(bi);
    bad_ty.set_term(bad_ty.entry, Terminator::Return(ti));
    assert_eq!(
        verify_graph(&bad_ty),
        Err(VerifyErr::BadOp(
            "binary op requires matching operand types"
        ))
    );

    let mut ret_mis = PrimGraph::new(vec![ValType::I64, ValType::Bool]);
    let (ra, rb) = (
        ret_mis.param(ret_mis.entry, 0),
        ret_mis.param(ret_mis.entry, 1),
    );
    let (rt, rf) = (ret_mis.add_block(), ret_mis.add_block());
    ret_mis.set_term(
        ret_mis.entry,
        Terminator::BranchIf {
            cond: rb,
            then_bb: rt,
            then_args: vec![],
            else_bb: rf,
            else_args: vec![],
        },
    );
    ret_mis.set_term(rt, Terminator::Return(ra));
    ret_mis.set_term(rf, Terminator::ReturnTuple(Box::new([ra, rb])));
    assert_eq!(verify_graph(&ret_mis), Err(VerifyErr::ReturnTypeMismatch));

    let mut bad_blk = PrimGraph::new_i64(1);
    let ghost_bb = v16_ir::BlockId::new(99);
    bad_blk.set_term(
        bad_blk.entry,
        Terminator::Jump {
            target: ghost_bb,
            args: vec![],
        },
    );
    assert_eq!(verify_graph(&bad_blk), Err(VerifyErr::BadBlock(ghost_bb)));

    let mut bad_inst = PrimGraph::new_i64(1);
    let bip = bad_inst.param(bad_inst.entry, 0);
    let ghost_iid = v16_ir::InstId::new(99);
    bad_inst.blocks[bad_inst.entry].insts.push(ghost_iid);
    bad_inst.set_term(bad_inst.entry, Terminator::Return(bip));
    assert_eq!(verify_graph(&bad_inst), Err(VerifyErr::BadInst(ghost_iid)));

    let mut bad_val = PrimGraph::new_i64(1);
    let ghost_v = ValueId::new(99);
    bad_val.set_term(bad_val.entry, Terminator::Return(ghost_v));
    assert_eq!(verify_graph(&bad_val), Err(VerifyErr::BadValue(ghost_v)));

    let mut dup_def = PrimGraph::new_i64(1);
    let ddp = dup_def.param(dup_def.entry, 0);
    let ddb = dup_def.add_block();
    let _ = dup_def.add_block_param(ddb, ValType::I64);
    dup_def.blocks[ddb].params[0].0 = ddp;
    dup_def.set_term(
        dup_def.entry,
        Terminator::Jump {
            target: ddb,
            args: vec![ddp],
        },
    );
    dup_def.set_term(ddb, Terminator::Return(ddp));
    assert_eq!(verify_graph(&dup_def), Err(VerifyErr::DuplicateDef(ddp)));

    let mut ty_mis = PrimGraph::new_i64(1);
    let tmp = ty_mis.param(ty_mis.entry, 0);
    let tmb = ty_mis.add_block();
    ty_mis.set_term(
        ty_mis.entry,
        Terminator::BranchIf {
            cond: tmp,
            then_bb: tmb,
            then_args: vec![],
            else_bb: tmb,
            else_args: vec![],
        },
    );
    ty_mis.set_term(tmb, Terminator::Return(tmp));
    assert_eq!(
        verify_graph(&ty_mis),
        Err(VerifyErr::TypeMismatch {
            expected: ValType::Bool,
            got: ValType::I64
        })
    );
}

#[test]
fn hypot_dekker_matches_fma_bits() {
    use v16_ir::stdlib_math::{py_hypot_f64, py_hypot_f64_dekker};
    let check = |x: f64, y: f64| {
        let a = py_hypot_f64(x, y);
        let b = py_hypot_f64_dekker(x, y);
        if a.is_nan() && b.is_nan() {
            return;
        }
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "hypot mismatch x={x:e} ({:#x}) y={y:e} ({:#x}) fma={a:e} ({:#x}) dekker={b:e} ({:#x})",
            x.to_bits(),
            y.to_bits(),
            a.to_bits(),
            b.to_bits()
        );
    };
    let edges = [
        0.0_f64,
        -0.0,
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        f64::MIN_POSITIVE,
        f64::from_bits(0x23c0_0000_0000_0000), // 2^-451
        f64::from_bits(0x23d0_0000_0000_0000), // 2^-450
        f64::from_bits(0x23e0_0000_0000_0000), // 2^-449
        1.0,
        3.0,
        4.0,
        0.6,
        0.8,
        f64::from_bits(0x5f20_0000_0000_0000), // 2^499
        f64::from_bits(0x5f30_0000_0000_0000), // 2^500
        f64::from_bits(0x5f40_0000_0000_0000), // 2^501
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0x7ff8_0000_0000_0001),
    ];
    for &x in &edges {
        for &y in &edges {
            check(x, y);
        }
    }
    // Targeted near-midpoint & huge-ratio pairs exercising `hypot_midpoint_safe`.
    for scale in [
        1.0,
        f64::from_bits(0x23d0_0000_0000_0000), // 2^-450
        f64::from_bits(0x5f30_0000_0000_0000), // 2^500
    ] {
        for (bx, by) in [
            (289.0 / 256.0, 17.0 * f64::from_bits(0x3e10_0000_0000_0000)),
            (25.0 / 16.0, 5.0 * f64::from_bits(0x3e30_0000_0000_0000)),
            (1.0, f64::from_bits(0x3ca0_0000_0000_0000)), // y = 2^-53 * x
            (1.0, f64::from_bits(0x3cb0_0000_0000_0000)), // y = 2^-52 * x
            (1.0, f64::from_bits(0x3e40_0000_0000_0000)), // y = 2^-27 * x
            (1.0, f64::from_bits(0x3e50_0000_0000_0000)), // y = 2^-26 * x
        ] {
            for d in -4i64..=4 {
                let py = f64::from_bits((by * scale).to_bits().wrapping_add_signed(d));
                check(bx * scale, py);
                check(py, bx * scale);
            }
        }
    }
    let mut s = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let exps = [0u64, 1, 572, 573, 574, 1023, 1522, 1523, 1524, 2046];
    for _ in 0..10_000 {
        let sign_x = (next_u64() & 1) << 63;
        let sign_y = (next_u64() & 1) << 63;
        let ex = if (next_u64() & 3) == 0 {
            exps[(next_u64() as usize) % exps.len()]
        } else {
            next_u64() % 2047
        };
        let ey = if (next_u64() & 3) == 0 {
            exps[(next_u64() as usize) % exps.len()]
        } else {
            next_u64() % 2047
        };
        let mx = next_u64() & 0x000f_ffff_ffff_ffff;
        let my = next_u64() & 0x000f_ffff_ffff_ffff;
        check(
            f64::from_bits(sign_x | (ex << 52) | mx),
            f64::from_bits(sign_y | (ey << 52) | my),
        );
    }
}
