// SPDX-License-Identifier: MIT
//! Exhaustive differential and governance tests for `v16_ir::opt`.

use v16_ir::{
    BinaryOp, CmpPred, EvalExit, EvalVal, Math1, Math2, PrimGraph, PrimOp, Terminator, UnaryOp,
    Val, ValType, const_fold, dce, eval_reference, eval_reference_checked, guards_in_loops, gvn,
    licm, optimize_graph, prune_cfg, verify_graph,
};

fn assert_eval_eq(a: &PrimGraph, b: &PrimGraph, args: &[Val], limit: usize) {
    let ra = eval_reference(a, args, limit);
    let rb = eval_reference(b, args, limit);
    match (ra, rb) {
        (Ok(EvalVal::Single(x)), Ok(EvalVal::Single(y))) => {
            assert!(
                x.bit_eq(y) || (is_nan(x) && is_nan(y)),
                "single mismatch for {args:?}: orig={x:?} opt={y:?}"
            );
        }
        (Ok(EvalVal::Tuple(xs)), Ok(EvalVal::Tuple(ys))) => {
            assert_eq!(xs.len(), ys.len(), "tuple arity mismatch for {args:?}");
            for (i, (x, y)) in xs.iter().zip(ys.iter()).enumerate() {
                assert!(
                    x.bit_eq(*y) || (is_nan(*x) && is_nan(*y)),
                    "tuple[{i}] mismatch for {args:?}: orig={x:?} opt={y:?}"
                );
            }
        }
        (Err(e1), Err(e2)) => assert_eq!(e1, e2, "exit mismatch for {args:?}"),
        (l, r) => panic!("result kind mismatch for {args:?}: orig={l:?} opt={r:?}"),
    }
}

fn is_nan(v: Val) -> bool {
    matches!(v, Val::F64(x) if x.is_nan())
}

fn inst_count(g: &PrimGraph) -> usize {
    g.blocks.values().map(|b| b.insts.len()).sum()
}

fn verify_and_compare(orig: &PrimGraph, opt: &PrimGraph, inputs: &[Vec<Val>], limit: usize) {
    assert_eq!(verify_graph(orig), Ok(()), "orig failed verify_graph");
    assert_eq!(verify_graph(opt), Ok(()), "opt failed verify_graph");
    for args in inputs {
        assert_eval_eq(orig, opt, args, limit);
    }
}

#[test]
fn const_fold_exact_semantics_and_traps() {
    // Integer identities + constant branch collapse
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let x = g.param(e, 0);
    let z = g.const_i64(e, 0);
    let one = g.const_i64(e, 1);
    let neg1 = g.const_i64(e, -1);
    let a = g.binary(e, BinaryOp::Add, x, z);
    let b = g.binary(e, BinaryOp::Mul, a, one);
    let c = g.binary(e, BinaryOp::Sub, b, z);
    let d = g.binary(e, BinaryOp::BitAnd, c, neg1);
    let f = g.binary(e, BinaryOp::BitOr, d, z);
    let h = g.binary(e, BinaryOp::BitXor, f, z);
    let eq = g.compare(e, CmpPred::Eq, h, h);
    let tbb = g.add_block();
    let ebb = g.add_block();
    g.set_term(
        e,
        Terminator::BranchIf {
            cond: eq,
            then_bb: tbb,
            then_args: vec![],
            else_bb: ebb,
            else_args: vec![],
        },
    );
    let s = g.binary(tbb, BinaryOp::Sub, h, h);
    g.set_term(tbb, Terminator::Return(s));
    g.set_term(ebb, Terminator::Return(one));

    let orig = g.clone();
    assert!(const_fold(&mut g));
    assert!(matches!(g.blocks[e].term, Terminator::Jump { .. }));
    let mut opt = orig.clone();
    let st = optimize_graph(&mut opt);
    assert!(st.nodes_after < st.nodes_before);
    verify_and_compare(
        &orig,
        &opt,
        &[
            vec![Val::I64(0)],
            vec![Val::I64(42)],
            vec![Val::I64(i64::MIN)],
        ],
        64,
    );

    // IEEE-754 non-folding traps: x + 0.0 (-0.0 -> +0.0), x * 0.0 (NaN/inf/-1.0), x == x (NaN)
    let mut fg = PrimGraph::new(vec![ValType::F64]);
    let fe = fg.entry;
    let fx = fg.param(fe, 0);
    let fz = fg.const_f64(fe, 0.0);
    let sum = fg.binary(fe, BinaryOp::Add, fx, fz);
    let prod = fg.binary(fe, BinaryOp::Mul, fx, fz);
    let diff = fg.binary(fe, BinaryOp::Sub, fx, fx);
    let feq = fg.compare(fe, CmpPred::Eq, fx, fx);
    let fne = fg.compare(fe, CmpPred::Ne, fx, fx);
    let b1 = fg.cast(fe, ValType::I64, feq);
    let b2 = fg.cast(fe, ValType::I64, fne);
    let _ = (sum, prod, diff, b1, b2);
    fg.set_term(fe, Terminator::ReturnTuple(Box::new([sum, prod])));
    let forig = fg.clone();
    assert!(!const_fold(&mut fg));
    verify_and_compare(
        &forig,
        &fg,
        &[
            vec![Val::F64(-0.0)],
            vec![Val::F64(0.0)],
            vec![Val::F64(-1.0)],
            vec![Val::F64(f64::NAN)],
            vec![Val::F64(f64::INFINITY)],
        ],
        64,
    );
    assert!(
        eval_reference(&fg, &[Val::F64(-0.0)], 32)
            .unwrap()
            .eq_pair(Val::F64(0.0), Val::F64(-0.0))
    );

    // f64 x == x must not fold (NaN -> false)
    let mut ng = PrimGraph::new(vec![ValType::F64]);
    let ne = ng.entry;
    let nx = ng.param(ne, 0);
    let nc = ng.compare(ne, CmpPred::Eq, nx, nx);
    ng.set_term(ne, Terminator::Return(nc));
    let norig = ng.clone();
    assert!(!const_fold(&mut ng));
    verify_and_compare(
        &norig,
        &ng,
        &[vec![Val::F64(f64::NAN)], vec![Val::F64(1.0)]],
        32,
    );

    // Overflow / div-by-zero / MIN // -1 / sqrt(-1) / bad shift / NaN->i64 must NOT fold
    let trap_builders: Vec<fn(&mut PrimGraph)> = vec![
        |g| {
            let a = g.const_i64(g.entry, i64::MAX);
            let b = g.const_i64(g.entry, 1);
            let r = g.binary(g.entry, BinaryOp::Add, a, b);
            g.set_term(g.entry, Terminator::Return(r));
        },
        |g| {
            let a = g.const_i64(g.entry, i64::MIN);
            let r = g.unary(g.entry, UnaryOp::Neg, a);
            g.set_term(g.entry, Terminator::Return(r));
        },
        |g| {
            let a = g.const_i64(g.entry, i64::MIN);
            let b = g.const_i64(g.entry, -1);
            let r = g.binary(g.entry, BinaryOp::FloorDiv, a, b);
            g.set_term(g.entry, Terminator::Return(r));
        },
        |g| {
            let a = g.const_i64(g.entry, 1);
            let b = g.const_i64(g.entry, 0);
            let r = g.binary(g.entry, BinaryOp::FloorDiv, a, b);
            g.set_term(g.entry, Terminator::Return(r));
        },
        |g| {
            let a = g.const_i64(g.entry, 1);
            let b = g.const_i64(g.entry, 64);
            let r = g.binary(g.entry, BinaryOp::Shl, a, b);
            g.set_term(g.entry, Terminator::Return(r));
        },
        |g| {
            let a = g.const_f64(g.entry, -1.0);
            let r = g.unary(g.entry, UnaryOp::Math(Math1::Sqrt), a);
            g.set_term(g.entry, Terminator::Return(r));
        },
        |g| {
            let a = g.const_f64(g.entry, f64::NAN);
            let r = g.cast(g.entry, ValType::I64, a);
            g.set_term(g.entry, Terminator::Return(r));
        },
        |g| {
            let a = g.const_f64(g.entry, 1.0);
            let b = g.const_f64(g.entry, 0.0);
            let r = g.binary(g.entry, BinaryOp::Div, a, b);
            g.set_term(g.entry, Terminator::Return(r));
        },
    ];
    for build in trap_builders {
        let mut tg = PrimGraph::new(vec![]);
        build(&mut tg);
        let torig = tg.clone();
        assert!(!const_fold(&mut tg), "trapping op must not fold");
        assert_eq!(
            eval_reference(&torig, &[], 32).unwrap_err(),
            EvalExit::Deopt(1)
        );
        assert_eq!(
            eval_reference(&tg, &[], 32).unwrap_err(),
            EvalExit::Deopt(1)
        );
    }
    // Verify Math1::Exp overflow does not fold, while special IEEE values fold bit-exactly,
    // Math2::Copysign preserves signed zero, and NaN == NaN / NaN != NaN / f64 x == x stay sound.
    let mut ovf_exp = PrimGraph::new(vec![]);
    let oe = ovf_exp.entry;
    let c710 = ovf_exp.const_f64(oe, 710.0);
    let r710 = ovf_exp.unary(oe, UnaryOp::Math(Math1::Exp), c710);
    ovf_exp.set_term(oe, Terminator::Return(r710));
    assert!(!const_fold(&mut ovf_exp));
    assert_eq!(
        eval_reference(&ovf_exp, &[], 32).unwrap_err(),
        EvalExit::Deopt(1)
    );

    let mut ieee = PrimGraph::new(vec![ValType::F64]);
    let ie = ieee.entry;
    let px = ieee.param(ie, 0);
    let pinf = ieee.const_f64(ie, f64::INFINITY);
    let ninf = ieee.const_f64(ie, f64::NEG_INFINITY);
    let nan = ieee.const_f64(ie, f64::NAN);
    let pz = ieee.const_f64(ie, 0.0);
    let neg1 = ieee.const_f64(ie, -1.0);
    let e_pinf = ieee.unary(ie, UnaryOp::Math(Math1::Exp), pinf);
    let e_ninf = ieee.unary(ie, UnaryOp::Math(Math1::Exp), ninf);
    let e_nan = ieee.unary(ie, UnaryOp::Math(Math1::Exp), nan);
    let cs = ieee.binary(ie, BinaryOp::Math(Math2::Copysign), pz, neg1);
    let nan_eq = ieee.compare(ie, CmpPred::Eq, nan, nan);
    let nan_ne = ieee.compare(ie, CmpPred::Ne, nan, nan);
    let self_ne = ieee.compare(ie, CmpPred::Ne, px, px);
    ieee.set_term(
        ie,
        Terminator::ReturnTuple(Box::new([
            e_pinf, e_ninf, e_nan, cs, nan_eq, nan_ne, self_ne,
        ])),
    );
    let ieee_orig = ieee.clone();
    assert!(const_fold(&mut ieee));
    verify_and_compare(
        &ieee_orig,
        &ieee,
        &[vec![Val::F64(f64::NAN)], vec![Val::F64(1.0)]],
        64,
    );
    if let Ok(EvalVal::Tuple(vs)) = eval_reference(&ieee, &[Val::F64(f64::NAN)], 64) {
        assert!(vs[0].bit_eq(Val::F64(f64::INFINITY)));
        assert!(vs[1].bit_eq(Val::F64(0.0)));
        assert!(is_nan(vs[2]));
        assert!(vs[3].bit_eq(Val::F64(-0.0)));
        assert!(vs[4].bit_eq(Val::Bool(false)));
        assert!(vs[5].bit_eq(Val::Bool(true)));
        assert!(vs[6].bit_eq(Val::Bool(true)));
    } else {
        panic!("expected 7-tuple");
    }
}

trait PairEq {
    fn eq_pair(self, a: Val, b: Val) -> bool;
}
impl PairEq for EvalVal {
    fn eq_pair(self, a: Val, b: Val) -> bool {
        matches!(self, EvalVal::Tuple(ref vs) if vs.len() == 2 && vs[0].bit_eq(a) && vs[1].bit_eq(b))
    }
}

#[test]
fn range_const_step_folds_check() {
    // Matches `lifter.rs::ForIter` shape for `for i in range(n): acc += i`
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let n = g.param(e, 0);
    let z = g.const_i64(e, 0);
    let one = g.const_i64(e, 1);
    let hdr = g.add_block();
    let pos_bb = g.add_block();
    let neg_bb = g.add_block();
    let body_pre = g.add_block();
    let exit_bb = g.add_block();
    let tramp = g.add_block();
    let (h_i, h_stop, h_step, h_acc) = (
        g.add_block_param(hdr, ValType::I64),
        g.add_block_param(hdr, ValType::I64),
        g.add_block_param(hdr, ValType::I64),
        g.add_block_param(hdr, ValType::I64),
    );
    let (b_i, b_stop, b_step, b_acc) = (
        g.add_block_param(body_pre, ValType::I64),
        g.add_block_param(body_pre, ValType::I64),
        g.add_block_param(body_pre, ValType::I64),
        g.add_block_param(body_pre, ValType::I64),
    );
    let ex_acc = g.add_block_param(exit_bb, ValType::I64);
    g.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: vec![z, n, one, z],
        },
    );
    let step_pos = g.compare(hdr, CmpPred::Gt, h_step, z);
    g.set_term(
        hdr,
        Terminator::BranchIf {
            cond: step_pos,
            then_bb: pos_bb,
            then_args: vec![],
            else_bb: neg_bb,
            else_args: vec![],
        },
    );
    let lt = g.compare(pos_bb, CmpPred::Lt, h_i, h_stop);
    g.set_term(
        pos_bb,
        Terminator::BranchIf {
            cond: lt,
            then_bb: body_pre,
            then_args: vec![h_i, h_stop, h_step, h_acc],
            else_bb: tramp,
            else_args: vec![],
        },
    );
    let gt = g.compare(neg_bb, CmpPred::Gt, h_i, h_stop);
    g.set_term(
        neg_bb,
        Terminator::BranchIf {
            cond: gt,
            then_bb: body_pre,
            then_args: vec![h_i, h_stop, h_step, h_acc],
            else_bb: tramp,
            else_args: vec![],
        },
    );
    g.set_term(
        tramp,
        Terminator::Jump {
            target: exit_bb,
            args: vec![h_acc],
        },
    );
    let ni = g.binary(body_pre, BinaryOp::Add, b_i, b_step);
    let nacc = g.binary(body_pre, BinaryOp::Add, b_acc, b_i);
    g.set_term(
        body_pre,
        Terminator::Jump {
            target: hdr,
            args: vec![ni, b_stop, b_step, nacc],
        },
    );
    g.set_term(exit_bb, Terminator::Return(ex_acc));

    let orig = g.clone();
    // Standalone prune_cfg drops invariant step & stop params
    let mut p = orig.clone();
    assert!(prune_cfg(&mut p));
    assert!(p.blocks[hdr].params.len() < orig.blocks[hdr].params.len());

    let mut opt = orig.clone();
    let st = optimize_graph(&mut opt);
    assert!(st.nodes_after < st.nodes_before, "stats={st:?}");
    assert!(
        opt.blocks.len() < orig.blocks.len(),
        "dead neg_bb/tramp must collapse"
    );
    assert_eq!(
        optimize_graph(&mut opt.clone()).nodes_after,
        st.nodes_after,
        "optimize_graph must be idempotent"
    );
    let inputs: Vec<_> = [-3, 0, 1, 5, 20]
        .into_iter()
        .map(|v| vec![Val::I64(v)])
        .collect();
    verify_and_compare(&orig, &opt, &inputs, 1000);
}

#[test]
fn gvn_dedups_consts_and_neg_zero() {
    let mut g = PrimGraph::new(vec![ValType::F64, ValType::F64]);
    let e = g.entry;
    let (cr, ci) = (g.param(e, 0), g.param(e, 1));
    let nzero = g.const_f64(e, -0.0);
    let pzero = g.const_f64(e, 0.0);
    let out_hdr = g.add_block();
    let in_hdr = g.add_block();
    let body = g.add_block();
    let latch = g.add_block();
    let exit = g.add_block();
    let oy = g.add_block_param(out_hdr, ValType::I64);
    let oacc = g.add_block_param(out_hdr, ValType::I64);
    let (k, zr, zi, iacc) = (
        g.add_block_param(in_hdr, ValType::I64),
        g.add_block_param(in_hdr, ValType::F64),
        g.add_block_param(in_hdr, ValType::F64),
        g.add_block_param(in_hdr, ValType::I64),
    );
    let z0 = g.const_i64(e, 0);
    g.set_term(
        e,
        Terminator::Jump {
            target: out_hdr,
            args: vec![z0, z0],
        },
    );
    let olimit = g.const_i64(out_hdr, 4);
    let ocond = g.compare(out_hdr, CmpPred::Lt, oy, olimit);
    let f0_a = g.const_f64(out_hdr, 0.0);
    let f0_b = g.const_f64(out_hdr, 0.0);
    let c0_a = g.const_i64(out_hdr, 0);
    g.set_term(
        out_hdr,
        Terminator::BranchIf {
            cond: ocond,
            then_bb: in_hdr,
            then_args: vec![c0_a, f0_a, f0_b, oacc],
            else_bb: exit,
            else_args: vec![],
        },
    );
    // Repeat constants heavily across inner header and body (75+ duplicates)
    let mut last_four = g.const_f64(in_hdr, 4.0);
    for _ in 0..25 {
        last_four = g.const_f64(in_hdr, 4.0);
    }
    let zr2 = g.binary(in_hdr, BinaryOp::Mul, zr, zr);
    let zi2 = g.binary(in_hdr, BinaryOp::Mul, zi, zi);
    let zr2_dup = g.binary(in_hdr, BinaryOp::Mul, zr, zr);
    let mag = g.binary(in_hdr, BinaryOp::Add, zr2, zi2);
    let _mag_dup = g.binary(in_hdr, BinaryOp::Add, zr2_dup, zi2);
    let esc = g.compare(in_hdr, CmpPred::Le, mag, last_four);
    let klim = g.const_i64(in_hdr, 8);
    let klt = g.compare(in_hdr, CmpPred::Lt, k, klim);
    let esc_i = g.cast(in_hdr, ValType::I64, esc);
    let klt_i = g.cast(in_hdr, ValType::I64, klt);
    let both = g.binary(in_hdr, BinaryOp::BitAnd, esc_i, klt_i);
    let z_chk = g.const_i64(in_hdr, 0);
    let go = g.compare(in_hdr, CmpPred::Ne, both, z_chk);
    g.set_term(
        in_hdr,
        Terminator::BranchIf {
            cond: go,
            then_bb: body,
            then_args: vec![],
            else_bb: latch,
            else_args: vec![],
        },
    );
    let mut two = g.const_f64(body, 2.0);
    for _ in 0..50 {
        two = g.const_f64(body, 2.0);
        let _ = g.const_i64(body, 1);
    }
    let one_b = g.const_i64(body, 1);
    let t = g.binary(body, BinaryOp::Sub, zr2, zi2);
    let nzr = g.binary(body, BinaryOp::Add, t, cr);
    let zri = g.binary(body, BinaryOp::Mul, zr, zi);
    let zri2 = g.binary(body, BinaryOp::Mul, two, zri);
    let nzi = g.binary(body, BinaryOp::Add, zri2, ci);
    let nk = g.binary(body, BinaryOp::Add, k, one_b);
    let nacc = g.binary(body, BinaryOp::Add, iacc, one_b);
    g.set_term(
        body,
        Terminator::Jump {
            target: in_hdr,
            args: vec![nk, nzr, nzi, nacc],
        },
    );
    let one_l = g.const_i64(latch, 1);
    let noy = g.binary(latch, BinaryOp::Add, oy, one_l);
    g.set_term(
        latch,
        Terminator::Jump {
            target: out_hdr,
            args: vec![noy, iacc],
        },
    );
    let _neg_vs_pos = g.compare(exit, CmpPred::Eq, nzero, pzero);
    let oacc_f = g.cast(exit, ValType::F64, oacc);
    g.set_term(exit, Terminator::ReturnTuple(Box::new([nzero, oacc_f])));

    let orig = g.clone();
    let mut g_only = orig.clone();
    assert!(gvn(&mut g_only));
    assert!(
        inst_count(&g_only) + 70 < inst_count(&orig),
        "constants must collapse"
    );
    // Ensure -0.0 and +0.0 were NOT merged by GVN
    let const_f64s: Vec<u64> = g_only
        .blocks
        .values()
        .flat_map(|b| &b.insts)
        .filter_map(|&i| {
            if let PrimOp::Constant {
                val: v16_ir::ConstVal::F64(bits),
            } = g_only.insts[i].op
            {
                Some(bits)
            } else {
                None
            }
        })
        .collect();
    assert!(const_f64s.contains(&(-0.0_f64).to_bits()));
    assert!(const_f64s.contains(&0.0_f64.to_bits()));

    let mut opt = orig.clone();
    let st = optimize_graph(&mut opt);
    assert!(st.nodes_after < st.nodes_before, "stats={st:?}");
    verify_and_compare(
        &orig,
        &opt,
        &[
            vec![Val::F64(0.0), Val::F64(0.0)],
            vec![Val::F64(0.5), Val::F64(0.5)],
            vec![Val::F64(-1.0), Val::F64(0.25)],
        ],
        50_000,
    );
}

#[test]
fn licm_hoists_guards_with_barriers() {
    // 1. Multi-entry header with two consecutive invariant guards (both polarities, custom reasons)
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::I64, ValType::I64]);
    let e = g.entry;
    let (n, x, y) = (g.param(e, 0), g.param(e, 1), g.param(e, 2));
    let z = g.const_i64(e, 0);
    let one = g.const_i64(e, 1);
    let hdr = g.add_block();
    let body = g.add_block();
    let exit = g.add_block();
    let i = g.add_block_param(hdr, ValType::I64);
    g.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: vec![z],
        },
    );
    // Two chained inline invariant guards (reasons 7 and 9)
    let inv_cmp1 = g.compare(hdr, CmpPred::Ne, x, z);
    g.guard(hdr, inv_cmp1, 7);
    let inv_cmp2 = g.compare(hdr, CmpPred::Ne, y, z);
    g.guard(hdr, inv_cmp2, 9);
    g.set_term(
        hdr,
        Terminator::Jump {
            target: body,
            args: vec![],
        },
    );
    let ni = g.binary(body, BinaryOp::Add, i, one);
    let cont = g.compare(body, CmpPred::Lt, ni, n);
    g.set_term(
        body,
        Terminator::BranchIf {
            cond: cont,
            then_bb: hdr,
            then_args: vec![ni],
            else_bb: exit,
            else_args: vec![],
        },
    );
    g.set_term(exit, Terminator::Return(ni));

    let orig = g.clone();
    assert_eq!(guards_in_loops(&orig), 2);
    let mut opt = orig.clone();
    let hoisted = licm(&mut opt);
    assert_eq!(hoisted, 2);
    assert_eq!(guards_in_loops(&opt), 0);
    let mut full = orig.clone();
    let st = optimize_graph(&mut full);
    assert_eq!(st.guards_hoisted_licm, 2);
    let inputs = vec![
        vec![Val::I64(5), Val::I64(2), Val::I64(3)],
        vec![Val::I64(5), Val::I64(0), Val::I64(3)], // reason 7
        vec![Val::I64(5), Val::I64(2), Val::I64(0)], // reason 9
        vec![Val::I64(5), Val::I64(0), Val::I64(0)], // reason 7 must win over 9!
    ];
    verify_and_compare(&orig, &opt, &inputs, 500);
    verify_and_compare(&orig, &full, &inputs, 500);
    assert_eq!(
        eval_reference(&full, &inputs[3], 500).unwrap_err(),
        EvalExit::Deopt(7)
    );

    // 2. Guard AFTER loop exit check `i < n` must NOT hoist above `i < n` (n=0, x=-1 must not deopt)
    let mut zg = PrimGraph::new(vec![ValType::I64, ValType::F64]);
    let ze = zg.entry;
    let (zn, zx) = (zg.param(ze, 0), zg.param(ze, 1));
    let zz = zg.const_i64(ze, 0);
    let zo = zg.const_i64(ze, 1);
    let zf = zg.const_f64(ze, 0.0);
    let zhdr = zg.add_block();
    let zbody = zg.add_block();
    let zok = zg.add_block();
    let zd = zg.add_block();
    let zexit = zg.add_block();
    let zi = zg.add_block_param(zhdr, ValType::I64);
    zg.set_term(
        ze,
        Terminator::Jump {
            target: zhdr,
            args: vec![zz],
        },
    );
    let zc = zg.compare(zhdr, CmpPred::Lt, zi, zn);
    zg.set_term(
        zhdr,
        Terminator::BranchIf {
            cond: zc,
            then_bb: zbody,
            then_args: vec![],
            else_bb: zexit,
            else_args: vec![],
        },
    );
    let non_neg = zg.compare(zbody, CmpPred::Ge, zx, zf);
    zg.set_term(
        zbody,
        Terminator::BranchIf {
            cond: non_neg,
            then_bb: zok,
            then_args: vec![],
            else_bb: zd,
            else_args: vec![],
        },
    );
    zg.set_term(zd, Terminator::Deopt { reason: 3 });
    let zni = zg.binary(zok, BinaryOp::Add, zi, zo);
    zg.set_term(
        zok,
        Terminator::Jump {
            target: zhdr,
            args: vec![zni],
        },
    );
    zg.set_term(zexit, Terminator::Return(zi));
    let zorig = zg.clone();
    assert_eq!(licm(&mut zg), 0);
    verify_and_compare(
        &zorig,
        &zg,
        &[
            vec![Val::I64(0), Val::F64(-1.0)],
            vec![Val::I64(3), Val::F64(-1.0)],
            vec![Val::I64(3), Val::F64(1.0)],
        ],
        200,
    );

    // 3. Guard AFTER SafepointPoll must NOT hoist past SafepointPoll (`eval_reference_checked` parity)
    let mut sg = PrimGraph::new(vec![ValType::I64, ValType::I64]);
    let se = sg.entry;
    let (sn, sx) = (sg.param(se, 0), sg.param(se, 1));
    let sz = sg.const_i64(se, 0);
    let so = sg.const_i64(se, 1);
    let shdr = sg.add_block();
    let sbody = sg.add_block();
    let sexit = sg.add_block();
    let si = sg.add_block_param(shdr, ValType::I64);
    sg.set_term(
        se,
        Terminator::Jump {
            target: shdr,
            args: vec![sz],
        },
    );
    sg.safepoint(shdr);
    let sc = sg.compare(shdr, CmpPred::Ne, sx, sz);
    sg.guard(shdr, sc, 5);
    sg.set_term(
        shdr,
        Terminator::Jump {
            target: sbody,
            args: vec![],
        },
    );
    let sni = sg.binary(sbody, BinaryOp::Add, si, so);
    let slt = sg.compare(sbody, CmpPred::Lt, sni, sn);
    sg.set_term(
        sbody,
        Terminator::BranchIf {
            cond: slt,
            then_bb: shdr,
            then_args: vec![sni],
            else_bb: sexit,
            else_args: vec![],
        },
    );
    sg.set_term(sexit, Terminator::Return(sni));
    let sorig = sg.clone();
    assert_eq!(licm(&mut sg), 0);
    let r_orig = eval_reference_checked(&sorig, &[Val::I64(3), Val::I64(0)], 100, || true);
    let r_opt = eval_reference_checked(&sg, &[Val::I64(3), Val::I64(0)], 100, || true);
    assert_eq!(r_orig.unwrap_err(), EvalExit::Safepoint);
    assert_eq!(r_opt.unwrap_err(), EvalExit::Safepoint);
}

#[test]
fn guard_constant_fold_and_dce() {
    let mut g = PrimGraph::new_i64(2);
    let (e, x, y) = (g.entry, g.param(g.entry, 0), g.param(g.entry, 1));
    let t = g.const_bool(e, true);
    g.guard(e, t, 3);
    let c = g.compare(e, CmpPred::Ne, x, y);
    g.guard(e, c, 4);
    let sum = g.binary(e, BinaryOp::Add, x, y);
    g.set_term(e, Terminator::Return(sum));
    let orig = g.clone();
    let dce_changed = dce(&mut g);
    let after_dce = g.op_names();
    assert!(
        !dce_changed && after_dce.iter().filter(|&&n| n == "Guard").count() == 2,
        "dce dropped dynamic guard: changed={dce_changed} orig={:?} after={after_dce:?}",
        orig.op_names()
    );
    optimize_graph(&mut g);
    let after_opt = g.op_names();
    assert_eq!(
        after_opt.iter().filter(|&&n| n == "Guard").count(),
        1,
        "expected const-true guard (3) folded and guard (4) kept: orig={:?} after={after_opt:?}",
        orig.op_names()
    );
    verify_and_compare(
        &orig,
        &g,
        &[
            vec![Val::I64(2), Val::I64(3)],
            vec![Val::I64(2), Val::I64(2)],
        ],
        32,
    );

    let mut gf = PrimGraph::new_i64(1);
    let fe = gf.entry;
    let fx = gf.param(fe, 0);
    let f = gf.const_bool(fe, false);
    gf.guard(fe, f, 11);
    gf.safepoint(fe);
    gf.set_term(fe, Terminator::Return(fx));
    let forig = gf.clone();
    optimize_graph(&mut gf);
    let fafter = gf.op_names();
    assert!(
        !fafter.contains(&"SafepointPoll"),
        "expected SafepointPoll after false guard (11) dropped: orig={:?} after={fafter:?}",
        forig.op_names()
    );
    assert_eq!(
        eval_reference(&gf, &[Val::I64(1)], 16).unwrap_err(),
        EvalExit::Deopt(11)
    );
    verify_and_compare(&forig, &gf, &[vec![Val::I64(1)]], 16);
}

#[test]
fn dce_keeps_may_deopt_drops_pure() {
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::F64]);
    let e = g.entry;
    let (x, fx) = (g.param(e, 0), g.param(e, 1));
    let z = g.const_i64(e, 0);
    let _dead_trap = g.binary(e, BinaryOp::FloorDiv, x, z); // unused x // 0 MUST survive!
    let _dead_pure_fadd = g.binary(e, BinaryOp::Add, fx, fx);
    let _dead_pure_cmp = g.compare(e, CmpPred::Lt, x, z);
    let _dead_pure_cast = g.cast(e, ValType::F64, x);
    let _dead_const = g.const_i64(e, 999);
    g.safepoint(e);
    g.set_term(e, Terminator::Return(x));

    let orig = g.clone();
    assert!(dce(&mut g));
    assert_eq!(verify_graph(&g), Ok(()));
    assert!(g.op_names().contains(&"Binary"));
    assert!(g.op_names().contains(&"SafepointPoll"));
    assert_eq!(
        eval_reference(&g, &[Val::I64(5), Val::F64(1.0)], 32).unwrap_err(),
        EvalExit::Deopt(1)
    );
    verify_and_compare(&orig, &g, &[vec![Val::I64(5), Val::F64(1.0)]], 32);
    // Unused pure ops removed
    assert!(inst_count(&g) < inst_count(&orig));
}

#[test]
fn trampoline_prunes_dead_cycles() {
    // Empty loop header forwarding param `p0` to `body`, plus dead param cycle `d1 <-> d2`
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let n = g.param(e, 0);
    let z = g.const_i64(e, 0);
    let one = g.const_i64(e, 1);
    let hdr = g.add_block();
    let body = g.add_block();
    let exit = g.add_block();
    let hp = g.add_block_param(hdr, ValType::I64);
    let hd = g.add_block_param(hdr, ValType::I64);
    let bp = g.add_block_param(body, ValType::I64);
    let bd = g.add_block_param(body, ValType::I64);
    g.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: vec![z, n],
        },
    );
    g.set_term(
        hdr,
        Terminator::Jump {
            target: body,
            args: vec![hp, hd],
        },
    );
    let next = g.binary(body, BinaryOp::Add, bp, one);
    let c = g.compare(body, CmpPred::Lt, next, n);
    g.set_term(
        body,
        Terminator::BranchIf {
            cond: c,
            then_bb: hdr,
            then_args: vec![next, bd],
            else_bb: exit,
            else_args: vec![],
        },
    );
    g.set_term(exit, Terminator::Return(next));

    let orig = g.clone();
    assert!(prune_cfg(&mut g));
    assert_eq!(verify_graph(&g), Ok(()));
    assert!(
        g.blocks.values().all(|b| b.params.len() <= 1),
        "dead cycle must be pruned"
    );
    verify_and_compare(
        &orig,
        &g,
        &[vec![Val::I64(0)], vec![Val::I64(5)], vec![Val::I64(12)]],
        200,
    );
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn randomized_multiblock_cfg_differential() {
    let mut rng = Rng(0x5eed_cafe_1234_5678);
    let test_vals = [
        (Val::I64(0), Val::F64(-0.0)),
        (Val::I64(3), Val::F64(0.0)),
        (Val::I64(-5), Val::F64(2.5)),
        (Val::I64(7), Val::F64(f64::NAN)),
    ];
    let n_cases = if cfg!(miri) { 8 } else { 200 };
    for case in 0..n_cases {
        let mut g = PrimGraph::new(vec![ValType::I64, ValType::F64]);
        let e = g.entry;
        let pi = g.param(e, 0);
        let pf = g.param(e, 1);
        let i_consts = [
            g.const_i64(e, 0),
            g.const_i64(e, 1),
            g.const_i64(e, -1),
            g.const_i64(e, 2),
        ];
        let f_consts = [
            g.const_f64(e, 0.0),
            g.const_f64(e, -0.0),
            g.const_f64(e, 1.0),
            g.const_f64(e, f64::NAN),
        ];
        let n_mid = 2 + rng.pick(3);
        let mids: Vec<_> = (0..n_mid).map(|_| g.add_block()).collect();
        let exit = g.add_block();
        let deopt = g.add_block();
        g.set_term(deopt, Terminator::Deopt { reason: 42 });
        let mid_pi: Vec<_> = mids
            .iter()
            .map(|&b| g.add_block_param(b, ValType::I64))
            .collect();
        let mid_pf: Vec<_> = mids
            .iter()
            .map(|&b| g.add_block_param(b, ValType::F64))
            .collect();
        let ex_i = g.add_block_param(exit, ValType::I64);
        let ex_f = g.add_block_param(exit, ValType::F64);
        g.set_term(exit, Terminator::ReturnTuple(Box::new([ex_i, ex_f])));
        g.set_term(
            e,
            Terminator::Jump {
                target: mids[0],
                args: vec![pi, pf],
            },
        );
        let ibins = [
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::FloorDiv,
            BinaryOp::BitAnd,
            BinaryOp::BitOr,
            BinaryOp::BitXor,
        ];
        let fbins = [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div];
        let preds = [
            CmpPred::Eq,
            CmpPred::Ne,
            CmpPred::Lt,
            CmpPred::Le,
            CmpPred::Gt,
            CmpPred::Ge,
        ];
        for (idx, &bb) in mids.iter().enumerate() {
            let mut ivs = vec![pi, mid_pi[idx], i_consts[rng.pick(4)]];
            let mut fvs = vec![pf, mid_pf[idx], f_consts[rng.pick(4)]];
            for _ in 0..3 {
                let (a, b) = (ivs[rng.pick(ivs.len())], ivs[rng.pick(ivs.len())]);
                ivs.push(g.binary(bb, ibins[rng.pick(ibins.len())], a, b));
                let (fa, fb) = (fvs[rng.pick(fvs.len())], fvs[rng.pick(fvs.len())]);
                fvs.push(g.binary(bb, fbins[rng.pick(fbins.len())], fa, fb));
            }
            if rng.pick(4) == 0 {
                g.safepoint(bb);
            }
            let out_i = ivs[rng.pick(ivs.len())];
            let out_f = fvs[rng.pick(fvs.len())];
            let next_target = if idx + 1 < mids.len() {
                mids[idx + 1]
            } else {
                exit
            };
            match rng.pick(4) {
                0 => g.set_term(
                    bb,
                    Terminator::Jump {
                        target: next_target,
                        args: vec![out_i, out_f],
                    },
                ),
                1 => {
                    let c = g.compare(bb, preds[rng.pick(preds.len())], ivs[0], ivs[1]);
                    g.set_term(
                        bb,
                        Terminator::BranchIf {
                            cond: c,
                            then_bb: next_target,
                            then_args: vec![out_i, out_f],
                            else_bb: deopt,
                            else_args: vec![],
                        },
                    );
                }
                2 if idx > 0 => {
                    let c = g.compare(bb, preds[rng.pick(preds.len())], fvs[0], fvs[1]);
                    let back = mids[rng.pick(idx + 1)];
                    g.set_term(
                        bb,
                        Terminator::BranchIf {
                            cond: c,
                            then_bb: back,
                            then_args: vec![out_i, out_f],
                            else_bb: next_target,
                            else_args: vec![ivs[0], fvs[0]],
                        },
                    );
                }
                _ => {
                    let c = g.compare(bb, preds[rng.pick(preds.len())], out_i, i_consts[0]);
                    g.set_term(
                        bb,
                        Terminator::BranchIf {
                            cond: c,
                            then_bb: next_target,
                            then_args: vec![out_i, out_f],
                            else_bb: exit,
                            else_args: vec![ivs[0], fvs[0]],
                        },
                    );
                }
            }
        }
        // Make sure dead blocks are pruned so orig is valid
        prune_cfg(&mut g);
        assert_eq!(verify_graph(&g), Ok(()), "case {case} orig invalid");
        let orig = g.clone();
        let inputs: Vec<_> = test_vals.iter().map(|&(a, b)| vec![a, b]).collect();
        for pass in 0..5 {
            let mut p = orig.clone();
            match pass {
                0 => {
                    const_fold(&mut p);
                    prune_cfg(&mut p);
                }
                1 => {
                    prune_cfg(&mut p);
                }
                2 => {
                    gvn(&mut p);
                }
                3 => {
                    licm(&mut p);
                }
                _ => {
                    dce(&mut p);
                }
            }
            verify_and_compare(&orig, &p, &inputs, 250);
        }
        let mut opt = orig.clone();
        let _ = optimize_graph(&mut opt);
        verify_and_compare(&orig, &opt, &inputs, 250);
    }
}
