// SPDX-License-Identifier: MIT
//! Adversarial, boundary, and scale stress tests for `v16_ir::{opt, cfg_opt, verify}`.

use std::collections::BTreeSet;

use v16_ir::{
    BinaryOp, CmpPred, EvalExit, EvalVal, PrimGraph, Terminator, Val, ValType, const_fold,
    eval_reference, gvn, licm, lower_domain_guards, optimize_graph, prune_cfg, verify_graph,
};

fn assert_eval_eq_ctx(ctx: &str, a: &PrimGraph, b: &PrimGraph, args: &[Val], limit: usize) {
    let is_nan = |v: Val| matches!(v, Val::F64(x) if x.is_nan());
    match (
        eval_reference(a, args, limit),
        eval_reference(b, args, limit),
    ) {
        (Ok(EvalVal::Single(x)), Ok(EvalVal::Single(y))) => {
            assert!(
                x.bit_eq(y) || (is_nan(x) && is_nan(y)),
                "mismatch [{ctx}] for {args:?}: orig={x:?} opt={y:?}"
            );
        }
        (Ok(EvalVal::Tuple(xs)), Ok(EvalVal::Tuple(ys))) => {
            assert_eq!(
                xs.len(),
                ys.len(),
                "tuple arity mismatch [{ctx}] for {args:?}"
            );
            for (i, (x, y)) in xs.iter().zip(ys.iter()).enumerate() {
                assert!(
                    x.bit_eq(*y) || (is_nan(*x) && is_nan(*y)),
                    "tuple[{i}] mismatch [{ctx}] for {args:?}: orig={x:?} opt={y:?}"
                );
            }
        }
        (Err(e1), Err(e2)) => assert_eq!(e1, e2, "exit mismatch [{ctx}] for {args:?}"),
        (l, r) => panic!("kind mismatch [{ctx}] for {args:?}: orig={l:?} opt={r:?}"),
    }
}

fn assert_eval_eq(a: &PrimGraph, b: &PrimGraph, args: &[Val], limit: usize) {
    assert_eval_eq_ctx("graph", a, b, args, limit);
}

#[test]
fn gvn_entry_only_unique_insts() {
    let mut g = PrimGraph::new_i64(2);
    let e = g.entry;
    let p0 = g.param(e, 0);
    let p0_dup = g.param(e, 0);
    let c1 = g.const_i64(e, 7);
    let c1_dup = g.const_i64(e, 7);
    let s1 = g.binary(e, BinaryOp::Add, p0, c1);
    let s2 = g.binary(e, BinaryOp::Add, p0_dup, c1_dup);
    g.set_term(e, Terminator::ReturnTuple(Box::new([s1, s2])));

    let orig = g.clone();
    assert!(gvn(&mut g));
    assert_eq!(verify_graph(&g), Ok(()));
    let mut seen = BTreeSet::new();
    for blk in g.blocks.values() {
        for &i in &blk.insts {
            assert!(seen.insert(i), "duplicate InstId {i:?}");
        }
    }
    assert_eval_eq(&orig, &g, &[Val::I64(3), Val::I64(9)], 32);
}

#[test]
fn licm_skips_irreducible_multientry_loop() {
    // entry -> br_if (x > 0), h1, h2; h1 <-> h2 with exit to ret
    let mut g = PrimGraph::new_i64(2);
    let e = g.entry;
    let (n, x) = (g.param(e, 0), g.param(e, 1));
    let z = g.const_i64(e, 0);
    let one = g.const_i64(e, 1);
    let h1 = g.add_block();
    let h2 = g.add_block();
    let d1 = g.add_block();
    let exit = g.add_block();
    let a1 = g.add_block_param(h1, ValType::I64);
    let a2 = g.add_block_param(h2, ValType::I64);
    let c0 = g.compare(e, CmpPred::Gt, x, z);
    g.set_term(
        e,
        Terminator::BranchIf {
            cond: c0,
            then_bb: h1,
            then_args: vec![z],
            else_bb: h2,
            else_args: vec![one],
        },
    );
    let gx = g.compare(h1, CmpPred::Ne, x, z);
    g.set_term(
        h1,
        Terminator::BranchIf {
            cond: gx,
            then_bb: h2,
            then_args: vec![a1],
            else_bb: d1,
            else_args: vec![],
        },
    );
    g.set_term(d1, Terminator::Deopt { reason: 11 });
    let cont = g.compare(h2, CmpPred::Lt, a2, n);
    let next = g.binary(h2, BinaryOp::Add, a2, one);
    g.set_term(
        h2,
        Terminator::BranchIf {
            cond: cont,
            then_bb: h1,
            then_args: vec![next],
            else_bb: exit,
            else_args: vec![],
        },
    );
    g.set_term(exit, Terminator::Return(a2));

    let orig = g.clone();
    assert_eq!(verify_graph(&orig), Ok(()));
    assert_eq!(licm(&mut g), 0);
    assert_eq!(verify_graph(&g), Ok(()));
    let mut opt = orig.clone();
    let _ = optimize_graph(&mut opt);
    assert_eq!(verify_graph(&opt), Ok(()));
    for args in [
        [Val::I64(3), Val::I64(1)],
        [Val::I64(3), Val::I64(0)],
        [Val::I64(0), Val::I64(0)],
    ] {
        assert_eval_eq(&orig, &g, &args, 100);
        assert_eval_eq(&orig, &opt, &args, 100);
    }
}

#[test]
fn trampoline_chain_10k_linear() {
    const N: usize = if cfg!(miri) { 64 } else { 10_000 };
    let mut g = PrimGraph::new_i64(1);
    let p0 = g.param(g.entry, 0);
    let mut blocks = Vec::with_capacity(N);
    let mut params = Vec::with_capacity(N);
    for _ in 0..N {
        let b = g.add_block();
        let p = g.add_block_param(b, ValType::I64);
        blocks.push(b);
        params.push(p);
    }
    let exit = g.add_block();
    let ex_p = g.add_block_param(exit, ValType::I64);
    g.set_term(
        g.entry,
        Terminator::Jump {
            target: blocks[0],
            args: vec![p0],
        },
    );
    for i in 0..N - 1 {
        g.set_term(
            blocks[i],
            Terminator::Jump {
                target: blocks[i + 1],
                args: vec![params[i]],
            },
        );
    }
    g.set_term(
        blocks[N - 1],
        Terminator::Jump {
            target: exit,
            args: vec![params[N - 1]],
        },
    );
    g.set_term(exit, Terminator::Return(ex_p));

    assert_eq!(verify_graph(&g), Ok(()));
    let mut p = g.clone();
    assert!(prune_cfg(&mut p));
    assert_eq!(verify_graph(&p), Ok(()));
    assert_eq!(p.blocks.len(), 1);
    assert_eval_eq(&g, &p, &[Val::I64(42)], N + 20);

    let mut opt = g.clone();
    let st = optimize_graph(&mut opt);
    assert_eq!(opt.blocks.len(), 1);
    assert!(st.nodes_after < st.nodes_before);
    assert_eval_eq(&g, &opt, &[Val::I64(42)], N + 20);
}

#[test]
fn nested_loop_multibackedge_licm() {
    // Self-loop with invariant guard + pure op
    let mut sg = PrimGraph::new_i64(2);
    let e = sg.entry;
    let (n, x) = (sg.param(e, 0), sg.param(e, 1));
    let z = sg.const_i64(e, 0);
    let one = sg.const_i64(e, 1);
    let h = sg.add_block();
    let exit = sg.add_block();
    let i = sg.add_block_param(h, ValType::I64);
    sg.set_term(
        e,
        Terminator::Jump {
            target: h,
            args: vec![z],
        },
    );
    let c = sg.compare(h, CmpPred::Ne, x, z);
    sg.guard(h, c, 3);
    let body = sg.add_block();
    sg.set_term(
        h,
        Terminator::Jump {
            target: body,
            args: vec![],
        },
    );
    let ni = sg.binary(body, BinaryOp::Add, i, one);
    let cont = sg.compare(body, CmpPred::Lt, ni, n);
    let b2 = sg.add_block();
    sg.set_term(
        body,
        Terminator::BranchIf {
            cond: cont,
            then_bb: h,
            then_args: vec![ni],
            else_bb: b2,
            else_args: vec![],
        },
    );
    let retry = sg.compare(b2, CmpPred::Lt, ni, x);
    sg.set_term(
        b2,
        Terminator::BranchIf {
            cond: retry,
            then_bb: h,
            then_args: vec![ni],
            else_bb: exit,
            else_args: vec![],
        },
    );
    sg.set_term(exit, Terminator::Return(ni));

    let sorig = sg.clone();
    assert_eq!(licm(&mut sg), 1);
    assert_eq!(verify_graph(&sg), Ok(()));
    for args in [[Val::I64(4), Val::I64(2)], [Val::I64(4), Val::I64(0)]] {
        assert_eval_eq(&sorig, &sg, &args, 100);
    }

    // Outer loop containing inner loop whose header has invariant MayDeopt guard
    let mut ng = PrimGraph::new(vec![ValType::I64, ValType::I64, ValType::F64]);
    let ne = ng.entry;
    let (on, in_n, f) = (ng.param(ne, 0), ng.param(ne, 1), ng.param(ne, 2));
    let nz = ng.const_i64(ne, 0);
    let no = ng.const_i64(ne, 1);
    let oh = ng.add_block();
    let ih = ng.add_block();
    let ibody = ng.add_block();
    let olatch = ng.add_block();
    let oexit = ng.add_block();
    let oi = ng.add_block_param(oh, ValType::I64);
    let ii = ng.add_block_param(ih, ValType::I64);
    ng.set_term(
        ne,
        Terminator::Jump {
            target: oh,
            args: vec![nz],
        },
    );
    let oc = ng.compare(oh, CmpPred::Lt, oi, on);
    ng.set_term(
        oh,
        Terminator::BranchIf {
            cond: oc,
            then_bb: ih,
            then_args: vec![nz],
            else_bb: oexit,
            else_args: vec![],
        },
    );
    let fz = ng.const_f64(ih, 0.0);
    let fg = ng.compare(ih, CmpPred::Ne, f, fz);
    ng.guard(ih, fg, 5);
    ng.set_term(
        ih,
        Terminator::Jump {
            target: ibody,
            args: vec![],
        },
    );
    let nii = ng.binary(ibody, BinaryOp::Add, ii, no);
    let ic = ng.compare(ibody, CmpPred::Lt, nii, in_n);
    ng.set_term(
        ibody,
        Terminator::BranchIf {
            cond: ic,
            then_bb: ih,
            then_args: vec![nii],
            else_bb: olatch,
            else_args: vec![],
        },
    );
    let noi = ng.binary(olatch, BinaryOp::Add, oi, no);
    ng.set_term(
        olatch,
        Terminator::Jump {
            target: oh,
            args: vec![noi],
        },
    );
    ng.set_term(oexit, Terminator::Return(oi));

    let norig = ng.clone();
    let mut nopt = norig.clone();
    let st = optimize_graph(&mut nopt);
    assert_eq!(st.guards_hoisted_licm, 1);
    assert_eq!(verify_graph(&nopt), Ok(()));
    for args in [
        [Val::I64(2), Val::I64(3), Val::F64(1.0)],
        [Val::I64(2), Val::I64(3), Val::F64(0.0)],
        [Val::I64(0), Val::I64(3), Val::F64(0.0)],
    ] {
        assert_eval_eq(&norig, &nopt, &args, 500);
    }
}

#[test]
fn same_target_branch_and_bounds() {
    // Equal edge args fold to Jump; unequal edge args must NOT fold.
    let mut eq_g = PrimGraph::new_i64(2);
    let a = eq_g.param(eq_g.entry, 0);
    let z = eq_g.const_i64(eq_g.entry, 0);
    let c = eq_g.compare(eq_g.entry, CmpPred::Lt, a, z);
    let dst = eq_g.add_block();
    let dp = eq_g.add_block_param(dst, ValType::I64);
    eq_g.set_term(
        eq_g.entry,
        Terminator::BranchIf {
            cond: c,
            then_bb: dst,
            then_args: vec![a],
            else_bb: dst,
            else_args: vec![a],
        },
    );
    eq_g.set_term(dst, Terminator::Return(dp));
    assert!(const_fold(&mut eq_g));
    assert!(matches!(
        eq_g.blocks[eq_g.entry].term,
        Terminator::Jump { .. }
    ));

    let mut ne_g = PrimGraph::new_i64(2);
    let (a2, b2) = (ne_g.param(ne_g.entry, 0), ne_g.param(ne_g.entry, 1));
    let z2 = ne_g.const_i64(ne_g.entry, 0);
    let c2 = ne_g.compare(ne_g.entry, CmpPred::Lt, a2, z2);
    let dst2 = ne_g.add_block();
    let dp2 = ne_g.add_block_param(dst2, ValType::I64);
    ne_g.set_term(
        ne_g.entry,
        Terminator::BranchIf {
            cond: c2,
            then_bb: dst2,
            then_args: vec![a2],
            else_bb: dst2,
            else_args: vec![b2],
        },
    );
    ne_g.set_term(dst2, Terminator::Return(dp2));
    assert!(!const_fold(&mut ne_g));

    // Shr <0 must not fold; Shr >=64 matches eval_binary; float FloorDiv/Mod & cast boundaries.
    let mut bad_shr = PrimGraph::new(vec![]);
    let (v1, vm1) = (
        bad_shr.const_i64(bad_shr.entry, 8),
        bad_shr.const_i64(bad_shr.entry, -1),
    );
    let r = bad_shr.binary(bad_shr.entry, BinaryOp::Shr, v1, vm1);
    bad_shr.set_term(bad_shr.entry, Terminator::Return(r));
    assert!(!const_fold(&mut bad_shr));
    assert_eq!(
        eval_reference(&bad_shr, &[], 16).unwrap_err(),
        EvalExit::Deopt(1)
    );

    let mut big_shr = PrimGraph::new(vec![]);
    let (v, s) = (
        big_shr.const_i64(big_shr.entry, -5),
        big_shr.const_i64(big_shr.entry, 64),
    );
    let rs = big_shr.binary(big_shr.entry, BinaryOp::Shr, v, s);
    big_shr.set_term(big_shr.entry, Terminator::Return(rs));
    let borig = big_shr.clone();
    assert!(const_fold(&mut big_shr));
    assert_eval_eq(&borig, &big_shr, &[], 16);

    for (a, b, op) in [
        (-0.0, 2.0, BinaryOp::FloorDiv),
        (1.0, -0.0, BinaryOp::FloorDiv),
        (1.0, 0.0, BinaryOp::Mod),
        (f64::NAN, 1.0, BinaryOp::Mod),
        (f64::INFINITY, -2.0, BinaryOp::FloorDiv),
    ] {
        let mut fg = PrimGraph::new(vec![]);
        let (x, y) = (fg.const_f64(fg.entry, a), fg.const_f64(fg.entry, b));
        let out = fg.binary(fg.entry, op, x, y);
        fg.set_term(fg.entry, Terminator::Return(out));
        let orig = fg.clone();
        let _ = const_fold(&mut fg);
        assert_eval_eq(&orig, &fg, &[], 16);
    }

    for f in [
        -9_223_372_036_854_775_808.0,
        9_223_372_036_854_775_808.0,
        9_223_372_036_854_774_784.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let mut cg = PrimGraph::new(vec![]);
        let x = cg.const_f64(cg.entry, f);
        let y = cg.cast(cg.entry, ValType::I64, x);
        cg.set_term(cg.entry, Terminator::Return(y));
        let orig = cg.clone();
        let _ = const_fold(&mut cg);
        assert_eval_eq(&orig, &cg, &[], 16);
    }
}

#[test]
fn licm_zero_trip_may_deopt_body_vs_header() {
    // 1. Invariant `x // 0` inside `body` AFTER `if i < n: body else: exit` MUST NOT hoist.
    let mut g = PrimGraph::new_i64(2);
    let (e, n, x) = (g.entry, g.param(g.entry, 0), g.param(g.entry, 1));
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
    let cond = g.compare(hdr, CmpPred::Lt, i, n);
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
    let _trap = g.binary(body, BinaryOp::FloorDiv, x, z);
    let ni = g.binary(body, BinaryOp::Add, i, one);
    g.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: vec![ni],
        },
    );
    g.set_term(exit, Terminator::Return(i));

    let orig = g.clone();
    assert_eq!(licm(&mut g), 0);
    let mut opt = orig.clone();
    let st = optimize_graph(&mut opt);
    assert_eq!(st.guards_hoisted_licm, 0);
    assert_eval_eq(&orig, &opt, &[Val::I64(0), Val::I64(5)], 64);
    assert_eq!(
        eval_reference(&opt, &[Val::I64(0), Val::I64(5)], 64)
            .unwrap()
            .unwrap_single()
            .to_bits(),
        0
    );
    assert_eq!(
        eval_reference(&opt, &[Val::I64(2), Val::I64(5)], 64).unwrap_err(),
        EvalExit::Deopt(1)
    );

    // 2. Invariant `x // y` inside `header` BEFORE `if i < n`: `y != 0` hoists out of loop;
    // `y == 0` preserves exact Deopt(1) parity on both n == 0 and n == 2.
    let mut hg = PrimGraph::new_i64(3);
    let (he, hn, hx, hy) = (
        hg.entry,
        hg.param(hg.entry, 0),
        hg.param(hg.entry, 1),
        hg.param(hg.entry, 2),
    );
    let hz = hg.const_i64(he, 0);
    let hone = hg.const_i64(he, 1);
    let hhdr = hg.add_block();
    let hbody = hg.add_block();
    let hexit = hg.add_block();
    let hi = hg.add_block_param(hhdr, ValType::I64);
    hg.set_term(
        he,
        Terminator::Jump {
            target: hhdr,
            args: vec![hz],
        },
    );
    let _htrap = hg.binary(hhdr, BinaryOp::FloorDiv, hx, hy);
    let hcond = hg.compare(hhdr, CmpPred::Lt, hi, hn);
    hg.set_term(
        hhdr,
        Terminator::BranchIf {
            cond: hcond,
            then_bb: hbody,
            then_args: vec![],
            else_bb: hexit,
            else_args: vec![],
        },
    );
    let hni = hg.binary(hbody, BinaryOp::Add, hi, hone);
    hg.set_term(
        hbody,
        Terminator::Jump {
            target: hhdr,
            args: vec![hni],
        },
    );
    hg.set_term(hexit, Terminator::Return(hi));

    let horig = hg.clone();
    let mut hopt = horig.clone();
    let hst = optimize_graph(&mut hopt);
    let div_blocks: Vec<_> = hopt
        .blocks
        .iter()
        .filter(|(_, blk)| {
            blk.insts.iter().any(|&id| {
                matches!(
                    hopt.insts[id].op,
                    v16_ir::PrimOp::Binary {
                        op: BinaryOp::FloorDiv,
                        ..
                    }
                )
            })
        })
        .map(|(b, _)| b)
        .collect();
    assert_eq!(
        div_blocks.len(),
        1,
        "expected 1 FloorDiv, got {div_blocks:?}"
    );
    let div_bb = div_blocks[0];
    let backedge_src = hopt
        .blocks
        .iter()
        .find(|(_, blk)| {
            matches!(&blk.term, Terminator::BranchIf { else_bb, .. } if *else_bb == hexit)
        })
        .map(|(b, _)| b);
    assert_ne!(
        Some(div_bb),
        backedge_src,
        "header FloorDiv stayed in loop header {backedge_src:?}; div_bb={div_bb:?} stats={hst:?}"
    );
    assert!(
        hst.guards_hoisted_licm >= 2,
        "expected guard and div hoisted, got {hst:?}"
    );
    assert_eq!(verify_graph(&hopt), Ok(()));
    for n_val in [0, 2] {
        assert_eval_eq(
            &horig,
            &hopt,
            &[Val::I64(n_val), Val::I64(5), Val::I64(0)],
            64,
        );
        assert_eq!(
            eval_reference(&hopt, &[Val::I64(n_val), Val::I64(5), Val::I64(0)], 64).unwrap_err(),
            EvalExit::Deopt(1)
        );
        assert_eval_eq(
            &horig,
            &hopt,
            &[Val::I64(n_val), Val::I64(5), Val::I64(2)],
            64,
        );
    }
    // Also verify safepoint before header division blocks hoisting.
    let mut sg = PrimGraph::new_i64(3);
    let (se, sn, sx, sy) = (
        sg.entry,
        sg.param(sg.entry, 0),
        sg.param(sg.entry, 1),
        sg.param(sg.entry, 2),
    );
    let sz = sg.const_i64(se, 0);
    let sone = sg.const_i64(se, 1);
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
    let _strap = sg.binary(shdr, BinaryOp::FloorDiv, sx, sy);
    let scond = sg.compare(shdr, CmpPred::Lt, si, sn);
    sg.set_term(
        shdr,
        Terminator::BranchIf {
            cond: scond,
            then_bb: sbody,
            then_args: vec![],
            else_bb: sexit,
            else_args: vec![],
        },
    );
    let sni = sg.binary(sbody, BinaryOp::Add, si, sone);
    sg.set_term(
        sbody,
        Terminator::Jump {
            target: shdr,
            args: vec![sni],
        },
    );
    sg.set_term(sexit, Terminator::Return(si));
    let sst = optimize_graph(&mut sg);
    assert_eq!(
        sst.guards_hoisted_licm, 0,
        "safepoint must block div hoist: {sst:?}"
    );
}

#[test]
fn trampoline_cycles_terminate() {
    // 3-block forwarding cycle with swapped params + dual entries, plus lead-in chain.
    let mut g = PrimGraph::new_i64(2);
    let (e, a, b) = (g.entry, g.param(g.entry, 0), g.param(g.entry, 1));
    let z = g.const_i64(e, 0);
    let t0 = g.add_block();
    let t1 = g.add_block();
    let t2 = g.add_block();
    let t3 = g.add_block();
    let (p0a, p0b) = (
        g.add_block_param(t0, ValType::I64),
        g.add_block_param(t0, ValType::I64),
    );
    let (p1a, p1b) = (
        g.add_block_param(t1, ValType::I64),
        g.add_block_param(t1, ValType::I64),
    );
    let (p2a, p2b) = (
        g.add_block_param(t2, ValType::I64),
        g.add_block_param(t2, ValType::I64),
    );
    let (p3a, p3b) = (
        g.add_block_param(t3, ValType::I64),
        g.add_block_param(t3, ValType::I64),
    );
    let c = g.compare(e, CmpPred::Lt, a, z);
    g.set_term(
        e,
        Terminator::BranchIf {
            cond: c,
            then_bb: t0,
            then_args: vec![a, b],
            else_bb: t2,
            else_args: vec![b, a],
        },
    );
    g.set_term(
        t0,
        Terminator::Jump {
            target: t1,
            args: vec![p0a, p0b],
        },
    );
    g.set_term(
        t1,
        Terminator::Jump {
            target: t2,
            args: vec![p1b, p1a],
        },
    );
    g.set_term(
        t2,
        Terminator::Jump {
            target: t3,
            args: vec![p2b, p2a],
        },
    );
    g.set_term(
        t3,
        Terminator::Jump {
            target: t1,
            args: vec![p3a, p3b],
        },
    );

    let orig = g.clone();
    assert_eq!(verify_graph(&orig), Ok(()));
    assert!(prune_cfg(&mut g));
    assert_eq!(verify_graph(&g), Ok(()));
    let mut opt = orig.clone();
    let _ = optimize_graph(&mut opt);
    assert_eq!(verify_graph(&opt), Ok(()));
    for args in [[Val::I64(-1), Val::I64(2)], [Val::I64(1), Val::I64(2)]] {
        assert_eval_eq(&orig, &g, &args, 64);
        assert_eval_eq(&orig, &opt, &args, 64);
        assert_eq!(
            eval_reference(&opt, &args, 64).unwrap_err(),
            EvalExit::StepLimit
        );
    }

    // 2-block forwarding cycle entered via a lead-in trampoline.
    let mut g2 = PrimGraph::new_i64(1);
    let (e2, x) = (g2.entry, g2.param(g2.entry, 0));
    let lead = g2.add_block();
    let c1 = g2.add_block();
    let c2 = g2.add_block();
    let pl = g2.add_block_param(lead, ValType::I64);
    let pc1 = g2.add_block_param(c1, ValType::I64);
    let pc2 = g2.add_block_param(c2, ValType::I64);
    g2.set_term(
        e2,
        Terminator::Jump {
            target: lead,
            args: vec![x],
        },
    );
    g2.set_term(
        lead,
        Terminator::Jump {
            target: c1,
            args: vec![pl],
        },
    );
    g2.set_term(
        c1,
        Terminator::Jump {
            target: c2,
            args: vec![pc1],
        },
    );
    g2.set_term(
        c2,
        Terminator::Jump {
            target: c1,
            args: vec![pc2],
        },
    );
    let orig2 = g2.clone();
    assert!(prune_cfg(&mut g2));
    assert_eq!(verify_graph(&g2), Ok(()));
    assert_eval_eq(&orig2, &g2, &[Val::I64(7)], 32);
}

#[test]
fn lower_guards_safe_const_div_linear() {
    for op in [BinaryOp::FloorDiv, BinaryOp::Mod] {
        for n in [2usize, 64] {
            let mut g = PrimGraph::new_i64(1);
            let e = g.entry;
            let x = g.param(e, 0);
            let mut acc = x;
            for _ in 0..n {
                // Distinct literal loads mirror the lifter's per-LOAD_CONST ValueId.
                let k = g.const_i64(e, 7);
                let q = g.binary(e, op, x, k);
                acc = g.binary(e, BinaryOp::Add, acc, q);
            }
            g.set_term(e, Terminator::Return(acc));
            let orig = g.clone();
            let before = g.blocks.len();
            lower_domain_guards(&mut g);
            let after = g.blocks.len();
            assert_eq!(
                after, before,
                "unexpected overflow guard blocks for op={op:?} n={n}: before={before} after={after}"
            );
            let label = format!("op={op:?} n={n}");
            assert_eq!(verify_graph(&g), Ok(()), "verify_graph failed for {label}");
            assert_eval_eq_ctx(&label, &orig, &g, &[Val::I64(100)], 512);
        }

        let mut dyn_g = PrimGraph::new_i64(2);
        let e = dyn_g.entry;
        let (x, y) = (dyn_g.param(e, 0), dyn_g.param(e, 1));
        let q = dyn_g.binary(e, op, x, y);
        dyn_g.set_term(e, Terminator::Return(q));
        let orig = dyn_g.clone();
        let before = dyn_g.blocks.len();
        lower_domain_guards(&mut dyn_g);
        let after = dyn_g.blocks.len();
        let dyn_label = format!("dynamic op={op:?}");
        assert!(
            after > before,
            "{dyn_label} must emit overflow guard blocks: before={before} after={after}"
        );
        assert_eq!(
            verify_graph(&dyn_g),
            Ok(()),
            "verify_graph failed for {dyn_label}"
        );
        for bad in [
            [Val::I64(7), Val::I64(0)],
            [Val::I64(i64::MIN), Val::I64(-1)],
        ] {
            let got = eval_reference(&dyn_g, &bad, 64);
            assert!(
                matches!(got, Err(EvalExit::Deopt(_))),
                "{dyn_label} args={bad:?} got={got:?}, expected Deopt"
            );
        }
        assert_eval_eq_ctx(&dyn_label, &orig, &dyn_g, &[Val::I64(7), Val::I64(3)], 64);
    }
}
