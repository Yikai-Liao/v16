// SPDX-License-Identifier: MIT
//! Exhaustive verification suite for Slice 1A (`v16-ir` + dual-ISA `v16-codegen`).

use std::sync::atomic::{AtomicUsize, Ordering};

use proptest::prelude::*;
use v16_codegen::{
    JitRuntime, LibmTable, STATUS_DEOPT, STATUS_OK, STATUS_SAFEPOINT, TargetArch, compile_graph,
};
use v16_codepool::CodePool;
use v16_ir::{
    CmpPred, EvalExit, Libm1, Libm2, PrimGraph, PrimOp, Terminator, Val, ValType, eval_reference,
    verify_graph,
};

#[cfg(target_arch = "x86_64")]
fn run_x86(g: &PrimGraph, args: &[Val], rt: &JitRuntime) -> (i32, u64) {
    let x86_art = compile_graph(g, TargetArch::X86_64).expect("x86_64 compile");
    let _a64_art = compile_graph(g, TargetArch::AArch64).expect("aarch64 compile");
    let pool = CodePool::new();
    let unit = pool.allocate(x86_art.code(), x86_art.prologue_cfi().cloned(), None).expect("seal");
    let raw_args: Vec<u64> = args.iter().map(|v| v.to_bits()).collect();
    let mut out_bits = 0xDEAD_BEEF_CAFE_BABEu64;
    // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
    let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
        unsafe { std::mem::transmute(unit.rx_ptr()) };
    let st = f(raw_args.as_ptr(), rt, &mut out_bits);
    (st, out_bits)
}

#[cfg(target_arch = "x86_64")]
fn assert_matches_ref(g: &PrimGraph, args: &[Val], step_limit: usize) {
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime { eval_breaker_ptr: &eb, clean_eval_breaker: 0, libm_table: &tbl };
    let (st, bits) = run_x86(g, args, &rt);
    match eval_reference(g, args, step_limit) {
        Ok(exp) => {
            assert_eq!(st, STATUS_OK, "expected OK for args={args:?}, got status={st}");
            let got = Val::from_bits(exp.ty(), bits);
            match (exp, got) {
                (Val::F64(e), Val::F64(a)) if e.is_nan() && a.is_nan() => {}
                _ => assert!(got.bit_eq(exp), "bit mismatch: got={got:?} ({bits:#x}) exp={exp:?} ({:#x}) args={args:?}", exp.to_bits()),
            }
        }
        Err(EvalExit::Deopt(_)) => assert_eq!(st, STATUS_DEOPT, "expected DEOPT for args={args:?}, got status={st} out={bits:#x}"),
        Err(other) => panic!("unexpected eval_reference exit: {other:?}"),
    }
}

#[test]
fn decoded_cmp_pred_mnemonics_match_both_isas() {
    let i_cases = [
        (CmpPred::Eq, "sete", "b.eq"),
        (CmpPred::Ne, "setne", "b.ne"),
        (CmpPred::Lt, "setl", "b.lt"),
        (CmpPred::Le, "setle", "b.le"),
        (CmpPred::Gt, "setg", "b.gt"),
        (CmpPred::Ge, "setge", "b.ge"),
    ];
    for (pred, x86_mnem, a64_mnem) in i_cases {
        let mut g = PrimGraph::new_i64(2);
        let e = g.entry;
        let a = g.push(e, PrimOp::Param { index: 0 });
        let b = g.push(e, PrimOp::Param { index: 1 });
        let c = g.push(e, PrimOp::CmpI64 { pred, lhs: a, rhs: b });
        g.set_term(e, Terminator::Return(c));
        let xa = compile_graph(&g, TargetArch::X86_64).expect("x86_64 cmp");
        assert!(xa.disasm().iter().any(|l| l.starts_with(x86_mnem)), "missing {x86_mnem} in {:?}", xa.disasm());
        let aa = compile_graph(&g, TargetArch::AArch64).expect("aarch64 cmp");
        assert!(aa.disasm().iter().any(|l| l.starts_with(a64_mnem)), "missing {a64_mnem} in {:?}", aa.disasm());
    }
}

#[test]
fn verify_graph_rejects_invalid_cfgs() {
    // Entry has pred.
    let mut g = PrimGraph::new_i64(0);
    let e = g.entry;
    g.set_term(e, Terminator::Jump { target: e, args: vec![] });
    assert!(verify_graph(&g).is_err());

    // Type mismatch on branch cond.
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let p = g.push(e, PrimOp::Param { index: 0 });
    let t = g.add_block();
    let f = g.add_block();
    g.set_term(t, Terminator::Return(p));
    g.set_term(f, Terminator::Return(p));
    g.set_term(e, Terminator::BranchIf { cond: p, then_bb: t, then_args: vec![], else_bb: f, else_args: vec![] });
    assert!(verify_graph(&g).is_err());

    // Arity mismatch.
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let b = g.add_block();
    let _ = g.add_block_param(b, ValType::I64);
    g.set_term(e, Terminator::Jump { target: b, args: vec![] });
    g.set_term(b, Terminator::Deopt { reason: 0 });
    assert!(verify_graph(&g).is_err());

    // Non-dominated use across sibling branches.
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::I64]);
    let e = g.entry;
    let a = g.push(e, PrimOp::Param { index: 0 });
    let b = g.push(e, PrimOp::Param { index: 1 });
    let c = g.push(e, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: a, rhs: b });
    let t = g.add_block();
    let f = g.add_block();
    let x = g.push(t, PrimOp::AddI64Ovf { lhs: a, rhs: b });
    g.set_term(t, Terminator::Return(x));
    g.set_term(f, Terminator::Return(x));
    g.set_term(e, Terminator::BranchIf { cond: c, then_bb: t, then_args: vec![], else_bb: f, else_args: vec![] });
    assert!(verify_graph(&g).is_err());

    // Unreachable block.
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let p = g.push(e, PrimOp::Param { index: 0 });
    let dead = g.add_block();
    g.set_term(dead, Terminator::Deopt { reason: 0 });
    g.set_term(e, Terminator::Return(p));
    assert!(verify_graph(&g).is_err());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn exhaustive_int_ops_edge_cases_differential_dual_isa() {
    let vals = [i64::MIN, i64::MIN + 1, -100, -7, -6, -3, -2, -1, 0, 1, 2, 3, 6, 7, 100, i64::MAX - 1, i64::MAX];
    let make_bin = |op: fn(v16_ir::ValueId, v16_ir::ValueId) -> PrimOp| {
        let mut g = PrimGraph::new_i64(2);
        let e = g.entry;
        let a = g.push(e, PrimOp::Param { index: 0 });
        let b = g.push(e, PrimOp::Param { index: 1 });
        let r = g.push(e, op(a, b));
        g.set_term(e, Terminator::Return(r));
        g
    };
    let make_un = |op: fn(v16_ir::ValueId) -> PrimOp| {
        let mut g = PrimGraph::new_i64(1);
        let e = g.entry;
        let a = g.push(e, PrimOp::Param { index: 0 });
        let r = g.push(e, op(a));
        g.set_term(e, Terminator::Return(r));
        g
    };
    let div_g = make_bin(|lhs, rhs| PrimOp::FloorDivI64 { lhs, rhs });
    let mod_g = make_bin(|lhs, rhs| PrimOp::ModI64 { lhs, rhs });
    let shl_g = make_bin(|lhs, rhs| PrimOp::ShlI64Ovf { lhs, rhs });
    let shr_g = make_bin(|lhs, rhs| PrimOp::ShrI64 { lhs, rhs });
    let band_g = make_bin(|lhs, rhs| PrimOp::BitAndI64 { lhs, rhs });
    let bor_g = make_bin(|lhs, rhs| PrimOp::BitOrI64 { lhs, rhs });
    let bxor_g = make_bin(|lhs, rhs| PrimOp::BitXorI64 { lhs, rhs });
    let neg_g = make_un(|val| PrimOp::NegI64Ovf { val });
    let abs_g = make_un(|val| PrimOp::AbsI64Ovf { val });
    let not_g = make_un(|val| PrimOp::BitNotI64 { val });

    // Compile once per graph for speed and still verify every single edge pair live!
    let pool = CodePool::new();
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime { eval_breaker_ptr: &eb, clean_eval_breaker: 0, libm_table: &tbl };
    let check_all_2 = |g: &PrimGraph, rhs_vals: &[i64]| {
        let xa = compile_graph(g, TargetArch::X86_64).expect("x86");
        let _aa = compile_graph(g, TargetArch::AArch64).expect("a64");
        let unit = pool.allocate(xa.code(), xa.prologue_cfi().cloned(), None).expect("seal");
        // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
        let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
            unsafe { std::mem::transmute(unit.rx_ptr()) };
        for &a in &vals {
            for &b in rhs_vals {
                let raw = [a as u64, b as u64];
                let mut out = 0u64;
                let st = f(raw.as_ptr(), &rt, &mut out);
                match eval_reference(g, &[Val::I64(a), Val::I64(b)], 100) {
                    Ok(exp) => { assert_eq!(st, STATUS_OK, "({a}, {b})"); assert_eq!(out, exp.to_bits(), "({a}, {b})"); }
                    Err(EvalExit::Deopt(_)) => assert_eq!(st, STATUS_DEOPT, "({a}, {b})"),
                    Err(e) => panic!("{e:?}"),
                }
            }
        }
    };
    check_all_2(&div_g, &vals);
    check_all_2(&mod_g, &vals);
    check_all_2(&band_g, &[-1, 0, 7, i64::MIN, i64::MAX]);
    check_all_2(&bor_g, &[-1, 0, 7, i64::MIN, i64::MAX]);
    check_all_2(&bxor_g, &[-1, 0, 7, i64::MIN, i64::MAX]);
    check_all_2(&shl_g, &[-1, 0, 1, 2, 62, 63, 64, 100]);
    check_all_2(&shr_g, &[-1, 0, 1, 2, 62, 63, 64, 1000]);
    for &g in &[&neg_g, &abs_g, &not_g] {
        for &a in &vals { assert_matches_ref(g, &[Val::I64(a)], 100); }
    }
    // Verify exact Python identity a == (a // b) * b + (a % b) for non-deopting pairs.
    for &a in &vals {
        for &b in &vals {
            if let (Ok(Val::I64(q)), Ok(Val::I64(r))) = (
                eval_reference(&div_g, &[Val::I64(a), Val::I64(b)], 100),
                eval_reference(&mod_g, &[Val::I64(a), Val::I64(b)], 100),
            ) {
                assert_eq!(i128::from(q) * i128::from(b) + i128::from(r), i128::from(a));
                assert!(r == 0 || (r > 0) == (b > 0));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn exhaustive_f64_libm_and_conv_edge_cases() {
    let fs = [
        -0.0_f64, 0.0, -1.0, 1.0, -3.5, 3.5, 7.5, -7.5, 2.0, -2.0,
        f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        -9_223_372_036_854_775_808.0, // -2^63 == i64::MIN
        -9_223_372_036_854_777_856.0, // -2^63 - 2048
        9_223_372_036_854_775_808.0,  // +2^63 (OOB for i64!)
    ];
    let pool = CodePool::new();
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime { eval_breaker_ptr: &eb, clean_eval_breaker: 0, libm_table: &tbl };
    let chk = |g: &PrimGraph, cases: &[Vec<Val>]| {
        let xa = compile_graph(g, TargetArch::X86_64).expect("x86");
        let _aa = compile_graph(g, TargetArch::AArch64).expect("a64");
        let unit = pool.allocate(xa.code(), xa.prologue_cfi().cloned(), None).expect("seal");
        // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
        let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
            unsafe { std::mem::transmute(unit.rx_ptr()) };
        for xs in cases {
            let raw: Vec<u64> = xs.iter().map(|v| v.to_bits()).collect();
            let mut out = 0u64;
            let st = f(raw.as_ptr(), &rt, &mut out);
            match eval_reference(g, xs, 100) {
                Ok(exp) => {
                    assert_eq!(st, STATUS_OK, "args={xs:?}");
                    let got = Val::from_bits(exp.ty(), out);
                    match (exp, got) {
                        (Val::F64(e), Val::F64(a)) if e.is_nan() && a.is_nan() => {}
                        _ => assert!(got.bit_eq(exp), "got={got:?}({out:#x}) exp={exp:?}({:#x}) args={xs:?}", exp.to_bits()),
                    }
                }
                Err(EvalExit::Deopt(_)) => assert_eq!(st, STATUS_DEOPT, "expected deopt args={xs:?}"),
                Err(e) => panic!("{e:?}"),
            }
        }
    };
    let pairs: Vec<Vec<Val>> = fs[..13].iter().flat_map(|&a| fs[..13].iter().map(move |&b| vec![Val::F64(a), Val::F64(b)])).collect();
    let singles: Vec<Vec<Val>> = fs.iter().map(|&a| vec![Val::F64(a)]).collect();
    let mk_f2 = |mk: fn(v16_ir::ValueId, v16_ir::ValueId) -> PrimOp| {
        let mut g = PrimGraph::new(vec![ValType::F64, ValType::F64]);
        let e = g.entry;
        let a = g.push(e, PrimOp::Param { index: 0 });
        let b = g.push(e, PrimOp::Param { index: 1 });
        let r = g.push(e, mk(a, b));
        g.set_term(e, Terminator::Return(r));
        g
    };
    let mk_f1 = |mk: &dyn Fn(v16_ir::ValueId) -> PrimOp| {
        let mut g = PrimGraph::new(vec![ValType::F64]);
        let e = g.entry;
        let a = g.push(e, PrimOp::Param { index: 0 });
        let r = g.push(e, mk(a));
        g.set_term(e, Terminator::Return(r));
        g
    };
    chk(&mk_f2(|lhs, rhs| PrimOp::AddF64 { lhs, rhs }), &pairs);
    chk(&mk_f2(|lhs, rhs| PrimOp::SubF64 { lhs, rhs }), &pairs);
    chk(&mk_f2(|lhs, rhs| PrimOp::MulF64 { lhs, rhs }), &pairs);
    chk(&mk_f2(|lhs, rhs| PrimOp::DivF64 { lhs, rhs }), &pairs);
    chk(&mk_f2(|lhs, rhs| PrimOp::FloorDivF64 { lhs, rhs }), &pairs);
    chk(&mk_f2(|lhs, rhs| PrimOp::ModF64 { lhs, rhs }), &pairs);
    chk(&mk_f2(|lhs, rhs| PrimOp::LibmBinary { func: Libm2::Hypot, lhs, rhs }), &pairs);
    for pred in [CmpPred::Eq, CmpPred::Ne, CmpPred::Lt, CmpPred::Le, CmpPred::Gt, CmpPred::Ge] {
        let mut g = PrimGraph::new(vec![ValType::F64, ValType::F64]);
        let e = g.entry;
        let a = g.push(e, PrimOp::Param { index: 0 });
        let b = g.push(e, PrimOp::Param { index: 1 });
        let r = g.push(e, PrimOp::CmpF64 { pred, lhs: a, rhs: b });
        g.set_term(e, Terminator::Return(r));
        chk(&g, &pairs);
    }
    chk(&mk_f1(&|val| PrimOp::NegF64 { val }), &singles);
    chk(&mk_f1(&|val| PrimOp::AbsF64 { val }), &singles);
    chk(&mk_f1(&|val| PrimOp::F64ToInt { val }), &singles);
    for func in [Libm1::Sqrt, Libm1::Sin, Libm1::Cos, Libm1::Fabs, Libm1::Floor, Libm1::Ceil] {
        chk(&mk_f1(&|val| PrimOp::LibmUnary { func, val }), &singles);
    }
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let p = g.push(e, PrimOp::Param { index: 0 });
    let r = g.push(e, PrimOp::IntToF64 { val: p });
    g.set_term(e, Terminator::Return(r));
    chk(&g, &[vec![Val::I64(0)], vec![Val::I64(-42)], vec![Val::I64(i64::MIN)], vec![Val::I64(i64::MAX)]]);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn multi_block_cfg_fib_gcd_nested_if_and_loop_swap_cycle() {
    // 1. Fibonacci loop: (a, b) = (b, a + b)
    let mut fib = PrimGraph::new_i64(1);
    let e = fib.entry;
    let n = fib.push(e, PrimOp::Param { index: 0 });
    let z = fib.push(e, PrimOp::ConstI64 { value: 0 });
    let one = fib.push(e, PrimOp::ConstI64 { value: 1 });
    let hdr = fib.add_block();
    let body = fib.add_block();
    let exit = fib.add_block();
    let (i, a, b) = (fib.add_block_param(hdr, ValType::I64), fib.add_block_param(hdr, ValType::I64), fib.add_block_param(hdr, ValType::I64));
    fib.set_term(e, Terminator::Jump { target: hdr, args: vec![z, z, one] });
    let cond = fib.push(hdr, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: i, rhs: n });
    fib.set_term(hdr, Terminator::BranchIf { cond, then_bb: body, then_args: vec![], else_bb: exit, else_args: vec![] });
    let ni = fib.push(body, PrimOp::AddI64Ovf { lhs: i, rhs: one });
    let nb = fib.push(body, PrimOp::AddI64Ovf { lhs: a, rhs: b });
    fib.set_term(body, Terminator::Jump { target: hdr, args: vec![ni, b, nb] });
    fib.set_term(exit, Terminator::Return(a));
    for k in [0, 1, 2, 10, 20, 40] { assert_matches_ref(&fib, &[Val::I64(k)], 10_000); }

    // 2. Euclidean GCD
    let mut gcd = PrimGraph::new_i64(2);
    let e = gcd.entry;
    let p0 = gcd.push(e, PrimOp::Param { index: 0 });
    let p1 = gcd.push(e, PrimOp::Param { index: 1 });
    let z = gcd.push(e, PrimOp::ConstI64 { value: 0 });
    let hdr = gcd.add_block();
    let body = gcd.add_block();
    let exit = gcd.add_block();
    let (x, y) = (gcd.add_block_param(hdr, ValType::I64), gcd.add_block_param(hdr, ValType::I64));
    gcd.set_term(e, Terminator::Jump { target: hdr, args: vec![p0, p1] });
    let c = gcd.push(hdr, PrimOp::CmpI64 { pred: CmpPred::Ne, lhs: y, rhs: z });
    gcd.set_term(hdr, Terminator::BranchIf { cond: c, then_bb: body, then_args: vec![], else_bb: exit, else_args: vec![] });
    let r = gcd.push(body, PrimOp::ModI64 { lhs: x, rhs: y });
    gcd.set_term(body, Terminator::Jump { target: hdr, args: vec![y, r] });
    gcd.set_term(exit, Terminator::Return(x));
    for (u, v) in [(48, 18), (1071, 462), (17, 13), (0, 9), (9, 0)] {
        assert_matches_ref(&gcd, &[Val::I64(u), Val::I64(v)], 10_000);
    }

    // 3. Same-target BranchIf (then_bb == else_bb) with distinct args -> exercises edge splitting!
    let mut dup = PrimGraph::new_i64(2);
    let e = dup.entry;
    let p0 = dup.push(e, PrimOp::Param { index: 0 });
    let p1 = dup.push(e, PrimOp::Param { index: 1 });
    let c = dup.push(e, PrimOp::CmpI64 { pred: CmpPred::Gt, lhs: p0, rhs: p1 });
    let join = dup.add_block();
    let jv = dup.add_block_param(join, ValType::I64);
    dup.set_term(e, Terminator::BranchIf { cond: c, then_bb: join, then_args: vec![p0], else_bb: join, else_args: vec![p1] });
    dup.set_term(join, Terminator::Return(jv));
    assert_matches_ref(&dup, &[Val::I64(7), Val::I64(3)], 100);
    assert_matches_ref(&dup, &[Val::I64(3), Val::I64(7)], 100);

    // 4. 14-wide live GPR rotation cycle across loop backedge (forces stack-to-stack parallel-move cycles!)
    let mut rot = PrimGraph::new_i64(1);
    let e = rot.entry;
    let steps = rot.push(e, PrimOp::Param { index: 0 });
    let zero = rot.push(e, PrimOp::ConstI64 { value: 0 });
    let one = rot.push(e, PrimOp::ConstI64 { value: 1 });
    let init: Vec<_> = (0..14i64).map(|k| rot.push(e, PrimOp::ConstI64 { value: (k + 1) * 11 })).collect();
    let hdr = rot.add_block();
    let body = rot.add_block();
    let exit = rot.add_block();
    let cnt = rot.add_block_param(hdr, ValType::I64);
    let state: Vec<_> = (0..14).map(|_| rot.add_block_param(hdr, ValType::I64)).collect();
    let mut e_args = vec![zero];
    e_args.extend(init);
    rot.set_term(e, Terminator::Jump { target: hdr, args: e_args });
    let c = rot.push(hdr, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: cnt, rhs: steps });
    rot.set_term(hdr, Terminator::BranchIf { cond: c, then_bb: body, then_args: vec![], else_bb: exit, else_args: vec![] });
    let nc = rot.push(body, PrimOp::AddI64Ovf { lhs: cnt, rhs: one });
    let mut b_args = vec![nc];
    for i in 0..14 { b_args.push(state[(i + 1) % 14]); }
    rot.set_term(body, Terminator::Jump { target: hdr, args: b_args });
    rot.set_term(exit, Terminator::Return(state[0]));
    for k in [0, 1, 5, 13, 14, 29] { assert_matches_ref(&rot, &[Val::I64(k)], 10_000); }

    // 5. 20-wide live f64 rotation + libm loop: verifies aarch64 NEVER touches callee-saved v8..v15/d8..d15!
    let mut frot = PrimGraph::new_i64(1);
    let e = frot.entry;
    let steps = frot.push(e, PrimOp::Param { index: 0 });
    let z = frot.push(e, PrimOp::ConstI64 { value: 0 });
    let one = frot.push(e, PrimOp::ConstI64 { value: 1 });
    let finit: std::vec::Vec<_> = (0..20).map(|k| frot.push(e, PrimOp::ConstF64 { bits: (f64::from(k) + 1.5).to_bits() })).collect();
    let hdr = frot.add_block();
    let body = frot.add_block();
    let exit = frot.add_block();
    let cnt = frot.add_block_param(hdr, ValType::I64);
    let fs: std::vec::Vec<_> = (0..20).map(|_| frot.add_block_param(hdr, ValType::F64)).collect();
    let mut fe = vec![z];
    fe.extend(finit);
    frot.set_term(e, Terminator::Jump { target: hdr, args: fe });
    let fc = frot.push(hdr, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: cnt, rhs: steps });
    frot.set_term(hdr, Terminator::BranchIf { cond: fc, then_bb: body, then_args: vec![], else_bb: exit, else_args: vec![] });
    let fnc = frot.push(body, PrimOp::AddI64Ovf { lhs: cnt, rhs: one });
    let fs0 = frot.push(body, PrimOp::LibmUnary { func: Libm1::Sqrt, val: fs[0] });
    let mut fb = vec![fnc, fs0];
    for i in 1..20 { fb.push(fs[(i + 1) % 20]); }
    frot.set_term(body, Terminator::Jump { target: hdr, args: fb });
    frot.set_term(exit, Terminator::Return(fs[0]));
    let a64_frot = compile_graph(&frot, TargetArch::AArch64).expect("a64 frot");
    for line in a64_frot.disasm() {
        for r in 8..=15 {
            assert!(!line.contains(&format!("d{r},")) && !line.contains(&format!(" d{r}")) && !line.contains(&format!("v{r}.")),
                "aarch64 touched callee-saved FP reg d{r}/v{r}: {line}");
        }
    }
    assert_matches_ref(&frot, &[Val::I64(7)], 10_000);
}

static TRIP_BREAKER: AtomicUsize = AtomicUsize::new(0);
static TRIP_COUNT: AtomicUsize = AtomicUsize::new(0);
extern "C" fn trip_sin(x: f64) -> f64 {
    let n = TRIP_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 5 { TRIP_BREAKER.store(1, Ordering::Relaxed); }
    x.sin()
}

#[cfg(target_arch = "x86_64")]
#[test]
fn safepoint_poll_exits_mid_loop() {
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let n = g.push(e, PrimOp::Param { index: 0 });
    let z = g.push(e, PrimOp::ConstI64 { value: 0 });
    let one = g.push(e, PrimOp::ConstI64 { value: 1 });
    let f0 = g.push(e, PrimOp::ConstF64 { bits: 0.0_f64.to_bits() });
    let hdr = g.add_block();
    let body = g.add_block();
    let exit = g.add_block();
    let i = g.add_block_param(hdr, ValType::I64);
    let acc = g.add_block_param(hdr, ValType::F64);
    g.set_term(e, Terminator::Jump { target: hdr, args: vec![z, f0] });
    let c = g.push(hdr, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: i, rhs: n });
    g.set_term(hdr, Terminator::BranchIf { cond: c, then_bb: body, then_args: vec![], else_bb: exit, else_args: vec![] });
    let _ = g.push_void(body, PrimOp::SafepointPoll {});
    let fi = g.push(body, PrimOp::IntToF64 { val: i });
    let s = g.push(body, PrimOp::LibmUnary { func: Libm1::Sin, val: fi });
    let na = g.push(body, PrimOp::AddF64 { lhs: acc, rhs: s });
    let ni = g.push(body, PrimOp::AddI64Ovf { lhs: i, rhs: one });
    g.set_term(body, Terminator::Jump { target: hdr, args: vec![ni, na] });
    g.set_term(exit, Terminator::Return(acc));

    // Clean run succeeds.
    TRIP_BREAKER.store(0, Ordering::Relaxed);
    TRIP_COUNT.store(0, Ordering::Relaxed);
    let tbl_ok = LibmTable::default();
    let rt_ok = JitRuntime { eval_breaker_ptr: TRIP_BREAKER.as_ptr(), clean_eval_breaker: 0, libm_table: &tbl_ok };
    let (st_ok, bits_ok) = run_x86(&g, &[Val::I64(20)], &rt_ok);
    assert_eq!(st_ok, STATUS_OK);
    assert_eq!(bits_ok, eval_reference(&g, &[Val::I64(20)], 10_000).unwrap().to_bits());

    // Tripping breaker mid-loop returns STATUS_SAFEPOINT (2) at iteration 6!
    TRIP_BREAKER.store(0, Ordering::Relaxed);
    TRIP_COUNT.store(0, Ordering::Relaxed);
    let tbl_trip = LibmTable { sin: trip_sin, ..LibmTable::default() };
    let rt_trip = JitRuntime { eval_breaker_ptr: TRIP_BREAKER.as_ptr(), clean_eval_breaker: 0, libm_table: &tbl_trip };
    let (st_sp, _) = run_x86(&g, &[Val::I64(1000)], &rt_trip);
    assert_eq!(st_sp, STATUS_SAFEPOINT);
    assert_eq!(TRIP_COUNT.load(Ordering::Relaxed), 5);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn callee_saved_poison_canary_and_libm_loop_sp_alignment() {
    use asmkit::{Arch, CodeBuffer, Environment, x86::*};

    // Wide loop keeps many GPRs live across libm::sqrt + libm::sin calls.
    let mut g = PrimGraph::new_i64(4);
    let e = g.entry;
    let p: std::vec::Vec<_> = (0..4).map(|i| g.push(e, PrimOp::Param { index: i })).collect();
    let z = g.push(e, PrimOp::ConstI64 { value: 0 });
    let one = g.push(e, PrimOp::ConstI64 { value: 1 });
    let f0 = g.push(e, PrimOp::ConstF64 { bits: 0.0_f64.to_bits() });
    let hdr = g.add_block();
    let body = g.add_block();
    let exit = g.add_block();
    let i = g.add_block_param(hdr, ValType::I64);
    let acc = g.add_block_param(hdr, ValType::F64);
    let extra: std::vec::Vec<_> = (0..8).map(|_| g.add_block_param(hdr, ValType::I64)).collect();
    let mut e_args = vec![z, f0];
    for k in 0..8 { e_args.push(g.push(e, PrimOp::AddI64Ovf { lhs: p[k % 4], rhs: p[(k + 1) % 4] })); }
    g.set_term(e, Terminator::Jump { target: hdr, args: e_args });
    let c = g.push(hdr, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: i, rhs: p[0] });
    g.set_term(hdr, Terminator::BranchIf { cond: c, then_bb: body, then_args: vec![], else_bb: exit, else_args: vec![] });
    let sum_e = extra.iter().copied().reduce(|a, b| g.push(body, PrimOp::AddI64Ovf { lhs: a, rhs: b })).unwrap();
    let fi = g.push(body, PrimOp::IntToF64 { val: sum_e });
    let sq = g.push(body, PrimOp::LibmUnary { func: Libm1::Sqrt, val: fi });
    let sn = g.push(body, PrimOp::LibmUnary { func: Libm1::Sin, val: sq });
    let na = g.push(body, PrimOp::AddF64 { lhs: acc, rhs: sn });
    let ni = g.push(body, PrimOp::AddI64Ovf { lhs: i, rhs: one });
    let mut b_args = vec![ni, na];
    b_args.extend(extra.iter().copied());
    g.set_term(body, Terminator::Jump { target: hdr, args: b_args });
    g.set_term(exit, Terminator::Return(acc));

    let art = compile_graph(&g, TargetArch::X86_64).expect("x86_64 compile");
    let _a64 = compile_graph(&g, TargetArch::AArch64).expect("aarch64 compile");
    let pool = CodePool::new();
    let jit = pool.allocate(art.code(), art.prologue_cfi().cloned(), None).expect("seal");

    let mut buf = CodeBuffer::new(Environment::new(Arch::X64));
    let mut asm = Assembler::new(&mut buf);
    let (fail, done) = (asm.get_label(), asm.get_label());
    const MAGICS: [(Gpq, u64); 5] = [
        (RBX, 0x1111_2222_3333_4444), (R12, 0x5555_6666_7777_8888),
        (R13, 0x9999_AAAA_BBBB_CCCC), (R14, 0xDDDD_EEEE_F00D_CAFE), (R15, 0xDEAD_BEEF_1234_5678),
    ];
    asm.push(RBP);
    asm.mov(RBP, RSP);
    for (r, _) in MAGICS { asm.push(r); }
    asm.push(R8); // save out_bad; 1+5+1+ret = 8 qwords -> rsp % 16 == 0!
    for (r, m) in MAGICS { asm.mov(r, m as i64); }
    asm.mov(RAX, RCX);
    asm.call(RAX);
    asm.pop(R8);
    asm.lea(R11, qword_ptr(RBP, -40));
    asm.cmp(RSP, R11);
    asm.jnz(fail);
    for (r, m) in MAGICS { asm.mov(R11, m as i64); asm.cmp(r, R11); asm.jnz(fail); }
    asm.mov(qword_ptr(R8, 0), 0i32);
    asm.jmp(done);
    asm.bind_label(fail);
    asm.mov(qword_ptr(R8, 0), 1i32);
    asm.bind_label(done);
    for (r, _) in MAGICS.iter().rev() { asm.pop(*r); }
    asm.pop(RBP);
    asm.ret();
    let wrap = pool.allocate(buf.finish().unwrap().data(), None, None).expect("wrap");

    let args = [6u64, 5, 7, 11];
    let (eb, tbl) = (0usize, LibmTable::default());
    let rt = JitRuntime { eval_breaker_ptr: &eb, clean_eval_breaker: 0, libm_table: &tbl };
    let (mut out_bits, mut bad) = (0u64, 99u64);
    // SAFETY: Wrapper obeys SysV ABI and both `jit` and `wrap` remain live.
    let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64, u64, *mut u64) -> i32 =
        unsafe { std::mem::transmute(wrap.rx_ptr()) };
    let st = f(args.as_ptr(), &rt, &mut out_bits, jit.rx_ptr() as u64, &mut bad);
    assert_eq!(bad, 0, "callee-saved GPR or RSP clobbered across libm loop");
    assert_eq!(st, STATUS_OK);
    let exp = eval_reference(&g, &args.map(|v| Val::I64(v as i64)), 10_000).unwrap();
    assert_eq!(out_bits, exp.to_bits());
}

#[derive(Clone, Debug)]
enum IOp { Add, Sub, Mul, Div, Mod, Band, Bor, Bxor, Shl, Shr }
#[derive(Clone, Debug)]
enum FOp { Add, Sub, Mul, Div, FDiv, Mod, Hypot }

fn arb_cfg_graph() -> impl Strategy<Value = (PrimGraph, [Val; 4])> {
    let iop = prop_oneof![Just(IOp::Add), Just(IOp::Sub), Just(IOp::Mul), Just(IOp::Div), Just(IOp::Mod), Just(IOp::Band), Just(IOp::Bor), Just(IOp::Bxor), Just(IOp::Shl), Just(IOp::Shr)];
    let fop = prop_oneof![Just(FOp::Add), Just(FOp::Sub), Just(FOp::Mul), Just(FOp::Div), Just(FOp::FDiv), Just(FOp::Mod), Just(FOp::Hypot)];
    let fval = prop_oneof![Just(-0.0_f64), Just(0.0), Just(-3.5), Just(2.5), Just(f64::NAN), Just(f64::INFINITY), (-100i16..100i16).prop_map(|x| f64::from(x) / 4.0)];
    (
        prop::collection::vec(iop, 1..5),
        prop::collection::vec(fop, 1..5),
        1i64..6i64,
        prop_oneof![-20i64..20i64, any::<i8>().prop_map(i64::from)],
        prop_oneof![-20i64..20i64, any::<i8>().prop_map(i64::from)],
        fval.clone(),
        fval,
    ).prop_map(|(iops, fops, trips, a, b, x, y)| {
        let mut g = PrimGraph::new(vec![ValType::I64, ValType::I64, ValType::F64, ValType::F64]);
        let e = g.entry;
        let (pa, pb, px, py) = (
            g.push(e, PrimOp::Param { index: 0 }), g.push(e, PrimOp::Param { index: 1 }),
            g.push(e, PrimOp::Param { index: 2 }), g.push(e, PrimOp::Param { index: 3 }),
        );
        let z = g.push(e, PrimOp::ConstI64 { value: 0 });
        let one = g.push(e, PrimOp::ConstI64 { value: 1 });
        let n = g.push(e, PrimOp::ConstI64 { value: trips });
        let hdr = g.add_block();
        let then_b = g.add_block();
        let else_b = g.add_block();
        let latch = g.add_block();
        let exit = g.add_block();
        let (cnt, ia, fa) = (g.add_block_param(hdr, ValType::I64), g.add_block_param(hdr, ValType::I64), g.add_block_param(hdr, ValType::F64));
        let (li, lf) = (g.add_block_param(latch, ValType::I64), g.add_block_param(latch, ValType::F64));
        g.set_term(e, Terminator::Jump { target: hdr, args: vec![z, pa, px] });
        let cond = g.push(hdr, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: cnt, rhs: n });
        g.set_term(hdr, Terminator::BranchIf { cond, then_bb: then_b, then_args: vec![], else_bb: exit, else_args: vec![] });
        let mut iv = ia;
        for op in iops {
            iv = g.push(then_b, match op {
                IOp::Add => PrimOp::AddI64Ovf { lhs: iv, rhs: pb },
                IOp::Sub => PrimOp::SubI64Ovf { lhs: iv, rhs: pb },
                IOp::Mul => PrimOp::MulI64Ovf { lhs: iv, rhs: pb },
                IOp::Div => PrimOp::FloorDivI64 { lhs: iv, rhs: pb },
                IOp::Mod => PrimOp::ModI64 { lhs: iv, rhs: pb },
                IOp::Band => PrimOp::BitAndI64 { lhs: iv, rhs: pb },
                IOp::Bor => PrimOp::BitOrI64 { lhs: iv, rhs: pb },
                IOp::Bxor => PrimOp::BitXorI64 { lhs: iv, rhs: pb },
                IOp::Shl => PrimOp::ShlI64Ovf { lhs: iv, rhs: pb },
                IOp::Shr => PrimOp::ShrI64 { lhs: iv, rhs: pb },
            });
        }
        let mut fv = fa;
        for op in fops {
            fv = g.push(then_b, match op {
                FOp::Add => PrimOp::AddF64 { lhs: fv, rhs: py },
                FOp::Sub => PrimOp::SubF64 { lhs: fv, rhs: py },
                FOp::Mul => PrimOp::MulF64 { lhs: fv, rhs: py },
                FOp::Div => PrimOp::DivF64 { lhs: fv, rhs: py },
                FOp::FDiv => PrimOp::FloorDivF64 { lhs: fv, rhs: py },
                FOp::Mod => PrimOp::ModF64 { lhs: fv, rhs: py },
                FOp::Hypot => PrimOp::LibmBinary { func: Libm2::Hypot, lhs: fv, rhs: py },
            });
        }
        let bc = g.push(then_b, PrimOp::CmpF64 { pred: CmpPred::Gt, lhs: fv, rhs: px });
        g.set_term(then_b, Terminator::BranchIf { cond: bc, then_bb: latch, then_args: vec![iv, fv], else_bb: else_b, else_args: vec![] });
        let sq = g.push(else_b, PrimOp::LibmUnary { func: Libm1::Sqrt, val: fv });
        let ni = g.push(else_b, PrimOp::BitNotI64 { val: iv });
        g.set_term(else_b, Terminator::Jump { target: latch, args: vec![ni, sq] });
        let _ = g.push_void(latch, PrimOp::SafepointPoll {});
        let nc = g.push(latch, PrimOp::AddI64Ovf { lhs: cnt, rhs: one });
        g.set_term(latch, Terminator::Jump { target: hdr, args: vec![nc, li, lf] });
        g.set_term(exit, Terminator::Return(fa));
        (g, [Val::I64(a), Val::I64(b), Val::F64(x), Val::F64(y)])
    })
}

#[cfg(target_arch = "x86_64")]
proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]
    #[test]
    fn random_multi_block_cfg_differential_dual_isa((graph, args) in arb_cfg_graph()) {
        verify_graph(&graph).expect("verify_graph");
        let x86_art = compile_graph(&graph, TargetArch::X86_64).expect("x86_64 compile");
        let _a64_art = compile_graph(&graph, TargetArch::AArch64).expect("aarch64 compile");
        let pool = CodePool::new();
        let unit = pool.allocate(x86_art.code(), x86_art.prologue_cfi().cloned(), None).expect("seal");
        let eb = 0usize;
        let tbl = LibmTable::default();
        let rt = JitRuntime { eval_breaker_ptr: &eb, clean_eval_breaker: 0, libm_table: &tbl };
        let raw: Vec<u64> = args.iter().map(|v| v.to_bits()).collect();
        let mut out_bits = 0u64;
        // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
        let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
            unsafe { std::mem::transmute(unit.rx_ptr()) };
        let st = f(raw.as_ptr(), &rt, &mut out_bits);
        match eval_reference(&graph, &args, 50_000) {
            Ok(exp) => {
                prop_assert_eq!(st, STATUS_OK);
                let got = Val::from_bits(exp.ty(), out_bits);
                match (exp, got) {
                    (Val::F64(e), Val::F64(a)) if e.is_nan() && a.is_nan() => {}
                    _ => prop_assert!(got.bit_eq(exp), "got={:?} ({:#x}) exp={:?} ({:#x})", got, out_bits, exp, exp.to_bits()),
                }
            }
            Err(EvalExit::Deopt(_)) => prop_assert_eq!(st, STATUS_DEOPT),
            Err(other) => prop_assert!(false, "unexpected {other:?}"),
        }
    }
}
