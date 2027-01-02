// SPDX-License-Identifier: MIT
//! Exhaustive verification suite for orthogonal `v16-ir` + dual-ISA `v16-codegen`.

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use proptest::prelude::*;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use v16_codegen::{JitRuntime, LibmTable, STATUS_DEOPT, STATUS_OK, STATUS_SAFEPOINT};
use v16_codegen::{TargetArch, compile_graph};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use v16_codepool::CodePool;
use v16_ir::{
    BinaryOp, CmpPred, OpCategory, OpEffect, PRIM_OP_NAMES, PrimGraph, PrimOp, Terminator, ValType,
    optimize_graph, verify_graph,
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use v16_ir::{EvalExit, EvalVal, Math1, Math2, UnaryOp, Val, eval_reference};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn compile_dual_host_ctx(ctx: &str, g: &PrimGraph) -> v16_codegen::CompiledArtifact {
    let x86_art = compile_graph(g, TargetArch::X86_64)
        .unwrap_or_else(|e| panic!("[{ctx}] target=x86_64 compile failed: {e}"));
    let a64_art = compile_graph(g, TargetArch::AArch64)
        .unwrap_or_else(|e| panic!("[{ctx}] target=aarch64 compile failed: {e}"));
    match TargetArch::host().expect("supported 64-bit host") {
        TargetArch::X86_64 => x86_art,
        TargetArch::AArch64 => a64_art,
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn compile_dual_host(g: &PrimGraph) -> v16_codegen::CompiledArtifact {
    compile_dual_host_ctx("dual_host", g)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn run_host_ctx(ctx: &str, g: &PrimGraph, args: &[Val], rt: &JitRuntime) -> (i32, u64) {
    let host_art = compile_dual_host_ctx(ctx, g);
    let pool = CodePool::new();
    let unit = pool
        .allocate(host_art.code(), host_art.prologue_cfi().cloned(), None)
        .unwrap_or_else(|e| panic!("[{ctx}] seal failed: {e}"));
    let raw_args: Vec<u64> = args.iter().map(|v| v.to_bits()).collect();
    let mut out_bits = 0xDEAD_BEEF_CAFE_BABEu64;
    // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
    let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
        unsafe { std::mem::transmute(unit.rx_ptr()) };
    let st = f(raw_args.as_ptr(), rt, &mut out_bits);
    (st, out_bits)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn run_host(g: &PrimGraph, args: &[Val], rt: &JitRuntime) -> (i32, u64) {
    run_host_ctx("run_host", g, args, rt)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_matches_ref_ctx(ctx: &str, g: &PrimGraph, args: &[Val], step_limit: usize) {
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime {
        eval_breaker_ptr: &eb,
        clean_eval_breaker: 0,
        libm_table: &tbl,
    };
    let (st, bits) = run_host_ctx(ctx, g, args, &rt);
    match eval_reference(g, args, step_limit) {
        Ok(val) => {
            let exp = val.unwrap_single();
            assert_eq!(
                st, STATUS_OK,
                "[{ctx}] expected OK for args={args:?}, got status={st}"
            );
            let got = Val::from_bits(exp.ty(), bits);
            match (exp, got) {
                (Val::F64(e), Val::F64(a)) if e.is_nan() && a.is_nan() => {}
                _ => assert!(
                    got.bit_eq(exp),
                    "[{ctx}] bit mismatch: got={got:?} ({bits:#x}) exp={exp:?} ({:#x}) args={args:?}",
                    exp.to_bits()
                ),
            }
        }
        Err(EvalExit::Deopt(_)) => {
            assert_eq!(
                st, STATUS_DEOPT,
                "[{ctx}] expected DEOPT for args={args:?}, got status={st} out={bits:#x}"
            );
        }
        Err(other) => panic!("[{ctx}] unexpected eval_reference exit: {other:?}"),
    }
}

fn assert_matches_ref(g: &PrimGraph, args: &[Val], step_limit: usize) {
    assert_matches_ref_ctx("graph", g, args, step_limit);
}

#[test]
fn wide_param_offset_encodes_on_both_isas() {
    let mut g = PrimGraph::new_i64(5001);
    let value = g.param(g.entry, 5000);
    g.set_term(g.entry, Terminator::Return(value));
    verify_graph(&g).expect("valid wide parameter graph");
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let art = compile_graph(&g, arch).expect("wide parameter compile and decode");
        assert!(!art.code().is_empty());
        assert!(!art.disasm().is_empty());
        if arch == TargetArch::AArch64 {
            assert_eq!(art.code().len() % 4, 0);
            assert!(
                art.disasm()
                    .iter()
                    .any(|line| line.starts_with("add\tx16, x16, x17")),
                "{:?}",
                art.disasm()
            );
        }
    }
}

#[test]
fn guard_dual_isa_fused_and_unfused() {
    // 1. Fused i64 guard (single cmp + jcc, no setcc)
    let mut gi = PrimGraph::new_i64(2);
    let (e, x, y) = (gi.entry, gi.param(gi.entry, 0), gi.param(gi.entry, 1));
    let ci = gi.compare(e, CmpPred::Lt, x, y);
    gi.guard(e, ci, 1);
    gi.set_term(e, Terminator::Return(x));
    let xi = compile_graph(&gi, TargetArch::X86_64).expect("x86 i64 guard");
    let ai = compile_graph(&gi, TargetArch::AArch64).expect("a64 i64 guard");
    assert!(
        xi.disasm().iter().any(|l| l.starts_with("jge")),
        "{:?}",
        xi.disasm()
    );
    assert!(
        ai.disasm().iter().any(|l| l.starts_with("b.ge")),
        "{:?}",
        ai.disasm()
    );
    assert!(
        xi.disasm().iter().all(|l| !l.starts_with("set")),
        "{:?}",
        xi.disasm()
    );
    assert!(
        ai.disasm().iter().all(|l| !l.starts_with("cset")),
        "{:?}",
        ai.disasm()
    );

    // 2. Fused f64 guard (NaN must exit to deopt) + unfused bool guard
    let mut gf = PrimGraph::new(vec![ValType::F64, ValType::F64, ValType::Bool]);
    let fe = gf.entry;
    let (a, b, flag) = (gf.param(fe, 0), gf.param(fe, 1), gf.param(fe, 2));
    let cf = gf.compare(fe, CmpPred::Lt, a, b);
    gf.guard(fe, cf, 2);
    gf.guard(fe, flag, 3);
    gf.set_term(fe, Terminator::Return(a));
    let xf = compile_graph(&gf, TargetArch::X86_64).expect("x86 f64 guard");
    let af = compile_graph(&gf, TargetArch::AArch64).expect("a64 f64 guard");
    assert!(
        xf.disasm().iter().any(|l| l.starts_with("ucomisd")),
        "{:?}",
        xf.disasm()
    );
    assert!(
        xf.disasm().iter().any(|l| l.starts_with("jbe")),
        "{:?}",
        xf.disasm()
    );
    assert!(
        af.disasm().iter().any(|l| l.starts_with("fcmp")),
        "{:?}",
        af.disasm()
    );
    assert!(
        af.disasm().iter().any(|l| l.starts_with("b.pl")),
        "{:?}",
        af.disasm()
    );
    assert!(
        af.disasm().iter().any(|l| l.starts_with("cbz")),
        "{:?}",
        af.disasm()
    );

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        for (a, b) in [(3, 5), (5, 5), (9, 2)] {
            assert_matches_ref(&gi, &[Val::I64(a), Val::I64(b)], 16);
        }
        for (a, b, fl) in [
            (1.0, 2.0, true),
            (f64::NAN, 2.0, true),
            (2.0, 1.0, true),
            (1.0, 2.0, false),
        ] {
            assert_matches_ref(&gf, &[Val::F64(a), Val::F64(b), Val::Bool(fl)], 16);
        }
    }
}

#[test]
fn guard_all_preds_and_invert() {
    let preds = [
        CmpPred::Eq,
        CmpPred::Ne,
        CmpPred::Lt,
        CmpPred::Le,
        CmpPred::Gt,
        CmpPred::Ge,
    ];
    let i_vals = [i64::MIN, -1, 0, 3, 5, i64::MAX];
    let f_vals = [
        f64::NAN,
        f64::NEG_INFINITY,
        -1.5,
        -0.0,
        0.0,
        1.5,
        f64::INFINITY,
    ];
    for pred in preds {
        for invert in [false, true] {
            let mut gi = PrimGraph::new_i64(2);
            let (e, x, y) = (gi.entry, gi.param(gi.entry, 0), gi.param(gi.entry, 1));
            let c = gi.compare(e, pred, x, y);
            gi.push_void(
                e,
                PrimOp::Guard {
                    cond: c,
                    invert,
                    reason: 1,
                },
            );
            gi.set_term(e, Terminator::Return(x));
            let _ = compile_graph(&gi, TargetArch::AArch64)
                .unwrap_or_else(|e| panic!("a64 i64 guard pred={pred:?} invert={invert}: {e:?}"));
            let _ = compile_graph(&gi, TargetArch::X86_64)
                .unwrap_or_else(|e| panic!("x86 i64 guard pred={pred:?} invert={invert}: {e:?}"));
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            for (&a, &b) in i_vals.iter().zip([0, -1, 0, 3, 2, i64::MAX].iter()) {
                let ctx = format!(
                    "i64 pred={pred:?} invert={invert} arch={}",
                    std::env::consts::ARCH
                );
                assert_matches_ref_ctx(&ctx, &gi, &[Val::I64(a), Val::I64(b)], 16);
            }

            let mut gf = PrimGraph::new(vec![ValType::F64, ValType::F64]);
            let (fe, fx, fy) = (gf.entry, gf.param(gf.entry, 0), gf.param(gf.entry, 1));
            let fc = gf.compare(fe, pred, fx, fy);
            gf.push_void(
                fe,
                PrimOp::Guard {
                    cond: fc,
                    invert,
                    reason: 1,
                },
            );
            gf.set_term(fe, Terminator::Return(fx));
            let _ = compile_graph(&gf, TargetArch::AArch64)
                .unwrap_or_else(|e| panic!("a64 f64 guard pred={pred:?} invert={invert}: {e:?}"));
            let _ = compile_graph(&gf, TargetArch::X86_64)
                .unwrap_or_else(|e| panic!("x86 f64 guard pred={pred:?} invert={invert}: {e:?}"));
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            for &a in &f_vals {
                for &b in &[f64::NAN, -0.0, 0.0, 1.5, f64::INFINITY] {
                    let ctx = format!(
                        "f64 pred={pred:?} invert={invert} arch={}",
                        std::env::consts::ARCH
                    );
                    assert_matches_ref_ctx(&ctx, &gf, &[Val::F64(a), Val::F64(b)], 16);
                }
            }
        }
    }
}

#[test]
fn domain_guards_edges_dual_isa() {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let host = std::env::consts::ARCH;
        // FloorDiv / Mod: rhs == 0, MIN / -1, MIN / 2, negative remainders
        for op in [BinaryOp::FloorDiv, BinaryOp::Mod] {
            let mut g = PrimGraph::new_i64(2);
            let (e, a, b) = (g.entry, g.param(g.entry, 0), g.param(g.entry, 1));
            let r = g.binary(e, op, a, b);
            g.set_term(e, Terminator::Return(r));
            for (x, y) in [
                (i64::MIN, -1),
                (i64::MIN + 1, -1),
                (i64::MIN, 2),
                (7, 0),
                (-7, 3),
                (7, -3),
            ] {
                let ctx = format!("i64 {op:?} arch={host}");
                assert_matches_ref_ctx(&ctx, &g, &[Val::I64(x), Val::I64(y)], 32);
            }
        }
        // Shl / Shr: negative shift, 64, 100
        for op in [BinaryOp::Shl, BinaryOp::Shr] {
            let mut g = PrimGraph::new_i64(2);
            let (e, a, b) = (g.entry, g.param(g.entry, 0), g.param(g.entry, 1));
            let r = g.binary(e, op, a, b);
            g.set_term(e, Terminator::Return(r));
            for (x, s) in [(-5, -1), (1, 0), (1, 62), (1, 63), (1, 64), (-8, 100)] {
                let ctx = format!("i64 {op:?} arch={host}");
                assert_matches_ref_ctx(&ctx, &g, &[Val::I64(x), Val::I64(s)], 32);
            }
        }
        // Cast f64 -> i64: NaN, ±inf, -2^63, 2^63
        let mut gc = PrimGraph::new(vec![ValType::F64]);
        let (ce, x) = (gc.entry, gc.param(gc.entry, 0));
        let ci = gc.cast(ce, ValType::I64, x);
        gc.set_term(ce, Terminator::Return(ci));
        for v in [
            f64::NAN,
            f64::NEG_INFINITY,
            f64::INFINITY,
            -9_223_372_036_854_775_808.0,
            9_223_372_036_854_775_808.0,
            -0.0,
        ] {
            let ctx = format!("cast f64->i64 arch={host}");
            assert_matches_ref_ctx(&ctx, &gc, &[Val::F64(v)], 16);
        }
        // Math1 domain edges: sqrt(-0.0), exp(inf), exp(1000.0), sin(nan), sin(inf)
        for (m, vals) in [
            (Math1::Sqrt, &[-0.0, 0.0, -1.0, f64::NAN, 4.0][..]),
            (
                Math1::Exp,
                &[f64::NEG_INFINITY, f64::INFINITY, 1000.0, f64::NAN, 1.0][..],
            ),
            (
                Math1::Sinh,
                &[f64::NEG_INFINITY, f64::INFINITY, 1000.0, f64::NAN, 0.5][..],
            ),
            (
                Math1::Sin,
                &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5][..],
            ),
            (Math1::Log, &[-0.0, 0.0, -1.0, f64::NAN, 2.0][..]),
            (Math1::Asin, &[-1.5, -1.0, 1.0, 1.5, f64::NAN][..]),
            (Math1::Atanh, &[-1.0, 0.0, 1.0, f64::NAN][..]),
        ] {
            let mut gm = PrimGraph::new(vec![ValType::F64]);
            let (me, mx) = (gm.entry, gm.param(gm.entry, 0));
            let mr = gm.unary(me, UnaryOp::Math(m), mx);
            gm.set_term(me, Terminator::Return(mr));
            for &v in vals {
                let ctx = format!("f64 {m:?} arch={host}");
                assert_matches_ref_ctx(&ctx, &gm, &[Val::F64(v)], 32);
            }
        }
    }
}

#[test]
fn cmp_pred_and_basis_metadata() {
    assert_eq!(PRIM_OP_NAMES.len(), 8);
    assert_eq!(
        PrimOp::Param { index: 0 }.category(),
        OpCategory::ScalarAlgebra
    );
    assert!(PrimOp::Param { index: 0 }.is_pure());
    assert_eq!(
        PrimOp::Guard {
            cond: v16_ir::ValueId::from_u32(0),
            invert: false,
            reason: 1
        }
        .category(),
        OpCategory::Speculation
    );
    assert_eq!(
        PrimOp::Guard {
            cond: v16_ir::ValueId::from_u32(0),
            invert: false,
            reason: 1
        }
        .effect(),
        OpEffect::MayDeopt
    );
    assert_eq!(PrimOp::SafepointPoll {}.category(), OpCategory::Control);
    assert_eq!(PrimOp::SafepointPoll {}.effect(), OpEffect::MayDeopt);

    let i_cases = [
        (CmpPred::Eq, "sete", "eq", "b.ne"),
        (CmpPred::Ne, "setne", "ne", "b.eq"),
        (CmpPred::Lt, "setl", "lt", "b.ge"),
        (CmpPred::Le, "setle", "le", "b.gt"),
        (CmpPred::Gt, "setg", "gt", "b.le"),
        (CmpPred::Ge, "setge", "ge", "b.lt"),
    ];
    for (pred, x86_mnem, a64_cond, a64_br) in i_cases {
        let mut g = PrimGraph::new_i64(2);
        let e = g.entry;
        let a = g.param(e, 0);
        let b = g.param(e, 1);
        let c = g.compare(e, pred, a, b);
        g.set_term(e, Terminator::Return(c));
        let xa = compile_graph(&g, TargetArch::X86_64).expect("x86_64 cmp");
        assert!(
            xa.disasm().iter().any(|l| l.starts_with(x86_mnem)),
            "missing {x86_mnem} in {:?}",
            xa.disasm()
        );
        let aa = compile_graph(&g, TargetArch::AArch64).expect("aarch64 cmp");
        let want = format!(", {a64_cond}");
        assert!(
            aa.disasm()
                .iter()
                .any(|l| l.starts_with("cset") && l.ends_with(&want)),
            "missing cset {a64_cond} in {:?}",
            aa.disasm()
        );
        // Single-use Compare feeding BranchIf must fuse into direct cmp + b.cc (no cset/setcc).
        let mut gf = PrimGraph::new_i64(2);
        let fe = gf.entry;
        let fa = gf.param(fe, 0);
        let fb = gf.param(fe, 1);
        let fc = gf.compare(fe, pred, fa, fb);
        let tb = gf.add_block();
        let eb = gf.add_block();
        gf.set_term(
            fe,
            Terminator::BranchIf {
                cond: fc,
                then_bb: tb,
                then_args: vec![],
                else_bb: eb,
                else_args: vec![],
            },
        );
        gf.set_term(tb, Terminator::Return(fa));
        gf.set_term(eb, Terminator::Return(fb));
        let xaf = compile_graph(&gf, TargetArch::X86_64).expect("x86_64 fused cmp");
        assert!(
            !xaf.disasm().iter().any(|l| l.starts_with("set")),
            "x86_64 failed to fuse Compare+BranchIf: {:?}",
            xaf.disasm()
        );
        let aaf = compile_graph(&gf, TargetArch::AArch64).expect("aarch64 fused cmp");
        assert!(
            !aaf.disasm().iter().any(|l| l.starts_with("cset")),
            "aarch64 failed to fuse Compare+BranchIf: {:?}",
            aaf.disasm()
        );
        assert!(
            aaf.disasm().iter().any(|l| l.starts_with(a64_br)),
            "missing fused {a64_br} in {:?}",
            aaf.disasm()
        );
    }

    // Verify ARM64 FP `fcmp` predicates emit IEEE-754 NaN-safe condition codes
    // (unordered NZCV=0011 -> only NE is true; EQ/MI/LS/GT/GE are all false).
    let f_cases = [
        (CmpPred::Eq, "eq"),
        (CmpPred::Ne, "ne"),
        (CmpPred::Lt, "mi"),
        (CmpPred::Le, "ls"),
        (CmpPred::Gt, "gt"),
        (CmpPred::Ge, "ge"),
    ];
    for (pred, a64_cond) in f_cases {
        let mut g = PrimGraph::new(vec![ValType::F64, ValType::F64]);
        let e = g.entry;
        let a = g.param(e, 0);
        let b = g.param(e, 1);
        let c = g.compare(e, pred, a, b);
        g.set_term(e, Terminator::Return(c));
        let aa = compile_graph(&g, TargetArch::AArch64).expect("aarch64 fcmp");
        let want = format!(", {a64_cond}");
        assert!(
            aa.disasm().iter().any(|l| l.starts_with("fcmp")),
            "missing fcmp for {pred:?} in {:?}",
            aa.disasm()
        );
        assert!(
            aa.disasm()
                .iter()
                .any(|l| l.starts_with("cset") && l.ends_with(&want)),
            "missing cset {a64_cond} for f64 {pred:?} in {:?}",
            aa.disasm()
        );
    }
}

#[test]
fn verify_graph_rejects_invalid_cfgs() {
    // Entry has pred.
    let mut g = PrimGraph::new_i64(0);
    let e = g.entry;
    g.set_term(
        e,
        Terminator::Jump {
            target: e,
            args: vec![],
        },
    );
    assert!(verify_graph(&g).is_err());

    // Type mismatch on branch cond.
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let p = g.param(e, 0);
    let t = g.add_block();
    let f = g.add_block();
    g.set_term(t, Terminator::Return(p));
    g.set_term(f, Terminator::Return(p));
    g.set_term(
        e,
        Terminator::BranchIf {
            cond: p,
            then_bb: t,
            then_args: vec![],
            else_bb: f,
            else_args: vec![],
        },
    );
    assert!(verify_graph(&g).is_err());

    // Arity mismatch.
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let b = g.add_block();
    let _ = g.add_block_param(b, ValType::I64);
    g.set_term(
        e,
        Terminator::Jump {
            target: b,
            args: vec![],
        },
    );
    g.set_term(b, Terminator::Deopt { reason: 0 });
    assert!(verify_graph(&g).is_err());

    // Non-dominated use across sibling branches.
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::I64]);
    let e = g.entry;
    let a = g.param(e, 0);
    let b = g.param(e, 1);
    let c = g.compare(e, CmpPred::Lt, a, b);
    let t = g.add_block();
    let f = g.add_block();
    let x = g.binary(t, BinaryOp::Add, a, b);
    g.set_term(t, Terminator::Return(x));
    g.set_term(f, Terminator::Return(x));
    g.set_term(
        e,
        Terminator::BranchIf {
            cond: c,
            then_bb: t,
            then_args: vec![],
            else_bb: f,
            else_args: vec![],
        },
    );
    assert!(verify_graph(&g).is_err());

    // Unreachable block.
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let p = g.param(e, 0);
    let dead = g.add_block();
    g.set_term(dead, Terminator::Deopt { reason: 0 });
    g.set_term(e, Terminator::Return(p));
    assert!(verify_graph(&g).is_err());
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn int_ops_edges_dual_isa() {
    let vals = [
        i64::MIN,
        i64::MIN + 1,
        -100,
        -7,
        -6,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        6,
        7,
        100,
        i64::MAX - 1,
        i64::MAX,
    ];
    let make_bin = |op: BinaryOp| {
        let mut g = PrimGraph::new_i64(2);
        let e = g.entry;
        let a = g.param(e, 0);
        let b = g.param(e, 1);
        let r = g.binary(e, op, a, b);
        g.set_term(e, Terminator::Return(r));
        g
    };
    let make_un = |op: UnaryOp| {
        let mut g = PrimGraph::new_i64(1);
        let e = g.entry;
        let a = g.param(e, 0);
        let r = g.unary(e, op, a);
        g.set_term(e, Terminator::Return(r));
        g
    };
    let div_g = make_bin(BinaryOp::FloorDiv);
    let mod_g = make_bin(BinaryOp::Mod);
    let shl_g = make_bin(BinaryOp::Shl);
    let shr_g = make_bin(BinaryOp::Shr);
    let band_g = make_bin(BinaryOp::BitAnd);
    let bor_g = make_bin(BinaryOp::BitOr);
    let bxor_g = make_bin(BinaryOp::BitXor);
    let neg_g = make_un(UnaryOp::Neg);
    let abs_g = make_un(UnaryOp::Abs);
    let not_g = make_un(UnaryOp::BitNot);

    let pool = CodePool::new();
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime {
        eval_breaker_ptr: &eb,
        clean_eval_breaker: 0,
        libm_table: &tbl,
    };
    let check_all_2 = |g: &PrimGraph, rhs_vals: &[i64]| {
        let host_art = compile_dual_host(g);
        let unit = pool
            .allocate(host_art.code(), host_art.prologue_cfi().cloned(), None)
            .expect("seal");
        // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
        let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
            unsafe { std::mem::transmute(unit.rx_ptr()) };
        for &a in &vals {
            for &b in rhs_vals {
                let raw = [a as u64, b as u64];
                let mut out = 0u64;
                let st = f(raw.as_ptr(), &rt, &mut out);
                match eval_reference(g, &[Val::I64(a), Val::I64(b)], 100) {
                    Ok(val) => {
                        let exp = val.unwrap_single();
                        assert_eq!(st, STATUS_OK, "({a}, {b})");
                        assert_eq!(out, exp.to_bits(), "({a}, {b})");
                    }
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
        for &a in &vals {
            assert_matches_ref(g, &[Val::I64(a)], 100);
        }
    }
    // Verify exact Python identity a == (a // b) * b + (a % b) for non-deopting pairs.
    for &a in &vals {
        for &b in &vals {
            if let (Ok(EvalVal::Single(Val::I64(q))), Ok(EvalVal::Single(Val::I64(r)))) = (
                eval_reference(&div_g, &[Val::I64(a), Val::I64(b)], 100),
                eval_reference(&mod_g, &[Val::I64(a), Val::I64(b)], 100),
            ) {
                assert_eq!(i128::from(q) * i128::from(b) + i128::from(r), i128::from(a));
                assert!(r == 0 || (r > 0) == (b > 0));
            }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn exhaustive_f64_libm_and_conv_edge_cases() {
    let fs = [
        -0.0_f64,
        0.0,
        -1.0,
        1.0,
        -3.5,
        3.5,
        7.5,
        -7.5,
        2.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -9_223_372_036_854_775_808.0, // -2^63 == i64::MIN
        -9_223_372_036_854_777_856.0, // -2^63 - 2048
        9_223_372_036_854_775_808.0,  // +2^63 (OOB for i64!)
    ];
    let pool = CodePool::new();
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime {
        eval_breaker_ptr: &eb,
        clean_eval_breaker: 0,
        libm_table: &tbl,
    };
    let chk = |g: &PrimGraph, cases: &[Vec<Val>]| {
        let host_art = compile_dual_host(g);
        let unit = pool
            .allocate(host_art.code(), host_art.prologue_cfi().cloned(), None)
            .expect("seal");
        // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
        let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
            unsafe { std::mem::transmute(unit.rx_ptr()) };
        for xs in cases {
            let raw: Vec<u64> = xs.iter().map(|v| v.to_bits()).collect();
            let mut out = 0u64;
            let st = f(raw.as_ptr(), &rt, &mut out);
            match eval_reference(g, xs, 100) {
                Ok(val) => {
                    let exp = val.unwrap_single();
                    assert_eq!(st, STATUS_OK, "args={xs:?}");
                    let got = Val::from_bits(exp.ty(), out);
                    match (exp, got) {
                        (Val::F64(e), Val::F64(a)) if e.is_nan() && a.is_nan() => {}
                        _ => assert!(
                            got.bit_eq(exp),
                            "got={got:?}({out:#x}) exp={exp:?}({:#x}) args={xs:?}",
                            exp.to_bits()
                        ),
                    }
                }
                Err(EvalExit::Deopt(_)) => {
                    assert_eq!(st, STATUS_DEOPT, "expected deopt args={xs:?}")
                }
                Err(e) => panic!("{e:?}"),
            }
        }
    };
    let pairs: Vec<Vec<Val>> = fs[..13]
        .iter()
        .flat_map(|&a| {
            fs[..13]
                .iter()
                .map(move |&b| vec![Val::F64(a), Val::F64(b)])
        })
        .collect();
    let singles: Vec<Vec<Val>> = fs.iter().map(|&a| vec![Val::F64(a)]).collect();
    let mk_f2 = |op: BinaryOp| {
        let mut g = PrimGraph::new(vec![ValType::F64, ValType::F64]);
        let e = g.entry;
        let a = g.param(e, 0);
        let b = g.param(e, 1);
        let r = g.binary(e, op, a, b);
        g.set_term(e, Terminator::Return(r));
        g
    };
    let mk_f1 = |op: UnaryOp| {
        let mut g = PrimGraph::new(vec![ValType::F64]);
        let e = g.entry;
        let a = g.param(e, 0);
        let r = g.unary(e, op, a);
        g.set_term(e, Terminator::Return(r));
        g
    };
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::FloorDiv,
        BinaryOp::Mod,
        BinaryOp::Math(Math2::Hypot),
    ] {
        chk(&mk_f2(op), &pairs);
    }
    for pred in [
        CmpPred::Eq,
        CmpPred::Ne,
        CmpPred::Lt,
        CmpPred::Le,
        CmpPred::Gt,
        CmpPred::Ge,
    ] {
        let mut g = PrimGraph::new(vec![ValType::F64, ValType::F64]);
        let e = g.entry;
        let a = g.param(e, 0);
        let b = g.param(e, 1);
        let r = g.compare(e, pred, a, b);
        g.set_term(e, Terminator::Return(r));
        chk(&g, &pairs);
    }
    chk(&mk_f1(UnaryOp::Neg), &singles);
    chk(&mk_f1(UnaryOp::Abs), &singles);
    let neg_x86 = compile_graph(&mk_f1(UnaryOp::Neg), TargetArch::X86_64).expect("x86 fneg");
    assert!(
        neg_x86.disasm().iter().any(|l| l.starts_with("xorpd")),
        "x86_64 f64 neg must stay in XMM domain: {:?}",
        neg_x86.disasm()
    );
    let abs_x86 = compile_graph(&mk_f1(UnaryOp::Abs), TargetArch::X86_64).expect("x86 fabs");
    assert!(
        abs_x86.disasm().iter().any(|l| l.starts_with("andpd")),
        "x86_64 f64 abs must stay in XMM domain: {:?}",
        abs_x86.disasm()
    );
    let sqrt = mk_f1(UnaryOp::Math(Math1::Sqrt));
    let sqrt_x86 = compile_graph(&sqrt, TargetArch::X86_64).expect("x86 sqrt");
    let sqrt_a64 = compile_graph(&sqrt, TargetArch::AArch64).expect("a64 sqrt");
    assert!(
        sqrt_x86
            .disasm()
            .iter()
            .any(|line| line.starts_with("sqrtsd"))
    );
    assert!(
        sqrt_a64
            .disasm()
            .iter()
            .any(|line| line.starts_with("fsqrt"))
    );
    assert!(
        !sqrt_x86
            .disasm()
            .iter()
            .any(|line| line.starts_with("call"))
    );
    assert!(!sqrt_a64.disasm().iter().any(|line| line.starts_with("blr")));
    let fabs = mk_f1(UnaryOp::Math(Math1::Fabs));
    let fabs_x86 = compile_graph(&fabs, TargetArch::X86_64).expect("x86 math fabs");
    let fabs_a64 = compile_graph(&fabs, TargetArch::AArch64).expect("a64 math fabs");
    assert!(
        fabs_x86
            .disasm()
            .iter()
            .any(|line| line.starts_with("andpd"))
    );
    assert!(
        fabs_a64
            .disasm()
            .iter()
            .any(|line| line.starts_with("fabs"))
    );
    let mut f2i = PrimGraph::new(vec![ValType::F64]);
    let fe = f2i.entry;
    let fp = f2i.param(fe, 0);
    let fi = f2i.cast(fe, ValType::I64, fp);
    f2i.set_term(fe, Terminator::Return(fi));
    chk(&f2i, &singles);
    for func in [
        Math1::Sqrt,
        Math1::Sin,
        Math1::Cos,
        Math1::Fabs,
        Math1::Floor,
        Math1::Ceil,
    ] {
        chk(&mk_f1(UnaryOp::Math(func)), &singles);
    }
    let mut i2f = PrimGraph::new_i64(1);
    let ie = i2f.entry;
    let ip = i2f.param(ie, 0);
    let ir = i2f.cast(ie, ValType::F64, ip);
    i2f.set_term(ie, Terminator::Return(ir));
    chk(
        &i2f,
        &[
            vec![Val::I64(0)],
            vec![Val::I64(-42)],
            vec![Val::I64(i64::MIN)],
            vec![Val::I64(i64::MAX)],
        ],
    );
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn multiblock_cfg_fib_gcd_loop_swap() {
    // 1. Fibonacci loop: (a, b) = (b, a + b)
    let mut fib = PrimGraph::new_i64(1);
    let e = fib.entry;
    let n = fib.param(e, 0);
    let z = fib.const_i64(e, 0);
    let one = fib.const_i64(e, 1);
    let hdr = fib.add_block();
    let body = fib.add_block();
    let exit = fib.add_block();
    let (i, a, b) = (
        fib.add_block_param(hdr, ValType::I64),
        fib.add_block_param(hdr, ValType::I64),
        fib.add_block_param(hdr, ValType::I64),
    );
    fib.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: vec![z, z, one],
        },
    );
    let cond = fib.compare(hdr, CmpPred::Lt, i, n);
    fib.set_term(
        hdr,
        Terminator::BranchIf {
            cond,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let ni = fib.binary(body, BinaryOp::Add, i, one);
    let nb = fib.binary(body, BinaryOp::Add, a, b);
    fib.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: vec![ni, b, nb],
        },
    );
    fib.set_term(exit, Terminator::Return(a));
    for k in [0, 1, 2, 10, 20, 40] {
        assert_matches_ref(&fib, &[Val::I64(k)], 10_000);
    }

    // 2. Euclidean GCD
    let mut gcd = PrimGraph::new_i64(2);
    let e = gcd.entry;
    let p0 = gcd.param(e, 0);
    let p1 = gcd.param(e, 1);
    let z = gcd.const_i64(e, 0);
    let hdr = gcd.add_block();
    let body = gcd.add_block();
    let exit = gcd.add_block();
    let (x, y) = (
        gcd.add_block_param(hdr, ValType::I64),
        gcd.add_block_param(hdr, ValType::I64),
    );
    gcd.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: vec![p0, p1],
        },
    );
    let c = gcd.compare(hdr, CmpPred::Ne, y, z);
    gcd.set_term(
        hdr,
        Terminator::BranchIf {
            cond: c,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let r = gcd.binary(body, BinaryOp::Mod, x, y);
    gcd.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: vec![y, r],
        },
    );
    gcd.set_term(exit, Terminator::Return(x));
    for (u, v) in [(48, 18), (1071, 462), (17, 13), (0, 9), (9, 0)] {
        assert_matches_ref(&gcd, &[Val::I64(u), Val::I64(v)], 10_000);
    }

    // 3. Same-target BranchIf (then_bb == else_bb) with distinct args -> exercises edge splitting!
    let mut dup = PrimGraph::new_i64(2);
    let e = dup.entry;
    let p0 = dup.param(e, 0);
    let p1 = dup.param(e, 1);
    let c = dup.compare(e, CmpPred::Gt, p0, p1);
    let join = dup.add_block();
    let jv = dup.add_block_param(join, ValType::I64);
    dup.set_term(
        e,
        Terminator::BranchIf {
            cond: c,
            then_bb: join,
            then_args: vec![p0],
            else_bb: join,
            else_args: vec![p1],
        },
    );
    dup.set_term(join, Terminator::Return(jv));
    assert_matches_ref(&dup, &[Val::I64(7), Val::I64(3)], 100);
    assert_matches_ref(&dup, &[Val::I64(3), Val::I64(7)], 100);

    // 4. 14-wide live GPR rotation cycle across loop backedge (forces stack-to-stack parallel-move cycles!)
    let mut rot = PrimGraph::new_i64(1);
    let e = rot.entry;
    let steps = rot.param(e, 0);
    let zero = rot.const_i64(e, 0);
    let one = rot.const_i64(e, 1);
    let init: Vec<_> = (0..14i64).map(|k| rot.const_i64(e, (k + 1) * 11)).collect();
    let hdr = rot.add_block();
    let body = rot.add_block();
    let exit = rot.add_block();
    let cnt = rot.add_block_param(hdr, ValType::I64);
    let state: Vec<_> = (0..14)
        .map(|_| rot.add_block_param(hdr, ValType::I64))
        .collect();
    let mut e_args = vec![zero];
    e_args.extend(init);
    rot.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: e_args,
        },
    );
    let c = rot.compare(hdr, CmpPred::Lt, cnt, steps);
    rot.set_term(
        hdr,
        Terminator::BranchIf {
            cond: c,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let nc = rot.binary(body, BinaryOp::Add, cnt, one);
    let mut b_args = vec![nc];
    for i in 0..14 {
        b_args.push(state[(i + 1) % 14]);
    }
    rot.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: b_args,
        },
    );
    rot.set_term(exit, Terminator::Return(state[0]));
    for k in [0, 1, 5, 13, 14, 29] {
        assert_matches_ref(&rot, &[Val::I64(k)], 10_000);
    }

    // 5. 20-wide live f64 rotation + libm loop: verifies aarch64 NEVER touches callee-saved v8..v15/d8..d15!
    let mut frot = PrimGraph::new_i64(1);
    let e = frot.entry;
    let steps = frot.param(e, 0);
    let z = frot.const_i64(e, 0);
    let one = frot.const_i64(e, 1);
    let finit: std::vec::Vec<_> = (0..20)
        .map(|k| frot.const_f64(e, f64::from(k) + 1.5))
        .collect();
    let hdr = frot.add_block();
    let body = frot.add_block();
    let exit = frot.add_block();
    let cnt = frot.add_block_param(hdr, ValType::I64);
    let fs: std::vec::Vec<_> = (0..20)
        .map(|_| frot.add_block_param(hdr, ValType::F64))
        .collect();
    let mut fe = vec![z];
    fe.extend(finit);
    frot.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: fe,
        },
    );
    let fc = frot.compare(hdr, CmpPred::Lt, cnt, steps);
    frot.set_term(
        hdr,
        Terminator::BranchIf {
            cond: fc,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let fnc = frot.binary(body, BinaryOp::Add, cnt, one);
    let fs0 = frot.unary(body, UnaryOp::Math(Math1::Sin), fs[0]);
    let mut fb = vec![fnc, fs0];
    for i in 1..20 {
        fb.push(fs[(i + 1) % 20]);
    }
    frot.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: fb,
        },
    );
    frot.set_term(exit, Terminator::Return(fs[0]));
    let a64_frot = compile_graph(&frot, TargetArch::AArch64).expect("a64 frot");
    let a64_cfi = a64_frot.prologue_cfi().expect("a64 frot cfi");
    for r in 8u16..=15 {
        let d_pat = format!("d{r}");
        let used = a64_frot.disasm().iter().any(|line| {
            line.contains(&format!("{d_pat},"))
                || line.ends_with(&format!(" {d_pat}"))
                || line.contains(&format!("v{r}."))
        });
        if used {
            assert!(
                a64_cfi.saved_regs.iter().any(|s| s.dwarf_reg == 64 + r),
                "aarch64 used callee-saved d{r} without DWARF SavedReg {} in {:?}",
                64 + r,
                a64_cfi.saved_regs
            );
            assert!(
                a64_frot
                    .disasm()
                    .iter()
                    .any(|l| l.starts_with("str") && l.contains(&format!("\t{d_pat},"))),
                "aarch64 missing prologue save str for {d_pat}"
            );
            assert!(
                a64_frot
                    .disasm()
                    .iter()
                    .any(|l| l.starts_with("ldr") && l.contains(&format!("\t{d_pat},"))),
                "aarch64 missing epilogue restore ldr for {d_pat}"
            );
        }
    }
    assert!(
        a64_cfi.saved_regs.iter().any(|s| s.dwarf_reg == 28),
        "aarch64 libm loop must pin and save rt in x28: {:?}",
        a64_cfi.saved_regs
    );
    assert_matches_ref(&frot, &[Val::I64(7)], 10_000);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static TRIP_BREAKER: AtomicUsize = AtomicUsize::new(0);
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static TRIP_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
extern "C" fn trip_sin(x: f64) -> f64 {
    let n = TRIP_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 5 {
        TRIP_BREAKER.store(1, Ordering::Relaxed);
    }
    x.sin()
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn safepoint_poll_exits_mid_loop() {
    let mut g = PrimGraph::new_i64(1);
    let e = g.entry;
    let n = g.param(e, 0);
    let z = g.const_i64(e, 0);
    let one = g.const_i64(e, 1);
    let f0 = g.const_f64(e, 0.0);
    let hdr = g.add_block();
    let body = g.add_block();
    let exit = g.add_block();
    let i = g.add_block_param(hdr, ValType::I64);
    let acc = g.add_block_param(hdr, ValType::F64);
    g.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: vec![z, f0],
        },
    );
    let c = g.compare(hdr, CmpPred::Lt, i, n);
    g.set_term(
        hdr,
        Terminator::BranchIf {
            cond: c,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let _ = g.safepoint(body);
    let fi = g.cast(body, ValType::F64, i);
    let s = g.unary(body, UnaryOp::Math(Math1::Sin), fi);
    let na = g.binary(body, BinaryOp::Add, acc, s);
    let ni = g.binary(body, BinaryOp::Add, i, one);
    g.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: vec![ni, na],
        },
    );
    g.set_term(exit, Terminator::Return(acc));

    // Clean run succeeds.
    TRIP_BREAKER.store(0, Ordering::Relaxed);
    TRIP_COUNT.store(0, Ordering::Relaxed);
    let tbl_ok = LibmTable::default();
    let rt_ok = JitRuntime {
        eval_breaker_ptr: TRIP_BREAKER.as_ptr(),
        clean_eval_breaker: 0,
        libm_table: &tbl_ok,
    };
    let (st_ok, bits_ok) = run_host(&g, &[Val::I64(20)], &rt_ok);
    assert_eq!(st_ok, STATUS_OK);
    assert_eq!(
        bits_ok,
        eval_reference(&g, &[Val::I64(20)], 10_000)
            .unwrap()
            .unwrap_single()
            .to_bits()
    );

    // Tripping breaker mid-loop returns STATUS_SAFEPOINT (2) at iteration 6!
    TRIP_BREAKER.store(0, Ordering::Relaxed);
    TRIP_COUNT.store(0, Ordering::Relaxed);
    let mut tbl_trip = LibmTable::default();
    tbl_trip.math1[Math1::Sin as usize] = trip_sin;
    let rt_trip = JitRuntime {
        eval_breaker_ptr: TRIP_BREAKER.as_ptr(),
        clean_eval_breaker: 0,
        libm_table: &tbl_trip,
    };
    let (st_sp, _) = run_host(&g, &[Val::I64(1000)], &rt_trip);
    assert_eq!(st_sp, STATUS_SAFEPOINT);
    assert_eq!(TRIP_COUNT.load(Ordering::Relaxed), 5);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn callee_saved_canary_and_sp_align() {
    // Wide loop keeps many GPRs live across libm::sqrt + libm::sin calls.
    let mut g = PrimGraph::new_i64(4);
    let e = g.entry;
    let p: std::vec::Vec<_> = (0..4).map(|i| g.param(e, i)).collect();
    let z = g.const_i64(e, 0);
    let one = g.const_i64(e, 1);
    let f0 = g.const_f64(e, 0.0);
    let hdr = g.add_block();
    let body = g.add_block();
    let exit = g.add_block();
    let i = g.add_block_param(hdr, ValType::I64);
    let acc = g.add_block_param(hdr, ValType::F64);
    let extra: std::vec::Vec<_> = (0..8)
        .map(|_| g.add_block_param(hdr, ValType::I64))
        .collect();
    let mut e_args = vec![z, f0];
    for k in 0..8 {
        e_args.push(g.binary(e, BinaryOp::Add, p[k % 4], p[(k + 1) % 4]));
    }
    g.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: e_args,
        },
    );
    let c = g.compare(hdr, CmpPred::Lt, i, p[0]);
    g.set_term(
        hdr,
        Terminator::BranchIf {
            cond: c,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let sum_e = extra
        .iter()
        .copied()
        .reduce(|a, b| g.binary(body, BinaryOp::Add, a, b))
        .unwrap();
    let fi = g.cast(body, ValType::F64, sum_e);
    let sq = g.unary(body, UnaryOp::Math(Math1::Sqrt), fi);
    let sn = g.unary(body, UnaryOp::Math(Math1::Sin), sq);
    let na = g.binary(body, BinaryOp::Add, acc, sn);
    let ni = g.binary(body, BinaryOp::Add, i, one);
    let mut b_args = vec![ni, na];
    b_args.extend(extra.iter().copied());
    g.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: b_args,
        },
    );
    g.set_term(exit, Terminator::Return(acc));

    let art = compile_graph(&g, TargetArch::X86_64).expect("x86_64 compile");
    let a64 = compile_graph(&g, TargetArch::AArch64).expect("aarch64 compile");
    let a64_cfi = a64.prologue_cfi().expect("a64 cfi");
    assert!(
        a64_cfi.saved_regs.iter().any(|s| s.dwarf_reg == 28),
        "aarch64 libm loop must pin rt in x28: {:?}",
        a64_cfi.saved_regs
    );
    for r in 19u16..=28 {
        let used = a64
            .disasm()
            .iter()
            .any(|l| l.contains(&format!("x{r},")) || l.ends_with(&format!(" x{r}")));
        if used {
            assert!(
                a64_cfi.saved_regs.iter().any(|s| s.dwarf_reg == r),
                "aarch64 used x{r} without SavedReg entry: {:?}",
                a64_cfi.saved_regs
            );
        }
    }
    for r in 8u16..=15 {
        let used = a64
            .disasm()
            .iter()
            .any(|l| l.contains(&format!("d{r},")) || l.ends_with(&format!(" d{r}")));
        if used {
            assert!(
                a64_cfi.saved_regs.iter().any(|s| s.dwarf_reg == 64 + r),
                "aarch64 used d{r} without SavedReg {}: {:?}",
                64 + r,
                a64_cfi.saved_regs
            );
        }
    }
    let x86_cfi = art.prologue_cfi().expect("x86 cfi");
    assert!(
        x86_cfi.saved_regs.iter().any(|s| s.dwarf_reg == 15),
        "x86_64 libm loop must pin rt in r15: {:?}",
        x86_cfi.saved_regs
    );
    let host_art = match TargetArch::host().expect("supported host") {
        TargetArch::X86_64 => art,
        TargetArch::AArch64 => a64,
    };
    let pool = CodePool::new();
    let jit = pool
        .allocate(host_art.code(), host_art.prologue_cfi().cloned(), None)
        .expect("seal");

    #[cfg(target_arch = "x86_64")]
    let wrap = {
        use asmkit::{Arch, CodeBuffer, Environment, x86::*};
        let mut buf = CodeBuffer::new(Environment::new(Arch::X64));
        let mut asm = Assembler::new(&mut buf);
        let (fail, done) = (asm.get_label(), asm.get_label());
        const MAGICS: [(Gpq, u64); 5] = [
            (RBX, 0x1111_2222_3333_4444),
            (R12, 0x5555_6666_7777_8888),
            (R13, 0x9999_AAAA_BBBB_CCCC),
            (R14, 0xDDDD_EEEE_F00D_CAFE),
            (R15, 0xDEAD_BEEF_1234_5678),
        ];
        asm.push(RBP);
        asm.mov(RBP, RSP);
        for (r, _) in MAGICS {
            asm.push(r);
        }
        asm.push(R8); // save out_bad; 1+5+1+ret = 8 qwords -> rsp % 16 == 0!
        for (r, m) in MAGICS {
            asm.mov(r, m as i64);
        }
        asm.mov(RAX, RCX);
        asm.call(RAX);
        asm.pop(R8);
        asm.lea(R11, qword_ptr(RBP, -40));
        asm.cmp(RSP, R11);
        asm.jnz(fail);
        for (r, m) in MAGICS {
            asm.mov(R11, m as i64);
            asm.cmp(r, R11);
            asm.jnz(fail);
        }
        asm.mov(qword_ptr(R8, 0), 0i32);
        asm.jmp(done);
        asm.bind_label(fail);
        asm.mov(qword_ptr(R8, 0), 1i32);
        asm.bind_label(done);
        for (r, _) in MAGICS.iter().rev() {
            asm.pop(*r);
        }
        asm.pop(RBP);
        asm.ret();
        pool.allocate(buf.finish().unwrap().data(), None, None)
            .expect("wrap")
    };

    #[cfg(target_arch = "aarch64")]
    let wrap = {
        use asmkit::aarch64::*;
        use asmkit::{Arch, CodeBuffer, CondCode, Environment, OperandCast};
        fn mov64(asm: &mut Assembler<'_>, dst: Gp, val: u64) {
            asm.movz_3(dst, imm((val & 0xFFFF) as i64), imm(0));
            for shift in [16i64, 32, 48] {
                asm.movk_3(dst, imm(((val >> shift) & 0xFFFF) as i64), imm(shift));
            }
        }
        let mut buf = CodeBuffer::new(Environment::new(Arch::AArch64));
        let mut asm = Assembler::new(&mut buf);
        let (fail, done) = (asm.get_label(), asm.get_label());
        const X_MAGICS: [(u32, u64); 10] = [
            (19, 0x1111_2222_3333_4419),
            (20, 0x1111_2222_3333_4420),
            (21, 0x1111_2222_3333_4421),
            (22, 0x1111_2222_3333_4422),
            (23, 0x1111_2222_3333_4423),
            (24, 0x1111_2222_3333_4424),
            (25, 0x1111_2222_3333_4425),
            (26, 0x1111_2222_3333_4426),
            (27, 0x1111_2222_3333_4427),
            (28, 0x1111_2222_3333_4428),
        ];
        const D_MAGICS: [(u32, u64); 8] = [
            (8, 0x4009_21FB_5444_2D08),
            (9, 0x4009_21FB_5444_2D09),
            (10, 0x4009_21FB_5444_2D10),
            (11, 0x4009_21FB_5444_2D11),
            (12, 0x4009_21FB_5444_2D12),
            (13, 0x4009_21FB_5444_2D13),
            (14, 0x4009_21FB_5444_2D14),
            (15, 0x4009_21FB_5444_2D15),
        ];
        asm.stp(x29, x30, ptr_pre(sp, -16));
        asm.mov(x29, sp);
        asm.sub(sp, sp, imm(160));
        for (i, &(r, _)) in X_MAGICS.iter().enumerate() {
            asm.str(x(r), ptr(sp, (i * 8) as i32));
        }
        for (i, &(r, _)) in D_MAGICS.iter().enumerate() {
            asm.str(d(r), ptr(sp, (80 + i * 8) as i32));
        }
        asm.str(x4, ptr(sp, 144));
        asm.mov(x9, sp);
        asm.str(x9, ptr(sp, 152));
        for &(r, m) in &X_MAGICS {
            mov64(&mut asm, x(r), m);
        }
        for &(r, m) in &D_MAGICS {
            mov64(&mut asm, x16, m);
            asm.fmov(d(r), x16);
        }
        asm.blr(x3);
        asm.mov(x10, x0);
        asm.mov(x9, sp);
        asm.ldr(x11, ptr(sp, 152));
        asm.cmp(x9, x11);
        asm.emit_n(InstId::B.with_cc(CondCode::NE), &[fail.as_operand()]);
        for &(r, m) in &X_MAGICS {
            mov64(&mut asm, x16, m);
            asm.cmp(x(r), x16);
            asm.emit_n(InstId::B.with_cc(CondCode::NE), &[fail.as_operand()]);
        }
        for &(r, m) in &D_MAGICS {
            mov64(&mut asm, x16, m);
            asm.fmov(x17, d(r));
            asm.cmp(x17, x16);
            asm.emit_n(InstId::B.with_cc(CondCode::NE), &[fail.as_operand()]);
        }
        asm.ldr(x4, ptr(sp, 144));
        asm.movz(x16, imm(0));
        asm.str(x16, ptr(x4, 0));
        asm.b(done);
        asm.bind_label(fail);
        asm.ldr(x4, ptr(sp, 144));
        asm.movz(x16, imm(1));
        asm.str(x16, ptr(x4, 0));
        asm.bind_label(done);
        asm.mov(x0, x10);
        for (i, &(r, _)) in D_MAGICS.iter().enumerate().rev() {
            asm.ldr(d(r), ptr(sp, (80 + i * 8) as i32));
        }
        for (i, &(r, _)) in X_MAGICS.iter().enumerate().rev() {
            asm.ldr(x(r), ptr(sp, (i * 8) as i32));
        }
        asm.add(sp, sp, imm(160));
        asm.ldp(x29, x30, ptr_post(sp, 16));
        asm.ret(x30);
        pool.allocate(buf.finish().unwrap().data(), None, None)
            .expect("wrap")
    };

    let args = [6u64, 5, 7, 11];
    let (eb, tbl) = (0usize, LibmTable::default());
    let rt = JitRuntime {
        eval_breaker_ptr: &eb,
        clean_eval_breaker: 0,
        libm_table: &tbl,
    };
    let (mut out_bits, mut bad) = (0u64, 99u64);
    // SAFETY: Wrapper obeys SysV ABI and both `jit` and `wrap` remain live.
    let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64, u64, *mut u64) -> i32 =
        unsafe { std::mem::transmute(wrap.rx_ptr()) };
    let st = f(
        args.as_ptr(),
        &rt,
        &mut out_bits,
        jit.rx_ptr() as u64,
        &mut bad,
    );
    assert_eq!(bad, 0, "callee-saved GPR or RSP clobbered across libm loop");
    assert_eq!(st, STATUS_OK);
    let exp = eval_reference(&g, &args.map(|v| Val::I64(v as i64)), 10_000)
        .unwrap()
        .unwrap_single();
    assert_eq!(out_bits, exp.to_bits());
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn build_cfg_graph(
    iops: Vec<BinaryOp>,
    fops: Vec<BinaryOp>,
    trips: i64,
    a: i64,
    b: i64,
    x: f64,
    y: f64,
) -> (PrimGraph, [Val; 4]) {
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::I64, ValType::F64, ValType::F64]);
    let e = g.entry;
    let (pa, pb, px, py) = (g.param(e, 0), g.param(e, 1), g.param(e, 2), g.param(e, 3));
    let z = g.const_i64(e, 0);
    let one = g.const_i64(e, 1);
    let n = g.const_i64(e, trips);
    let hdr = g.add_block();
    let then_b = g.add_block();
    let else_b = g.add_block();
    let latch = g.add_block();
    let exit = g.add_block();
    let (cnt, ia, fa) = (
        g.add_block_param(hdr, ValType::I64),
        g.add_block_param(hdr, ValType::I64),
        g.add_block_param(hdr, ValType::F64),
    );
    let (li, lf) = (
        g.add_block_param(latch, ValType::I64),
        g.add_block_param(latch, ValType::F64),
    );
    g.set_term(
        e,
        Terminator::Jump {
            target: hdr,
            args: vec![z, pa, px],
        },
    );
    let cond = g.compare(hdr, CmpPred::Lt, cnt, n);
    g.set_term(
        hdr,
        Terminator::BranchIf {
            cond,
            then_bb: then_b,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let mut iv = ia;
    for op in iops {
        iv = g.binary(then_b, op, iv, pb);
    }
    let mut fv = fa;
    for op in fops {
        fv = g.binary(then_b, op, fv, py);
    }
    let bc = g.compare(then_b, CmpPred::Gt, fv, px);
    g.set_term(
        then_b,
        Terminator::BranchIf {
            cond: bc,
            then_bb: latch,
            then_args: vec![iv, fv],
            else_bb: else_b,
            else_args: vec![],
        },
    );
    let sq = g.unary(else_b, UnaryOp::Math(Math1::Sqrt), fv);
    let ni = g.unary(else_b, UnaryOp::BitNot, iv);
    g.set_term(
        else_b,
        Terminator::Jump {
            target: latch,
            args: vec![ni, sq],
        },
    );
    let _ = g.safepoint(latch);
    let nc = g.binary(latch, BinaryOp::Add, cnt, one);
    g.set_term(
        latch,
        Terminator::Jump {
            target: hdr,
            args: vec![nc, li, lf],
        },
    );
    g.set_term(exit, Terminator::Return(fa));
    (g, [Val::I64(a), Val::I64(b), Val::F64(x), Val::F64(y)])
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn arb_cfg_graph() -> impl Strategy<Value = (PrimGraph, [Val; 4])> {
    let iop = prop_oneof![
        Just(BinaryOp::Add),
        Just(BinaryOp::Sub),
        Just(BinaryOp::Mul),
        Just(BinaryOp::FloorDiv),
        Just(BinaryOp::Mod),
        Just(BinaryOp::BitAnd),
        Just(BinaryOp::BitOr),
        Just(BinaryOp::BitXor),
        Just(BinaryOp::Shl),
        Just(BinaryOp::Shr),
    ];
    let fop = prop_oneof![
        Just(BinaryOp::Add),
        Just(BinaryOp::Sub),
        Just(BinaryOp::Mul),
        Just(BinaryOp::Div),
        Just(BinaryOp::FloorDiv),
        Just(BinaryOp::Mod),
        Just(BinaryOp::Math(Math2::Hypot)),
    ];
    let fval = prop_oneof![
        Just(-0.0_f64),
        Just(0.0),
        Just(-3.5),
        Just(2.5),
        Just(f64::NAN),
        Just(f64::INFINITY),
        (-100i16..100i16).prop_map(|x| f64::from(x) / 4.0),
    ];
    (
        prop::collection::vec(iop, 1..5),
        prop::collection::vec(fop, 1..5),
        1i64..6i64,
        prop_oneof![-20i64..20i64, any::<i8>().prop_map(i64::from)],
        prop_oneof![-20i64..20i64, any::<i8>().prop_map(i64::from)],
        fval.clone(),
        fval,
    )
        .prop_map(|(iops, fops, trips, a, b, x, y)| build_cfg_graph(iops, fops, trips, a, b, x, y))
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn check_opt_parity(
    mut graph: PrimGraph,
    args: [Val; 4],
    with_guard: bool,
) -> Result<(), TestCaseError> {
    if with_guard {
        let entry = graph.entry;
        let p0 = graph.blocks[entry].insts[0];
        let p1 = graph.blocks[entry].insts[1];
        let (v0, _) = graph.insts[p0].result.expect("param 0");
        let (v1, _) = graph.insts[p1].result.expect("param 1");
        let gc = graph.compare(entry, CmpPred::Ne, v0, v1);
        graph.guard(entry, gc, 42);
    }
    verify_graph(&graph).expect("verify orig");
    let orig_res = eval_reference(&graph, &args, 50_000);
    let mut opt = graph.clone();
    optimize_graph(&mut opt);
    verify_graph(&opt).expect("verify opt");
    let opt_res = eval_reference(&opt, &args, 50_000);
    match (&orig_res, &opt_res) {
        (Ok(a), Ok(b)) => {
            let (ea, eb) = (a.clone().unwrap_single(), b.clone().unwrap_single());
            let both_nan =
                matches!((ea, eb), (Val::F64(x), Val::F64(y)) if x.is_nan() && y.is_nan());
            prop_assert!(
                ea.bit_eq(eb) || both_nan,
                "opt mismatch orig={ea:?} ({:#x}) opt={eb:?} ({:#x})",
                ea.to_bits(),
                eb.to_bits()
            );
        }
        (Err(e1), Err(e2)) => prop_assert_eq!(e1, e2, "opt exit mismatch"),
        (l, r) => prop_assert!(false, "opt result kind mismatch orig={l:?} opt={r:?}"),
    }
    let host_art = compile_dual_host(&opt);
    let pool = CodePool::new();
    let unit = pool
        .allocate(host_art.code(), host_art.prologue_cfi().cloned(), None)
        .expect("seal opt");
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime {
        eval_breaker_ptr: &eb,
        clean_eval_breaker: 0,
        libm_table: &tbl,
    };
    let raw: Vec<u64> = args.iter().map(|v| v.to_bits()).collect();
    let mut out_bits = 0xDEAD_BEEF_CAFE_BABEu64;
    // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
    let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
        unsafe { std::mem::transmute(unit.rx_ptr()) };
    let st = f(raw.as_ptr(), &rt, &mut out_bits);
    match opt_res {
        Ok(val) => {
            let exp = val.unwrap_single();
            prop_assert_eq!(st, STATUS_OK);
            let got = Val::from_bits(exp.ty(), out_bits);
            let both_nan =
                matches!((exp, got), (Val::F64(x), Val::F64(y)) if x.is_nan() && y.is_nan());
            prop_assert!(
                got.bit_eq(exp) || both_nan,
                "host mismatch got={got:?} ({:#x}) exp={exp:?} ({:#x})",
                out_bits,
                exp.to_bits()
            );
        }
        // Pre-S8v2 ABI reports STATUS_DEOPT without reason; exact reason checked on orig vs opt above.
        Err(EvalExit::Deopt(_)) => prop_assert_eq!(st, STATUS_DEOPT),
        Err(other) => prop_assert!(false, "unexpected opt exit {other:?}"),
    }
    Ok(())
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
proptest! {
    #![proptest_config(ProptestConfig::with_cases(250))]
    #[test]
    fn random_cfg_diff_dual_isa((graph, args) in arb_cfg_graph()) {
        verify_graph(&graph).expect("verify_graph");
        let host_art = compile_dual_host(&graph);
        let pool = CodePool::new();
        let unit = pool.allocate(host_art.code(), host_art.prologue_cfi().cloned(), None).expect("seal");
        let eb = 0usize;
        let tbl = LibmTable::default();
        let rt = JitRuntime { eval_breaker_ptr: &eb, clean_eval_breaker: 0, libm_table: &tbl };
        let raw: Vec<u64> = args.iter().map(|v| v.to_bits()).collect();
        let mut out_bits = 0xDEAD_BEEF_CAFE_BABEu64;
        // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
        let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
            unsafe { std::mem::transmute(unit.rx_ptr()) };
        let st = f(raw.as_ptr(), &rt, &mut out_bits);
        match eval_reference(&graph, &args, 50_000) {
            Ok(val) => {
                let exp = val.unwrap_single();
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

    #[test]
    fn opt_compile_parity_dual_isa((graph, args) in arb_cfg_graph(), with_guard in any::<bool>()) {
        check_opt_parity(graph, args, with_guard)?;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn opt_pos_zero_loop_parity() {
    let (fg, fa) = build_cfg_graph(vec![BinaryOp::Add], vec![BinaryOp::Add], 1, 1, 2, 0.0, 0.0);
    check_opt_parity(fg, fa, false).expect(
        "fixed (iops=[Add], fops=[Add], trips=1, a=1, b=2, x=+0.0, y=+0.0, with_guard=false) opt parity",
    );
}

#[test]
fn pc_spans_exact_dual_isa() {
    let mut g = PrimGraph::new_i64(2);
    let e = g.entry;
    let a = g.param(e, 0);
    let b = g.param(e, 1);
    let cmp = g.compare(e, CmpPred::Lt, a, b);
    let cast = g.cast(e, ValType::I64, cmp);
    let one = g.const_i64(e, 1);
    let sum = g.binary(e, BinaryOp::Add, cast, one);
    g.set_term(e, Terminator::Return(sum));

    for arch in [TargetArch::X86_64, TargetArch::AArch64] {
        let art = compile_graph(&g, arch).expect("span graph compile");
        let spans = art.pc_spans();
        assert!(!spans.is_empty(), "{arch:?} spans must be non-empty");
        for window in spans.windows(2) {
            assert!(window[0].0 < window[0].1);
            assert!(window[0].1 <= window[1].0);
        }
        assert!(spans.iter().all(|&(start, end, _)| start < end));

        let add_off = art
            .disasm_with_offsets()
            .into_iter()
            .find_map(|(off, line)| {
                (off >= art.prologue_cfi().unwrap().prolog_end_offset
                    && (line.starts_with("add") || line.starts_with("adds")))
                .then_some(off)
            })
            .expect("binary add instruction");
        let span = spans
            .iter()
            .find(|&&(start, end, _)| start <= add_off && add_off < end)
            .expect("add must be attributed");
        assert_eq!(
            span.2,
            sum.as_u32(),
            "{arch:?} add attributed to wrong node"
        );
        assert_ne!(span.2, cast.as_u32(), "zero-byte cast must not own add");

        let prolog_end = art.prologue_cfi().unwrap().prolog_end_offset;
        assert!(spans.iter().all(|&(start, _, _)| start >= prolog_end));
        assert!(
            art.disasm_with_offsets()
                .iter()
                .filter(|(off, _)| *off < prolog_end)
                .all(|(off, _)| !spans
                    .iter()
                    .any(|&(start, end, _)| start <= *off && *off < end))
        );
    }
}
#[test]
fn compiled_artifact_telemetry_dual_isa() {
    use iced_x86::{Decoder, DecoderOptions};

    // Tiny 2-arg leaf: zero register pressure -> zero spill slots.
    let mut leaf = PrimGraph::new_i64(2);
    let e = leaf.entry;
    let a = leaf.param(e, 0);
    let b = leaf.param(e, 1);
    let sum = leaf.binary(e, BinaryOp::Add, a, b);
    leaf.set_term(e, Terminator::Return(sum));

    // High-register-pressure multi-block loop (24 live i64 values > x86_64/aarch64 GPRs).
    let mut heavy = PrimGraph::new_i64(1);
    let he = heavy.entry;
    let steps = heavy.param(he, 0);
    let zero = heavy.const_i64(he, 0);
    let one = heavy.const_i64(he, 1);
    let init: Vec<_> = (0..24i64)
        .map(|k| heavy.const_i64(he, (k + 1) * 7))
        .collect();
    let hdr = heavy.add_block();
    let body = heavy.add_block();
    let exit = heavy.add_block();
    let cnt = heavy.add_block_param(hdr, ValType::I64);
    let state: Vec<_> = (0..24)
        .map(|_| heavy.add_block_param(hdr, ValType::I64))
        .collect();
    let mut e_args = vec![zero];
    e_args.extend(init);
    heavy.set_term(
        he,
        Terminator::Jump {
            target: hdr,
            args: e_args,
        },
    );
    let cond = heavy.compare(hdr, CmpPred::Lt, cnt, steps);
    heavy.set_term(
        hdr,
        Terminator::BranchIf {
            cond,
            then_bb: body,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let next_cnt = heavy.binary(body, BinaryOp::Add, cnt, one);
    let mut b_args = vec![next_cnt];
    for i in 0..24 {
        let mixed = heavy.binary(body, BinaryOp::Add, state[i], state[(i + 1) % 24]);
        b_args.push(mixed);
    }
    heavy.set_term(
        body,
        Terminator::Jump {
            target: hdr,
            args: b_args,
        },
    );
    let acc = state
        .iter()
        .copied()
        .reduce(|x, y| heavy.binary(exit, BinaryOp::Add, x, y))
        .unwrap();
    heavy.set_term(exit, Terminator::Return(acc));

    // Two sequential non-overlapping 24-live waves reusing the same spill slots.
    let build_waves = |waves: usize| {
        let mut g = PrimGraph::new_i64(2);
        let e = g.entry;
        let mut acc = g.param(e, 0);
        let step = g.param(e, 1);
        for w in 0..waves {
            let mut live = Vec::with_capacity(24);
            for k in 0..24i64 {
                let c = g.const_i64(e, (w as i64) * 31 + k + 1);
                let v = g.binary(e, BinaryOp::Add, acc, c);
                live.push(g.binary(e, BinaryOp::BitXor, v, step));
            }
            acc = live
                .into_iter()
                .reduce(|x, y| g.binary(e, BinaryOp::Add, x, y))
                .unwrap();
        }
        g.set_term(e, Terminator::Return(acc));
        g
    };
    let one_wave = build_waves(1);
    let two_waves = build_waves(2);

    let check_locs = |arch: TargetArch, g: &PrimGraph, art: &v16_codegen::CompiledArtifact| {
        let cfi = art.prologue_cfi().expect("cfi");
        assert!(art.frame_bytes() > 0, "{arch:?} frame_bytes must be > 0");
        assert_eq!(
            art.frame_bytes(),
            cfi.frame_size,
            "{arch:?} frame_bytes must match PrologueCfi::frame_size"
        );
        match arch {
            TargetArch::X86_64 => assert_eq!(
                (art.frame_bytes() + 8) % 16,
                0,
                "x86_64 frame_bytes {} + 8B return addr not 16-byte aligned",
                art.frame_bytes()
            ),
            TargetArch::AArch64 => assert_eq!(
                art.frame_bytes() % 16,
                0,
                "aarch64 frame_bytes {} not 16-byte aligned",
                art.frame_bytes()
            ),
        }
        let locs = art.pc_locs();
        assert!(!locs.is_empty(), "{arch:?} pc_locs must be non-empty");
        assert!(
            locs.len() <= g.insts.len(),
            "{arch:?} pc_locs {} exceeds PrimOp count {}",
            locs.len(),
            g.insts.len()
        );
        let prolog_end = cfi.prolog_end_offset;
        let code_len = art.code().len() as u32;
        for w in locs.windows(2) {
            assert!(
                w[0].0 < w[1].0,
                "{arch:?} pc_locs not strictly monotonic: {:?} >= {:?}",
                w[0],
                w[1]
            );
        }
        let x86_ips: Vec<u32> = if arch == TargetArch::X86_64 {
            let mut dec = Decoder::with_ip(64, art.code(), 0, DecoderOptions::NONE);
            let mut ips = Vec::new();
            while dec.can_decode() {
                ips.push(dec.decode().ip() as u32);
            }
            ips
        } else {
            Vec::new()
        };
        for &(off, node) in locs {
            assert!(
                off >= prolog_end && off < code_len,
                "{arch:?} pc_loc offset {off} out of [{prolog_end}, {code_len})"
            );
            assert!(
                (node as usize) < g.insts.len(),
                "{arch:?} node_idx {node} out of bounds (insts={})",
                g.insts.len()
            );
            match arch {
                TargetArch::X86_64 => assert!(
                    x86_ips.binary_search(&off).is_ok(),
                    "x86_64 pc_loc offset {off:#x} not on instruction boundary"
                ),
                TargetArch::AArch64 => {
                    assert_eq!(
                        off % 4,
                        0,
                        "aarch64 pc_loc offset {off:#x} not 4-byte aligned"
                    )
                }
            }
        }
    };

    for arch in [TargetArch::X86_64, TargetArch::AArch64] {
        let leaf_art = compile_graph(&leaf, arch).expect("compile leaf");
        check_locs(arch, &leaf, &leaf_art);
        assert_eq!(
            leaf_art.pc_locs().len(),
            leaf.insts.len(),
            "{arch:?} leaf has no foldable constants so one pc_loc per PrimOp"
        );
        let expected_leaf_frame = match arch {
            TargetArch::X86_64 => 40,
            TargetArch::AArch64 => 48,
        };
        assert_eq!(
            leaf_art.frame_bytes(),
            expected_leaf_frame,
            "{arch:?} exact leaf frame_bytes mismatch"
        );
        assert_eq!(
            leaf_art.spilled_vregs(),
            0,
            "{arch:?} tiny leaf should not spill"
        );

        let heavy_art = compile_graph(&heavy, arch).expect("compile heavy");
        check_locs(arch, &heavy, &heavy_art);
        assert!(
            heavy_art.spilled_vregs() > 0,
            "{arch:?} 16-live graph must spill"
        );
        assert!(
            heavy_art.frame_bytes() > leaf_art.frame_bytes(),
            "{arch:?} spilling frame {} should exceed leaf frame {}",
            heavy_art.frame_bytes(),
            leaf_art.frame_bytes()
        );

        let w1 = compile_graph(&one_wave, arch).expect("compile one_wave");
        let w2 = compile_graph(&two_waves, arch).expect("compile two_waves");
        check_locs(arch, &one_wave, &w1);
        check_locs(arch, &two_waves, &w2);
        assert!(w1.spilled_vregs() > 0, "{arch:?} one_wave must spill");
        assert!(
            w2.spilled_vregs() > w1.spilled_vregs(),
            "{arch:?} two non-overlapping waves must count distinct spilled vregs even under slot reuse: w1={}, w2={}",
            w1.spilled_vregs(),
            w2.spilled_vregs()
        );
    }

    // Backwards-compatible `CompiledArtifact::seal` preserves frame_bytes with default telemetry.
    let x86_leaf = compile_graph(&leaf, TargetArch::X86_64).expect("x86 leaf");
    let resealed = v16_codegen::CompiledArtifact::seal::<v16_codegen::X86_64>(
        x86_leaf.code().to_vec(),
        x86_leaf.prologue_cfi().cloned(),
    )
    .expect("reseal");
    assert_eq!(resealed.frame_bytes(), x86_leaf.frame_bytes());
    assert_eq!(resealed.spilled_vregs(), 0);
    assert!(resealed.pc_locs().is_empty());
}

/// Cross-platform class detector catching silent `asmkit` immediate drops or mis-encodings on
/// AArch64 (`mov(x16, imm(-1))` emitted 0 bytes in `asmkit-rs 0.9.0`) directly from `x86_64` CI.
#[test]
fn aarch64_imm_materialization_oracle() {
    fn parse_a64_u64(tok: &str) -> u64 {
        let s = tok.trim().trim_start_matches('#');
        if let Some(neg) = s.strip_prefix("-0x") {
            u64::from_str_radix(neg, 16)
                .expect("neg hex")
                .wrapping_neg()
        } else if let Some(hex) = s.strip_prefix("0x") {
            u64::from_str_radix(hex, 16).expect("hex")
        } else if let Some(neg) = s.strip_prefix('-') {
            neg.parse::<u64>().expect("neg dec").wrapping_neg()
        } else {
            s.parse::<u64>().expect("dec")
        }
    }

    let mut cases: Vec<u64> = vec![
        0,
        1,
        2,
        (-1i64) as u64,
        (-2i64) as u64,
        i64::MIN as u64,
        i64::MAX as u64,
        0xFFFF,
        0x1_0000,
        0xFFFF_0000,
        0xFFFF_FFFF,
        0x0001_0000_0000,
        0xFFFF_0000_FFFF_FFFF,
        0xFFFF_FFFF_0000_FFFF,
        0x1234_5678_9ABC_DEF0,
        (-0.0f64).to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        f64::NAN.to_bits(),
        (-9_223_372_036_854_775_808.0f64).to_bits(),
        9_223_372_036_854_775_808.0f64.to_bits(),
    ];
    let lanes = [0x0000u64, 0xFFFF, 0x1234];
    for &l0 in &lanes {
        for &l1 in &lanes {
            for &l2 in &lanes {
                for &l3 in &lanes {
                    cases.push(l0 | (l1 << 16) | (l2 << 32) | (l3 << 48));
                }
            }
        }
    }

    for expected in cases {
        let mut g = PrimGraph::new_i64(0);
        let c = g.const_i64(g.entry, expected as i64);
        g.set_term(g.entry, Terminator::Return(c));
        let art = compile_graph(&g, TargetArch::AArch64).expect("compile aarch64 const");
        let mut target_reg: Option<String> = None;
        let mut mat_val = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut saw_imm = false;
        let mut stored_reg = false;
        for line in art.disasm() {
            let trimmed = line.trim();
            let Some((mnem, ops_raw)) = trimmed.split_once(char::is_whitespace) else {
                continue;
            };
            let ops: Vec<&str> = ops_raw.split(',').map(str::trim).collect();
            if mnem == "str"
                && let Some(ref reg) = target_reg
                && ops.first().copied() == Some(reg.as_str())
                && ops.get(1).copied() == Some("[x17]")
            {
                stored_reg = true;
                break;
            }
            if matches!(mnem, "mov" | "movz" | "movn" | "movk")
                && let Some(dst) = ops.first().copied()
                && (dst.starts_with('x') || dst.starts_with('w'))
                && ops.get(1).is_some_and(|s| s.starts_with('#'))
            {
                let is_w = dst.starts_with('w');
                let canon_dst = format!("x{}", &dst[1..]);
                let imm_v = parse_a64_u64(ops[1]);
                let shift = ops
                    .get(2)
                    .and_then(|s| s.strip_prefix("lsl "))
                    .map_or(0u32, |s| parse_a64_u64(s) as u32);
                match mnem {
                    "mov" => {
                        target_reg = Some(canon_dst);
                        mat_val = if is_w { imm_v & 0xFFFF_FFFF } else { imm_v };
                        saw_imm = true;
                    }
                    "movz" => {
                        target_reg = Some(canon_dst);
                        let raw = imm_v << shift;
                        mat_val = if is_w { raw & 0xFFFF_FFFF } else { raw };
                        saw_imm = true;
                    }
                    "movn" => {
                        target_reg = Some(canon_dst);
                        let raw = !(imm_v << shift);
                        mat_val = if is_w { raw & 0xFFFF_FFFF } else { raw };
                        saw_imm = true;
                    }
                    "movk" if target_reg.as_deref() == Some(canon_dst.as_str()) => {
                        let raw = (mat_val & !(0xFFFFu64 << shift)) | ((imm_v & 0xFFFF) << shift);
                        mat_val = if is_w { raw & 0xFFFF_FFFF } else { raw };
                        saw_imm = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(
            saw_imm && stored_reg,
            "AArch64 immediate load/store missing for {expected:#018x}: {:?}",
            art.disasm()
        );
        assert_eq!(
            mat_val,
            expected,
            "AArch64 materialized {mat_val:#018x} instead of {expected:#018x}: {:?}",
            art.disasm()
        );
    }
}

/// Direct negative regression suite proving `CompiledArtifact::seal` (`decode_verify`) and lazy
/// `disassemble` enforce the exact same zero-INVALID / zero-NOP / full-consumption contract on
/// both `x86_64` and `aarch64`.
#[test]
fn seal_rejects_nop_and_truncated() {
    use v16_codegen::{AArch64, CompiledArtifact, TargetIsa, X86_64};

    // Empty code must fail on both targets.
    assert!(CompiledArtifact::seal::<X86_64>(Vec::new(), None).is_err());
    assert!(CompiledArtifact::seal::<AArch64>(Vec::new(), None).is_err());

    // Valid minimal `ret` seals cleanly and lazily disassembles to `ret`.
    let x86_ret = CompiledArtifact::seal::<X86_64>(vec![0xC3], None).expect("x86 ret seals");
    assert_eq!(x86_ret.disasm(), &["ret"]);
    let a64_ret_bytes = 0xD65F_03C0u32.to_le_bytes().to_vec();
    let a64_ret = CompiledArtifact::seal::<AArch64>(a64_ret_bytes, None).expect("a64 ret seals");
    assert_eq!(a64_ret.disasm(), &["ret"]);

    // x86_64 negative cases: invalid 64-bit opcode, 1B NOP, 5B multi-byte NOP, FNOP, valid+NOP,
    // and truncated `mov rax, imm64`.
    let x86_bad: &[(&str, &[u8])] = &[
        ("invalid_push_es_in_64bit", &[0x06]),
        ("invalid_evex_prefix", &[0x62, 0x00]),
        ("single_byte_nop", &[0x90]),
        ("multi_byte_nop", &[0x0F, 0x1F, 0x44, 0x00, 0x00]),
        ("x87_fnop", &[0xD9, 0xD0]),
        ("ret_then_nop", &[0xC3, 0x90]),
        ("truncated_movabs_imm64", &[0x48, 0xB8, 0x01, 0x02]),
    ];
    for &(label, bytes) in x86_bad {
        let seal_err = CompiledArtifact::seal::<X86_64>(bytes.to_vec(), None);
        let dis_err = X86_64::disassemble(bytes);
        assert!(seal_err.is_err(), "x86 seal accepted {label}: {bytes:02x?}");
        assert!(
            dis_err.is_err(),
            "x86 disasm accepted {label}: {bytes:02x?}"
        );
    }

    // aarch64 negative cases: unaligned lengths (1/3/5 bytes), invalid encodings, NOP, and ret+NOP.
    let mut ret_then_nop = 0xD65F_03C0u32.to_le_bytes().to_vec();
    ret_then_nop.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
    let a64_bad: &[(&str, Vec<u8>)] = &[
        ("unaligned_1b", vec![0xC0]),
        ("unaligned_3b", vec![0xC0, 0x03, 0x5F]),
        ("unaligned_5b", vec![0xC0, 0x03, 0x5F, 0xD6, 0x00]),
        ("invalid_all_ones", 0xFFFF_FFFFu32.to_le_bytes().to_vec()),
        ("invalid_unallocated", 0x0001_0000u32.to_le_bytes().to_vec()),
        ("nop", 0xD503_201Fu32.to_le_bytes().to_vec()),
        ("ret_then_nop", ret_then_nop),
    ];
    for (label, bytes) in a64_bad {
        let seal_err = CompiledArtifact::seal::<AArch64>(bytes.clone(), None);
        let dis_err = AArch64::disassemble(bytes);
        assert!(seal_err.is_err(), "a64 seal accepted {label}: {bytes:02x?}");
        assert!(
            dis_err.is_err(),
            "a64 disasm accepted {label}: {bytes:02x?}"
        );
    }
}

/// Regression class detector for `fold_i64_imm` compare operand flip (materialized AND fused)
/// across all 6 predicates, LHS vs RHS constant positions, and ISA immediate boundaries.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn cmp_const_fold_edges_dual_isa() {
    let preds = [
        CmpPred::Eq,
        CmpPred::Ne,
        CmpPred::Lt,
        CmpPred::Le,
        CmpPred::Gt,
        CmpPred::Ge,
    ];
    let consts = [
        i64::from(i32::MIN),
        -4096,
        -4095,
        -1,
        0,
        1,
        4095,
        4096,
        i64::from(i32::MAX),
    ];
    for pred in preds {
        for &c in &consts {
            let probes = [
                c.saturating_sub(1),
                c,
                c.saturating_add(1),
                i64::MIN,
                i64::MAX,
            ];
            for const_on_lhs in [false, true] {
                // Materialized Compare (Return(cond)).
                let mut gm = PrimGraph::new_i64(1);
                let em = gm.entry;
                let x = gm.param(em, 0);
                let cv = gm.const_i64(em, c);
                let cond = if const_on_lhs {
                    gm.compare(em, pred, cv, x)
                } else {
                    gm.compare(em, pred, x, cv)
                };
                gm.set_term(em, Terminator::Return(cond));
                for p in probes {
                    assert_matches_ref(&gm, &[Val::I64(p)], 100);
                }

                // Fused BranchIf(cond).
                let mut gf = PrimGraph::new_i64(1);
                let ef = gf.entry;
                let fx = gf.param(ef, 0);
                let fcv = gf.const_i64(ef, c);
                let fcond = if const_on_lhs {
                    gf.compare(ef, pred, fcv, fx)
                } else {
                    gf.compare(ef, pred, fx, fcv)
                };
                let tb = gf.add_block();
                let eb = gf.add_block();
                let one = gf.const_i64(tb, 1);
                let zero = gf.const_i64(eb, 0);
                gf.set_term(
                    ef,
                    Terminator::BranchIf {
                        cond: fcond,
                        then_bb: tb,
                        then_args: vec![],
                        else_bb: eb,
                        else_args: vec![],
                    },
                );
                gf.set_term(tb, Terminator::Return(one));
                gf.set_term(eb, Terminator::Return(zero));
                for p in probes {
                    assert_matches_ref(&gf, &[Val::I64(p)], 100);
                }
            }
        }
    }
}

/// Regression class detector for `compute_layout` pure-jump cycles and ascending/descending chains.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn layout_jump_cycles_dual_isa() {
    // 1. Exact 5-block cycle: b0 -> branch(c, b1, b4); b1 -> b2; b2 -> b3; b3 -> b2; b4 -> ret 0.
    let mut g = PrimGraph::new_i64(1);
    let b0 = g.entry;
    let p = g.param(b0, 0);
    let z = g.const_i64(b0, 0);
    let b1 = g.add_block();
    let b2 = g.add_block();
    let b3 = g.add_block();
    let b4 = g.add_block();
    let cond = g.compare(b0, CmpPred::Ne, p, z);
    g.set_term(
        b0,
        Terminator::BranchIf {
            cond,
            then_bb: b1,
            then_args: vec![],
            else_bb: b4,
            else_args: vec![],
        },
    );
    g.set_term(
        b1,
        Terminator::Jump {
            target: b2,
            args: vec![],
        },
    );
    g.set_term(
        b2,
        Terminator::Jump {
            target: b3,
            args: vec![],
        },
    );
    g.set_term(
        b3,
        Terminator::Jump {
            target: b2,
            args: vec![],
        },
    );
    g.set_term(b4, Terminator::Return(z));
    verify_graph(&g).expect("verify 5-block cycle");
    assert_matches_ref(&g, &[Val::I64(0)], 100);

    // 2. Ascending chain b1 -> b2 -> b3 -> b4 and descending chain b3 -> b2 -> b1 -> b4.
    for ascending in [true, false] {
        let mut gc = PrimGraph::new_i64(1);
        let e = gc.entry;
        let p = gc.param(e, 0);
        let b1 = gc.add_block();
        let b2 = gc.add_block();
        let b3 = gc.add_block();
        let b4 = gc.add_block();
        let (first, second, third) = if ascending {
            (b1, b2, b3)
        } else {
            (b3, b2, b1)
        };
        let z = gc.const_i64(e, 0);
        let cond = gc.compare(e, CmpPred::Gt, p, z);
        gc.set_term(
            e,
            Terminator::BranchIf {
                cond,
                then_bb: first,
                then_args: vec![],
                else_bb: b4,
                else_args: vec![],
            },
        );
        gc.set_term(
            first,
            Terminator::Jump {
                target: second,
                args: vec![],
            },
        );
        gc.set_term(
            second,
            Terminator::Jump {
                target: third,
                args: vec![],
            },
        );
        gc.set_term(
            third,
            Terminator::Jump {
                target: b4,
                args: vec![],
            },
        );
        gc.set_term(b4, Terminator::Return(p));
        verify_graph(&gc).expect("verify chain");
        assert_matches_ref(&gc, &[Val::I64(42)], 100);
        assert_matches_ref(&gc, &[Val::I64(-7)], 100);
    }

    // 3. 1-block self-loop and 2-block pure-jump cycle compile cleanly on both ISAs.
    for cycle_len in [1usize, 2] {
        let mut gy = PrimGraph::new_i64(1);
        let e = gy.entry;
        let p = gy.param(e, 0);
        let z = gy.const_i64(e, 0);
        let exit = gy.add_block();
        let nodes: Vec<_> = (0..cycle_len).map(|_| gy.add_block()).collect();
        let cond = gy.compare(e, CmpPred::Ne, p, z);
        gy.set_term(
            e,
            Terminator::BranchIf {
                cond,
                then_bb: nodes[0],
                then_args: vec![],
                else_bb: exit,
                else_args: vec![],
            },
        );
        for i in 0..cycle_len {
            gy.set_term(
                nodes[i],
                Terminator::Jump {
                    target: nodes[(i + 1) % cycle_len],
                    args: vec![],
                },
            );
        }
        gy.set_term(exit, Terminator::Return(z));
        verify_graph(&gy).expect("verify small cycle");
        assert_matches_ref(&gy, &[Val::I64(0)], 100);
    }

    // 4. Same-target BranchIf(c, join, join) -> downstream return exercises post-split RPO.
    let mut gs = PrimGraph::new_i64(2);
    let es = gs.entry;
    let p0 = gs.param(es, 0);
    let p1 = gs.param(es, 1);
    let join = gs.add_block();
    let jv = gs.add_block_param(join, ValType::I64);
    let exit = gs.add_block();
    let c = gs.compare(es, CmpPred::Gt, p0, p1);
    gs.set_term(
        es,
        Terminator::BranchIf {
            cond: c,
            then_bb: join,
            then_args: vec![p0],
            else_bb: join,
            else_args: vec![p1],
        },
    );
    gs.set_term(
        join,
        Terminator::Jump {
            target: exit,
            args: vec![],
        },
    );
    gs.set_term(exit, Terminator::Return(jv));
    verify_graph(&gs).expect("verify same-target join");
    assert_matches_ref(&gs, &[Val::I64(9), Val::I64(2)], 100);
    assert_matches_ref(&gs, &[Val::I64(2), Val::I64(9)], 100);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn run_host_multi(g: &PrimGraph, args: &[Val], out_len: usize) -> (i32, Vec<u64>) {
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime {
        eval_breaker_ptr: &eb,
        clean_eval_breaker: 0,
        libm_table: &tbl,
    };
    let host_art = compile_dual_host(g);
    let pool = CodePool::new();
    let unit = pool
        .allocate(host_art.code(), host_art.prologue_cfi().cloned(), None)
        .expect("seal");
    let raw_args: Vec<u64> = args.iter().map(|v| v.to_bits()).collect();
    let mut out_bits = vec![0xDEAD_BEEF_CAFE_BABEu64; out_len];
    // SAFETY: `unit` remains live and compiled code obeys the declared C ABI.
    let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
        unsafe { std::mem::transmute(unit.rx_ptr()) };
    let st = f(raw_args.as_ptr(), &rt, out_bits.as_mut_ptr());
    (st, out_bits)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn exp_copysign_tuple_ret_dual_isa() {
    // Exhaustive dual-ISA verification of all 27 unary and 4 binary stdlib `math.*` ops.
    let math1_vals = [
        f64::NEG_INFINITY,
        -710.5,
        -710.475_860_073_943_9,
        -2.0,
        -1.0,
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.0,
        2.0,
        709.782_712_893_384,
        f64::from_bits(0x4086_2E42_FEFA_39F0),
        710.475_860_073_943_9,
        710.475_860_073_944,
        f64::from_bits(0x408F_FFFF_FFFF_FFFF),
        1024.0,
        f64::INFINITY,
        f64::NAN,
    ];
    for &m1 in Math1::ALL {
        let mut g = PrimGraph::new(vec![ValType::F64]);
        let x = g.param(g.entry, 0);
        let r = g.unary(g.entry, UnaryOp::Math(m1), x);
        g.set_term(g.entry, Terminator::Return(r));
        for x in math1_vals {
            assert_matches_ref(&g, &[Val::F64(x)], 32);
        }
        // Class detector: every unary math op must accept NaN natively (STATUS_OK, NaN result).
        let (st, bits) = run_host_multi(&g, &[Val::F64(f64::NAN)], 1);
        assert_eq!(st, STATUS_OK, "Math1::{m1:?}(NaN) deopted (status={st})");
        assert!(
            f64::from_bits(bits[0]).is_nan(),
            "Math1::{m1:?}(NaN) returned non-NaN {:#x}",
            bits[0]
        );
    }
    let math2_pairs = [
        (0.0, -1.0),
        (1.0, -0.0),
        (-0.0, -3.0),
        (-0.0, f64::NEG_INFINITY),
        (0.0, f64::NEG_INFINITY),
        (-2.0, 0.5),
        (-2.0, 2.0),
        (-2.0, -1.0),
        (-1.0, f64::INFINITY),
        (1.0, f64::NAN),
        (f64::NAN, 0.0),
        (1e308, 2.0),
        (f64::NAN, -1.0),
        (-f64::NAN, 1.0),
        (3.0, 4.0),
    ];
    for &m2 in Math2::ALL {
        let mut g = PrimGraph::new(vec![ValType::F64, ValType::F64]);
        let (a, b) = (g.param(g.entry, 0), g.param(g.entry, 1));
        let r = g.binary(g.entry, BinaryOp::Math(m2), a, b);
        g.set_term(g.entry, Terminator::Return(r));
        for (a, b) in math2_pairs {
            assert_matches_ref(&g, &[Val::F64(a), Val::F64(b)], 32);
        }
    }

    // ReturnTuple(3), ReturnTuple(4), and spilled ReturnTuple(10) via dual-ISA compile + host run.
    let mut t3 = PrimGraph::new(vec![ValType::I64, ValType::F64, ValType::Bool]);
    let (p0, p1, p2) = (
        t3.param(t3.entry, 0),
        t3.param(t3.entry, 1),
        t3.param(t3.entry, 2),
    );
    t3.set_term(t3.entry, Terminator::ReturnTuple(Box::new([p0, p1, p2])));
    let t3_args = [Val::I64(-9), Val::F64(-0.0), Val::Bool(true)];
    let (st3, out3) = run_host_multi(&t3, &t3_args, 3);
    assert_eq!(st3, STATUS_OK);
    for (i, a) in t3_args.iter().enumerate() {
        assert!(Val::from_bits(a.ty(), out3[i]).bit_eq(*a));
    }

    let mut t4 = PrimGraph::new(vec![
        ValType::F64,
        ValType::F64,
        ValType::Bool,
        ValType::I64,
    ]);
    let q: Vec<_> = (0..4).map(|i| t4.param(t4.entry, i)).collect();
    let cs_q = t4.binary(t4.entry, BinaryOp::Math(Math2::Copysign), q[0], q[1]);
    t4.set_term(
        t4.entry,
        Terminator::ReturnTuple(Box::new([q[0], cs_q, q[2], q[3]])),
    );
    let t4_args = [
        Val::F64(1.0),
        Val::F64(-0.0),
        Val::Bool(false),
        Val::I64(42),
    ];
    let (st4, out4) = run_host_multi(&t4, &t4_args, 4);
    assert_eq!(st4, STATUS_OK);
    assert!(Val::from_bits(ValType::F64, out4[0]).bit_eq(Val::F64(1.0)));
    assert!(Val::from_bits(ValType::F64, out4[1]).bit_eq(Val::F64(-1.0)));
    assert!(Val::from_bits(ValType::Bool, out4[2]).bit_eq(Val::Bool(false)));
    assert!(Val::from_bits(ValType::I64, out4[3]).bit_eq(Val::I64(42)));

    // 10-element tuple mixing i64/f64 with high live count exercises >8 output and any_use spills.
    let mut t10 = PrimGraph::new_i64(2);
    let (a, b) = (t10.param(t10.entry, 0), t10.param(t10.entry, 1));
    let mut elems = Vec::new();
    for k in 0..10i64 {
        let c = t10.const_i64(t10.entry, k + 1);
        let s = t10.binary(t10.entry, BinaryOp::Add, a, c);
        elems.push(t10.binary(t10.entry, BinaryOp::Add, s, b));
    }
    t10.set_term(t10.entry, Terminator::ReturnTuple(elems.into_boxed_slice()));
    let t10_args = [Val::I64(100), Val::I64(5)];
    let (st10, out10) = run_host_multi(&t10, &t10_args, 10);
    assert_eq!(st10, STATUS_OK);
    for (k, &bits) in out10.iter().enumerate() {
        assert_eq!(bits as i64, 105 + k as i64 + 1);
    }
}

#[test]
fn post_opt_sqrt_still_guarded() {
    let mut g = PrimGraph::new(vec![ValType::F64]);
    let (e, x) = (g.entry, g.param(g.entry, 0));
    g.set_term(e, Terminator::Return(x));
    v16_ir::optimize_graph(&mut g);
    assert!(g.domain_guards_lowered());
    let s = g.unary(e, UnaryOp::Math(Math1::Sqrt), x);
    g.set_term(e, Terminator::Return(s));
    assert!(!g.domain_guards_lowered());
    let _ = compile_graph(&g, TargetArch::AArch64).expect("a64 post-opt sqrt");
    let _ = compile_graph(&g, TargetArch::X86_64).expect("x86 post-opt sqrt");
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        assert_matches_ref(&g, &[Val::F64(-1.0)], 16);
        assert_matches_ref(&g, &[Val::F64(4.0)], 16);
    }

    // Direct in-place mutation of a sealed guarded instruction must break the seal and drop old guards.
    let mut g2 = PrimGraph::new(vec![ValType::F64]);
    let (e2, x2) = (g2.entry, g2.param(g2.entry, 0));
    let two = g2.const_f64(e2, 2.0);
    let not_two = g2.compare(e2, CmpPred::Ne, x2, two);
    g2.guard(e2, not_two, 7);
    let n2 = g2.unary(e2, UnaryOp::Math(Math1::Sin), x2);
    g2.set_term(e2, Terminator::Return(n2));
    v16_ir::optimize_graph(&mut g2);
    assert!(g2.domain_guards_lowered());
    let sin_id = g2
        .insts
        .iter()
        .find_map(|(id, inst)| {
            matches!(
                inst.op,
                PrimOp::Unary {
                    op: UnaryOp::Math(Math1::Sin),
                    ..
                }
            )
            .then_some(id)
        })
        .expect("sin inst");
    g2.insts[sin_id].op = PrimOp::Unary {
        op: UnaryOp::Math(Math1::Sqrt),
        val: x2,
    };
    assert!(!g2.domain_guards_lowered());
    let _ = compile_graph(&g2, TargetArch::AArch64).expect("a64 mutated sqrt");
    let _ = compile_graph(&g2, TargetArch::X86_64).expect("x86 mutated sqrt");
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let eb = 0usize;
        let tbl = LibmTable::default();
        let rt = JitRuntime {
            eval_breaker_ptr: &eb,
            clean_eval_breaker: 0,
            libm_table: &tbl,
        };
        assert_matches_ref(&g2, &[Val::F64(-1.0)], 16);
        assert_matches_ref(&g2, &[Val::F64(4.0)], 16);
        let (st_inf, bits_inf) = run_host(&g2, &[Val::F64(f64::INFINITY)], &rt);
        assert_eq!(
            (st_inf, f64::from_bits(bits_inf)),
            (STATUS_OK, f64::INFINITY),
            "mutated sin->sqrt must drop old sin finite guard"
        );
        let (st_user, _) = run_host(&g2, &[Val::F64(2.0)], &rt);
        assert_eq!(st_user, STATUS_DEOPT, "user guard on 2.0 must survive");
    }
}

#[test]
fn dead_const_keeps_div_guard() {
    for op in [BinaryOp::FloorDiv, BinaryOp::Mod] {
        for replace_rhs in [true, false] {
            let mut g = PrimGraph::new_i64(2);
            let (e, p0) = (g.entry, g.param(g.entry, 0));
            let two = g.const_i64(e, 2);
            let (lhs, rhs) = if replace_rhs { (p0, two) } else { (two, p0) };
            let q = g.binary(e, op, lhs, rhs);
            g.set_term(e, Terminator::Return(q));
            // Replace the live constant instruction in-block with a Param reusing `two`'s ValueId.
            let param_iid = g.insts.push(v16_ir::Inst {
                op: PrimOp::Param { index: 1 },
                result: Some((two, ValType::I64)),
            });
            g.blocks[e].insts[1] = param_iid;
            let _ = compile_graph(&g, TargetArch::AArch64).unwrap_or_else(|e| {
                panic!("{op:?} replace_rhs={replace_rhs} aarch64 compile failed: {e:?}")
            });
            let _ = compile_graph(&g, TargetArch::X86_64).unwrap_or_else(|e| {
                panic!("{op:?} replace_rhs={replace_rhs} x86_64 compile failed: {e:?}")
            });
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            {
                let eb = 0usize;
                let tbl = LibmTable::default();
                let rt = JitRuntime {
                    eval_breaker_ptr: &eb,
                    clean_eval_breaker: 0,
                    libm_table: &tbl,
                };
                let args_for = |a: i64, b: i64| {
                    if replace_rhs {
                        [Val::I64(a), Val::I64(b)]
                    } else {
                        [Val::I64(b), Val::I64(a)]
                    }
                };
                for (a, b) in [(i64::MIN, -1i64), (i64::MIN, 0)] {
                    let st = run_host(&g, &args_for(a, b), &rt).0;
                    assert_eq!(
                        st, STATUS_DEOPT,
                        "{op:?} replace_rhs={replace_rhs} ({a}, {b}) expected STATUS_DEOPT, got {st}"
                    );
                }
                for (a, b) in [(i64::MIN, 2i64), (2, -1)] {
                    let pair = args_for(a, b);
                    let (st, got) = run_host(&g, &pair, &rt);
                    let exp = eval_reference(&g, &pair, 16)
                        .unwrap_or_else(|ex| {
                            panic!("{op:?} replace_rhs={replace_rhs} ({a}, {b}) ref exit {ex:?}")
                        })
                        .unwrap_single()
                        .to_bits();
                    assert_eq!(
                        st, STATUS_OK,
                        "{op:?} replace_rhs={replace_rhs} ({a}, {b}) expected STATUS_OK, got {st}"
                    );
                    assert_eq!(
                        got, exp,
                        "{op:?} replace_rhs={replace_rhs} ({a}, {b}) got {got:#x}, exp {exp:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn hoist_folded_div_overflow_deopt() {
    for use_fwd in [false, true] {
        let mut g = PrimGraph::new_i64(2);
        let (e, n, y) = (g.entry, g.param(g.entry, 0), g.param(g.entry, 1));
        let zero = g.const_i64(e, 0);
        let one = g.const_i64(e, 1);
        let min = g.const_i64(e, i64::MIN);
        let hdr = g.add_block();
        let body = g.add_block();
        let exit = g.add_block();
        let i = g.add_block_param(hdr, ValType::I64);
        let num = if use_fwd {
            let fwd = g.add_block();
            let x_fwd = g.add_block_param(fwd, ValType::I64);
            g.set_term(
                e,
                Terminator::Jump {
                    target: fwd,
                    args: vec![min],
                },
            );
            g.set_term(
                fwd,
                Terminator::Jump {
                    target: hdr,
                    args: vec![zero],
                },
            );
            x_fwd
        } else {
            g.set_term(
                e,
                Terminator::Jump {
                    target: hdr,
                    args: vec![zero],
                },
            );
            min
        };
        let _q = g.binary(hdr, BinaryOp::FloorDiv, num, y);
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
        let ni = g.binary(body, BinaryOp::Add, i, one);
        g.set_term(
            body,
            Terminator::Jump {
                target: hdr,
                args: vec![ni],
            },
        );
        g.set_term(exit, Terminator::Return(i));
        v16_ir::optimize_graph(&mut g);
        let div_blocks: Vec<_> = g
            .blocks
            .iter()
            .filter(|(_, blk)| {
                blk.insts.iter().any(|&id| {
                    matches!(
                        g.insts[id].op,
                        PrimOp::Binary {
                            op: BinaryOp::FloorDiv,
                            ..
                        }
                    )
                })
            })
            .map(|(b, _)| b)
            .collect();
        let terms: Vec<_> = g.blocks.iter().map(|(b, blk)| (b, &blk.term)).collect();
        let exit_bb = g
            .blocks
            .iter()
            .find(|(_, blk)| matches!(blk.term, Terminator::Return(_)))
            .map(|(b, _)| b)
            .unwrap_or_else(|| {
                panic!("use_fwd={use_fwd}: missing Return exit block; terms={terms:?}")
            });
        let hdr_bb = g
            .blocks
            .iter()
            .find(|(_, blk)| {
                matches!(&blk.term, Terminator::BranchIf { else_bb, .. } if *else_bb == exit_bb)
            })
            .map(|(b, _)| b)
            .unwrap_or_else(|| {
                panic!("use_fwd={use_fwd}: missing BranchIf to {exit_bb:?}; terms={terms:?}")
            });
        assert_eq!(
            div_blocks.len(),
            1,
            "use_fwd={use_fwd}: expected 1 FloorDiv, got {div_blocks:?}"
        );
        let mut in_loop = std::collections::BTreeSet::new();
        let mut work = vec![hdr_bb];
        while let Some(b) = work.pop() {
            if b == exit_bb || !in_loop.insert(b) {
                continue;
            }
            for (succ, _) in g.blocks[b].term.succs().into_iter().flatten() {
                work.push(succ);
            }
        }
        assert!(
            !in_loop.contains(&div_blocks[0]),
            "use_fwd={use_fwd}: folded overflow div stayed in loop {in_loop:?}; div_blocks={div_blocks:?} hdr={hdr_bb:?} exit={exit_bb:?}"
        );
        let _ = compile_graph(&g, TargetArch::AArch64)
            .unwrap_or_else(|e| panic!("use_fwd={use_fwd} target=aarch64 compile failed: {e:?}"));
        let _ = compile_graph(&g, TargetArch::X86_64)
            .unwrap_or_else(|e| panic!("use_fwd={use_fwd} target=x86_64 compile failed: {e:?}"));
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let eb = 0usize;
            let tbl = LibmTable::default();
            let rt = JitRuntime {
                eval_breaker_ptr: &eb,
                clean_eval_breaker: 0,
                libm_table: &tbl,
            };
            for n_val in [0i64, 2] {
                assert_eq!(
                    run_host(&g, &[Val::I64(n_val), Val::I64(-1)], &rt).0,
                    STATUS_DEOPT,
                    "use_fwd={use_fwd} n={n_val} y=-1 must deopt"
                );
                assert_eq!(
                    run_host(&g, &[Val::I64(n_val), Val::I64(2)], &rt),
                    (STATUS_OK, n_val as u64),
                    "use_fwd={use_fwd} n={n_val} y=2 must return {n_val}"
                );
            }
        }
    }

    // Explicit conditional Guard(reason=7) folded to Deopt via block-arg substitution.
    let mut gg = PrimGraph::new_i64(2);
    let (ge, gn, gy) = (gg.entry, gg.param(gg.entry, 0), gg.param(gg.entry, 1));
    let gz = gg.const_i64(ge, 0);
    let gone = gg.const_i64(ge, 1);
    let gneg = gg.const_i64(ge, -1);
    let gfwd = gg.add_block();
    let gx_fwd = gg.add_block_param(gfwd, ValType::I64);
    let ghdr = gg.add_block();
    let gchk = gg.add_block();
    let gcont = gg.add_block();
    let gbody = gg.add_block();
    let gexit = gg.add_block();
    let gi = gg.add_block_param(ghdr, ValType::I64);
    gg.set_term(
        ge,
        Terminator::Jump {
            target: gfwd,
            args: vec![gz],
        },
    );
    gg.set_term(
        gfwd,
        Terminator::Jump {
            target: ghdr,
            args: vec![gz],
        },
    );
    let ghit = gg.compare(ghdr, CmpPred::Eq, gy, gneg);
    gg.set_term(
        ghdr,
        Terminator::BranchIf {
            cond: ghit,
            then_bb: gchk,
            then_args: vec![],
            else_bb: gcont,
            else_args: vec![],
        },
    );
    let gnz = gg.compare(gchk, CmpPred::Ne, gx_fwd, gz);
    gg.guard(gchk, gnz, 7);
    gg.set_term(
        gchk,
        Terminator::Jump {
            target: gcont,
            args: vec![],
        },
    );
    let glt = gg.compare(gcont, CmpPred::Lt, gi, gn);
    gg.set_term(
        gcont,
        Terminator::BranchIf {
            cond: glt,
            then_bb: gbody,
            then_args: vec![],
            else_bb: gexit,
            else_args: vec![],
        },
    );
    let gni = gg.binary(gbody, BinaryOp::Add, gi, gone);
    gg.set_term(
        gbody,
        Terminator::Jump {
            target: ghdr,
            args: vec![gni],
        },
    );
    gg.set_term(gexit, Terminator::Return(gi));
    v16_ir::optimize_graph(&mut gg);
    let gg_res = eval_reference(&gg, &[Val::I64(0), Val::I64(-1)], 64);
    assert!(
        matches!(gg_res, Err(EvalExit::Deopt(7))),
        "explicit guard n=0 y=-1 expected Err(Deopt(7)), got {gg_res:?}"
    );
    let _ = compile_graph(&gg, TargetArch::AArch64).expect("a64 folded guard");
    let _ = compile_graph(&gg, TargetArch::X86_64).expect("x86 folded guard");
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let eb = 0usize;
        let tbl = LibmTable::default();
        let rt = JitRuntime {
            eval_breaker_ptr: &eb,
            clean_eval_breaker: 0,
            libm_table: &tbl,
        };
        for n_val in [0i64, 2] {
            assert_eq!(
                run_host(&gg, &[Val::I64(n_val), Val::I64(-1)], &rt).0,
                STATUS_DEOPT,
                "explicit guard n={n_val} y=-1 must deopt"
            );
            assert_eq!(
                run_host(&gg, &[Val::I64(n_val), Val::I64(2)], &rt),
                (STATUS_OK, n_val as u64),
                "explicit guard n={n_val} y=2 must return {n_val}"
            );
        }
    }
}
