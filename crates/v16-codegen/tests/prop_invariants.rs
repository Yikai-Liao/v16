// SPDX-License-Identifier: MIT
//! Deterministic property, spill-telemetry, and host-oracle parity tests for dual-ISA codegen.

use v16_codegen::{CompiledArtifact, TargetArch, compile_graph};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use v16_codegen::{JitRuntime, LibmTable, STATUS_DEOPT, STATUS_OK};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use v16_codepool::CodePool;
use v16_ir::{
    BinaryOp, CmpPred, Math1, PrimGraph, Terminator, UnaryOp, ValType, optimize_graph, verify_graph,
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use v16_ir::{EvalExit, EvalVal, Val, eval_reference};

const ARCHES: [TargetArch; 2] = [TargetArch::X86_64, TargetArch::AArch64];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

fn compile_dual_deterministic(g: &PrimGraph, label: &str) -> [CompiledArtifact; 2] {
    let mut out = Vec::with_capacity(2);
    for arch in ARCHES {
        let a = compile_graph(g, arch).unwrap_or_else(|e| panic!("{label} ({arch:?}): {e}"));
        let b = compile_graph(g, arch).unwrap_or_else(|e| panic!("{label} repeat ({arch:?}): {e}"));
        assert!(
            !a.code().is_empty(),
            "{label} ({arch:?}) emitted empty code"
        );
        assert_eq!(
            a.code(),
            b.code(),
            "{label} ({arch:?}) codegen not deterministic"
        );
        if arch == TargetArch::AArch64 {
            assert_eq!(a.code().len() % 4, 0, "{label} AArch64 unaligned code");
        }
        out.push(a);
    }
    let mut it = out.into_iter();
    [it.next().unwrap(), it.next().unwrap()]
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn return_arity(g: &PrimGraph) -> usize {
    verify_graph(g).expect("verified graph");
    g.blocks
        .values()
        .find_map(|b| match &b.term {
            Terminator::Return(_) => Some(1),
            Terminator::ReturnTuple(vs) => Some(vs.len()),
            Terminator::Jump { .. } | Terminator::BranchIf { .. } | Terminator::Deopt { .. } => {
                None
            }
        })
        .unwrap_or(0)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn run_host_unit(host_art: &CompiledArtifact, args: &[Val], out_len: usize) -> (i32, Vec<u64>) {
    let pool = CodePool::new();
    let unit = pool
        .allocate(host_art.code(), host_art.prologue_cfi().cloned(), None)
        .expect("seal code unit");
    let eb = 0usize;
    let tbl = LibmTable::default();
    let rt = JitRuntime {
        eval_breaker_ptr: &eb,
        clean_eval_breaker: 0,
        libm_table: &tbl,
        guard_ptr: std::ptr::null(),
        guard_expected: 0,
    };
    let raw_args: Vec<u64> = args.iter().map(|v| v.to_bits()).collect();
    let mut out_bits = vec![0xDEAD_BEEF_CAFE_BABEu64; out_len];
    // SAFETY: `unit` stays alive across the call and obeys the declared C ABI.
    let f: extern "C" fn(*const u64, *const JitRuntime, *mut u64) -> i32 =
        unsafe { std::mem::transmute(unit.rx_ptr()) };
    let st = f(raw_args.as_ptr(), &rt, out_bits.as_mut_ptr());
    (st, out_bits)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn check_host_oracle(
    arts: &[CompiledArtifact; 2],
    g: &PrimGraph,
    args: &[Val],
    label: &str,
    allow_any_nan: bool,
) {
    let host = TargetArch::host().expect("supported 64-bit host");
    let host_art = match host {
        TargetArch::X86_64 => &arts[0],
        TargetArch::AArch64 => &arts[1],
    };
    let (st, out_bits) = run_host_unit(host_art, args, return_arity(g));

    match eval_reference(g, args, 10_000) {
        Ok(eval_val) => {
            assert_eq!(st, STATUS_OK, "{label}: expected STATUS_OK, got {st}");
            let expected: Vec<Val> = match eval_val {
                EvalVal::Single(v) => vec![v],
                EvalVal::Tuple(vs) => vs.to_vec(),
            };
            for (i, exp) in expected.iter().enumerate() {
                let got = Val::from_bits(exp.ty(), out_bits[i]);
                let both_nan =
                    matches!((*exp, got), (Val::F64(e), Val::F64(a)) if e.is_nan() && a.is_nan());
                if allow_any_nan && both_nan {
                    continue;
                }
                assert!(
                    got.bit_eq(*exp),
                    "{label}[{i}]: got={got:?} ({:#x}) exp={exp:?} ({:#x}) args={args:?}",
                    out_bits[i],
                    exp.to_bits()
                );
            }
        }
        Err(EvalExit::Deopt(_)) => {
            assert_eq!(st, STATUS_DEOPT, "{label}: expected STATUS_DEOPT, got {st}");
        }
        Err(other) => panic!("{label}: unexpected eval_reference exit: {other:?}"),
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn assert_host_matches_oracle(
    arts: &[CompiledArtifact; 2],
    g: &PrimGraph,
    args: &[Val],
    label: &str,
) {
    check_host_oracle(arts, g, args, label, true);
}

#[test]
fn regalloc_high_pressure_both_isas() {
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::F64]);
    let entry = g.entry;
    let x0 = g.param(entry, 0);
    let f0 = g.param(entry, 1);

    let mut ints = Vec::with_capacity(24);
    for k in 0..24i64 {
        let c = g.const_i64(entry, k + 3);
        let v = g.binary(entry, BinaryOp::Add, x0, c);
        ints.push(v);
    }
    let mut flts = Vec::with_capacity(20);
    for k in 0..20usize {
        let c = g.const_f64(entry, (k as f64) * 0.5 + 1.25);
        let v = g.binary(entry, BinaryOp::Add, f0, c);
        flts.push(v);
    }

    // Consume all 24 ints and 20 floats in reverse order so all remain live simultaneously.
    let mut acc_i = ints[0];
    for &v in ints.iter().skip(1).rev() {
        acc_i = g.binary(entry, BinaryOp::Add, acc_i, v);
    }
    let mut acc_f = flts[0];
    for &v in flts.iter().skip(1).rev() {
        acc_f = g.binary(entry, BinaryOp::Add, acc_f, v);
    }
    g.set_term(entry, Terminator::ReturnTuple(vec![acc_i, acc_f].into()));

    let arts = compile_dual_deterministic(&g, "high_pressure");
    for art in &arts {
        assert!(
            art.spilled_vregs() > 0 && art.frame_bytes() > 0,
            "high_pressure ({:?}) expected spills>0 and frame>0, got spills={} frame={}",
            art.arch(),
            art.spilled_vregs(),
            art.frame_bytes()
        );
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    for (x, y) in [(0i64, 0.0f64), (-7, 3.25), (1000, -0.5)] {
        assert_host_matches_oracle(&arts, &g, &[Val::I64(x), Val::F64(y)], "high_pressure");
    }
}

#[test]
fn random_diamond_cfg_both_isas() {
    let mut rng = SplitMix64(0x0016_C0DE_5EED_0001);
    let ops = [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul];
    let preds = [
        CmpPred::Lt,
        CmpPred::Le,
        CmpPred::Gt,
        CmpPred::Ge,
        CmpPred::Eq,
        CmpPred::Ne,
    ];

    for case in 0..40usize {
        let mut g = PrimGraph::new(vec![ValType::I64, ValType::I64, ValType::I64]);
        let entry = g.entry;
        let a = g.param(entry, 0);
        let b = g.param(entry, 1);
        let c = g.param(entry, 2);

        let then_bb = g.add_block();
        let else_bb = g.add_block();
        let merge_bb = g.add_block();
        let phi = g.add_block_param(merge_bb, ValType::I64);

        let pred = preds[rng.range(preds.len())];
        let cond = g.compare(entry, pred, a, b);
        g.set_term(
            entry,
            Terminator::BranchIf {
                cond,
                then_bb,
                then_args: vec![],
                else_bb,
                else_args: vec![],
            },
        );

        let mut cur_t = a;
        let mut cur_e = b;
        let steps = 2 + rng.range(6);
        for _ in 0..steps {
            let op_t = ops[rng.range(ops.len())];
            let op_e = ops[rng.range(ops.len())];
            let rhs_t = match rng.range(3) {
                0 => b,
                1 => c,
                _ => g.const_i64(then_bb, (rng.next() % 17) as i64 - 8),
            };
            let rhs_e = match rng.range(3) {
                0 => a,
                1 => c,
                _ => g.const_i64(else_bb, (rng.next() % 17) as i64 - 8),
            };
            cur_t = g.binary(then_bb, op_t, cur_t, rhs_t);
            cur_e = g.binary(else_bb, op_e, cur_e, rhs_e);
        }

        g.set_term(
            then_bb,
            Terminator::Jump {
                target: merge_bb,
                args: vec![cur_t],
            },
        );
        g.set_term(
            else_bb,
            Terminator::Jump {
                target: merge_bb,
                args: vec![cur_e],
            },
        );

        let out = g.binary(merge_bb, BinaryOp::Add, phi, c);
        g.set_term(merge_bb, Terminator::Return(out));

        let label = format!("diamond_{case}");
        let arts = compile_dual_deterministic(&g, &label);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        for (va, vb, vc) in [(3i64, 5, 7), (5, 5, -2), (9, -4, 0)] {
            assert_host_matches_oracle(
                &arts,
                &g,
                &[Val::I64(va), Val::I64(vb), Val::I64(vc)],
                &label,
            );
        }
    }
}

#[test]
fn float_int_edge_const_both_isas() {
    // 1. Direct boundary literal encoding check (exact bit identity incl. -0.0, i64::MIN/MAX).
    let mut lit_g = PrimGraph::new(vec![]);
    let lit_entry = lit_g.entry;
    let c_min = lit_g.const_i64(lit_entry, i64::MIN);
    let c_max = lit_g.const_i64(lit_entry, i64::MAX);
    let c_neg0 = lit_g.const_f64(lit_entry, -0.0_f64);
    let c_sub = lit_g.const_f64(lit_entry, f64::MIN_POSITIVE);
    let c_inf = lit_g.const_f64(lit_entry, f64::INFINITY);
    let c_ninf = lit_g.const_f64(lit_entry, f64::NEG_INFINITY);
    let c_nan = lit_g.const_f64(lit_entry, f64::NAN);
    lit_g.set_term(
        lit_entry,
        Terminator::ReturnTuple(vec![c_min, c_max, c_neg0, c_sub, c_inf, c_ninf, c_nan].into()),
    );
    let lit_arts = compile_dual_deterministic(&lit_g, "edge_literals");
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    check_host_oracle(&lit_arts, &lit_g, &[], "edge_literals", false);

    // 2. Separate arithmetic + unary math boundary check.
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::F64]);
    let entry = g.entry;
    let x = g.param(entry, 0);
    let y = g.param(entry, 1);

    let mut acc_i = x;
    for val in [-1i64, 0, 1, 1i64 << 30, -(1i64 << 30)] {
        let c = g.const_i64(entry, val);
        acc_i = g.binary(entry, BinaryOp::Add, acc_i, c);
    }

    let mut acc_f = y;
    for val in [-0.0_f64, 0.0_f64, f64::MIN_POSITIVE, 1.0e-308, 1.5] {
        let c = g.const_f64(entry, val);
        acc_f = g.binary(entry, BinaryOp::Add, acc_f, c);
    }
    let r1 = g.unary(entry, UnaryOp::Math(Math1::Fabs), acc_f);
    let r2 = g.unary(entry, UnaryOp::Math(Math1::Sqrt), r1);
    let r3 = g.unary(entry, UnaryOp::Math(Math1::Floor), r2);
    let r4 = g.unary(entry, UnaryOp::Math(Math1::Ceil), r3);
    g.set_term(entry, Terminator::ReturnTuple(vec![acc_i, r4].into()));

    let arts = compile_dual_deterministic(&g, "edge_arith");
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    for (xi, yf) in [
        (0i64, -0.0f64),
        (42, f64::NAN),
        (-99, f64::INFINITY),
        (7, f64::NEG_INFINITY),
        (1, 2.25),
    ] {
        assert_host_matches_oracle(&arts, &g, &[Val::I64(xi), Val::F64(yf)], "edge_arith");
    }
}

#[test]
fn tuple_arity_over_8_dynamic_buf() {
    let mut g = PrimGraph::new(vec![ValType::I64]);
    let x = g.param(g.entry, 0);
    let mut outs = Vec::with_capacity(12);
    for k in 0..12i64 {
        let c = g.const_i64(g.entry, k + 1);
        outs.push(g.binary(g.entry, BinaryOp::Add, x, c));
    }
    g.set_term(g.entry, Terminator::ReturnTuple(outs.into_boxed_slice()));
    let arts = compile_dual_deterministic(&g, "tuple_12");
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    check_host_oracle(&arts, &g, &[Val::I64(10)], "tuple_12", false);
}

fn build_diamond_chain(n: usize) -> PrimGraph {
    let mut g = PrimGraph::new(vec![ValType::I64, ValType::I64]);
    let (a, b) = (g.param(g.entry, 0), g.param(g.entry, 1));
    let mut cur = a;
    let mut cur_bb = g.entry;
    for k in 0..n {
        let then_bb = g.add_block();
        let else_bb = g.add_block();
        let merge_bb = g.add_block();
        let phi = g.add_block_param(merge_bb, ValType::I64);
        let mask = g.const_i64(cur_bb, (k as i64) + 1);
        let lhs = g.binary(cur_bb, BinaryOp::BitXor, cur, mask);
        let cond = g.compare(cur_bb, CmpPred::Lt, lhs, b);
        g.set_term(
            cur_bb,
            Terminator::BranchIf {
                cond,
                then_bb,
                then_args: vec![],
                else_bb,
                else_args: vec![],
            },
        );
        let c_t = g.const_i64(then_bb, (k % 7) as i64 + 1);
        let vt = g.binary(then_bb, BinaryOp::Add, cur, c_t);
        g.set_term(
            then_bb,
            Terminator::Jump {
                target: merge_bb,
                args: vec![vt],
            },
        );
        let c_e = g.const_i64(else_bb, (k % 5) as i64 + 2);
        let ve = g.binary(else_bb, BinaryOp::Sub, cur, c_e);
        g.set_term(
            else_bb,
            Terminator::Jump {
                target: merge_bb,
                args: vec![ve],
            },
        );
        cur = phi;
        cur_bb = merge_bb;
    }
    g.set_term(cur_bb, Terminator::Return(cur));
    g
}

#[test]
fn geometric_cfg_bounds_100_400() {
    use std::time::Instant;
    let inst_total = |g: &PrimGraph| g.blocks.values().map(|b| b.insts.len()).sum::<usize>();
    for n in [100usize, 400usize] {
        let mut g = build_diamond_chain(n);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let orig = g.clone();
        let (orig_blocks, orig_insts) = (g.blocks.len(), inst_total(&g));
        verify_graph(&g).expect("verify pre-opt geometric CFG");
        let t_opt = Instant::now();
        let _stats = optimize_graph(&mut g);
        let opt_dur = t_opt.elapsed();
        verify_graph(&g).expect("verify post-opt geometric CFG");
        // Deterministic non-blowup structural bounds (blocks/insts must not expand).
        let (post_blocks, post_insts) = (g.blocks.len(), inst_total(&g));
        assert!(
            post_blocks <= orig_blocks,
            "geom_{n} grew blocks: post={post_blocks} > orig={orig_blocks}"
        );
        assert!(
            post_insts <= orig_insts,
            "geom_{n} grew insts: post={post_insts} > orig={orig_insts}"
        );
        let t_cg = Instant::now();
        let label = format!("geom_{n}");
        let arts = if n == 100 {
            compile_dual_deterministic(&g, &label)
        } else {
            let x86 = compile_graph(&g, TargetArch::X86_64).expect("geom_400 x86_64");
            let a64 = compile_graph(&g, TargetArch::AArch64).expect("geom_400 aarch64");
            assert_eq!(a64.code().len() % 4, 0, "geom_400 AArch64 unaligned");
            [x86, a64]
        };
        let cg_dur = t_cg.elapsed();
        for art in &arts {
            let limit = 512 * n + 1024;
            assert!(
                art.code().len() <= limit,
                "geom_{n} ({:?}) code={} exceeds linear bound {limit}",
                art.arch(),
                art.code().len()
            );
        }
        // Generous hang guards only (avoid flaky debug timing failures on slow CI runners).
        assert!(
            opt_dur.as_secs() < 60,
            "geom_{n} optimize_graph hung: {opt_dur:?}"
        );
        assert!(
            cg_dur.as_secs() < 60,
            "geom_{n} compile_dual hung: {cg_dur:?}"
        );
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        for (a, b) in [(0i64, 10), (17, 5), (-3, -1)] {
            assert_host_matches_oracle(&arts, &orig, &[Val::I64(a), Val::I64(b)], &label);
        }
    }
}
