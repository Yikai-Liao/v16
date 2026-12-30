// SPDX-License-Identifier: MIT
//! Unknown-unknown verification tests for `v16-codegen`.

use proptest::prelude::*;
use v16_codegen::{TargetArch, compile_graph};
use v16_codepool::CodePool;
use v16_ir::{CmpPred, EvalDeopt, PrimGraph, PrimOp, eval_reference};

#[test]
fn decoded_cmp_pred_mnemonics_match_both_isas() {
    let cases = [
        (CmpPred::Eq, "je", "b.eq"),
        (CmpPred::Ne, "jne", "b.ne"),
        (CmpPred::Lt, "jl", "b.lt"),
        (CmpPred::Le, "jle", "b.le"),
        (CmpPred::Gt, "jg", "b.gt"),
        (CmpPred::Ge, "jge", "b.ge"),
    ];
    for (pred, x86_mnem, a64_mnem) in cases {
        let mut g = PrimGraph::new(2);
        let a = g.push(PrimOp::Param { index: 0 });
        let b = g.push(PrimOp::Param { index: 1 });
        let c = g.push(PrimOp::CmpI64 { pred, lhs: a, rhs: b });
        g.push(PrimOp::Return { val: c });

        let x86_art = compile_graph(&g, TargetArch::X86_64).expect("x86_64 cmp compile");
        assert!(
            x86_art.disasm().iter().any(|l| l.starts_with(x86_mnem)),
            "expected {x86_mnem} in x86_64 disasm for {pred:?}: {:?}",
            x86_art.disasm()
        );
        let a64_art = compile_graph(&g, TargetArch::AArch64).expect("aarch64 cmp compile");
        assert!(
            a64_art.disasm().iter().any(|l| l.starts_with(a64_mnem)),
            "expected {a64_mnem} in aarch64 disasm for {pred:?}: {:?}",
            a64_art.disasm()
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn callee_saved_poison_canary_and_sp_alignment() {
    use asmkit::{Arch, CodeBuffer, Environment};
    use asmkit::x86::*;

    // Wide DAG forces regalloc2 onto callee-saved registers (rbx, r12, r13, r14, r15).
    let mut g = PrimGraph::new(4);
    let p: std::vec::Vec<_> = (0..4).map(|i| g.push(PrimOp::Param { index: i })).collect();
    let mut live = std::vec::Vec::new();
    for i in 0..8 {
        let v = g.push(PrimOp::AddI64Ovf {
            lhs: p[i % 4],
            rhs: p[(i + 1) % 4],
        });
        live.push(v);
    }
    let mut acc = live[0];
    for &v in &live[1..] {
        acc = g.push(PrimOp::AddI64Ovf { lhs: acc, rhs: v });
    }
    for &v in &live {
        acc = g.push(PrimOp::SubI64Ovf { lhs: acc, rhs: v });
    }
    let c = g.push(PrimOp::CmpI64 { pred: CmpPred::Le, lhs: acc, rhs: p[0] });
    g.push(PrimOp::Return { val: c });

    let art = compile_graph(&g, TargetArch::X86_64).expect("compile wide DAG");
    let pool = CodePool::new();
    let jit_unit = pool
        .allocate(art.code(), art.prologue_cfi().cloned(), None)
        .expect("seal jit");

    // Wrapper: extern "C" fn(args: *const i64, out_status: *mut u8, target: u64, out_bad: *mut u64) -> i64
    let mut buf = CodeBuffer::new(Environment::new(Arch::X64));
    let mut asm = Assembler::new(&mut buf);
    let fail = asm.get_label();
    let done = asm.get_label();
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
    asm.push(RCX); // save out_bad (and keep 16B alignment: 1+5+1+entry=8 qwords -> rsp%16==0!)
    for (r, m) in MAGICS {
        asm.mov(r, m as i64);
    }
    asm.mov(RAX, RDX);
    asm.call(RAX);
    asm.pop(RCX);
    asm.lea(R11, qword_ptr(RBP, -40));
    asm.cmp(RSP, R11);
    asm.jnz(fail);
    for (r, m) in MAGICS {
        asm.mov(R11, m as i64);
        asm.cmp(r, R11);
        asm.jnz(fail);
    }
    asm.mov(qword_ptr(RCX, 0), 0i32);
    asm.jmp(done);
    asm.bind_label(fail);
    asm.mov(qword_ptr(RCX, 0), 1i32);
    asm.bind_label(done);
    for (r, _) in MAGICS.iter().rev() {
        asm.pop(*r);
    }
    asm.pop(RBP);
    asm.ret();
    let wrap_bytes = buf.finish().expect("wrap finish").data().to_vec();
    let wrap_unit = pool.allocate(&wrap_bytes, None, None).expect("seal wrap");

    let args = [3i64, 5, 7, 11];
    let mut status = 99u8;
    let mut bad = 99u64;
    // SAFETY: Wrapper obeys SysV ABI and both `jit_unit` and `wrap_unit` remain live.
    let f: extern "C" fn(*const i64, *mut u8, u64, *mut u64) -> i64 =
        unsafe { std::mem::transmute(wrap_unit.rx_ptr()) };
    let got = f(args.as_ptr(), &mut status, jit_unit.rx_ptr() as u64, &mut bad);
    assert_eq!(bad, 0, "callee-saved register or RSP clobbered");
    assert_eq!(status, 0);
    assert_eq!(Ok(got), eval_reference(&g, &args));
}

#[derive(Clone, Debug)]
enum OpChoice {
    Const(i64),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Cmp(CmpPred, usize, usize),
}

fn arb_graph() -> impl Strategy<Value = (PrimGraph, [i64; 3])> {
    let pred = prop_oneof![
        Just(CmpPred::Eq),
        Just(CmpPred::Ne),
        Just(CmpPred::Lt),
        Just(CmpPred::Le),
        Just(CmpPred::Gt),
        Just(CmpPred::Ge),
    ];
    let step = prop_oneof![
        any::<i16>().prop_map(|v| OpChoice::Const(i64::from(v))),
        (0usize..16, 0usize..16).prop_map(|(a, b)| OpChoice::Add(a, b)),
        (0usize..16, 0usize..16).prop_map(|(a, b)| OpChoice::Sub(a, b)),
        (0usize..16, 0usize..16).prop_map(|(a, b)| OpChoice::Mul(a, b)),
        (pred, 0usize..16, 0usize..16).prop_map(|(p, a, b)| OpChoice::Cmp(p, a, b)),
    ];
    (
        prop::collection::vec(step, 1..12),
        prop_oneof![
            (-1000i64..1000i64, -1000i64..1000i64, -1000i64..1000i64),
            (any::<i64>(), any::<i64>(), any::<i64>()),
        ],
    )
        .prop_map(|(steps, (a, b, c))| {
            let mut g = PrimGraph::new(3);
            let mut ids = vec![
                g.push(PrimOp::Param { index: 0 }),
                g.push(PrimOp::Param { index: 1 }),
                g.push(PrimOp::Param { index: 2 }),
            ];
            for s in steps {
                let n = ids.len();
                let op = match s {
                    OpChoice::Const(v) => PrimOp::ConstI64 { value: v },
                    OpChoice::Add(x, y) => PrimOp::AddI64Ovf { lhs: ids[x % n], rhs: ids[y % n] },
                    OpChoice::Sub(x, y) => PrimOp::SubI64Ovf { lhs: ids[x % n], rhs: ids[y % n] },
                    OpChoice::Mul(x, y) => PrimOp::MulI64Ovf { lhs: ids[x % n], rhs: ids[y % n] },
                    OpChoice::Cmp(p, x, y) => PrimOp::CmpI64 { pred: p, lhs: ids[x % n], rhs: ids[y % n] },
                };
                ids.push(g.push(op));
            }
            let last = *ids.last().expect("non-empty");
            g.push(PrimOp::Return { val: last });
            (g, [a, b, c])
        })
}

#[cfg(target_arch = "x86_64")]
proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn random_prim_graph_differential_dual_isa((graph, args) in arb_graph()) {
        let x86_art = compile_graph(&graph, TargetArch::X86_64).expect("x86_64 compile");
        let _a64_art = compile_graph(&graph, TargetArch::AArch64).expect("aarch64 compile");

        let pool = CodePool::new();
        let unit = pool
            .allocate(x86_art.code(), x86_art.prologue_cfi().cloned(), None)
            .expect("seal");
        let mut status = 99u8;
        // SAFETY: `unit` stays alive and compiled code obeys the declared C ABI.
        let f: extern "C" fn(*const i64, *mut u8) -> i64 =
            unsafe { std::mem::transmute(unit.rx_ptr()) };
        let got = f(args.as_ptr(), &mut status);
        match eval_reference(&graph, &args) {
            Ok(expected) => {
                prop_assert_eq!(status, 0);
                prop_assert_eq!(got, expected);
            }
            Err(EvalDeopt::Overflow) => {
                prop_assert_eq!(status, 1);
            }
        }
    }
}
