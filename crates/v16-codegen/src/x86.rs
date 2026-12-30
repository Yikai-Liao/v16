// SPDX-License-Identifier: MIT
//! `x86_64` SysV ABI backend (`RAX, RCX, RDX, R11, XMM14, XMM15` reserved as emitter temps).

use asmkit::{Arch, CodeBuffer, Environment, x86};
use iced_x86::{Code, Decoder, DecoderOptions, Formatter, IntelFormatter, Mnemonic};
use regalloc2::{
    Allocation, Block, Edit, Function, InstOrEdit, MachineEnv, Output, PReg, PRegSet, RegClass,
};
use v16_ir::{
    BinaryOp, CmpPred, ConstVal, Math1, Math2, PrimOp, PrologueCfi, SavedReg, UnaryOp, ValType,
};

use crate::abi::{
    LIBM_FLOORDIV_OFF, LIBM_HYPOT_OFF, LIBM_MOD_OFF, RT_CLEAN_EVAL_BREAKER_OFF,
    RT_EVAL_BREAKER_PTR_OFF, RT_LIBM_TABLE_OFF, STATUS_DEOPT, STATUS_OK, STATUS_SAFEPOINT,
    libm1_offset,
};
use crate::isa::{CodegenError, TargetArch, TargetIsa};
use crate::ra::{RaFunc, RaInst, preg_set, used_callee_saves};

/// `x86_64` SysV backend implementing [`TargetIsa`].
pub struct X86_64;

impl TargetIsa for X86_64 {
    const ARCH: TargetArch = TargetArch::X86_64;

    /// `scratch_by_class` (`R10`, `XMM13`) is disjoint from `preferred`/`non_preferred`,
    /// and emitter scratch regs (`RAX, RCX, RDX, R11, XMM14, XMM15`) are excluded from all sets.
    fn machine_env() -> MachineEnv {
        MachineEnv {
            preferred_regs_by_class: [
                preg_set(RegClass::Int, &[6, 7, 8, 9]),
                preg_set(RegClass::Float, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
                PRegSet::empty(),
            ],
            non_preferred_regs_by_class: [
                preg_set(RegClass::Int, &[3, 12, 13, 14, 15]),
                PRegSet::empty(),
                PRegSet::empty(),
            ],
            scratch_by_class: [
                Some(PReg::new(10, RegClass::Int)),
                Some(PReg::new(13, RegClass::Float)),
                None,
            ],
            fixed_stack_slots: Vec::new(),
        }
    }

    fn call_clobbers() -> PRegSet {
        let mut set = PRegSet::empty();
        for &r in &[6u8, 7, 8, 9, 10] {
            set.add(PReg::new(usize::from(r), RegClass::Int));
        }
        for r in 1u8..=13 {
            set.add(PReg::new(usize::from(r), RegClass::Float));
        }
        set
    }

    fn fp_call_regs() -> (PReg, PReg) {
        (PReg::new(0, RegClass::Float), PReg::new(1, RegClass::Float))
    }

    fn emit_function(
        func: &RaFunc,
        out: &Output,
    ) -> Result<(Vec<u8>, Option<PrologueCfi>), CodegenError> {
        emit(func, out).map(|(b, cfi)| (b, Some(cfi)))
    }

    fn decode_verify(code: &[u8]) -> Result<Vec<String>, CodegenError> {
        let mut dec = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
        let (mut fmt, mut out, mut consumed) = (IntelFormatter::new(), Vec::new(), 0usize);
        while dec.can_decode() {
            let inst = dec.decode();
            if inst.code() == Code::INVALID {
                return Err(CodegenError(format!("x86_64 INVALID at {consumed:#x}")));
            }
            if matches!(inst.mnemonic(), Mnemonic::Nop | Mnemonic::Fnop) {
                return Err(CodegenError(format!("x86_64 NOP at {consumed:#x}")));
            }
            let mut s = String::new();
            fmt.format(&inst, &mut s);
            consumed += inst.len();
            out.push(s);
        }
        if consumed != code.len() {
            return Err(CodegenError(format!(
                "x86_64 decode mismatch: {consumed} != {}",
                code.len()
            )));
        }
        Ok(out)
    }
}

fn gp(hw: usize) -> x86::Gpq {
    match hw {
        0 => x86::RAX,
        1 => x86::RCX,
        2 => x86::RDX,
        3 => x86::RBX,
        6 => x86::RSI,
        7 => x86::RDI,
        8 => x86::R8,
        9 => x86::R9,
        10 => x86::R10,
        11 => x86::R11,
        12 => x86::R12,
        13 => x86::R13,
        14 => x86::R14,
        15 => x86::R15,
        _ => unreachable!("unexpected x86_64 gpr {hw}"),
    }
}

fn emit(func: &RaFunc, out: &Output) -> Result<(Vec<u8>, PrologueCfi), CodegenError> {
    use x86::*;
    let saved = used_callee_saves(out, &[3, 12, 13, 14, 15]);
    let cs_bytes = saved.len() * 8;
    let local_bytes = 24 + out.num_spillslots * 8;
    let frame_sub = ((cs_bytes + local_bytes + 15) & !15) - cs_bytes;
    let (args_off, rt_off, out_off) = (
        -(cs_bytes as i32 + 8),
        -(cs_bytes as i32 + 16),
        -(cs_bytes as i32 + 24),
    );
    let slot_off = |s: usize| -(cs_bytes as i32 + 24 + (s as i32 + 1) * 8);

    let mut buf = CodeBuffer::new(Environment::new(Arch::X64));
    let mut asm = Assembler::new(&mut buf);
    let (deopt_lbl, sp_lbl, epi_lbl) = (asm.get_label(), asm.get_label(), asm.get_label());
    let labels: std::vec::Vec<_> = (0..func.num_blocks()).map(|_| asm.get_label()).collect();

    asm.push(RBP);
    asm.mov(RBP, RSP);
    let mut saved_regs = vec![SavedReg {
        dwarf_reg: 6,
        cfa_offset: -16,
    }];
    for (i, &hw) in saved.iter().enumerate() {
        asm.push(gp(usize::from(hw)));
        saved_regs.push(SavedReg {
            dwarf_reg: u16::from(hw),
            cfa_offset: -16 - ((i as i32 + 1) * 8),
        });
    }
    if frame_sub > 0 {
        asm.sub(RSP, frame_sub as i32);
    }
    asm.mov(qword_ptr(RBP, args_off), RDI);
    asm.mov(qword_ptr(RBP, rt_off), RSI);
    asm.mov(qword_ptr(RBP, out_off), RDX);
    let prolog_end_offset = asm.data().len() as u32;

    let ld_i = |a: &mut Assembler<'_>, alloc: Allocation, tmp: Gpq| match (
        alloc.as_reg(),
        alloc.as_stack(),
    ) {
        (Some(p), _) => a.mov(tmp, gp(p.hw_enc())),
        (_, Some(s)) => a.mov(tmp, qword_ptr(RBP, slot_off(s.index()))),
        _ => {}
    };
    let st_i = |a: &mut Assembler<'_>, alloc: Allocation, src: Gpq| match (
        alloc.as_reg(),
        alloc.as_stack(),
    ) {
        (Some(p), _) if gp(p.hw_enc()) != src => a.mov(gp(p.hw_enc()), src),
        (_, Some(s)) => a.mov(qword_ptr(RBP, slot_off(s.index())), src),
        _ => {}
    };
    let ld_f = |a: &mut Assembler<'_>, alloc: Allocation, tmp: Xmm| match (
        alloc.as_reg(),
        alloc.as_stack(),
    ) {
        (Some(p), _) if p.hw_enc() as u32 != tmp.id() => a.movsd(tmp, xmm(p.hw_enc() as u32)),
        (_, Some(s)) => a.movsd(tmp, qword_ptr(RBP, slot_off(s.index()))),
        _ => {}
    };
    let st_f = |a: &mut Assembler<'_>, alloc: Allocation, src: Xmm| match (
        alloc.as_reg(),
        alloc.as_stack(),
    ) {
        (Some(p), _) if p.hw_enc() as u32 != src.id() => a.movsd(xmm(p.hw_enc() as u32), src),
        (_, Some(s)) => a.movsd(qword_ptr(RBP, slot_off(s.index())), src),
        _ => {}
    };
    let call_tbl = |a: &mut Assembler<'_>, off: i32| {
        a.mov(RAX, qword_ptr(RBP, rt_off));
        a.mov(RAX, qword_ptr(RAX, RT_LIBM_TABLE_OFF));
        a.call(qword_ptr(RAX, off));
    };
    let chk_nz_f64 = |a: &mut Assembler<'_>, alloc: Allocation| {
        let ok = a.get_label();
        a.mov(RAX, 0i64);
        a.movq(XMM15, RAX);
        if let Some(p) = alloc.as_reg() {
            a.ucomisd(xmm(p.hw_enc() as u32), XMM15);
        } else if let Some(s) = alloc.as_stack() {
            a.ucomisd(XMM15, qword_ptr(RBP, slot_off(s.index())));
        }
        a.jp(ok);
        a.jz(deopt_lbl);
        a.bind_label(ok);
    };

    for bi in 0..func.num_blocks() {
        asm.bind_label(labels[bi]);
        for item in out.block_insts_and_edits(func, Block::new(bi)) {
            match item {
                InstOrEdit::Edit(&Edit::Move { from, to }) => match (from.as_reg(), to.as_reg()) {
                    (Some(f), Some(t)) if f != t => match f.class() {
                        RegClass::Int => asm.mov(gp(t.hw_enc()), gp(f.hw_enc())),
                        RegClass::Float => {
                            asm.movsd(xmm(t.hw_enc() as u32), xmm(f.hw_enc() as u32))
                        }
                        RegClass::Vector => unreachable!(),
                    },
                    (Some(_), Some(_)) => {}
                    (Some(f), None) => {
                        let s = to.as_stack().expect("stack");
                        match f.class() {
                            RegClass::Int => {
                                asm.mov(qword_ptr(RBP, slot_off(s.index())), gp(f.hw_enc()))
                            }
                            RegClass::Float => asm
                                .movsd(qword_ptr(RBP, slot_off(s.index())), xmm(f.hw_enc() as u32)),
                            RegClass::Vector => unreachable!(),
                        }
                    }
                    (None, Some(t)) => {
                        let s = from.as_stack().expect("stack");
                        match t.class() {
                            RegClass::Int => {
                                asm.mov(gp(t.hw_enc()), qword_ptr(RBP, slot_off(s.index())))
                            }
                            RegClass::Float => asm
                                .movsd(xmm(t.hw_enc() as u32), qword_ptr(RBP, slot_off(s.index()))),
                            RegClass::Vector => unreachable!(),
                        }
                    }
                    (None, None) => {
                        ld_i(&mut asm, from, RAX);
                        st_i(&mut asm, to, RAX);
                    }
                },
                InstOrEdit::Inst(inst) => {
                    let a = out.inst_allocs(inst);
                    match func.insts[inst.index()] {
                        RaInst::Jump(t) => asm.jmp(labels[t]),
                        RaInst::BranchIf { then_bb, else_bb } => {
                            ld_i(&mut asm, a[0], RAX);
                            asm.test(RAX, RAX);
                            asm.jnz(labels[then_bb]);
                            asm.jmp(labels[else_bb]);
                        }
                        RaInst::Return | RaInst::ReturnPair => {
                            asm.mov(R11, qword_ptr(RBP, out_off));
                            for (idx, &al) in a.iter().enumerate() {
                                if let Some(p) = al.as_reg()
                                    && p.class() == RegClass::Float
                                {
                                    asm.movq(RAX, xmm(p.hw_enc() as u32));
                                } else {
                                    ld_i(&mut asm, al, RAX);
                                }
                                asm.mov(qword_ptr(R11, (idx as i32) * 8), RAX);
                            }
                            asm.mov(EAX, STATUS_OK);
                            asm.jmp(epi_lbl);
                        }
                        RaInst::Deopt => asm.jmp(deopt_lbl),
                        RaInst::Op { op, op_ty } => match op {
                            PrimOp::Param { index } => {
                                asm.mov(RAX, qword_ptr(RBP, args_off));
                                asm.mov(RAX, qword_ptr(RAX, i32::from(index) * 8));
                                if let Some(p) = a[0].as_reg()
                                    && p.class() == RegClass::Float
                                {
                                    asm.movq(xmm(p.hw_enc() as u32), RAX);
                                } else if a[0].as_reg().is_some() || a[0].as_stack().is_some() {
                                    st_i(&mut asm, a[0], RAX);
                                }
                            }
                            PrimOp::Constant { val } => match val {
                                ConstVal::I64(value) => {
                                    asm.mov(RAX, value);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                ConstVal::F64(bits) => {
                                    asm.mov(RAX, bits as i64);
                                    asm.movq(XMM15, RAX);
                                    st_f(&mut asm, a[0], XMM15);
                                }
                                ConstVal::Bool(b) => {
                                    asm.mov(RAX, i64::from(b));
                                    st_i(&mut asm, a[0], RAX);
                                }
                            },
                            PrimOp::Unary { op: uop, .. } => match (uop, op_ty) {
                                (UnaryOp::Neg, ValType::I64) => {
                                    ld_i(&mut asm, a[1], RAX);
                                    asm.neg(RAX);
                                    asm.jo(deopt_lbl);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                (UnaryOp::Abs, ValType::I64) => {
                                    let ok = asm.get_label();
                                    ld_i(&mut asm, a[1], RAX);
                                    asm.test(RAX, RAX);
                                    asm.jns(ok);
                                    asm.neg(RAX);
                                    asm.jo(deopt_lbl);
                                    asm.bind_label(ok);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                (UnaryOp::BitNot, ValType::I64) => {
                                    ld_i(&mut asm, a[1], RAX);
                                    asm.not_(RAX);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                (UnaryOp::Neg, ValType::F64) => {
                                    ld_f(&mut asm, a[1], XMM15);
                                    asm.movq(RAX, XMM15);
                                    asm.mov(R11, i64::MIN);
                                    asm.xor_(RAX, R11);
                                    asm.movq(XMM15, RAX);
                                    st_f(&mut asm, a[0], XMM15);
                                }
                                (UnaryOp::Abs, ValType::F64) => {
                                    ld_f(&mut asm, a[1], XMM15);
                                    asm.movq(RAX, XMM15);
                                    asm.mov(R11, i64::MAX);
                                    asm.and_(RAX, R11);
                                    asm.movq(XMM15, RAX);
                                    st_f(&mut asm, a[0], XMM15);
                                }
                                (UnaryOp::Math(func), ValType::F64) => {
                                    if func == Math1::Sqrt {
                                        asm.xorpd(XMM15, XMM15);
                                        asm.ucomisd(XMM15, XMM0);
                                        asm.jnbe(deopt_lbl);
                                    }
                                    call_tbl(&mut asm, libm1_offset(func));
                                }
                                (UnaryOp::Neg | UnaryOp::Abs, ValType::Bool)
                                | (
                                    UnaryOp::BitNot | UnaryOp::Math(_),
                                    ValType::I64 | ValType::Bool,
                                )
                                | (UnaryOp::BitNot, ValType::F64) => {
                                    unreachable!("unverified unary ({uop:?}, {op_ty:?})");
                                }
                            },
                            PrimOp::Binary { op: bop, .. } => match (bop, op_ty) {
                                (
                                    BinaryOp::Add
                                    | BinaryOp::Sub
                                    | BinaryOp::Mul
                                    | BinaryOp::BitAnd
                                    | BinaryOp::BitOr
                                    | BinaryOp::BitXor,
                                    ValType::I64,
                                ) => {
                                    ld_i(&mut asm, a[1], RAX);
                                    ld_i(&mut asm, a[2], R11);
                                    match bop {
                                        BinaryOp::Add => {
                                            asm.add(RAX, R11);
                                            asm.jo(deopt_lbl);
                                        }
                                        BinaryOp::Sub => {
                                            asm.sub(RAX, R11);
                                            asm.jo(deopt_lbl);
                                        }
                                        BinaryOp::Mul => {
                                            asm.imul(RAX, R11);
                                            asm.jo(deopt_lbl);
                                        }
                                        BinaryOp::BitAnd => asm.and_(RAX, R11),
                                        BinaryOp::BitOr => asm.or_(RAX, R11),
                                        BinaryOp::BitXor => asm.xor_(RAX, R11),
                                        BinaryOp::Div
                                        | BinaryOp::FloorDiv
                                        | BinaryOp::Mod
                                        | BinaryOp::Shl
                                        | BinaryOp::Shr
                                        | BinaryOp::Math(_) => {
                                            unreachable!()
                                        }
                                    }
                                    st_i(&mut asm, a[0], RAX);
                                }
                                (BinaryOp::Shl, ValType::I64) => {
                                    ld_i(&mut asm, a[1], RAX);
                                    ld_i(&mut asm, a[2], RCX);
                                    asm.cmp(RCX, 64i32);
                                    asm.jnb(deopt_lbl);
                                    asm.mov(R11, RAX);
                                    asm.sal(RAX, CL);
                                    asm.mov(RDX, RAX);
                                    asm.sar(RDX, CL);
                                    asm.cmp(RDX, R11);
                                    asm.jnz(deopt_lbl);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                (BinaryOp::Shr, ValType::I64) => {
                                    let ok = asm.get_label();
                                    ld_i(&mut asm, a[1], RAX);
                                    ld_i(&mut asm, a[2], RCX);
                                    asm.test(RCX, RCX);
                                    asm.js(deopt_lbl);
                                    asm.cmp(RCX, 63i32);
                                    asm.jle(ok);
                                    asm.mov(RCX, 63i32);
                                    asm.bind_label(ok);
                                    asm.sar(RAX, CL);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                (BinaryOp::FloorDiv | BinaryOp::Mod, ValType::I64) => {
                                    let (chk_ok, done) = (asm.get_label(), asm.get_label());
                                    ld_i(&mut asm, a[1], RAX);
                                    ld_i(&mut asm, a[2], R11);
                                    asm.test(R11, R11);
                                    asm.jz(deopt_lbl);
                                    asm.cmp(R11, -1i32);
                                    asm.jnz(chk_ok);
                                    asm.mov(RCX, i64::MIN);
                                    asm.cmp(RAX, RCX);
                                    asm.jz(deopt_lbl);
                                    asm.bind_label(chk_ok);
                                    asm.cqo(RDX, RAX);
                                    asm.idiv_3(RDX, RAX, R11);
                                    asm.test(RDX, RDX);
                                    asm.jz(done);
                                    asm.mov(RCX, RDX);
                                    asm.xor_(RCX, R11);
                                    asm.jns(done);
                                    if bop == BinaryOp::FloorDiv {
                                        asm.sub(RAX, 1i32);
                                    } else {
                                        asm.add(RDX, R11);
                                    }
                                    asm.bind_label(done);
                                    st_i(
                                        &mut asm,
                                        a[0],
                                        if bop == BinaryOp::FloorDiv { RAX } else { RDX },
                                    );
                                }
                                (
                                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div,
                                    ValType::F64,
                                ) => {
                                    if bop == BinaryOp::Div {
                                        chk_nz_f64(&mut asm, a[2]);
                                    }
                                    ld_f(&mut asm, a[1], XMM15);
                                    match (bop, a[2].as_reg(), a[2].as_stack()) {
                                        (BinaryOp::Add, Some(p), _) => {
                                            asm.addsd(XMM15, xmm(p.hw_enc() as u32))
                                        }
                                        (BinaryOp::Add, _, Some(s)) => {
                                            asm.addsd(XMM15, qword_ptr(RBP, slot_off(s.index())))
                                        }
                                        (BinaryOp::Sub, Some(p), _) => {
                                            asm.subsd(XMM15, xmm(p.hw_enc() as u32))
                                        }
                                        (BinaryOp::Sub, _, Some(s)) => {
                                            asm.subsd(XMM15, qword_ptr(RBP, slot_off(s.index())))
                                        }
                                        (BinaryOp::Mul, Some(p), _) => {
                                            asm.mulsd(XMM15, xmm(p.hw_enc() as u32))
                                        }
                                        (BinaryOp::Mul, _, Some(s)) => {
                                            asm.mulsd(XMM15, qword_ptr(RBP, slot_off(s.index())))
                                        }
                                        (BinaryOp::Div, Some(p), _) => {
                                            asm.divsd(XMM15, xmm(p.hw_enc() as u32))
                                        }
                                        (BinaryOp::Div, _, Some(s)) => {
                                            asm.divsd(XMM15, qword_ptr(RBP, slot_off(s.index())))
                                        }
                                        _ => {}
                                    }
                                    st_f(&mut asm, a[0], XMM15);
                                }
                                (BinaryOp::FloorDiv, ValType::F64) => {
                                    chk_nz_f64(&mut asm, a[2]);
                                    call_tbl(&mut asm, LIBM_FLOORDIV_OFF);
                                }
                                (BinaryOp::Mod, ValType::F64) => {
                                    chk_nz_f64(&mut asm, a[2]);
                                    call_tbl(&mut asm, LIBM_MOD_OFF);
                                }
                                (BinaryOp::Math(Math2::Hypot), ValType::F64) => {
                                    call_tbl(&mut asm, LIBM_HYPOT_OFF);
                                }
                                (
                                    BinaryOp::Div | BinaryOp::Math(_),
                                    ValType::I64 | ValType::Bool,
                                )
                                | (
                                    BinaryOp::BitAnd
                                    | BinaryOp::BitOr
                                    | BinaryOp::BitXor
                                    | BinaryOp::Shl
                                    | BinaryOp::Shr,
                                    ValType::F64 | ValType::Bool,
                                )
                                | (
                                    BinaryOp::Add
                                    | BinaryOp::Sub
                                    | BinaryOp::Mul
                                    | BinaryOp::FloorDiv
                                    | BinaryOp::Mod,
                                    ValType::Bool,
                                ) => unreachable!("unverified binary ({bop:?}, {op_ty:?})"),
                            },
                            PrimOp::Compare { pred, .. } => match op_ty {
                                ValType::I64 => {
                                    ld_i(&mut asm, a[1], RAX);
                                    ld_i(&mut asm, a[2], R11);
                                    asm.cmp(RAX, R11);
                                    match pred {
                                        CmpPred::Eq => asm.setz(AL),
                                        CmpPred::Ne => asm.setnz(AL),
                                        CmpPred::Lt => asm.setl(AL),
                                        CmpPred::Le => asm.setle(AL),
                                        CmpPred::Gt => asm.setnle(AL),
                                        CmpPred::Ge => asm.setnl(AL),
                                    }
                                    asm.movzx(EAX, AL);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                ValType::F64 => {
                                    let (sl, sr) = match pred {
                                        CmpPred::Lt | CmpPred::Le => (a[2], a[1]),
                                        CmpPred::Eq | CmpPred::Ne | CmpPred::Gt | CmpPred::Ge => {
                                            (a[1], a[2])
                                        }
                                    };
                                    ld_f(&mut asm, sl, XMM15);
                                    if let Some(p) = sr.as_reg() {
                                        asm.ucomisd(XMM15, xmm(p.hw_enc() as u32));
                                    } else if let Some(s) = sr.as_stack() {
                                        asm.ucomisd(XMM15, qword_ptr(RBP, slot_off(s.index())));
                                    }
                                    match pred {
                                        CmpPred::Gt | CmpPred::Lt => {
                                            asm.setnbe(AL);
                                            asm.movzx(EAX, AL);
                                        }
                                        CmpPred::Ge | CmpPred::Le => {
                                            asm.setnb(AL);
                                            asm.movzx(EAX, AL);
                                        }
                                        CmpPred::Eq => {
                                            asm.setnp(AL);
                                            asm.setz(CL);
                                            asm.and_(AL, CL);
                                            asm.movzx(EAX, AL);
                                        }
                                        CmpPred::Ne => {
                                            asm.setp(AL);
                                            asm.setnz(CL);
                                            asm.or_(AL, CL);
                                            asm.movzx(EAX, AL);
                                        }
                                    }
                                    st_i(&mut asm, a[0], RAX);
                                }
                                ValType::Bool => unreachable!("unverified compare on bool"),
                            },
                            PrimOp::Cast { to, .. } => match (op_ty, to) {
                                (ValType::I64, ValType::F64) => {
                                    ld_i(&mut asm, a[1], RAX);
                                    asm.cvtsi2sd(XMM15, RAX);
                                    st_f(&mut asm, a[0], XMM15);
                                }
                                (ValType::F64, ValType::I64) => {
                                    ld_f(&mut asm, a[1], XMM15);
                                    asm.mov(RAX, 0xC3E0_0000_0000_0000u64 as i64);
                                    asm.movq(XMM14, RAX);
                                    asm.ucomisd(XMM15, XMM14);
                                    asm.jp(deopt_lbl);
                                    asm.jb(deopt_lbl);
                                    asm.mov(RAX, 0x43E0_0000_0000_0000u64 as i64);
                                    asm.movq(XMM14, RAX);
                                    asm.ucomisd(XMM15, XMM14);
                                    asm.jnb(deopt_lbl);
                                    asm.cvttsd2si(RAX, XMM15);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                (ValType::Bool, ValType::I64) => {
                                    ld_i(&mut asm, a[1], RAX);
                                    st_i(&mut asm, a[0], RAX);
                                }
                                (ValType::I64, ValType::I64 | ValType::Bool)
                                | (ValType::F64, ValType::F64 | ValType::Bool)
                                | (ValType::Bool, ValType::F64 | ValType::Bool) => {
                                    unreachable!("unverified cast {op_ty:?} -> {to:?}");
                                }
                            },
                            PrimOp::SafepointPoll {} => {
                                asm.mov(RAX, qword_ptr(RBP, rt_off));
                                asm.mov(R11, qword_ptr(RAX, RT_EVAL_BREAKER_PTR_OFF));
                                asm.mov(R11, qword_ptr(R11, 0));
                                asm.cmp(R11, qword_ptr(RAX, RT_CLEAN_EVAL_BREAKER_OFF));
                                asm.jnz(sp_lbl);
                            }
                        },
                    }
                }
            }
        }
    }
    asm.bind_label(deopt_lbl);
    asm.mov(EAX, STATUS_DEOPT);
    asm.jmp(epi_lbl);
    asm.bind_label(sp_lbl);
    asm.mov(EAX, STATUS_SAFEPOINT);
    asm.bind_label(epi_lbl);
    if frame_sub > 0 {
        asm.add(RSP, frame_sub as i32);
    }
    for &hw in saved.iter().rev() {
        asm.pop(gp(usize::from(hw)));
    }
    asm.pop(RBP);
    asm.ret();
    if let Some(err) = asm.error() {
        return Err(CodegenError(format!("x86_64 asm: {err:?}")));
    }
    let fin = buf
        .finish()
        .map_err(|e| CodegenError(format!("x86_64 finalize: {e:?}")))?;
    Ok((
        fin.data().to_vec(),
        PrologueCfi {
            frame_size: (8 + cs_bytes + frame_sub) as u32,
            cfa_reg: Some(6),
            saved_regs,
            prolog_end_offset,
        },
    ))
}
