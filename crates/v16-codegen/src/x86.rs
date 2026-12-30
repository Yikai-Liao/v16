// SPDX-License-Identifier: MIT
//! `x86_64` SysV ABI backend (`RAX, RCX, RDX, R11, XMM14, XMM15` reserved as emitter temps).

use std::vec::Vec;

use asmkit::x86::*;
use asmkit::{Arch, CodeBuffer, Environment, Label};
use iced_x86::{Code, Decoder, DecoderOptions, Formatter, IntelFormatter, Mnemonic};
use regalloc2::{
    Allocation, Block, Edit, Function, InstOrEdit, MachineEnv, Output, PReg, PRegSet, RegClass,
};
use v16_ir::{BinaryOp, CmpPred, Math1, PrimOp, PrologueCfi, SavedReg, UnaryOp, ValType};

use crate::abi::{
    F64_I64_MAX_BITS, F64_I64_MIN_BITS, F64Alu, F64Bin, RT_CLEAN_EVAL_BREAKER_OFF,
    RT_EVAL_BREAKER_PTR_OFF, RT_LIBM_TABLE_OFF, STATUS_DEOPT, STATUS_OK, STATUS_SAFEPOINT,
    classify_f64_bin, libm1_offset,
};
use crate::isa::{CodegenError, EmitOutput, TargetArch, TargetIsa, finish_emit};
use crate::ra::{RaFunc, RaInst, preg_set, preg_sets, used_callee_saves};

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
        preg_sets(
            &[6, 7, 8, 9, 10],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        )
    }

    fn fp_call_regs() -> (PReg, PReg) {
        (PReg::new(0, RegClass::Float), PReg::new(1, RegClass::Float))
    }

    fn emit_function(func: &RaFunc, out: &Output) -> Result<EmitOutput, CodegenError> {
        emit(func, out)
    }

    fn decode_verify(code: &[u8]) -> Result<(), CodegenError> {
        decode_x86(code, None)
    }

    fn disassemble(code: &[u8]) -> Result<Vec<String>, CodegenError> {
        let mut out = Vec::new();
        decode_x86(code, Some(&mut out))?;
        Ok(out)
    }
}

fn decode_x86(code: &[u8], mut out: Option<&mut Vec<String>>) -> Result<(), CodegenError> {
    let mut dec = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    let mut fmt = out.as_ref().map(|_| IntelFormatter::new());
    let mut consumed = 0usize;
    while dec.can_decode() {
        let inst = dec.decode();
        if inst.code() == Code::INVALID {
            return Err(CodegenError(format!("x86_64 INVALID at {consumed:#x}")));
        }
        if matches!(inst.mnemonic(), Mnemonic::Nop | Mnemonic::Fnop) {
            return Err(CodegenError(format!("x86_64 NOP at {consumed:#x}")));
        }
        if let (Some(f), Some(lines)) = (fmt.as_mut(), out.as_deref_mut()) {
            let mut s = String::new();
            f.format(&inst, &mut s);
            lines.push(s);
        }
        consumed += inst.len();
    }
    if consumed != code.len() {
        return Err(CodegenError(format!(
            "x86_64 decode mismatch: {consumed} != {}",
            code.len()
        )));
    }
    Ok(())
}

struct X86Emit<'a> {
    asm: Assembler<'a>,
    cs_bytes: i32,
    deopt_lbl: Label,
    sp_lbl: Label,
    epi_lbl: Label,
    labels: Vec<Label>,
}

impl X86Emit<'_> {
    fn rbp(&self, off: i32) -> Mem {
        qword_ptr(RBP, -(self.cs_bytes + off))
    }

    fn slot(&self, s: usize) -> Mem {
        self.rbp(32 + (s as i32) * 8)
    }

    fn ld_i(&mut self, alloc: Allocation, tmp: Gpq) {
        if let Some(p) = alloc.as_reg() {
            if p.class() == RegClass::Float {
                self.asm.movq(tmp, xmm(p.hw_enc() as u32));
            } else if gpq(p.hw_enc() as u32) != tmp {
                self.asm.mov(tmp, gpq(p.hw_enc() as u32));
            }
        } else if let Some(s) = alloc.as_stack() {
            self.asm.mov(tmp, self.slot(s.index()));
        }
    }

    fn st_i(&mut self, alloc: Allocation, src: Gpq) {
        if let Some(p) = alloc.as_reg() {
            if p.class() == RegClass::Float {
                self.asm.movq(xmm(p.hw_enc() as u32), src);
            } else if gpq(p.hw_enc() as u32) != src {
                self.asm.mov(gpq(p.hw_enc() as u32), src);
            }
        } else if let Some(s) = alloc.as_stack() {
            self.asm.mov(self.slot(s.index()), src);
        }
    }

    fn ld_f(&mut self, alloc: Allocation, tmp: Xmm) {
        if let Some(p) = alloc.as_reg()
            && p.hw_enc() as u32 != tmp.id()
        {
            self.asm.movsd(tmp, xmm(p.hw_enc() as u32));
        } else if let Some(s) = alloc.as_stack() {
            self.asm.movsd(tmp, self.slot(s.index()));
        }
    }

    fn st_f(&mut self, alloc: Allocation, src: Xmm) {
        if let Some(p) = alloc.as_reg()
            && p.hw_enc() as u32 != src.id()
        {
            self.asm.movsd(xmm(p.hw_enc() as u32), src);
        } else if let Some(s) = alloc.as_stack() {
            self.asm.movsd(self.slot(s.index()), src);
        }
    }

    fn f_reg(&mut self, alloc: Allocation, scratch: Xmm) -> Xmm {
        if let Some(p) = alloc.as_reg() {
            xmm(p.hw_enc() as u32)
        } else {
            self.ld_f(alloc, scratch);
            scratch
        }
    }

    fn ld_f_bits(&mut self, dst: Xmm, bits: u64) {
        self.asm.mov(RAX, bits as i64);
        self.asm.movq(dst, RAX);
    }

    fn call_tbl(&mut self, off: i32) {
        self.asm.mov(RAX, self.rbp(16));
        self.asm.mov(RAX, qword_ptr(RAX, RT_LIBM_TABLE_OFF));
        self.asm.call(qword_ptr(RAX, off));
    }

    fn chk_nz_f64(&mut self, alloc: Allocation) {
        let ok = self.asm.get_label();
        let r = self.f_reg(alloc, XMM14);
        self.asm.xorpd(XMM15, XMM15);
        self.asm.ucomisd(r, XMM15);
        self.asm.jp(ok);
        self.asm.jz(self.deopt_lbl);
        self.asm.bind_label(ok);
    }

    fn emit_move(&mut self, from: Allocation, to: Allocation) {
        if let Some(f) = from.as_reg() {
            match f.class() {
                RegClass::Int => self.st_i(to, gpq(f.hw_enc() as u32)),
                RegClass::Float => self.st_f(to, xmm(f.hw_enc() as u32)),
                RegClass::Vector => unreachable!(),
            }
        } else if let Some(t) = to.as_reg() {
            match t.class() {
                RegClass::Int => self.ld_i(from, gpq(t.hw_enc() as u32)),
                RegClass::Float => self.ld_f(from, xmm(t.hw_enc() as u32)),
                RegClass::Vector => unreachable!(),
            }
        } else {
            self.ld_i(from, RAX);
            self.st_i(to, RAX);
        }
    }

    fn emit_inst(&mut self, inst: RaInst, a: &[Allocation]) {
        match inst {
            RaInst::Jump(t) => self.asm.jmp(self.labels[t]),
            RaInst::BranchIf { then_bb, else_bb } => {
                self.ld_i(a[0], RAX);
                self.asm.test(RAX, RAX);
                self.asm.jnz(self.labels[then_bb]);
                self.asm.jmp(self.labels[else_bb]);
            }
            RaInst::Return | RaInst::ReturnPair => {
                self.asm.mov(R11, self.rbp(24));
                for (idx, &al) in a.iter().enumerate() {
                    self.ld_i(al, RAX);
                    self.asm.mov(qword_ptr(R11, (idx as i32) * 8), RAX);
                }
                self.asm.mov(EAX, STATUS_OK);
                self.asm.jmp(self.epi_lbl);
            }
            RaInst::Deopt => self.asm.jmp(self.deopt_lbl),
            RaInst::Op { op, op_ty, .. } => match op {
                PrimOp::Param { index } => {
                    self.asm.mov(RAX, self.rbp(8));
                    self.asm.mov(RAX, qword_ptr(RAX, i32::from(index) * 8));
                    self.st_i(a[0], RAX);
                }
                PrimOp::Constant { val } => {
                    self.asm.mov(RAX, val.to_val().to_bits() as i64);
                    self.st_i(a[0], RAX);
                }
                PrimOp::Unary { op: uop, .. } => self.emit_unary(uop, op_ty, a),
                PrimOp::Binary { op: bop, .. } => self.emit_binary(bop, op_ty, a),
                PrimOp::Compare { pred, .. } => self.emit_compare(pred, op_ty, a),
                PrimOp::Cast { to, .. } => self.emit_cast(op_ty, to, a),
                PrimOp::SafepointPoll {} => {
                    self.asm.mov(RAX, self.rbp(16));
                    self.asm.mov(R11, qword_ptr(RAX, RT_EVAL_BREAKER_PTR_OFF));
                    self.asm.mov(R11, qword_ptr(R11, 0));
                    self.asm.cmp(R11, qword_ptr(RAX, RT_CLEAN_EVAL_BREAKER_OFF));
                    self.asm.jnz(self.sp_lbl);
                }
            },
        }
    }

    fn emit_unary(&mut self, uop: UnaryOp, op_ty: ValType, a: &[Allocation]) {
        match op_ty {
            ValType::I64 => {
                self.ld_i(a[1], RAX);
                match uop {
                    UnaryOp::Neg => {
                        self.asm.neg(RAX);
                        self.asm.jo(self.deopt_lbl);
                    }
                    UnaryOp::Abs => {
                        let ok = self.asm.get_label();
                        self.asm.test(RAX, RAX);
                        self.asm.jns(ok);
                        self.asm.neg(RAX);
                        self.asm.jo(self.deopt_lbl);
                        self.asm.bind_label(ok);
                    }
                    UnaryOp::BitNot => self.asm.not_(RAX),
                    UnaryOp::Math(_) => unreachable!("unverified i64 unary {uop:?}"),
                }
                self.st_i(a[0], RAX);
            }
            ValType::F64 => match uop {
                UnaryOp::Neg | UnaryOp::Abs => {
                    self.ld_i(a[1], RAX);
                    if uop == UnaryOp::Neg {
                        self.asm.mov(R11, i64::MIN);
                        self.asm.xor_(RAX, R11);
                    } else {
                        self.asm.mov(R11, i64::MAX);
                        self.asm.and_(RAX, R11);
                    }
                    self.st_i(a[0], RAX);
                }
                UnaryOp::Math(func) => {
                    if func == Math1::Sqrt {
                        self.asm.xorpd(XMM15, XMM15);
                        self.asm.ucomisd(XMM15, XMM0);
                        self.asm.jnbe(self.deopt_lbl);
                    }
                    self.call_tbl(libm1_offset(func));
                }
                UnaryOp::BitNot => unreachable!("unverified f64 unary {uop:?}"),
            },
            ValType::Bool => unreachable!("unverified bool unary {uop:?}"),
        }
    }

    fn emit_binary(&mut self, bop: BinaryOp, op_ty: ValType, a: &[Allocation]) {
        match op_ty {
            ValType::I64 => {
                self.ld_i(a[1], RAX);
                let rhs = if matches!(bop, BinaryOp::Shl | BinaryOp::Shr) {
                    RCX
                } else {
                    R11
                };
                self.ld_i(a[2], rhs);
                let mut dst = RAX;
                match bop {
                    BinaryOp::Add => {
                        self.asm.add(RAX, R11);
                        self.asm.jo(self.deopt_lbl);
                    }
                    BinaryOp::Sub => {
                        self.asm.sub(RAX, R11);
                        self.asm.jo(self.deopt_lbl);
                    }
                    BinaryOp::Mul => {
                        self.asm.imul(RAX, R11);
                        self.asm.jo(self.deopt_lbl);
                    }
                    BinaryOp::BitAnd => self.asm.and_(RAX, R11),
                    BinaryOp::BitOr => self.asm.or_(RAX, R11),
                    BinaryOp::BitXor => self.asm.xor_(RAX, R11),
                    BinaryOp::Shl => {
                        self.asm.cmp(RCX, 64i32);
                        self.asm.jnb(self.deopt_lbl);
                        self.asm.mov(R11, RAX);
                        self.asm.sal(RAX, CL);
                        self.asm.mov(RDX, RAX);
                        self.asm.sar(RDX, CL);
                        self.asm.cmp(RDX, R11);
                        self.asm.jnz(self.deopt_lbl);
                    }
                    BinaryOp::Shr => {
                        let ok = self.asm.get_label();
                        self.asm.test(RCX, RCX);
                        self.asm.js(self.deopt_lbl);
                        self.asm.cmp(RCX, 63i32);
                        self.asm.jle(ok);
                        self.asm.mov(RCX, 63i32);
                        self.asm.bind_label(ok);
                        self.asm.sar(RAX, CL);
                    }
                    BinaryOp::FloorDiv | BinaryOp::Mod => {
                        let (chk_ok, done) = (self.asm.get_label(), self.asm.get_label());
                        self.asm.test(R11, R11);
                        self.asm.jz(self.deopt_lbl);
                        self.asm.cmp(R11, -1i32);
                        self.asm.jnz(chk_ok);
                        self.asm.mov(RCX, i64::MIN);
                        self.asm.cmp(RAX, RCX);
                        self.asm.jz(self.deopt_lbl);
                        self.asm.bind_label(chk_ok);
                        self.asm.cqo(RDX, RAX);
                        self.asm.idiv_3(RDX, RAX, R11);
                        self.asm.test(RDX, RDX);
                        self.asm.jz(done);
                        self.asm.mov(RCX, RDX);
                        self.asm.xor_(RCX, R11);
                        self.asm.jns(done);
                        if bop == BinaryOp::FloorDiv {
                            self.asm.sub(RAX, 1i32);
                        } else {
                            self.asm.add(RDX, R11);
                        }
                        self.asm.bind_label(done);
                        if bop == BinaryOp::Mod {
                            dst = RDX;
                        }
                    }
                    BinaryOp::Div | BinaryOp::Math(_) => {
                        unreachable!("unverified i64 binary {bop:?}")
                    }
                }
                self.st_i(a[0], dst);
            }
            ValType::F64 => match classify_f64_bin(bop).expect("verified f64 binary") {
                F64Bin::Libm(off, chk_nz) => {
                    if chk_nz {
                        self.chk_nz_f64(a[2]);
                    }
                    self.call_tbl(off);
                }
                F64Bin::Alu(alu) => {
                    if matches!(alu, F64Alu::Div) {
                        self.chk_nz_f64(a[2]);
                    }
                    self.ld_f(a[1], XMM15);
                    let rhs = self.f_reg(a[2], XMM14);
                    match alu {
                        F64Alu::Add => self.asm.addsd(XMM15, rhs),
                        F64Alu::Sub => self.asm.subsd(XMM15, rhs),
                        F64Alu::Mul => self.asm.mulsd(XMM15, rhs),
                        F64Alu::Div => self.asm.divsd(XMM15, rhs),
                    }
                    self.st_f(a[0], XMM15);
                }
            },
            ValType::Bool => unreachable!("unverified bool binary {bop:?}"),
        }
    }

    fn emit_compare(&mut self, pred: CmpPred, op_ty: ValType, a: &[Allocation]) {
        match op_ty {
            ValType::I64 => {
                self.ld_i(a[1], RAX);
                self.ld_i(a[2], R11);
                self.asm.cmp(RAX, R11);
                match pred {
                    CmpPred::Eq => self.asm.setz(AL),
                    CmpPred::Ne => self.asm.setnz(AL),
                    CmpPred::Lt => self.asm.setl(AL),
                    CmpPred::Le => self.asm.setle(AL),
                    CmpPred::Gt => self.asm.setnle(AL),
                    CmpPred::Ge => self.asm.setnl(AL),
                }
            }
            ValType::F64 => {
                let (sl, sr) = match pred {
                    CmpPred::Lt | CmpPred::Le => (a[2], a[1]),
                    CmpPred::Eq | CmpPred::Ne | CmpPred::Gt | CmpPred::Ge => (a[1], a[2]),
                };
                self.ld_f(sl, XMM15);
                let sr = self.f_reg(sr, XMM14);
                self.asm.ucomisd(XMM15, sr);
                match pred {
                    CmpPred::Gt | CmpPred::Lt => self.asm.setnbe(AL),
                    CmpPred::Ge | CmpPred::Le => self.asm.setnb(AL),
                    CmpPred::Eq => {
                        self.asm.setnp(AL);
                        self.asm.setz(CL);
                        self.asm.and_(AL, CL);
                    }
                    CmpPred::Ne => {
                        self.asm.setp(AL);
                        self.asm.setnz(CL);
                        self.asm.or_(AL, CL);
                    }
                }
            }
            ValType::Bool => unreachable!("unverified compare on bool"),
        }
        self.asm.movzx(EAX, AL);
        self.st_i(a[0], RAX);
    }

    fn emit_cast(&mut self, op_ty: ValType, to: ValType, a: &[Allocation]) {
        match (op_ty, to) {
            (ValType::I64, ValType::F64) => {
                self.ld_i(a[1], RAX);
                self.asm.cvtsi2sd(XMM15, RAX);
                self.st_f(a[0], XMM15);
            }
            (ValType::F64, ValType::I64) => {
                self.ld_f(a[1], XMM15);
                self.ld_f_bits(XMM14, F64_I64_MIN_BITS);
                self.asm.ucomisd(XMM15, XMM14);
                self.asm.jp(self.deopt_lbl);
                self.asm.jb(self.deopt_lbl);
                self.ld_f_bits(XMM14, F64_I64_MAX_BITS);
                self.asm.ucomisd(XMM15, XMM14);
                self.asm.jnb(self.deopt_lbl);
                self.asm.cvttsd2si(RAX, XMM15);
                self.st_i(a[0], RAX);
            }
            (ValType::Bool, ValType::I64) => {
                self.ld_i(a[1], RAX);
                self.st_i(a[0], RAX);
            }
            _ => unreachable!("unverified cast {op_ty:?} -> {to:?}"),
        }
    }
}

fn emit(func: &RaFunc, out: &Output) -> Result<EmitOutput, CodegenError> {
    let saved = used_callee_saves(out, &[3, 12, 13, 14, 15]);
    let cs_bytes = saved.len() * 8;
    let local_bytes = 24 + out.num_spillslots * 8;
    let frame_sub = ((cs_bytes + local_bytes + 15) & !15) - cs_bytes;

    let mut buf = CodeBuffer::new(Environment::new(Arch::X64));
    let mut asm = Assembler::new(&mut buf);
    let (deopt_lbl, sp_lbl, epi_lbl) = (asm.get_label(), asm.get_label(), asm.get_label());
    let labels = (0..func.num_blocks()).map(|_| asm.get_label()).collect();
    let mut em = X86Emit {
        asm,
        cs_bytes: cs_bytes as i32,
        deopt_lbl,
        sp_lbl,
        epi_lbl,
        labels,
    };

    em.asm.push(RBP);
    em.asm.mov(RBP, RSP);
    let mut saved_regs = vec![SavedReg {
        dwarf_reg: 6,
        cfa_offset: -16,
    }];
    for (i, &hw) in saved.iter().enumerate() {
        em.asm.push(gpq(u32::from(hw)));
        saved_regs.push(SavedReg {
            dwarf_reg: u16::from(hw),
            cfa_offset: -16 - ((i as i32 + 1) * 8),
        });
    }
    if frame_sub > 0 {
        em.asm.sub(RSP, frame_sub as i32);
    }
    em.asm.mov(em.rbp(8), RDI);
    em.asm.mov(em.rbp(16), RSI);
    em.asm.mov(em.rbp(24), RDX);
    let prolog_end_offset = em.asm.data().len() as u32;

    let mut loc_labels = Vec::new();
    for bi in 0..func.num_blocks() {
        em.asm.bind_label(em.labels[bi]);
        for item in out.block_insts_and_edits(func, Block::new(bi)) {
            match item {
                InstOrEdit::Edit(&Edit::Move { from, to }) => em.emit_move(from, to),
                InstOrEdit::Inst(inst) => {
                    let ri = func.insts[inst.index()];
                    if let RaInst::Op { node, .. } = ri {
                        let lbl = em.asm.get_label();
                        em.asm.bind_label(lbl);
                        loc_labels.push((lbl, node));
                    }
                    em.emit_inst(ri, out.inst_allocs(inst));
                }
            }
        }
    }

    em.asm.bind_label(em.deopt_lbl);
    em.asm.mov(EAX, STATUS_DEOPT);
    em.asm.jmp(em.epi_lbl);
    em.asm.bind_label(em.sp_lbl);
    em.asm.mov(EAX, STATUS_SAFEPOINT);
    em.asm.bind_label(em.epi_lbl);
    if frame_sub > 0 {
        em.asm.add(RSP, frame_sub as i32);
    }
    for &hw in saved.iter().rev() {
        em.asm.pop(gpq(u32::from(hw)));
    }
    em.asm.pop(RBP);
    em.asm.ret();
    if let Some(err) = em.asm.error() {
        return Err(CodegenError(format!("x86_64 asm error: {err:?}")));
    }
    let cfi = PrologueCfi {
        frame_size: (8 + cs_bytes + frame_sub) as u32,
        cfa_reg: Some(6),
        saved_regs,
        prolog_end_offset,
    };
    finish_emit(buf, "x86_64", cfi, &loc_labels)
}
