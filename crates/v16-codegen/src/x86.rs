// SPDX-License-Identifier: MIT
//! `x86_64` SysV ABI backend (`R11, XMM14, XMM15` emitter temps; `R10, XMM13` RA scratch).
// Ref: System V AMD64 ABI + Cranelift regalloc2 (bytecodealliance/regalloc2) — fixed RAX/RCX/RDX constraints only on idiv/shl/shr and reg_reuse_def 2-addr pure ops
// Ref: Intel SDM Vol. 2 (UCOMISD/SSE2 bitwise sign-bit ops) — NaN-safe fused FP compare-branch and XMM-domain f64 neg/abs

use std::vec::Vec;

use asmkit::x86::*;
use asmkit::{Arch, CodeBuffer, Environment, Label};
use iced_x86::{Code, Decoder, DecoderOptions, Formatter, IntelFormatter, Mnemonic};
use regalloc2::{
    Allocation, Block, Edit, Function, InstOrEdit, MachineEnv, Output, PReg, PRegSet, RegClass,
};
use v16_ir::{BinaryOp, CmpPred, MathGuard, PrimOp, PrologueCfi, SavedReg, UnaryOp, ValType};

use crate::abi::{
    F64_I64_MAX_BITS, F64_I64_MIN_BITS, F64Alu, F64Bin, RT_CLEAN_EVAL_BREAKER_OFF,
    RT_EVAL_BREAKER_PTR_OFF, RT_LIBM_TABLE_OFF, STATUS_DEOPT, STATUS_OK, STATUS_SAFEPOINT,
    classify_f64_bin, libm1_offset,
};
use crate::isa::{CodegenError, EmitOutput, TargetArch, TargetIsa, finish_emit};
use crate::ra::{
    BranchPlan, RaFunc, RaInst, branch_plan, compute_layout, invert_pred, preg_set, preg_sets,
    used_callee_saves,
};

const RT_REG_HW: u8 = 15;

/// `x86_64` SysV backend implementing [`TargetIsa`].
pub struct X86_64;

impl TargetIsa for X86_64 {
    const ARCH: TargetArch = TargetArch::X86_64;
    const THREE_ADDR: bool = false;

    /// `RAX/RCX/RDX` are allocatable (fixed only on `idiv`/`shl`/`shr`), leaving `R10/XMM13`
    /// as regalloc scratch and `R11/XMM14/XMM15` as emitter scratch.
    fn machine_env() -> MachineEnv {
        MachineEnv {
            preferred_regs_by_class: [
                preg_set(RegClass::Int, &[0, 1, 2, 6, 7, 8, 9]),
                preg_set(RegClass::Float, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
                PRegSet::empty(),
            ],
            non_preferred_regs_by_class: [
                preg_set(RegClass::Int, &[3, 12, 13, 14, RT_REG_HW]),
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
            &[0, 1, 2, 6, 7, 8, 9, 10],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        )
    }

    fn fp_call_regs() -> (PReg, PReg) {
        (PReg::new(0, RegClass::Float), PReg::new(1, RegClass::Float))
    }

    fn fixed_op_regs(op: PrimOp, op_ty: ValType) -> (Option<PReg>, [Option<PReg>; 2], PRegSet) {
        if op_ty == ValType::I64
            && let PrimOp::Binary { op: bop, .. } = op
        {
            let rax = PReg::new(0, RegClass::Int);
            let rcx = PReg::new(1, RegClass::Int);
            let rdx = PReg::new(2, RegClass::Int);
            if bop == BinaryOp::FloorDiv {
                return (Some(rax), [Some(rax), None], preg_set(RegClass::Int, &[2]));
            }
            if bop == BinaryOp::Mod {
                return (Some(rdx), [Some(rax), None], preg_set(RegClass::Int, &[0]));
            }
            if matches!(bop, BinaryOp::Shl | BinaryOp::Shr) {
                return (None, [None, Some(rcx)], PRegSet::empty());
            }
        }
        (None, [None, None], PRegSet::empty())
    }

    fn pinned_rt_reg() -> Option<u8> {
        Some(RT_REG_HW)
    }
    fn fits_alu_imm(imm: i64) -> bool {
        i32::try_from(imm).is_ok()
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

fn i_reg(alloc: Allocation) -> Gpq {
    let p = alloc.as_reg().expect("reg operand");
    debug_assert_eq!(p.class(), RegClass::Int);
    gpq(p.hw_enc() as u32)
}

fn f_reg(alloc: Allocation) -> Xmm {
    let p = alloc.as_reg().expect("reg operand");
    debug_assert_eq!(p.class(), RegClass::Float);
    xmm(p.hw_enc() as u32)
}

struct X86Emit<'a> {
    asm: Assembler<'a>,
    cs_bytes: i32,
    deopt_lbl: Label,
    sp_lbl: Label,
    epi_lbl: Label,
    labels: Vec<Label>,
    redir: Vec<usize>,
}

impl X86Emit<'_> {
    fn rbp(&self, off: i32) -> Mem {
        qword_ptr(RBP, -(self.cs_bytes + off))
    }
    fn slot(&self, s: usize) -> Mem {
        self.rbp(32 + (s as i32) * 8)
    }

    fn ld_mem(&mut self, alloc: Allocation, src: Mem) {
        let p = alloc.as_reg().expect("reg operand");
        if p.class() == RegClass::Float {
            self.asm.movsd(xmm(p.hw_enc() as u32), src);
        } else {
            self.asm.mov(gpq(p.hw_enc() as u32), src);
        }
    }

    fn st_mem(&mut self, dst: Mem, alloc: Allocation) {
        let p = alloc.as_reg().expect("reg operand");
        if p.class() == RegClass::Float {
            self.asm.movsd(dst, xmm(p.hw_enc() as u32));
        } else {
            self.asm.mov(dst, gpq(p.hw_enc() as u32));
        }
    }

    fn cp_i(&mut self, dst: Gpq, src: Gpq) {
        if dst != src {
            self.asm.mov(dst, src);
        }
    }

    fn cp_f(&mut self, dst: Xmm, src: Xmm) {
        if dst != src {
            self.asm.movsd(dst, src);
        }
    }

    fn ld_f_bits(&mut self, dst: Xmm, bits: u64) {
        self.asm.mov(R11, bits as i64);
        self.asm.movq(dst, R11);
    }

    fn call_tbl(&mut self, off: i32) {
        self.asm
            .mov(R11, qword_ptr(gpq(u32::from(RT_REG_HW)), RT_LIBM_TABLE_OFF));
        self.asm.call(qword_ptr(R11, off));
    }

    fn chk_nz_f64(&mut self, alloc: Allocation) {
        let ok = self.asm.get_label();
        self.asm.xorpd(XMM15, XMM15);
        self.asm.ucomisd(f_reg(alloc), XMM15);
        self.asm.jp(ok);
        self.asm.jz(self.deopt_lbl);
        self.asm.bind_label(ok);
    }

    fn cmp_i(&mut self, lhs: Allocation, rhs: Option<Allocation>, imm: Option<i64>) {
        let l = i_reg(lhs);
        match imm {
            Some(c) => self.asm.cmp(l, c as i32),
            None => self.asm.cmp(l, i_reg(rhs.expect("rhs"))),
        }
    }

    fn jcc_i(&mut self, pred: CmpPred, lbl: Label) {
        match pred {
            CmpPred::Eq => self.asm.jz(lbl),
            CmpPred::Ne => self.asm.jnz(lbl),
            CmpPred::Lt => self.asm.jl(lbl),
            CmpPred::Le => self.asm.jle(lbl),
            CmpPred::Gt => self.asm.jnle(lbl),
            CmpPred::Ge => self.asm.jnl(lbl),
        }
    }

    fn emit_move(&mut self, from: Allocation, to: Allocation) {
        match (from.as_reg(), to.as_reg()) {
            (Some(f), Some(t)) if f == t => {}
            (Some(f), Some(t)) if f.class() == RegClass::Float => {
                self.asm
                    .movsd(xmm(t.hw_enc() as u32), xmm(f.hw_enc() as u32));
            }
            (Some(f), Some(t)) => self.asm.mov(gpq(t.hw_enc() as u32), gpq(f.hw_enc() as u32)),
            (Some(_), None) => self.st_mem(self.slot(to.as_stack().expect("s").index()), from),
            (None, Some(_)) => self.ld_mem(to, self.slot(from.as_stack().expect("s").index())),
            (None, None) => {
                self.asm
                    .mov(R11, self.slot(from.as_stack().expect("s").index()));
                self.asm
                    .mov(self.slot(to.as_stack().expect("s").index()), R11);
            }
        }
    }

    fn emit_f_branch(&mut self, pred: CmpPred, target: Label) {
        match pred {
            CmpPred::Gt => self.asm.jnbe(target),
            CmpPred::Ge => self.asm.jnb(target),
            CmpPred::Le => self.asm.jbe(target),
            CmpPred::Lt => self.asm.jb(target),
            CmpPred::Eq => {
                let skip = self.asm.get_label();
                self.asm.jp(skip);
                self.asm.jz(target);
                self.asm.bind_label(skip);
            }
            CmpPred::Ne => {
                self.asm.jp(target);
                self.asm.jnz(target);
            }
        }
    }

    fn emit_f_cmp(&mut self, pred: CmpPred, a: Allocation, b: Allocation) -> CmpPred {
        let (base, sl, sr) = if pred == CmpPred::Lt {
            (CmpPred::Gt, b, a)
        } else if pred == CmpPred::Le {
            (CmpPred::Ge, b, a)
        } else {
            (pred, a, b)
        };
        self.asm.ucomisd(f_reg(sl), f_reg(sr));
        base
    }

    fn emit_inst(&mut self, inst: RaInst, a: &[Allocation], next_bb: Option<usize>) {
        match inst {
            RaInst::Jump(t) => {
                let tgt = self.redir[t];
                if Some(tgt) != next_bb {
                    self.asm.jmp(self.labels[tgt]);
                }
            }
            RaInst::Branch {
                cmp,
                then_bb,
                else_bb,
            } => {
                let (is_else, tgt, fb) = match branch_plan(&self.redir, then_bb, else_bb, next_bb) {
                    BranchPlan::Fallthrough => return,
                    BranchPlan::Jump(t) => return self.asm.jmp(self.labels[t]),
                    BranchPlan::Else { target } => (true, self.labels[target], None),
                    BranchPlan::Then { target, fallback } => {
                        (false, self.labels[target], fallback.map(|b| self.labels[b]))
                    }
                };
                match cmp {
                    None => {
                        let r = i_reg(a[0]);
                        self.asm.test(r, r);
                        self.jcc_i(if is_else { CmpPred::Eq } else { CmpPred::Ne }, tgt);
                    }
                    Some(c) if c.op_ty == ValType::I64 => {
                        self.cmp_i(a[0], a.get(1).copied(), c.imm);
                        self.jcc_i(if is_else { invert_pred(c.pred) } else { c.pred }, tgt);
                    }
                    Some(c) => {
                        let base = self.emit_f_cmp(c.pred, a[0], a[1]);
                        self.emit_f_branch(if is_else { invert_pred(base) } else { base }, tgt);
                    }
                }
                if let Some(fb_lbl) = fb {
                    self.asm.jmp(fb_lbl);
                }
            }
            RaInst::Return | RaInst::ReturnTuple => {
                self.asm.mov(R11, self.rbp(24));
                for (idx, &al) in a.iter().enumerate() {
                    if al.is_reg() {
                        self.st_mem(qword_ptr(R11, (idx as i32) * 8), al);
                    }
                }
                for (idx, &al) in a.iter().enumerate() {
                    if let Some(s) = al.as_stack() {
                        self.asm.mov(RAX, self.slot(s.index()));
                        self.asm.mov(qword_ptr(R11, (idx as i32) * 8), RAX);
                    }
                }
                self.asm.mov(EAX, STATUS_OK);
                self.asm.jmp(self.epi_lbl);
            }
            RaInst::Deopt => self.asm.jmp(self.deopt_lbl),
            RaInst::Op { op, op_ty, imm, .. } => match op {
                PrimOp::Param { index } => {
                    self.asm.mov(R11, self.rbp(8));
                    self.ld_mem(a[0], qword_ptr(R11, i32::from(index) * 8));
                }
                PrimOp::Constant { val } => {
                    let (bits, p) = (val.to_val().to_bits(), a[0].as_reg().expect("reg"));
                    let hw = p.hw_enc() as u32;
                    match (p.class(), bits) {
                        (RegClass::Float, 0) => self.asm.xorpd(xmm(hw), xmm(hw)),
                        (RegClass::Float, _) => self.ld_f_bits(xmm(hw), bits),
                        (RegClass::Int, 0) => self.asm.xor_(gpd(hw), gpd(hw)),
                        (RegClass::Int, _) => self.asm.mov(gpq(hw), bits as i64),
                        (RegClass::Vector, _) => unreachable!(),
                    }
                }
                PrimOp::Unary { op: uop, .. } => self.emit_unary(uop, op_ty, a),
                PrimOp::Binary { op: bop, .. } => self.emit_binary(bop, op_ty, imm, a),
                PrimOp::Compare { pred, .. } => self.emit_compare(pred, op_ty, imm, a),
                PrimOp::Cast { to, .. } => self.emit_cast(op_ty, to, a),
                PrimOp::SafepointPoll {} => {
                    let rt = gpq(u32::from(RT_REG_HW));
                    self.asm.mov(R11, qword_ptr(rt, RT_EVAL_BREAKER_PTR_OFF));
                    self.asm.mov(R11, qword_ptr(R11, 0));
                    self.asm.cmp(R11, qword_ptr(rt, RT_CLEAN_EVAL_BREAKER_OFF));
                    self.asm.jnz(self.sp_lbl);
                }
            },
        }
    }

    fn emit_math_guard(&mut self, guard: MathGuard) {
        // `ucomisd` sets ZF=PF=CF=1 on NaN: `jnb`/`jnbe` are NOT taken, `jbe`/`jp` jump to `ok`.
        let abs_xmm0 = |em: &mut Self| {
            em.asm.movsd(XMM14, XMM0);
            em.asm.pcmpeqd(XMM15, XMM15);
            em.asm.psrlq(XMM15, 1u8);
            em.asm.andpd(XMM14, XMM15);
            XMM14
        };
        let chk_exp_max = |em: &mut Self, x: Xmm, max_bits: u64| {
            let ok = em.asm.get_label();
            em.ld_f_bits(XMM15, max_bits);
            em.asm.ucomisd(x, XMM15);
            em.asm.jbe(ok);
            em.ld_f_bits(XMM15, f64::INFINITY.to_bits());
            em.asm.ucomisd(x, XMM15);
            em.asm.jb(em.deopt_lbl);
            em.asm.bind_label(ok);
        };
        match guard {
            MathGuard::None => {}
            MathGuard::NonNeg | MathGuard::Pos => {
                self.asm.xorpd(XMM15, XMM15);
                self.asm.ucomisd(XMM15, XMM0);
                if guard == MathGuard::NonNeg {
                    self.asm.jnbe(self.deopt_lbl);
                } else {
                    self.asm.jnb(self.deopt_lbl);
                }
            }
            MathGuard::GeOne | MathGuard::GtNegOne => {
                let bound = if guard == MathGuard::GeOne {
                    1.0_f64
                } else {
                    -1.0
                };
                self.ld_f_bits(XMM15, bound.to_bits());
                self.asm.ucomisd(XMM15, XMM0);
                if guard == MathGuard::GeOne {
                    self.asm.jnbe(self.deopt_lbl);
                } else {
                    self.asm.jnb(self.deopt_lbl);
                }
            }
            MathGuard::Finite => {
                let ok = self.asm.get_label();
                let a = abs_xmm0(self);
                self.ld_f_bits(XMM15, f64::INFINITY.to_bits());
                self.asm.ucomisd(a, XMM15);
                self.asm.jp(ok);
                self.asm.jz(self.deopt_lbl);
                self.asm.bind_label(ok);
            }
            MathGuard::Unit | MathGuard::OpenUnit => {
                let a = abs_xmm0(self);
                self.ld_f_bits(XMM15, 1.0_f64.to_bits());
                self.asm.ucomisd(a, XMM15);
                if guard == MathGuard::Unit {
                    self.asm.jnbe(self.deopt_lbl);
                } else {
                    self.asm.jnb(self.deopt_lbl);
                }
            }
            MathGuard::ExpMax(bits) => chk_exp_max(self, XMM0, bits),
            MathGuard::AbsExpMax(bits) => {
                let a = abs_xmm0(self);
                chk_exp_max(self, a, bits);
            }
        }
    }

    fn emit_unary(&mut self, uop: UnaryOp, op_ty: ValType, a: &[Allocation]) {
        match op_ty {
            ValType::I64 => {
                let (dst, src) = (i_reg(a[0]), i_reg(a[1]));
                self.cp_i(dst, src);
                match uop {
                    UnaryOp::Neg => {
                        self.asm.neg(dst);
                        self.asm.jo(self.deopt_lbl);
                    }
                    UnaryOp::Abs => {
                        let ok = self.asm.get_label();
                        self.asm.test(dst, dst);
                        self.asm.jns(ok);
                        self.asm.neg(dst);
                        self.asm.jo(self.deopt_lbl);
                        self.asm.bind_label(ok);
                    }
                    UnaryOp::BitNot => self.asm.not_(dst),
                    UnaryOp::Math(_) => unreachable!("unverified i64 unary {uop:?}"),
                }
            }
            ValType::F64 => match uop {
                UnaryOp::Neg | UnaryOp::Abs => {
                    let (dst, src) = (f_reg(a[0]), f_reg(a[1]));
                    self.cp_f(dst, src);
                    self.asm.pcmpeqd(XMM15, XMM15);
                    if uop == UnaryOp::Neg {
                        self.asm.psllq(XMM15, 63u8);
                        self.asm.xorpd(dst, XMM15);
                    } else {
                        self.asm.psrlq(XMM15, 1u8);
                        self.asm.andpd(dst, XMM15);
                    }
                }
                UnaryOp::Math(func) => {
                    self.emit_math_guard(func.guard());
                    self.call_tbl(libm1_offset(func));
                }
                UnaryOp::BitNot => unreachable!("unverified f64 unary {uop:?}"),
            },
            ValType::Bool => unreachable!("unverified bool unary {uop:?}"),
        }
    }

    fn emit_binary(&mut self, bop: BinaryOp, op_ty: ValType, imm: Option<i64>, a: &[Allocation]) {
        match op_ty {
            ValType::I64 => match bop {
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
                    let dst = i_reg(a[0]);
                    self.cp_i(dst, i_reg(a[1]));
                    match (bop, imm) {
                        (BinaryOp::Add, Some(c)) => self.asm.add(dst, c as i32),
                        (BinaryOp::Sub, Some(c)) => self.asm.sub(dst, c as i32),
                        (BinaryOp::Add, None) => self.asm.add(dst, i_reg(a[2])),
                        (BinaryOp::Sub, None) => self.asm.sub(dst, i_reg(a[2])),
                        (_, None) => self.asm.imul(dst, i_reg(a[2])),
                        (_, Some(_)) => unreachable!("mul imm folded"),
                    }
                    self.asm.jo(self.deopt_lbl);
                }
                BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                    let (dst, rhs) = (i_reg(a[0]), i_reg(a[2]));
                    self.cp_i(dst, i_reg(a[1]));
                    if bop == BinaryOp::BitAnd {
                        self.asm.and_(dst, rhs);
                    } else if bop == BinaryOp::BitOr {
                        self.asm.or_(dst, rhs);
                    } else {
                        self.asm.xor_(dst, rhs);
                    }
                }
                BinaryOp::Shl => {
                    let (dst, lhs) = (i_reg(a[0]), i_reg(a[1]));
                    self.asm.cmp(RCX, 64i32);
                    self.asm.jnb(self.deopt_lbl);
                    self.asm.mov(dst, lhs);
                    self.asm.sal(dst, CL);
                    self.asm.mov(R11, dst);
                    self.asm.sar(R11, CL);
                    self.asm.cmp(R11, lhs);
                    self.asm.jnz(self.deopt_lbl);
                }
                BinaryOp::Shr => {
                    let (dst, ok, done) = (i_reg(a[0]), self.asm.get_label(), self.asm.get_label());
                    self.asm.test(RCX, RCX);
                    self.asm.js(self.deopt_lbl);
                    self.asm.mov(dst, i_reg(a[1]));
                    self.asm.cmp(RCX, 63i32);
                    self.asm.jle(ok);
                    self.asm.sar(dst, 63u8);
                    self.asm.jmp(done);
                    self.asm.bind_label(ok);
                    self.asm.sar(dst, CL);
                    self.asm.bind_label(done);
                }
                BinaryOp::FloorDiv | BinaryOp::Mod => {
                    let (do_idiv, done) = (self.asm.get_label(), self.asm.get_label());
                    self.asm.mov(R11, i_reg(a[2]));
                    self.asm.test(R11, R11);
                    self.asm.jz(self.deopt_lbl);
                    self.asm.cmp(R11, -1i32);
                    self.asm.jnz(do_idiv);
                    self.asm.mov(R11, i64::MIN);
                    self.asm.cmp(RAX, R11);
                    self.asm.jz(self.deopt_lbl);
                    if bop == BinaryOp::FloorDiv {
                        self.asm.neg(RAX)
                    } else {
                        self.asm.xor_(EDX, EDX)
                    }
                    self.asm.jmp(done);
                    self.asm.bind_label(do_idiv);
                    self.asm.cqo(RDX, RAX);
                    self.asm.idiv_3(RDX, RAX, R11);
                    self.asm.test(RDX, RDX);
                    self.asm.jz(done);
                    self.asm.xor_(R11, RDX);
                    self.asm.jns(done);
                    if bop == BinaryOp::FloorDiv {
                        self.asm.sub(RAX, 1i32);
                    } else {
                        self.asm.xor_(R11, RDX);
                        self.asm.add(RDX, R11);
                    }
                    self.asm.bind_label(done);
                }
                BinaryOp::Div | BinaryOp::Math(_) => unreachable!("unverified i64 binary {bop:?}"),
            },
            ValType::F64 => match classify_f64_bin(bop).expect("verified f64 binary") {
                F64Bin::Libm(off, chk_nz) => {
                    if chk_nz {
                        self.chk_nz_f64(a[2]);
                    }
                    self.call_tbl(off);
                }
                F64Bin::Pow(off) => {
                    self.call_tbl(off);
                    self.asm.test(RDX, RDX);
                    self.asm.jz(self.deopt_lbl);
                    self.asm.movq(XMM0, RAX);
                }
                F64Bin::Alu(alu) => {
                    if matches!(alu, F64Alu::Div) {
                        self.chk_nz_f64(a[2]);
                    }
                    let (dst, rhs) = (f_reg(a[0]), f_reg(a[2]));
                    self.cp_f(dst, f_reg(a[1]));
                    match alu {
                        F64Alu::Add => self.asm.addsd(dst, rhs),
                        F64Alu::Sub => self.asm.subsd(dst, rhs),
                        F64Alu::Mul => self.asm.mulsd(dst, rhs),
                        F64Alu::Div => self.asm.divsd(dst, rhs),
                    }
                }
            },
            ValType::Bool => unreachable!("unverified bool binary {bop:?}"),
        }
    }

    fn emit_compare(&mut self, pred: CmpPred, op_ty: ValType, imm: Option<i64>, a: &[Allocation]) {
        let hw = a[0].as_reg().expect("reg operand").hw_enc() as u32;
        let db = gpb_lo(hw);
        match op_ty {
            ValType::I64 => {
                self.cmp_i(a[1], a.get(2).copied(), imm);
                match pred {
                    CmpPred::Eq => self.asm.setz(db),
                    CmpPred::Ne => self.asm.setnz(db),
                    CmpPred::Lt => self.asm.setl(db),
                    CmpPred::Le => self.asm.setle(db),
                    CmpPred::Gt => self.asm.setnle(db),
                    CmpPred::Ge => self.asm.setnl(db),
                }
            }
            ValType::F64 => {
                self.emit_f_cmp(pred, a[1], a[2]);
                match pred {
                    CmpPred::Gt | CmpPred::Lt => self.asm.setnbe(db),
                    CmpPred::Ge | CmpPred::Le => self.asm.setnb(db),
                    CmpPred::Eq => {
                        self.asm.setnp(R11B);
                        self.asm.setz(db);
                        self.asm.and_(db, R11B);
                    }
                    CmpPred::Ne => {
                        self.asm.setp(R11B);
                        self.asm.setnz(db);
                        self.asm.or_(db, R11B);
                    }
                }
            }
            ValType::Bool => unreachable!("unverified compare on bool"),
        }
        self.asm.movzx(gpd(hw), db);
    }

    fn emit_cast(&mut self, op_ty: ValType, to: ValType, a: &[Allocation]) {
        match (op_ty, to) {
            (ValType::I64, ValType::F64) => self.asm.cvtsi2sd(f_reg(a[0]), i_reg(a[1])),
            (ValType::F64, ValType::I64) => {
                let (dst, src) = (i_reg(a[0]), f_reg(a[1]));
                self.ld_f_bits(XMM14, F64_I64_MIN_BITS);
                self.asm.ucomisd(src, XMM14);
                self.asm.jp(self.deopt_lbl);
                self.asm.jb(self.deopt_lbl);
                self.ld_f_bits(XMM14, F64_I64_MAX_BITS);
                self.asm.ucomisd(src, XMM14);
                self.asm.jnb(self.deopt_lbl);
                self.asm.cvttsd2si(dst, src);
            }
            (ValType::Bool, ValType::I64) => self.cp_i(i_reg(a[0]), i_reg(a[1])),
            _ => unreachable!("unverified cast {op_ty:?} -> {to:?}"),
        }
    }
}

fn emit(func: &RaFunc, out: &Output) -> Result<EmitOutput, CodegenError> {
    let pin = func.needs_rt.then_some(RT_REG_HW);
    let saved = used_callee_saves(out, RegClass::Int, &[3, 12, 13, 14, RT_REG_HW], pin);
    let cs_bytes = saved.len() * 8;
    let frame_sub = ((cs_bytes + 24 + out.num_spillslots * 8 + 15) & !15) - cs_bytes;
    let (redir, next_bb) = compute_layout(func, out);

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
        redir,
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
    if func.needs_rt {
        em.asm.mov(gpq(u32::from(RT_REG_HW)), RSI);
    }
    em.asm.mov(em.rbp(24), RDX);
    let prolog_end_offset = em.asm.data().len() as u32;

    let mut loc_labels = Vec::new();
    for bi in 0..func.num_blocks() {
        if em.redir[bi] != bi {
            continue;
        }
        em.asm.bind_label(em.labels[bi]);
        for item in out.block_insts_and_edits(func, Block::new(bi)) {
            match item {
                InstOrEdit::Edit(&Edit::Move { from, to }) => em.emit_move(from, to),
                InstOrEdit::Inst(inst) => {
                    let ri = func.insts[inst.index()];
                    if let Some(node) = ri.node() {
                        let lbl = em.asm.get_label();
                        em.asm.bind_label(lbl);
                        loc_labels.push((lbl, node));
                    }
                    em.emit_inst(ri, out.inst_allocs(inst), next_bb[bi]);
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
    let cfi = PrologueCfi {
        frame_size: (8 + cs_bytes + frame_sub) as u32,
        cfa_reg: Some(6),
        saved_regs,
        prolog_end_offset,
    };
    finish_emit(buf, "x86_64", cfi, &loc_labels)
}
