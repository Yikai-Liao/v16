// SPDX-License-Identifier: MIT
//! `aarch64` AAPCS64 backend (`v8..v15` excluded; `x0..x3, x16, x17, d29, d31` emitter temps).

use std::vec::Vec;

use asmkit::aarch64::{self as a64, *};
use asmkit::{Arch, CodeBuffer, CondCode, Environment, Label, OperandCast};
use exarmo_aarch64::disassemble as a64_disassemble;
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

/// `aarch64` AAPCS64 backend implementing [`TargetIsa`].
pub struct AArch64;

impl TargetIsa for AArch64 {
    const ARCH: TargetArch = TargetArch::AArch64;

    /// `scratch_by_class` (`x15`, `d30`) is disjoint from `preferred`/`non_preferred`,
    /// callee-saved `v8..v15` are strictly excluded, and emitter temps are excluded from all sets.
    fn machine_env() -> MachineEnv {
        MachineEnv {
            preferred_regs_by_class: [
                preg_set(RegClass::Int, &[9, 10, 11, 12, 13, 14]),
                preg_set(
                    RegClass::Float,
                    &[
                        0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                    ],
                ),
                PRegSet::empty(),
            ],
            non_preferred_regs_by_class: [
                preg_set(RegClass::Int, &[19, 20, 21, 22]),
                PRegSet::empty(),
                PRegSet::empty(),
            ],
            scratch_by_class: [
                Some(PReg::new(15, RegClass::Int)),
                Some(PReg::new(30, RegClass::Float)),
                None,
            ],
            fixed_stack_slots: Vec::new(),
        }
    }

    fn call_clobbers() -> PRegSet {
        preg_sets(
            &[9, 10, 11, 12, 13, 14, 15],
            &[
                1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30,
            ],
        )
    }

    fn fp_call_regs() -> (PReg, PReg) {
        (PReg::new(0, RegClass::Float), PReg::new(1, RegClass::Float))
    }

    fn emit_function(func: &RaFunc, out: &Output) -> Result<EmitOutput, CodegenError> {
        emit(func, out)
    }

    fn decode_verify(code: &[u8]) -> Result<(), CodegenError> {
        decode_a64(code, None)
    }

    fn disassemble(code: &[u8]) -> Result<Vec<String>, CodegenError> {
        let mut out = Vec::new();
        decode_a64(code, Some(&mut out))?;
        Ok(out)
    }
}

fn decode_a64(code: &[u8], mut out: Option<&mut Vec<String>>) -> Result<(), CodegenError> {
    if !code.len().is_multiple_of(4) {
        return Err(CodegenError(format!(
            "aarch64 unaligned len {}",
            code.len()
        )));
    }
    let mut count = 0usize;
    for (addr, dec) in a64_disassemble(code, 0) {
        let inst = dec.map_err(|e| CodegenError(format!("aarch64 INVALID at {addr:#x}: {e:?}")))?;
        if inst.mnemonic().name() == "nop" {
            return Err(CodegenError(format!("aarch64 NOP at {addr:#x}")));
        }
        if let Some(lines) = out.as_deref_mut() {
            lines.push(inst.at(addr).to_string());
        }
        count += 1;
    }
    if count * 4 != code.len() {
        return Err(CodegenError("aarch64 decode count mismatch".into()));
    }
    Ok(())
}

struct A64Emit<'a> {
    asm: Assembler<'a>,
    spill_bytes: i32,
    deopt_lbl: Label,
    sp_lbl: Label,
    epi_lbl: Label,
    labels: Vec<Label>,
}

impl<'a> A64Emit<'a> {
    /// Safe conditional branch using `InstId::B.with_cc` (never `asmkit::aarch64`'s broken alias).
    fn bcond(&mut self, cond: CondCode, target: Label) {
        self.asm
            .emit_n(InstId::B.with_cc(cond), &[target.as_operand()]);
    }

    fn setcc(&mut self, dst: Gp, cond: CondCode) {
        let done = self.asm.get_label();
        self.asm.mov(dst, imm(1));
        self.bcond(cond, done);
        self.asm.mov(dst, imm(0));
        self.asm.bind_label(done);
    }

    /// Exact 64-bit immediate materializer bypassing `asmkit-rs 0.9.0`'s broken `mov(Gp, Imm)`
    /// (whose `encode_mov_sequence64` emits 0 bytes for `u64::MAX` / `-1`).
    fn mov_imm64(&mut self, dst: Gp, val: u64) {
        if val == 0 {
            self.asm.movz(dst, imm(0));
            return;
        }
        if val == u64::MAX {
            self.asm.movn(dst, imm(0));
            return;
        }
        let zhw = (0..4)
            .filter(|&i| ((val >> (i * 16)) & 0xFFFF) == 0)
            .count();
        let ohw = (0..4)
            .filter(|&i| ((val >> (i * 16)) & 0xFFFF) == 0xFFFF)
            .count();
        let use_neg = ohw > zhw;
        let skip = if use_neg { 0xFFFFu64 } else { 0u64 };
        let mut first = true;
        for shift in [0i64, 16, 32, 48] {
            let chunk = (val >> shift) & 0xFFFF;
            if chunk == skip {
                continue;
            }
            if first {
                let payload = if use_neg { !chunk & 0xFFFF } else { chunk } as i64;
                if use_neg {
                    self.asm.movn_3(dst, imm(payload), imm(shift));
                } else {
                    self.asm.movz_3(dst, imm(payload), imm(shift));
                }
                first = false;
            } else {
                self.asm.movk_3(dst, imm(chunk as i64), imm(shift));
            }
        }
    }

    fn sp_adjust(&mut self, add: bool, bytes: usize) {
        if bytes == 0 {
            return;
        }
        match (add, bytes <= 4095) {
            (true, true) => self.asm.add(sp, sp, imm(bytes as i64)),
            (false, true) => self.asm.sub(sp, sp, imm(bytes as i64)),
            (true, false) => {
                self.mov_imm64(x16, bytes as u64);
                self.asm.add(sp, sp, x16);
            }
            (false, false) => {
                self.mov_imm64(x16, bytes as u64);
                self.asm.sub(sp, sp, x16);
            }
        }
    }

    fn sp_mem<R>(&mut self, load: bool, reg: R, off: i32, tmp: Gp)
    where
        Assembler<'a>: LdrEmitter<R, Mem> + StrEmitter<R, Mem>,
    {
        let addr = if off <= 32760 && off % 8 == 0 {
            ptr(sp, off)
        } else {
            self.mov_imm64(tmp, i64::from(off) as u64);
            self.asm.add(tmp, sp, tmp);
            ptr(tmp, 0)
        };
        if load {
            self.asm.ldr(reg, addr);
        } else {
            self.asm.str(reg, addr);
        }
    }

    fn ld_i(&mut self, alloc: Allocation, tmp: Gp) {
        if let Some(p) = alloc.as_reg() {
            if p.class() == RegClass::Float {
                self.asm.fmov(tmp, d(p.hw_enc() as u32));
            } else if x(p.hw_enc() as u32) != tmp {
                self.asm.mov(tmp, x(p.hw_enc() as u32));
            }
        } else if let Some(s) = alloc.as_stack() {
            self.sp_mem(true, tmp, (s.index() * 8) as i32, x0);
        }
    }

    fn st_i(&mut self, alloc: Allocation, src: Gp) {
        if let Some(p) = alloc.as_reg() {
            if p.class() == RegClass::Float {
                self.asm.fmov(d(p.hw_enc() as u32), src);
            } else if x(p.hw_enc() as u32) != src {
                self.asm.mov(x(p.hw_enc() as u32), src);
            }
        } else if let Some(s) = alloc.as_stack() {
            self.sp_mem(false, src, (s.index() * 8) as i32, x17);
        }
    }

    fn ld_f(&mut self, alloc: Allocation, tmp: a64::Vec) {
        if let Some(p) = alloc.as_reg()
            && p.hw_enc() as u32 != tmp.id()
        {
            self.asm.fmov(tmp, d(p.hw_enc() as u32));
        } else if let Some(s) = alloc.as_stack() {
            self.sp_mem(true, tmp, (s.index() * 8) as i32, x17);
        }
    }

    fn st_f(&mut self, alloc: Allocation, src: a64::Vec) {
        if let Some(p) = alloc.as_reg()
            && p.hw_enc() as u32 != src.id()
        {
            self.asm.fmov(d(p.hw_enc() as u32), src);
        } else if let Some(s) = alloc.as_stack() {
            self.sp_mem(false, src, (s.index() * 8) as i32, x17);
        }
    }

    fn fcmp_bits_deopt(&mut self, lhs: a64::Vec, bits: u64, tmp: a64::Vec, cond: CondCode) {
        self.mov_imm64(x16, bits);
        self.asm.fmov(tmp, x16);
        self.asm.fcmp(lhs, tmp);
        self.bcond(cond, self.deopt_lbl);
    }

    fn call_tbl(&mut self, off: i32) {
        self.sp_mem(true, x16, self.spill_bytes + 8, x17);
        self.asm.ldr(x16, ptr(x16, RT_LIBM_TABLE_OFF));
        self.asm.ldr(x16, ptr(x16, off));
        self.asm.blr(x16);
    }

    fn emit_move(&mut self, from: Allocation, to: Allocation) {
        if let Some(f) = from.as_reg() {
            match f.class() {
                RegClass::Int => self.st_i(to, x(f.hw_enc() as u32)),
                RegClass::Float => self.st_f(to, d(f.hw_enc() as u32)),
                RegClass::Vector => unreachable!(),
            }
        } else if let Some(t) = to.as_reg() {
            match t.class() {
                RegClass::Int => self.ld_i(from, x(t.hw_enc() as u32)),
                RegClass::Float => self.ld_f(from, d(t.hw_enc() as u32)),
                RegClass::Vector => unreachable!(),
            }
        } else {
            self.ld_i(from, x16);
            self.st_i(to, x16);
        }
    }

    fn emit_inst(&mut self, inst: RaInst, a: &[Allocation]) {
        match inst {
            RaInst::Jump(t) => self.asm.b(self.labels[t]),
            RaInst::BranchIf { then_bb, else_bb } => {
                self.ld_i(a[0], x16);
                self.asm.cbnz(x16, self.labels[then_bb]);
                self.asm.b(self.labels[else_bb]);
            }
            RaInst::Return | RaInst::ReturnPair => {
                self.sp_mem(true, x17, self.spill_bytes + 16, x0);
                for (idx, &al) in a.iter().enumerate() {
                    self.ld_i(al, x16);
                    self.asm.str(x16, ptr(x17, (idx as i32) * 8));
                }
                self.asm.mov(w(0), imm(i64::from(STATUS_OK)));
                self.asm.b(self.epi_lbl);
            }
            RaInst::Deopt => self.asm.b(self.deopt_lbl),
            RaInst::Op { op, op_ty, .. } => match op {
                PrimOp::Param { index } => {
                    self.sp_mem(true, x16, self.spill_bytes, x17);
                    self.asm.ldr(x16, ptr(x16, i32::from(index) * 8));
                    self.st_i(a[0], x16);
                }
                PrimOp::Constant { val } => {
                    self.mov_imm64(x16, val.to_val().to_bits());
                    self.st_i(a[0], x16);
                }
                PrimOp::Unary { op: uop, .. } => self.emit_unary(uop, op_ty, a),
                PrimOp::Binary { op: bop, .. } => self.emit_binary(bop, op_ty, a),
                PrimOp::Compare { pred, .. } => self.emit_compare(pred, op_ty, a),
                PrimOp::Cast { to, .. } => self.emit_cast(op_ty, to, a),
                PrimOp::SafepointPoll {} => {
                    self.sp_mem(true, x16, self.spill_bytes + 8, x17);
                    self.asm.ldr(x17, ptr(x16, RT_EVAL_BREAKER_PTR_OFF));
                    self.asm.ldr(x17, ptr(x17, 0));
                    self.asm.ldr(x16, ptr(x16, RT_CLEAN_EVAL_BREAKER_OFF));
                    self.asm.cmp(x17, x16);
                    self.bcond(CondCode::NE, self.sp_lbl);
                }
            },
        }
    }

    fn emit_unary(&mut self, uop: UnaryOp, op_ty: ValType, a: &[Allocation]) {
        match op_ty {
            ValType::I64 => {
                self.ld_i(a[1], x16);
                match uop {
                    UnaryOp::Neg => {
                        self.asm.negs(x16, x16);
                        self.bcond(CondCode::VS, self.deopt_lbl);
                    }
                    UnaryOp::Abs => {
                        let ok = self.asm.get_label();
                        self.asm.cmp(x16, imm(0));
                        self.bcond(CondCode::GE, ok);
                        self.asm.negs(x16, x16);
                        self.bcond(CondCode::VS, self.deopt_lbl);
                        self.asm.bind_label(ok);
                    }
                    UnaryOp::BitNot => self.asm.mvn(x16, x16),
                    UnaryOp::Math(_) => unreachable!("unverified i64 unary {uop:?}"),
                }
                self.st_i(a[0], x16);
            }
            ValType::F64 => match uop {
                UnaryOp::Neg | UnaryOp::Abs => {
                    self.ld_f(a[1], d31);
                    if uop == UnaryOp::Neg {
                        self.asm.fneg(d31, d31);
                    } else {
                        self.asm.fabs(d31, d31);
                    }
                    self.st_f(a[0], d31);
                }
                UnaryOp::Math(func) => {
                    if func == Math1::Sqrt {
                        self.fcmp_bits_deopt(d0, 0, d31, CondCode::MI);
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
                self.ld_i(a[1], x16);
                self.ld_i(a[2], x17);
                let mut dst = x16;
                match bop {
                    BinaryOp::Add => {
                        self.asm.adds(x16, x16, x17);
                        self.bcond(CondCode::VS, self.deopt_lbl);
                    }
                    BinaryOp::Sub => {
                        self.asm.subs(x16, x16, x17);
                        self.bcond(CondCode::VS, self.deopt_lbl);
                    }
                    BinaryOp::Mul => {
                        self.asm.mul(x0, x16, x17);
                        self.asm.smulh(x1, x16, x17);
                        self.asm.asr(x2, x0, imm(63));
                        self.asm.cmp(x1, x2);
                        self.bcond(CondCode::NE, self.deopt_lbl);
                        dst = x0;
                    }
                    BinaryOp::BitAnd => self.asm.and_(x16, x16, x17),
                    BinaryOp::BitOr => self.asm.orr(x16, x16, x17),
                    BinaryOp::BitXor => self.asm.eor(x16, x16, x17),
                    BinaryOp::Shl => {
                        self.asm.cmp(x17, imm(64));
                        self.bcond(CondCode::CS, self.deopt_lbl);
                        self.asm.lslv(x0, x16, x17);
                        self.asm.asrv(x1, x0, x17);
                        self.asm.cmp(x1, x16);
                        self.bcond(CondCode::NE, self.deopt_lbl);
                        dst = x0;
                    }
                    BinaryOp::Shr => {
                        let ok = self.asm.get_label();
                        self.asm.cmp(x17, imm(0));
                        self.bcond(CondCode::LT, self.deopt_lbl);
                        self.asm.cmp(x17, imm(63));
                        self.bcond(CondCode::LE, ok);
                        self.asm.mov(x17, imm(63));
                        self.asm.bind_label(ok);
                        self.asm.asrv(x16, x16, x17);
                    }
                    BinaryOp::FloorDiv | BinaryOp::Mod => {
                        let (chk_ok, done) = (self.asm.get_label(), self.asm.get_label());
                        self.asm.cbz(x17, self.deopt_lbl);
                        self.mov_imm64(x0, (-1i64) as u64);
                        self.asm.cmp(x17, x0);
                        self.bcond(CondCode::NE, chk_ok);
                        self.mov_imm64(x0, i64::MIN as u64);
                        self.asm.cmp(x16, x0);
                        self.bcond(CondCode::EQ, self.deopt_lbl);
                        self.asm.bind_label(chk_ok);
                        self.asm.sdiv(x0, x16, x17);
                        self.asm.msub(x1, x0, x17, x16);
                        self.asm.cbz(x1, done);
                        self.asm.eor(x2, x1, x17);
                        self.asm.cmp(x2, imm(0));
                        self.bcond(CondCode::GE, done);
                        if bop == BinaryOp::FloorDiv {
                            self.asm.sub(x0, x0, imm(1));
                        } else {
                            self.asm.add(x1, x1, x17);
                        }
                        self.asm.bind_label(done);
                        dst = if bop == BinaryOp::FloorDiv { x0 } else { x1 };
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
                        self.fcmp_bits_deopt(d1, 0, d31, CondCode::EQ);
                    }
                    self.call_tbl(off);
                }
                F64Bin::Alu(alu) => {
                    self.ld_f(a[2], d31);
                    if matches!(alu, F64Alu::Div) {
                        self.fcmp_bits_deopt(d31, 0, d29, CondCode::EQ);
                    }
                    self.ld_f(a[1], d29);
                    match alu {
                        F64Alu::Add => self.asm.fadd(d31, d29, d31),
                        F64Alu::Sub => self.asm.fsub(d31, d29, d31),
                        F64Alu::Mul => self.asm.fmul(d31, d29, d31),
                        F64Alu::Div => self.asm.fdiv(d31, d29, d31),
                    }
                    self.st_f(a[0], d31);
                }
            },
            ValType::Bool => unreachable!("unverified bool binary {bop:?}"),
        }
    }

    fn emit_compare(&mut self, pred: CmpPred, op_ty: ValType, a: &[Allocation]) {
        let cond = match op_ty {
            ValType::I64 => {
                self.ld_i(a[1], x16);
                self.ld_i(a[2], x17);
                self.asm.cmp(x16, x17);
                match pred {
                    CmpPred::Eq => CondCode::EQ,
                    CmpPred::Ne => CondCode::NE,
                    CmpPred::Lt => CondCode::LT,
                    CmpPred::Le => CondCode::LE,
                    CmpPred::Gt => CondCode::GT,
                    CmpPred::Ge => CondCode::GE,
                }
            }
            ValType::F64 => {
                self.ld_f(a[1], d29);
                self.ld_f(a[2], d31);
                self.asm.fcmp(d29, d31);
                // ARM64 `fcmp` sets NZCV=(0,0,1,1) for unordered (NaN):
                // EQ/MI/LS/GT/GE are all false and NE is true, matching IEEE-754/Python.
                match pred {
                    CmpPred::Eq => CondCode::EQ,
                    CmpPred::Ne => CondCode::NE,
                    CmpPred::Lt => CondCode::MI,
                    CmpPred::Le => CondCode::LS,
                    CmpPred::Gt => CondCode::GT,
                    CmpPred::Ge => CondCode::GE,
                }
            }
            ValType::Bool => unreachable!("unverified compare on bool"),
        };
        self.setcc(x16, cond);
        self.st_i(a[0], x16);
    }

    fn emit_cast(&mut self, op_ty: ValType, to: ValType, a: &[Allocation]) {
        match (op_ty, to) {
            (ValType::I64, ValType::F64) => {
                self.ld_i(a[1], x16);
                self.asm.scvtf(d31, x16);
                self.st_f(a[0], d31);
            }
            (ValType::F64, ValType::I64) => {
                self.ld_f(a[1], d31);
                // Intentionally LT (N!=V), NOT MI: unordered NaN sets (0,0,1,1),
                // so LT traps NaN as well as < -2^63 to deopt.
                self.fcmp_bits_deopt(d31, F64_I64_MIN_BITS, d29, CondCode::LT);
                self.fcmp_bits_deopt(d31, F64_I64_MAX_BITS, d29, CondCode::GE);
                self.asm.fcvtzs(x16, d31);
                self.st_i(a[0], x16);
            }
            (ValType::Bool, ValType::I64) => {
                self.ld_i(a[1], x16);
                self.st_i(a[0], x16);
            }
            _ => unreachable!("unverified cast {op_ty:?} -> {to:?}"),
        }
    }
}

fn emit(func: &RaFunc, out: &Output) -> Result<EmitOutput, CodegenError> {
    let saved = used_callee_saves(out, &[19, 20, 21, 22]);
    let spill_bytes = (out.num_spillslots * 8 + 15) & !15;
    let fixed_bytes = 32usize;
    let save_bytes = (saved.len() * 8 + 15) & !15;
    let frame_sub = spill_bytes + fixed_bytes + save_bytes;
    let save_off = |i: usize| (spill_bytes + fixed_bytes + i * 8) as i32;

    let mut buf = CodeBuffer::new(Environment::new(Arch::AArch64));
    let mut asm = Assembler::new(&mut buf);
    let (deopt_lbl, sp_lbl, epi_lbl) = (asm.get_label(), asm.get_label(), asm.get_label());
    let labels = (0..func.num_blocks()).map(|_| asm.get_label()).collect();
    let mut em = A64Emit {
        asm,
        spill_bytes: spill_bytes as i32,
        deopt_lbl,
        sp_lbl,
        epi_lbl,
        labels,
    };

    em.asm.stp(x29, x30, ptr_pre(sp, -16));
    em.asm.mov(x29, sp);
    let mut saved_regs = vec![
        SavedReg {
            dwarf_reg: 29,
            cfa_offset: -16,
        },
        SavedReg {
            dwarf_reg: 30,
            cfa_offset: -8,
        },
    ];
    em.sp_adjust(false, frame_sub);
    for (i, &hw) in saved.iter().enumerate() {
        let off = save_off(i);
        em.sp_mem(false, x(u32::from(hw)), off, x17);
        saved_regs.push(SavedReg {
            dwarf_reg: u16::from(hw),
            cfa_offset: -16 - (frame_sub as i32) + off,
        });
    }
    em.sp_mem(false, x0, em.spill_bytes, x17);
    em.sp_mem(false, x1, em.spill_bytes + 8, x17);
    em.sp_mem(false, x2, em.spill_bytes + 16, x17);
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
    em.asm.mov(w(0), imm(i64::from(STATUS_DEOPT)));
    em.asm.b(em.epi_lbl);
    em.asm.bind_label(em.sp_lbl);
    em.asm.mov(w(0), imm(i64::from(STATUS_SAFEPOINT)));
    em.asm.bind_label(em.epi_lbl);
    for (i, &hw) in saved.iter().enumerate().rev() {
        em.sp_mem(true, x(u32::from(hw)), save_off(i), x17);
    }
    em.sp_adjust(true, frame_sub);
    em.asm.ldp(x29, x30, ptr_post(sp, 16));
    em.asm.ret(x30);
    if let Some(err) = em.asm.error() {
        return Err(CodegenError(format!("aarch64 asm error: {err:?}")));
    }
    let cfi = PrologueCfi {
        frame_size: (16 + frame_sub) as u32,
        cfa_reg: Some(29),
        saved_regs,
        prolog_end_offset,
    };
    finish_emit(buf, "aarch64", cfi, &loc_labels)
}
