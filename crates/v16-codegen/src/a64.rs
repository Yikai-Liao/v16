// SPDX-License-Identifier: MIT
//! `aarch64` AAPCS64 backend (`x0..x3, x16, x17, d29, d31` emitter temps; `x15, d30` RA scratch).
// Ref: Arm AAPCS64 + AADWARF64 (ARM-software/abi-aa) — callee-saved x19..x28 and v8..v15/d8..d15 mapped to DWARF regs 72..79
// Ref: Armv8-A Architecture Reference Manual (FCMP/CSET/B.cond) — NaN-safe unordered NZCV=0011 compare predicates and direct 3-addr ALU emission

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
use crate::ra::{
    BranchPlan, RaFunc, RaInst, branch_plan, compute_layout, preg_set, preg_sets, used_callee_saves,
};

const RT_REG_HW: u8 = 28;

/// `aarch64` AAPCS64 backend implementing [`TargetIsa`].
pub struct AArch64;

impl TargetIsa for AArch64 {
    const ARCH: TargetArch = TargetArch::AArch64;
    const THREE_ADDR: bool = true;

    /// Exposes caller-saved `x4..14`, callee-saved `x19..28` and `d8..15` (DWARF `72..79` per
    /// AADWARF64), keeping `x15/d30` as RA scratch and `x0..3, x16..17, d29, d31` as emitter temps.
    fn machine_env() -> MachineEnv {
        MachineEnv {
            preferred_regs_by_class: [
                preg_set(RegClass::Int, &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]),
                preg_set(
                    RegClass::Float,
                    &[
                        0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                    ],
                ),
                PRegSet::empty(),
            ],
            non_preferred_regs_by_class: [
                preg_set(
                    RegClass::Int,
                    &[19, 20, 21, 22, 23, 24, 25, 26, 27, RT_REG_HW],
                ),
                preg_set(RegClass::Float, &[8, 9, 10, 11, 12, 13, 14, 15]),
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
            &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            &[
                1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30,
            ],
        )
    }

    fn fp_call_regs() -> (PReg, PReg) {
        (PReg::new(0, RegClass::Float), PReg::new(1, RegClass::Float))
    }
    fn pinned_rt_reg() -> Option<u8> {
        Some(RT_REG_HW)
    }
    fn fits_alu_imm(imm: i64) -> bool {
        (-4095..=4095).contains(&imm)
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

fn i_reg(alloc: Allocation) -> Gp {
    let p = alloc.as_reg().expect("reg operand");
    debug_assert_eq!(p.class(), RegClass::Int);
    x(p.hw_enc() as u32)
}

fn f_reg(alloc: Allocation) -> a64::Vec {
    let p = alloc.as_reg().expect("reg operand");
    debug_assert_eq!(p.class(), RegClass::Float);
    d(p.hw_enc() as u32)
}

fn invert_cond(cond: CondCode) -> CondCode {
    const PAIRS: [(CondCode, CondCode); 5] = [
        (CondCode::EQ, CondCode::NE),
        (CondCode::MI, CondCode::PL),
        (CondCode::LS, CondCode::HI),
        (CondCode::LT, CondCode::GE),
        (CondCode::LE, CondCode::GT),
    ];
    PAIRS
        .iter()
        .find_map(|&(a, b)| (cond == a).then_some(b).or((cond == b).then_some(a)))
        .expect("invertible cond")
}

struct A64Emit<'a> {
    asm: Assembler<'a>,
    spill_bytes: i32,
    deopt_lbl: Label,
    sp_lbl: Label,
    epi_lbl: Label,
    labels: Vec<Label>,
    redir: Vec<usize>,
}

impl<'a> A64Emit<'a> {
    /// Safe conditional branch using `InstId::B.with_cc` (never `asmkit::aarch64`'s broken alias).
    fn bcond(&mut self, cond: CondCode, target: Label) {
        self.asm
            .emit_n(InstId::B.with_cc(cond), &[target.as_operand()]);
    }

    /// Exact 64-bit immediate materializer bypassing `asmkit-rs 0.9.0`'s broken `mov(Gp, Imm)`.
    fn mov_imm64(&mut self, dst: Gp, val: u64) {
        if val == 0 {
            return self.asm.movz(dst, imm(0));
        }
        if val == u64::MAX {
            return self.asm.movn(dst, imm(0));
        }
        let zhw = (0..4)
            .filter(|&i| ((val >> (i * 16)) & 0xFFFF) == 0)
            .count();
        let ohw = (0..4)
            .filter(|&i| ((val >> (i * 16)) & 0xFFFF) == 0xFFFF)
            .count();
        let use_neg = ohw > zhw;
        let (skip, mut first) = (if use_neg { 0xFFFFu64 } else { 0u64 }, true);
        for shift in [0i64, 16, 32, 48] {
            let chunk = (val >> shift) & 0xFFFF;
            if chunk == skip {
                continue;
            }
            if first {
                let p = if use_neg { !chunk & 0xFFFF } else { chunk } as i64;
                if use_neg {
                    self.asm.movn_3(dst, imm(p), imm(shift));
                } else {
                    self.asm.movz_3(dst, imm(p), imm(shift));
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

    fn mem_alloc(&mut self, load: bool, alloc: Allocation, addr: Mem) {
        let p = alloc.as_reg().expect("reg operand");
        match (load, p.class()) {
            (true, RegClass::Float) => self.asm.ldr(d(p.hw_enc() as u32), addr),
            (true, _) => self.asm.ldr(x(p.hw_enc() as u32), addr),
            (false, RegClass::Float) => self.asm.str(d(p.hw_enc() as u32), addr),
            (false, _) => self.asm.str(x(p.hw_enc() as u32), addr),
        }
    }

    fn fcmp_bits_deopt(&mut self, lhs: a64::Vec, bits: u64, tmp: a64::Vec, cond: CondCode) {
        self.mov_imm64(x16, bits);
        self.asm.fmov(tmp, x16);
        self.asm.fcmp(lhs, tmp);
        self.bcond(cond, self.deopt_lbl);
    }

    fn call_tbl(&mut self, off: i32) {
        self.asm
            .ldr(x16, ptr(x(u32::from(RT_REG_HW)), RT_LIBM_TABLE_OFF));
        self.asm.ldr(x16, ptr(x16, off));
        self.asm.blr(x16);
    }

    fn emit_cmp_cond(
        &mut self,
        pred: CmpPred,
        op_ty: ValType,
        imm_val: Option<i64>,
        ops: &[Allocation],
    ) -> CondCode {
        match op_ty {
            ValType::I64 => {
                let lhs = i_reg(ops[0]);
                match imm_val {
                    Some(c) if c >= 0 => self.asm.cmp(lhs, imm(c)),
                    Some(c) => self.asm.cmn(lhs, imm(-c)),
                    None => self.asm.cmp(lhs, i_reg(ops[1])),
                }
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
                self.asm.fcmp(f_reg(ops[0]), f_reg(ops[1]));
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
        }
    }

    fn mv_slot(&mut self, load: bool, p: regalloc2::PReg, off: i32) {
        if p.class() == RegClass::Float {
            self.sp_mem(load, d(p.hw_enc() as u32), off, x17);
        } else {
            self.sp_mem(load, x(p.hw_enc() as u32), off, x17);
        }
    }

    fn emit_move(&mut self, from: Allocation, to: Allocation) {
        match (from.as_reg(), to.as_reg()) {
            (Some(f), Some(t)) if f == t => {}
            (Some(f), Some(t)) if f.class() == RegClass::Float => {
                self.asm.fmov(d(t.hw_enc() as u32), d(f.hw_enc() as u32));
            }
            (Some(f), Some(t)) => self.asm.mov(x(t.hw_enc() as u32), x(f.hw_enc() as u32)),
            (Some(f), None) => {
                self.mv_slot(false, f, (to.as_stack().expect("s").index() * 8) as i32)
            }
            (None, Some(t)) => {
                self.mv_slot(true, t, (from.as_stack().expect("s").index() * 8) as i32)
            }
            (None, None) => {
                self.sp_mem(
                    true,
                    x16,
                    (from.as_stack().expect("s").index() * 8) as i32,
                    x17,
                );
                self.sp_mem(
                    false,
                    x16,
                    (to.as_stack().expect("s").index() * 8) as i32,
                    x17,
                );
            }
        }
    }

    fn emit_inst(&mut self, inst: RaInst, a: &[Allocation], next_bb: Option<usize>) {
        match inst {
            RaInst::Jump(t) => {
                let tgt = self.redir[t];
                if Some(tgt) != next_bb {
                    self.asm.b(self.labels[tgt]);
                }
            }
            RaInst::Branch {
                cmp,
                then_bb,
                else_bb,
            } => {
                let (is_else, tgt, fb) = match branch_plan(&self.redir, then_bb, else_bb, next_bb) {
                    BranchPlan::Fallthrough => return,
                    BranchPlan::Jump(t) => return self.asm.b(self.labels[t]),
                    BranchPlan::Else { target } => (true, self.labels[target], None),
                    BranchPlan::Then { target, fallback } => {
                        (false, self.labels[target], fallback.map(|b| self.labels[b]))
                    }
                };
                if let Some(c) = cmp {
                    let cond = self.emit_cmp_cond(c.pred, c.op_ty, c.imm, a);
                    self.bcond(if is_else { invert_cond(cond) } else { cond }, tgt);
                } else if is_else {
                    self.asm.cbz(i_reg(a[0]), tgt);
                } else {
                    self.asm.cbnz(i_reg(a[0]), tgt);
                }
                if let Some(fb_lbl) = fb {
                    self.asm.b(fb_lbl);
                }
            }
            RaInst::Return | RaInst::ReturnPair => {
                self.sp_mem(true, x17, self.spill_bytes + 16, x16);
                for (idx, &al) in a.iter().enumerate() {
                    self.mem_alloc(false, al, ptr(x17, (idx as i32) * 8));
                }
                self.asm.mov(w(0), imm(i64::from(STATUS_OK)));
                self.asm.b(self.epi_lbl);
            }
            RaInst::Deopt => self.asm.b(self.deopt_lbl),
            RaInst::Op {
                op,
                op_ty,
                imm: imm_val,
                ..
            } => match op {
                PrimOp::Param { index } => {
                    self.sp_mem(true, x16, self.spill_bytes, x17);
                    self.mem_alloc(true, a[0], ptr(x16, i32::from(index) * 8));
                }
                PrimOp::Constant { val } => {
                    let (bits, p) = (val.to_val().to_bits(), a[0].as_reg().expect("reg"));
                    if p.class() == RegClass::Float {
                        self.mov_imm64(x16, bits);
                        self.asm.fmov(d(p.hw_enc() as u32), x16);
                    } else {
                        self.mov_imm64(x(p.hw_enc() as u32), bits);
                    }
                }
                PrimOp::Unary { op: uop, .. } => self.emit_unary(uop, op_ty, a),
                PrimOp::Binary { op: bop, .. } => self.emit_binary(bop, op_ty, imm_val, a),
                PrimOp::Compare { pred, .. } => {
                    let cond = self.emit_cmp_cond(pred, op_ty, imm_val, &a[1..]);
                    self.asm.cset(i_reg(a[0]), imm(cond as i64));
                }
                PrimOp::Cast { to, .. } => self.emit_cast(op_ty, to, a),
                PrimOp::SafepointPoll {} => {
                    let rt = x(u32::from(RT_REG_HW));
                    self.asm.ldr(x16, ptr(rt, RT_EVAL_BREAKER_PTR_OFF));
                    self.asm.ldr(x16, ptr(x16, 0));
                    self.asm.ldr(x17, ptr(rt, RT_CLEAN_EVAL_BREAKER_OFF));
                    self.asm.cmp(x16, x17);
                    self.bcond(CondCode::NE, self.sp_lbl);
                }
            },
        }
    }

    fn emit_unary(&mut self, uop: UnaryOp, op_ty: ValType, a: &[Allocation]) {
        match op_ty {
            ValType::I64 => {
                let (dst, src) = (i_reg(a[0]), i_reg(a[1]));
                match uop {
                    UnaryOp::Neg => {
                        self.asm.negs(dst, src);
                        self.bcond(CondCode::VS, self.deopt_lbl);
                    }
                    UnaryOp::Abs => {
                        let ok = self.asm.get_label();
                        if dst != src {
                            self.asm.mov(dst, src);
                        }
                        self.asm.cmp(dst, imm(0));
                        self.bcond(CondCode::GE, ok);
                        self.asm.negs(dst, dst);
                        self.bcond(CondCode::VS, self.deopt_lbl);
                        self.asm.bind_label(ok);
                    }
                    UnaryOp::BitNot => self.asm.mvn(dst, src),
                    UnaryOp::Math(_) => unreachable!("unverified i64 unary {uop:?}"),
                }
            }
            ValType::F64 => match uop {
                UnaryOp::Neg => self.asm.fneg(f_reg(a[0]), f_reg(a[1])),
                UnaryOp::Abs => self.asm.fabs(f_reg(a[0]), f_reg(a[1])),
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

    fn emit_binary(
        &mut self,
        bop: BinaryOp,
        op_ty: ValType,
        imm_val: Option<i64>,
        a: &[Allocation],
    ) {
        match op_ty {
            ValType::I64 => {
                let (dst, lhs) = (i_reg(a[0]), i_reg(a[1]));
                match bop {
                    BinaryOp::Add | BinaryOp::Sub => {
                        if let Some(c) = imm_val {
                            if (bop == BinaryOp::Add) == (c >= 0) {
                                self.asm.adds(dst, lhs, imm(c.abs()));
                            } else {
                                self.asm.subs(dst, lhs, imm(c.abs()));
                            }
                        } else if bop == BinaryOp::Add {
                            self.asm.adds(dst, lhs, i_reg(a[2]));
                        } else {
                            self.asm.subs(dst, lhs, i_reg(a[2]));
                        }
                        self.bcond(CondCode::VS, self.deopt_lbl);
                    }
                    BinaryOp::Mul => {
                        let rhs = i_reg(a[2]);
                        self.asm.mul(dst, lhs, rhs);
                        self.asm.smulh(x16, lhs, rhs);
                        self.asm.asr(x17, dst, imm(63));
                        self.asm.cmp(x16, x17);
                        self.bcond(CondCode::NE, self.deopt_lbl);
                    }
                    BinaryOp::BitAnd => self.asm.and_(dst, lhs, i_reg(a[2])),
                    BinaryOp::BitOr => self.asm.orr(dst, lhs, i_reg(a[2])),
                    BinaryOp::BitXor => self.asm.eor(dst, lhs, i_reg(a[2])),
                    BinaryOp::Shl => {
                        let rhs = i_reg(a[2]);
                        self.asm.cmp(rhs, imm(64));
                        self.bcond(CondCode::CS, self.deopt_lbl);
                        self.asm.lslv(dst, lhs, rhs);
                        self.asm.asrv(x16, dst, rhs);
                        self.asm.cmp(x16, lhs);
                        self.bcond(CondCode::NE, self.deopt_lbl);
                    }
                    BinaryOp::Shr => {
                        let (rhs, ok, done) =
                            (i_reg(a[2]), self.asm.get_label(), self.asm.get_label());
                        self.asm.cmp(rhs, imm(0));
                        self.bcond(CondCode::LT, self.deopt_lbl);
                        self.asm.cmp(rhs, imm(63));
                        self.bcond(CondCode::LE, ok);
                        self.asm.asr(dst, lhs, imm(63));
                        self.asm.b(done);
                        self.asm.bind_label(ok);
                        self.asm.asrv(dst, lhs, rhs);
                        self.asm.bind_label(done);
                    }
                    BinaryOp::FloorDiv | BinaryOp::Mod => {
                        let (rhs, is_div) = (i_reg(a[2]), bop == BinaryOp::FloorDiv);
                        let (chk_ok, done) = (self.asm.get_label(), self.asm.get_label());
                        self.asm.cbz(rhs, self.deopt_lbl);
                        self.asm.cmn(rhs, imm(1));
                        self.bcond(CondCode::NE, chk_ok);
                        self.mov_imm64(x16, i64::MIN as u64);
                        self.asm.cmp(lhs, x16);
                        self.bcond(CondCode::EQ, self.deopt_lbl);
                        self.asm.bind_label(chk_ok);
                        let (q, r) = if is_div { (dst, x16) } else { (x16, dst) };
                        self.asm.sdiv(q, lhs, rhs);
                        self.asm.msub(r, q, rhs, lhs);
                        self.asm.cbz(r, done);
                        self.asm.eor(x17, r, rhs);
                        self.asm.cmp(x17, imm(0));
                        self.bcond(CondCode::GE, done);
                        if is_div {
                            self.asm.sub(dst, dst, imm(1));
                        } else {
                            self.asm.add(dst, dst, rhs);
                        }
                        self.asm.bind_label(done);
                    }
                    BinaryOp::Div | BinaryOp::Math(_) => {
                        unreachable!("unverified i64 binary {bop:?}")
                    }
                }
            }
            ValType::F64 => match classify_f64_bin(bop).expect("verified f64 binary") {
                F64Bin::Libm(off, chk_nz) => {
                    if chk_nz {
                        self.fcmp_bits_deopt(d1, 0, d31, CondCode::EQ);
                    }
                    self.call_tbl(off);
                }
                F64Bin::Alu(alu) => {
                    let (dst, lhs, rhs) = (f_reg(a[0]), f_reg(a[1]), f_reg(a[2]));
                    if matches!(alu, F64Alu::Div) {
                        self.fcmp_bits_deopt(rhs, 0, d29, CondCode::EQ);
                    }
                    match alu {
                        F64Alu::Add => self.asm.fadd(dst, lhs, rhs),
                        F64Alu::Sub => self.asm.fsub(dst, lhs, rhs),
                        F64Alu::Mul => self.asm.fmul(dst, lhs, rhs),
                        F64Alu::Div => self.asm.fdiv(dst, lhs, rhs),
                    }
                }
            },
            ValType::Bool => unreachable!("unverified bool binary {bop:?}"),
        }
    }

    fn emit_cast(&mut self, op_ty: ValType, to: ValType, a: &[Allocation]) {
        match (op_ty, to) {
            (ValType::I64, ValType::F64) => self.asm.scvtf(f_reg(a[0]), i_reg(a[1])),
            (ValType::F64, ValType::I64) => {
                let (dst, src) = (i_reg(a[0]), f_reg(a[1]));
                // Intentionally LT (N!=V), NOT MI: unordered NaN sets (0,0,1,1),
                // so LT traps NaN as well as < -2^63 to deopt.
                self.fcmp_bits_deopt(src, F64_I64_MIN_BITS, d29, CondCode::LT);
                self.fcmp_bits_deopt(src, F64_I64_MAX_BITS, d29, CondCode::GE);
                self.asm.fcvtzs(dst, src);
            }
            (ValType::Bool, ValType::I64) => {
                let (dst, src) = (i_reg(a[0]), i_reg(a[1]));
                if dst != src {
                    self.asm.mov(dst, src);
                }
            }
            _ => unreachable!("unverified cast {op_ty:?} -> {to:?}"),
        }
    }
}

fn emit(func: &RaFunc, out: &Output) -> Result<EmitOutput, CodegenError> {
    let pin = func.needs_rt.then_some(RT_REG_HW);
    let saved_x = used_callee_saves(
        out,
        RegClass::Int,
        &[19, 20, 21, 22, 23, 24, 25, 26, 27, RT_REG_HW],
        pin,
    );
    let saved_d = used_callee_saves(out, RegClass::Float, &[8, 9, 10, 11, 12, 13, 14, 15], None);
    let spill_bytes = (out.num_spillslots * 8 + 15) & !15;
    let save_x_bytes = (saved_x.len() * 8 + 15) & !15;
    let frame_sub = spill_bytes + 32 + save_x_bytes + ((saved_d.len() * 8 + 15) & !15);
    let x_off = |i: usize| (spill_bytes + 32 + i * 8) as i32;
    let d_off = |i: usize| (spill_bytes + 32 + save_x_bytes + i * 8) as i32;
    let (redir, next_bb) = compute_layout(func, out);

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
        redir,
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
    for (i, &hw) in saved_x.iter().enumerate() {
        let off = x_off(i);
        em.sp_mem(false, x(u32::from(hw)), off, x17);
        saved_regs.push(SavedReg {
            dwarf_reg: u16::from(hw),
            cfa_offset: -16 - (frame_sub as i32) + off,
        });
    }
    for (i, &hw) in saved_d.iter().enumerate() {
        let off = d_off(i);
        em.sp_mem(false, d(u32::from(hw)), off, x17);
        saved_regs.push(SavedReg {
            dwarf_reg: 64 + u16::from(hw),
            cfa_offset: -16 - (frame_sub as i32) + off,
        });
    }
    em.sp_mem(false, x0, em.spill_bytes, x17);
    if func.needs_rt {
        em.asm.mov(x(u32::from(RT_REG_HW)), x1);
    }
    em.sp_mem(false, x2, em.spill_bytes + 16, x17);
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
                    if let RaInst::Op { node, .. }
                    | RaInst::Branch {
                        cmp: Some(crate::ra::BranchCmp { node, .. }),
                        ..
                    } = ri
                    {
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
    em.asm.mov(w(0), imm(i64::from(STATUS_DEOPT)));
    em.asm.b(em.epi_lbl);
    em.asm.bind_label(em.sp_lbl);
    em.asm.mov(w(0), imm(i64::from(STATUS_SAFEPOINT)));
    em.asm.bind_label(em.epi_lbl);
    for (i, &hw) in saved_d.iter().enumerate().rev() {
        em.sp_mem(true, d(u32::from(hw)), d_off(i), x17);
    }
    for (i, &hw) in saved_x.iter().enumerate().rev() {
        em.sp_mem(true, x(u32::from(hw)), x_off(i), x17);
    }
    em.sp_adjust(true, frame_sub);
    em.asm.ldp(x29, x30, ptr_post(sp, 16));
    em.asm.ret(x30);
    let cfi = PrologueCfi {
        frame_size: (16 + frame_sub) as u32,
        cfa_reg: Some(29),
        saved_regs,
        prolog_end_offset,
    };
    finish_emit(buf, "aarch64", cfi, &loc_labels)
}
