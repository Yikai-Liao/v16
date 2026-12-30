// SPDX-License-Identifier: MIT
//! `aarch64` AAPCS64 emitter (`v8..v15` strictly excluded; dedicated temps `x0..x3, x16, x17, d29, d31`).

use asmkit::{Arch, CodeBuffer, CondCode, Environment, Label, OperandCast, aarch64 as a64};
use regalloc2::{Allocation, Block, Edit, Function, InstOrEdit, Output, RegClass};
use v16_codepool::{PrologueCfi, SavedReg};
use v16_ir::{CmpPred, Libm1, PrimOp};

use crate::{
    CodegenError, LIBM_FLOORDIV_OFF, LIBM_HYPOT_OFF, LIBM_MOD_OFF, RaFunc, RaInst, STATUS_DEOPT,
    STATUS_OK, STATUS_SAFEPOINT, libm1_offset, used_callee_saves,
};

/// Safe conditional branch helper using `InstId::B.with_cc` (never `asmkit::aarch64`'s broken alias).
fn bcond(asm: &mut a64::Assembler<'_>, cond: CondCode, target: Label) {
    asm.emit_n(a64::InstId::B.with_cc(cond), &[target.as_operand()]);
}

fn emit_setcc(asm: &mut a64::Assembler<'_>, dst: a64::Gp, cond: CondCode) {
    let done = asm.get_label();
    asm.mov(dst, a64::imm(1));
    bcond(asm, cond, done);
    asm.mov(dst, a64::imm(0));
    asm.bind_label(done);
}

fn sp_adjust(asm: &mut a64::Assembler<'_>, add: bool, bytes: usize) {
    use a64::*;
    if bytes == 0 { return; }
    if bytes <= 4095 {
        if add { asm.add(sp, sp, imm(bytes as i64)); } else { asm.sub(sp, sp, imm(bytes as i64)); }
    } else {
        asm.mov(x16, imm(bytes as i64));
        if add { asm.add(sp, sp, x16); } else { asm.sub(sp, sp, x16); }
    }
}

fn sp_mem_x(asm: &mut a64::Assembler<'_>, load: bool, reg: a64::Gp, off: i32, tmp: a64::Gp) {
    use a64::*;
    let addr = if off <= 32760 && off % 8 == 0 { ptr(sp, off) } else { asm.mov(tmp, imm(off as i64)); asm.add(tmp, sp, tmp); ptr(tmp, 0) };
    if load { asm.ldr(reg, addr); } else { asm.str(reg, addr); }
}
fn sp_mem_d(asm: &mut a64::Assembler<'_>, load: bool, reg: a64::Vec, off: i32, tmp: a64::Gp) {
    use a64::*;
    let addr = if off <= 32760 && off % 8 == 0 { ptr(sp, off) } else { asm.mov(tmp, imm(off as i64)); asm.add(tmp, sp, tmp); ptr(tmp, 0) };
    if load { asm.ldr(reg, addr); } else { asm.str(reg, addr); }
}

pub(crate) fn emit(func: &RaFunc, out: &Output) -> Result<(Vec<u8>, PrologueCfi), CodegenError> {
    use a64::*;
    let saved = used_callee_saves(out, &[19, 20, 21, 22]);
    let spill_bytes = (out.num_spillslots * 8 + 15) & !15;
    let fixed_bytes = 32usize;
    let save_bytes = (saved.len() * 8 + 15) & !15;
    let frame_sub = spill_bytes + fixed_bytes + save_bytes;
    let (args_off, rt_off, out_off) = (spill_bytes as i32, (spill_bytes + 8) as i32, (spill_bytes + 16) as i32);
    let slot_off = |s: usize| (s * 8) as i32;

    let mut buf = CodeBuffer::new(Environment::new(Arch::AArch64));
    let mut asm = Assembler::new(&mut buf);
    let (deopt_lbl, sp_lbl, epi_lbl) = (asm.get_label(), asm.get_label(), asm.get_label());
    let labels: std::vec::Vec<_> = (0..func.num_blocks()).map(|_| asm.get_label()).collect();

    asm.stp(x29, x30, ptr_pre(sp, -16));
    asm.mov(x29, sp);
    let mut saved_regs = vec![
        SavedReg { dwarf_reg: 29, cfa_offset: -16 },
        SavedReg { dwarf_reg: 30, cfa_offset: -8 },
    ];
    sp_adjust(&mut asm, false, frame_sub);
    for (i, &hw) in saved.iter().enumerate() {
        let off = (spill_bytes + fixed_bytes + i * 8) as i32;
        sp_mem_x(&mut asm, false, x(u32::from(hw)), off, x17);
        saved_regs.push(SavedReg { dwarf_reg: u16::from(hw), cfa_offset: -16 - (frame_sub as i32) + off });
    }
    sp_mem_x(&mut asm, false, x0, args_off, x17);
    sp_mem_x(&mut asm, false, x1, rt_off, x17);
    sp_mem_x(&mut asm, false, x2, out_off, x17);
    let prolog_end_offset = asm.data().len() as u32;

    let ld_i = |a: &mut Assembler<'_>, alloc: Allocation, tmp: Gp, addr_tmp: Gp| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) => a.mov(tmp, x(p.hw_enc() as u32)),
        (_, Some(s)) => sp_mem_x(a, true, tmp, slot_off(s.index()), addr_tmp),
        _ => {}
    };
    let st_i = |a: &mut Assembler<'_>, alloc: Allocation, src: Gp, addr_tmp: Gp| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) if x(p.hw_enc() as u32) != src => a.mov(x(p.hw_enc() as u32), src),
        (_, Some(s)) => sp_mem_x(a, false, src, slot_off(s.index()), addr_tmp),
        _ => {}
    };
    let ld_f = |a: &mut Assembler<'_>, alloc: Allocation, tmp: Vec, addr_tmp: Gp| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) => a.fmov(tmp, d(p.hw_enc() as u32)),
        (_, Some(s)) => sp_mem_d(a, true, tmp, slot_off(s.index()), addr_tmp),
        _ => {}
    };
    let st_f = |a: &mut Assembler<'_>, alloc: Allocation, src: Vec, addr_tmp: Gp| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) if p.hw_enc() as u32 != src.id() => a.fmov(d(p.hw_enc() as u32), src),
        (_, Some(s)) => sp_mem_d(a, false, src, slot_off(s.index()), addr_tmp),
        _ => {}
    };
    let call_tbl = |a: &mut Assembler<'_>, off: i32| {
        sp_mem_x(a, true, x16, rt_off, x17);
        a.ldr(x16, ptr(x16, 16));
        a.ldr(x16, ptr(x16, off));
        a.blr(x16);
    };

    for bi in 0..func.num_blocks() {
        asm.bind_label(labels[bi]);
        for item in out.block_insts_and_edits(func, Block::new(bi)) {
            match item {
                InstOrEdit::Edit(&Edit::Move { from, to }) => match (from.as_reg(), to.as_reg()) {
                    (Some(f), Some(t)) if f != t => match f.class() {
                        RegClass::Int => asm.mov(x(t.hw_enc() as u32), x(f.hw_enc() as u32)),
                        RegClass::Float => asm.fmov(d(t.hw_enc() as u32), d(f.hw_enc() as u32)),
                        RegClass::Vector => unreachable!(),
                    },
                    (Some(_), Some(_)) => {}
                    (Some(f), None) => {
                        let off = slot_off(to.as_stack().expect("stack").index());
                        match f.class() {
                            RegClass::Int => sp_mem_x(&mut asm, false, x(f.hw_enc() as u32), off, x17),
                            RegClass::Float => sp_mem_d(&mut asm, false, d(f.hw_enc() as u32), off, x17),
                            RegClass::Vector => unreachable!(),
                        }
                    }
                    (None, Some(t)) => {
                        let off = slot_off(from.as_stack().expect("stack").index());
                        match t.class() {
                            RegClass::Int => sp_mem_x(&mut asm, true, x(t.hw_enc() as u32), off, x17),
                            RegClass::Float => sp_mem_d(&mut asm, true, d(t.hw_enc() as u32), off, x17),
                            RegClass::Vector => unreachable!(),
                        }
                    }
                    (None, None) => { ld_i(&mut asm, from, x16, x17); st_i(&mut asm, to, x16, x17); }
                },
                InstOrEdit::Inst(inst) => {
                    let a = out.inst_allocs(inst);
                    match func.insts[inst.index()] {
                        RaInst::Jump(t) => asm.b(labels[t]),
                        RaInst::BranchIf { then_bb, else_bb } => {
                            ld_i(&mut asm, a[0], x16, x17);
                            asm.cbnz(x16, labels[then_bb]);
                            asm.b(labels[else_bb]);
                        }
                        RaInst::Return | RaInst::ReturnPair => {
                            sp_mem_x(&mut asm, true, x17, out_off, x0);
                            for (idx, &al) in a.iter().enumerate() {
                                if let Some(p) = al.as_reg() && p.class() == RegClass::Float {
                                    asm.fmov(x16, d(p.hw_enc() as u32));
                                } else {
                                    ld_i(&mut asm, al, x16, x0);
                                }
                                asm.str(x16, ptr(x17, (idx as i32) * 8));
                            }
                            asm.mov(w(0), imm(i64::from(STATUS_OK)));
                            asm.b(epi_lbl);
                        }
                        RaInst::Deopt => asm.b(deopt_lbl),
                        RaInst::Op(op) => match op {
                            PrimOp::Param { index } => {
                                sp_mem_x(&mut asm, true, x16, args_off, x17);
                                asm.ldr(x16, ptr(x16, i32::from(index) * 8));
                                if let Some(p) = a[0].as_reg() && p.class() == RegClass::Float {
                                    asm.fmov(d(p.hw_enc() as u32), x16);
                                } else {
                                    st_i(&mut asm, a[0], x16, x17);
                                }
                            }
                            PrimOp::ConstI64 { value } => { asm.mov(x16, imm(value)); st_i(&mut asm, a[0], x16, x17); }
                            PrimOp::ConstF64 { bits } => { asm.mov(x16, imm(bits as i64)); asm.fmov(d31, x16); st_f(&mut asm, a[0], d31, x17); }
                            PrimOp::NegI64Ovf { .. } => { ld_i(&mut asm, a[1], x16, x17); asm.negs(x16, x16); bcond(&mut asm, CondCode::VS, deopt_lbl); st_i(&mut asm, a[0], x16, x17); }
                            PrimOp::AbsI64Ovf { .. } => {
                                let ok = asm.get_label();
                                ld_i(&mut asm, a[1], x16, x17);
                                asm.cmp(x16, imm(0));
                                bcond(&mut asm, CondCode::GE, ok);
                                asm.negs(x16, x16);
                                bcond(&mut asm, CondCode::VS, deopt_lbl);
                                asm.bind_label(ok);
                                st_i(&mut asm, a[0], x16, x17);
                            }
                            PrimOp::BitNotI64 { .. } => { ld_i(&mut asm, a[1], x16, x17); asm.mvn(x16, x16); st_i(&mut asm, a[0], x16, x17); }
                            PrimOp::AddI64Ovf { .. } | PrimOp::SubI64Ovf { .. } | PrimOp::MulI64Ovf { .. }
                            | PrimOp::BitAndI64 { .. } | PrimOp::BitOrI64 { .. } | PrimOp::BitXorI64 { .. } => {
                                ld_i(&mut asm, a[1], x16, x0);
                                ld_i(&mut asm, a[2], x17, x0);
                                if matches!(op, PrimOp::AddI64Ovf { .. }) { asm.adds(x16, x16, x17); bcond(&mut asm, CondCode::VS, deopt_lbl); }
                                else if matches!(op, PrimOp::SubI64Ovf { .. }) { asm.subs(x16, x16, x17); bcond(&mut asm, CondCode::VS, deopt_lbl); }
                                else if matches!(op, PrimOp::MulI64Ovf { .. }) {
                                    asm.mul(x0, x16, x17);
                                    asm.smulh(x1, x16, x17);
                                    asm.asr(x2, x0, imm(63));
                                    asm.cmp(x1, x2);
                                    bcond(&mut asm, CondCode::NE, deopt_lbl);
                                    asm.mov(x16, x0);
                                }
                                else if matches!(op, PrimOp::BitAndI64 { .. }) { asm.and_(x16, x16, x17); }
                                else if matches!(op, PrimOp::BitOrI64 { .. }) { asm.orr(x16, x16, x17); }
                                else { asm.eor(x16, x16, x17); }
                                st_i(&mut asm, a[0], x16, x17);
                            }
                            PrimOp::ShlI64Ovf { .. } => {
                                ld_i(&mut asm, a[1], x16, x0);
                                ld_i(&mut asm, a[2], x17, x0);
                                asm.cmp(x17, imm(64));
                                bcond(&mut asm, CondCode::CS, deopt_lbl);
                                asm.lslv(x0, x16, x17);
                                asm.asrv(x1, x0, x17);
                                asm.cmp(x1, x16);
                                bcond(&mut asm, CondCode::NE, deopt_lbl);
                                st_i(&mut asm, a[0], x0, x17);
                            }
                            PrimOp::ShrI64 { .. } => {
                                let ok = asm.get_label();
                                ld_i(&mut asm, a[1], x16, x0);
                                ld_i(&mut asm, a[2], x17, x0);
                                asm.cmp(x17, imm(0));
                                bcond(&mut asm, CondCode::LT, deopt_lbl);
                                asm.cmp(x17, imm(63));
                                bcond(&mut asm, CondCode::LE, ok);
                                asm.mov(x17, imm(63));
                                asm.bind_label(ok);
                                asm.asrv(x16, x16, x17);
                                st_i(&mut asm, a[0], x16, x17);
                            }
                            PrimOp::FloorDivI64 { .. } | PrimOp::ModI64 { .. } => {
                                let (chk_ok, done) = (asm.get_label(), asm.get_label());
                                ld_i(&mut asm, a[1], x16, x0);
                                ld_i(&mut asm, a[2], x17, x0);
                                asm.cbz(x17, deopt_lbl);
                                asm.mov(x0, imm(-1));
                                asm.cmp(x17, x0);
                                bcond(&mut asm, CondCode::NE, chk_ok);
                                asm.mov(x0, imm(i64::MIN));
                                asm.cmp(x16, x0);
                                bcond(&mut asm, CondCode::EQ, deopt_lbl);
                                asm.bind_label(chk_ok);
                                asm.sdiv(x0, x16, x17);
                                asm.msub(x1, x0, x17, x16);
                                asm.cbz(x1, done);
                                asm.eor(x2, x1, x17);
                                asm.cmp(x2, imm(0));
                                bcond(&mut asm, CondCode::GE, done);
                                if matches!(op, PrimOp::FloorDivI64 { .. }) { asm.sub(x0, x0, imm(1)); }
                                else { asm.add(x1, x1, x17); }
                                asm.bind_label(done);
                                st_i(&mut asm, a[0], if matches!(op, PrimOp::FloorDivI64 { .. }) { x0 } else { x1 }, x17);
                            }
                            PrimOp::CmpI64 { pred, .. } => {
                                let cond = match pred {
                                    CmpPred::Eq => CondCode::EQ, CmpPred::Ne => CondCode::NE,
                                    CmpPred::Lt => CondCode::LT, CmpPred::Le => CondCode::LE,
                                    CmpPred::Gt => CondCode::GT, CmpPred::Ge => CondCode::GE,
                                };
                                ld_i(&mut asm, a[1], x16, x0);
                                ld_i(&mut asm, a[2], x17, x0);
                                asm.cmp(x16, x17);
                                emit_setcc(&mut asm, x16, cond);
                                st_i(&mut asm, a[0], x16, x17);
                            }
                            PrimOp::AddF64 { .. } | PrimOp::SubF64 { .. } | PrimOp::MulF64 { .. } | PrimOp::DivF64 { .. } => {
                                ld_f(&mut asm, a[2], d31, x17);
                                if matches!(op, PrimOp::DivF64 { .. }) {
                                    asm.mov(x16, imm(0));
                                    asm.fmov(d29, x16);
                                    asm.fcmp(d31, d29);
                                    bcond(&mut asm, CondCode::EQ, deopt_lbl);
                                }
                                ld_f(&mut asm, a[1], d29, x17);
                                if matches!(op, PrimOp::AddF64 { .. }) { asm.fadd(d31, d29, d31); }
                                else if matches!(op, PrimOp::SubF64 { .. }) { asm.fsub(d31, d29, d31); }
                                else if matches!(op, PrimOp::MulF64 { .. }) { asm.fmul(d31, d29, d31); }
                                else { asm.fdiv(d31, d29, d31); }
                                st_f(&mut asm, a[0], d31, x17);
                            }
                            PrimOp::FloorDivF64 { .. } => {
                                asm.mov(x16, imm(0));
                                asm.fmov(d31, x16);
                                asm.fcmp(d1, d31);
                                bcond(&mut asm, CondCode::EQ, deopt_lbl);
                                call_tbl(&mut asm, LIBM_FLOORDIV_OFF);
                            }
                            PrimOp::ModF64 { .. } => {
                                asm.mov(x16, imm(0));
                                asm.fmov(d31, x16);
                                asm.fcmp(d1, d31);
                                bcond(&mut asm, CondCode::EQ, deopt_lbl);
                                call_tbl(&mut asm, LIBM_MOD_OFF);
                            }
                            PrimOp::NegF64 { .. } => { ld_f(&mut asm, a[1], d31, x17); asm.fneg(d31, d31); st_f(&mut asm, a[0], d31, x17); }
                            PrimOp::AbsF64 { .. } => { ld_f(&mut asm, a[1], d31, x17); asm.fabs(d31, d31); st_f(&mut asm, a[0], d31, x17); }
                            PrimOp::CmpF64 { pred, .. } => {
                                ld_f(&mut asm, a[1], d29, x17);
                                ld_f(&mut asm, a[2], d31, x17);
                                asm.fcmp(d29, d31);
                                let cond = match pred {
                                    CmpPred::Eq => CondCode::EQ, CmpPred::Ne => CondCode::NE,
                                    CmpPred::Lt => CondCode::MI, CmpPred::Le => CondCode::LS,
                                    CmpPred::Gt => CondCode::GT, CmpPred::Ge => CondCode::GE,
                                };
                                emit_setcc(&mut asm, x16, cond);
                                st_i(&mut asm, a[0], x16, x17);
                            }
                            PrimOp::IntToF64 { .. } => { ld_i(&mut asm, a[1], x16, x17); asm.scvtf(d31, x16); st_f(&mut asm, a[0], d31, x17); }
                            PrimOp::F64ToInt { .. } => {
                                ld_f(&mut asm, a[1], d31, x17);
                                asm.mov(x16, imm(0xC3E0_0000_0000_0000u64 as i64)); // -2^63
                                asm.fmov(d29, x16);
                                asm.fcmp(d31, d29);
                                bcond(&mut asm, CondCode::LT, deopt_lbl); // < -2^63 or NaN
                                asm.mov(x16, imm(0x43E0_0000_0000_0000u64 as i64)); // +2^63
                                asm.fmov(d29, x16);
                                asm.fcmp(d31, d29);
                                bcond(&mut asm, CondCode::GE, deopt_lbl); // >= +2^63
                                asm.fcvtzs(x16, d31);
                                st_i(&mut asm, a[0], x16, x17);
                            }
                            PrimOp::LibmUnary { func, .. } => {
                                if func == Libm1::Sqrt {
                                    asm.mov(x16, imm(0));
                                    asm.fmov(d31, x16);
                                    asm.fcmp(d0, d31);
                                    bcond(&mut asm, CondCode::MI, deopt_lbl);
                                }
                                call_tbl(&mut asm, libm1_offset(func));
                            }
                            PrimOp::LibmBinary { .. } => call_tbl(&mut asm, LIBM_HYPOT_OFF),
                            PrimOp::SafepointPoll {} => {
                                sp_mem_x(&mut asm, true, x16, rt_off, x17);
                                asm.ldr(x17, ptr(x16, 0));
                                asm.ldr(x17, ptr(x17, 0));
                                asm.ldr(x16, ptr(x16, 8));
                                asm.cmp(x17, x16);
                                bcond(&mut asm, CondCode::NE, sp_lbl);
                            }
                        },
                    }
                }
            }
        }
    }
    asm.bind_label(deopt_lbl);
    asm.mov(w(0), imm(i64::from(STATUS_DEOPT)));
    asm.b(epi_lbl);
    asm.bind_label(sp_lbl);
    asm.mov(w(0), imm(i64::from(STATUS_SAFEPOINT)));
    asm.bind_label(epi_lbl);
    for (i, &hw) in saved.iter().enumerate().rev() {
        let off = (spill_bytes + fixed_bytes + i * 8) as i32;
        sp_mem_x(&mut asm, true, x(u32::from(hw)), off, x17);
    }
    sp_adjust(&mut asm, true, frame_sub);
    asm.ldp(x29, x30, ptr_post(sp, 16));
    asm.ret(x30);
    if let Some(err) = asm.error() { return Err(CodegenError(format!("aarch64 asm: {err:?}"))); }
    let fin = buf.finish().map_err(|e| CodegenError(format!("aarch64 finalize: {e:?}")))?;
    Ok((fin.data().to_vec(), PrologueCfi {
        frame_size: (16 + frame_sub) as u32,
        cfa_reg: Some(29), saved_regs, prolog_end_offset,
    }))
}
