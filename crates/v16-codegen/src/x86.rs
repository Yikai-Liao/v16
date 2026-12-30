// SPDX-License-Identifier: MIT
//! `x86_64` SysV ABI emitter using dedicated temps (`RAX, RCX, RDX, R11, XMM15`).

use asmkit::{Arch, CodeBuffer, Environment, x86};
use regalloc2::{Allocation, Block, Edit, Function, InstOrEdit, Output, RegClass};
use v16_codepool::{PrologueCfi, SavedReg};
use v16_ir::{CmpPred, Libm1, PrimOp};

use crate::{
    CodegenError, LIBM_FLOORDIV_OFF, LIBM_HYPOT_OFF, LIBM_MOD_OFF, RaFunc, RaInst, STATUS_DEOPT,
    STATUS_OK, STATUS_SAFEPOINT, libm1_offset, used_callee_saves,
};

fn gp(hw: usize) -> x86::Gpq {
    match hw {
        0 => x86::RAX, 1 => x86::RCX, 2 => x86::RDX, 3 => x86::RBX, 6 => x86::RSI, 7 => x86::RDI,
        8 => x86::R8, 9 => x86::R9, 10 => x86::R10, 11 => x86::R11, 12 => x86::R12,
        13 => x86::R13, 14 => x86::R14, 15 => x86::R15,
        _ => unreachable!("unexpected x86_64 gpr {hw}"),
    }
}

pub(crate) fn emit(func: &RaFunc, out: &Output) -> Result<(Vec<u8>, PrologueCfi), CodegenError> {
    use x86::*;
    let saved = used_callee_saves(out, &[3, 12, 13, 14, 15]);
    let cs_bytes = saved.len() * 8;
    let local_bytes = 24 + out.num_spillslots * 8;
    let frame_sub = ((cs_bytes + local_bytes + 15) & !15) - cs_bytes;
    let (args_off, rt_off, out_off) = (-(cs_bytes as i32 + 8), -(cs_bytes as i32 + 16), -(cs_bytes as i32 + 24));
    let slot_off = |s: usize| -(cs_bytes as i32 + 24 + (s as i32 + 1) * 8);

    let mut buf = CodeBuffer::new(Environment::new(Arch::X64));
    let mut asm = Assembler::new(&mut buf);
    let (deopt_lbl, sp_lbl, epi_lbl) = (asm.get_label(), asm.get_label(), asm.get_label());
    let labels: std::vec::Vec<_> = (0..func.num_blocks()).map(|_| asm.get_label()).collect();

    asm.push(RBP);
    asm.mov(RBP, RSP);
    let mut saved_regs = vec![SavedReg { dwarf_reg: 6, cfa_offset: -16 }];
    for (i, &hw) in saved.iter().enumerate() {
        asm.push(gp(usize::from(hw)));
        saved_regs.push(SavedReg { dwarf_reg: u16::from(hw), cfa_offset: -16 - ((i as i32 + 1) * 8) });
    }
    if frame_sub > 0 { asm.sub(RSP, frame_sub as i32); }
    asm.mov(qword_ptr(RBP, args_off), RDI);
    asm.mov(qword_ptr(RBP, rt_off), RSI);
    asm.mov(qword_ptr(RBP, out_off), RDX);
    let prolog_end_offset = asm.data().len() as u32;

    let ld_i = |a: &mut Assembler<'_>, alloc: Allocation, tmp: Gpq| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) => a.mov(tmp, gp(p.hw_enc())),
        (_, Some(s)) => a.mov(tmp, qword_ptr(RBP, slot_off(s.index()))),
        _ => {}
    };
    let st_i = |a: &mut Assembler<'_>, alloc: Allocation, src: Gpq| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) if gp(p.hw_enc()) != src => a.mov(gp(p.hw_enc()), src),
        (_, Some(s)) => a.mov(qword_ptr(RBP, slot_off(s.index())), src),
        _ => {}
    };
    let ld_f = |a: &mut Assembler<'_>, alloc: Allocation, tmp: Xmm| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) if p.hw_enc() as u32 != tmp.id() => a.movsd(tmp, xmm(p.hw_enc() as u32)),
        (_, Some(s)) => a.movsd(tmp, qword_ptr(RBP, slot_off(s.index()))),
        _ => {}
    };
    let st_f = |a: &mut Assembler<'_>, alloc: Allocation, src: Xmm| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) if p.hw_enc() as u32 != src.id() => a.movsd(xmm(p.hw_enc() as u32), src),
        (_, Some(s)) => a.movsd(qword_ptr(RBP, slot_off(s.index())), src),
        _ => {}
    };
    let call_tbl = |a: &mut Assembler<'_>, off: i32| {
        a.mov(RAX, qword_ptr(RBP, rt_off));
        a.mov(RAX, qword_ptr(RAX, 16));
        a.call(qword_ptr(RAX, off));
    };
    let chk_nz_f64 = |a: &mut Assembler<'_>, alloc: Allocation| {
        let ok = a.get_label();
        a.mov(RAX, 0i64);
        a.movq(XMM15, RAX);
        if let Some(p) = alloc.as_reg() { a.ucomisd(xmm(p.hw_enc() as u32), XMM15); }
        else if let Some(s) = alloc.as_stack() { a.ucomisd(XMM15, qword_ptr(RBP, slot_off(s.index()))); }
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
                        RegClass::Float => asm.movsd(xmm(t.hw_enc() as u32), xmm(f.hw_enc() as u32)),
                        RegClass::Vector => unreachable!(),
                    },
                    (Some(_), Some(_)) => {}
                    (Some(f), None) => {
                        let s = to.as_stack().expect("stack");
                        match f.class() {
                            RegClass::Int => asm.mov(qword_ptr(RBP, slot_off(s.index())), gp(f.hw_enc())),
                            RegClass::Float => asm.movsd(qword_ptr(RBP, slot_off(s.index())), xmm(f.hw_enc() as u32)),
                            RegClass::Vector => unreachable!(),
                        }
                    }
                    (None, Some(t)) => {
                        let s = from.as_stack().expect("stack");
                        match t.class() {
                            RegClass::Int => asm.mov(gp(t.hw_enc()), qword_ptr(RBP, slot_off(s.index()))),
                            RegClass::Float => asm.movsd(xmm(t.hw_enc() as u32), qword_ptr(RBP, slot_off(s.index()))),
                            RegClass::Vector => unreachable!(),
                        }
                    }
                    (None, None) => { ld_i(&mut asm, from, RAX); st_i(&mut asm, to, RAX); }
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
                                if let Some(p) = al.as_reg() && p.class() == RegClass::Float {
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
                        RaInst::Op(op) => match op {
                            PrimOp::Param { index } => {
                                asm.mov(RAX, qword_ptr(RBP, args_off));
                                asm.mov(RAX, qword_ptr(RAX, i32::from(index) * 8));
                                if a[0].as_reg().is_some_and(|p| p.class() == RegClass::Float) {
                                    asm.movq(xmm(a[0].as_reg().unwrap().hw_enc() as u32), RAX);
                                } else if a[0].as_reg().is_some() || a[0].as_stack().is_some() {
                                    st_i(&mut asm, a[0], RAX);
                                }
                            }
                            PrimOp::ConstI64 { value } => { asm.mov(RAX, value); st_i(&mut asm, a[0], RAX); }
                            PrimOp::ConstF64 { bits } => { asm.mov(RAX, bits as i64); asm.movq(XMM15, RAX); st_f(&mut asm, a[0], XMM15); }
                            PrimOp::NegI64Ovf { .. } => { ld_i(&mut asm, a[1], RAX); asm.neg(RAX); asm.jo(deopt_lbl); st_i(&mut asm, a[0], RAX); }
                            PrimOp::AbsI64Ovf { .. } => {
                                let ok = asm.get_label();
                                ld_i(&mut asm, a[1], RAX);
                                asm.test(RAX, RAX);
                                asm.jns(ok);
                                asm.neg(RAX);
                                asm.jo(deopt_lbl);
                                asm.bind_label(ok);
                                st_i(&mut asm, a[0], RAX);
                            }
                            PrimOp::AddI64Ovf { .. } | PrimOp::SubI64Ovf { .. } | PrimOp::MulI64Ovf { .. }
                            | PrimOp::BitAndI64 { .. } | PrimOp::BitOrI64 { .. } | PrimOp::BitXorI64 { .. } => {
                                ld_i(&mut asm, a[1], RAX);
                                ld_i(&mut asm, a[2], R11);
                                if matches!(op, PrimOp::AddI64Ovf { .. }) { asm.add(RAX, R11); asm.jo(deopt_lbl); }
                                else if matches!(op, PrimOp::SubI64Ovf { .. }) { asm.sub(RAX, R11); asm.jo(deopt_lbl); }
                                else if matches!(op, PrimOp::MulI64Ovf { .. }) { asm.imul(RAX, R11); asm.jo(deopt_lbl); }
                                else if matches!(op, PrimOp::BitAndI64 { .. }) { asm.and_(RAX, R11); }
                                else if matches!(op, PrimOp::BitOrI64 { .. }) { asm.or_(RAX, R11); }
                                else { asm.xor_(RAX, R11); }
                                st_i(&mut asm, a[0], RAX);
                            }
                            PrimOp::BitNotI64 { .. } => { ld_i(&mut asm, a[1], RAX); asm.not_(RAX); st_i(&mut asm, a[0], RAX); }
                            PrimOp::ShlI64Ovf { .. } => {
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
                            PrimOp::ShrI64 { .. } => {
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
                            PrimOp::FloorDivI64 { .. } | PrimOp::ModI64 { .. } => {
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
                                if matches!(op, PrimOp::FloorDivI64 { .. }) { asm.sub(RAX, 1i32); }
                                else { asm.add(RDX, R11); }
                                asm.bind_label(done);
                                st_i(&mut asm, a[0], if matches!(op, PrimOp::FloorDivI64 { .. }) { RAX } else { RDX });
                            }
                            PrimOp::CmpI64 { pred, .. } => {
                                ld_i(&mut asm, a[1], RAX);
                                ld_i(&mut asm, a[2], R11);
                                asm.cmp(RAX, R11);
                                match pred {
                                    CmpPred::Eq => asm.setz(AL), CmpPred::Ne => asm.setnz(AL),
                                    CmpPred::Lt => asm.setl(AL), CmpPred::Le => asm.setle(AL),
                                    CmpPred::Gt => asm.setnle(AL), CmpPred::Ge => asm.setnl(AL),
                                }
                                asm.movzx(EAX, AL);
                                st_i(&mut asm, a[0], RAX);
                            }
                            PrimOp::AddF64 { .. } | PrimOp::SubF64 { .. } | PrimOp::MulF64 { .. } | PrimOp::DivF64 { .. } => {
                                if matches!(op, PrimOp::DivF64 { .. }) { chk_nz_f64(&mut asm, a[2]); }
                                ld_f(&mut asm, a[1], XMM15);
                                let rhs_mem = a[2].as_stack().map(|s| qword_ptr(RBP, slot_off(s.index())));
                                match (op, a[2].as_reg(), rhs_mem) {
                                    (PrimOp::AddF64 { .. }, Some(p), _) => asm.addsd(XMM15, xmm(p.hw_enc() as u32)),
                                    (PrimOp::AddF64 { .. }, _, Some(m)) => asm.addsd(XMM15, m),
                                    (PrimOp::SubF64 { .. }, Some(p), _) => asm.subsd(XMM15, xmm(p.hw_enc() as u32)),
                                    (PrimOp::SubF64 { .. }, _, Some(m)) => asm.subsd(XMM15, m),
                                    (PrimOp::MulF64 { .. }, Some(p), _) => asm.mulsd(XMM15, xmm(p.hw_enc() as u32)),
                                    (PrimOp::MulF64 { .. }, _, Some(m)) => asm.mulsd(XMM15, m),
                                    (PrimOp::DivF64 { .. }, Some(p), _) => asm.divsd(XMM15, xmm(p.hw_enc() as u32)),
                                    (PrimOp::DivF64 { .. }, _, Some(m)) => asm.divsd(XMM15, m),
                                    _ => {}
                                }
                                st_f(&mut asm, a[0], XMM15);
                            }
                            PrimOp::FloorDivF64 { .. } => { chk_nz_f64(&mut asm, a[2]); call_tbl(&mut asm, LIBM_FLOORDIV_OFF); }
                            PrimOp::ModF64 { .. } => { chk_nz_f64(&mut asm, a[2]); call_tbl(&mut asm, LIBM_MOD_OFF); }
                            PrimOp::NegF64 { .. } => {
                                ld_f(&mut asm, a[1], XMM15);
                                asm.movq(RAX, XMM15);
                                asm.mov(R11, i64::MIN);
                                asm.xor_(RAX, R11);
                                asm.movq(XMM15, RAX);
                                st_f(&mut asm, a[0], XMM15);
                            }
                            PrimOp::AbsF64 { .. } => {
                                ld_f(&mut asm, a[1], XMM15);
                                asm.movq(RAX, XMM15);
                                asm.mov(R11, i64::MAX);
                                asm.and_(RAX, R11);
                                asm.movq(XMM15, RAX);
                                st_f(&mut asm, a[0], XMM15);
                            }
                            PrimOp::CmpF64 { pred, .. } => {
                                let (swapped_lhs, swapped_rhs) = match pred {
                                    CmpPred::Lt | CmpPred::Le => (a[2], a[1]),
                                    CmpPred::Eq | CmpPred::Ne | CmpPred::Gt | CmpPred::Ge => (a[1], a[2]),
                                };
                                ld_f(&mut asm, swapped_lhs, XMM15);
                                if let Some(p) = swapped_rhs.as_reg() { asm.ucomisd(XMM15, xmm(p.hw_enc() as u32)); }
                                else if let Some(s) = swapped_rhs.as_stack() { asm.ucomisd(XMM15, qword_ptr(RBP, slot_off(s.index()))); }
                                match pred {
                                    CmpPred::Gt | CmpPred::Lt => { asm.setnbe(AL); asm.movzx(EAX, AL); }
                                    CmpPred::Ge | CmpPred::Le => { asm.setnb(AL); asm.movzx(EAX, AL); }
                                    CmpPred::Eq => { asm.setnp(AL); asm.setz(CL); asm.and_(AL, CL); asm.movzx(EAX, AL); }
                                    CmpPred::Ne => { asm.setp(AL); asm.setnz(CL); asm.or_(AL, CL); asm.movzx(EAX, AL); }
                                }
                                st_i(&mut asm, a[0], RAX);
                            }
                            PrimOp::IntToF64 { .. } => { ld_i(&mut asm, a[1], RAX); asm.cvtsi2sd(XMM15, RAX); st_f(&mut asm, a[0], XMM15); }
                            PrimOp::F64ToInt { .. } => {
                                ld_f(&mut asm, a[1], XMM15);
                                asm.mov(RAX, 0xC3E0_0000_0000_0000u64 as i64); // -2^63
                                asm.movq(XMM14, RAX);
                                asm.ucomisd(XMM15, XMM14);
                                asm.jp(deopt_lbl);
                                asm.jb(deopt_lbl);
                                asm.mov(RAX, 0x43E0_0000_0000_0000u64 as i64); // +2^63
                                asm.movq(XMM14, RAX);
                                asm.ucomisd(XMM15, XMM14);
                                asm.jnb(deopt_lbl);
                                asm.cvttsd2si(RAX, XMM15);
                                st_i(&mut asm, a[0], RAX);
                            }
                            PrimOp::LibmUnary { func, .. } => {
                                if func == Libm1::Sqrt {
                                    asm.xorpd(XMM15, XMM15);
                                    asm.ucomisd(XMM15, XMM0);
                                    asm.jnbe(deopt_lbl);
                                }
                                call_tbl(&mut asm, libm1_offset(func));
                            }
                            PrimOp::LibmBinary { .. } => call_tbl(&mut asm, LIBM_HYPOT_OFF),
                            PrimOp::SafepointPoll {} => {
                                asm.mov(RAX, qword_ptr(RBP, rt_off));
                                asm.mov(R11, qword_ptr(RAX, 0));
                                asm.mov(R11, qword_ptr(R11, 0));
                                asm.cmp(R11, qword_ptr(RAX, 8));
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
    if frame_sub > 0 { asm.add(RSP, frame_sub as i32); }
    for &hw in saved.iter().rev() { asm.pop(gp(usize::from(hw))); }
    asm.pop(RBP);
    asm.ret();
    if let Some(err) = asm.error() { return Err(CodegenError(format!("x86_64 asm: {err:?}"))); }
    let fin = buf.finish().map_err(|e| CodegenError(format!("x86_64 finalize: {e:?}")))?;
    Ok((fin.data().to_vec(), PrologueCfi {
        frame_size: (8 + cs_bytes + frame_sub) as u32,
        cfa_reg: Some(6), saved_regs, prolog_end_offset,
    }))
}
