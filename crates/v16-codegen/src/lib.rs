// SPDX-License-Identifier: MIT
//! Dual-ISA (`x86_64` / `aarch64`) Slice-0 compiler using `regalloc2` + `asmkit` + decode seal.

#![forbid(unsafe_code)]

use std::fmt;

use asmkit::{Arch, CodeBuffer, CondCode, Environment, Label, OperandCast, aarch64 as a64, x86};
use exarmo_aarch64::disassemble as a64_disassemble;
use iced_x86::{Code, Decoder, DecoderOptions, Formatter, IntelFormatter, Mnemonic};
use regalloc2::{
    Allocation, Block, Edit, Function, Inst, InstOrEdit, InstRange, MachineEnv, Operand, Output,
    PReg, PRegSet, RegClass, RegallocOptions, VReg,
};
use v16_codepool::{PrologueCfi, SavedReg};
use v16_ir::{CmpPred, EntityRef, PrimGraph, PrimOp, verify_graph};

/// Supported emission target architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetArch { X86_64, AArch64 }
impl TargetArch {
    pub const fn as_str(self) -> &'static str {
        match self { Self::X86_64 => "x86_64", Self::AArch64 => "arm64" }
    }
}

/// Error returned when verification, register allocation, assembly, or decode sealing fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodegenError(pub String);
impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for CodegenError {}

/// Immutable machine-code artifact guaranteed decoded with 0 INVALID instructions and 0 NOPs.
#[derive(Debug, Clone)]
pub struct CompiledArtifact {
    arch: TargetArch,
    code: Vec<u8>,
    prologue_cfi: Option<PrologueCfi>,
    disasm: Vec<String>,
}

impl CompiledArtifact {
    fn seal(arch: TargetArch, code: Vec<u8>, prologue_cfi: Option<PrologueCfi>) -> Result<Self, CodegenError> {
        if code.is_empty() { return Err(CodegenError("empty machine code".into())); }
        let disasm = match arch {
            TargetArch::X86_64 => decode_verify_x86_64(&code)?,
            TargetArch::AArch64 => decode_verify_aarch64(&code)?,
        };
        Ok(Self { arch, code, prologue_cfi, disasm })
    }
    pub fn arch(&self) -> TargetArch { self.arch }
    pub fn code(&self) -> &[u8] { &self.code }
    pub fn prologue_cfi(&self) -> Option<&PrologueCfi> { self.prologue_cfi.as_ref() }
    pub fn disasm(&self) -> &[String] { &self.disasm }
}

fn decode_verify_x86_64(code: &[u8]) -> Result<Vec<String>, CodegenError> {
    let (mut dec, mut fmt, mut out, mut consumed) = (Decoder::with_ip(64, code, 0, DecoderOptions::NONE), IntelFormatter::new(), Vec::new(), 0usize);
    while dec.can_decode() {
        let inst = dec.decode();
        if inst.code() == Code::INVALID { return Err(CodegenError(format!("x86_64 INVALID at {consumed:#x}"))); }
        if matches!(inst.mnemonic(), Mnemonic::Nop | Mnemonic::Fnop) { return Err(CodegenError(format!("x86_64 NOP at {consumed:#x}"))); }
        let mut s = String::new();
        fmt.format(&inst, &mut s);
        consumed += inst.len();
        out.push(s);
    }
    if consumed != code.len() { return Err(CodegenError(format!("x86_64 decode mismatch: {consumed} != {}", code.len()))); }
    Ok(out)
}

fn decode_verify_aarch64(code: &[u8]) -> Result<Vec<String>, CodegenError> {
    if !code.len().is_multiple_of(4) { return Err(CodegenError(format!("aarch64 unaligned len {}", code.len()))); }
    let mut out = Vec::new();
    for (addr, dec) in a64_disassemble(code, 0) {
        let inst = dec.map_err(|e| CodegenError(format!("aarch64 INVALID at {addr:#x}: {e:?}")))?;
        if inst.mnemonic().name() == "nop" { return Err(CodegenError(format!("aarch64 NOP at {addr:#x}"))); }
        out.push(inst.at(addr).to_string());
    }
    if out.len() * 4 != code.len() { return Err(CodegenError("aarch64 decode count mismatch".into())); }
    Ok(out)
}

struct RaFunc { ops: Vec<PrimOp>, operands: Vec<Vec<Operand>> }
impl RaFunc {
    fn from_graph(graph: &PrimGraph) -> Self {
        let ops: Vec<PrimOp> = graph.ops.values().copied().collect();
        let vr = |i: usize| VReg::new(i, RegClass::Int);
        let operands = ops.iter().enumerate().map(|(i, op)| match *op {
            PrimOp::Param { .. } | PrimOp::ConstI64 { .. } => vec![Operand::reg_def(vr(i))],
            PrimOp::AddI64Ovf { lhs, rhs } | PrimOp::SubI64Ovf { lhs, rhs }
            | PrimOp::MulI64Ovf { lhs, rhs } | PrimOp::CmpI64 { lhs, rhs, .. } =>
                vec![Operand::reg_def(vr(i)), Operand::reg_use(vr(lhs.index())), Operand::reg_use(vr(rhs.index()))],
            PrimOp::Return { val } => vec![Operand::reg_use(vr(val.index()))],
        }).collect();
        Self { ops, operands }
    }
}

impl Function for RaFunc {
    fn num_insts(&self) -> usize { self.ops.len() }
    fn num_blocks(&self) -> usize { 1 }
    fn entry_block(&self) -> Block { Block::new(0) }
    fn block_insns(&self, _: Block) -> InstRange { InstRange::new(Inst::new(0), Inst::new(self.ops.len())) }
    fn block_succs(&self, _: Block) -> &[Block] { &[] }
    fn block_preds(&self, _: Block) -> &[Block] { &[] }
    fn block_params(&self, _: Block) -> &[VReg] { &[] }
    fn is_ret(&self, i: Inst) -> bool { matches!(self.ops[i.index()], PrimOp::Return { .. }) }
    fn is_branch(&self, _: Inst) -> bool { false }
    fn branch_blockparams(&self, _: Block, _: Inst, _: usize) -> &[VReg] { &[] }
    fn inst_operands(&self, i: Inst) -> &[Operand] { &self.operands[i.index()] }
    fn inst_clobbers(&self, _: Inst) -> PRegSet { PRegSet::empty() }
    fn num_vregs(&self) -> usize { self.ops.len() }
    fn spillslot_size(&self, _: RegClass) -> usize { 1 }
}

fn preg_set(regs: &[u8]) -> PRegSet {
    let mut set = PRegSet::empty();
    for &r in regs { set.add(PReg::new(usize::from(r), RegClass::Int)); }
    set
}

fn machine_env(arch: TargetArch) -> MachineEnv {
    let (pref, non_pref, scratch) = match arch {
        TargetArch::X86_64 => (&[1u8, 2, 8, 9, 10, 11][..], &[3u8, 12, 13, 14, 15][..], 0usize),
        TargetArch::AArch64 => (&[9u8, 10, 11, 12, 13, 14][..], &[19u8, 20, 21, 22][..], 16usize),
    };
    MachineEnv {
        preferred_regs_by_class: [preg_set(pref), PRegSet::empty(), PRegSet::empty()],
        non_preferred_regs_by_class: [preg_set(non_pref), PRegSet::empty(), PRegSet::empty()],
        scratch_by_class: [Some(PReg::new(scratch, RegClass::Int)), None, None],
        fixed_stack_slots: Vec::new(),
    }
}

fn used_callee_saves(out: &Output, ids: &[u8]) -> Vec<u8> {
    let mut used = Vec::new();
    let mut mark = |a: Allocation| {
        if let Some(p) = a.as_reg() {
            let hw = p.hw_enc() as u8;
            if ids.contains(&hw) && !used.contains(&hw) { used.push(hw); }
        }
    };
    for &a in &out.allocs { mark(a); }
    for (_, Edit::Move { from, to }) in &out.edits { mark(*from); mark(*to); }
    used.sort_unstable();
    used
}

/// Compile and decode-verify a [`PrimGraph`] for `arch`.
/// ABI: `extern "C" fn(args: *const i64, out_status: *mut u8) -> i64` (`0=ok, 1=overflow_deopt`).
pub fn compile_graph(graph: &PrimGraph, arch: TargetArch) -> Result<CompiledArtifact, CodegenError> {
    verify_graph(graph).map_err(|e| CodegenError(format!("verify_graph failed: {e:?}")))?;
    let (func, env) = (RaFunc::from_graph(graph), machine_env(arch));
    let out = regalloc2::run(&func, &env, &RegallocOptions::default())
        .map_err(|e| CodegenError(format!("regalloc2 failed: {e:?}")))?;
    #[cfg(any(debug_assertions, test))]
    {
        let mut checker = regalloc2::checker::Checker::new(&func, &env);
        checker.prepare(&out);
        checker.run().map_err(|e| CodegenError(format!("regalloc2 checker failed: {e:?}")))?;
    }
    let (bytes, cfi) = match arch {
        TargetArch::X86_64 => emit_x86_64(&func, &out)?,
        TargetArch::AArch64 => emit_aarch64(&func, &out)?,
    };
    CompiledArtifact::seal(arch, bytes, Some(cfi))
}

fn x86_gp(hw: usize) -> x86::Gpq {
    match hw {
        0 => x86::RAX, 1 => x86::RCX, 2 => x86::RDX, 3 => x86::RBX,
        8 => x86::R8, 9 => x86::R9, 10 => x86::R10, 11 => x86::R11,
        12 => x86::R12, 13 => x86::R13, 14 => x86::R14, 15 => x86::R15,
        _ => unreachable!("unexpected x86_64 reg {hw}"),
    }
}

fn emit_x86_64(func: &RaFunc, out: &Output) -> Result<(Vec<u8>, PrologueCfi), CodegenError> {
    use x86::*;
    let saved = used_callee_saves(out, &[3, 12, 13, 14, 15]);
    let cs_bytes = saved.len() * 8;
    let frame_sub = ((cs_bytes + out.num_spillslots * 8 + 15) & !15) - cs_bytes;
    let slot_off = |s: usize| -((cs_bytes + (s + 1) * 8) as i32);
    let mut buf = CodeBuffer::new(Environment::new(Arch::X64));
    let mut asm = Assembler::new(&mut buf);
    let (deopt_lbl, epi_lbl) = (asm.get_label(), asm.get_label());

    asm.push(RBP);
    asm.mov(RBP, RSP);
    let mut saved_regs = vec![SavedReg { dwarf_reg: 6, cfa_offset: -16 }];
    for (i, &hw) in saved.iter().enumerate() {
        asm.push(x86_gp(usize::from(hw)));
        saved_regs.push(SavedReg { dwarf_reg: u16::from(hw), cfa_offset: -16 - ((i as i32 + 1) * 8) });
    }
    if frame_sub > 0 { asm.sub(RSP, frame_sub as i32); }
    let prolog_end_offset = asm.data().len() as u32;

    let load = |a: &mut Assembler<'_>, alloc: Allocation, tmp: Gpq| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) => a.mov(tmp, x86_gp(p.hw_enc())),
        (_, Some(s)) => a.mov(tmp, qword_ptr(RBP, slot_off(s.index()))),
        _ => {}
    };
    let store = |a: &mut Assembler<'_>, alloc: Allocation, src: Gpq| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) if x86_gp(p.hw_enc()) != src => a.mov(x86_gp(p.hw_enc()), src),
        (_, Some(s)) => a.mov(qword_ptr(RBP, slot_off(s.index())), src),
        _ => {}
    };
    let alu = |a: &mut Assembler<'_>, kind: u8, lhs: Allocation, rhs: Allocation, dst: Allocation| {
        load(a, lhs, RAX);
        match (kind, rhs.as_reg(), rhs.as_stack()) {
            (0, Some(p), _) => a.add(RAX, x86_gp(p.hw_enc())),
            (0, _, Some(s)) => a.add(RAX, qword_ptr(RBP, slot_off(s.index()))),
            (1, Some(p), _) => a.sub(RAX, x86_gp(p.hw_enc())),
            (1, _, Some(s)) => a.sub(RAX, qword_ptr(RBP, slot_off(s.index()))),
            (2, Some(p), _) => a.imul(RAX, x86_gp(p.hw_enc())),
            (2, _, Some(s)) => a.imul(RAX, qword_ptr(RBP, slot_off(s.index()))),
            _ => {}
        }
        a.jo(deopt_lbl);
        store(a, dst, RAX);
    };

    for item in out.block_insts_and_edits(func, Block::new(0)) {
        match item {
            InstOrEdit::Edit(&Edit::Move { from, to }) => match (from.as_reg(), to.as_reg()) {
                (Some(f), Some(t)) if f != t => asm.mov(x86_gp(t.hw_enc()), x86_gp(f.hw_enc())),
                (Some(_), Some(_)) => {}
                _ => { load(&mut asm, from, RAX); store(&mut asm, to, RAX); }
            },
            InstOrEdit::Inst(inst) => {
                let a = out.inst_allocs(inst);
                match func.ops[inst.index()] {
                    PrimOp::Param { index } => { asm.mov(RAX, qword_ptr(RDI, i32::from(index) * 8)); store(&mut asm, a[0], RAX); }
                    PrimOp::ConstI64 { value } => { asm.mov(RAX, value); store(&mut asm, a[0], RAX); }
                    PrimOp::AddI64Ovf { .. } => alu(&mut asm, 0, a[1], a[2], a[0]),
                    PrimOp::SubI64Ovf { .. } => alu(&mut asm, 1, a[1], a[2], a[0]),
                    PrimOp::MulI64Ovf { .. } => alu(&mut asm, 2, a[1], a[2], a[0]),
                    PrimOp::CmpI64 { pred, .. } => {
                        load(&mut asm, a[1], RAX);
                        if let Some(p) = a[2].as_reg() { asm.cmp(RAX, x86_gp(p.hw_enc())); }
                        else if let Some(s) = a[2].as_stack() { asm.cmp(RAX, qword_ptr(RBP, slot_off(s.index()))); }
                        let (hit, done) = (asm.get_label(), asm.get_label());
                        match pred {
                            CmpPred::Eq => asm.jz(hit), CmpPred::Ne => asm.jnz(hit),
                            CmpPred::Lt => asm.jl(hit), CmpPred::Le => asm.jle(hit),
                            CmpPred::Gt => asm.jnle(hit), CmpPred::Ge => asm.jnl(hit),
                        }
                        asm.mov(EAX, 0i32); asm.jmp(done);
                        asm.bind_label(hit); asm.mov(EAX, 1i32);
                        asm.bind_label(done);
                        store(&mut asm, a[0], RAX);
                    }
                    PrimOp::Return { .. } => {
                        load(&mut asm, a[0], RAX);
                        asm.mov(byte_ptr(RSI, 0), 0i32);
                        asm.jmp(epi_lbl);
                    }
                }
            }
        }
    }
    asm.bind_label(deopt_lbl);
    asm.mov(byte_ptr(RSI, 0), 1i32);
    asm.xor_(EAX, EAX);
    asm.bind_label(epi_lbl);
    if frame_sub > 0 { asm.add(RSP, frame_sub as i32); }
    for &hw in saved.iter().rev() { asm.pop(x86_gp(usize::from(hw))); }
    asm.pop(RBP);
    asm.ret();
    if let Some(err) = asm.error() { return Err(CodegenError(format!("x86_64 asm: {err:?}"))); }
    let fin = buf.finish().map_err(|e| CodegenError(format!("x86_64 finalize: {e:?}")))?;
    Ok((fin.data().to_vec(), PrologueCfi {
        frame_size: (8 + cs_bytes + frame_sub) as u32,
        cfa_reg: Some(6),
        saved_regs,
        prolog_end_offset,
    }))
}

/// Safe conditional branch helper using `InstId::B.with_cc` (never `asmkit::aarch64`'s broken alias).
fn emit_a64_bcond(asm: &mut a64::Assembler<'_>, cond: CondCode, target: Label) {
    asm.emit_n(a64::InstId::B.with_cc(cond), &[target.as_operand()]);
}

fn emit_aarch64(func: &RaFunc, out: &Output) -> Result<(Vec<u8>, PrologueCfi), CodegenError> {
    use a64::*;
    let saved = used_callee_saves(out, &[19, 20, 21, 22]);
    let spill_bytes = (out.num_spillslots * 8 + 15) & !15;
    let frame_sub = spill_bytes + ((saved.len() * 8 + 15) & !15);
    let slot_off = |s: usize| (s * 8) as i32;
    let mut buf = CodeBuffer::new(Environment::new(Arch::AArch64));
    let mut asm = Assembler::new(&mut buf);
    let (deopt_lbl, epi_lbl) = (asm.get_label(), asm.get_label());

    asm.stp(x29, x30, ptr_pre(sp, -16));
    asm.mov(x29, sp);
    let mut saved_regs = vec![
        SavedReg { dwarf_reg: 29, cfa_offset: -16 },
        SavedReg { dwarf_reg: 30, cfa_offset: -8 },
    ];
    if frame_sub > 0 { asm.sub(sp, sp, imm(frame_sub as i64)); }
    for (i, &hw) in saved.iter().enumerate() {
        let off = (spill_bytes + i * 8) as i32;
        asm.str(x(u32::from(hw)), ptr(sp, off));
        saved_regs.push(SavedReg { dwarf_reg: u16::from(hw), cfa_offset: -16 - (frame_sub as i32) + off });
    }
    let prolog_end_offset = asm.data().len() as u32;

    let load = |a: &mut Assembler<'_>, alloc: Allocation, tmp: Gp| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) => a.mov(tmp, x(p.hw_enc() as u32)),
        (_, Some(s)) => a.ldr(tmp, ptr(sp, slot_off(s.index()))),
        _ => {}
    };
    let store = |a: &mut Assembler<'_>, alloc: Allocation, src: Gp| match (alloc.as_reg(), alloc.as_stack()) {
        (Some(p), _) if x(p.hw_enc() as u32) != src => a.mov(x(p.hw_enc() as u32), src),
        (_, Some(s)) => a.str(src, ptr(sp, slot_off(s.index()))),
        _ => {}
    };

    for item in out.block_insts_and_edits(func, Block::new(0)) {
        match item {
            InstOrEdit::Edit(&Edit::Move { from, to }) => match (from.as_reg(), to.as_reg()) {
                (Some(s), Some(d)) if s != d => asm.mov(x(d.hw_enc() as u32), x(s.hw_enc() as u32)),
                (Some(_), Some(_)) => {}
                _ => { load(&mut asm, from, x16); store(&mut asm, to, x16); }
            },
            InstOrEdit::Inst(inst) => {
                let a = out.inst_allocs(inst);
                match func.ops[inst.index()] {
                    PrimOp::Param { index } => { asm.ldr(x16, ptr(x0, i32::from(index) * 8)); store(&mut asm, a[0], x16); }
                    PrimOp::ConstI64 { value } => { asm.mov(x16, imm(value)); store(&mut asm, a[0], x16); }
                    PrimOp::AddI64Ovf { .. } | PrimOp::SubI64Ovf { .. } => {
                        load(&mut asm, a[1], x16);
                        load(&mut asm, a[2], x17);
                        if matches!(func.ops[inst.index()], PrimOp::AddI64Ovf { .. }) { asm.adds(x16, x16, x17); }
                        else { asm.subs(x16, x16, x17); }
                        emit_a64_bcond(&mut asm, CondCode::VS, deopt_lbl);
                        store(&mut asm, a[0], x16);
                    }
                    PrimOp::MulI64Ovf { .. } => {
                        load(&mut asm, a[1], x16);
                        load(&mut asm, a[2], x17);
                        asm.mul(x15, x16, x17);
                        asm.smulh(x17, x16, x17);
                        asm.asr(x16, x15, imm(63));
                        asm.cmp(x17, x16);
                        emit_a64_bcond(&mut asm, CondCode::NE, deopt_lbl);
                        store(&mut asm, a[0], x15);
                    }
                    PrimOp::CmpI64 { pred, .. } => {
                        let cond = match pred {
                            CmpPred::Eq => CondCode::EQ, CmpPred::Ne => CondCode::NE,
                            CmpPred::Lt => CondCode::LT, CmpPred::Le => CondCode::LE,
                            CmpPred::Gt => CondCode::GT, CmpPred::Ge => CondCode::GE,
                        };
                        load(&mut asm, a[1], x16);
                        load(&mut asm, a[2], x17);
                        asm.cmp(x16, x17);
                        let (hit, done) = (asm.get_label(), asm.get_label());
                        emit_a64_bcond(&mut asm, cond, hit);
                        asm.mov(x16, imm(0)); asm.b(done);
                        asm.bind_label(hit); asm.mov(x16, imm(1));
                        asm.bind_label(done);
                        store(&mut asm, a[0], x16);
                    }
                    PrimOp::Return { .. } => {
                        load(&mut asm, a[0], x0);
                        asm.mov(x16, imm(0));
                        asm.strb(x16.w(), ptr(x1, 0));
                        asm.b(epi_lbl);
                    }
                }
            }
        }
    }
    asm.bind_label(deopt_lbl);
    asm.mov(x16, imm(1)); asm.strb(x16.w(), ptr(x1, 0)); asm.mov(x0, imm(0));
    asm.bind_label(epi_lbl);
    for (i, &hw) in saved.iter().enumerate().rev() { asm.ldr(x(u32::from(hw)), ptr(sp, (spill_bytes + i * 8) as i32)); }
    if frame_sub > 0 { asm.add(sp, sp, imm(frame_sub as i64)); }
    asm.ldp(x29, x30, ptr_post(sp, 16));
    asm.ret(x30);
    if let Some(err) = asm.error() { return Err(CodegenError(format!("aarch64 asm: {err:?}"))); }
    let fin = buf.finish().map_err(|e| CodegenError(format!("aarch64 finalize: {e:?}")))?;
    Ok((fin.data().to_vec(), PrologueCfi {
        frame_size: (16 + frame_sub) as u32,
        cfa_reg: Some(29),
        saved_regs,
        prolog_end_offset,
    }))
}
