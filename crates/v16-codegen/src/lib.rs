// SPDX-License-Identifier: MIT
//! Dual-ISA (`x86_64` / `aarch64`) multi-block CFG compiler using `regalloc2` + `asmkit` + decode seal.

#![forbid(unsafe_code)]

mod a64;
mod x86;

use std::fmt;

use exarmo_aarch64::disassemble as a64_disassemble;
use iced_x86::{Code, Decoder, DecoderOptions, Formatter, IntelFormatter, Mnemonic};
use regalloc2::{
    Allocation, Block, Edit, Function, Inst, InstRange, MachineEnv, Operand, Output, PReg,
    PRegSet, RegClass, RegallocOptions, VReg,
};
use v16_codepool::PrologueCfi;
use v16_ir::{
    BlockId, EntityRef, Libm1, PrimGraph, PrimOp, Terminator, ValType, ValueId,
    py_floordiv_f64, py_mod_f64, verify_graph,
};

pub const STATUS_OK: i32 = 0;
pub const STATUS_DEOPT: i32 = 1;
pub const STATUS_SAFEPOINT: i32 = 2;

/// Runtime helper function table passed through [`JitRuntime`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibmTable {
    pub sqrt: extern "C" fn(f64) -> f64,
    pub sin: extern "C" fn(f64) -> f64,
    pub cos: extern "C" fn(f64) -> f64,
    pub fabs: extern "C" fn(f64) -> f64,
    pub floor: extern "C" fn(f64) -> f64,
    pub ceil: extern "C" fn(f64) -> f64,
    pub hypot: extern "C" fn(f64, f64) -> f64,
    pub floor_div_f64: extern "C" fn(f64, f64) -> f64,
    pub mod_f64: extern "C" fn(f64, f64) -> f64,
}

extern "C" fn rt_sqrt(x: f64) -> f64 { x.sqrt() }
extern "C" fn rt_sin(x: f64) -> f64 { x.sin() }
extern "C" fn rt_cos(x: f64) -> f64 { x.cos() }
extern "C" fn rt_fabs(x: f64) -> f64 { x.abs() }
extern "C" fn rt_floor(x: f64) -> f64 { x.floor() }
extern "C" fn rt_ceil(x: f64) -> f64 { x.ceil() }
extern "C" fn rt_hypot(x: f64, y: f64) -> f64 { x.hypot(y) }
extern "C" fn rt_floor_div_f64(x: f64, y: f64) -> f64 { py_floordiv_f64(x, y) }
extern "C" fn rt_mod_f64(x: f64, y: f64) -> f64 { py_mod_f64(x, y) }

impl Default for LibmTable {
    fn default() -> Self {
        Self {
            sqrt: rt_sqrt, sin: rt_sin, cos: rt_cos, fabs: rt_fabs, floor: rt_floor,
            ceil: rt_ceil, hypot: rt_hypot, floor_div_f64: rt_floor_div_f64, mod_f64: rt_mod_f64,
        }
    }
}

/// Per-invocation runtime context for JIT code:
/// `extern "C" fn(args: *const u64, rt: *const JitRuntime, out_bits: *mut u64) -> i32`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JitRuntime {
    pub eval_breaker_ptr: *const usize,
    pub clean_eval_breaker: usize,
    pub libm_table: *const LibmTable,
}

pub(crate) fn libm1_offset(func: Libm1) -> i32 {
    match func {
        Libm1::Sqrt => 0, Libm1::Sin => 8, Libm1::Cos => 16,
        Libm1::Fabs => 24, Libm1::Floor => 32, Libm1::Ceil => 40,
    }
}
pub(crate) const LIBM_HYPOT_OFF: i32 = 48;
pub(crate) const LIBM_FLOORDIV_OFF: i32 = 56;
pub(crate) const LIBM_MOD_OFF: i32 = 64;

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

pub(crate) enum RaInst {
    Op(PrimOp),
    Jump(usize),
    BranchIf { then_bb: usize, else_bb: usize },
    Return,
    ReturnPair,
    Deopt,
}

struct RaBlock {
    range: InstRange,
    succs: Vec<Block>,
    preds: Vec<Block>,
    params: Vec<VReg>,
    edge_args: Vec<Vec<VReg>>,
}

pub(crate) struct RaFunc {
    pub(crate) insts: Vec<RaInst>,
    operands: Vec<Vec<Operand>>,
    clobbers: Vec<PRegSet>,
    blocks: Vec<RaBlock>,
    entry: Block,
    num_vregs: usize,
}

fn reg_class(ty: ValType) -> RegClass {
    match ty { ValType::F64 => RegClass::Float, ValType::I64 | ValType::Bool => RegClass::Int }
}

fn preg_set(class: RegClass, regs: &[u8]) -> PRegSet {
    let mut set = PRegSet::empty();
    for &r in regs { set.add(PReg::new(usize::from(r), class)); }
    set
}

fn call_clobbers(arch: TargetArch) -> PRegSet {
    let mut set = PRegSet::empty();
    match arch {
        TargetArch::X86_64 => {
            for &r in &[6u8, 7, 8, 9, 10] { set.add(PReg::new(usize::from(r), RegClass::Int)); }
            for r in 1u8..=13 { set.add(PReg::new(usize::from(r), RegClass::Float)); }
        }
        TargetArch::AArch64 => {
            for r in 9u8..=15 { set.add(PReg::new(usize::from(r), RegClass::Int)); }
            for r in (1u8..=7).chain(16..=28).chain([30u8]) { set.add(PReg::new(usize::from(r), RegClass::Float)); }
        }
    }
    set
}

impl RaFunc {
    fn from_graph(graph: &PrimGraph, arch: TargetArch) -> Self {
        let nb = graph.blocks.len();
        let vr = |v: ValueId| VReg::new(v.index(), reg_class(graph.value_types[v]));
        let fp0 = PReg::new(0, RegClass::Float);
        let fp1 = PReg::new(1, RegClass::Float);
        let clob = call_clobbers(arch);

        let mut raw_preds = vec![0usize; nb];
        for blk in graph.blocks.values() {
            match &blk.term {
                Terminator::Jump { target, .. } => raw_preds[target.index()] += 1,
                Terminator::BranchIf { then_bb, else_bb, .. } => {
                    raw_preds[then_bb.index()] += 1;
                    raw_preds[else_bb.index()] += 1;
                }
                Terminator::Return(_) | Terminator::ReturnPair(..) | Terminator::Deopt { .. } => {}
            }
        }
        let mut insts = Vec::new();
        let mut operands = Vec::new();
        let mut clobbers = Vec::new();
        let mut blocks: Vec<RaBlock> = (0..nb)
            .map(|i| RaBlock {
                range: InstRange::new(Inst::new(0), Inst::new(0)),
                succs: Vec::new(), preds: Vec::new(),
                params: graph.blocks[BlockId::new(i)].params.iter().map(|&(v, _)| vr(v)).collect(),
                edge_args: Vec::new(),
            })
            .collect();
        let mut trampolines: Vec<(usize, usize, Vec<VReg>)> = Vec::new(); // (src_bb, target_bb, args)

        let push_op = |op: PrimOp, res: Option<(ValueId, ValType)>, insts: &mut Vec<RaInst>, operands: &mut Vec<Vec<Operand>>, clobbers: &mut Vec<PRegSet>| {
            let mut ops = Vec::new();
            let mut c = PRegSet::empty();
            match op {
                PrimOp::LibmUnary { val, .. } => {
                    let (dst, _) = res.expect("call result");
                    ops.push(Operand::reg_fixed_def(vr(dst), fp0));
                    ops.push(Operand::reg_fixed_use(vr(val), fp0));
                    c = clob;
                }
                PrimOp::LibmBinary { lhs, rhs, .. } | PrimOp::FloorDivF64 { lhs, rhs } | PrimOp::ModF64 { lhs, rhs } => {
                    let (dst, _) = res.expect("call result");
                    ops.push(Operand::reg_fixed_def(vr(dst), fp0));
                    ops.push(Operand::reg_fixed_use(vr(lhs), fp0));
                    ops.push(Operand::reg_fixed_use(vr(rhs), fp1));
                    c = clob;
                }
                PrimOp::Param { .. } | PrimOp::ConstI64 { .. } | PrimOp::ConstF64 { .. } | PrimOp::SafepointPoll {} => {
                    if let Some((dst, _)) = res { ops.push(Operand::reg_def(vr(dst))); }
                }
                PrimOp::NegI64Ovf { val } | PrimOp::AbsI64Ovf { val } | PrimOp::BitNotI64 { val }
                | PrimOp::NegF64 { val } | PrimOp::AbsF64 { val } | PrimOp::IntToF64 { val } | PrimOp::F64ToInt { val } => {
                    let (dst, _) = res.expect("unary result");
                    ops.push(Operand::reg_def(vr(dst)));
                    ops.push(Operand::reg_use(vr(val)));
                }
                PrimOp::AddI64Ovf { lhs, rhs } | PrimOp::SubI64Ovf { lhs, rhs } | PrimOp::MulI64Ovf { lhs, rhs }
                | PrimOp::BitAndI64 { lhs, rhs } | PrimOp::BitOrI64 { lhs, rhs } | PrimOp::BitXorI64 { lhs, rhs }
                | PrimOp::ShlI64Ovf { lhs, rhs } | PrimOp::ShrI64 { lhs, rhs }
                | PrimOp::FloorDivI64 { lhs, rhs } | PrimOp::ModI64 { lhs, rhs } | PrimOp::CmpI64 { lhs, rhs, .. }
                | PrimOp::AddF64 { lhs, rhs } | PrimOp::SubF64 { lhs, rhs } | PrimOp::MulF64 { lhs, rhs }
                | PrimOp::DivF64 { lhs, rhs } | PrimOp::CmpF64 { lhs, rhs, .. } => {
                    let (dst, _) = res.expect("binary result");
                    ops.push(Operand::reg_def(vr(dst)));
                    ops.push(Operand::reg_use(vr(lhs)));
                    ops.push(Operand::reg_use(vr(rhs)));
                }
            }
            insts.push(RaInst::Op(op));
            operands.push(ops);
            clobbers.push(c);
        };

        for (bid, blk) in graph.blocks.iter() {
            let bi = bid.index();
            let start = insts.len();
            for &iid in &blk.insts {
                let inst = &graph.insts[iid];
                push_op(inst.op, inst.result, &mut insts, &mut operands, &mut clobbers);
            }
            match &blk.term {
                Terminator::Jump { target, args } => {
                    blocks[bi].succs.push(Block::new(target.index()));
                    blocks[bi].edge_args.push(args.iter().copied().map(vr).collect());
                    insts.push(RaInst::Jump(target.index()));
                    operands.push(Vec::new());
                    clobbers.push(PRegSet::empty());
                }
                Terminator::BranchIf { cond, then_bb, then_args, else_bb, else_args } => {
                    let dup = then_bb == else_bb;
                    let mut map_edge = |tgt: BlockId, args: &[ValueId]| {
                        let vargs: Vec<VReg> = args.iter().copied().map(vr).collect();
                        if raw_preds[tgt.index()] > 1 || dup {
                            let tid = nb + trampolines.len();
                            trampolines.push((bi, tgt.index(), vargs));
                            (tid, Vec::new())
                        } else {
                            (tgt.index(), vargs)
                        }
                    };
                    let (t_id, t_args) = map_edge(*then_bb, then_args);
                    let (e_id, e_args) = map_edge(*else_bb, else_args);
                    blocks[bi].succs.extend([Block::new(t_id), Block::new(e_id)]);
                    blocks[bi].edge_args.extend([t_args, e_args]);
                    insts.push(RaInst::BranchIf { then_bb: t_id, else_bb: e_id });
                    operands.push(vec![Operand::reg_use(vr(*cond))]);
                    clobbers.push(PRegSet::empty());
                }
                Terminator::Return(v) => {
                    insts.push(RaInst::Return);
                    operands.push(vec![Operand::reg_use(vr(*v))]);
                    clobbers.push(PRegSet::empty());
                }
                Terminator::ReturnPair(a, b) => {
                    insts.push(RaInst::ReturnPair);
                    operands.push(vec![Operand::reg_use(vr(*a)), Operand::reg_use(vr(*b))]);
                    clobbers.push(PRegSet::empty());
                }
                Terminator::Deopt { .. } => {
                    insts.push(RaInst::Deopt);
                    operands.push(Vec::new());
                    clobbers.push(PRegSet::empty());
                }
            }
            blocks[bi].range = InstRange::new(Inst::new(start), Inst::new(insts.len()));
        }
        for (_, target, args) in trampolines {
            let start = insts.len();
            insts.push(RaInst::Jump(target));
            operands.push(Vec::new());
            clobbers.push(PRegSet::empty());
            blocks.push(RaBlock {
                range: InstRange::new(Inst::new(start), Inst::new(insts.len())),
                succs: vec![Block::new(target)],
                preds: Vec::new(),
                params: Vec::new(),
                edge_args: vec![args],
            });
        }
        for b in 0..blocks.len() {
            let succs = blocks[b].succs.clone();
            for s in succs { blocks[s.index()].preds.push(Block::new(b)); }
        }
        Self { insts, operands, clobbers, blocks, entry: Block::new(graph.entry.index()), num_vregs: graph.value_types.len() }
    }
}

impl Function for RaFunc {
    fn num_insts(&self) -> usize { self.insts.len() }
    fn num_blocks(&self) -> usize { self.blocks.len() }
    fn entry_block(&self) -> Block { self.entry }
    fn block_insns(&self, b: Block) -> InstRange { self.blocks[b.index()].range }
    fn block_succs(&self, b: Block) -> &[Block] { &self.blocks[b.index()].succs }
    fn block_preds(&self, b: Block) -> &[Block] { &self.blocks[b.index()].preds }
    fn block_params(&self, b: Block) -> &[VReg] { &self.blocks[b.index()].params }
    fn is_ret(&self, i: Inst) -> bool { matches!(self.insts[i.index()], RaInst::Return | RaInst::ReturnPair | RaInst::Deopt) }
    fn is_branch(&self, i: Inst) -> bool { matches!(self.insts[i.index()], RaInst::Jump(_) | RaInst::BranchIf { .. }) }
    fn branch_blockparams(&self, b: Block, _: Inst, succ_idx: usize) -> &[VReg] { &self.blocks[b.index()].edge_args[succ_idx] }
    fn inst_operands(&self, i: Inst) -> &[Operand] { &self.operands[i.index()] }
    fn inst_clobbers(&self, i: Inst) -> PRegSet { self.clobbers[i.index()] }
    fn num_vregs(&self) -> usize { self.num_vregs }
    fn spillslot_size(&self, _: RegClass) -> usize { 1 }
}

/// Disjoint register layout: `scratch_by_class` is NEVER in `preferred`/`non_preferred`,
/// AND emitter scratch regs (`RAX, RCX, RDX, R11, XMM14, XMM15` / `x0..x3, x16, x17, d29, d31`)
/// are NEVER in `preferred`, `non_preferred`, OR `scratch_by_class`!
/// On `aarch64`, callee-saved `v8..v15` are strictly excluded.
fn machine_env(arch: TargetArch) -> MachineEnv {
    match arch {
        TargetArch::X86_64 => MachineEnv {
            preferred_regs_by_class: [preg_set(RegClass::Int, &[6, 7, 8, 9]), preg_set(RegClass::Float, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]), PRegSet::empty()],
            non_preferred_regs_by_class: [preg_set(RegClass::Int, &[3, 12, 13, 14, 15]), PRegSet::empty(), PRegSet::empty()],
            scratch_by_class: [Some(PReg::new(10, RegClass::Int)), Some(PReg::new(13, RegClass::Float)), None],
            fixed_stack_slots: Vec::new(),
        },
        TargetArch::AArch64 => MachineEnv {
            preferred_regs_by_class: [
                preg_set(RegClass::Int, &[9, 10, 11, 12, 13, 14]),
                preg_set(RegClass::Float, &[0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]),
                PRegSet::empty(),
            ],
            non_preferred_regs_by_class: [preg_set(RegClass::Int, &[19, 20, 21, 22]), PRegSet::empty(), PRegSet::empty()],
            scratch_by_class: [Some(PReg::new(15, RegClass::Int)), Some(PReg::new(30, RegClass::Float)), None],
            fixed_stack_slots: Vec::new(),
        },
    }
}

pub(crate) fn used_callee_saves(out: &Output, ids: &[u8]) -> Vec<u8> {
    let mut used = Vec::new();
    let mut mark = |a: Allocation| {
        if let Some(p) = a.as_reg() && p.class() == RegClass::Int {
            let hw = p.hw_enc() as u8;
            if ids.contains(&hw) && !used.contains(&hw) { used.push(hw); }
        }
    };
    for &a in &out.allocs { mark(a); }
    for (_, Edit::Move { from, to }) in &out.edits { mark(*from); mark(*to); }
    used.sort_unstable();
    used
}

/// Compile and decode-verify a multi-block [`PrimGraph`] for `arch`.
pub fn compile_graph(graph: &PrimGraph, arch: TargetArch) -> Result<CompiledArtifact, CodegenError> {
    verify_graph(graph).map_err(|e| CodegenError(format!("verify_graph failed: {e:?}")))?;
    let (func, env) = (RaFunc::from_graph(graph, arch), machine_env(arch));
    let out = regalloc2::run(&func, &env, &RegallocOptions::default())
        .map_err(|e| CodegenError(format!("regalloc2 failed: {e:?}")))?;
    #[cfg(any(debug_assertions, test))]
    {
        let mut checker = regalloc2::checker::Checker::new(&func, &env);
        checker.prepare(&out);
        checker.run().map_err(|e| CodegenError(format!("regalloc2 checker failed: {e:?}")))?;
    }
    let (bytes, cfi) = match arch {
        TargetArch::X86_64 => x86::emit(&func, &out)?,
        TargetArch::AArch64 => a64::emit(&func, &out)?,
    };
    CompiledArtifact::seal(arch, bytes, Some(cfi))
}
