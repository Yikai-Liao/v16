// SPDX-License-Identifier: MIT
//! Target ISA boundary trait and decode-sealed [`CompiledArtifact`].

use std::fmt;
use std::sync::OnceLock;

use asmkit::{CodeBuffer, Label};
use regalloc2::{MachineEnv, Output, PReg, PRegSet, RegClass};
use v16_ir::{Math1, PrimOp, PrologueCfi, UnaryOp, ValType};

use crate::abi::{F64Bin, classify_f64_bin};
use crate::ra::RaFunc;

pub(crate) fn int_cond(pred: v16_ir::CmpPred) -> asmkit::CondCode {
    use asmkit::CondCode;
    use v16_ir::CmpPred;
    match pred {
        CmpPred::Eq => CondCode::EQ,
        CmpPred::Ne => CondCode::NE,
        CmpPred::Lt => CondCode::LT,
        CmpPred::Le => CondCode::LE,
        CmpPred::Gt => CondCode::GT,
        CmpPred::Ge => CondCode::GE,
    }
}

macro_rules! emit_blocks {
    ($em:ident, $func:ident, $out:ident, $next_bb:ident $(, $try:tt)?) => {{
        let mut loc_labels = Vec::new();
        for bi in 0..$func.num_blocks() {
            if $em.redir[bi] != bi {
                continue;
            }
            $em.asm.bind_label($em.labels[bi]);
            for item in $out.block_insts_and_edits($func, regalloc2::Block::new(bi)) {
                match item {
                    regalloc2::InstOrEdit::Edit(&regalloc2::Edit::Move { from, to }) => {
                        $em.emit_move(from, to)
                    }
                    regalloc2::InstOrEdit::Inst(inst) => {
                        let ri = $func.insts[inst.index()];
                        if let Some(node) = ri.node() {
                            let start_lbl = $em.asm.get_label();
                            $em.asm.bind_label(start_lbl);
                            $em.emit_inst(ri, $out.inst_allocs(inst), $next_bb[bi]) $( $try )?;
                            let end_lbl = $em.asm.get_label();
                            $em.asm.bind_label(end_lbl);
                            loc_labels.push((start_lbl, end_lbl, node));
                        } else {
                            $em.emit_inst(ri, $out.inst_allocs(inst), $next_bb[bi]) $( $try )?;
                        }
                    }
                }
            }
        }
        loc_labels
    }};
}
pub(crate) use emit_blocks;

/// Supported emission target architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetArch {
    X86_64,
    AArch64,
}

impl TargetArch {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::AArch64 => "arm64",
        }
    }

    pub const fn host_is_aarch64() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            true
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    }

    pub fn host() -> Result<Self, CodegenError> {
        #[cfg(target_arch = "x86_64")]
        {
            Ok(Self::X86_64)
        }
        #[cfg(target_arch = "aarch64")]
        {
            Ok(Self::AArch64)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Err(CodegenError(
                "unsupported target architecture (V16 requires 64-bit x86_64 or aarch64)".into(),
            ))
        }
    }
}

/// Error returned when verification, register allocation, assembly, or decode sealing fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodegenError(pub String);

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CodegenError {}

/// Raw backend emission output: machine bytes, optional prologue CFI, and `(start_off, end_off, node_idx)` spans.
pub type EmitOutput = (Vec<u8>, Option<PrologueCfi>, Vec<(u32, u32, u32)>);

/// Finalize an `asmkit` buffer and resolve bound label pairs to post-relaxation PC spans.
pub(crate) fn finish_emit(
    mut buf: CodeBuffer,
    arch: &str,
    cfi: PrologueCfi,
    labels: &[(Label, Label, u32)],
) -> Result<EmitOutput, CodegenError> {
    if let Some(err) = buf.error() {
        return Err(CodegenError(format!("{arch} asm: {err:?}")));
    }
    let fin = buf
        .finish()
        .map_err(|e| CodegenError(format!("{arch} finalize: {e:?}")))?;
    let mut pc_spans: Vec<(u32, u32, u32)> = Vec::with_capacity(labels.len());
    let code_len = fin.data().len() as u32;
    for &(start_lbl, end_lbl, node) in labels {
        let start = fin.label_offset(start_lbl);
        let end = fin.label_offset(end_lbl);
        if start < end && start < code_len && end <= code_len {
            pc_spans.push((start, end, node));
        }
    }
    Ok((fin.data().to_vec(), Some(cfi), pc_spans))
}

/// Architecture backend contract isolating register environments, emission, and decode checks.
pub trait TargetIsa {
    const ARCH: TargetArch;
    /// Whether this target has native 3-address ALU instructions (`dst` may differ from `lhs`).
    const THREE_ADDR: bool;
    fn machine_env() -> MachineEnv;
    fn call_clobbers() -> PRegSet;
    /// Fixed floating-point argument/return registers `(fp_arg0, fp_arg1)` for runtime calls.
    fn fp_call_regs() -> (PReg, PReg) {
        (PReg::new(0, RegClass::Float), PReg::new(1, RegClass::Float))
    }
    /// Optional fixed-register constraints `(fixed_def, [use0, use1], clobbers)` for non-call ops.
    fn fixed_op_regs(_op: PrimOp, _op_ty: ValType) -> (Option<PReg>, [Option<PReg>; 2], PRegSet) {
        (None, [None, None], PRegSet::empty())
    }
    /// Dedicated callee-saved GPR holding `rt: *const JitRuntime` when a function uses runtime state.
    fn pinned_rt_reg() -> Option<u8> {
        None
    }
    /// Whether signed integer immediate `imm` folds directly into `add`/`sub`/`cmp` encodings.
    fn fits_alu_imm(_imm: i64) -> bool {
        false
    }
    /// Whether `op` with operand type `op_ty` lowers to a runtime library call.
    fn calls_runtime(op: PrimOp, op_ty: ValType) -> bool {
        match op {
            PrimOp::Unary {
                op: UnaryOp::Math(m),
                ..
            } => op_ty == ValType::F64 && !matches!(m, Math1::Sqrt | Math1::Fabs),
            PrimOp::Binary { op: bop, .. } => {
                op_ty == ValType::F64
                    && matches!(
                        classify_f64_bin(bop),
                        Some(F64Bin::Libm(..) | F64Bin::Pow(_))
                    )
            }
            PrimOp::Param { .. }
            | PrimOp::Constant { .. }
            | PrimOp::Unary { .. }
            | PrimOp::Compare { .. }
            | PrimOp::Cast { .. }
            | PrimOp::Guard { .. }
            | PrimOp::SafepointPoll {} => false,
        }
    }
    fn emit_function(func: &RaFunc, out: &Output) -> Result<EmitOutput, CodegenError>;
    fn decode_verify(code: &[u8]) -> Result<(), CodegenError>;
    fn disassemble(code: &[u8]) -> Result<Vec<String>, CodegenError>;
}

/// Immutable machine-code artifact guaranteed decoded with 0 INVALID instructions and 0 NOPs.
#[derive(Debug, Clone)]
pub struct CompiledArtifact {
    arch: TargetArch,
    code: Vec<u8>,
    prologue_cfi: Option<PrologueCfi>,
    disasm: OnceLock<Vec<String>>,
    spilled_vregs: u32,
    pc_locs: Vec<(u32, u32)>,
    pc_spans: Vec<(u32, u32, u32)>,
}

impl CompiledArtifact {
    pub fn seal<I: TargetIsa>(
        code: Vec<u8>,
        prologue_cfi: Option<PrologueCfi>,
    ) -> Result<Self, CodegenError> {
        if code.is_empty() {
            return Err(CodegenError("empty machine code".into()));
        }
        I::decode_verify(&code)?;
        Ok(Self {
            arch: I::ARCH,
            code,
            prologue_cfi,
            disasm: OnceLock::new(),
            spilled_vregs: 0,
            pc_locs: Vec::new(),
            pc_spans: Vec::new(),
        })
    }

    pub(crate) fn with_telemetry(
        mut self,
        spilled_vregs: u32,
        pc_spans: Vec<(u32, u32, u32)>,
    ) -> Self {
        self.spilled_vregs = spilled_vregs;
        self.pc_locs = pc_spans
            .iter()
            .map(|&(start, _, node)| (start, node))
            .collect();
        self.pc_spans = pc_spans;
        self
    }

    pub fn arch(&self) -> TargetArch {
        self.arch
    }

    pub fn code(&self) -> &[u8] {
        &self.code
    }

    pub fn prologue_cfi(&self) -> Option<&PrologueCfi> {
        self.prologue_cfi.as_ref()
    }

    pub fn disasm(&self) -> &[String] {
        self.disasm
            .get_or_init(|| {
                let res = match self.arch {
                    TargetArch::X86_64 => crate::x86::X86_64::disassemble(&self.code),
                    TargetArch::AArch64 => crate::a64::AArch64::disassemble(&self.code),
                };
                res.expect("sealed artifact already passed decode_verify")
            })
            .as_slice()
    }

    pub fn disasm_with_offsets(&self) -> Vec<(u32, String)> {
        let res = match self.arch {
            TargetArch::X86_64 => crate::x86::disassemble_offsets(&self.code),
            TargetArch::AArch64 => crate::a64::disassemble_offsets(&self.code),
        };
        res.expect("sealed artifact already passed decode_verify")
    }

    pub fn frame_bytes(&self) -> u32 {
        self.prologue_cfi.as_ref().map_or(0, |c| c.frame_size)
    }

    pub fn spilled_vregs(&self) -> u32 {
        self.spilled_vregs
    }

    pub fn pc_spans(&self) -> &[(u32, u32, u32)] {
        &self.pc_spans
    }

    pub fn pc_locs(&self) -> &[(u32, u32)] {
        &self.pc_locs
    }
}
