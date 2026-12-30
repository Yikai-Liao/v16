// SPDX-License-Identifier: MIT
//! Target ISA boundary trait and decode-sealed [`CompiledArtifact`].

use std::fmt;

use regalloc2::{MachineEnv, Output, PReg, PRegSet};
use v16_ir::{PrimOp, PrologueCfi, UnaryOp, ValType};

use crate::abi::{F64Bin, classify_f64_bin};
use crate::ra::RaFunc;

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

/// Architecture backend contract isolating register environments, emission, and decode checks.
pub trait TargetIsa {
    const ARCH: TargetArch;
    fn machine_env() -> MachineEnv;
    fn call_clobbers() -> PRegSet;
    /// Fixed floating-point argument/return registers `(fp_arg0, fp_arg1)` for runtime calls.
    fn fp_call_regs() -> (PReg, PReg);
    /// Whether `op` with operand type `op_ty` lowers to a runtime library call.
    fn calls_runtime(op: PrimOp, op_ty: ValType) -> bool {
        match op {
            PrimOp::Unary {
                op: UnaryOp::Math(_),
                ..
            } => op_ty == ValType::F64,
            PrimOp::Binary { op: bop, .. } => {
                op_ty == ValType::F64 && matches!(classify_f64_bin(bop), Some(F64Bin::Libm(..)))
            }
            PrimOp::Param { .. }
            | PrimOp::Constant { .. }
            | PrimOp::Unary { .. }
            | PrimOp::Compare { .. }
            | PrimOp::Cast { .. }
            | PrimOp::SafepointPoll {} => false,
        }
    }
    fn emit_function(
        func: &RaFunc,
        out: &Output,
    ) -> Result<(Vec<u8>, Option<PrologueCfi>), CodegenError>;
    fn decode_verify(code: &[u8]) -> Result<Vec<String>, CodegenError>;
}

/// Immutable machine-code artifact guaranteed decoded with 0 INVALID instructions and 0 NOPs.
#[derive(Debug, Clone)]
pub struct CompiledArtifact {
    arch: TargetArch,
    code: Vec<u8>,
    prologue_cfi: Option<PrologueCfi>,
    disasm: Vec<String>,
}

impl CompiledArtifact {
    pub fn seal<I: TargetIsa>(
        code: Vec<u8>,
        prologue_cfi: Option<PrologueCfi>,
    ) -> Result<Self, CodegenError> {
        if code.is_empty() {
            return Err(CodegenError("empty machine code".into()));
        }
        let disasm = I::decode_verify(&code)?;
        Ok(Self {
            arch: I::ARCH,
            code,
            prologue_cfi,
            disasm,
        })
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
        &self.disasm
    }
}
