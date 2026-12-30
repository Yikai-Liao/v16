// SPDX-License-Identifier: MIT
//! Target-neutral DWARF prologue CFI metadata shared between `v16-codegen` and `v16-codepool`.

/// One callee-saved register spilled in a function prologue relative to the CFA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavedReg {
    /// DWARF register number (e.g. `rbp = 6`, `rbx = 3` on x86_64; `x29 = 29`, `x30 = 30` on AArch64).
    pub dwarf_reg: u16,
    /// Signed byte offset from CFA (e.g. `-16` for pushed `rbp` on x86_64).
    pub cfa_offset: i32,
}

/// FDE-level prologue CFI metadata describing stack state once the prologue completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrologueCfi {
    /// Bytes subtracted from SP across the prologue (pushes plus `sub sp, N`).
    pub frame_size: u32,
    /// Optional frame-pointer DWARF register established by the prologue (e.g. `Some(6)` for `rbp`).
    pub cfa_reg: Option<u16>,
    /// Callee-saved registers stored by the prologue and their CFA-relative offsets.
    pub saved_regs: Vec<SavedReg>,
    /// Byte offset from function start where prologue setup finishes.
    pub prolog_end_offset: u32,
}
