// SPDX-License-Identifier: MIT
//! `.eh_frame` DWARF v1 CIE/FDE synthesis and registration for JIT code units.

use std::ffi::c_void;

use gimli::NativeEndian;
use gimli::write::{
    Address, CallFrameInstruction, CommonInformationEntry, EhFrame, EndianVec,
    FrameDescriptionEntry, FrameTable,
};

use crate::PoolError;
use crate::os_wx::current_pid;

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
unsafe extern "C" {
    fn __register_frame(fde_or_section: *const c_void);
    fn __deregister_frame(fde_or_section: *const c_void);
}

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

#[cfg(target_arch = "x86_64")]
const fn arch_cie_params() -> (u8, i8, gimli::Register, Option<gimli::Register>, u64) {
    // x86_64 SysV ABI: code align 1, data align -8, return RIP (16), stack RSP (7), entry CFA +8.
    (1, -8, gimli::Register(16), Some(gimli::Register(7)), 8)
}

#[cfg(target_arch = "aarch64")]
const fn arch_cie_params() -> (u8, i8, gimli::Register, Option<gimli::Register>, u64) {
    // AArch64 AAPCS64: code align 4, data align -8, return LR (30), stack SP (31), entry CFA +0.
    (4, -8, gimli::Register(30), Some(gimli::Register(31)), 0)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const fn arch_cie_params() -> (u8, i8, gimli::Register, Option<gimli::Register>, u64) {
    (1, -8, gimli::Register(0), None, 0)
}

/// Build a DWARF v1 `.eh_frame` buffer containing one CIE + one FDE for `[rx_addr, rx_addr + code_len)`.
///
/// Emits optional FDE-level [`PrologueCfi`] instructions (`CfaOffset`, `Offset`, `CfaRegister`)
/// and appends the trailing zero-length terminator required by ELF `libgcc_s::__register_frame`.
pub fn build_eh_frame_bytes(
    rx_addr: u64,
    code_len: usize,
    prologue_cfi: Option<&PrologueCfi>,
) -> Result<Vec<u8>, PoolError> {
    if code_len == 0 {
        return Err(PoolError::new("cannot build .eh_frame for empty code unit"));
    }
    let fde_len =
        u32::try_from(code_len).map_err(|_| PoolError::new("code unit exceeds u32 FDE length"))?;
    let (code_align, data_align, ret_reg, sp_reg, entry_cfa_off) = arch_cie_params();

    let mut table = FrameTable::default();
    let mut cie = CommonInformationEntry::new(
        gimli::Encoding {
            address_size: core::mem::size_of::<usize>() as u8,
            format: gimli::Format::Dwarf32,
            version: 1,
        },
        code_align,
        data_align,
        ret_reg,
    );
    if let Some(sp) = sp_reg {
        #[cfg(target_arch = "x86_64")]
        {
            cie.add_instruction(CallFrameInstruction::Cfa(sp, entry_cfa_off as i32));
            cie.add_instruction(CallFrameInstruction::Offset(ret_reg, -8));
        }
        #[cfg(target_arch = "aarch64")]
        {
            cie.add_instruction(CallFrameInstruction::Cfa(sp, entry_cfa_off as i32));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = sp;
    }

    let cie_id = table.add_cie(cie);
    let mut fde = FrameDescriptionEntry::new(Address::Constant(rx_addr), fde_len);
    if let Some(prolog) = prologue_cfi {
        if prolog.prolog_end_offset > fde_len {
            return Err(PoolError::new(format!(
                "prolog_end_offset {} exceeds code len {fde_len}",
                prolog.prolog_end_offset
            )));
        }
        let cfa_off = if let Some(fp) = prolog.cfa_reg {
            prolog
                .saved_regs
                .iter()
                .find(|s| s.dwarf_reg == fp && s.cfa_offset < 0)
                .map(|s| u64::from(s.cfa_offset.unsigned_abs()))
                .unwrap_or_else(|| entry_cfa_off.saturating_add(u64::from(prolog.frame_size)))
        } else {
            entry_cfa_off.saturating_add(u64::from(prolog.frame_size))
        };
        let cfa_off_i32 = i32::try_from(cfa_off)
            .map_err(|_| PoolError::new("prologue CFA offset exceeds i32"))?;
        let off = prolog.prolog_end_offset;
        fde.add_instruction(off, CallFrameInstruction::CfaOffset(cfa_off_i32));
        for saved in &prolog.saved_regs {
            fde.add_instruction(
                off,
                CallFrameInstruction::Offset(gimli::Register(saved.dwarf_reg), saved.cfa_offset),
            );
        }
        if let Some(fp) = prolog.cfa_reg {
            fde.add_instruction(off, CallFrameInstruction::CfaRegister(gimli::Register(fp)));
        }
    }
    table.add_fde(cie_id, fde);

    let mut out = EhFrame(EndianVec::new(NativeEndian));
    table
        .write_eh_frame(&mut out)
        .map_err(|e| PoolError::new(format!("gimli write_eh_frame failed: {e}")))?;
    let mut bytes = out.0.into_vec();
    bytes.extend_from_slice(&0u32.to_ne_bytes());
    Ok(bytes)
}

/// Pinned `.eh_frame` registration deregistered automatically on drop (if `owner_pid` matches).
pub(crate) struct RegisteredEhFrame {
    bytes: Box<[u8]>,
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    owner_pid: libc::pid_t,
}

impl RegisteredEhFrame {
    pub(crate) fn register(
        rx_addr: u64,
        code_len: usize,
        prologue_cfi: Option<&PrologueCfi>,
    ) -> Result<Self, PoolError> {
        let bytes = build_eh_frame_bytes(rx_addr, code_len, prologue_cfi)?.into_boxed_slice();
        let rec = Self {
            bytes,
            #[cfg(any(target_os = "linux", target_vendor = "apple"))]
            owner_pid: current_pid(),
        };
        #[cfg(any(target_os = "linux", target_vendor = "apple"))]
        {
            let handle = rec.handle_ptr()?;
            // SAFETY: `handle` points into `rec.bytes` (a valid DWARF v1 `.eh_frame` buffer
            // terminated with a zero length) pinned on the heap until `Drop` calls
            // `__deregister_frame(handle)` with the exact same address.
            unsafe {
                __register_frame(handle);
            }
        }
        Ok(rec)
    }

    #[cfg(target_os = "linux")]
    fn handle_ptr(&self) -> Result<*const c_void, PoolError> {
        Ok(self.bytes.as_ptr().cast::<c_void>())
    }

    #[cfg(target_vendor = "apple")]
    fn handle_ptr(&self) -> Result<*const c_void, PoolError> {
        if self.bytes.len() < 4 {
            return Err(PoolError::new("truncated .eh_frame CIE header"));
        }
        let cie_len =
            u32::from_ne_bytes([self.bytes[0], self.bytes[1], self.bytes[2], self.bytes[3]])
                as usize;
        let fde_off = 4usize
            .checked_add(cie_len)
            .ok_or_else(|| PoolError::new(".eh_frame CIE length overflow"))?;
        if fde_off >= self.bytes.len() {
            return Err(PoolError::new(".eh_frame FDE offset out of bounds"));
        }
        Ok(self.bytes[fde_off..].as_ptr().cast::<c_void>())
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for RegisteredEhFrame {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", target_vendor = "apple"))]
        if current_pid() == self.owner_pid
            && let Ok(handle) = self.handle_ptr()
        {
            // SAFETY: `handle` equals the exact pointer passed to `__register_frame` in this
            // process and `self.bytes` remains alive until after this call returns.
            unsafe {
                __deregister_frame(handle);
            }
        }
    }
}
