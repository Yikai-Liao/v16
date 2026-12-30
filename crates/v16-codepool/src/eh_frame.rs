// SPDX-License-Identifier: MIT
//! `.eh_frame` DWARF v1 CIE/FDE synthesis and registration for JIT code units.

use std::ffi::c_void;

use gimli::NativeEndian;
use gimli::write::{
    Address, CallFrameInstruction, CommonInformationEntry, EhFrame, EndianVec,
    FrameDescriptionEntry, FrameTable,
};

use crate::PoolError;

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
unsafe extern "C" {
    fn __register_frame(fde_or_section: *const c_void);
    fn __deregister_frame(fde_or_section: *const c_void);
}

#[cfg(target_arch = "x86_64")]
const fn arch_cie_params() -> (u8, i8, gimli::Register, Option<gimli::Register>) {
    // x86_64 SysV ABI: code align 1, data align -8, return reg RIP (16), stack reg RSP (7).
    (1, -8, gimli::Register(16), Some(gimli::Register(7)))
}

#[cfg(target_arch = "aarch64")]
const fn arch_cie_params() -> (u8, i8, gimli::Register, Option<gimli::Register>) {
    // AArch64 AAPCS64: code align 4, data align -8, return reg LR (30), stack reg SP (31).
    (4, -8, gimli::Register(30), Some(gimli::Register(31)))
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const fn arch_cie_params() -> (u8, i8, gimli::Register, Option<gimli::Register>) {
    (1, -8, gimli::Register(0), None)
}

/// Build a DWARF v1 `.eh_frame` buffer containing one CIE + one FDE for `[rx_addr, rx_addr + code_len)`.
///
/// Uses `Encoding { version: 1, .. }` as required by `gimli 0.34`'s `.eh_frame` writer and appends
/// the 4-byte zero terminator expected by `libgcc_s::__register_frame` on ELF targets.
pub fn build_eh_frame_bytes(rx_addr: u64, code_len: usize) -> Result<Vec<u8>, PoolError> {
    if code_len == 0 {
        return Err(PoolError::new("cannot build .eh_frame for empty code unit"));
    }
    let fde_len = u32::try_from(code_len)
        .map_err(|_| PoolError::new("code unit exceeds u32 FDE length"))?;
    let (code_align, data_align, ret_reg, sp_reg) = arch_cie_params();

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
            cie.add_instruction(CallFrameInstruction::Cfa(sp, 8));
            cie.add_instruction(CallFrameInstruction::Offset(ret_reg, -8));
        }
        #[cfg(target_arch = "aarch64")]
        {
            cie.add_instruction(CallFrameInstruction::Cfa(sp, 0));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = sp;
    }

    let cie_id = table.add_cie(cie);
    let fde = FrameDescriptionEntry::new(Address::Constant(rx_addr), fde_len);
    table.add_fde(cie_id, fde);

    let mut out = EhFrame(EndianVec::new(NativeEndian));
    table
        .write_eh_frame(&mut out)
        .map_err(|e| PoolError::new(format!("gimli write_eh_frame failed: {e}")))?;
    let mut bytes = out.0.into_vec();
    // Terminate the `.eh_frame` section with a zero-length record for ELF libgcc_s.
    bytes.extend_from_slice(&0u32.to_ne_bytes());
    Ok(bytes)
}

/// Pinned `.eh_frame` registration deregistered automatically on drop.
pub(crate) struct RegisteredEhFrame {
    bytes: Box<[u8]>,
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    owner_pid: libc::pid_t,
}

// SAFETY: `RegisteredEhFrame` owns its immutable heap buffer and only mutates
// global unwind registry state via thread-safe libgcc/libunwind register/deregister hooks.
unsafe impl Send for RegisteredEhFrame {}
// SAFETY: Shared references never mutate the buffer or call unwind registration hooks.
unsafe impl Sync for RegisteredEhFrame {}

impl RegisteredEhFrame {
    pub(crate) fn register(rx_addr: u64, code_len: usize) -> Result<Self, PoolError> {
        let bytes = build_eh_frame_bytes(rx_addr, code_len)?.into_boxed_slice();
        let rec = Self {
            bytes,
            #[cfg(any(target_os = "linux", target_vendor = "apple"))]
            // SAFETY: `libc::getpid` is unconditionally safe and takes no arguments.
            owner_pid: unsafe { libc::getpid() },
        };
        #[cfg(any(target_os = "linux", target_vendor = "apple"))]
        {
            let handle = rec.handle_ptr();
            // SAFETY: `handle` points into `rec.bytes` (a valid DWARF v1 `.eh_frame` record
            // terminated with a zero length) whose backing allocation stays pinned until `Drop`
            // calls `__deregister_frame(handle)` with the exact same pointer.
            unsafe {
                __register_frame(handle);
            }
        }
        Ok(rec)
    }

    #[cfg(target_os = "linux")]
    fn handle_ptr(&self) -> *const c_void {
        self.bytes.as_ptr().cast::<c_void>()
    }

    #[cfg(target_vendor = "apple")]
    fn handle_ptr(&self) -> *const c_void {
        // Apple libunwind expects the address of the single FDE immediately following the CIE.
        let cie_len = u32::from_ne_bytes([
            self.bytes[0],
            self.bytes[1],
            self.bytes[2],
            self.bytes[3],
        ]) as usize;
        // SAFETY: `build_eh_frame_bytes` always emits a CIE followed by one FDE record.
        unsafe { self.bytes.as_ptr().add(4 + cie_len).cast::<c_void>() }
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for RegisteredEhFrame {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", target_vendor = "apple"))]
        {
            // SAFETY: `libc::getpid` is unconditionally safe.
            let current_pid = unsafe { libc::getpid() };
            if current_pid == self.owner_pid {
                let handle = self.handle_ptr();
                // SAFETY: `handle` matches the exact pointer previously passed to
                // `__register_frame` and `self.bytes` has not yet been dropped or moved.
                unsafe {
                    __deregister_frame(handle);
                }
            }
        }
    }
}
