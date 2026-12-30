// SPDX-License-Identifier: MIT
//! Immutable W^X executable code pool with `Arc<CodeUnit>` lifetime safety,
//! OS-page-aligned dual mapping (`os_wx`), prologue-accurate `.eh_frame`, and bounded `SymTable`.

#![deny(
    unsafe_op_in_unsafe_fn,
    dead_code,
    warnings,
    unused_imports,
    unused_variables
)]
#![deny(clippy::undocumented_unsafe_blocks, clippy::wildcard_enum_match_arm)]

#[cfg(not(target_pointer_width = "64"))]
compile_error!("V16 requires a 64-bit target");

mod eh_frame;
mod os_wx;
mod sym_table;

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub use eh_frame::build_eh_frame_bytes;
pub use sym_table::{PcLoc, SymRecord, SymSpec, SymTable};
pub use v16_ir::{PrologueCfi, SavedReg};

use eh_frame::RegisteredEhFrame;
use os_wx::WxMapping;

/// Error returned by [`CodePool`] or [`CodeUnit`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolError(String);

impl PoolError {
    pub(crate) fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PoolError {}

/// Point-in-time allocation and reclamation counters for a [`CodePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodePoolStats {
    pub active_units: u64,
    pub reclaimed_units: u64,
    pub live_syms: usize,
}

#[derive(Default)]
struct PoolCounters {
    active_units: AtomicU64,
    reclaimed_units: AtomicU64,
}

/// W^X executable code pool producing immutable [`Arc<CodeUnit>`] instances.
#[derive(Clone, Default)]
pub struct CodePool {
    syms: Arc<SymTable>,
    counters: Arc<PoolCounters>,
}

impl CodePool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Seal `bytes` into an immutable RX-only OS-page-aligned mapping, register `.eh_frame`,
    /// and optionally attach a live symbol entry cleaned up automatically on final `Arc` drop.
    pub fn allocate(
        &self,
        bytes: &[u8],
        prologue_cfi: Option<PrologueCfi>,
        sym: Option<SymSpec>,
    ) -> Result<Arc<CodeUnit>, PoolError> {
        let wx = WxMapping::seal(bytes)?;
        let start_pc = wx.rx_ptr() as u64;
        let end_pc = start_pc
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| PoolError::new("code unit end PC overflow"))?;
        let eh_frame = RegisteredEhFrame::register(start_pc, bytes.len(), prologue_cfi.as_ref())?;
        let sym_id = sym.and_then(|s| self.syms.register(start_pc, end_pc, s));

        self.counters.active_units.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(CodeUnit {
            // Field order enforces drop order: `eh_frame` deregisters before `wx` unmaps RX.
            eh_frame,
            wx,
            syms: Arc::clone(&self.syms),
            counters: Arc::clone(&self.counters),
            sym_id,
        }))
    }

    pub fn sym_table(&self) -> &Arc<SymTable> {
        &self.syms
    }

    pub fn stats(&self) -> CodePoolStats {
        CodePoolStats {
            active_units: self.counters.active_units.load(Ordering::Acquire),
            reclaimed_units: self.counters.reclaimed_units.load(Ordering::Acquire),
            live_syms: self.syms.live_count(),
        }
    }
}

/// Borrowed execution guard pinning a [`CodeUnit`] alive across an active frame.
pub struct CodeGuard<'a> {
    unit: &'a CodeUnit,
}

impl CodeGuard<'_> {
    pub fn rx_ptr(&self) -> *const u8 {
        self.unit.rx_ptr()
    }

    pub fn len(&self) -> usize {
        self.unit.len()
    }

    pub fn is_empty(&self) -> bool {
        self.unit.is_empty()
    }

    pub fn code_bytes(&self) -> &[u8] {
        self.unit.code_bytes()
    }
}

/// Immutable sealed executable code unit freed only once the final [`Arc`] reference drops.
pub struct CodeUnit {
    eh_frame: RegisteredEhFrame,
    wx: WxMapping,
    syms: Arc<SymTable>,
    counters: Arc<PoolCounters>,
    sym_id: Option<u32>,
}

impl CodeUnit {
    pub fn guard(&self) -> CodeGuard<'_> {
        CodeGuard { unit: self }
    }

    pub fn rx_ptr(&self) -> *const u8 {
        self.wx.rx_ptr()
    }

    pub fn len(&self) -> usize {
        self.wx.code_len()
    }

    pub fn is_empty(&self) -> bool {
        self.wx.code_len() == 0
    }

    pub fn code_bytes(&self) -> &[u8] {
        self.wx.as_slice()
    }

    pub fn eh_frame_bytes(&self) -> &[u8] {
        self.eh_frame.as_bytes()
    }

    pub fn sym_id(&self) -> Option<u32> {
        self.sym_id
    }
}

impl Drop for CodeUnit {
    fn drop(&mut self) {
        if let Some(id) = self.sym_id.take() {
            self.syms.unregister(id);
        }
        self.counters.active_units.fetch_sub(1, Ordering::Release);
        self.counters
            .reclaimed_units
            .fetch_add(1, Ordering::Release);
        // `eh_frame` drops next (__deregister_frame), followed by `wx` (munmap RX).
    }
}

/// Inspect `/proc/self/maps` on Linux and return any executable+writable (`rwx*`) mappings.
pub fn find_rwx_mappings() -> Result<Vec<String>, PoolError> {
    #[cfg(target_os = "linux")]
    {
        let maps = std::fs::read_to_string("/proc/self/maps")
            .map_err(|e| PoolError::new(format!("read /proc/self/maps failed: {e}")))?;
        Ok(maps
            .lines()
            .filter(|line| {
                line.split_whitespace()
                    .nth(1)
                    .is_some_and(|perms| perms.contains('w') && perms.contains('x'))
            })
            .map(str::to_owned)
            .collect())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(Vec::new())
    }
}

/// Inspect `/proc/self/maps` on Linux and return any writable alias sharing `rx_addr`'s backing inode.
pub fn find_writable_aliases_for(rx_addr: usize) -> Result<Vec<String>, PoolError> {
    #[cfg(target_os = "linux")]
    {
        let maps = std::fs::read_to_string("/proc/self/maps")
            .map_err(|e| PoolError::new(format!("read /proc/self/maps failed: {e}")))?;
        let mut target_id: Option<(&str, &str)> = None;
        for line in maps.lines() {
            let mut cols = line.split_whitespace();
            let (Some(range), Some(_perms), Some(_off), Some(dev), Some(inode)) = (
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
                cols.next(),
            ) else {
                continue;
            };
            let Some((s, e)) = range.split_once('-') else {
                continue;
            };
            let (Ok(start), Ok(end)) = (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
            else {
                continue;
            };
            if rx_addr >= start && rx_addr < end && inode != "0" {
                target_id = Some((dev, inode));
                break;
            }
        }
        let Some((t_dev, t_inode)) = target_id else {
            return Err(PoolError::new(format!(
                "rx_addr {rx_addr:#x} not found in /proc/self/maps"
            )));
        };
        Ok(maps
            .lines()
            .filter(|line| {
                let mut cols = line.split_whitespace();
                let (Some(_range), Some(perms), Some(_off), Some(dev), Some(inode)) = (
                    cols.next(),
                    cols.next(),
                    cols.next(),
                    cols.next(),
                    cols.next(),
                ) else {
                    return false;
                };
                dev == t_dev && inode == t_inode && perms.contains('w')
            })
            .map(str::to_owned)
            .collect())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = rx_addr;
        Ok(Vec::new())
    }
}

// OS-level W^X, fork, libgcc unwind, and concurrent retirement integration tests live in
// `tests/codepool_verify.rs` because they invoke raw OS syscalls (`mmap`, `mprotect`, `fork`,
// `__register_frame`) that Miri cannot emulate. Keep pure-Rust DWARF `.eh_frame` checks here so
// `cargo +nightly miri test -p v16-codepool --lib` verifies strict provenance directly.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eh_frame_uses_dwarf_v1_and_terminator() {
        let bytes = build_eh_frame_bytes(0x1000_0000, 32, None).expect("build eh_frame");
        let cie_len = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        assert!(cie_len > 0 && cie_len + 4 < bytes.len());
        assert_eq!(bytes[8], 1, "expected DWARF v1 CIE for .eh_frame");
        assert_eq!(&bytes[bytes.len() - 4..], &[0, 0, 0, 0]);
    }
}
