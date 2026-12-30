// SPDX-License-Identifier: MIT
//! Dual-mapped W^X executable code pool backed by `jit-allocator2`, `seize` EBR,
//! `gimli` `.eh_frame` registration, and a thread-safe symbol/PC registry.

#![deny(
    unsafe_op_in_unsafe_fn,
    dead_code,
    warnings,
    unused_imports,
    unused_variables
)]
#![deny(clippy::undocumented_unsafe_blocks, clippy::wildcard_enum_match_arm)]

mod eh_frame;
mod sym_table;

use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};

use jit_allocator2::virtual_memory::flush_instruction_cache;
use jit_allocator2::{JitAllocator, JitAllocatorOptions};
use seize::{Collector, LocalGuard};

pub use eh_frame::build_eh_frame_bytes;
pub use sym_table::{PcLoc, SymRecord, SymSpec, SymTable};

use eh_frame::RegisteredEhFrame;

/// Error returned by [`CodePool`] or [`CodeUnitHandle`] operations.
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

/// Kind of patchable machine-code field registered in a [`CodeUnitHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchKind {
    /// x86_64 signed 32-bit PC-relative displacement (`disp32`, e.g. byte after `0xE9`).
    X86Rel32,
    /// AArch64 32-bit branch/instruction word (must be 4-byte aligned).
    Arm64Insn32,
}

/// Registered patch site offset and encoding kind inside a [`CodeUnitHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchSite {
    pub offset: usize,
    pub kind: PatchKind,
}

/// Point-in-time allocation and EBR reclamation counters for a [`CodePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodePoolStats {
    pub active_units: u64,
    pub retired_units: u64,
    pub reclaimed_units: u64,
    pub live_syms: usize,
}

#[derive(Default)]
struct PoolCounters {
    active_units: AtomicU64,
    retired_units: AtomicU64,
    reclaimed_units: AtomicU64,
}

/// Dual-mapped W^X executable code pool with lock-free `seize` EBR reclamation.
///
/// Always configures `jit-allocator2` with `use_dual_mapping = true` so code
/// pages are mapped separately as RX and RW, never simultaneously RWX (`rwxp`).
#[derive(Clone)]
pub struct CodePool {
    allocator: Arc<Mutex<Box<JitAllocator>>>,
    collector: Arc<Collector>,
    syms: Arc<SymTable>,
    counters: Arc<PoolCounters>,
}

impl CodePool {
    pub fn new() -> Self {
        let opts = JitAllocatorOptions {
            use_dual_mapping: true,
            immediate_release: false,
            ..Default::default()
        };
        Self {
            allocator: Arc::new(Mutex::new(JitAllocator::new(opts))),
            collector: Arc::new(Collector::new()),
            syms: Arc::new(SymTable::new()),
            counters: Arc::new(PoolCounters::default()),
        }
    }

    /// Enter a `seize` EBR critical section guarding concurrent reads of retired unit RX pointers.
    pub fn enter(&self) -> LocalGuard<'_> {
        self.collector.enter()
    }

    /// Allocate a dual-mapped W^X span, copy `bytes` through the RW view, register `.eh_frame`,
    /// flush icache, and optionally record symbol/PC metadata.
    pub fn allocate(
        &self,
        bytes: &[u8],
        patch_sites: Vec<PatchSite>,
        sym: Option<SymSpec>,
    ) -> Result<CodeUnitHandle, PoolError> {
        if bytes.is_empty() {
            return Err(PoolError::new("refusing zero-length code allocation"));
        }
        for site in &patch_sites {
            validate_site_bounds(bytes.len(), site)?;
        }

        let (rx, rw) = {
            let mut alloc = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            alloc
                .alloc(bytes.len())
                .map_err(|e| PoolError::new(format!("jit-allocator2 alloc failed: {e:?}")))?
        };

        // SAFETY: `jit-allocator2` returned a valid writable dual-mapped region of at least
        // `bytes.len()` bytes that does not overlap `bytes`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), rw, bytes.len());
        }
        flush_instruction_cache(rx, bytes.len());

        let eh_frame = match RegisteredEhFrame::register(rx as u64, bytes.len()) {
            Ok(frame) => frame,
            Err(err) => {
                let mut alloc = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: `rx` was just allocated from `alloc` and no handle or caller owns it.
                let _ = unsafe { alloc.release(rx) };
                return Err(err);
            }
        };

        let start_pc = rx as u64;
        let end_pc = start_pc + bytes.len() as u64;
        let sym_id = sym.and_then(|s| self.syms.register(start_pc, end_pc, s));

        self.counters.active_units.fetch_add(1, Ordering::Relaxed);
        let payload = Box::new(UnitPayload {
            allocator: Arc::clone(&self.allocator),
            syms: Arc::clone(&self.syms),
            counters: Arc::clone(&self.counters),
            eh_frame: Some(eh_frame),
            sym_id,
            rx,
        });
        Ok(CodeUnitHandle {
            payload: Some(payload),
            collector: Arc::clone(&self.collector),
            counters: Arc::clone(&self.counters),
            patch_sites,
            patch_mu: Mutex::new(()),
            rx,
            rw,
            len: bytes.len(),
        })
    }

    pub fn sym_table(&self) -> &Arc<SymTable> {
        &self.syms
    }

    pub fn stats(&self) -> CodePoolStats {
        CodePoolStats {
            active_units: self.counters.active_units.load(Ordering::Acquire),
            retired_units: self.counters.retired_units.load(Ordering::Acquire),
            reclaimed_units: self.counters.reclaimed_units.load(Ordering::Acquire),
            live_syms: self.syms.live_count(),
        }
    }
}

impl Default for CodePool {
    fn default() -> Self {
        Self::new()
    }
}

/// Retired payload kept separate from `Arc<Collector>` so `Collector::drop` cannot form a cycle.
struct UnitPayload {
    allocator: Arc<Mutex<Box<JitAllocator>>>,
    syms: Arc<SymTable>,
    counters: Arc<PoolCounters>,
    eh_frame: Option<RegisteredEhFrame>,
    sym_id: Option<u32>,
    rx: *const u8,
}

// SAFETY: `UnitPayload` is exclusively owned by a single `CodeUnitHandle` until moved into
// `seize::Collector::retire`, and reclamation only accesses synchronized fields.
unsafe impl Send for UnitPayload {}

/// Reclaim callback executed by `seize` once no reader thread holds a guard from before retire.
///
/// # Safety
/// `ptr` must originate from `Box::into_raw(payload)` retired into the pool's `Collector`.
unsafe fn reclaim_unit(ptr: *mut UnitPayload, _collector: &Collector) {
    // SAFETY: `seize` invokes `reclaim_unit` exactly once after the grace period completes.
    let mut payload = unsafe { Box::from_raw(ptr) };
    if let Some(id) = payload.sym_id.take() {
        payload.syms.mark_unloaded(id);
    }
    drop(payload.eh_frame.take());
    {
        let mut alloc = payload.allocator.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: No reader guard can still observe `payload.rx` after `seize` grace period.
        let _ = unsafe { alloc.release(payload.rx) };
    }
    payload
        .counters
        .reclaimed_units
        .fetch_add(1, Ordering::Release);
}

/// RAII handle owning one dual-mapped W^X code allocation, retiring it via `seize` EBR on drop.
pub struct CodeUnitHandle {
    payload: Option<Box<UnitPayload>>,
    collector: Arc<Collector>,
    counters: Arc<PoolCounters>,
    patch_sites: Vec<PatchSite>,
    patch_mu: Mutex<()>,
    rx: *const u8,
    rw: *mut u8,
    len: usize,
}

// SAFETY: `rx`/`rw` refer to a dedicated dual-mapped allocation owned exclusively by this handle
// until `Drop` retires it via EBR; writes to `rw` are serialized by `patch_mu`.
unsafe impl Send for CodeUnitHandle {}
// SAFETY: Concurrent callers only read RX code or serialize RW patches through `patch_mu`.
unsafe impl Sync for CodeUnitHandle {}

impl CodeUnitHandle {
    pub fn rx_ptr(&self) -> *const u8 {
        self.rx
    }

    pub fn rw_ptr(&self) -> *mut u8 {
        self.rw
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn patch_sites(&self) -> &[PatchSite] {
        &self.patch_sites
    }

    pub fn eh_frame_bytes(&self) -> Option<&[u8]> {
        self.payload
            .as_ref()
            .and_then(|p| p.eh_frame.as_ref())
            .map(RegisteredEhFrame::as_bytes)
    }

    pub fn sym_id(&self) -> Option<u32> {
        self.payload.as_ref().and_then(|p| p.sym_id)
    }

    /// Hot-patch a registered 4-byte `X86Rel32` displacement through the RW mapping.
    pub fn patch_rel32(&self, site_offset: usize, new_rel32: i32) -> Result<(), PoolError> {
        self.patch_word32(
            site_offset,
            PatchKind::X86Rel32,
            new_rel32.to_le_bytes(),
        )
    }

    /// Hot-patch a registered 4-byte aligned `Arm64Insn32` instruction word through the RW mapping.
    pub fn patch_arm64_branch(&self, site_offset: usize, insn: u32) -> Result<(), PoolError> {
        self.patch_word32(site_offset, PatchKind::Arm64Insn32, insn.to_le_bytes())
    }

    fn patch_word32(
        &self,
        site_offset: usize,
        expected: PatchKind,
        bytes: [u8; 4],
    ) -> Result<(), PoolError> {
        let matched = self
            .patch_sites
            .iter()
            .any(|s| s.offset == site_offset && s.kind == expected);
        if !matched {
            return Err(PoolError::new(format!(
                "offset {site_offset} is not registered as {expected:?}"
            )));
        }
        validate_site_bounds(
            self.len,
            &PatchSite {
                offset: site_offset,
                kind: expected,
            },
        )?;

        let _guard = self.patch_mu.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `validate_site_bounds` verified `site_offset + 4 <= self.len` inside our
        // live RW dual-mapped slice, and `patch_mu` serializes concurrent patchers.
        unsafe {
            let dst = self.rw.add(site_offset);
            if site_offset.is_multiple_of(4) {
                let word = u32::from_ne_bytes(bytes);
                let slot = dst.cast::<std::sync::atomic::AtomicU32>();
                (*slot).store(word, Ordering::Release);
            } else {
                ptr::copy_nonoverlapping(bytes.as_ptr(), dst, 4);
                fence(Ordering::Release);
            }
            flush_instruction_cache(self.rx.add(site_offset), 4);
        }
        Ok(())
    }
}

impl Drop for CodeUnitHandle {
    fn drop(&mut self) {
        if let Some(payload) = self.payload.take() {
            self.counters.active_units.fetch_sub(1, Ordering::Release);
            self.counters.retired_units.fetch_add(1, Ordering::Release);
            let raw = Box::into_raw(payload);
            // SAFETY: `raw` was just detached from this handle (making it unreachable to future
            // publishers) and will be freed exactly once by `reclaim_unit` after the EBR epoch.
            unsafe {
                self.collector.retire(raw, reclaim_unit);
            }
        }
    }
}

fn validate_site_bounds(code_len: usize, site: &PatchSite) -> Result<(), PoolError> {
    let end = site
        .offset
        .checked_add(4)
        .ok_or_else(|| PoolError::new("patch site offset overflow"))?;
    if end > code_len {
        return Err(PoolError::new(format!(
            "patch range {}..{end} exceeds code len {code_len}",
            site.offset
        )));
    }
    match site.kind {
        PatchKind::X86Rel32 => Ok(()),
        PatchKind::Arm64Insn32 => {
            if !site.offset.is_multiple_of(4) {
                return Err(PoolError::new(format!(
                    "arm64 patch offset {} is not 4-byte aligned",
                    site.offset
                )));
            }
            Ok(())
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use seize::Guard;
    use std::sync::atomic::AtomicPtr;
    use std::thread;

    #[test]
    fn eh_frame_uses_dwarf_v1_and_terminator() {
        let bytes = build_eh_frame_bytes(0x1000_0000, 32).expect("build eh_frame");
        let cie_len = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        assert!(cie_len > 0 && cie_len + 4 < bytes.len());
        // Byte 8 is the CIE DWARF version field (4-byte len + 4-byte CIE id = 8).
        assert_eq!(bytes[8], 1, "expected DWARF v1 CIE for .eh_frame");
        assert_eq!(&bytes[bytes.len() - 4..], &[0, 0, 0, 0]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dual_mapped_exec_hot_patch_rel32_and_zero_rwxp() {
        // Layout (17 bytes):
        //   0: E9 00 00 00 00       jmp +0 -> offset 5 (patchable rel32 at offset 1)
        //   5: B8 0B 00 00 00       mov eax, 11
        //  10: C3                   ret
        //  11: B8 2A 00 00 00       mov eax, 42
        //  16: C3                   ret
        let code: [u8; 17] = [
            0xE9, 0x00, 0x00, 0x00, 0x00,
            0xB8, 0x0B, 0x00, 0x00, 0x00,
            0xC3,
            0xB8, 0x2A, 0x00, 0x00, 0x00,
            0xC3,
        ];

        assert!(
            find_rwx_mappings().expect("maps").is_empty(),
            "found rwx mapping before alloc"
        );

        let pool = CodePool::new();
        let sym = SymSpec {
            name: "hot_patch_probe".into(),
            filename: "probe.py".into(),
            pc_locs: vec![PcLoc {
                code_offset: 0,
                lineno: 1,
                bc_offset: 0,
            }],
        };
        let unit = pool
            .allocate(
                &code,
                vec![PatchSite {
                    offset: 1,
                    kind: PatchKind::X86Rel32,
                }],
                Some(sym),
            )
            .expect("allocate");
        assert_ne!(unit.rx_ptr() as usize, unit.rw_ptr() as usize);
        assert!(unit.eh_frame_bytes().is_some());
        assert_eq!(pool.stats().live_syms, 1);

        let (rec, loc) = pool
            .sym_table()
            .lookup_pc(unit.rx_ptr() as u64 + 5)
            .expect("symbol lookup");
        assert_eq!(rec.name, "hot_patch_probe");
        assert_eq!(loc.map(|l| l.lineno), Some(1));

        assert!(
            find_rwx_mappings().expect("maps").is_empty(),
            "found rwx mapping after alloc"
        );

        // SAFETY: `code` obeys SysV `extern "C" fn() -> i32` and `unit` remains live.
        let func: extern "C" fn() -> i32 = unsafe { std::mem::transmute(unit.rx_ptr()) };
        assert_eq!(func(), 11);

        // Reject unregistered site offset and wrong patch kind.
        assert!(unit.patch_rel32(5, 0).is_err());
        assert!(unit.patch_arm64_branch(1, 0).is_err());

        // Redirect E9 at offset 0 (end = offset 5) to offset 11 => rel32 = +6.
        unit.patch_rel32(1, 6).expect("patch rel32");
        assert_eq!(func(), 42);
        assert!(
            find_rwx_mappings().expect("maps").is_empty(),
            "found rwx mapping after patch"
        );

        drop(unit);
        assert_eq!(pool.stats().retired_units, 1);
    }

    #[test]
    fn arm64_patch_site_validates_alignment() {
        let pool = CodePool::new();
        let err = pool
            .allocate(
                &[0u8; 8],
                vec![PatchSite {
                    offset: 2,
                    kind: PatchKind::Arm64Insn32,
                }],
                None,
            )
            .err()
            .expect("unaligned arm64 site must fail");
        assert!(err.to_string().contains("aligned"));

        let unit = pool
            .allocate(
                &[0u8; 8],
                vec![PatchSite {
                    offset: 4,
                    kind: PatchKind::Arm64Insn32,
                }],
                None,
            )
            .expect("aligned arm64 site");
        unit.patch_arm64_branch(4, 0xD65F_03C0)
            .expect("patch arm64 word");
        // SAFETY: `unit.rw_ptr().add(4)` is valid for 4 bytes while `unit` is alive.
        let written = unsafe { ptr::read_unaligned(unit.rw_ptr().add(4).cast::<u32>()) };
        assert_eq!(u32::from_le(written), 0xD65F_03C0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ebr_reclamation_across_threads() {
        // `mov eax, imm32; ret`
        let make_fn = |val: i32| {
            let mut b = [0xB8, 0, 0, 0, 0, 0xC3];
            b[1..5].copy_from_slice(&val.to_le_bytes());
            b
        };

        let pool = CodePool::new();
        let initial = pool
            .allocate(
                &make_fn(7),
                Vec::new(),
                Some(SymSpec {
                    name: "fn_7".into(),
                    filename: "ebr.py".into(),
                    pc_locs: Vec::new(),
                }),
            )
            .expect("initial");
        let slot = Arc::new(AtomicPtr::new(initial.rx_ptr().cast_mut()));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let pool = pool.clone();
                let slot = Arc::clone(&slot);
                thread::spawn(move || {
                    for _ in 0..500 {
                        let guard = pool.enter();
                        let ptr = guard.protect(&slot, Ordering::Acquire);
                        assert!(!ptr.is_null());
                        // SAFETY: `guard` prevents `seize` from reclaiming `ptr` during the call.
                        let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(ptr) };
                        let v = f();
                        assert!(v >= 7);
                    }
                })
            })
            .collect();

        let mut old = initial;
        for i in 8..108 {
            let next = pool
                .allocate(
                    &make_fn(i),
                    Vec::new(),
                    Some(SymSpec {
                        name: format!("fn_{i}"),
                        filename: "ebr.py".into(),
                        pc_locs: Vec::new(),
                    }),
                )
                .expect("alloc next");
            slot.store(next.rx_ptr().cast_mut(), Ordering::Release);
            let retired = std::mem::replace(&mut old, next);
            drop(retired);
        }

        for h in handles {
            h.join().expect("reader thread");
        }
        drop(old);
        let stats = pool.stats();
        assert_eq!(stats.active_units, 0);
        assert_eq!(stats.retired_units, 101);
        assert!(
            stats.reclaimed_units > 0,
            "expected seize EBR to reclaim retired units during churn: {stats:?}"
        );
        assert_eq!(
            pool.sym_table().live_count(),
            (stats.retired_units - stats.reclaimed_units) as usize
        );
        assert!(find_rwx_mappings().expect("maps").is_empty());
    }
}
