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

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    use std::ffi::c_void;
    #[cfg(target_arch = "x86_64")]
    use std::sync::RwLock;
    #[cfg(target_arch = "x86_64")]
    use std::thread;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    #[test]
    fn eh_frame_uses_dwarf_v1_and_terminator() {
        let bytes = build_eh_frame_bytes(0x1000_0000, 32, None).expect("build eh_frame");
        let cie_len = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        assert!(cie_len > 0 && cie_len + 4 < bytes.len());
        assert_eq!(bytes[8], 1, "expected DWARF v1 CIE for .eh_frame");
        assert_eq!(&bytes[bytes.len() - 4..], &[0, 0, 0, 0]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn zero_rwx_and_no_writable_alias_in_proc_self_maps() {
        let code: [u8; 6] = [0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3]; // mov eax, 42; ret
        assert!(find_rwx_mappings().expect("maps").is_empty());

        let pool = CodePool::new();
        let u1 = pool
            .allocate(
                &code,
                None,
                Some(SymSpec {
                    name: "wx_probe_1".into(),
                    filename: "probe.py".into(),
                    pc_locs: vec![PcLoc {
                        code_offset: 0,
                        lineno: 1,
                        bc_offset: 0,
                    }],
                }),
            )
            .expect("allocate u1");
        let u2 = pool.allocate(&code, None, None).expect("allocate u2");

        assert!(find_rwx_mappings().expect("maps").is_empty());
        assert!(
            find_writable_aliases_for(u1.rx_ptr() as usize)
                .expect("aliases u1")
                .is_empty(),
            "sealed RX page u1 must have zero writable aliases"
        );
        assert!(
            find_writable_aliases_for(u2.rx_ptr() as usize)
                .expect("aliases u2")
                .is_empty(),
            "sealed RX page u2 must have zero writable aliases"
        );

        let (rec, loc) = pool
            .sym_table()
            .lookup_pc(u1.rx_ptr() as u64)
            .expect("symbol lookup");
        assert_eq!(rec.name, "wx_probe_1");
        assert_eq!(loc.map(|l| l.lineno), Some(1));

        drop(u1);
        drop(u2);
        assert_eq!(pool.stats().live_syms, 0);
        assert!(pool.sym_table().snapshot().is_empty());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn run_jit_backtrace_probe(
        pool: &CodePool,
    ) -> Result<(Arc<CodeUnit>, i32, Vec<usize>, usize), PoolError> {
        const _URC_NO_REASON: libc::c_int = 0;
        unsafe extern "C" {
            fn _Unwind_Backtrace(
                trace: extern "C" fn(*mut c_void, *mut c_void) -> libc::c_int,
                trace_arg: *mut c_void,
            ) -> libc::c_int;
            fn _Unwind_GetIP(context: *mut c_void) -> usize;
        }
        thread_local! {
            static CAPTURED_IPS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        struct TraceState {
            ips: Vec<usize>,
        }
        extern "C" fn collect_ip(ctx: *mut c_void, arg: *mut c_void) -> libc::c_int {
            // SAFETY: `_Unwind_Backtrace` passes valid context and our `&mut TraceState`.
            unsafe {
                let ip = _Unwind_GetIP(ctx);
                (&mut *arg.cast::<TraceState>()).ips.push(ip);
            }
            _URC_NO_REASON
        }
        extern "C" fn helper() -> i32 {
            let mut state = TraceState { ips: Vec::new() };
            // SAFETY: `collect_ip` matches the libgcc/libunwind callback ABI.
            unsafe {
                _Unwind_Backtrace(collect_ip, (&mut state as *mut TraceState).cast());
            }
            CAPTURED_IPS.with(|cell| *cell.borrow_mut() = state.ips);
            1337
        }
        #[inline(never)]
        fn call_jit(entry: *const u8) -> i32 {
            // SAFETY: Caller keeps the backing `Arc<CodeUnit>` alive across the call.
            let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(entry) };
            std::hint::black_box(f())
        }

        // push rbp; mov rbp, rsp; sub rsp, 16; movabs rax, helper; call rax; add rsp, 16; pop rbp; ret
        let helper_addr = helper as *const () as u64;
        let mut code = Vec::with_capacity(26);
        code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x10, 0x48, 0xB8]);
        code.extend_from_slice(&helper_addr.to_le_bytes());
        code.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x10, 0x5D, 0xC3]);
        assert_eq!(code.len(), 26);

        let prolog = PrologueCfi {
            frame_size: 24,
            cfa_reg: Some(6), // DWARF RBP
            saved_regs: vec![SavedReg {
                dwarf_reg: 6,
                cfa_offset: -16,
            }],
            prolog_end_offset: 8,
        };
        let unit = pool.allocate(&code, Some(prolog), None)?;
        let rv = call_jit(unit.rx_ptr());
        let ips = CAPTURED_IPS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        Ok((unit, rv, ips, call_jit as *const () as usize))
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn fork_child_drop_does_not_corrupt_parent_rx() {
        let code: [u8; 6] = [0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3]; // mov eax, 42; ret
        let pool = CodePool::new();
        let unit = pool
            .allocate(&code, None, None)
            .expect("allocate parent unit");
        let guard = unit.guard();
        // SAFETY: `code` obeys SysV `extern "C" fn() -> i32` and `unit` stays alive.
        let func: extern "C" fn() -> i32 = unsafe { std::mem::transmute(guard.rx_ptr()) };
        assert_eq!(func(), 42);
        let expected_hash = fnv1a_64(unit.code_bytes());
        let parent_rx_addr = unit.rx_ptr() as usize;
        let eh_len = unit.eh_frame_bytes().len();

        // SAFETY: Child only touches fresh/COW objects and terminates via `_exit`.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork failed");
        if pid == 0 {
            drop(unit);
            drop(pool);
            // Child must unmap its inherited VMA rather than leaking it.
            if find_writable_aliases_for(parent_rx_addr).is_ok() {
                // SAFETY: Immediate child termination on leaked VMA.
                unsafe { libc::_exit(4) };
            }
            // Spray matching-size allocations to overwrite freed `.eh_frame` bytes.
            let spray: Vec<Box<[u8]>> = (0..256)
                .map(|_| vec![0xFFu8; eh_len].into_boxed_slice())
                .collect();
            std::hint::black_box(&spray);
            // Exercise DWARF exception unwinding (`_Unwind_RaiseException`) after deregistration.
            let unwound = std::panic::catch_unwind(|| {
                std::panic::resume_unwind(Box::new("fork-child-unwind"));
            });
            if unwound.is_ok() {
                // SAFETY: Immediate child termination on missing unwind.
                unsafe { libc::_exit(5) };
            }
            // Exercise `_Unwind_Backtrace` across a freshly allocated child JIT frame.
            let child_pool = CodePool::new();
            let Ok((child_unit, rv, ips, _)) = run_jit_backtrace_probe(&child_pool) else {
                // SAFETY: Immediate child termination on allocation error.
                unsafe { libc::_exit(2) };
            };
            let c_start = child_unit.rx_ptr() as usize;
            let c_end = c_start + child_unit.len();
            let ok = rv == 1337 && ips.iter().any(|&ip| ip > c_start && ip <= c_end);
            drop(child_unit);
            drop(child_pool);
            drop(spray);
            // SAFETY: Terminates forked child without flushing parent test buffers.
            unsafe { libc::_exit(if ok { 0 } else { 3 }) };
        }

        let mut status: libc::c_int = 0;
        // SAFETY: `pid` is the live child spawned above; `status` is valid writable storage.
        let waited = unsafe { libc::waitpid(pid, &mut status, 0) };
        assert_eq!(waited, pid);
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "child failed with status {status:#x}"
        );

        assert_eq!(fnv1a_64(unit.code_bytes()), expected_hash);
        for _ in 0..10_000 {
            assert_eq!(func(), 42);
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn live_unwind_backtrace_walks_jit_frame_with_prologue() {
        let pool = CodePool::new();
        let (unit, rv, ips, call_jit_addr) =
            run_jit_backtrace_probe(&pool).expect("allocate jit frame");
        assert_eq!(rv, 1337);
        let jit_start = unit.rx_ptr() as usize;
        let jit_end = jit_start + unit.len();
        let jit_idx = ips
            .iter()
            .position(|&ip| ip > jit_start && ip <= jit_end)
            .unwrap_or_else(|| {
                panic!("JIT frame [{jit_start:#x}..{jit_end:#x}] missing from backtrace: {ips:#x?}")
            });
        let caller_ip = ips
            .get(jit_idx + 1)
            .copied()
            .expect("expected Rust caller frame immediately above JIT frame");
        assert!(
            caller_ip >= call_jit_addr && caller_ip < call_jit_addr + 4096,
            "unexpected caller IP {caller_ip:#x} (expected near call_jit {call_jit_addr:#x}); trace={ips:#x?}"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn multithread_concurrent_exec_and_retire_no_uaf() {
        let make_fn = |val: i32| {
            let mut b = [0xB8, 0, 0, 0, 0, 0xC3];
            b[1..5].copy_from_slice(&val.to_le_bytes());
            b
        };

        let pool = CodePool::new();
        let initial = pool
            .allocate(
                &make_fn(7),
                None,
                Some(SymSpec {
                    name: "fn_7".into(),
                    filename: "mt.py".into(),
                    pc_locs: Vec::new(),
                }),
            )
            .expect("initial");
        let slot = Arc::new(RwLock::new(initial));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let slot = Arc::clone(&slot);
                thread::spawn(move || {
                    for _ in 0..1_000 {
                        let unit = Arc::clone(&slot.read().unwrap_or_else(|e| e.into_inner()));
                        let guard = unit.guard();
                        // SAFETY: `unit` stays alive across the call via `Arc` clone.
                        let f: extern "C" fn() -> i32 =
                            unsafe { std::mem::transmute(guard.rx_ptr()) };
                        assert!(f() >= 7);
                    }
                })
            })
            .collect();

        for i in 8..208 {
            let next = pool
                .allocate(
                    &make_fn(i),
                    None,
                    Some(SymSpec {
                        name: format!("fn_{i}"),
                        filename: "mt.py".into(),
                        pc_locs: Vec::new(),
                    }),
                )
                .expect("alloc next");
            let old = {
                let mut w = slot.write().unwrap_or_else(|e| e.into_inner());
                std::mem::replace(&mut *w, next)
            };
            drop(old);
        }

        for h in handles {
            h.join().expect("reader thread");
        }
        drop(slot);
        let stats = pool.stats();
        assert_eq!(stats.active_units, 0);
        assert_eq!(stats.reclaimed_units, 201);
        assert_eq!(stats.live_syms, 0);
        assert!(pool.sym_table().snapshot().is_empty());
        assert!(find_rwx_mappings().expect("maps").is_empty());
    }
}
