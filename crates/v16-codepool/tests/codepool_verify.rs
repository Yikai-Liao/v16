// SPDX-License-Identifier: MIT
//! Integration tests for `v16_codepool` OS-page W^X invariants, fork safety, unwind, and MT retire.

#[cfg(target_arch = "x86_64")]
use std::sync::{Arc, RwLock};
#[cfg(target_arch = "x86_64")]
use std::thread;

#[cfg(target_arch = "x86_64")]
use v16_codepool::{CodePool, PcLoc, SymSpec, find_rwx_mappings, find_writable_aliases_for};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use {
    std::ffi::c_void,
    v16_codepool::{CodeUnit, PoolError, PrologueCfi, SavedReg},
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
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
                    let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(guard.rx_ptr()) };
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
