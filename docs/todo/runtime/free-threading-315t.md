# Free-Threading Python 3.15t (`Py_GIL_DISABLED`) Concurrency

## 1. Current V16 Status & Severe 3.15t Regression

Inspecting `crates/v16-py/c_island/py315.c` and `crates/v16-py/src/dispatch.rs` revealed a severe multi-core bottleneck on `Py_GIL_DISABLED`:

1. `g_hot_cache`, `v16_hot_bump`, and `v16_hot_put` are completely compiled out under `#ifndef Py_GIL_DISABLED` (`crates/v16-py/c_island/py315.c`).
2. Consequently, **every single 3.15t call** falls through to the slow path and pays:
   - `Py_BEGIN_CRITICAL_SECTION(func)` (`ob_mutex` lock) inside `enter_unbox` on every call;
   - Global process-wide `eng.registry.lock()` mutex (`crates/v16-py/src/dispatch.rs`);
   - Two `Arc::clone` atomic refcount bounces across cores (`CodeUnit` + `FnCounters`);
   - `atomic_thread_fence(memory_order_seq_cst)` in `v16_eval_breaker_snapshot` + ~20 atomic loads scanning `monitors.tools` even with no debugger attached;
   - Shared `AtomicU64` `LOCK XADD` on `counters.inc(C_NATIVE)` across all calling threads;
   - Push-rehook, `enable()` rehook, and `disable()` unhook are disabled on 3.15t.

## 2. Verified 2024–2026 SOTA Design (`stria` + `seize 0.5.1`; Zero Lock-Free Map Bloat)

After red-team review explicitly comparing our in-house `Yikai-Liao/stria` crate against external lock-free maps:

- **`papaya 0.2.5`: REJECTED (`OVERKILL_OR_MISFIT`)** — redundant once 99.9% of hot calls hit a per-thread cache + cold-only `RwLock<stria::FlatMap>`. (Also rejected: `dashmap` due to reader `RwLock` cache-line bouncing, and `crossbeam-epoch`.)
- **Hot Path (0 Locks, 0 `Arc::clone`, 0 Shared-Counter `LOCK XADD`; Linux `fast-barrier` Avoids Hardware StoreLoad Fence)**:
  1. **Per-thread L1 cache**: C11 `_Thread_local` 2-way direct-mapped cache inside `crates/v16-py/c_island/py315.c` (avoids C→Rust TLS hop; use `stria::EpochCache` for Rust-side caches), keyed by `(func_key, sig)` and validated against a **per-function `AtomicU64` epoch** (never global `g_hot_epoch`!).
  2. **Per-function anchor L2 + optional `PyUnstable_Eval_RequestCodeExtraIndex` hint**:
     - Primary publication authority is the per-function anchor `(AtomicU64 epoch, AtomicPtr<V16Unit>)` in [`closed-loop-architecture.md`](../closed-loop-architecture.md#3-pillar-3-unified-free-threaded-dispatch-and-seize-smr). If `PyUnstable_Code_GetExtra` is added as an L2 hint later, honor `MAX_CO_EXTRA_USERS = 255` (`-1` fallback to `stria::FlatMap`) and validate function identity.
  3. **Single-bit monitoring check + per-thread sharded counters**: Replace 20-load `monitors.tools` scan with one atomic `monitoring_active` bit updated via watcher hooks; shard `C_NATIVE` counters per-thread (merge lazily on `inspect()`/`stats()`).
  4. **Single-flight compile gate**: Prevent N threads hitting a warm threshold on thread-local `co_tlbc` from redundantly compiling the same `(fn, sig)` concurrently.

## 3. Critical UAF Trap, `PyFunction_SetVectorcall` & `seize 0.5.1` SMR

Authoritative contract (including why `fetch_add(1, Acquire)` sequence SMR is unsound on ARM64): [`closed-loop-architecture.md`](../closed-loop-architecture.md#3-pillar-3-unified-free-threaded-dispatch-and-seize-smr).

- **Why CPython `_PyMem_FreeDelayed` was rejected after binary audit**:
  - `nm -D --defined-only libpython3.15{,t}.so.1.0` confirmed `_PyMem_FreeDelayed` is **not exported** in stock dynamic symbol tables (breaking portable wheels), frees raw `void*` blocks without invoking Rust `Drop` (`munmap` of W^X slabs, `.eh_frame` deregistration, `SymTable` removal), and does not cover native helpers that temporarily detach while keeping an RX return address on the C stack.
- **Converged SMR — `seize 0.5.1` (`fast-barrier`)**:
  - Reuses battle-tested Hyaline SMR (`sys_membarrier` on Linux; `mprotect` TLB-shootdown fallback on macOS/other Unix) with zero custom `unsafe` SMR memory-ordering code in `v16-codepool` / `v16-py`.
  - Outermost native entry calls `v16_smr_enter` (TLS nesting `depth` + single `Option<LocalGuard>`) **before** reading `epoch` / `pub_ptr`; `v16_smr_leave` drops the guard strictly after native execution, side-exit metadata reads, boxing, and counter updates finish—never across arbitrary Python callbacks, re-entrant `vectorcall`, `v16_resume_frame`, or blocking waits.
  - Because `FnCounters` belongs to `FnRecord` (`crates/v16-py/src/dispatch.rs:253-257`) rather than `CodeUnit` (`crates/v16-codepool/src/lib.rs:140-146`), `v16_poll` must pin **every** resource touched after the poll (both `Arc<CompiledFn>` / `CodeUnit` **and** the invocation's `Arc<FnCounters>`, plus any side-exit descriptor) before dropping `LocalGuard` across `_Py_HandlePending`. On benign resume, re-acquire `LocalGuard` only after revalidating anchor and watched `epoch_checks`; on exit/deopt/exception (e.g., `_end_verify` removing `FnRecord`), keep updating the pinned `Arc<FnCounters>` without touching retired storage or crediting a replacement invocation.
  - `RetiredBundle` (`CodeUnit` W^X mapping, `FnCounters`, `SymTable` range, `.eh_frame`, RW PIC tables) holds zero `PyObject*` references, so `collector.retire(...)` / `collector.reclaim()` never touch CPython APIs or locks. Darwin `arm64` guard entry cost and C→Rust hop overhead are verified empirically in `S5b`/`S5e`.
- **Verified `PyFunction_SetVectorcall` hook protocol on `3.15t`**:
  - Disassembly of `PyFunction_SetVectorcall` in stock `libpython3.15t.so.1.0` confirms it internally wraps specialization version invalidation and `vectorcall` slot updates inside `stop_the_world` / `start_the_world`.
  - Always invoke exported `PyFunction_SetVectorcall` while attached and **outside all V16 locks** for install, `disable()`, and `enable()`—never perform raw atomic stores to `fn->vectorcall` and never wrap the call in an outer `_PyEval_StopTheWorld`.

## 4. Concrete TODO Slices

- [ ] **S5a–S5f**: Execute in the exact single-mechanism order defined in [`closed-loop-architecture.md`](../closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan) (`S5a` `hot_cache.h` & per-fn `AtomicU64` epoch, `S5b` `seize 0.5.1` (`fast-barrier`) SMR, `S5c` single-flight compile gate, `S5d` versioned monitoring mask, `S5e` `3.15t` `DirectHot256` hot path, `S5f` unlocked `PyFunction_SetVectorcall` hook parity).
