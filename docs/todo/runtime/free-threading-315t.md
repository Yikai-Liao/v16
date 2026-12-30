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

## 2. Verified 2024–2026 SOTA Design (Zero New Crates — `stria` Wins Over `papaya`!)

After red-team review explicitly comparing our in-house `Yikai-Liao/stria` crate against external lock-free maps:

- **`papaya 0.2.5`: REJECTED (`OVERKILL_OR_MISFIT`)** — redundant once 99.9% of hot calls hit a per-thread cache + cold-only `RwLock<stria::FlatMap>`. (Also rejected: `dashmap` due to reader `RwLock` cache-line bouncing, and `crossbeam-epoch`.)
- **Hot Path (0 Locks, 0 `Arc::clone`, 0 `LOCK XADD`, 0 New Crates)**:
  1. **Per-thread L1 cache**: C11 `_Thread_local` 2-way direct-mapped cache inside `crates/v16-py/c_island/py315.c` (avoids C→Rust TLS hop; use `stria::EpochCache` for Rust-side caches), keyed by `(func_key, sig)` and validated against a **per-function `AtomicU64` epoch** (never global `g_hot_epoch`!).
  2. **O(1) per-code-object fast lookup (`PyUnstable_Eval_RequestCodeExtraIndex`)**:
     - Renamed from `_PyEval_RequestCodeExtraIndex` under PEP 689 (3.12+).
     - Verified in CPython `Objects/codeobject.c`: `PyUnstable_Code_GetExtra` is **lock-free** (`FT_ATOMIC_LOAD_PTR_ACQUIRE`); `SetExtra` uses `Py_BEGIN_CRITICAL_SECTION(co)` + `_PyMem_FreeDelayed` (CPython QSBR).
     - **Mandatory traps**: hard cap **`MAX_CO_EXTRA_USERS = 255`** (returns `-1` → must fall back cleanly to cold `RwLock<stria::FlatMap>`); slot is per-`PyCodeObject` (NOT per-`PyFunctionObject`, so closures/defaults still validate function identity).
  3. **Single-bit monitoring check + per-thread sharded counters**: Replace 20-load `monitors.tools` scan with one atomic `monitoring_active` bit updated via watcher hooks; shard `C_NATIVE` counters per-thread (merge lazily on `inspect()`/`stats()`).
  4. **Single-flight compile gate**: Prevent N threads hitting a warm threshold on thread-local `co_tlbc` from redundantly compiling the same `(fn, sig)` concurrently.

## 3. Critical UAF Trap & Safe Memory Reclamation (SMR)

- **Red-team warning**: A plain TLS `EpochCache` or `seqlock` protects reading `(entry_ptr, counters_ptr, epoch)` bytes, **NOT** executing `entry_ptr` after the read completes! If Thread B invalidates and immediately `munmap`s `CodeUnit` or frees `FnCounters` while Thread A is inside `slot->entry(...)`, Thread A crashes with `SIGSEGV`/UAF.
- **Two clean solutions (pick Solution A first)**:
  - **Solution A (Zero new crates — Recommended)**: Retire stale `CodeUnit`/`FnCounters` via CPython's own **QSBR delayed-free** (`_PyMem_FreeDelayed` / eval-breaker quiescent-state barrier inside `crates/v16-py/c_island/py315.c`) or bounded process-lifetime slab reclamation (`MAX_RECOMPILES_PER_FN`). Zero `seize`, zero `seq_cst` fence on hot calls.
  - **Solution B (Conditional fallback)**: Only if refusing CPython QSBR coupling and demanding immediate non-QSBR freeing, add **`seize 0.5.1` alone** (Hyaline SMR with `fast-barrier`) — and **strictly drop any `seize::Guard` before invoking Python callbacks or deopt exits** (never hold a guard across arbitrary Python reentry!).

## 4. Open-Source References (`// Ref:`)

- `python/cpython` (3.14/3.15): `Python/qsbr.c`, `Include/internal/pycore_qsbr.h`, `Objects/codeobject.c` (`PyUnstable_Code_{Get,Set}Extra`), `Objects/listobject.c` (`Py_BEGIN_CRITICAL_SECTION` + `free_list_items(..., use_qsbr)`)
- `Yikai-Liao/stria`: `rust/stria/src/flat_map.rs` (`FlatMap`, `EpochCache`)

## 5. Concrete TODO Slices

- [ ] **W2-1a**: Replace global `g_hot_epoch` with per-`FnRecord` `AtomicU64` epoch and enable C11 `_Thread_local` 2-way hot cache on `Py_GIL_DISABLED` (closing UAF via QSBR-delayed `CodeUnit`/`FnCounters` retirement).
- [ ] **W2-1b**: Wire `PyUnstable_Eval_RequestCodeExtraIndex` (with `-1` fallback to `RwLock<stria::FlatMap>` and function-identity check), replace `enter_unbox` per-call critical section with watcher-guarded fast check, replace 20-load monitoring scan with single atomic flag, and shard `FnCounters` per-thread.
- [ ] **W2-1c**: Add single-flight compile guard on 3.15t, re-enable safe disable/unhook/rehook parity, and verify linear multi-core scaling on `bench/python/suites/free_threading_315t.py` and `tests/test_315t_races.py`.
