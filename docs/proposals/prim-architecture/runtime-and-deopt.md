# Synchronous Runtime Lifecycle, `code_slab` Layout, and `prim::resume_boxed` Deoptimization

This specification owns decisions **D2** (synchronous single-pass compilation & passive warmup), **D3** (16-shard `fn_meta`, type-stable `unit_header_pool`, immutable `dep_snapshot`, and 4-slot `sig_table`), **D4** (`2 MiB` `code_slab` layout & `8 B`/`11 B` exit stubs), and **D5** (`prim::resume_boxed` continuation, `span_guard` RAII, and `exc_range` exception delivery). See [README.md](README.md) for the naming charter and [prim-ir-and-abi.md](prim-ir-and-abi.md) for `<substrate/abi.hpp>`.

## 1. Four-State Function Lifecycle, Passive Warmup, and Monitoring Gate (D2)

V16 operates with zero background compiler threads, zero tiered bytecode-to-trace promotion, and zero active import hooks. Every Python function progresses monotonically through four lifecycle states:

| State | `vectorcall` Target | Heap Metadata | Entry / Transition Rule |
|---|---|---|---|
| **`COLD_UNSEEN`** | CPython `_PyFunction_Vectorcall` (`interp_vectorcall`) | **`0 B`** (`cold_reject_buckets[16]` atomic counter only) | `PyFunction_EVENT_CREATE` read-only scan of `co_code_adaptive` (never mutates `func` or `func->ob_refcnt` per `Include/cpython/funcobject.h:148`). Rejects `90%+` non-loop short leaves, generators/coroutines, `*args`/`**kwargs`, frame-introspection callees, and `co_argcount > 255` (`V16_REJECT_LOCALS_OR_BC_TOO_BIG`). Eligible candidates record non-owning `(uintptr_t)func` in a per-interpreter candidate set (erased on `PY_FUNCTION_EVENT_DESTROY` before attachment to prevent pointer-reuse ABA) |
| **`WARMING`** | 5-instruction `warming_vectorcall` | `fn_meta` allocated in 16-shard `stria::flat_map<uintptr_t, fn_meta*>` | Installed outside the watcher via `_PyEval_AddPendingCall(..., 0)` (`Py_AddPendingCall` under `-DV16_PURE_PUBLIC_FALLBACK=1`, with atomic `pending_overflow = 1` drained on next warmup/API entry). Calls `1 .. K-1` increment per-function hotness and tail-call `interp_vectorcall` so PEP 659 inline caches (`LOAD_ATTR_INSTANCE_VALUE`, `LOAD_ATTR_SLOT`, `BINARY_OP_*`) warm naturally |
| **`COMPILED_ACTIVE`** | `jit_vectorcall` + 4-slot `sig_table` | `fn_meta` + immutable `compiled_unit` (`unit_header_pool` + `64 KiB` subpage) | At call `K`, caller's `PyThreadState*` compiles `lift/py3XX -> prim_graph -> Unified64` synchronously in `15–40 µs` and calls `PyFunction_SetVectorcall(fn, jit_vectorcall)` (`Objects/funcobject.c:451`, `0` `sys.audit` events). Watcher invalidation or `widened_cutpoint_mask` feedback detaches `active_unit` under `compiling_latch` (`recompile_epoch <= 2`) |
| **`CLEARED_DEMOTED`** | Restored `interp_vectorcall` | `fn_meta` tombstoned (`active_unit == nullptr`) | Reached when `recompile_epoch >= 2` encounters another invalidation or irreducibly megamorphic cutpoint thrash; `PyFunction_SetVectorcall(fn, interp_vectorcall)` permanently eliminates slow-path boxed-stepper residence |

### 1.1 Re-Entrancy Guard, Pre-Import Module Scan, and PEP 669 Fast-Path Gate

- **1-Instruction Watcher Re-Entrancy Guard (`tls_suppress_fn_watcher`)**: In CPython (`Objects/funcobject.c:153`), `PyFrame_New` invokes `_PyFunction_FromConstructor` to build a transient dummy function, synchronously firing `PY_FUNCTION_EVENT_CREATE` and `DESTROY` during traceback or trace-frame synthesis. Every function watcher callback begins with `if (tls_suppress_fn_watcher) return 0;`, preventing re-entrant shard-lock acquisition and candidate pollution.
- **Post-Import `v16.enable()` Module Scan**: Calling `v16.enable()` drains queued candidates and scans `PyImport_GetModuleDict()` plus caller `PyEval_GetGlobals()` once to register already-defined module-level functions (explicitly documenting that unexposed pre-import local closures outside module dicts remain on `interp_vectorcall`).
- **Stale `_co_monitoring` Version Refresh & `c_profilefunc` Gate**:
  - In CPython `3.12+` (`Python/instrumentation.c:1691-1710`), `code->_co_monitoring` is never reset to `NULL` once allocated. When `code->_co_monitoring == NULL` and global `instrumentation_version == 0`, `monitoring_active` clears in 2 memory loads. When `code->_co_monitoring != NULL` and stale version bits disagree with `(eval_breaker & ~_PY_EVAL_EVENTS_MASK)`, `jit_vectorcall` synchronizes the version before reading the `16 B` `active_monitors` bitmap so disabled tools revert to `MAP_JIT` on the very first call.
  - Whenever `ts->tracing > 0 || ts->c_tracefunc != NULL || ts->c_profilefunc != NULL` or PEP 669 `C_CALL` / `CALL` events are armed, `jit_vectorcall` tail-calls `interp_vectorcall` (`PyObject_Vectorcall` in `Objects/methodobject.c:425` does not emit `c_call`/`c_return` around direct C helpers).

## 2. Sharded `fn_meta`, Type-Stable `unit_header_pool`, and 4-Slot `sig_table` (D3)

### 2.1 `code_pool` and Type-Stable `compiled_unit` Header Contract (`cpp/include/substrate/runtime/code_pool.hpp`)

To close the lock-free `load(slot)`-to-`CAS(pin_count)` pointer-dereference window without taking a mutex on hot entries or recursive SCC calls, `compiled_unit` descriptor headers live in a process-lifetime **type-stable header pool** (`unit_header_pool`, never unmapped to the OS), physically separated from recyclable `64 KiB` executable subpages:

```cpp
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include "substrate/abi.hpp"
#include "substrate/debug.hpp"

namespace v16::substrate {

inline constexpr int32_t  UNIT_FRAME_OFFSET = 16;          // [fp - 16] anchors compiled_unit*
inline constexpr uint32_t CODE_SLAB_BYTES   = 2u << 20;    // 2 MiB (32 x 64 KiB subpages)
inline constexpr uint32_t CODE_SUBPAGE_BYTES = 64u << 10;  // 64 KiB contiguous hot+cold window

enum class alloc_mode : uint8_t {
    normal            = 0,
    quarantine_poison = 1, // macOS MAP_JIT: UDF #0xdead + icache flush; Linux: mprotect(PROT_NONE)
};

// Allocated from process-lifetime type-stable memory (never unmapped); only subpage_base recycles.
struct compiled_unit {
    std::atomic<uint32_t> pin_count{0};          // Published at 1; 0 triggers 64 KiB subpage reclaim
    uint32_t              unit_epoch{0};         // Monotone generation tag on recycled header slot
    uint32_t              expected_dep_epoch{0}; // Matched against fn_meta::dep_epoch at safepoints
    std::atomic<uint8_t>  detached{0};           // Set to 1 by watcher invalidation before slot detach
    uint8_t               subpage_count{1};
    uint16_t              slab_idx{0};
    uint8_t*              subpage_base{nullptr}; // Recyclable 64 KiB subpage inside 2 MiB code_slab
    uint32_t              sym_record_id{0};
    prim::compile_metrics metrics{};
};

void release_unit_pin(compiled_unit* u) noexcept;

// Lock-free pin protocol over type-stable headers (zero UAF across concurrent retirement).
[[nodiscard]] inline compiled_unit* try_pin_unit(
    const std::atomic<compiled_unit*>& slot) noexcept {
    compiled_unit* u = slot.load(std::memory_order_acquire);
    while (u != nullptr) {
        const uint32_t epoch = u->unit_epoch;
        uint32_t count = u->pin_count.load(std::memory_order_relaxed);
        while (count != 0u) {
            if (u->pin_count.compare_exchange_weak(
                    count, count + 1u,
                    std::memory_order_acquire, std::memory_order_relaxed)) {
                if (slot.load(std::memory_order_acquire) == u &&
                    u->unit_epoch == epoch &&
                    u->detached.load(std::memory_order_acquire) == 0u) {
                    return u;
                }
                // Retired between load and CAS: release tentative pin (reclaims if 1 -> 0).
                release_unit_pin(u);
                break;
            }
        }
        u = slot.load(std::memory_order_acquire);
    }
    return nullptr;
}

} // namespace v16::substrate
```

### 2.2 Sharded `fn_meta`, Immutable `dep_snapshot`, 4-Slot `sig_table`, and `tuple_ret_abi`

- **16-Shard Metadata Map & `fork` Reset**: `fn_meta` entries live in a 16-shard `stria::flat_map<uintptr_t, fn_meta*>` guarded by `v16::py::mutex` (`1 B` `PyMutex` on `3.13+`, `PyThread_type_lock` on `3.12`) with explicit `std::atomic<uint32_t> ref_count` (zero strong references to `fn` or `func_globals`). Compiled prologues load `PyFunction_GET_CLOSURE(callable)` dynamically on every call (immune to `PyFunction_SetClosure` ABA). `module.cpp` registers `os.register_at_fork(after_in_child=reset_after_fork)` (`Modules/posixmodule.c:8492`) to reinitialize shard locks, clear `compiling_latch` bits, and reset inherited pending queues in child processes.
- **Immutable `dep_snapshot` (`pinned_consts[]`)**: Because CPython's `_PyDict_NotifyEvent` (`Objects/dictobject.c:1886, 1956-1960`) fires *before* storing the new value and immediately `Py_DECREF`s `old_value`, V16 never caches mutable borrowed `PyObject*` pointers. Compile-time global and type folding acquires **owned strong references** via `PyDict_GetItemRef` (`PyDict_GetItemWithError + Py_XNewRef` on `3.12`; inside `Py_BEGIN_CRITICAL_SECTION(dict)` on `3.13t+`) and `Py_BEGIN_CRITICAL_SECTION(type)`, anchoring them in `compiled_unit::pinned_consts[]` (released only when `pin_count -> 0`) and re-checking slot identity + monotone `dep_epoch` under the publication lock. Runtime watchers (`PyDict_AddWatcher`, `PyType_AddWatcher`) set `active_unit->detached = 1`, increment `dep_epoch`, detach `active_unit`, and reset specialized `sig_table` entry pointers to the cold dispatch stub.
- **4-Slot `sig_table` (`sig_key -> unboxed_entry_ptrs[4]`) & `tuple_ret_abi`**:
  - Slots `0..2` store unboxed specialized entries keyed by `8 B` `sig_key{arity, call_flags, overflow_hash, first8_reps}`. Every entry variant emits a full top-of-frame `Unified64` prologue (`stp x29, x30, [sp, #-16]!; mov x29, sp; sub sp, sp, #(frame_bytes - 16)` on ARM64; `push rbp; mov rbp, rsp; sub rsp, #(frame_bytes - 16)` on x86-64, keeping `CFA = fp + 16` invariant and storing `compiled_unit*` at `[fp - UNIT_FRAME_OFFSET]`) and registers its own `[code_start, code_end)` `pc_loc` range.
  - Slot `3` compiles a local `obj_ref` generic entry: any guard mismatch *before* `has_side_effect` tail-calls `interp_vectorcall`, while post-`has_side_effect` blocks admit only callback-free built-in and `PyObject_GenericGetAttr` types (**zero CMODX live RX code patching**).
  - **`tuple_ret_abi`**: Fixed-arity tuple returns (`2 <= k <= 4`) pass unboxed integer/bool/`obj_ref` slots in `x0..x3` (`rax, rdx, rcx, r8` on SysV x86-64) and floating-point slots in `d0..d3` (`xmm0..xmm3`) with status/deopt tag in `w8` (`r9d` on x86-64), achieving `0` `PyTuple_New` allocations across `call_direct` + `UNPACK_SEQUENCE k` pairs; `jit_vectorcall` boundary wrappers lazily box the tuple on return to CPython.
  - **Callee Pinning & `widened_cutpoint_mask`**: Acyclic `call_direct(caller -> callee)` holds `+1` `callee->pin_count` inside `caller->pinned_callees[]` until `caller->pin_count == 0`; recursive SCCs dispatch via `fn_meta`'s atomic slot using `try_pin_unit`. Repeated `guard_ovf` / representation exits set bits in `8 B` atomic `widened_cutpoint_mask` and CAS-claim `compiling_latch` (non-winning threads keep running the old `compiled_unit` wait-free; `recompile_epoch <= 2`).

## 3. `2 MiB` `code_slab` Layout, `8 B`/`11 B` Exit Stubs, and `TBZ` Relaxation (D4)

Each `2 MiB` `code_slab` (`MAP_JIT` + `pthread_jit_write_protect_np` on macOS `arm64`; `memfd` / anonymous strict `W -> RX` `mprotect` on Linux) places a shared `64 B` spill trampoline at offset `0` and subdivides the slab into `32 × 64 KiB` subpages:

- **Same-Subpage Hot/Cold Placement & ARM64 `TBZ` Relaxation**: Hot basic blocks and cold cutpoint stubs co-reside inside the same `<= 64 KiB` window (`B.cond` / `CBZ` `±1 MiB` single-instruction reach). Whenever a hot-to-cold displacement exceeds ARM64 `TBZ`/`TBNZ`'s signed 14-bit word range (`[-32768, +32764]` B), the emitter automatically relaxes the branch to `TST + B.cond` (`±1 MiB`) or inverted `TBZ + B` (`±128 MiB`).
- **Exact Cold Micro-Stub Encoding**: `reg_alloc` permanently reserves `x16` on ARM64 and `r10` on x86-64:
  - **ARM64 (`8 B`)**: `movz w16, #cutpoint_id` (`4 B`) + `b slab_deopt_trampoline` (`4 B`, `±128 MiB`).
  - **SysV x86-64 (`11 B`)**: `mov r10d, imm32` (`41 BA id32`, `6 B`) + `jmp rel32 slab_deopt_trampoline` (`E9 rel32`, `5 B`).
- **`64 B` Slab-Head Spill Trampoline**: Reads `compiled_unit*` from `[fp - UNIT_FRAME_OFFSET]`, spills all GPR and SIMD registers into a 64-byte-aligned stack `1280 B` `step_cursor`, populates `cutpoint_id` from `w16`/`r10d`, and invokes `deopt_continue(&cursor)`.

## 4. `prim::resume_boxed` Continuation, `span_guard` RAII, and `exc_range` (D5)

1. **Strip-Prefix Relay & LIFO Resource Teardown**:
   - `deopt_continue` unlocks active `PyCriticalSection`s in `cursor->active_cs_mask` in strict LIFO order, hands `cursor->active_span_mask` `Py_buffer` leases to a stack `span_guard` RAII array inside `prim::resume_boxed` (**exact-once `PyBuffer_Release`** across `#31 span_release`, raised Python exceptions, `V16_STEP_ABORT`, or setup `OOM`, blocking `Objects/bytearrayobject.c:99-133` mid-continuation resize), and materializes each active `virt_obj_id` singleton once (`virt_materialized_mask`, preserving `a is b`).
   - Mid-strip lane-`k` faults (`stream_kernel` `#32`) commit lanes `0 .. k-1` via `FindFirstTrue + StoreN(k)` and relay `(committed_idx = k, acc_slots)` directly to `bb_scalar_hdr` so `prim::resume_boxed` steps `k .. N-1` in boxed `PyObject*` space with zero side-effect replay.
2. **Intra-Function `exc_range` (`PyTraceBack_Here`) & Uncaught Traceback Synthesis**:
   - When a boxed primitive sets `PyErr_Occurred()`, `prim::resume_boxed` looks up `prim_pc` in `compiled_unit::exc_ranges[]` (`co_exceptiontable`). On a match, it preserves CPython's active-exception chain via public `prev = PyErr_GetHandledException(); exc = PyErr_GetRaisedException(); PyErr_SetHandledException(exc);`, links the current activation frame onto `exc.__traceback__` via `PyTraceBack_Here` under `tls_suppress_fn_watcher = 1 .. 0`, writes `exc` into `exc_val_slot`, and jumps to `handler_bb_id` (restoring `PyErr_SetHandledException(prev)` on handler exit).
   - Uncaught escaping exceptions synthesize a public traceback frame under `tls_suppress_fn_watcher = 1 .. 0`:
     - **`co_nfreevars == 0`**: `PyFrame_New(ts, orig_code, orig_globals, NULL)`, followed by `locals = PyFrame_GetLocals(frame)`, `PyObject_SetItem(locals, varname, val)` for `assigned_mask` slots only (preserving `UnboundLocalError`), `PyFrame_LocalsToFast(frame, 1)` on `Python 3.12` (`Objects/frameobject.c:1238`), and `PyTraceBack_Type` at `(tb_lasti = bc_offset, tb_lineno = py_lineno)` (`tb_frame.f_code is fn.__code__`).
     - **`co_nfreevars > 0`**: `PyCode_NewEmpty(filename, funcname, py_lineno)` + `PyFrame_New` + `PyTraceBack_Type` (`Python/traceback.c:356`, `f_code != fn.__code__`, empty `f_locals`, `0` audit events, `Py_DEBUG`-safe without fabricating `.fc_closure` cell slots).
3. **Observation-First Dual `safepoint_poll` & `dep_epoch` Re-Verification**:
   - Backedges check `(eval_breaker != clean_eval_breaker) || local_monitoring_armed`. Entering `cold_safepoint` checks observation *before* pending work, drains `_Py_HandlePending(ts)` (or invokes a 1-instruction `g_quiesce_probe_fn` + reads `probe_code->_co_instrumentation_version` in non-island `-UPy_BUILD_CORE` builds), and immediately re-verifies **both** observation **and** `!unit->detached && unit->expected_dep_epoch == meta->dep_epoch` before resuming native execution.

## 5. Seven-Runtime Compatibility Matrix (`3.12 ~ 3.16t`) and `cpython_core_island.cpp` (D6)

| Mechanism | `CPython 3.12` (GIL) | `CPython 3.13 / 3.13t` | `CPython 3.14 ~ 3.16` (GIL & `3.14t ~ 3.16t`) | `-DV16_PURE_PUBLIC_FALLBACK=1` |
|---|---|---|---|---|
| **Shard Lock (`v16::py::mutex`)** | `PyThread_type_lock` (`<pythread.h>`) | `1 B` `PyMutex` | `1 B` `PyMutex` | Public `PyMutex` (`3.13+`) / `PyThread_type_lock` (`3.12`) |
| **`dep_snapshot` Dict Strong Ref** | `PyDict_GetItemWithError` + `Py_XNewRef` (under GIL) | `PyDict_GetItemRef` (`Py_BEGIN_CRITICAL_SECTION` on `3.13t`) | `PyDict_GetItemRef` (`Py_BEGIN_CRITICAL_SECTION` on `ft`) | Public `PyDict_GetItemRef` / `3.12` shim |
| **PEP 669 `_co_monitoring` Gate** | Public `code->_co_monitoring->active_monitors` | Public `code->_co_monitoring->active_monitors` | `cpython_core_island.cpp` (`internal/pycore_code.h` 16B bitmap + version sync) | `sys.monitoring` callback mask cached on `fn_meta` |
| **Deferred Warmup Queue** | Public `Py_AddPendingCall` + `pending_overflow` | `_PyEval_AddPendingCall` + `pending_overflow` | Island `_PyEval_AddPendingCall` + `pending_overflow` | Public `Py_AddPendingCall` + `pending_overflow` |
| **Backedge Safepoint Drain** | Quantum counter + `PyErr_CheckSignals()` + `Py_MakePendingCalls()` | `eval_breaker` + `g_quiesce_probe_fn` | `eval_breaker` + island `_Py_HandlePending(ts)` | Quantum / `g_quiesce_probe_fn` + `PyErr_CheckSignals()` |
| **Plain-Object Inline Attributes** | `V16_BIND_HELPER_FN` (`PyObject_GetAttr`) | `V16_BIND_HELPER_FN` (`PyObject_GetAttr`) | Island `PyDictValues` `field_desc` (`_Py_TryIncrefCompare` + locked `Py_NewRef` fallback on `ft`) | `V16_BIND_HELPER_FN` (`PyObject_GetAttr`) |
| **Synthetic Frame `f_locals` Sync** | Borrowed `PyFrame_GetLocals` + `PyFrame_LocalsToFast(frame, 1)` | Owned `PyFrameLocalsProxy` `PyFrame_GetLocals` (`Py_DECREF`) | Owned `PyFrameLocalsProxy` `PyFrame_GetLocals` (`Py_DECREF`) | Identical public C-API path |

`cpp/src/v16/cpython_core_island.cpp` (`SOLE_CORE_ISLAND` in [`policy.toml`](../../../policy.toml), enabled on `3.14 ~ 3.16` and compiled to a 15-line no-op stub otherwise) wraps `internal/pycore_*.h` includes in `#pragma clang diagnostic` ignoring `-Wunused-parameter`, `-Wzero-length-array`, `-Wflexible-array-extensions`, `-Wc99-extensions`, `-Wgnu-anonymous-struct`, and `-Wnested-anon-types` (required under `-pedantic-errors` because `internal/pycore_dict.h` transitively includes `internal/pycore_stackref.h`). CI enforces `nm -u` (`0` `Py*` / `_Py*` symbols in `v16_substrate`) and forbids direct inclusion of `internal/pycore_frame.h` / `internal/pycore_stackref.h` or any reference to `_PyInterpreterFrame` / `_PyStackRef` across `v16` sources.
