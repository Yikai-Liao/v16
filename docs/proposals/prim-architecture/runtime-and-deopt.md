# Synchronous Runtime Lifecycle, `code_slab` Layout, and `prim::resume_boxed` Deoptimization

This specification owns decisions **D2** (synchronous single-pass compilation & passive warmup), **D3** (16-shard `fn_meta`, type-stable `unit_header_pool`, immutable `dep_snapshot`, and 4-slot `sig_table`), **D4** (`2 MiB` `code_slab` layout & `8 B`/`11 B` exit stubs), and **D5** (`prim::resume_boxed` continuation, `span_guard` RAII, and `exc_range` exception delivery). See [README.md](README.md) for the naming charter and [prim-ir-and-abi.md](prim-ir-and-abi.md) for `<substrate/abi.hpp>`.

## 1. Four-State Function Lifecycle, Passive Warmup, and Monitoring Gate (D2)

V16 operates with zero background compiler threads, zero tiered bytecode-to-trace promotion, and zero active import hooks. Every Python function progresses monotonically through four lifecycle states:

| State | `vectorcall` Target | Heap Metadata | Entry / Transition Rule |
|---|---|---|---|
| **`COLD_UNSEEN`** | CPython `_PyFunction_Vectorcall` (`interp_vectorcall`) | **`0 B`** (`cold_reject_buckets[16]` atomic counter only) | `PyFunction_EVENT_CREATE` read-only scan of `co_code_adaptive` (never mutates `func` or `func->ob_refcnt` per `Include/cpython/funcobject.h:148`). Rejects `90%+` non-loop short leaves, generators/coroutines, `*args`/`**kwargs`, frame-introspection callees, `co_argcount > 255` (`V16_REJECT_LOCALS_OR_BC_TOO_BIG`), and closures (`co_nfreevars + co_ncellvars > 0`) with any caught-or-uncaught `MAY_RAISE` or `safepoint_poll` reachable after `has_side_effect == true` (`V16_REJECT_FRAME_INTROSPECTION`). Eligible candidates record non-owning `(uintptr_t)func` in a per-interpreter candidate set (erased on `PY_FUNCTION_EVENT_DESTROY` before attachment to prevent pointer-reuse ABA) |
| **`WARMING`** | 5-instruction `warming_vectorcall` | `fn_meta` allocated in 16-shard `stria::flat_map<uintptr_t, fn_meta*>` | Candidates coalesce into V16's unbounded per-interpreter ring and schedule at most **1** pending `v16_drain_candidates` slot (`drain_scheduled` CAS `0 -> 1`) via `_PyEval_AddPendingCall(..., 0)` (`Py_AddPendingCall` under `-DV16_PURE_PUBLIC_FALLBACK=1`). If external C code already holds CPython's pending queue 100% full (`pending_overflow = 1`), V16 retries scheduling on the next `PyFunction`/`PyDict`/`PyType` watcher event (such as `STORE_NAME`/`STORE_GLOBAL` after `def`), `warming`/`jit_vectorcall` entry, or `v16.*` API call (an anonymous `FunctionType` created during external queue saturation with zero subsequent watcher/JIT/API events stays safely on `interp_vectorcall` until such an event occurs). Calls `1 .. K-1` increment per-function hotness and tail-call `interp_vectorcall` so PEP 659 inline caches (`LOAD_ATTR_INSTANCE_VALUE`, `LOAD_ATTR_SLOT`, `BINARY_OP_*`) warm naturally |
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
    std::atomic<uint32_t> unit_epoch{0};         // Atomic monotone generation tag (race-free across header reuse)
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
        const uint32_t epoch = u->unit_epoch.load(std::memory_order_acquire);
        uint32_t count = u->pin_count.load(std::memory_order_relaxed);
        while (count != 0u) {
            if (u->pin_count.compare_exchange_weak(
                    count, count + 1u,
                    std::memory_order_acquire, std::memory_order_relaxed)) {
                if (slot.load(std::memory_order_acquire) == u &&
                    u->unit_epoch.load(std::memory_order_acquire) == epoch &&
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
- **Immutable `dep_snapshot` (`pinned_consts[]`)**: Because CPython's `_PyDict_NotifyEvent` (`Objects/dictobject.c:1886, 1956-1960`) fires *before* storing the new value and immediately `Py_DECREF`s `old_value`, V16 never caches mutable borrowed `PyObject*` pointers. Compile-time global and type folding acquires **owned strong references** via `PyDict_GetItemRef` (`PyDict_GetItemWithError + Py_XNewRef` on `3.12`; inside `Py_BEGIN_CRITICAL_SECTION(dict)` on `3.13t+`) and `Py_BEGIN_CRITICAL_SECTION(type)`, anchoring them in `compiled_unit::pinned_consts[]` (released only when `pin_count -> 0`) and re-checking slot identity + monotone `dep_epoch` under the publication lock. To prevent unrelated module-global writes (`COUNTER += 1`, caches) from demoting entire modules (`486x` cliff), `dep_snapshot` registers fine-grained **`(dict, key)` reverse-dependency buckets** for both present watched keys and **absent-in-`globals` lookups that resolved in `builtins`** (catching later `PyDict_EVENT_ADDED` shadowing), extracting immutable key bytes and acquiring any dict critical sections *outside* the watcher table lock (`dict -> leaf_lock` partial order). `compat.hpp` defines a non-hashing `read_unicode_cached_hash(key)` shim across all supported headers (`PyUnstable_Unicode_GET_CACHED_HASH(key)` on `PY_VERSION_HEX >= 0x030F0000`; `std::atomic_ref<const Py_hash_t>(reinterpret_cast<const PyASCIIObject*>(key)->hash).load(std::memory_order_relaxed)` on `3.13t`/`3.14t`; `reinterpret_cast<const PyASCIIObject*>(key)->hash` from public `cpython/unicodeobject.h` on `3.12 ~ 3.14` stock GIL). Inside `PyDict_WatchCallback(event, dict, key, new_val)`: (a) *before* taking the table lock, if `key == NULL`, `event` is `CLEARED`, `DEALLOCATED`, or `CLONED` (`Objects/dictobject.c:4265` passes `other_dict` as `key`), or `!PyUnicode_CheckExact(key)` / `!PyUnicode_IS_READY(key)` / `(hash = read_unicode_cached_hash(key)) == -1` (never calling `PyObject_Hash`), it falls back to whole-dict invalidation; otherwise it pre-reads `(hash, kind = PyUnicode_KIND(key), len = PyUnicode_GET_LENGTH(key), data = PyUnicode_DATA(key))`; and (b) the `(dict, key)` dependency table is guarded exclusively by a **non-detaching leaf spinlock (`std::atomic_flag`) — never `PyMutex_Lock`** (because `_PyDict_NotifyEvent` holds `Py_BEGIN_CRITICAL_SECTION(dict)`, and `PyMutex_Lock` contention parks with `detach=1 -> _PyCriticalSection_SuspendAll`, prematurely unlocking the mutating dict!), matching `(dict_id, hash, kind, len)` + `std::memcmp(data, entry.key_bytes, size_t(len) * kind) == 0` with **zero CPython C-API calls** under the leaf lock before setting `active_unit->detached = 1`, bumping `dep_epoch`, detaching `active_unit`, and resetting `sig_table` entries.
- **4-Slot `sig_table` (`sig_key -> unboxed_entry_ptrs[4]`) & `tuple_ret_abi`**:
  - Slots `0..2` store unboxed specialized entries keyed by [`sig_key`](prim-ir-and-abi.md#4-dual-language-standard-layout-binary-abi-cppincludesubstrateabihpp). **Every** specialized unboxed entry (`k == 1` scalar/`obj_ref` as well as `2 <= k <= 4` `tuple_ret_abi`) returns its status tag (`V16_STATUS_OK = 0`, `V16_STATUS_EXC = 1`, `V16_STATUS_DETACHED = 2`) in `w8` on ARM64 / `r9d` on SysV x86-64 and checks `if (V16_UNLIKELY(unit->detached))` at entry: when detached, it writes `V16_STATUS_DETACHED` into `w8`/`r9d` and `ret`s immediately without executing a single body instruction. At the caller's post-`call_direct` status branch (`cbnz w8, cold_call_exit` / `test r9d, r9d; jnz cold_call_exit`), **`cold_call_exit` strictly separates the two non-zero tags**:
    1. **`V16_STATUS_DETACHED` (`2` — callee body did not run)**: Enters `deopt_continue` with `fault_kind = V16_FAULT_NONE` at `call_prim_pc`, so `prim::resume_boxed` invokes the updated callee once via `PyObject_Vectorcall` with zero caller side-effect replay.
    2. **`V16_STATUS_EXC` (`1` — callee ran and raised an active Python exception)**: Enters `deopt_continue` with `fault_kind = V16_FAULT_CALLEE_EXC` at `call_prim_pc`, instructing `prim::resume_boxed` **not to re-invoke the callee** and instead immediately dispatch the already-raised `PyErr_Occurred()` exception at `call_prim_pc` (matching any enclosing `exc_ranges[]` `try/except` handler or synthesizing the caller's traceback frame at `loc(call_prim_pc)` with zero callee mutation replay).
    Live entries allocate 16-byte-aligned `frame_bytes >= 32` with a full top-of-frame `Unified64` prologue (`stp x29, x30, [sp, #-16]!; mov x29, sp; sub sp, sp, #(frame_bytes - 16)` on ARM64; `push rbp; mov rbp, rsp; sub rsp, #(frame_bytes - 16)` on x86-64, keeping `CFA = fp + 16` invariant and `[fp - UNIT_FRAME_OFFSET]` within `[sp, fp)`) and register their own `[code_start, code_end)` `pc_loc` range.
  - Slot `3` compiles a local `obj_ref` generic entry: any guard mismatch *before* `has_side_effect` tail-calls `interp_vectorcall` (or returns `V16_STATUS_DETACHED` on specialized entries), while post-`has_side_effect` blocks admit only concrete built-in operations, `PyObject_GenericGetAttr` descriptor-free reads (`_PyType_Lookup` `descr == NULL` plain `DICT_INLINE_VAL` or C `PyMemberDef` `SLOT_MEMBER` under `guard_epoch(tp_version_tag)`, because `_PyObject_GenericGetAttrWithDict` in `Objects/object.c:1925-1939` otherwise invokes `tp_descr_get`), inlined `@property` accessors (`tp_getattro == PyObject_GenericGetAttr` / `tp_setattro == PyObject_GenericSetAttr`) whose bodies are themselves proven callback-free/frame-pure, and **callback-free, unwatched inline attribute writes** (**zero CMODX live RX code patching**). Because `PyObject_GenericSetAttr` (`Objects/object.c:2049-2066`, `Objects/dictobject.c:7534-7559`) fires `PyDict_EVENT_MODIFIED` on watched materialized `obj.__dict__` dictionaries (`Objects/dictobject.c:7370-7403`) and internally decrements the replaced `old_val` (which could run `__del__`, weakref callbacks, or free-threaded `_Py_brc_queue_object` detached-bucket finalizers without the writer's `_PyInterpreterFrame` on `tstate->current_frame`), frameless post-effect blocks **never** invoke `PyObject_GenericSetAttr`: unboxed C `PyMemberDef` scalar slots write raw scalar bytes directly, while `PyObject*` slot writes (`DICT_INLINE_VAL` or `T_OBJECT_EX` `SLOT_MEMBER`) require a hoisted pre-effect guard (`has_prior_effect == false`, holding `val<locked_tok>` across the hoisted check and prior container mutation on `3.13t+` when `obj` is shared) verifying (a) for `DICT_INLINE_VAL`, `tp_setattro == PyObject_GenericSetAttr`, descriptor-free `_PyType_Lookup`, `PyDictValues::valid`, **and `_PyObject_GetManagedDict(obj) == NULL`** (guaranteeing no materialized or `PyDict_Watch`-observed `obj.__dict__` exists to miss `PyDict_EVENT_MODIFIED` or `ma_version_tag` updates), and (b) `old_val` is a non-null BRC-queue-free container-free atomic leaf built-in (`None`, `bool`, exact `int`, exact `float`, exact `str`, exact `bytes` — plus `_Py_IsImmortal(old_val) || old_val->ob_tid == _Py_ThreadId() || old_val->ob_tid == 0` on `3.13t+`), swapping `values[ix]` directly and releasing `old_val` via `decref_pmost` -> `decref_cabi`; if `obj.__dict__` is materialized or `old_val` is non-leaf / foreign-unmerged, the hoisted pre-effect guard delegates to `interp_vectorcall` *before* any prior side effect such as `list.append` runs, and unguarded post-effect `PyObject*` overwrites are rejected at compile time by `prim::verify_graph` Theorem 2.
  - **`tuple_ret_abi`**: Fixed-arity tuple returns (`2 <= k <= 4`) pass unboxed integer/bool/`obj_ref` slots in `x0..x3` (`rax, rdx, rcx, r8` on SysV x86-64) and floating-point slots in `d0..d3` (`xmm0..xmm3`) with status/deopt tag in `w8` (`r9d` on x86-64), achieving `0` `PyTuple_New` allocations across `call_direct` + `UNPACK_SEQUENCE k` pairs; `jit_vectorcall` boundary wrappers lazily box the tuple on return to CPython.
  - **Callee Pinning & `widened_cutpoint_mask`**: Acyclic `call_direct(caller -> callee)` holds `+1` `callee->pin_count` inside `caller->pinned_callees[]` for subpage lifetime safety **and** registers `caller_meta` in `callee_meta->direct_callers[]`: any `PY_FUNCTION_EVENT_MODIFY_CODE`, `MODIFY_DEFAULTS`, `MODIFY_KWDEFAULTS`, `DESTROY`, or dict/type watcher invalidation on `callee` transitively detaches all `direct_callers[]` (and trips `callee`'s entry `unit->detached` guard immediately, even for loop-free callees). Recursive SCCs dispatch via `fn_meta`'s atomic slot using `try_pin_unit`. `prim::resume_boxed` accumulates `out_steps` per cutpoint (`unit->cutpoint_resume_steps[cp_id] += steps`); crossing **`cutpoint_resume_steps[cp_id] > 48`** sets the corresponding bit in atomic `widened_cutpoint_mask` and CAS-claims `compiling_latch` on the next call (uniformly covering `while` loops, single-call long tails, and repeated short `for` loops without mid-loop `__int128` OSR or `for`-only `limit - idx` estimators; `recompile_epoch <= 2`).

## 3. `2 MiB` `code_slab` Layout, `8 B`/`11 B` Exit Stubs, and `TBZ` Relaxation (D4)

Each `2 MiB` `code_slab` (`MAP_JIT` + `pthread_jit_write_protect_np` on macOS `arm64`; `memfd` / anonymous strict `W -> RX` `mprotect` on Linux) places a shared **`256 B` (`4`-cache-line, up to `64` ARM64 instructions)** spill trampoline at offset `0` and subdivides the slab into `32 × 64 KiB` subpages:

- **Same-Subpage Hot/Cold Placement & ARM64 `TBZ` Relaxation**: Hot basic blocks and cold cutpoint stubs co-reside inside the same `<= 64 KiB` window (`B.cond` / `CBZ` `±1 MiB` single-instruction reach). Whenever a hot-to-cold displacement exceeds ARM64 `TBZ`/`TBNZ`'s signed 14-bit word range (`[-32768, +32764]` B), the emitter automatically relaxes the branch to `TST + B.cond` (`±1 MiB`) or inverted `TBZ + B` (`±128 MiB`).
- **Exact Cold Micro-Stub Encoding**: `reg_alloc` permanently reserves `x16` on ARM64 and `r10` on x86-64:
  - **ARM64 (`8 B`)**: `movz w16, #cutpoint_id` (`4 B`) + `b slab_deopt_trampoline` (`4 B`, `±128 MiB`).
  - **SysV x86-64 (`11 B`)**: `mov r10d, imm32` (`41 BA id32`, `6 B`) + `jmp rel32 slab_deopt_trampoline` (`E9 rel32`, `5 B`).
- **`256 B` Slab-Head Spill Trampoline**: Reads `compiled_unit*` from `[fp - UNIT_FRAME_OFFSET]`, spills all paired GPRs (`15` `stp`s on ARM64) and 128-bit SIMD registers (`16` `stp q`s) into a stack [`step_cursor`](prim-ir-and-abi.md#4-dual-language-standard-layout-binary-abi-cppincludesubstrateabihpp), copies static `cutpoint_desc.{active_cs_mask, active_span_mask}` into `cursor.{active_cs_mask, active_span_mask}`, sets `cursor.host_res_base = fp - HOST_RES_FRAME_OFFSET` (pointing to the frame block holding live `PyCriticalSection`/`PyCriticalSection2` and `Py_buffer[V16_MAX_STREAMS]` records), records `active_cutpoint_id` from `w16`/`r10d`, and calls `deopt_continue(&cursor)`.

## 4. `prim::resume_boxed` Continuation, `span_guard` RAII, and `exc_range` (D5)

1. **Strip-Prefix Relay & LIFO Resource Teardown**:
   - `deopt_continue` walks `cursor->active_cs_mask` in strict LIFO order and unlocks each slot in `cursor->host_res_base` whose runtime `cs_active[slot] != 0` (skipping slots that took the 3-tuple private-object lock-elision path, then clearing `cursor->active_cs_mask`), transfers `(cursor->host_res_base, &cursor->active_span_mask)` `Py_buffer` exports to a stack `span_guard` RAII guard inside `prim::resume_boxed` (clearing each bit on `#31 span_release` and guaranteeing **exact-once `PyBuffer_Release`** on remaining bits across exceptions, `V16_STEP_ABORT`, or setup `OOM`, blocking `Objects/bytearrayobject.c:99-133` mid-continuation resize), and materializes each active `virt_obj_id` singleton once via `cursor->virt_materialized_mask` (preserving `a is b`).
   - Mid-strip lane-`k` faults (`stream_kernel` `#32`) commit lanes `0 .. k-1` via `FindFirstTrue + StoreN(k)` and relay `(committed_idx = k, acc_slots)` directly to `bb_scalar_hdr` so `prim::resume_boxed` steps `k .. N-1` in boxed `PyObject*` space with zero side-effect replay.
2. **Intra-Function `exc_range` (`PyException_SetTraceback` + Live `f_locals` + OOM Context Chaining) & Uncaught Traceback Synthesis**:
   - **Unified `populate_synthetic_tb_frame(ts, orig_code, orig_globals, cursor, loc, exc)` Helper**: Both intra-function `exc_range` handlers and uncaught escaping exceptions share **one** traceback synthesis path for non-closure functions (`co_nfreevars == 0 && co_ncellvars == 0`) under `tls_suppress_fn_watcher = 1 .. 0`: it allocates `PyFrame_New(ts, orig_code, orig_globals, NULL)`, acquires an **owned strong reference** `locals = PyFrame_GetLocals(frame)` (strong `dict*` on `3.12` per `Doc/c-api/frame.rst:121-127`; strong `PyFrameLocalsProxy*` on `3.13+`), **copies all currently bound activation locals (`assigned_mask_lo` + `ext_assigned`) via `PyObject_SetItem(locals, varname, val)`** so in-function handlers reading `e.__traceback__.tb_frame.f_locals` observe every local bound before the fault, calls `PyFrame_LocalsToFast(frame, 1)` on `3.12`, **unconditionally `Py_DECREF(locals)`s on both success and error paths**, allocates `PyTraceBack_Type` at the exact faulting `(tb_lasti = loc.bc_offset, tb_lineno = loc.py_lineno)` (rather than `PyTraceBack_Here`'s entry `RESUME` offset), chains `tb->tb_next = (PyTracebackObject*)PyException_GetTraceback(exc)`, and calls `PyException_SetTraceback(exc, (PyObject*)tb)` + `Py_DECREF(tb)`.
   - **Caught `exc_range` Dispatch & OOM Failure Branch**: When a boxed primitive sets `PyErr_Occurred()` (or native `call_direct` enters with `V16_FAULT_CALLEE_EXC`), `prim::resume_boxed` looks up `prim_pc` in `compiled_unit::exc_ranges[]` (`co_exceptiontable`). On a match, it saves `prev = PyErr_GetHandledException(); exc = PyErr_GetRaisedException();` and runs `populate_synthetic_tb_frame`:
     - **Success**: Installs `PyErr_SetHandledException(exc)`, writes `exc` into `exc_val_slot`, and jumps to `handler_bb_id` (restoring `PyErr_SetHandledException(prev)` on handler exit).
     - **Allocation / Local-Boxing Failure**: Restores `PyErr_SetHandledException(prev)`, extracts `alloc_exc = PyErr_GetRaisedException()`, chains `PyException_SetContext(alloc_exc, exc)` (`Python/traceback.c:321-336` `_PyErr_ChainExceptions1`), restores `PyErr_SetRaisedException(alloc_exc)`, and re-dispatches `alloc_exc` (`MemoryError`) against `exc_ranges[]` — never entering an `except ZeroDivisionError:` handler with a mismatched exception.
   - **Closures (`co_nfreevars > 0 || co_ncellvars > 0`)**: Because admission restricts compiled closures (and closure inlining) strictly to bodies where **no caught-or-uncaught `MAY_RAISE` or `safepoint_poll`** is reachable after `has_side_effect == true`, any pre-side-effect fault or mid-loop `sys.settrace` attach clears transient state and delegates the call to `interp_vectorcall`, where stock CPython builds a genuine closure frame with real `CO_FAST_FREE`/`CO_FAST_CELL` cells, `f_code is fn.__code__`, and full captured `f_locals` across both caught and uncaught tracebacks.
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
| **`(dict, key)` Cached String Hash** | Public `PyASCIIObject::hash` (`cpython/unicodeobject.h`) | Public `PyASCIIObject::hash` (`std::atomic_ref` relaxed load on `3.13t`) | `PyASCIIObject::hash` (`3.14` / `3.14t`) · `PyUnstable_Unicode_GET_CACHED_HASH` (`3.15+`) | Public `PyASCIIObject::hash` (`< 3.15`) / `PyUnstable_Unicode_GET_CACHED_HASH` (`3.15+`) |
| **Synthetic Frame `f_locals` & `f_lineno`** | Owned `dict*` `PyFrame_GetLocals` + `PyFrame_LocalsToFast` + `Py_DECREF(locals)` + startup-verified `frame_f_lineno_offset` | Owned `PyFrameLocalsProxy*` `PyFrame_GetLocals` + `Py_DECREF(locals)` + startup-verified `frame_f_lineno_offset` | Owned `PyFrameLocalsProxy*` `PyFrame_GetLocals` + `Py_DECREF(locals)` + startup-verified `frame_f_lineno_offset` | Identical public C-API path (`Py_DECREF` on success & error; `PyFrame_GetLineNumber` sentinel check at init) |

`cpp/src/v16/cpython_core_island.cpp` (`SOLE_CORE_ISLAND` in [`policy.toml`](../../../policy.toml), enabled on `3.14 ~ 3.16` and compiled to a 15-line no-op stub otherwise) wraps `internal/pycore_*.h` includes in `#pragma clang diagnostic` ignoring `-Wunused-parameter`, `-Wzero-length-array`, `-Wflexible-array-extensions`, `-Wc99-extensions`, `-Wgnu-anonymous-struct`, and `-Wnested-anon-types` (required under `-pedantic-errors` because `internal/pycore_dict.h` transitively includes `internal/pycore_stackref.h`). CI enforces `nm -u` (`0` `Py*` / `_Py*` symbols in `v16_substrate`) and forbids direct inclusion of `internal/pycore_frame.h` / `internal/pycore_stackref.h` or any reference to `_PyInterpreterFrame` / `_PyStackRef` across `v16` sources.
