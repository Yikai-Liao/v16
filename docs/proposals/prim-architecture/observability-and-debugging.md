# Zero-Tax Observability, Native Stepping, and Profiling Interfaces

This specification owns decisions **D8–D13**: signed `prim_loc`/`pc_loc` side tables, dual-track Python & `v16::prim` stepping, full-stack frame pointers + prologue/epilogue-exact unwinding, the `~90 Core SLOC` append-only `sym_arena` `sym_record` table, offline `pprof`/`JITDUMP`/LLDB tooling in `python/v16/`, and `cold_reject_buckets[16]` + tail-amplification attribution. See [README.md](README.md) for the naming charter and [runtime-and-deopt.md](runtime-and-deopt.md) for `code_slab` and `prim::resume_boxed` execution.

## 1. Zero-Leak Diagnostics ABI (`cpp/include/substrate/debug.hpp`) (D8, D12, D13)

`<substrate/debug.hpp>` keeps [`prim_node` and `step_cursor`](prim-ir-and-abi.md) untouched, carries zero `<Python.h>` or OS headers, and compiles cleanly under both `clang -std=c11` and `clang++ -std=c++20` with `-Wall -Wextra -Werror -pedantic-errors`:

```c
// SPDX-License-Identifier: MIT
#ifndef V16_SUBSTRATE_DEBUG_H
#define V16_SUBSTRATE_DEBUG_H

#include <stddef.h>
#include <stdint.h>
#include "substrate/abi.hpp"

#ifdef __cplusplus
extern "C" {
#endif

#define V16_NO_LINE (-1)

typedef struct v16_prim_loc {
    uint32_t bc_offset;
    int32_t  py_lineno; // V16_NO_LINE (-1) encodes PEP 626 synthetic/no-line nodes
} v16_prim_loc;
V16_STATIC_ASSERT(sizeof(v16_prim_loc) == 8, "v16_prim_loc must remain 8 bytes");

typedef struct v16_pc_loc {
    uint32_t code_offset;
    uint32_t prim_idx;
} v16_pc_loc;
V16_STATIC_ASSERT(sizeof(v16_pc_loc) == 8, "v16_pc_loc must remain 8 bytes");

typedef struct v16_sym_record {
    uint64_t            start_pc;
    uint64_t            end_pc;
    uint64_t            load_mono_ns;
    uint64_t            unload_mono_ns;
    const char         *qualname;
    const char         *filename;
    const v16_pc_loc   *pc_locs;
    const v16_prim_loc *prim_locs;
    uint32_t            pc_loc_count;
    uint32_t            prim_loc_count;
    uint32_t            epilogue_offset;
    uint16_t            prologue_bytes;
    uint16_t            epilogue_bytes;
} v16_sym_record;

typedef enum v16_reject_reason {
    V16_REJECT_NONE                  = 0,
    V16_REJECT_WARMUP_PENDING        = 1,
    V16_REJECT_GENERATOR_OR_CORO     = 2,
    V16_REJECT_VARARGS_OR_KW         = 3,
    V16_REJECT_FRAME_INTROSPECTION   = 4,
    V16_REJECT_NON_INDEXABLE_ITER    = 5,
    V16_REJECT_UNINLINED_LOOP_CALL   = 6,
    V16_REJECT_STREAM_LIMIT_EXCEEDED = 7,
    V16_REJECT_LOCALS_OR_BC_TOO_BIG  = 8,
    V16_REJECT_UNSUPPORTED_OPCODE    = 9,
    V16_REJECT_EPOCH_THRASH_DEMOTED  = 10
} v16_reject_reason;

typedef enum v16_strip_mode {
    V16_STRIP_MODE_NONE          = 0,
    V16_STRIP_MODE_FULL_SIMD     = 1,
    V16_STRIP_MODE_INPLACE_SIMD   = 2,
    V16_STRIP_MODE_HAZARD_SCALAR  = 3,
    V16_STRIP_MODE_STRIDED_GATHER = 4
} v16_strip_mode;

typedef struct v16_compile_metrics {
    uint32_t compile_ns;
    uint16_t prim_nodes_initial;
    uint16_t prim_nodes_final;
    uint16_t rc_ops_elided;
    uint16_t rc_ops_survived;
    uint16_t virt_allocs_elided;
    uint16_t virt_commits_emitted;
    uint16_t guards_hoisted_licm;
    uint16_t guards_in_loop;
    uint16_t hot_code_bytes;
    uint16_t cold_code_bytes;
    uint16_t frame_bytes;
    uint16_t pc_loc_count;
    uint8_t  spilled_vregs;
    uint8_t  strip_mode;
    uint8_t  cutpoint_count;
    uint8_t  recompile_epoch;
} v16_compile_metrics;
V16_STATIC_ASSERT(sizeof(v16_compile_metrics) == 32, "v16_compile_metrics must be 32 bytes");

typedef enum v16_step_verdict {
    V16_STEP_CONTINUE = 0,
    V16_STEP_ABORT    = 1
} v16_step_verdict;

typedef enum v16_step_granularity {
    V16_STEP_LINE_CHANGE = 0, // Source line change OR executed backward loop edge (skips V16_NO_LINE)
    V16_STEP_EVERY_PRIM  = 1
} v16_step_granularity;

typedef struct v16_step_observer {
    void              *ctx;
    uint8_t            granularity;
    uint8_t            pad_u8[7];
    v16_step_verdict (*on_step)(void *ctx,
                                uint32_t prim_pc,
                                uint8_t prim_op,
                                v16_prim_loc loc,
                                const v16_step_cursor *cursor);
} v16_step_observer;

size_t v16_copy_sym_records(v16_sym_record *out_buf, size_t max_count);

#ifdef __cplusplus
} // extern "C"

namespace v16::prim {
using prim_loc        = ::v16_prim_loc;
using pc_loc          = ::v16_pc_loc;
using reject_reason    = ::v16_reject_reason;
using strip_mode       = ::v16_strip_mode;
using compile_metrics  = ::v16_compile_metrics;
using step_verdict     = ::v16_step_verdict;
using step_granularity = ::v16_step_granularity;
using step_observer    = ::v16_step_observer;
} // namespace v16::prim

namespace v16::substrate {
using sym_record = ::v16_sym_record;
} // namespace v16::substrate
#endif
#endif // V16_SUBSTRATE_DEBUG_H
```

## 2. C++20 Graph Verifier and Stepper Contract (`cpp/include/substrate/prim/stepper.hpp`) (D10)

```cpp
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include "substrate/abi.hpp"
#include "substrate/debug.hpp"

namespace v16::prim {

struct prim_graph;

struct verify_diag {
    uint32_t bad_node_id;
    uint16_t rule_code;
    uint16_t aux;
};

// Mandatory O(N) pre-codegen static theorem checker for ownership, borrow_kind, side-effect closure, and exit_ok monotonicity.
[[nodiscard]] bool verify_graph(const prim_graph& graph,
                                verify_diag* out_diag) noexcept;

// Single-pass boxed continuation stepper; observer == nullptr incurs zero per-prim branch tax.
uint64_t resume_boxed(step_cursor* cursor,
                      const void* host_ctx,
                      const step_observer* observer = nullptr,
                      uint64_t* out_steps = nullptr) noexcept;

} // namespace v16::prim
```

## 3. Dual-Track Native Stepping Without `Py_DEBUG` Frame Assertions (D9, D10)

1. **Pre-Entry Debugger Sessions (`pdb`, `debugpy`, `coverage.py`)**:
   - `jit_vectorcall` checks `ts->tracing > 0 || ts->c_tracefunc != NULL || ts->c_profilefunc != NULL || monitoring_active(interp, code)` and tail-calls `interp_vectorcall`. CPython allocates a genuine `_PyInterpreterFrame`, preserving `LINE`/`INSTRUCTION` events, `frame.f_locals` write-back, and `frame.f_lineno` jumps; clearing breakpoints restores native execution on the very next call.
2. **Mid-Loop Dynamic Attach (PEP 768 `sys.remote_exec`, `set_local_events`, `3.15t` cross-thread attach)**:
   - Because `sys.monitoring.set_local_events` updates `code->_co_monitoring` without modifying `tstate->eval_breaker`, `safepoint_poll` checks both `eval_breaker != clean_eval_breaker` and local `_co_monitoring` bits (re-checking after `_Py_HandlePending`). When armed, it cuts out to `prim::resume_boxed` with `step_observer{.granularity = V16_STEP_LINE_CHANGE}`, which fires `on_step` whenever `loc.py_lineno != V16_NO_LINE` **and** either `loc.py_lineno != prev_lineno` **or** execution traverses a backward CFG/bytecode jump (`target_bb <= current_bb` / `loc.bc_offset <= prev_bc_offset`), matching `Python/legacy_tracing.c:367-409` (`sys_trace_jump_func`) on single-line loops.
   - **Frameless PEP 669 `LINE` tools (`ts->c_tracefunc == NULL`)**: Invokes `(orig_code, loc.py_lineno)` directly for `loc.py_lineno >= 0` (`0` `PyFrameObject` allocations, skipping `V16_NO_LINE == -1`).
   - **Legacy `sys.settrace` (`ts->c_tracefunc != NULL`)**: Never calls `_PyMonitoring_FireLineEvent` without a live `_PyInterpreterFrame` (which triggers `assert(args[0] == _PyFrame_GetCode(frame->f_frame))` `SIGABRT` in `Python/legacy_tracing.c:357-363` under `Py_DEBUG`). Instead, at `_v16` module startup, `manifest.cpp` resolves and self-tests `frame_f_lineno_offset` on a scratch `PyFrame_New` object using only public C-API (`-UPy_BUILD_CORE`, zero `internal/pycore_frame.h` / `_PyInterpreterFrame`): setting `f_trace` to locate the adjacent `int f_lineno` field (`sizeof(PyObject) + 3 * sizeof(void*)` across `3.12 ~ 3.16t`), writing a sentinel line number, verifying both `PyFrame_GetLineNumber(scratch) == sentinel` and `PyObject_GetAttrString((PyObject*)scratch, "f_lineno") == sentinel`, and restoring `0` (failing closed to `frame_f_lineno_offset = 0` on unknown future ABIs). For non-closures (`co_nfreevars == 0 && co_ncellvars == 0`) under `tls_suppress_fn_watcher = 1 .. 0`, `deopt_bridge.cpp` lazily allocates the invocation's single shared `activation_frame` via `PyFrame_New(ts, orig_code, orig_globals, NULL)` (reused across any subsequent trace events and caught/uncaught tracebacks in that invocation) and, around each callback, writes `loc.py_lineno` into `*frame_f_lineno_ptr(frame)` *before* invoking `ts->c_tracefunc` and resets `*frame_f_lineno_ptr(frame) = 0` on return (matching `Python/legacy_tracing.c:331-336` so callbacks gating edits on `frame.f_lineno == body_line` observe the exact active loop-body line rather than `PyFrame_New`'s entry offset), while syncing live locals bidirectionally (supporting arbitrary debugger `frame.f_locals[k] = new_val` type mutations inside one-way `prim::resume_boxed`: on `3.13+`, `PyObject_SetItem` into owned `proxy = PyFrame_GetLocals(frame)` before callback and `PyObject_GetItem` write-back into `cursor` boxed slots before `Py_DECREF(proxy)`; on `3.12`, seed owned `dict* = PyFrame_GetLocals(frame)` + `PyFrame_LocalsToFast(frame, 0)`, invoke callback, read back directly from that retained `dict*` without re-triggering `frame.f_locals` `FastToLocals`, call `PyFrame_LocalsToFast(frame, 0)`, and `Py_DECREF(dict)`). It emits `PyTrace_CALL` once on first synthetic frame creation to initialize `frame->f_trace` (`Python/sysmodule.c:1106`), emits `PyTrace_LINE` on every line change or same-line backward loop edge, and emits `PyTrace_RETURN` / `PyTrace_EXCEPTION` on exit (`+ PyTrace_C_CALL` / `PyTrace_C_RETURN` if `c_profilefunc` attached mid-loop). Compiled pre-`has_side_effect` closures delegate mid-loop `c_tracefunc` attach cleanly to `interp_vectorcall` (see [runtime-and-deopt.md](runtime-and-deopt.md#4-primresume_boxed-continuation-span_guard-raii-and-exc_range-d5)).

## 4. Full-Stack Frame Pointers, Prologue/Epilogue-Exact Unwinding, and `sym_arena` Bridge (D11, D12)

V16 omits C++ in-memory Mach-O, ELF, DWARF `.debug_line`, and `pprof` protobuf serializers (`~90 Core C++ SLOC` total in `v16_substrate`):

- **Async-Signal-Safe & Prologue/Epilogue-Exact Unwinding**: `CMakeLists.txt` enforces `-fno-omit-frame-pointer -mno-omit-leaf-frame-pointer` across `v16_substrate` and `_v16`, every cross-frame C/C++ helper is `noexcept`, and every emitted entry uses a fixed-length canonical top-of-frame prologue (`stp x29, x30, [sp, #-16]!; mov x29, sp` = `8 B` on ARM64; `push rbp; mov rbp, rsp` = `4 B` on x86-64) and canonical epilogue (`ldp x29, x30, [sp], #16; ret` = `8 B` on ARM64; `pop rbp; ret` = `2 B` on x86-64). For DWARF unwinders (LLDB / `libunwind`), pre-allocated per-subpage `.eh_frame` FDE templates encode exact `DW_CFA_def_cfa_offset` / `DW_CFA_offset` transitions across the 2-instruction prologue, `CFA = fp + 16` across the body and shared slab-head exit trampoline ([size owner](runtime-and-deopt.md#3-2-mib-code_slab-layout-8-b11-b-exit-stubs-and-tbz-relaxation-d4)), and `DW_CFA_restore_state` across the epilogue `ret`. For async-signal FP walkers (`gperftools` `generic_fp`, `perf --call-graph fp`), `export_pprof` checks `pc - record.start_pc` against `record.prologue_bytes` and `record.epilogue_offset` (where `fp` still belongs to the caller) so samples at entry or `ret` never skip the immediate caller frame.
- **Append-Only `sym_arena` `sym_record` Table & `CPUPROFILE` Subpage Quarantine**: Symbol strings (`qualname`, `filename`) and `pc_locs`/`prim_locs` arrays are copied into an append-only `sym_arena` independent of `compiled_unit` lifetime, and `v16_copy_sym_records` copies snapshots out by value under `sym_mutex` (never called from `SIGPROF` signal handlers, eliminating dangling pointers and C++20 non-atomic Seqlock UB). Reclaiming a `64 KiB` subpage stamps `unload_mono_ns = clock_monotonic_ns()` for `CLOCK_MONOTONIC` Linux `JITDUMP`; because `gperftools` raw `.prof` aggregates PC counts without sample timestamps, active `v16.debug.profile(cpu_prof=True)` sessions hold retired subpages in a deferred-reclaim list until `export_pprof` finishes so `PC -> function` remains strictly 1-to-1.
- **Offline `python/v16/` Exporters & LLDB Bridge (`0` Core C++ SLOC)**: All profile outputs default to `~/.cache/v16/profiles/`. `python/v16/debug.py` translates `gperftools` `CPUPROFILE`/`HEAPPROFILE` raw PC traces into two-layer `pprof` `profile.pb.gz` (`py::<qualname>` + optional inline `v16::prim::<op>`) and Linux `perf inject -j` `CLOCK_MONOTONIC` `JITDUMP` files. `python/v16/_lldb.py` (`~40` Python lines) registers `v16-bt` and `v16-dis [pc]` inside LLDB without global `__jit_debug_register_code` stop-the-world pauses.

## 5. Python Public Control & `v16.debug` Interfaces (`python/v16/`)

```python
from __future__ import annotations

import os
import pathlib
from collections.abc import Callable, Sequence
from typing import Any, ContextManager, Literal


class ProfileSession: ...


# 1. Top-level runtime control and differential verification (python/v16/__init__.py)
def enable(*, warmup: int = 8) -> None: ...
def disable() -> None: ...
def is_enabled() -> bool: ...
def disabled() -> ContextManager[None]: ...
def inspect(fn: Callable[..., Any]) -> dict[str, Any]: ...
def stats() -> dict[str, Any]: ...  # unit_allocs, unit_reclaims, live_units, cold_reject_buckets, total_resume_steps
def verify(
    fn: Callable[..., Any],
    sample_args: Sequence[Any] = (),
    *,
    runs: int = 6,
    thorough: bool = False,
) -> dict[str, Any]: ...


# 2. Zero-tax profiling, pprof / JITDUMP export, IR stepping, and race testing (python/v16/debug.py)
def profile(
    out_dir: str | os.PathLike[str] = "~/.cache/v16/profiles",
    *,
    cpu_prof: bool = False,
    heap_prof: bool = False,
    jitdump: bool = False,
) -> ContextManager[ProfileSession]: ...


def export_pprof(
    raw_prof_path: str | os.PathLike[str],
    out_pb_gz_path: str | os.PathLike[str] | None = None,
    *,
    granularity: Literal["line", "prim"] = "line",
) -> pathlib.Path: ...


def export_jitdump(out_dump_path: str | os.PathLike[str] | None = None) -> pathlib.Path: ...


def trace_prim(
    fn: Callable[..., Any],
    sample_args: Sequence[Any] = (),
    *,
    break_prim: int | None = None,
    verify_diff: bool = True,
) -> dict[str, Any]: ...


def snapshot(fn: Callable[..., Any], sample_args: Sequence[Any] = ()) -> dict[str, Any]: ...
def dry_run(
    fn: Callable[..., Any],
    sample_args: Sequence[Any] = (),
    arch: Literal["arm64", "x86_64"] = "arm64",
) -> dict[str, Any]: ...
def bisect_command(cmd: Sequence[str]) -> dict[str, Any]: ...


def force_cutpoint_sweep(
    fn: Callable[..., Any],
    sample_args: Sequence[Any] = (),
    *,
    step_ordinals: Sequence[int] = (0, 1, 131),
) -> dict[str, Any]: ...


def set_allocator_mode(mode: Literal["normal", "quarantine_poison"]) -> None: ...
def race_pause_scope(*, pause_us: int = 50, site_mask: int = -1) -> ContextManager[None]: ...
```

CLI entry points expose `uv run v16 [--warmup=8] [--profile[=~/.cache/v16/profiles]] [-m mod | script.py]` and `uv run python -m v16.debug {profile, pprof, jitdump, trace-prim, snapshot, bisect} ...`.

## 6. Zero-Heap `cold_reject_buckets[16]` and Tail-Amplification Attribution (D13)

Hot native code emits **`0` counter instructions**, and cold-rejected functions allocate **`0 B` of `fn_meta`** (incrementing per-interpreter `std::atomic<uint32_t> cold_reject_buckets[16]`):

| Observed Signal | Underlying Mechanism Bottleneck | Architectural Action |
|---|---|---|
| `cutpoint_resume_steps[cp_id] > 48` (high `tail_amplification = resume_steps / cutpoint_hits`) | Guard exit ran significant work inside `prim::resume_boxed` (single long tail or repeated short loops) | Automatically sets `widened_cutpoint_mask` bit (`i64 -> exact_acc`) for next-call recompilation, or demotes after `recompile_epoch == 2` |
| `rc_ops_survived / max(1, prim_nodes_final) > 0.15` | `borrow_kind` pin truncated across `safepoint_poll` or suspending call | Hoist loop-invariant attribute load to preheader as unboxed `val_rep` or guard uniquely-referenced private object (`ob_tid == self && ob_ref_local == 1 && ob_ref_shared == 0`) |
| `virt_commits_emitted > 0 && virt_allocs_elided == 0` | `alloc_virt` escaped on a non-cold edge | Sink `commit_virt` along dominator cold cutpoint edges |
| `strip_mode == V16_STRIP_MODE_HAZARD_SCALAR` | Non-integral byte stride (`stride % elem_size != 0`), unaligned base, shifted/mixed-width write overlap, `stride < 0` (`mv[::-1]`), non-unit write stride, or gather-index overflow routed at `stream_kernel` entry to byte-accurate `bb_scalar_hdr(0)` | Align buffer strides to integral `elem_size` multiples and separate aliased input/output spans to promote back to `FULL_SIMD` / `STRIDED_GATHER` |
| `spilled_vregs > 8` or `hot_code_bytes > 4096` | Register pressure or hot subpage I-cache footprint | Rematerialize constants/addresses and verify cold micro-stubs reside in the shared [`code_slab` exit section](runtime-and-deopt.md#3-2-mib-code_slab-layout-8-b11-b-exit-stubs-and-tbz-relaxation-d4) |
