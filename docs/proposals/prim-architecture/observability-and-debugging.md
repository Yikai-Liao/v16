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

// The host owns the activation, live bindings and error state. No layout crosses this boundary.
struct resume_host;
enum class resume_status : uint8_t { returned, raised, aborted };
struct resume_result {
    resume_status status;
    uint64_t obj_ref; // Owned on return, zero on error or observer abort
};

// Continue from the first uncommitted event or dispatch an existing fault.
[[nodiscard]] resume_result resume_boxed(
    step_cursor* cursor,
    resume_host& host,
    const step_observer* observer = nullptr,
    uint64_t* out_steps = nullptr) noexcept;

} // namespace v16::prim
```

## 3. Dual-Track Native Stepping Without `Py_DEBUG` Frame Assertions (D9, D10)

1. **Pre-Entry Debugger Sessions (`pdb`, `debugpy`, `coverage.py`)**:
   - `jit_vectorcall` checks `ts->tracing > 0 || ts->c_tracefunc != NULL || ts->c_profilefunc != NULL || monitoring_active(interp, code)` and tail-calls `interp_vectorcall`. CPython allocates a genuine `_PyInterpreterFrame`, preserving `LINE`/`INSTRUCTION` events, `frame.f_locals` write-back, and `frame.f_lineno` jumps; clearing breakpoints restores native execution on the very next call.
2. **Mid-Loop Dynamic Attach (PEP 768 `sys.remote_exec`, `set_local_events`, `3.15t` cross-thread attach)**:
   - Check both local and global observation state under the build's synchronization rules. A pending-work flag alone cannot establish the event set. Honor changes at the first affected source event, including changes during pending work. If V16 cannot observe them in time or supply the live activation, reject the path before entry.
   - **Python callbacks** use the [D5 activation contract](runtime-and-deopt.md#one-activation-per-invocation). Even a PEP 669 `LINE` callback receiving only code and line can inspect its caller. Preserve CPython event order and callback errors. An attach must not fabricate an earlier call event. Test the callback transcript against the same CPython build, including writes, jumps, detach and re-entry.
   - **IR-only observation** can stay frameless when no Python callback can run. Do not use this mode to emulate `sys.settrace`, `sys.setprofile` or `sys.monitoring`. Apply D5 admission before native effects if later attach could require an unsupported activation.

**A position is not an event.** Several IR operations and local events can share a byte offset. Consecutive equal offsets do not imply a loop. Do not infer an executed jump from [block numbering](https://github.com/Yikai-Liao/v16/blob/e2343cbc40a13ee2544f18f867a128b70a7bec10/cpp/src/substrate/prim/resume_boxed.cpp#L818-L836) or a decreasing offset. Renumbering the graph while preserving source edges must leave the transcript unchanged. In line stepping, use the actual source transfer and its target position. Report one stop before the first applicable event of a new line or an executed same-line backward jump, skipping synthetic positions. Keep previously evaluated values across an observer stop. A split, reordered block, poll or cold return cannot invent an additional source event.

Compare [legacy tracing in 3.12](https://github.com/python/cpython/blob/v3.12.10/Python/legacy_tracing.c#L288-L327) and [3.15](https://github.com/python/cpython/blob/v3.15.2/Python/legacy_tracing.c#L371-L409) with the host's [monitoring events](https://docs.python.org/3.12/library/sys.monitoring.html#events) separately. Include a fused load, a taken and untaken same-line jump, a backward jump to a different line, a handler and a callback changing a local. A [PEP 626](https://peps.python.org/pep-0626/) line transcript is insufficient for instruction or exception callbacks.

**Localize a divergence by prefix.** Compare aligned observable events, including missing and extra events. Equality at one checkpoint can return after a transient mismatch. Equality of the entire prefix is monotone for two fixed transcripts. Only the latter supports binary search. Report capture and comparison work separately. Keep prefix comparison and sample-to-generation lookup in the offline Python tools. Use fresh deterministic inputs for replay or compare the captured sequences directly. Never re-run arbitrary user side effects to localize a fault.

## 4. Full-Stack Frame Pointers, Prologue/Epilogue-Exact Unwinding, and `sym_arena` Bridge (D11, D12)

### Unwind at the sampled instruction

Derive cold PC maps and unwind rows from final layout, after relaxation and placement. Share an unwind template only for identical frame transitions at matching relative offsets. Native publication owns registration and retirement. Retain signed source lines, checked byte offsets and a distinct no-source range for shared code when the owner is unknown. Cover every executable range including cold returns, a called trampoline, each epilogue and dedicated mappings. For SysV x86-64 with a conventional frame and no preceding stack change, the caller's CFA is `rsp+8` on entry, `rsp+16` after `push rbp`, `rbp+16` only after establishing the frame pointer and `rsp+8` after restoring it before `ret`. Track saved registers at their actual instructions. A call to a trampoline introduces its own return address. The current [single slab-wide rule](../../../cpp/src/substrate/runtime/code_pool.cpp) cannot describe all these states. Qualify each architecture separately.

For asynchronous capture avoid allocation and locks in the signal handler. A raw PC and an already walked stack cannot recover a caller that a frame-pointer walker skipped. Require usable register and stack evidence or identify incomplete samples. Test the interrupted PC separately from saved return addresses at range ends. For example the [offline exporter](../../../python/v16/_exporters.py) looks up a nonzero saved return address at the preceding byte. Never adjust the interrupted PC that way. Sample at every instruction boundary in a known call chain and compare the complete recovered stack, including prologue and exit paths.

### Code identity for a profile session

Keep file encoding and [LLDB integration](../../../python/v16/_lldb.py) offline. A profile session owns the lifetime information needed for its format. Tie publication and retirement to the existing code-pool protocol, with no instruction counters or work on every entry.

* **Open and close at defined boundaries.** Under one ordered protocol with publication, capture all live ranges, include later publications before execution and record retirement before reuse. Begin sampling only after coverage starts. Reject conflicting untimed sessions or share the same retention window. Stop and drain the sampler before ending coverage. Preserve a self-contained immutable snapshot for offline readers. On error, cancellation or fork, leave an explicit incomplete result and release resources once it is safe. A child must not inherit a live parent session or wait on an abandoned lock.
* **Untimed samples.** [gperftools](https://github.com/gperftools/gperftools/blob/gperftools-2.16/src/profiledata.cc#L244-L295) aggregates stacks. If two code generations share a PC, a count of one is consistent with either owner. Prohibit range reuse throughout the window, including subpages and dedicated mappings. Filter out ranges retired before the window. If uniqueness cannot be established, including prior foreign mappings in the same window, refuse attribution. Never pick the latest symbol. Once samples and maps are sealed, encoding does not need executable pages.
* **Timed data.** Capture code bytes while pinned or at publication. Key archived bytes by process instance, session and non-reused publication identity per entry. Addresses, lengths and clock readings can all repeat. The current `code_reader(address, size)` requires unique ranges or a reader bound to one record. Otherwise use a record-aware snapshot. Use half-open address and load-to-unload intervals on one clock. An indistinguishable timestamp tie needs ordering evidence or remains unresolved. For Linux [jitdump](https://github.com/torvalds/linux/blob/v6.12/tools/perf/Documentation/jitdump-specification.txt) preserve code indices. Record kind 1 is MOVE. Keep V16 unload records separate. Claim `perf inject -j` support only after testing [marker mapping discovery](https://github.com/torvalds/linux/blob/v6.12/tools/perf/util/jitdump.c#L734-L765) during capture and real injection.
* **Bound retention.** Budget quarantined mappings, names, PC maps, archived bytes and record counts, including the cost without profiling. Stop capture explicitly on exhaustion or missing mandatory metadata. Reject ID wrap before aliasing. The current [record copy](../../../cpp/src/substrate/runtime/sym_table.cpp) copies pointers into append-only storage. A shallow copy grants no reclamation right. Keep its published lifetime and charge a finite capacity while it exists. To reclaim that storage, migrate consumers through a versioned owning copy or a scoped snapshot before freeing anything. Never recycle data under an old reader.

**Acceptance.** Reuse the same address and length for different bytes and names before, during and after collection. Check an in-flight publish, last-pin retirement during session startup, equal timestamps, symbol allocation failure, oversize code, nested sampling and fork. Reject a missing range, wrong generation and silent truncation. Repeated profile-free compile/retire cycles must obey the declared memory budget.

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

`verify` and `force_cutpoint_sweep` follow the [same input and coverage rules](verification-and-benchmarks.md#13-continuation-acceptance). A comparison result alone cannot certify a native exit.

CLI entry points expose `uv run v16 [--warmup=8] [--profile[=~/.cache/v16/profiles]] [-m mod | script.py]` and `uv run python -m v16.debug {profile, pprof, jitdump, trace-prim, snapshot, bisect} ...`.

## 6. Zero-Heap `cold_reject_buckets[16]` and Tail-Amplification Attribution (D13)

Hot native code emits **`0` counter instructions**. Cold rejections increment per-interpreter `cold_reject_buckets[16]` without allocating `fn_meta`. At each cold exit attribute work to the unit generation, cutpoint and cause. For one measurement window report both `Δcutpoint_hits` and `Δresume_steps`. Their ratio `tail_amplification = Δresume_steps / Δcutpoint_hits` is mean boxed steps per exit, undefined with zero hits. A single 64-step tail and 64 one-step tails have the same total cost in steps and different means.

| Observed Signal | Underlying Mechanism Bottleneck | Architectural Action |
|---|---|---|
| Large cumulative boxed work | A costly suffix or frequent exits. Use the cause and mean to distinguish them | Apply [D3's eligibility rule](runtime-and-deopt.md#22-sharded-fn_meta-immutable-dep_snapshot-4-slot-sig_table-and-tuple_ret_abi) before recompiling |
| `rc_ops_survived / max(1, prim_nodes_final) > 0.15` | `borrow_kind` pin truncated across `safepoint_poll` or suspending call | Hoist loop-invariant attribute load to preheader as unboxed `val_rep` or guard uniquely-referenced private object (`ob_tid == self && ob_ref_local == 1 && ob_ref_shared == 0`) |
| `virt_commits_emitted > 0 && virt_allocs_elided == 0` | `alloc_virt` escaped on a non-cold edge | Sink `commit_virt` along dominator cold cutpoint edges |
| `strip_mode == V16_STRIP_MODE_HAZARD_SCALAR` | Non-integral byte stride (`stride % elem_size != 0`), unaligned base, shifted/mixed-width write overlap, `stride < 0` (`mv[::-1]`), non-unit write stride, or gather-index overflow routed at `stream_kernel` entry to byte-accurate `bb_scalar_hdr(0)` | Align buffer strides to integral `elem_size` multiples and separate aliased input/output spans to promote back to `FULL_SIMD` / `STRIDED_GATHER` |
| `spilled_vregs > 8` or `hot_code_bytes > 4096` | Register pressure or hot subpage I-cache footprint | Rematerialize constants/addresses and verify cold micro-stubs reside in the shared [`code_slab` exit section](runtime-and-deopt.md#3-2-mib-code_slab-layout-8-b11-b-exit-stubs-and-tbz-relaxation-d4) |
