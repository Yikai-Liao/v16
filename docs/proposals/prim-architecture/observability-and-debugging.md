# Zero-Tax Observability, Native Stepping, and Profiling Interfaces

This specification owns decisions **D8–D13**: signed `prim_loc`/`pc_loc` side tables, dual-track Python & `v16::prim` stepping, full-stack frame pointers + prologue/epilogue-exact unwinding, the `~90 Core SLOC` append-only `sym_arena` `sym_record` table, offline `pprof`/`JITDUMP`/LLDB tooling in `python/v16/`, and `cold_reject_buckets[16]` + tail-amplification attribution. See [README.md](README.md) for the naming charter and [runtime-and-deopt.md](runtime-and-deopt.md) for `code_slab` and `prim::resume_boxed` execution.

## 1. Zero-Leak Diagnostics ABI (`cpp/include/substrate/debug.hpp`) (D8, D12, D13)

[`debug.hpp`](../../../cpp/include/substrate/debug.hpp) owns the diagnostic layout and observer declarations. Preserve the C11 and C++20 interface without CPython or OS headers. A signed `py_lineno` represents synthetic PEP 626 locations with `V16_NO_LINE`. In line mode stop on line changes and executed backward edges, skipping synthetic locations.

The [proposed internal ABI](prim-ir-and-abi.md#4-dual-language-standard-layout-binary-abi-cppincludesubstrateabihpp) changes only these diagnostic fields and their layout check.

```diff
--- a/cpp/include/substrate/debug.hpp
+++ b/cpp/include/substrate/debug.hpp
@@ -66,0 +67 @@
+    uint32_t frame_bytes;
@@ -77 +77,0 @@
-    uint16_t frame_bytes;
@@ -79 +79,2 @@
-    uint8_t  spilled_vregs;
+    uint16_t spilled_vregs;
+    uint16_t cutpoint_count;
@@ -81 +81,0 @@
-    uint8_t  cutpoint_count;
@@ -84 +84 @@
-V16_STATIC_ASSERT(sizeof(v16_compile_metrics) == 32, "v16_compile_metrics must be 32 bytes");
+V16_STATIC_ASSERT(sizeof(v16_compile_metrics) == 36, "v16_compile_metrics must be 36 bytes");
```

## 2. C++20 Graph Verifier and Stepper Contract (`cpp/include/substrate/prim/stepper.hpp`) (D10)

Use the [stepper header](https://github.com/Yikai-Liao/v16/blob/e2343cbc40a13ee2544f18f867a128b70a7bec10/cpp/include/substrate/prim/stepper.hpp#L77-L131) as the declaration authority. Verify the optimized graph against its immutable source and the selected runtime's threading contract. Reject an invalid graph before emission. Start recovery from the explicit cutpoint, cursor and invocation context. The host owns the activation, live bindings and exception state. Keep CPython layouts out of the substrate.

| Result | Obligation at the cold caller |
|---|---|
| `returned` | Consume one owned host result. |
| `raised` | Propagate the actual pending exception. Never replay the operation. |
| `aborted` | Terminate the diagnostic run and clean up its live state. |
| `at_block` | Accept the prepared unit-local block transfer and its resources. |

Only `returned` carries an object. Only `at_block` carries a destination. Zero unused result fields and check the tag before interpreting either field. Block zero is a valid ID.

Only [D5](runtime-and-deopt.md#return-to-a-native-block) may return `at_block`. The invocation context binds the allowed destinations. Check offsets and calling convention on each ABI. The private stepper result is distinct from a compiled function result. An IR-only stepping session continues in the stepper and cannot transfer to unobserved code.

## 3. Dual-Track Native Stepping Without `Py_DEBUG` Frame Assertions (D9, D10)

1. **Pre-Entry Debugger Sessions (`pdb`, `debugpy`, `coverage.py`)**:
   - `jit_vectorcall` checks `ts->tracing > 0 || ts->c_tracefunc != NULL || ts->c_profilefunc != NULL || monitoring_active(interp, code)` and tail-calls `interp_vectorcall`. CPython allocates a genuine `_PyInterpreterFrame`, preserving `LINE`/`INSTRUCTION` events, `frame.f_locals` write-back, and `frame.f_lineno` jumps; recheck eligibility on the first call after clearing breakpoints.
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

Count cutpoints and spills past 255 and frames past 65,535 bytes. On Linux x86-64 with [the full unit header at `7fa0a66`](https://github.com/Yikai-Liao/v16/blob/7fa0a663edeb57a640497ed27d14ed9b17c6552b/cpp/include/substrate/runtime/code_pool.hpp#L39-L55), metrics start at offset 28. Growing them from 32 to 36 bytes uses the padding **before** `entry_ptrs` at offset 64. The full header stays at 120 bytes. Check every target. Exercise each encoding boundary and reject incompatible readers.

Separate hot and cold sizes at layout. The [current initialization](https://github.com/Yikai-Liao/v16/blob/7fa0a663edeb57a640497ed27d14ed9b17c6552b/cpp/src/substrate/runtime/code_pool.cpp#L944-L947) caps the total at `UINT16_MAX` in the hot field. That cannot measure a copy moved into a cold exit. Keep exact totals and check field ranges before packing. An unrepresentable measurement must never silently become evidence for a gate or a specialization.

Hot native code emits **`0` counter instructions**. Cold rejections increment per-interpreter `cold_reject_buckets[16]` without allocating `fn_meta`. At each cold exit attribute work to the unit generation, cutpoint and cause. Report `Δcutpoint_hits` and `Δresume_steps`. Compute `tail_amplification` over matched, closed exit intervals only. Divide their boxed steps by their exit count, undefined for zero exits. Include an immediate transfer with zero steps. End an interval at re-entry, termination, suspension or transfer of control to stock. Keep generic prefixes, nested callees, unclosed intervals and freely executing stock suffixes separate. Raw deltas give this mean only if they cover exactly the same intervals. In untimed runs distinguish a local join, a successful transfer to a selected block, a declined transfer with its failed premise and a terminal exit. A single 64-step tail and 64 one-step tails have the same step count and different means.

| Observed Signal | Underlying Mechanism Bottleneck | Architectural Action |
|---|---|---|
| Large cumulative boxed work | A costly suffix or frequent exits. Use the cause and mean to distinguish them | Apply [D3's eligibility rule](runtime-and-deopt.md#22-sharded-fn_meta-immutable-dep_snapshot-4-slot-sig_table-and-tuple_ret_abi) before recompiling |
| `rc_ops_survived / max(1, prim_nodes_final) > 0.15` | Borrow ends at a poll or suspending call | Test whether an invariant scalar or a [proved private object](prim-ir-and-abi.md#ownership-across-edges) can span the interval |
| `virt_commits_emitted > 0 && virt_allocs_elided == 0` | `alloc_virt` escaped on a non-cold edge | Sink `commit_virt` along dominator cold cutpoint edges |
| `strip_mode == V16_STRIP_MODE_HAZARD_SCALAR` | A valid direct view lacks a proved vector schedule | Check [the access proof and actual read group](prim-ir-and-abi.md#strip-legality-and-recovery) before changing the width or layout |
| `spilled_vregs > 8` or `hot_code_bytes > 4096` | Register pressure or hot subpage I-cache footprint | Rematerialize constants/addresses and verify cold micro-stubs reside in the shared [`code_slab` exit section](runtime-and-deopt.md#3-2-mib-code_slab-layout-8-b11-b-exit-stubs-and-tbz-relaxation-d4) |

### Where execution went

Measure from **all requested work**, including invocations that never reach `jit_vectorcall`. A 100% success rate over entered functions can hide zero coverage of the actual workload. Use a separate conformance run to map source operations to their execution paths. Match occurrences by activation, source location and dynamic order. Count each performed event once, including handlers and fused operations. Keep nested activations separate. Preserve an explicit unknown count for missing correspondence. Do not turn skipped or unmapped work into native coverage.

| Question | Evidence in the diagnostic run |
|---|---|
| Was there an entry opportunity? | Stock-only calls, missing attachment, cold rejection, warmup, compile refusal, monitoring, unsupported activation and actual entries by build. Include callers outside the registry. |
| How much ran natively? | Partition matched source work into specialized native execution, host operations called from native code, boxed graph steps and stock execution. Attribute the caller's call once and count the callee's own work separately. Show unknowns. |
| Where did the loss stop? | For each miss record the first eligible selected destination and actual return, declined conditions, work before return, longest residual gap and termination. Distinguish invalidation from input variability. Include work beyond the innermost loop. |
| Was it worthwhile? | Pair uninstrumented stock and candidate runs from the same start, including setup, discarded compilation, calls, invalidation and retirement. Report absolute workload time, latency distribution, code and metadata bytes and host traffic. |

Use existing offline stepping and forced observations. A stock trace with monitoring enabled can itself change routing. Validate alignment independently and mark observer-sensitive cases unknown when an equivalent run is unavailable. No production per-operation counters. Operation counts cannot estimate time in a C extension, off-CPU wait or the value of a speedup.

### What exit feedback can tell us

Ten notifications from the same guard are consistent with ten consecutive failures and with ten failures separated by a million successes. Cold records alone cannot distinguish the two. A policy seeing identical records has the same evidence for both. In particular, a small `tail_amplification` can coexist with a costly transfer on every operation.

* **Use only the observations needed for a decision.** Reuse per-cutpoint counts and causes. Keep the last accepted destination in an activation-owned slot that survives the cold return, valid only for that generation. The first exit may have no preceding transfer. Never retain a pointer to a returned stepper frame. On the next exit associate it with the actual site and cause. A repeat can nominate a local alternative for [D3](runtime-and-deopt.md#repeated-transitions). Keep this bounded, for example with one last pair and a saturating repeat count. Keep nested activations independent. Clear on termination or generation change. Charge the storage to the frame budget. No Python references, exit-by-entry matrix, hot back-edge increment or shared write per successful native operation.
* **Distinguish what was observed.** Attempts and refusals measured at the boxed entrance describe that entrance only. Classify an immediate return to the same failed guard only with proof that no productive work or cycle could intervene. A repeated pair alone supplies neither that proof nor a failure rate. Exclude forced observations and invalidation from specialization feedback. Count any ambiguous case separately.
* **Decide profitability separately.** Compare the whole plan with stock CPython and the same plan with that boundary removed. Include warmup, entry, spills, owned references, boxed steps, lost host specialization and exit costs. Use separate matched runs for actual rates and paired timing. Never replay production effects to obtain a denominator. Without a calibrated benefit keep the simpler plan. Sparse evidence alone cannot justify whole-function demotion.

**Scope of an optimality claim.** [D13's cost proof](region-selection.md) distinguishes earliest legal return from lowest cost. Before calling any selection optimal, name the alternatives, observation rules, budget and cost bounds. Supply a feasible winner and a matching lower bound covering every competitor. Without equality report the gap, or unknown if no valid bound exists. Keep the certificate offline.

### Which exits can be avoided?

**Re-entry changes the optimization problem.** In the [rejoining design](runtime-and-deopt.md#return-to-the-same-loop) split a fixed execution at every independently admissible header. One incompatible item in iteration 0 and another in iteration 1 can now cost **two** incomplete native iterations out of 10,000. Adding alternatives A, B or both recovers one, one or two. If both incompatible inputs occur in the same iteration, the alternatives can still be complementary. Count complete iterations and residual host operations separately. An object carried around the loop may make the next header ineligible until the value changes.

Under one-way recovery the first miss hides later misses. A long boxed suffix is an upper bound on the amount of that suffix one could keep native. It gives no estimate of time saved. Compare the first **remaining** exit under each proposed change. Use separate untimed runs with fresh equivalent inputs and the same observation contract. Never re-execute a user's effects to discover an alternative.

For a fixed sequence of source steps up to the next guaranteed re-entry or termination, let `P[i]` be the union of the additional implementations required to complete steps 0 through `i`. Stop constructing prefixes at the first unsupported operation. For a set `S` of enabled alternatives the number of covered steps is

```text
L(S) = sum over i of [P[i] is a subset of S]
```

Add these counts across intervals only when their boundaries are independent of `S`. If representation choice alters re-entry, measure actual transitions per variant. This model assumes each requirement is necessary, requirements compose and adding an arm preserves earlier coverage. Each term can turn on only once all its requirements are present. The marginal coverage of adding one arm can **increase** after adding another. With two sites A and B per iteration, the first missing A at iteration 0 and the first missing B at iteration 1, a loop of 10,000 iterations can cover 0, 1, 0 or 10,000 complete iterations with neither, A, B or both. An isolated ranking can discard both arms.

**Reduce the search when cost is monotone.** For one fixed interval, a choice `S` that covers `k` steps can be replaced by the empty set for `k = 0` or `P[k-1]` otherwise. That set is contained in `S` and covers the same prefix. Consequently testing the distinct cumulative requirements and the empty set suffices to maximize coverage under a budget. With `m` alternatives there are at most `m+1` such sets. For a finite cohort take the union of one such set per interval. The same containment argument preserves every interval’s prefix. The family of unions can still grow exponentially.

This observation can narrow an offline comparison. It does not license pruning on elapsed time or final code size. For example, if A alone costs three bytes and sharing A with B reduces the pair to two, a two-byte budget can require B even on a path that never uses it. Alternative ways to satisfy the same demand also break the single-requirement assumption.

Use the model to select paired experiments, including interactions between sites sharing a lowering. Do this offline with the existing stepper and actual compiler variants. No second profiler or hot counters. A different observation, schedule, earlier exit, representation or new spill can invalidate the prediction. Verify each variant independently. Report compile and end-to-end cost, steady-state time, hot and cold bytes, map bytes, spills and actual first residual exit. Include the monomorphic case that may pay for an unused branch. [D3](runtime-and-deopt.md#22-sharded-fn_meta-immutable-dep_snapshot-4-slot-sig_table-and-tuple_ret_abi) owns recompilation.
