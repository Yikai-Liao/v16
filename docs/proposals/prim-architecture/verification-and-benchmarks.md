# Architectural Invariants, Four-Layer Race Verification, and Foundry Dual-ABI Benchmarks

This specification owns V16's six global architectural invariants, crown-path composition walkthrough, four-layer concurrency/deoptimization verification stack, and continuous performance monitoring decisions **D14–D19** (including the complete **65-case / 165-extended** benchmark catalog). See [README.md](README.md) for the naming charter, [runtime-and-deopt.md](runtime-and-deopt.md) for runtime state machines, and [observability-and-debugging.md](observability-and-debugging.md) for `<substrate/debug.hpp>` and `v16.debug`.

## 1. Six Global Hard Architectural Invariants and Crown-Path Composition

### 1.1 Six Global Hard Invariants

1. **No dynamic code objects, lost exceptions or audit pollution.** Preserve the stock audit transcript without extra code, function, compilation or profiling events. [D5](runtime-and-deopt.md#exception-dispatch) governs traceback and handler semantics. No exit may replay a committed effect.
2. **Monitoring and profiling.** Preserve the stock event transcript while global or local monitoring, tracing or profiling is active. Re-evaluate eligibility on the first call after removal. An otherwise eligible function with no remaining observers must resume native execution on that call.
3. **Direct calls and closure isolation.** Verify [D3](runtime-and-deopt.md#22-sharded-fn_meta-immutable-dep_snapshot-4-slot-sig_table-and-tuple_ret_abi) on every dispatch. Require current closure cells and entry behavior even across address reuse. A compile-time dependency alone cannot authorize the call. Require no leaked units after teardown.
4. **Free-Threaded (`3.13t ~ 3.16t`) Safepoint Latency, Three-Domain Borrowing, and Exact Subpage Balance**: Loops respond to STW in `< 1.0 ms`; `borrow_kind::locked_scope` and raw container pointers never cross `MAY_SUSPEND_CS`; [private access](prim-ir-and-abi.md#ownership-across-edges) ends before publication; `unit_allocs == unit_reclaims + live_units` holds at all times (`unit_allocs == unit_reclaims` after drain); `os.register_at_fork` recovers child locks cleanly.
5. **Dual-language ABI and frame isolation.** Compile `<substrate/abi.hpp>` and `<substrate/debug.hpp>` under C11 and C++20 with `-Werror -pedantic-errors` on both ISAs. Only [D6's island](runtime-and-deopt.md#5-seven-runtime-compatibility-matrix-312--316t-and-cpython_core_islandcpp-d6) may depend on private frame definitions. Public fallback never guesses frame layout.
6. **Strip equivalence.** Require [access and schedule proofs](prim-ir-and-abi.md#strip-legality-and-recovery) and compare exact output, first fault, committed prefix, release transcript and numeric state. Pair a proved private destination with two distinct shared mappings of the same bytes shifted by one element. Match shape and alignment. The former can qualify for `FULL_SIMD`. The latter must preserve the cross-iteration dependence even with disjoint addresses. Exercise interleaved alias mutation under a defined synchronization protocol. A route label cannot establish correctness.

### 1.2 Crown-Path End-to-End Composition Invariant (`composite_strip_deopt_315t`)

| Stage | State transition in a `CPython 3.15t (gil=False)` stress run | Orthogonal Mechanisms Simultaneously Exercised |
|---|---|---|
| **1. Unboxed Entry, Virtual Aggregate & Strip-SIMD** | Unannotated function enters via `sig_table` `call_direct`, maintains non-escaping `pt` (`alloc_virt` with `pt_alias = pt`), holds `val<locked_tok>` + PEP 3118/list view, and commits complete NEON/AVX2 strips before the faulting strip | 4-slot `sig_table` + `virt_obj_id` zero-alloc SROA + `val<locked_tok>` + [`step_cursor`](prim-ir-and-abi.md) strip SIMD |
| **2. First failing lane at global index `131`** | Before any effect in iteration 131, `FindFirstTrue` reports `lane = 131 - strip_base` for an overflow or a zero divisor. `StoreN(lane)` finishes the prefix through index 130 once and fixes `committed_idx = 131`. The cold stub unlocks `active_cs_mask` LIFO, hands `active_span_mask` to `span_guard`, and materializes `pt` once (`pt_alias is pt`) | Zero cross-lane store corruption + LIFO critical-section teardown + `span_guard` RAII + singleton `commit_virt` |
| **3. Boxed relay** | Resume at the scalar header with the prefix accumulator. Verify eligible overflow and zero division on separate runs. Only the former can widen. For the latter verify the handler, traceback and return value | Check the actual exit, `pt_alias is pt`, and the [D5](runtime-and-deopt.md#exception-dispatch) dispatch path |

### 1.3 Continuation acceptance

**Begin with a function without a loop.** Separate forced legal transfers from [production selection](region-selection.md#production-selection). Fix the required regions independently of code generation. Observe the original effects and which source operations actually execute natively in each activation. Use [D5's control boundaries](runtime-and-deopt.md#who-controls-the-next-transition) to distinguish a continued activation from a fresh call.

| Path | Required evidence |
|---|---|
| Boxed prefix, native A, host action, native B, native C | Enter A from generic arguments. Deny B's representation and require C at its first independent occurrence. Then supply B's inputs and require both B and C. No second call or back edge. |
| Nested calls of the same code, with a descriptor and a C callback | Check the caller chain during the effect. Force a miss in the inner call. Require the inner tail and then the outer continuation. Lose the inner tail in a control while retaining the outer one. |
| Raise before assignment, suppress or replace the error, then clean up | Check old and new bindings, pending stack values, cleanup order and the appropriate handler or tail. An escaping error cannot reach that tail. A return from cleanup overrides the pending outcome. |
| Suspend, edit a local, then send or throw | Require fresh admission at an actual host entry or report the missing capability. Preserve the original frame and delegation chain. A helper's entry cannot satisfy this case. |
| Repeated transitions | Match two workloads with equal exit counts and very different intervening work. Compare sparse, alternating, clustered and all-miss inputs, then switch back to stable inputs. Compare stock, direct host action, repeated transfer and a coarser region. Include a long independent tail in each. Report time and coverage separately. |

In production mode feed a signature miss to a dependent-only tail, an independent but losing tail and a qualified profitable region. For the first two, when the generic entry has no other native work, require the original stock entry with zero prefix events in D5. For the third test both a taken path and a path that terminates before the region. Force an early refusal followed by an eligible later region. Compare each plan with its simpler alternative including all unsuccessful attempts. A forced entry proves no production benefit.

Apply the [activation gates](runtime-and-deopt.md#qualify-a-continuing-activation) independently on each build. At two callbacks in one activation compare `sys._getframe`, `PyEval_GetFrame`, caller links, current offsets and locals with stock, including frame identity across callbacks, an escaped traceback, a locals edit, a nested call and a raising destructor. Repeat with tracing and concurrent inspection where supported. Remove one required capability and require rejection before the first visible effect. Test exhaustion of the stack and frame allocation separately from a type miss.

Compare a pre-call miss with a completed boxed return to an eligible successor. Require exactly one call in both executions and zero additional boxed operations before entering the latter successor. Disable re-entry while preserving all source effects. Require unchanged values. Missing an eligible destination must fail coverage. A true terminal path must retain the same empty suffix in both runs. The same rule applies to loops below.

For an offline placement claim, [check the cost certificate](region-selection.md#worked-certificate) separately. Charge a generic prefix followed by an immediate completed-call transfer to the prefix and a zero-step exit. Keep a later long native tail out of both counts. Compare against genuine stock execution, including cases where every generated plan loses.

Run the [stock Python example](continuation_example.py) from the repository root.

```sh
uv run --no-project --python 3.15 python docs/proposals/prim-architecture/continuation_example.py
uv run --no-project --python 3.15t python -X gil=0 docs/proposals/prim-architecture/continuation_example.py
```

`update(out, denominators)` increments `out[i]` before reading the divisor. With one list `[-1, 1]` passed twice, the divisors become `[0, 2]`. The result is `(total=50, caught=1, first_fault=0, finalized=2)`. Copying each argument independently changes the result to `(0, 0, None, 2)`. Both executions can agree on the wrong input. This is why [the existing verifier's per-argument copies](https://github.com/Yikai-Liao/v16/blob/ff0e77c6ef49682c75729d10ea070e21f1299031/python/v16/__init__.py#L178-L216) cannot certify alias coverage.

**A single abnormal iteration cannot strand the suffix.** On the admitted scalar loop with a continuing frame, force the first transfer **after** the write. In the one-way control count iterations with work remaining, including the first fault. Under [D5 re-entry](runtime-and-deopt.md#return-to-the-same-loop) require each non-faulting iteration to complete natively in the same invocation when its entry premises hold. Compare the **positions**, not only totals. Keep the same 50 faults for the case 45 placement controls.

| Zero divisors among 10,000 iterations | First index | One-way remaining | Complete native iterations required |
|---|---:|---:|---:|
| First only | 0 | 10,000 | 9,999 |
| First 50 | 0 | 10,000 | 9,950 |
| Every 200th | 199 | 9,801 | 9,950 |
| Last 50 | 9,950 | 50 | 9,950 |
| Every iteration | 0 | 10,000 | 0 |

These are acceptance targets. The [example](continuation_example.py) gives the source observations. Check the actual compiler outside timing, then compare clean, sparse, clustered and all-miss costs under D17.

| Boundary | Required evidence |
|---|---|
| Differential input | Build a fresh graph for each reference, warm-up, native, toggle and forced run. For plain containers use one `deepcopy(args)` per run. Rebuild related views over one fresh exporter with the same offsets and strides. Mark inputs unsupported if aliasing, cycles or external state cannot be reproduced. |
| Native coverage | Record the invocation's native entry and actual `(unit generation, cutpoint, occurrence, cause)` in test builds. Report requested, reached, missed and unsupported cases. A pre-entry refusal can establish safe fallback only. A required native case fails if it misses the specified exit. |
| Post-store recovery | Compare the return or exception, mutated graph including identity relationships, ordered effects, and export balance. Force exits on both sides of the store, at strip boundaries and in a partial final strip. Check the first division sees the updated element, every element changes once and each iteration finalizes once. |
| Re-entry | Record native intervals and dynamic back edges. Require a handled fault to rejoin at the first eligible header, including after consecutive faults. Disable the return edge as a negative control. The values must still agree and coverage must fail. Test a final fault with no remaining work and an all-miss loop with constant recovery stack depth. |
| Changed premises | Edit a live local through a callback and mutate the next input. Detach a unit or attach monitoring while boxed. Require fresh facts or an explained refusal. Force `break`, `continue` through `finally`, escaping errors and nested loops. Catch a retry that consumes the iterator twice or skips a poll. |
| Carried state and strips | Overflow, return to range and stay wide on separate inputs. Demand independent native comparisons with [a boxed accumulator](prim-ir-and-abi.md#specialize-loop-inputs-independently). Sweep the first failing lane, adjacent failures and partial tails. Change a later lane during the handler. Check the [per-group bound](prim-ir-and-abi.md#strip-legality-and-recovery) and final bytes. |
| Mortal ownership | Compare identical stock and compiled observations inside callbacks, immediately on return and exception unwind with the unit still live, then after retirement. Rebind a mortal global, drop the last source owner and compare weak-reference callbacks and finalizer order. As a negative control, retain an extra unit-owned reference until teardown. The earlier checks must catch it even if the final balance matches. |
| Handler and activation | Keep a live loop iterator, nest handlers inside an outer `except`, miss a handler type, re-raise through `finally` and raise during cleanup. Compare `sys.exception()`, exception type, arguments, message, notes, cause, context, suppression, traceback locations and live locals. Check frame identity across faults, write-back, deletion, callback caller chain and finalizer order. Exercise allocation failure during traceback attachment. |
| Call and container order | Rebind a callee during argument evaluation, then separately change the captured function's code. Verify the selected callable and exact-once side effects when it raises. Check the eager and lazy `any` cases in [D7](prim-ir-and-abi.md#2-middle-end-invariants-and-ownership-algebra) against stock execution. |

Report timings for each placement against the identical stock input, alongside actual first exit, cause, hits and boxed steps from a separate diagnostic run. If the first exit occurs earlier than the division, report it explicitly. A 0.5% exception rate alone cannot describe how much of the loop ran natively.

Before claiming an application speedup, repeat the comparison on an unchanged, independently maintained Python workload. Publish the input, invocation, interpreter build, paired wall times including startup and compilation, and steady-state times separately. Include unsupported calls and regressions in the result. Someone outside the compiler team should be able to reproduce it without choosing a compiler path.

### 1.4 Ownership at a join

Run `python3 docs/proposals/prim-architecture/ownership_example.py` on stock CPython 3.12+ with assertions enabled. The [example](ownership_example.py) selects either a list element or an argument, replaces a possibly aliased slot and returns the selection twice. The original and replacement objects compare equal. With a shared list and the element selected, the old object must survive until the pair is dropped. Reloading after the store returns two equal values with the wrong identity and releases the original too early. With distinct lists the same mistake is invisible.

Use this input to check [D7](prim-ir-and-abi.md#ownership-across-edges). Compare the selected identity, both tuple slots, the mutated list and weakref callback order. Force exits before and after the write. Require evidence of the exact native site or record a coverage gap. If a path can run a finalizer without a valid frame, require refusal before effects. Use the separate equal-but-distinct float pair for native identity checks on an admitted path.

| Additional obligation | Distinguishing change |
|---|---|
| Swap two loop parameters on the back edge. Use one only during exception cleanup. Check zero, one and two trips. | Omit edge renaming or drop the cleanup use. The recovered object changes or loses its owner. |
| Overwrite one virtual field through an alias. Recover both fields on each side of the store. | Use the final field version at both exits or retire the sibling. Check identities independently of payloads. |
| Compare deferred and eager exit bindings after `3 -> 2 -> 1 -> 0`. Include two distinct handles for one payload. | A single descending-ID shortcut leaves `3` pointing at `1`. Merging the handles loses identity even with a correct payload. |

Run the [D20 negative controls](semantic-verification.md#release-evidence) on the actual compiler when available. The example alone exercises stock object lifetimes.

### 1.5 Specialization and recovery

Run `python3 docs/proposals/prim-architecture/call_example.py` on stock CPython 3.12+ with assertions enabled. The [example](call_example.py) fixes the source observations. For the compiler require the actual entry, outcome, active frame chain and continuation site under [D20](semantic-verification.md#release-evidence). A refusal is compatibility evidence only.

| Change under test | Required distinction |
|---|---|
| [Regions](runtime-and-deopt.md#selecting-native-regions) | Put a dynamic operation before a large tail, in a rare diamond arm and inside the inner loop of a nested pair. Have it return, raise, break the inner loop and continue the outer one through cleanup. Require the first eligible **actual** successor. Swap same-shaped targets. Detect both replay and a lost suffix. |
| [Attribution](observability-and-debugging.md#where-execution-went) | Mix never-entered functions, callbacks, direct entries and repeated host operations. Verify the accounting includes all requested work. Suppress a valid continuation and require the loss to grow with the remaining workload despite identical results. |
| [Entry](runtime-and-deopt.md#one-function-entry) | Check unmodified C extension calls before and after attachment. Replace the entry with a conforming extension during warmup and after compilation. Check promotion and teardown never overwrite it. Exercise a stale hint, nested destruction and an active host evaluation hook. Measure setter calls and the lost caller specialization separately. |
| [Direct call](runtime-and-deopt.md#a-direct-call-can-complete-with-an-unexpected-result) | Warm on small results. Return a large integer after a write, return an existing object twice, then raise before assignment. Catch a duplicated write, lost identity, clobbered prior binding or an unpack error attributed to the callee. Invalidate during an otherwise successful call and check a later lookup. |
| [Location reuse](runtime-and-deopt.md#cache-only-what-is-stable) | Replace a global under the same key during a successful call. Require the old captured operand and the new binding. Remove and reinsert the key and shadow a builtin. Check the current value even while the slot index stays valid. |
| [Watcher enrollment](runtime-and-deopt.md#when-a-dependency-starts) | Pause between notification and store. Race enrollment and publication against adding an absent global and replacing a builtin. After both writers finish, require a fresh lookup or invalidation. Drop writer exclusion and final revalidation separately. Include a successful uncontended publication, pin saturation and generation exhaustion. |
| [Local alternatives](prim-ir-and-abi.md#joining-local-alternatives) | Keep the count of float inputs fixed, move the first one, then follow it with an unsupported operand. Include a subclass with observable comparison and truth testing. Check exact mixed ordering, one callback per source event and the [two-site interaction](observability-and-debugging.md#which-exits-can-be-avoided). |
| [x86-64 recovery](runtime-and-deopt.md#x86-64-checked-arithmetic) | Force both overflow signs and a normal result with live inputs under register pressure. Compare the original accumulator, operand, index and eventual Python result. Check the [allocated edge](semantic-verification.md#checking-allocated-edges) and reject a stale high half, missing inverse and clobbered flags. Exercise out-of-range IDs, cursor alignment and a value live only in a high vector lane. |

## 2. Four-Layer Concurrency Race and Deoptimization Verification

These layers cover lifecycle and recovery within [D20’s compiler-wide verification design](semantic-verification.md). The table and pipeline below are targets. Each claim needs evidence from the named configuration.

| Layer | Target Failure Class | Verification Mechanism and Hard Theorem / Oracle |
|---|---|---|
| **1. Weak-Memory Model Checking (Relacy / CDSChecker)** | ARM64 store/load reordering, ABA, `pin_count` / `dep_snapshot` / `compiling_latch` / `span_guard` protocol races | Standalone C++20 harnesses exhaustively check `2–3` threads × `2` epochs under C++20 `acquire/release/relaxed`: (a) type-stable `unit_header_pool` `try_pin_unit` (`nonzero_cas` + slot/`unit_epoch` re-verify + `release_unit_pin` rollback) & `call_direct` `pinned_callees[]`, (b) `dep_snapshot` `pinned_consts[]` & non-detaching `std::atomic_flag` leaf-spinlock `(dict, key)` watcher vs `Py_BEGIN_CRITICAL_SECTION(dict)` `Notify -> Store -> Decref(old)` mutation, (c) `compiling_latch` CAS + `reset_after_fork`, and (d) `span_guard` exact-once `PyBuffer_Release` |
| **2. Pre-codegen graph checks (`prim::verify_graph`)** | [Invalid transfers or aliases](prim-ir-and-abi.md#checking-the-result), stale pointers and frameless callbacks after effects | Before emission check the [applied rewrite conditions](semantic-verification.md#from-a-rule-to-a-particular-compilation) and verify (1) zero `locked_scope` borrow or raw `ob_item`/`PyDictValues*` pointer crosses `critical_exit` or `MAY_SUSPEND_CS`, (2) no `MAY_RUN_PY` node runs without the required frame chain, even before the first write (including any `release_ref` or `PyObject*` slot replacement not proven to hold a container-free atomic leaf built-in `{NULL, None, bool, exact int, exact float, exact str, exact bytes}`), (3) all incoming edges to each `cutpoint_desc` agree bit-for-bit on `active_cs_mask` and `active_span_mask`, and (4) **`exit_ok` post-effect cutpoint monotonicity** (check both resume coordinates, committed effects, all live SSA values in `slot_map`, handler stack shape and required host capabilities on every incoming edge) |
| **3. Deterministic Race Amplification (`3.15t + TSan + Py_DEBUG`)** | Nanosecond-wide watcher/GC/STW/resize races and premature `64 KiB` subpage recycling | Separate TSan and ASan/UBSan builds of free-threaded debug CPython and `_v16.so` activate `-DV16_TESTING_HOOKS=1` `V16_RACE_PAUSE(site_id)` (`v16.debug.race_pause_scope(pause_us=50)`) against a `100 µs` chaos thread (`gc.collect()`, dict/type mutation, `bytearray.resize()`, `PyFunction_SetClosure`, `set_local_events`) and `v16.debug.set_allocator_mode("quarantine_poison")` (macOS `MAP_JIT`: `UDF #0xdead` + `sys_icache_invalidate` quarantine -> `SIGILL`; Linux `memfd`: `mprotect(..., 65536, PROT_NONE)` -> `SIGSEGV`; `PYTHONMALLOC=debug` `0xDD`) |
| **4. Targeted cutpoint sweep and fuzzing** | Continuation drift, leaks and frame mismatch | Apply [§1.3](#13-continuation-acceptance) per site. Default ordinals `(0, 1, 131)` sample dynamic occurrences. Include branch, strip and final-iteration boundaries, plus grammar-guided `3.15t` concurrency differential fuzzing |

## 3. Continuous Performance Monitoring Decisions (D14–D19) and Capability Routing

- **Pure Baseline-Seeding PR First (D14)**: Because Foundry `src/benchkit/continuous.ts:85-90` intersects current and baseline Case IDs (`currInv ∩ baseInv`), the new three-segment suite (`<operation>/<workload>/<regime>@<execution>`) lands first in a **zero-`cpp/` governance PR** (validated on PR CI by Tier-0 `< 35 s` `worker.py --smoke`, with `main` baseline data seeded automatically on merge by Tier-2 `main-benchmarks.yml`) so every subsequent compiler PR has a `100%` paired Case-ID intersection without exceeding the maintenance CI budget.
- **Physical Dual-ABI Isolation (D14)**: Foundry `--lang` and `--plan` isolate mutually exclusive CPython ABIs and per-lane shard counts ([plan owner](#52-schema-valid-dual-abi-foundry-toml-contracts)) into `bench/py315/catalog.toml` (`uv_args = ["--python", "3.15"]`, `--plan continuous`, `60 @serial` cases) and `bench/py315t/catalog.toml` (`uv_args = ["--python", "3.15t"]`, `--plan continuous_315t`, `regime = "ft_core"`, `5 @t4 + 5 @serial = 10` cases); `extended.toml` runs all `165` cases across `9` shuffled blocks.
- **Interpreter identity.** For the stock column run a separate process without V16, with `PYTHON_JIT=0` set before startup on builds supporting it. Match interpreter build, GIL mode, flags and input in the V16 process. Record build, actual GIL state and, where exposed, `sys._jit.is_available()` and `sys._jit.is_enabled()`. Label missing APIs as unknown. Keep any enabled-JIT experiment separate. [CPython 3.15 documents its experimental JIT](https://docs.python.org/3.15/whatsnew/3.15.html#upgraded-experimental-jit-compiler). The withdrawn [PEP 836](https://peps.python.org/pep-0836/) targeted 3.16.
- **Zero-Hook Timing Worker & `BuildCapabilityContext` (D15)**: `bench/python/worker.py` (`< 95` lines) never calls `sys.addaudithook` (`interp->audit_hooks == NULL`) and lazy-imports only `suites.<operation>`. `suites/_registry.py` owns `PRIM_OBLIGATION_MAP` (static inventory of intended `(prim_op, val_rep)` uses, subject to [D20](semantic-verification.md#release-evidence)) and routes causal assertions by `(producer, BuildCapabilityContext(abi, island, debug))` across [`compile_metrics`](observability-and-debugging.md) (in-worker `verify()`) vs Tier-0 `audit_conformance.py` (`audit_armed`, `tracemalloc`, `v16.debug.snapshot`).
- **Stratified Reference Efficiency & Exact `3.5%` / Zero-Tax Gates (D16–D19)**: `main` tracks $\eta_{\text{ref}} = T_{\text{cpp-o3}} / T_{\text{v16}} \in (0, +\infty)$ across the `20` compute-isomorphic cases stratified by `(uarch, isa, compiler, abi)`. PR CI runs `zero_tax_veto.py` (`31` same-core `AB/BA` pairs on uncompiled cold paths: `median <= 1.005x`, CI99 `high <= 1.015x`, excluded from positive geomean) and `verify_bundle_gates.py` (CI99 `low <= 1.035` latency / `low <= 1 / 0.965 = 1.03627` throughput, `Δhot_code_bytes <= +15%`, `3.15t` `@t4/@serial >= 3.4x`, plus `foundry preview --publish`), backed by recursive `policy.toml` `"bench/**/*.py"` globs, a hard mixed-PR governance veto, and 4-way semantic-preserving AST `adversarial_canary.py`.

## 4. Complete 10-Dimension · 65-Mechanism (`70` PR · `165` Extended) Benchmark Catalog

The registry names the intended workloads. Treat the gates below as obligations until each run supplies a witness. In particular, these checks distinguish plausible false positives in the [initial catalog](https://github.com/Yikai-Liao/v16/tree/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/bench/python/suites).

* A [disabled V16 context](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/bench/python/suites/_registry.py#L90-L137) measures a toggle. Only a separate stock process meets §3. Record verification counters before the reference run and attribute them to the target invocation.
* In [case 8](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/bench/python/suites/scalar_algebra.py#L14-L19) CPython 3.15.2 already emits `9.0` and `-0.0` as constants. Supply run-time float operands and confirm both operations execute before claiming native divmod coverage.
* For cases 42 and 43, [adding `1 << 63`](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/bench/python/suites/deopt_exceptions.py#L7-L22) can fail operand admission before the add. Exercise a separate sum of two representable operands that overflows at the requested index. Confirm the actual faulting operation and cause. A user-created memoryview already blocks resize. Count engine acquisitions and releases independently.
* A [serial callable selected for both modes](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/bench/python/suites/realworld_composites.py#L613-L616) can establish only serial behavior for case 61. Require overlapping workers, the shared transition and the observed exit in the same run. Verify the chosen lane from the actual strip base and width.

### 4.1 Dimension 1: `zero_tax_lifecycle` (`6` PR `@serial` · `12` Extended — Excluded from Positive Geomean)

| # | Authoritative Case ID | Lifecycle & Boundary | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 1 | `zero_tax_lifecycle/uncompiled_leaf_exact/pr_core@serial` | Steady: 100 non-loop short leaves (`0..6` args) chained | `[Metrics]` `compiled_fns == 0`; `[Meta]` `fn_meta_live == 0`; `[ZeroTaxVeto]` `median <= 1.005x`, CI99 `high <= 1.015x` | `v16`, `cpython` |
| 2 | `zero_tax_lifecycle/uncompiled_kw_defaults/pr_core@serial` | Steady: defaults, `CALL_KW`, and callable `__call__` chain | `[Metrics]` `compiled_fns == 0`; `[ZeroTaxVeto]` CI99 `high <= 1.015x` | `v16`, `cpython` |
| 3 | `zero_tax_lifecycle/rejected_generator_coro/pr_core@serial` | Steady: short generators (`yield`), coroutines, `*args`/`**kwargs` | `[Buckets]` `Δcold_reject_buckets[GENERATOR_OR_CORO] > 0` and `Δfn_meta_allocs == 0` (`0 B` heap tax) | `v16`, `cpython` |
| 4 | `zero_tax_lifecycle/monitoring_and_trace_recovery/pr_core@serial` | Steady: arm & clear `sys.monitoring` (non-`NULL` `_co_monitoring`) + `setprofile`/`settrace` | Match all stock events while armed. Require actual native entry on the first eligible call after clear. Zero boxed steps alone cannot establish this | `v16`, `cpython` |
| 5 | `zero_tax_lifecycle/sync_compile_latency/pr_core@serial` | **Cold**: `restore(batch)` clones `fn.__code__.replace()` + `FunctionType` and runs 1 dummy call to drain `_PyEval_AddPendingCall`; `K = 2` compiles synchronously | `[Delta]` `compiled_fns - c0 == batch`; `[Metrics]` mean `compile_ns <= 45_000` (Tier-0 P95 `<= 60_000`); `[Tier0-Audit]` `Δaudit == 0` | `v16`, `cpython` |
| 6 | `zero_tax_lifecycle/subpage_reclaim_churn/pr_core@serial` | **Cold**: batch create, compile, destroy closures/functions + `gc.collect()` (zero `os.fork()` inside IPC worker) | `[Pool]` `unit_allocs == unit_reclaims` (`live_units == 0`); `unload_mono_ns < UINT64_MAX` stamped | `v16`, `cpython` |

*`extended.toml` (+6 = **12**)*: `warmup_k1`, `warmup_k8`, `warmup_k32`, `import_2k_fns` (`pending_overflow` drain), `setprofile_active_overhead`, `debug_step_line_attach`.

### 4.2 Dimension 2: `scalar_algebra` (`7` PR `@serial` · `14` Extended)

| # | Authoritative Case ID | Workload & Primitive / `val_rep` Obligation | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 7 | `scalar_algebra/int64_multiword_mix/pr_core@serial` | Single-limb (`< 2^30`) and multi-limb `PyLong` (`2^32..2^62`) ALU/bitwise (`#1..#3, #8`) | `[Metrics]` `guards_in_loop == 0`; `[Ledger]` `Δcutpoint_hits == 0` | `v16`, `cpython`, `cpp-o3` |
| 8 | `scalar_algebra/floor_divmod_int_and_f64/pr_core@serial` | Mixed-sign integer `//`, `%`, power-of-two fold + **float `1.0 // 0.1 == 9.0` & `-0.0` remainder** (`#4 divmod_floor`) | `[Ledger]` `Δcutpoint_hits == 0`; bit-identical digest across integer and IEEE-754 float domains | `v16`, `cpython`, `cpp-o3` |
| 9 | `scalar_algebra/f64_ieee_signed_zero_nan/pr_core@serial` | `-0.0 / +0.0`, `copysign`, subnormals, unordered `NaN` predicates (`#5 compare`, `#6 select`) | Preserve evaluation order and sign bits. Detect the [inverted predicate](semantic-verification.md#which-tests-earn-a-permanent-place) | `v16`, `cpython`, `cpp-o3` |
| 10 | `scalar_algebra/cast_2p53_and_u64_narrow/pr_core@serial` | Cross-`2^53 ± 1` `int_to_float_ieee` vs `widen_exact` + **`u64 -> i64 > INT64_MAX` `narrow_checked` cutpoint** (`#7 cast`) | `0` deopts in-range; out-of-range promotes cleanly to `PyLong` without silent wrap | `v16`, `cpython` |
| 11 | `scalar_algebra/branch_join_rep_duality/pr_core@serial` | In-loop diamond `if / elif / else` `STORE_FAST` join (`#24/#25` block args + `rep_pair_table`) | `[Tier0-Snapshot]` `loop_depth > 0` blocks contain `prim_op::box == 0 && unbox == 0` | `v16`, `cpython` |
| 12 | `scalar_algebra/ext_locals_128/pr_core@serial` | `128` live local slots exercising `step_cursor::ext_locals` beyond 16 hot slots | `[Meta]` `reject_reason == V16_REJECT_NONE`; `[Metrics]` `compiled_fns >= 1` | `v16`, `cpython` |
| 13 | `scalar_algebra/libm_frame_pure/pr_core@serial` | Hot loop calling `math.sqrt / sin / cos / exp / hypot` (`#27 call_frame_pure`) | `[Metrics]` `rc_ops_survived == 0`; live FP values survive the actual call clobbers. On SysV x86-64 include spills or legal recomputation in the cost | `v16`, `cpython`, `cpp-o3` |

*`extended.toml` (+7 = **14**)*: `{slots_16, slots_64, slots_256, slots_512}`, `i64_shl_ovf_boundary`, `u32_bit_rotations`, `f32_to_f64_exact_widen`.

### 4.3 Dimension 3: `callable_dispatch` (`6` PR `@serial` · `12` Extended)

| # | Authoritative Case ID | Workload & Dispatch Contract | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 14 | `callable_dispatch/sig_table_tuple_ret/pr_core@serial` | Unannotated module call where callee returns `(x, y, z)` unpacked into `a, b, c` (`#26 call_direct` + `tuple_ret_abi`) | `[Metrics]` `virt_commits_emitted == 0`, `Δcutpoint_hits == 0`, and `Δresume_steps == 0` on both caller & callee; `[Tier0-Snapshot]` asserts `Δinspect(caller)["native_entry_calls"] == 1` across the audited call (incremented inside `jit_vectorcall` right before entering `caller`'s single compiled `entry_pc`, proving `jit_vectorcall` did not tail-call `interp_vectorcall`), plus closed-world disassembly showing `callee` `tuple_ret_abi` hot body has `0` call instructions and every block reachable from `caller`'s `entry_pc` without hitting a cutpoint contains `0` `PyObject_Vectorcall` / `PyTuple_*` / C-API calls (its sole `bl`/`call` instruction targets `callee`'s unboxed `tuple_ret_abi` PC) + `total_pytuple_alloc_events == 0` | `v16`, `cpython` |
| 15 | `callable_dispatch/sig_table_12arg_slot4_generic/pr_core@serial` | `12`-arg call (`overflow_hash` > 8 args) + 4 distinct `val_rep` argument signatures to same callee | Slots `0..2` unboxed; 4th signature hits slot `3` `obj_ref` generic entry; zero CMODX patching. In untimed conformance, find a collision with the real tail hash over binary 17-slot tails and require distinct ABI resolution | `v16`, `cpython` |
| 16 | `callable_dispatch/sig_table_mutual_recursion/pr_core@serial` | Self-recursion and `A <-> B` mutual recursion via `fn_meta` atomic slot (`try_pin_unit`) | After function teardown + `gc.collect()`, `live_units == 0` (zero `pin_count` cycle leak) | `v16`, `cpython` |
| 17 | `callable_dispatch/staticmethod_classmethod_closure/pr_core@serial` | Pre-import `@staticmethod`, `@classmethod`, and `co_nfreevars > 0` closure with `PyFunction_SetClosure` swap | All 3 callable shapes compile; `SetClosure` swap observed on next call with zero ABA | `v16`, `cpython` |
| 18 | `callable_dispatch/inherited_method_dedup/pr_core@serial` | Four subclasses inherit one implementation. Include an override and instance shadow in controls | [One common body](runtime-and-deopt.md#specialize-a-call-in-its-caller) on the inherited path, `hot_code_bytes <= 1.35 * monomorphic_bytes`. Verify dispatch and entry even if the leaf has no standalone unit | `v16`, `cpython` |
| 19 | `callable_dispatch/pic_non_self_2_4_8way/pr_core@serial` | Vary the receiver name and number of targets independently | Compare each result and route. Require bounded generated code and correct dispatch after an override. A digest alone cannot establish specialization | `v16`, `cpython` |

*`extended.toml` (+6 = **12**)*: `arity_17_fallback`, `decorator_chain_3deep`, `callable_dunder_call`, `inline_depth_cap`, `kwargs_bridge_call`, `c_profile_c_call_fallback`.

In untimed call controls, let argument evaluation replace the class method and change the old function's default. The pending call must use the old function with its new default, the next lookup the replacement. Also force a nonstandard vectorcall, a binding error, an elided call at the recursion limit and a frame observer. Retire an unattached leaf during a pending compilation and reject its stale dependency on publication, including after address reuse or resurrection. Compare identity, exception, callback and destruction order with stock CPython. Contrast generic, guarded direct and simplified bodies on the same inputs. Keep case 14 as an explicit direct-ABI test. A fully folded call cannot witness that ABI.

### 4.4 Dimension 4: `object_layout_sroa` (`7` PR `@serial` · `14` Extended)

| # | Authoritative Case ID | Workload & Layout Contract | Capability-Aware Causal Gate (`BuildCapabilityContext`) | Columns |
|:-:|---|---|---|---|
| 20 | `object_layout_sroa/plain_split_dict_chain/pr_core@serial` | Dynamic class without `__slots__`: linked-list traversal (`#11, #12, #13, #21 borrow_pin`) | `island && gil`: measure surviving RC and guards, and require evidence for each omitted check on a new receiver; `public_fallback`: `V16_BIND_HELPER_FN` parity | `v16`, `cpython` |
| 21 | `object_layout_sroa/slotted_dataclass/pr_core@serial` | `__slots__` and `@dataclass(slots=True)` fixed-offset reads/writes (`#13 load_field`, `#14 store_field`) | Use a proven `PyMemberDef` offset only while receiver, descriptor and synchronization facts hold. Mutate the descriptor and check the next access | `v16`, `cpython`, `cpp-o3` |
| 22 | `object_layout_sroa/optional_none_narrow/pr_core@serial` | `T \| None` nullable attribute checked and dereferenced in hot loop | Dominator GVN folds redundant `None` and type guards | `v16`, `cpython` |
| 23 | `object_layout_sroa/property_descriptor/pr_core@serial` | Pure Python `@property` getter/setter updates | Inlined under `tp_getattro == PyObject_GenericGetAttr` (getter) and `tp_setattro == PyObject_GenericSetAttr` + `_PyObject_GetManagedDict(obj) == NULL` (setter, preserving custom `__setattr__` and watched `__dict__`) + `guard_epoch(tp_version_tag)` with callback-free/frame-pure body and queue-free atomic-leaf old-value release proof | `v16`, `cpython` |
| 24 | `object_layout_sroa/virtual_obj_zero_escape/pr_core@serial` | Per-iteration `Vec2(x, y)` rotation & dot product (`100%` non-escaping `#17 alloc_virt`) | `[Metrics]` `virt_allocs_elided >= 1 && virt_commits_emitted == 0` | `v16`, `cpython`, `cpp-o3` |
| 25 | `object_layout_sroa/virtual_obj_cold_escape_alias/pr_core@serial` | `b = a` aliased short-lived object escaping on `~0.5%` cold branch (`#18 commit_virt`) | `[Metrics]` `virt_allocs_elided >= 1`; `100%` of escaped pairs satisfy `escaped_a is escaped_b` | `v16`, `cpython` |
| 26 | `object_layout_sroa/comprehension_2level_deforest/pr_core@serial` | Proven order-preserving, bounded-state PEP 709 1- and 2-level nested/chained comprehension reduction (`sum([g(y) for x in xs for y in f(x)])`) | `[Tier0-Alloc]` cumulative `PyMem_SetAllocator` `total_pylist_alloc_events == 0` during timed call (catches allocate-and-free temporaries) | `v16`, `cpython` |

*`extended.toml` (+7 = **14**)*: `split_to_combined_dk_deopt`, `del_attr_survival`, `multiple_inheritance_slots`, `custom_getattr_reject_guard`, `deep_nested_virt_struct`, `dict_inline_values_overflow`, `public_fallback_peer_ratio`.

### 4.5 Dimension 5: `container_bytes_str` (`6` PR `@serial` · `14` Extended)

| # | Authoritative Case ID | Workload & Alias Domain | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 27 | `container_bytes_str/list_indexed_stack/pr_core@serial` | `list` positive/negative subscript + `append / pop` stack loop (`#15/#16 LIST_ELEM` + `#19/#20`) | `[Metrics]` `rc_ops_elided > rc_ops_survived` | `v16`, `cpython` |
| 28 | `container_bytes_str/tuple_unpack_records/pr_core@serial` | `10,000` heterogeneous fixed-arity `tuple` records (`TUPLE_ELEM` immutable GVN) | `[Metrics]` `guards_hoisted_licm >= 1` | `v16`, `cpython` |
| 29 | `container_bytes_str/dict_watched_and_churn/pr_core@serial` | Watched module globals under high-frequency unrelated global writes + `CLONED`/`StrEnum`/`builtins`-shadow invalidation + local `del d[k]` | `0` false invalidations on unrelated keys (`(dict, key)` leaf-spinlock); `100%` invalidation on `CLONED`/non-exact-`str`/shadowing | `v16`, `cpython` |
| 30 | `container_bytes_str/combinator_enumerate_zip/pr_core@serial` | `enumerate(zip(xs, ys))` loop desugaring | `[Meta]` `reject_reason == V16_REJECT_NONE`; zero iterator allocation | `v16`, `cpython` |
| 31 | `container_bytes_str/bytes_bytearray_bitstream/pr_core@serial` | Read-only `bytes` cursor + in-place `bytearray` bit-packing (`RAW_BUFFER` alias domain) | `[Metrics]` `guards_hoisted_licm >= 1`; digest matches `cpp-o3` | `v16`, `cpython`, `cpp-o3` |
| 32 | `container_bytes_str/unicode_ascii_utf8/pr_core@serial` | PEP 393 ASCII 1-byte fast path vs multi-byte UTF-8 scan, slice, and hash | Exact CPython codepoint indexing and slice parity | `v16`, `cpython` |

*`extended.toml` (+8 = **14**)*: `set_membership_dedup`, `dict_collision_funnel`, `ucs2_bmp_scan`, `ucs4_emoji_scan`, `list_negative_slice_step`, `bytearray_resize_guard`, `dict_items_view_loop`, `frozen_dataclass_hash`.

### 4.6 Dimension 6: `strip_simd` (`9` PR `@serial` · `44` Extended — `GB/s`)

| # | Authoritative Case ID | Workload & Strip Transaction (`#30..#32`) | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 33 | `strip_simd/pep3118_f64/short_64@serial` | [Transform](../../../bench/python/suites/strip_simd.py) 64 doubles into a separate destination. At 8 bytes per element the kernel reads 512 bytes and writes 512 bytes | Confirm `FULL_SIMD` on the eligible case and charge entry, access and release costs | `v16`, `cpython`, `cpp-o3` |
| 34 | `strip_simd/pep3118_f64/strip_256k@serial` | `262,144`-element transform. Establish legal access independently of length | Require `FULL_SIMD` for the eligible private case. Test that an outstanding export alone never authorizes `ALLOW_THREADS` | `v16`, `cpython`, `cpp-o3` |
| 35 | `strip_simd/pep3118_f32/pr_core@serial` | `array('f')` `f32` streaming transform and finite write-back (`val_rep::f32`) | `[Metrics]` `strip_mode == V16_STRIP_MODE_FULL_SIMD` | `v16`, `cpython`, `cpp-o3` |
| 36 | `strip_simd/pep3118_narrow_ints_bitmap/pr_core@serial` | `i8 / u8 / i16 / i32` narrow RMW + Arrow validity bitmap (`130,560 B/call`) | Zero narrow write-back overflow; SHA-256 matches `cpp-o3` | `v16`, `cpython`, `cpp-o3` |
| 37 | `strip_simd/pep3118_f64/inplace_alias@serial` | Pure exact in-place stream `buf[:] = a * buf + c` (`EXACT_INPLACE_ALIAS`) | `[Metrics]` `strip_mode == V16_STRIP_MODE_INPLACE_SIMD` | `v16`, `cpython`, `cpp-o3` |
| 38 | `strip_simd/pep3118_f64/hazard_overlap@serial` | Test `+1` overlap and reverse reads separately. Add direct misaligned and non-integral strides in untimed controls | Expect ordered `HAZARD_SCALAR` on supported direct hazards. Vary `d` over negative, zero, `1`, `g-1`, `g` and `g+1`. Verify actual read groups and all backing bytes. Exercise an indirect view on the host | `v16`, `cpython` |
| 39 | `strip_simd/pep3118_f64/strided_2d@serial` | The registered transform reads a one-dimensional `source[::2]` with a 16-byte stride on 8-byte doubles. The destination is disjoint and contiguous | Require `STRIDED_GATHER` for the eligible case with representable indices. Validate actual matrix views separately before claiming multidimensional coverage | `v16`, `cpython`, `cpp-o3` |
| 40 | `strip_simd/pylist_int_exact_acc/pr_core@serial` | Homogeneous `list[int]` (1- and 2-limb elements `abs(x) < 2^60`, sum `> 2^64`) 4-way gather into [a prefix-bounded accumulator](prim-ir-and-abi.md#numeric-lowering) | `[Ledger]` `Δcutpoint_hits == 0` across `> INT64_MAX` reduction with a separate first-ineligible-element exit check | `v16`, `cpython` |
| 41 | `strip_simd/pylist_f64_map_seq_sum/pr_core@serial` | Float map followed by `sum`. Contrast ordered `+=`, a mixed integer, lost compensation and a proved exact tree | Compare bits and types against the same host. Force every supported phase boundary and a failed conversion. Mutate one contraction and one prefix restart and require detection | `v16`, `cpython`, `cpp-o3` |

For cases 35 and 41, test the [rounding points](prim-ir-and-abi.md#preserve-the-operations-rounding-points) at vector boundaries and scalar tails. For a direct array and a view of the same format compare the rounded bytes or exact exception type and unchanged failing slot. Include both signs, the next binary64 above the largest finite binary32, the overflow midpoint, `1e39`, infinity and signed zero. A binary32 destination determines storage, never the precision of intervening Python arithmetic.

*`extended.toml` (+35 = **44**)*: Remaining `11` PEP 3118 `array` typecodes (`b, B, h, H, i, I, l, L, q, Q, f`) × `3` lengths (`short_64 / l2_4k / strip_256k`) plus `d` `l2_4k`, each registered in `PRIM_OBLIGATION_MAP` for narrow/widen checks.

### 4.7 Dimension 7: `deopt_exceptions` (`5` PR `@serial` · `10` Extended)

| # | Authoritative Case ID | Lifecycle & Continuation Boundary (`#28, #29`) | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 42 | `deopt_exceptions/strip_midlane_buffer_raii/pr_core@serial` | Steady: custom PEP 3118 exporter overflows `int64` at index 131 -> `prim::resume_boxed` | `0..130` zero replay; underlying buffer blocks `resize` mid-continuation; **`bf_getbuffer_count == bf_releasebuffer_count`** | `v16`, `cpython` |
| 43 | `deopt_exceptions/widened_cutpoint_steady_post_widen/pr_core@serial` | **Steady**: `prepare()` clones fresh function and warms `widened_cutpoint_mask` to `recompile_epoch == 1`; `run_batch()` measures widened steady state | `[Metrics]` `recompile_epoch == 1`; timed batch **`Δcutpoint_hits == 0 && Δresume_steps == 0`** (mean undefined) | `v16`, `cpython` |
| 44 | `deopt_exceptions/thrash_demote_stop_loss/pr_core@serial` | Supply a plan with [evidence of loss](observability-and-debugging.md#what-exit-feedback-can-tell-us) across viable regions. Pair with equal exit counts and a profitable independent tail. | Require `CLEARED_DEMOTED` and timed `Δresume_steps == 0` on the loss case. Preserve the tail in the control. Heterogeneity and exhausted compilation attempts alone cannot require demotion. | `v16`, `cpython` |
| 45 | `deopt_exceptions/intra_fn_try_except_finally/pr_core@serial` | Steady loop with caught zero division and `finally`. Use the [placement controls](#13-continuation-acceptance) in untimed conformance and paired diagnostic runs | Verify committed stores, handler, traceback and [subsequent native coverage](#13-continuation-acceptance). No widening from zero division | `v16`, `cpython` |
| 46 | `deopt_exceptions/uncaught_tb_plain_closure/pr_core@serial` | Steady: caller catches uncaught exceptions escaping `co_nfreevars == 0` functions and `> 0` closures (pre-side-effect compiled + post-side-effect interpreter-preserved) | `tb_frame.f_code is fn.__code__`, exact `exc.args`, and full live `tb_frame.f_locals` (including captured freevars); `Δcandidates == 0` | `v16`, `cpython` |

*`extended.toml` (+5 = **10**)*: `widened_cutpoint_fixed_2plus64_txn`, `nested_finally_context_chain`, `f32_316_overflow_vs_value_err`, `midloop_pep669_line_stepper`, `midloop_c_tracefunc_bdb_quit`.

### 4.8 Dimension 8: `free_threading_315t` (`5 @t4 + 5 @serial = 10` PR on `--lang py315t` · `15` Extended)

All cases use `regime = "ft_core"` so `--lang py315` never selects them; `verify_bundle_gates.py` evaluates `@t4 / @serial` scaling across the same `3.15t` ABI build:

| # | Authoritative Case ID (`@t4` + `@serial`) | Free-Threaded Concurrency Surface (`#22/#23 val<locked_tok>`) | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 47 | `free_threading_315t/ft_thread_owned_elision/ft_core@t4` (+ `@serial`) | 4 threads operating on provably private lists or objects. Add a separate conformance run publishing an object before reuse | `[Worker]` `gil_enabled == 0`; `[BundleGate]` same-ABI `T_serial / T_t4 >= 3.4x` | `v16`, `cpython` |
| 48 | `free_threading_315t/ft_shared_readonly_ic/ft_core@t4` (+ `@serial`) | 4 threads concurrently reading shared plain-object graphs and watched module dicts (`_Py_TryIncrefCompare` + locked `Py_NewRef` fallback) | `[Worker]` `gil_enabled == 0`; `[BundleGate]` `T_serial / T_t4 >= 3.3x` | `v16`, `cpython` |
| 49 | `free_threading_315t/ft_shared_critical_suspend/ft_core@t4` (+ `@serial`) | 4 threads mutating shared `list`/`dict` (`PyCriticalSection2`) while concurrent threads overwrite/pop slots across `safepoint_poll` | `[Metrics]` `abi == ft` promotes cross-suspension borrows via `Py_NewRef` (`rc_ops_survived >= 1`); `0` UAF | `v16`, `cpython` |
| 50 | `free_threading_315t/ft_c_ext_boundary_mix/ft_core@t4` (+ `@serial`) | 4 threads mixing `memoryview`, `_bench_ref` (`Py_MOD_GIL_NOT_USED`), and `~0.5%` cold heterogeneous branches | `gil_enabled == 0` preserved (no accidental GIL re-enable); digest matches `@serial` | `v16`, `cpython` |
| 51 | `free_threading_315t/ft_compile_pinned_callee_stw/ft_core@t4` (+ `@serial`) | 3 threads calling `call_direct(A -> B)` while thread 4 triggers watcher invalidation + `safepoint_poll` `dep_epoch` re-check + GC STW | `A` pins `B->pin_count` (`try_pin_unit`); STW response `< 1.0 ms`; drained `unit_allocs == unit_reclaims` | `v16`, `cpython` |

*`extended.toml` (+5 `@t2` = **15**)*: Adds `@t2` scaling curve points across `#47..#51` (plus local `@t8` on 8+ core hosts).

### 4.9 Dimension 9: `canonical_suites` (`9` PR `@serial` · `17` Extended)

| # | Authoritative Case ID | Unbundled Canonical Benchmark | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 52 | `canonical_suites/awfy_deltablue/pr_core@serial` | AWFY `deltablue.py` polymorphic constraint solver (`work_units = 4096`) | Digest match; `recompile_epoch <= 2` | `v16`, `cpython` |
| 53 | `canonical_suites/awfy_bounce/pr_core@serial` | AWFY `bounce.py` (unbundled from `towers`): object-array field arithmetic | `Ball.bounce` compiled with `guards_in_loop == 0` | `v16`, `cpython` |
| 54 | `canonical_suites/awfy_towers/pr_core@serial` | AWFY `towers.py` (unbundled from `bounce`): linked stack + recursive moves | Recursive `sig_table` active | `v16`, `cpython` |
| 55 | `canonical_suites/awfy_mandelbrot/pr_core@serial` | AWFY `mandelbrot.py`: bitmask nested `f64` grid | `[Tier0-Snapshot]` inner loop `prim_op::box == 0 && unbox == 0` | `v16`, `cpython`, `cpp-o3` |
| 56 | `canonical_suites/clbg_nbody/pr_core@serial` | CLBG `nbody.py`: 5-body pairwise gravity & state update | `advance` / `energy` compiled; 7-decimal parity | `v16`, `cpython`, `cpp-o3` |
| 57 | `canonical_suites/clbg_spectral_norm/pr_core@serial` | CLBG `spectral-norm` (annotations stripped): dense power iteration | `_eval_a` inlined; `rc_ops_survived == 0` | `v16`, `cpython`, `cpp-o3` |
| 58 | `canonical_suites/clbg_binarytrees/pr_core@serial` | CLBG `binary-trees` (unbundled from `storage`): recursive tuple-tree churn | Net `sys.getrefcount` delta `== 0` | `v16`, `cpython` |
| 59 | `canonical_suites/clbg_fannkuch/pr_core@serial` | CLBG `fannkuch-redux`: permutation prefix-flip loop (zero benchmark-specific slice intrinsic) | General indexed load/store speedup | `v16`, `cpython`, `cpp-o3` |
| 60 | `canonical_suites/polybench_jacobi2d/pr_core@serial` | PolyBench `jacobi-2d` (annotations stripped): 2D 5-point stencil | 5-point bounds checks merged via unsigned `ult` | `v16`, `cpython`, `cpp-o3` |

*`extended.toml` (+8 = **17**)*: `awfy_richards`, `awfy_list`, `awfy_sieve`, `awfy_queens`, `awfy_storage`, `awfy_permute`, `clbg_fasta`, `polybench_gemm`.

### 4.10 Dimension 10: `realworld_composites` (`5` PR `@serial` · `13` Extended)

| # | Authoritative Case ID | Engineering Domain & Composed Mechanisms (`work_units` weighted) | Capability-Aware Causal Gate | Columns |
|:-:|---|---|---|---|
| 61 | `realworld_composites/crown_v7_pipeline/pr_core@serial` | Crown pipeline (§1.2): `sig_table` + `alloc_virt` (`pt_alias is pt`) + `val<locked_tok>` + index-131 relay + `widened_cutpoint_mask` | Verifies serial composition in §1.2. Threaded interleavings require §2 | `v16`, `cpython` |
| 62 | `realworld_composites/json_recursive_parser/pr_core@serial` | Recursive-descent JSON parser + nested object-tree query | String slicing, small-method dispatch, and object construction | `v16`, `cpython` |
| 63 | `realworld_composites/tessera_keyed_sort/pr_core@serial` | `15,000` unslotted plain objects composite key extraction (`-0.0/+0.0` total order) + `#27` Tessera `RadixOrder` | Bit-exact stable-order digest vs `cpp-o3`; included in $\eta_{\text{ref}}$ | `v16`, `cpython`, `cpp-o3` |
| 64 | `realworld_composites/binary_vlq_smf_codec/pr_core@serial` | Binary wire codec: VLQ decode -> plain heap objects -> dict grouping -> re-encode | Byte-identical SHA-256 vs `cpp-o3`; included in $\eta_{\text{ref}}$ | `v16`, `cpython`, `cpp-o3` |
| 65 | `realworld_composites/csr_graph_dijkstra/pr_core@serial` | Sparse CSR adjacency + pure Python binary min-heap Dijkstra shortest paths | Exact distance digest vs `cpp-o3`; included in $\eta_{\text{ref}}$ | `v16`, `cpython`, `cpp-o3` |

*`extended.toml` (+8 = **13**)*: `crown_v7_pipeline/ft_core@t4` (`composite_strip_deopt_315t`) plus skewed, deep-nesting, and adversarial-distribution variants of `#62..#65`.

> **Catalog cardinality**
> - **PR Dual-ABI Total**: `--lang py315` runs Dimensions `1..7, 9..10` = `6 + 7 + 6 + 7 + 6 + 9 + 5 + 9 + 5 =` **`60` `@serial` cases**; `--lang py315t` runs Dimension `8` = `5 @t4 + 5 @serial =` **`10` free-threaded cases** ([shard counts owned by §5.2](#52-schema-valid-dual-abi-foundry-toml-contracts)), targeting **`65` distinct core mechanisms** (`70` PR measurements, `20` cases carrying `cpp-o3` peer columns for $\eta_{\text{ref}}$).
> - **Extended Total**: `12 + 14 + 12 + 14 + 14 + 44 + 10 + 15 + 17 + 13 =` **`165` authoritative dual-axis cases**, asserted by `_registry.py` unit tests.

## 5. Dual-ABI Directory Layout, Foundry TOML Contracts, and Subprocess Budget

### 5.1 Single-Authority Benchmark Directory Tree

```text
bench/
├── py315/
│   └── catalog.toml                   # --lang py315: uv_args = ["--python", "3.15"] (stock GIL ABI, 60 @serial cases)
├── py315t/
│   └── catalog.toml                   # --lang py315t: uv_args = ["--python", "3.15t"] (Py_GIL_DISABLED=1 ABI, 10 ft_core cases)
├── plans/
│   ├── local.toml                     # 32 Cases · pairs = 10 · fast local paired verification
│   ├── continuous.toml                # Stock GIL PR plan (--lang py315 --plan continuous): 60 @serial cases
│   ├── continuous_315t.toml           # Free-threaded PR plan (--lang py315t --plan continuous_315t): 10 ft_core cases
│   └── extended.toml                  # 165 Cases · blocks = 9 · dual-anchor main & nightly matrix
├── cpp/
│   └── bench_ref.cpp                  # nanobind C++20 -O3 peer (_bench_ref, FREE_THREADED, 20 isomorphic cases)
├── tools/
│   ├── zero_tax_veto.py               # Same-core 31-pair AB/BA cold-path veto (median <= 1.005x, CI99_high <= 1.015x)
│   ├── audit_conformance.py           # Tier-0 non-timed causal gate: audit_armed, tracemalloc, v16.debug.snapshot
│   ├── verify_bundle_gates.py         # CI99 3.5% / (1/0.965) veto, positive geomean split, Δhot_code_bytes <= +15%, @t4/@serial >= 3.4x
│   └── adversarial_canary.py          # D19 4-way semantic-preserving AST anti-narrowing canary
└── python/
    ├── benchkit.py                    # benchkit.ipc.v1 protocol (zero sys.addaudithook)
    ├── worker.py                      # < 95 lines: lazy-imports suites.<operation> per case_id
    └── suites/
        ├── _registry.py               # Single authority: BenchCase, BuildCapabilityContext, PRIM_OBLIGATION_MAP (prim_op x val_rep)
        └── {zero_tax_lifecycle, scalar_algebra, callable_dispatch, object_layout_sroa, container_bytes_str, strip_simd, deopt_exceptions, free_threading_315t, canonical_suites, realworld_composites}.py
```

### 5.2 Schema-Valid Dual-ABI Foundry TOML Contracts

Foundry `cli.ts` resolves `--lang py315` to `bench/py315/catalog.toml` and `--lang py315t` to `bench/py315t/catalog.toml`, while both catalogs declare `language = "python"` plus complete `[[implementations]]` and `[[operations]]` tables conforming strictly to Foundry's `catalogSchema`:

```toml
# bench/py315/catalog.toml — Stock CPython 3.15 (GIL) Lane (--lang py315)
# SPDX-License-Identifier: MIT
schema = 1

[project]
id = "v16-py315"
title = "V16 Stock CPython 3.15 JIT"
repo = "Yikai-Liao/v16"
primary = "v16"
language = "python"
library_paths = ["cpp", "python"]

[build]
type = "python"
uv_args = ["--python", "3.15"]
worker_relpath = "bench/python/worker.py"
worker_args = ["--worker", "--lane", "py315"]

[[axes]]
id = "workload"
label = "Workload"

[[axes]]
id = "regime"
label = "Regime"

[[implementations]]
id = "v16"
label = "V16 Native JIT (CPython 3.15)"
role = "primary"
language = "python"

[[implementations]]
id = "cpython"
label = "Stock CPython 3.15"
role = "reference"
language = "python"

[[implementations]]
id = "cpp-o3"
label = "C++20 -O3 (nanobind)"
role = "peer"
language = "cpp"

[[operations]]
id = "zero_tax_lifecycle"
label = "Zero-Tax Cold Path & Lifecycle"
reference = "cpython"

[[operations]]
id = "scalar_algebra"
label = "Scalar Algebra & Precision"
reference = "cpython"

[[operations]]
id = "callable_dispatch"
label = "Callable Dispatch & sig_table"
reference = "cpython"

[[operations]]
id = "object_layout_sroa"
label = "Object Layout & Virtual SROA"
reference = "cpython"

[[operations]]
id = "container_bytes_str"
label = "Containers, Bytes & Unicode"
reference = "cpython"

[[operations]]
id = "strip_simd"
label = "PEP 3118 & List Strip-SIMD"
reference = "cpython"
unit = "bytes"
primary_display = "throughput"

[[operations]]
id = "deopt_exceptions"
label = "Boxed Relay & Exception Unwind"
reference = "cpython"

[[operations]]
id = "canonical_suites"
label = "Canonical Literature Suites"
reference = "cpython"

[[operations]]
id = "realworld_composites"
label = "Real-World Composite Pipelines"
reference = "cpython"
```

```toml
# bench/py315t/catalog.toml — Free-Threaded CPython 3.15t Lane (--lang py315t)
# SPDX-License-Identifier: MIT
schema = 1

[project]
id = "v16-py315t"
title = "V16 Free-Threaded CPython 3.15t JIT"
repo = "Yikai-Liao/v16"
primary = "v16"
language = "python"
library_paths = ["cpp", "python"]

[build]
type = "python"
uv_args = ["--python", "3.15t"]
worker_relpath = "bench/python/worker.py"
worker_args = ["--worker", "--lane", "py315t"]

[[axes]]
id = "workload"
label = "Workload"

[[axes]]
id = "regime"
label = "Regime"

[[implementations]]
id = "v16"
label = "V16 Native JIT (CPython 3.15t)"
role = "primary"
language = "python"

[[implementations]]
id = "cpython"
label = "Free-Threaded CPython 3.15t"
role = "reference"
language = "python"

[[operations]]
id = "free_threading_315t"
label = "Free-Threaded 3.15t Concurrency & Scaling"
reference = "cpython"
```

```toml
# bench/plans/continuous.toml — Stock CPython 3.15 PR plan (--lang py315 --plan continuous, shards = 2 × 30)
# SPDX-License-Identifier: MIT
schema = 1
name = "continuous"
executions = ["serial"]
shards = 2
pairs = 16
warm_ms = 25
window_ms = 90

# Matches the 60 non-ft_core @serial cases registered in bench/py315/catalog.toml
[[include]]
axes = { regime = ["pr_core", "short_64", "strip_256k", "inplace_alias", "hazard_overlap", "strided_2d"] }
executions = ["serial"]
```

```toml
# bench/plans/continuous_315t.toml — Free-Threaded CPython 3.15t PR plan (--lang py315t --plan continuous_315t, shards = 1 × 10)
# SPDX-License-Identifier: MIT
schema = 1
name = "continuous_315t"
executions = ["serial", "t4"]
shards = 1
pairs = 16
warm_ms = 25
window_ms = 90

# Matches the 5 @serial + 5 @t4 = 10 ft_core cases registered in bench/py315t/catalog.toml in 1 single matrix shard
[[include]]
operation = "free_threading_315t"
axes = { regime = ["ft_core"] }
executions = ["serial", "t4"]
```

### 5.3 Subprocess Launch Budget and `policy.toml` Recursive Governance

1. **Subprocess Wall-Clock Model (`ubuntu-24.04-arm`, 30-Case `py315` Shard)**:
   - Foundry `runner.ts` spawns `2 (calibration/canary) + 32 (16 AB/BA pairs) = 34` subprocesses per paired case (`1,020` launches per 30-case shard).
   - Three startup tax reductions keep each 30-case shard within **`~1.2–1.6 min` of pure measurement** (`~2.5–3.5 min` end-to-end PR wall clock with `ccache` builds): (a) `worker.py` lazy-imports only `importlib.import_module(f"suites.{op}")`, (b) timed `prepare()` uses closed-form/cached canary digests with zero `v16.disable()` pre-runs, and (c) wrapper scripts invoke `.venv/bin/python` directly without per-launch `uv run` CLI resolution overhead.
2. **Recursive `policy.toml` Coverage & Mixed-PR Hard Veto (D18)**:
   - The pure baseline-seeding PR upgrades [`policy.toml`](../../../policy.toml) `[license].include` and `portable-uv-and-nanobind` globs to recursive `"bench/**/*.py"` and `"bench/cpp/**/*.cpp"`, and drops the duplicate `[code.languages.cpp]` mirror in favor of top-level `[code]` so Foundry `computeCoreCodeDelta` (`loc.ts:206,247`) accepts both `--lang py315` and `--lang py315t` without `Unknown code language` errors.
   - CI `governance` enforces `TRUSTED_BENCH_PATHS = ["bench/**", "policy.toml", ".github/workflows/**"]` and hard-fails any PR lacking the `trusted-bench-governance` label that modifies both `cpp/**` and `TRUSTED_BENCH_PATHS`.

## 6. Four-Tier CI/CD Pipeline

Apply [D20's test admission and rollout](semantic-verification.md#which-tests-earn-a-permanent-place) across tiers. A passing benchmark cannot waive missing semantic evidence.

1. **Tier 0 (Every PR / Push — `macOS ARM64` + `Linux x86_64`)**:
   - Dual-ISA (`arm64` + `x86_64`) `-Wall -Wextra -Werror -pedantic-errors` header check compiling dual-language `<substrate/abi.hpp>` and `<substrate/debug.hpp>` as **both C11 and C++20**, and C++-only `<substrate/prim/ir.hpp>`, `<substrate/prim/ssa_builder.hpp>`, `<substrate/prim/stepper.hpp>`, and `<substrate/runtime/code_pool.hpp>` as **C++20**, plus `nm -u` verifying `0` `Py*` / `_Py*` symbols in `v16_substrate`.
   - `audit_conformance.py` across `3.15` (GIL), `3.15t` (`gil=False`), and `-DV16_PURE_PUBLIC_FALLBACK=1`: verifies [`compile_metrics`](observability-and-debugging.md), `0` dynamic code-object audit events under `audit_armed`, `0` temporary loop allocations from scoped allocation events (use `tracemalloc` peaks only as diagnostics), `0` loop-body `box`/`unbox` ops in `v16.debug.snapshot`, registry completeness plus separate [observed path evidence](semantic-verification.md#release-evidence), and standalone `pytest` `os.register_at_fork` recovery. For dedicated benchmark-hardening or `policy.toml` governance PRs that do **not** touch `cpp/**` or `python/v16/**`, Tier 0 also runs `worker.py --smoke` (determinism, `seed=99991` canary, and digest parity) inside the **`< 35 s` CI budget** ([`.agentic-review.md`](../../../.agentic-review.md)); pure documentation PRs (`docs/**`, `*.md`) run `< 20 s` governance only.
2. **Tier 1 (Engine PRs Touching `cpp/**` or `python/v16/**` — `ubuntu-24.04-arm` Dual-ABI Paired Gate & Loci Preview)**:
   - Runs `--lang py315 --plan continuous` (`60` `@serial` cases) and `--lang py315t --plan continuous_315t` (`10` `ft_core` cases, sharded per [§5.2](#52-schema-valid-dual-abi-foundry-toml-contracts)), plus `zero_tax_veto.py` (`31` same-core `AB/BA` pairs: `median <= 1.005x`, CI99 `high <= 1.015x`).
   - `verify_bundle_gates.py` enforces CI99 `low <= 1.035` latency / `low <= 1 / 0.965` throughput, strips `zero_tax_lifecycle` from the 9-dimension positive geomean, enforces `Δhot_code_bytes <= +15%` and `3.15t` `@t4/@serial >= 3.4x` (`#47`) / `>= 3.3x` (`#48`), and publishes `foundry preview --publish`.
3. **Tier 2 (`main` Push — Stratified Dual-Anchor Tracking)**:
   - Runs 9-block shuffled interleaved subprocesses, archives $\eta_{\text{ref}} = T_{\text{cpp-o3}} / T_{\text{v16}}$ across the `20` compute-isomorphic cases stratified by `(uarch, isa, compiler, abi)`, and records `Geomean(S_positive) / (Core_SLOC / 1000)`.
4. **Tier 3 (Nightly Matrix — Full 165-Case & Race/Fuzz Gate)**:
   - Executes all `165` `extended.toml` cases, 4-way `adversarial_canary.py`, `CPython 3.12 ~ 3.16` + `3.15t + TSan + Py_DEBUG` with `race_pause_scope` + `quarantine_poison`, `force_cutpoint_sweep`, paired cross-mode measurements on identical inputs with actual path coverage and interpreter identity, and 8-thread `1000 Hz` `SIGPROF` `pprof` round-trip symbolization.
