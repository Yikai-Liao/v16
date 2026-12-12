# D20. Verifying V16 from Python to installed code

**Decision.** Treat the [semantic contract](../../../conformance/semantics.md) as the source of obligations. For every supported entry, prove that the generated code is safe to execute and that its observations are allowed by stock CPython. Connect those proofs to the actual compiler and installed bytes. Test the assumptions at each connection against independent implementations.

This document sets acceptance criteria. The [post-store lemma](PostStore.lean), [comparison analysis](prove_mixed_compare.py) and [0.x replay](numeric_replay.py) illustrate three different kinds of evidence. The full verification system is proposed work.

## Two top-level theorems

[Microsoft SafeJIT](https://microsoft.github.io/SafeJIT/) links a functional JIT model, separation-logic specifications at instruction addresses, generator proofs and the [final binary theorem](https://microsoft.github.io/SafeJIT/lean/SafeJIT/X86/Sep/SafeFinal.lean.html). It reasons about executable bytes on Sail ISA models, including future generated code. Its [paper](https://arxiv.org/abs/2611.28436) distinguishes freedom from crashes from language correctness. V16 needs both properties. A comparison that safely chooses the wrong branch violates only the second.

Fix the host build, ABI, ISA, operating system and allowed environment behavior. Quantify over well-formed inputs, all permitted aliases, arbitrary feedback and invalidation histories, and every admitted schedule. Include failed compilation, guard misses, exceptions, unsupported operations and nested entries. Rejecting specialization must preserve the original call.

| Claim | What must hold for every execution |
|---|---|
| **Execution safety** | Every reachable state is terminal or can take a permitted step. Each access has a live owner, bounds, alignment and permission. Every transfer has a valid target, stack and calling convention. Every fetched instruction belongs to a published, synchronized, pinned generation. Exits leave resources in the state promised to the caller. |
| **Python behavior** | Project away compiler bookkeeping. Every observable V16 trace must be a legal stock trace from the corresponding input graph. For deterministic execution require equal observations, including the return or raised exception. Match each finite prefix and preserve termination under the same progress assumptions. An infinite sequence of internal steps cannot replace a completing Python operation. |

A safely handled host exception is an allowed outcome. A prefix that repeats a store after deoptimization is observable even if the final bytes match.

The observation includes value **and type**, specified float bits, the reachable object graph up to identity-preserving renaming, mutations, callbacks, finalization, exception and frame state, audit and monitoring events, and externally visible resource ownership. For races compare legal histories at the host's synchronization points. Requiring the same scheduler order on two independent runs would reject legitimate executions.

**Trusted boundary.** Model CPython calls, third-party wheels, the OS and hardware by versioned preconditions, effects and postconditions. Include re-entry, rejection and errors. Record assumptions about the ISA model, memory model, floating-point environment and resource limits. A conforming extension may call back, mutate objects and raise. Do not assume it preserves a specialization. Check these contracts with real builds and independent C extensions. A wheel linked into CPython cannot inherit a theorem about a freestanding executable. List every unverified component and every remaining shared assumption, including the checker and the statement decoder.

## How the proofs compose

Relate a source configuration to each implementation state at an entry, an observable event, a loop header and every exit. Give each relation a map for live values, aliases, ownership, the exception stack, dependency generation and the **first unperformed operation**. Include committed events in the relation. A state with the right locals after two identical writes can have the wrong history.

For each implementation step prove preservation of the relation and the visible trace against zero or more source steps. Supply a decreasing measure for internal steps that consume no source work. Prove establishment on entry, preservation on back edges and agreement on every terminal outcome. Calls temporarily transfer resources under the callee contract. A callback must re-establish any facts the caller reuses. Link the lemmas along actual control flow, including cycles through the host. A premise discharged by assuming the same claim in a different module leaves the proof open.

| Boundary and owner | Proof obligation | Independent test and a change it must detect |
|---|---|---|
| Bytecode and entry (D1, D2, D6) | Simulation from the versioned bytecode semantics through decoding, stack effects, inline caches, exception ranges and joins into `resume_graph`. Feedback proposes facts. Guards establish them. | Run stock and the boxed graph on the same fresh input. Vary specialization history and extended operands. Move a handler endpoint or trust a stale hint. |
| Optimization (D1, D7) | Every pass preserves observations, definedness and exits. Validate dominance, range and alias facts on all predecessors and after callbacks. Prove induction for loops, including zero trips. | Execute both graphs, bisect the first differing event and disable the implicated pass. Remove a guard on one predecessor or hoist a raising expression out of a zero-trip loop. |
| Object graph and C ABI (D1, D5, D6) | Separate owned, borrowed, locked and virtual objects. Track identity independently of payloads. Prove promotion, layout, argument ownership, re-entry and cleanup on every edge. | Exercise real vectorcall and C-to-JIT callbacks, aliases, weakrefs and finalizers. Merge two equal objects or drop a promotion across a callback. |
| Buffers and strips (D7) | Prove access bounds, dependence order, scalar prefix equivalence, first failure, tail masks and export balance for every legal width. | Use overlapping views of a single exporter, partial tails and an intervening resize. Move a store past the failing lane. |
| Continuation and observation (D5, D8–D10) | Prove a native prefix followed by recovery refines the uninterrupted source, including unwinding, live frames and the next unobserved event. | Force both sides of each effect and compare with natural exits under tracing and nested exceptions. Move a resume PC across a write or duplicate a line event. |
| Publication and reclamation (D2–D4) | State the linearization points and memory orders. Prove that pin, invalidation, retirement, reuse, fork and teardown preserve ownership. Prove progress separately under explicit fairness assumptions. | Force invalidation between lookup and pin, delay the last reader and reuse the slot. Drop the epoch recheck. Bound and publish explored schedules separately. |
| Machine code and diagnostics (D4, D6, D8, D11–D13) | Prove register allocation, spills, calls, relocations, instruction selection, executable publication, unwind and PC maps against each ISA and ABI. Account for faults inside prologues and stubs. | Independently decode final bytes, execute on both physical ISAs, unwind at instruction boundaries and correlate events to that invocation. Corrupt a spill, branch displacement or unwind rule. |
| Measurement (D14–D19) | Validate input identity, capability routing, oracle isolation, unit accounting and the mapping from execution to reported claims. Timing and latency targets need measurements. | Disable native entry, substitute serial execution for a threaded run or corrupt a digest. The corresponding claim must fail even with identical wall times. |

Keep the [four existing layers](verification-and-benchmarks.md#2-four-layer-concurrency-race-and-deoptimization-verification) as complementary implementation checks. A race-free sample cannot prove a memory-order invariant. Model checking two epochs cannot establish wraparound safety. Specify unbounded invariants and check bounded instances against them.

## From a rule to a particular compilation

1. **Prove the model once.** Define executable semantics for the boxed graph, optimized graph, machine operations, exit maps and host transitions. Give each transformation a quantified theorem with explicit side conditions. Prove a precondition is satisfiable and show each claimed outcome is reachable or justify its exclusion.
2. **Validate the application.** Use [D10](observability-and-debugging.md) to locate a transformation in a test compilation. Independently read both graphs, all incoming facts and the exit map. Check the actual substitution and guard against the theorem. Invalidate facts after writes, calls and suspension. A compiler assertion that it applied a named rule supplies no proof. Reuse `verify_graph` for structural admission. Keep proof search offline.
3. **Bind the machine result.** Check the final bytes after branch relaxation, relocation and address-dependent fixups, together with their entry points, data, unwind tables and generation. Relate those bytes to the machine operations via an independent ISA model. Check page permissions and instruction-cache synchronization through publication and retirement. Agreement between emitters and a shared machine interpreter can miss the same bad lift.
4. **State the scope.** An offline certificate for one captured compilation covers that instance. For arbitrary future outputs prove the shipped generator refines the model for every input, or prove a validator sound and enforce its acceptance on every output before publication. Account for the validator, loader and metadata in either argument. Sampling, a source proof alone and a wheel hash alone cannot establish this claim. Measure any production validation cost against D2. Decline an unsupported specialization before effects.

Publish a navigable chain from the reviewed claim through definitions, proof dependencies and remaining assumptions to the source site, graph change, machine range, replay and artifact digest. Use cold side tables or offline records. No solver, proof objects or tracing fields belong in hot SSA nodes.

## The leanker boundary

Use [leanker](https://github.com/Yikai-Liao/leanker/tree/b5e4c486448cbc855eec7473fa06d5db9a808805) as the proposed independent checker for proof terms. V16 owns the semantics, the statements and the mapping to artifacts. leanker owns generic term checking and reusable proof construction. Neither the C++ compiler nor an agent proposing a proof gets to choose the statement that counts as success.

* **Seal the claim independently.** A reviewed manifest binds the theorem kind, canonical elaborated type with universe parameters, transitive definitions, admitted axioms, target configuration and artifact identity. Compare the imported declaration to that expected type in a pinned environment. Reject an altered definition under the same name, a strengthened precondition or weakened conclusion, a missing body, an unapproved axiom (including `sorryAx`), a dependency cycle or a stale result. Recheck changed proofs and their axiom closure even when the public type stays fixed.
* **Keep proof search replaceable.** The [current kernel](https://github.com/Yikai-Liao/leanker/blob/b5e4c486448cbc855eec7473fa06d5db9a808805/rust/leanker/src/tc.rs#L389-L411) checks terms. The [proposed solving layer](https://github.com/Yikai-Liao/leanker/blob/b5e4c486448cbc855eec7473fa06d5db9a808805/docs/design/lk-proposal.md) would construct them. Start with inductive simulation and ownership lemmas, then add certifying arithmetic, bit-vector and IEEE operations. For finite problems a solver may find a witness or produce a certificate for a proved checker. Replay witnesses against the source semantics. A bare `unsat`, timeout or failed translation supplies no kernel proof.
* **Qualify a replacement by domain.** Run the same obligations and deliberately broken variants with the candidate producer. Require independent checking of every claimed proof, concrete replay of counterexamples, rejection of invalid certificates and no lost obligations. Record unsupported cases, time and memory. Remove the external solver for a domain when these checks pass. Cross-check exported terms with a pinned upstream Lean kernel during qualification. Shared encodings still require independent review.

A release record separates the expected claim and its evidence. The contract owner supplies the claim before a run. Producers can only attach evidence to its digest.

| Record | Required fields |
|---|---|
| Claim | Contract revision, canonical proposition and definitions, allowed assumptions, configuration, required scope and outcomes |
| Proof | Claim digest, proof term, dependency closure, checker version, actual axioms, model or validated instance or universal scope |
| Execution | Claim digest, artifact and input identity, schedule, requested and observed sites, independent observations, negative control and result |

Reject a record whose digest, scope or configuration disagrees with the claim. A witness for one site cannot discharge another site by sharing a rule name.

### A post-store composition lemma

[PostStore.lean](PostStore.lean) quantifies over a source state `S`, a native state `N`, a relation, a store, a decoder and an arbitrary suffix `k`. If the store preserves the relation and decoding any related state restores its source observations, every postcondition on the source suffix holds for the recovered suffix. Instantiate the decoder premise with observations that include the entire event history. For a lossy representation, use a quotient by observable equivalence or prove a restricted class of observations. The lemma does not prove either premise for V16, or cover a store that raises.

A local single-worker experiment checked a hand-encoded NDJSON term for the lemma with an empty axiom list. The temporary build adapted parallel iterator calls to the available dependencies. It exercised the term checker, leaving Lean source elaboration and the exporter unverified. The same proof failed when the conclusion replayed the write or decoded the old state. A valid proof of `∀ P : Prop, P → P` under the **same name** passed the [current name check](https://github.com/Yikai-Liao/leanker/blob/b5e4c486448cbc855eec7473fa06d5db9a808805/rust/leanker/src/import.rs#L215-L244). This is why a statement check must be independent of proof generation. Reproduce these controls alongside the first end-to-end compiler claim.

## Release evidence

[SQLite's test strategy](https://www.sqlite.org/testing.html) combines independent harnesses, fault injection, fuzzing, mutation and coverage. [TH3](https://www.sqlite.org/th3.html) targets the deployed library and reports full branch and modified condition/decision coverage (MC/DC) for its core. V16 adopts that core target and adds compiler-specific requirements for transformations, generated branches and recovery. Publish the scope and remaining gaps with every result.

* **Name the denominator before running.** Derive obligations from the public semantics, supported lift and rewrite rules, reachable exits and configuration manifest. Use the catalog to find inputs. A missing implementation or test cannot remove its own obligation. For each supported ABI, GIL mode, ISA and build, show required, exercised, missed, unsupported and justified unreachable obligations. Require reviewed reasons tied to the exact revision for exclusions. Publish raw totals including exclusions. Never pool lanes to hide a hole.
* **Measure decisions.** Require 100% of reachable core branches and MC/DC for each supported configuration, including individual mask bits. Keep the witness pairs showing each condition independently changes its decision. Separately require both outcomes of every feasible generated guard family, including the exit after an effect. Separate registration, native reach, independent observation, fault detection and proof scope for each obligation. A dry run, a global counter or a neighboring function's hit cannot establish execution.
* **Test the shipped artifact.** Measure structural coverage on an instrumented sibling. Replay the same minimized inputs on the unmodified release wheel using public operations on real hardware. Require matching observations with stock. Associate each result with the wheel digest, source revision, interpreter, flags, input, warmup and schedule. Record the path evidence available on each build separately. Never transfer an instrumented hit to the release binary by assumption.
* **Break each critical assumption.** In isolated test builds, remove a necessary guard, change a rounding mode, drop an ownership promotion, move a resume position across a store, or let a stale dependency survive. Require a passing original, confirmed reach of the changed decision, and a failing independent assertion for the intended reason. Block on surviving non-equivalent correctness mutations. Account separately for unreachable, equivalent, performance-only, invalid builds and inconclusive runs. Replacing all native code with fallback must fail the coverage check even if outputs agree.
* **Exercise failures during recovery.** Sweep the ordinal of each fallible allocation, materialization, export and publication step along the normal execution and newly exposed cleanup paths. Stop a sweep when the requested ordinal is beyond the last observed site. Run once with a single failure and once with persistent failure. Combine a primary exception with a cleanup failure. Check the specified error chain, exactly-once effects, balanced references, locks, exports and pins after drain, and a successful subsequent call. Use deterministic schedule barriers around publication, invalidation, pinning and reclamation. Run TSan separately from ASan/UBSan.
* **Search interactions.** Mutate a valid source program together with its input graph and execution history. Include aliasing, branch joins, changes after warmup, watcher invalidation, callback timing and partial final strips. Replay with each implicated pass disabled in turn. Minimize while preserving the divergent observation **and** the path that caused it. Retain the seed, schedule and first differing boundary.

## Which tests earn a permanent place?

Start with an existing property and its smallest distinguishing inputs. Admit a new test when it reproduces a defect, covers a missing contractual transition or independent decision, detects a fault that survived, supplies an independent oracle, or replaces more expensive evidence. Require the failure before the fix or a demonstrated negative control. Apply the same rule to generated and handwritten tests.

For each family, report what would go undetected if the family were removed. Keep a relation from each retained input to the obligations, decision pairs and mutations it distinguishes. Preserve historical counterexamples and independent checks across different failure boundaries. Among interchangeable witnesses keep the smallest deterministic set with the lowest measured run and diagnosis cost. Remove a candidate only after replay confirms that all obligations, complete MC/DC pairs and fault detections survive. Keep bulk fuzz inputs outside the reviewed tree. Test count and generated lines earn no credit.

**Example.** In [case 9](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/bench/python/suites/scalar_algebra.py#L22-L28), invert `nan < i` for all 256 iterations. With seeds 1 and 99991 on CPython 3.15.2 the original and mutant produce identical [canonical bytes](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/bench/python/suites/_registry.py#L79-L87). Adding the smallest subnormal to either starting total rounds back to that total. Adding negative zero does too. Observe the count of taken branches in the correctness run and require 0 versus 256 before crediting this predicate. Adding seeds with the same blind spot earns nothing.

## Adoption and release decisions

1. **Inventory and calibrate.** Give every obligation a stable contract and revision, its feasible configurations, owner, required proof scope, independent observation and a falsifying change. Audit the checker itself with a changed statement, an illicit axiom, an inconsistent guard, missing trace data and a stale artifact. Each must lose credit for the right reason.
2. **Close one complete path.** Use [the aliased store and failing division](verification-and-benchmarks.md#13-continuation-acceptance). Link the lift, effect order, post-store lemma premises, decoder, host handler and actual machine sites. Verify a normal return too. Force a callback that invalidates a dependency, a cleanup failure and retirement with a pinned reader. Require the first broken link to be identified when moving the resume position, deleting the pin or corrupting the spill. A missing link stays open even when the final output matches.
3. **Expand by contract.** Run affected witnesses, proof checks and negative controls on each PR. Invalidate all dependent evidence on changes to shared lowering, the host, checker or definitions. Exercise interactions across boundaries nightly with broad mutation, fault sweeps and joint fuzzing. Minimize new failures on the path that triggered them.
4. **Qualify releases.** Replay each claimed configuration and publish the evidence and exclusions. A missing required path, unresolved assumption outside the declared trusted base, failed proof, unexplained surviving mutation or inconclusive required run blocks qualification. Legacy gaps stay visible. New specializations must meet their declared obligations before enablement. Reserve a whole-compiler claim for closure of both top-level theorems.

## Appendix. A numerical counterexample

### Why a green run can miss a wrong branch

Consider `x > f` for an exact Python integer and an exact float. With `x = 2**53 + 1` and `f = float(2**53)`, Python takes the branch. Rounding `x` first makes the operands equal. A loop counting the next 1,024 integers starting at `x` loses one match.

Three existing checks can all miss this defect.

* The [catalog audit](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/bench/tools/audit_conformance.py#L15-L49) can report 100% from names and case IDs before the engine loads. A pair such as `(compare, f64)` leaves the other operand, predicate and prior conversion unspecified.
* The [machine interpreter](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/cpp/tests/mach_oracle.hpp#L459-L464) correctly rounds the integer and [compares the resulting doubles](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/cpp/tests/mach_oracle.hpp#L535-L538). Both emitters could agree with it. The error occurred [when the compiler chose those instructions](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/cpp/src/v16/flat_ssa/ops.cpp#L522-L539).
* [F-07](https://github.com/Yikai-Liao/v16/blob/9c06a8a700ebb29525d658af8cfa8b7dce2d3bb4/tests/test_formal_soundness.py#L484-L654) replays concrete numerical regressions. It checks mixed `min(1, 1.0)` and float value bits. The lost integer bit and the identity of two equal float inputs require different observations.

The first independent reference is unmodified CPython. Preserve the source operation before any conversion. Comparing two descendants of the same lossy lift cannot validate that lift.

### A worked proof and a native replay

Run from the repository root. The solver is a pinned, isolated development dependency. The replay uses an installed 0.x wheel and starts the same executable with `-I -S` for the stock arm.

```sh
uv run --no-project --python 3.15 docs/proposals/prim-architecture/prove_mixed_compare.py
PYTHON_JIT=0 uv run --no-sync python docs/proposals/prim-architecture/numeric_replay.py
```

The SMT experiment compares the [D1 rules](prim-ir-and-abi.md#numeric-lowering) with exact ordering in an [SMT floating-point sort](https://smt-lib.org/theories-FloatingPoint.shtml) with 11 exponent bits and 64 significand bits. It represents every signed 64-bit integer and every finite binary64 value exactly. IEEE comparison also covers both zeros, infinities and unordered NaNs. This models the value relation for exact built-ins. It excludes subclass dispatch, floating-point environment changes, object lifetimes and code generation.

1. **Try to falsify the rule.** Ask for an input satisfying the guard on which source and replacement disagree. Require a satisfiable guard. A confirmed counterexample rejects the rule. Timeout or `unknown` leaves it unproved. An unsatisfiable difference establishes equivalence within the stated model.
2. **Check the checker.** Remove the range guard while fixing only the threshold. Require the solver to recover a failing integer and replay it in Python. Replacing floor by truncation must also fail for a negative fraction. These controls catch a rounded reference or an overconstrained input domain.
3. **Check the implementation separately.** The replay compares types, exact hexadecimal finite values and signed zeros, exception classes and arguments, and the selected object relative to the inputs. It reports per-call 0.x counters separately. Exit 1 means divergence, expected on the affected 0.x build. Exit 2 means matching outputs with unconfirmed native execution. Even exit 0 leaves the exact rewrite site unconfirmed until the compiler supplies the evidence below.

The solver checks lossless conversion on the guarded interval and the projected `>` and `==` predicates over the full signed-i64 × binary64 domain. The other replay cases expose separate obligations. Division, power, libm and identity require separate arguments.
