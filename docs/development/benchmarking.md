# Benchmarking protocol

Sources of truth:

- Catalogs: [`bench/py315/catalog.toml`](../../bench/py315/catalog.toml), [`bench/py315t/catalog.toml`](../../bench/py315t/catalog.toml)
- Plans: [`bench/plans/continuous.toml`](../../bench/plans/continuous.toml), [`bench/plans/continuous_315t.toml`](../../bench/plans/continuous_315t.toml)
- Registry: [`bench/python/suites/_registry.py`](../../bench/python/suites/_registry.py) (`CASES`, `ENABLED_PRIM_SLICES`)
- Runner & C++20 `-O3` peer: [`bench/python/worker.py`](../../bench/python/worker.py), [`bench/cpp/bench_ref.cpp`](../../bench/cpp/bench_ref.cpp)
- Gates: [`honest_leaderboard.py`](../../bench/tools/honest_leaderboard.py), [`audit_conformance.py`](../../bench/tools/audit_conformance.py), [`zero_tax_veto.py`](../../bench/tools/zero_tax_veto.py), [`adversarial_canary.py`](../../bench/tools/adversarial_canary.py)
- Local-only script: [`bench_pretty_midi_vs_symusic.py`](../../bench/local/bench_pretty_midi_vs_symusic.py)

```sh
.venv/bin/python bench/tools/honest_leaderboard.py --quick
.venv/bin/python bench/tools/audit_conformance.py --lane py315
.venv/bin/python bench/tools/zero_tax_veto.py
.venv/bin/python bench/python/worker.py
```

## Coverage and speed floor

Compare base and candidate on fixed workloads, targets, inputs, and windows, plus an independent real Python program outside the tuning set. Report interpreter, ABI, ISA, revisions, repeats, and uncertainty, separating cold start, compilation, warm throughput, and deliberately unsupported calls.

- **Exposure:** rank missed functions by stock time, not opcode counts, and keep uncompiled cases in the denominator. Check per-target [native witnesses](../../AGENTS.md) so summed counters cannot hide an uncompiled outer function; missing targets or zero calls are not evidence. Target participation is not full call coverage—reconcile against independent call counts to claim every call ran natively.
- **Speed floor:** declare affected cohorts and uncertainty method before measurement. Report end-to-end stock/V16 ratios, slow tail, lower decile, regressions, and base's fastest cohort (even if a case drops out of candidate's fastest group) alongside geomean, keeping mixed workloads, exceptions, repeated misses, and deopts. Block confirmed regressions in either the tail or existing fast paths even when geomean improves; investigate noise with paired runs rather than changing workloads.
- **No benchmark specialization:** names select fixtures and label diagnostics only—never compiler admission, guards, lowering, or dispatch. Perturb names, values, types, sizes, and control flow, verifying results, exceptions, per-function counters, and timing.

Measure deliberate exits separately (expected deopt/fallback delta, zero native credit, recovery) and keep them in mixed-workload totals. `v16.honest_leaderboard.v1` tracks historical participation, not full coverage; supply per-target window deltas and paired case results where the runner omits them. Change measurement or gate code (such as `tools/gate.py`) only in an isolated governance PR separate from engine refactors, even when `trusted-bench-governance` is present.

## Rules

- Seed-derived inputs, exact parity vs `with v16.disabled():`, physical units (`bytes` or `calls`).
- `honest_leaderboard.py` keeps uncompiled/fallback cases in every geomean; native attribution uses `v16.inspect(fn)`.
- Never edit `policy.toml`, `bench/**`, or `.github/**` in optimization PRs.
