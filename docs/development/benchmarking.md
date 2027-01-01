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

Keep the workload set, targets, inputs and measurement windows fixed between base and candidate. Include an independent real Python program outside the tuning set. Report the interpreter, ABI, ISA, revisions, repeats and uncertainty. Separate cold start, compilation, warm throughput and deliberately unsupported calls.

- **Exposure:** identify expensive missed functions from stock execution time, not opcode counts. Keep uncompiled cases in the denominator. Report whether all, some or none of the declared targets have a clean [native witness](../../AGENTS.md) over the measurement window. Missing targets or zero calls are not evidence. Summed counters can hide a completely uncompiled outer function. This is target participation, not a call coverage percentage. To claim every call ran natively, additionally reconcile native returns against an independent call count for each target. If counts are unknown, leave call coverage unknown.
- **Speed floor:** report end-to-end stock/V16 ratios, the slowest cases, lower decile and number of regressions alongside the geomean. Retain mixed workloads, exception paths, repeated misses and deopts. Check the existing fastest workloads separately against base; a coverage gain does not excuse a peak regression. Before measurement, the slice owner must name the affected cohorts and uncertainty method. Block a confirmed regression against base in either the slow tail or existing fast paths, even when the geomean improves. Investigate noise with paired runs rather than changing the workload.
- **No benchmark specialization:** names may select fixtures and label diagnostics, never control compiler admission, guards, lowering or dispatch. Reject equally specific data, shape, range and source-pattern fingerprints. Perturb names, values, types, sizes and control flow; check results, exceptions, per-function counters and timing. A passing canary is evidence on those variants, not proof of generality.

Measure deliberate exits separately: verify the expected deopt or fallback counter delta, zero native credit for that call, and recovery. Never remove an exit from a mixed workload's totals.

The `v16.honest_leaderboard.v1` aggregate is a historical participation metric, not proof of full coverage. Supply per-target window deltas and paired case results separately wherever the runner does not report them. Change measurement or gate code only in an isolated governance PR.

## Rules

- Seed-derived inputs, exact parity vs `with v16.disabled():`, physical units (`bytes` or `calls`).
- `honest_leaderboard.py` keeps uncompiled/fallback cases in every geomean; native attribution uses `v16.inspect(fn)`.
- Never edit `policy.toml`, `bench/**`, or `.github/**` in optimization PRs.
