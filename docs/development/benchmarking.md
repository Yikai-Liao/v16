# Benchmarking protocol

Sources of truth:

- Catalogs: [`bench/py315/catalog.toml`](../../bench/py315/catalog.toml), [`bench/py315t/catalog.toml`](../../bench/py315t/catalog.toml)
- Plans: [`bench/plans/continuous.toml`](../../bench/plans/continuous.toml), [`bench/plans/continuous_315t.toml`](../../bench/plans/continuous_315t.toml)
- Registry: [`bench/python/suites/_registry.py`](../../bench/python/suites/_registry.py) (`CASES`, `ENABLED_PRIM_SLICES`)
- Runner & C++20 `-O3` peer: [`bench/python/worker.py`](../../bench/python/worker.py), [`bench/cpp/bench_ref.cpp`](../../bench/cpp/bench_ref.cpp)
- Gates: [`honest_leaderboard.py`](../../bench/tools/honest_leaderboard.py), [`audit_conformance.py`](../../bench/tools/audit_conformance.py), [`zero_tax_veto.py`](../../bench/tools/zero_tax_veto.py), [`adversarial_canary.py`](../../bench/tools/adversarial_canary.py), [`verify_bundle_gates.py`](../../bench/tools/verify_bundle_gates.py)
- Local-only script: [`bench_pretty_midi_vs_symusic.py`](../../bench/local/bench_pretty_midi_vs_symusic.py)

```sh
.venv/bin/python bench/tools/honest_leaderboard.py --quick
.venv/bin/python bench/tools/audit_conformance.py --lane py315
.venv/bin/python bench/tools/zero_tax_veto.py
.venv/bin/python bench/python/worker.py
```

## Rules

- Seed-derived inputs, exact parity vs `with v16.disabled():`, physical units (`bytes` or `calls`).
- `honest_leaderboard.py` keeps uncompiled/fallback cases in every geomean; native attribution uses `v16.inspect(fn)`.
- Never edit `policy.toml`, `bench/**`, or `.github/**` in optimization PRs.
