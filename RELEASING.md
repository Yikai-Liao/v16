# Versions and releases

`pyproject.toml`, `Cargo.toml`, and `python/v16/__init__.py` share one SemVer version; `tools/repo_guard.py` enforces parity automatically. Contracts live in [`conformance/semantics.md`](conformance/semantics.md).

- **0.x SemVer:** patch for fixes/internal opts; minor for API/CLI/CPython changes or breaking changes with notes. Docs/bench/governance-only edits need no release.

## Checklist

1. Confirm `.github/workflows/ci.yml` (`governance`, `scope`, `test`, `test-315t`, `rust-safety-gates`, `rust-miri-strict-provenance`, `ci-ok`, `pr-benchmarks-py315`, `pr-benchmarks-py315t`) and `.github/workflows/bench-governance-guard.yml` (`evaluate`) are green.
2. Run `uv run python tools/repo_guard.py` and confirm `Cargo.lock`, `uv.lock`, and `bun.lock` are current.
3. Draft release notes citing paired verdicts for perf changes.
4. Push an annotated tag (`git tag -a vX.Y.Z -F notes.md`). Never move published tags.
