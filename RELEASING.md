# Versions and releases

V16 versions the Python package (`pyproject.toml`) and the CMake project (`CMakeLists.txt`) together as a single SemVer release because the `_v16` extension embeds `v16_substrate` directly.

| Object | Identifier | Identifies |
|---|---|---|
| Python package & native extension | SemVer, tag `v0.0.1` | Public `v16` Python API, CLI, CPython 3.15+ JIT engine, and `v16_substrate` |
| Repository | Full Git commit | Source, tests, conformance specification, docs, and benchmarks together |

Changes to documentation, governance configuration, or benchmarks alone do not require a package release.

## Compatibility

| Change | From 1.0 | During 0.x |
|---|---|---|
| Bug fix or internal optimization keeping every semantic and API contract | Patch | Patch |
| New public API, CLI flag, or supported CPython minor version | Minor | Minor |
| Removed public API or dropped CPython minor version | Major | Minor, with migration notes |

Public contracts are defined in [`conformance/semantics.md`](conformance/semantics.md): semantic equivalence with stock CPython 3.15+, `sys.getrefcount` invariance, watcher invalidation, deoptimization and exception safety, and C-extension wheel ABI compatibility. Performance changes never determine the SemVer increment.

## Release checklist

1. Confirm all CI lanes (`governance`, `macOS (ARM64)`, `Linux (x86_64)`) are green at the release commit. Performance is accepted per pull request ([contributing](CONTRIBUTING.md#performance-changes)), so a release does not require a separate manual benchmark gate.
2. Verify that `pyproject.toml`, `CMakeLists.txt`, and `python/v16/__init__.py` (`__version__`) agree on the release version, and that `uv.lock` and `bun.lock` are up to date.
3. Draft release notes from pull requests merged since the previous tag, grouping user-visible breaking changes, additions, fixes, and measured performance changes (citing each PR's paired verdict). Omit pure `ci`, `build`, `docs`, `refactor`, `test`, and `chore` commits unless user-visible.
4. Create an annotated tag (`git tag -a vX.Y.Z --cleanup=whitespace -F notes.md`) and push it to `origin`. Never move or replace a published tag; fix a defective release with the next patch version.
