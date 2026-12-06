# Contributing to V16

V16 is at 0.x. Bug reports, CPython 3.15+ wheel-compatibility reports, and paired benchmark measurements on additional ARM64 and x86_64 hardware are welcome. Agree the scope of larger compiler or substrate changes with the maintainer before starting.

## Development

Use Python 3.15+ managed via `uv` (`uv.lock`), a C++20 compiler (`clang++` recommended, with Google Highway), and the Bun version pinned in `package.json`. Install governance tooling with `bun install --frozen-lockfile`; `bun.lock` is the only JavaScript lockfile and `uv.lock` is the only Python lockfile. Run the applicable [local checks](AGENTS.md#commands).

### Refactoring

A refactor reduces the concepts, states, and coordinated edits needed to maintain the compiler: retire obsolete representations and their consumers together, keep benchmark workloads and measurement contracts unchanged, and keep structural cleanup separately reviewable from performance changes.

### Engine changes

Read [shared semantics](conformance/semantics.md), the [engine reference](docs/design/engine.md), and [`cpp/AGENTS.md`](cpp/AGENTS.md) before changing `cpp/src/substrate/` or `cpp/src/pyjit/`.

1. Identify the affected pass, IR contract, or runtime invariant in the reference, source, and tests. Reproduce a bug or bailout before changing codegen.
2. Make the smallest general change. Preserve `v16_substrate` zero-`<Python.h>` isolation, dual-ISA (`arm64` + `x86_64`) parity, zero `nop` instructions, exact `sys.getrefcount` preservation, and safe deoptimization under dynamic mutation.
3. Add focused regression coverage in `cpp/tests/test_substrate.cpp`, `tests/test_v16.py`, or `tests/test_wheel_compat.py`, including differential `v16.verify(...)` checks.
4. Update [`conformance/semantics.md`](conformance/semantics.md) for intentional contract changes and [`docs/design/engine.md`](docs/design/engine.md) when a pipeline boundary or invariant changes.

### Validation

Keep tests focused on semantic equivalence with stock CPython 3.15+, refcount invariance, watcher invalidation, C-extension wheel ABI safety, and dual-ISA machine-code verification. Run from the repository root:

```sh
bun run --silent tools check
bun run --silent tools code HEAD --text
uv sync --locked --no-editable
uv run cmake -B build -DCMAKE_BUILD_TYPE=Release
uv run cmake --build build -j 8 --target test_substrate
./build/test_substrate
uv run python tests/test_v16.py
uv run python tests/test_wheel_compat.py
uv run python bench/python/worker.py
```

Report the invariants verified, commands actually run, and any checks left to CI.

## Performance changes

Pull-request performance acceptance uses paired A/B comparisons against the exact baseline (`bun run --silent tools compare commit HEAD` locally, and Foundry `pr-benchmarks.yml` in CI); see [benchmarking](docs/development/benchmarking.md). Never modify `policy.toml`, `bench/catalog.toml`, `bench/plans/*`, or `.github/workflows/*` in an optimization PR, and never special-case benchmark function names or seed constants. Compare net Core Engine SLOC (`bun run --silent tools code origin/main --text`) against the measured speedup and list any local regressions individually.

## Documentation

[`docs/README.md`](docs/README.md#who-owns-what) maps every fact to one owner; edit the owner, link from everywhere else, and never restate numbers or rules across pages. Keep raw benchmark dumps and experiment chronology outside Git.

## AI-assisted contributions

AI assistance is welcome; a person remains accountable for the whole submission.

- Read and understand every submitted line and be able to explain it in review.
- Follow [`AGENTS.md`](AGENTS.md) and [`.agentic-review.md`](.agentic-review.md).
- Verify changes with tests and `v16.verify(...)`; never estimate or fabricate benchmark numbers.
- A sign-off certifies the whole change, including generated code and license compatibility.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `type(scope)!: summary` (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `ci`, `build`, `chore`, `revert`), imperative lowercase English title with no trailing period (at most 64 characters).

## Sign-off (DCO)

Every commit requires an author-matching `Signed-off-by` trailer certifying the [DCO 1.1](https://developercertificate.org/):

```sh
git commit -s
```

## License

Contributions are licensed under the [MIT License](LICENSE). Include `SPDX-License-Identifier: MIT` in new build, tooling, benchmark, and workflow files covered by `policy.toml`.
