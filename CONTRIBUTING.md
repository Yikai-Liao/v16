# Contributing to V16

V16 is at 0.x; bug reports, CPython 3.15+/3.15t wheel cases, and paired benchmarks are welcome. Agree large compiler scopes first.

- Follow [`AGENTS.md`](AGENTS.md) (commands, judgment rules), [`.agentic-review.md`](.agentic-review.md), [`conformance/semantics.md`](conformance/semantics.md), and [`docs/design/engine.md`](docs/design/engine.md).
- Keep refactors separate from perf PRs; never mix engine paths with `policy.toml`, `bench/**`, or `.github/**`.
- Benchmark authorities: [`bench/py315/catalog.toml`](bench/py315/catalog.toml), [`bench/py315t/catalog.toml`](bench/py315t/catalog.toml), `bench/plans/*` ([benchmarking](docs/development/benchmarking.md)).

## AI, commits, and license

AI assistance is welcome; a human owns every line, test, and measurement. Use Conventional Commits (`<= 64` chars, no period) with DCO sign-off (`git commit -s`). Contributions are [MIT](LICENSE); add `SPDX-License-Identifier: MIT` where required by [`policy.toml`](policy.toml).
