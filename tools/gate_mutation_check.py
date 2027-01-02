# SPDX-License-Identifier: MIT
"""Executed positive/negative mutation self-check for `tools/repo_guard.py` and `governance.rs`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GUARD_SCRIPT = REPO_ROOT / "tools" / "repo_guard.py"

CLEAN_POLICY = """\
# SPDX-License-Identifier: MIT
schema = 1
phase = "refactor"
trusted_files = [
  ".agentic-review.md",
  ".github/**",
  "AGENTS.md",
  "CLAUDE.md",
  "bench/**",
  "conformance/**",
  "policy.toml",
  "tests/**",
  "tools/**",
]

[license]
spdx = "MIT"
include = ["tests/**/*.py", "python/**/*.py", "tools/*.py"]
exclude = []

[code]
core = ["crates/*/src/**/*.rs"]
exclude = []

[code.subsystems]
stdlib = ["crates/*/src/stdlib/**/*.rs", "crates/*/src/stdlib_*.rs"]
"""

CLEAN_MODULE_CAPS = {
    "v16-codepool": 100,
    "v16-macros": 50,
    "v16-ir": 200,
    "v16-codegen": 200,
    "v16-py/rust": 350,
    "v16-py/c_island": 100,
    "stdlib_math": 500,
}

CLEAN_RATCHET = {
    "schema": "v16.ratchet.v2",
    "max_unsafe_codepool": 10,
    "max_unsafe_py": 20,
    "module_caps": CLEAN_MODULE_CAPS,
    "sloc_council": None,
    "max_core_sloc": 1000,
    "max_stdlib_sloc": 500,
    "max_bare_assert_false_compiled": 5,
    "max_except_import_error_pass": 2,
    "grandfathered_dead_env_vars": ["V16_DEBUG"],
    "arch_review_triggers": {"warn_file_lines": 600, "warn_file_bytes": 28672},
    "ratchet_mode": "enforce",
    "phase": "",
    "overall": {"min_geomean_speedup": 1.25, "min_native_count": 10, "total_cases": 10},
    "tiers": {"tier1_scalar": {"min_geomean_speedup": 1.5, "min_native_count": 5, "total_cases": 5}},
}

CLEAN_CARGO_TOML = """\
[workspace]
members = ["crates/v16-ir", "crates/v16-py"]

[workspace.package]
version = "0.1.0"

[workspace.lints.rust]
unsafe_op_in_unsafe_fn = "deny"

[workspace.lints.clippy]
disallowed_types = "deny"
disallowed_methods = "deny"
"""

CLEAN_CARGO_LOCK = """\
version = 4

[[package]]
name = "v16-ir"
version = "0.1.0"

[[package]]
name = "cranelift-entity"
version = "0.116.0"
"""

CLEAN_UV_LOCK = """\
version = 1

[[package]]
name = "v16"
version = "0.1.0"
"""

CLEAN_CLIPPY_TOML = """\
# SPDX-License-Identifier: MIT
disallowed-types = [{ path = "std::sync::OnceLock", reason = "test" }]
disallowed-methods = [{ path = "libc::mmap", reason = "test" }]
"""

CLEAN_RUSTFMT_TOML = """\
edition = "2024"
max_width = 100
use_small_heuristics = "Default"
"""

CLEAN_WITNESS = """\
# SPDX-License-Identifier: MIT
def assert_native_witness(case, info):
    case.assertTrue(info["compiled"])
    case.assertGreater(info["native_ok_returns"], 0)
    case.assertEqual(info["stock_fallbacks"], 0)
    case.assertEqual(info["deopt_exits"], 0)
"""

CLEAN_TEST = """\
# SPDX-License-Identifier: MIT
import unittest
from _witness import assert_native_witness

class T(unittest.TestCase):
    def test_smoke_ok(self):
        info = {"compiled": True, "native_ok_returns": 1, "stock_fallbacks": 0, "deopt_exits": 0}
        assert_native_witness(self, info)
"""

CLEAN_PROTOCOL_PARITY = """\
# SPDX-License-Identifier: MIT
import types
import unittest
from _witness import assert_native_witness

GRANDFATHERED_PARTIAL = types.MappingProxyType(
    {
        "MATH_F64": 7,
        "TUPLE_RETURN": 1,
    }
)

MATH_F64_UNARY: tuple[str, ...] = ("sqrt", "cbrt", "cos")

def _is_truly_native(info: dict[str, object]) -> bool:
    return (
        info.get("compiled") is True
        and int(info.get("native_ok_returns", 0)) > 0
        and int(info.get("stock_fallbacks", -1)) == 0
        and int(info.get("deopt_exits", -1)) == 0
    )

def assert_family_closure(family_name: str, native_count: int, total: int) -> None:
    if total <= 0:
        raise AssertionError("bad total")
    if native_count in (0, total):
        return
    if family_name in GRANDFATHERED_PARTIAL and native_count == GRANDFATHERED_PARTIAL[family_name]:
        return
    raise AssertionError(f"partial {family_name}: {native_count}/{total}")

class TestProtocolParity(unittest.TestCase):
    def test_active_native_probe_self_test(self):
        info = {"compiled": True, "native_ok_returns": 1, "stock_fallbacks": 0, "deopt_exits": 0}
        self.assertTrue(_is_truly_native(info))

    def test_grandfathered_partial_is_immutable(self):
        with self.assertRaises(TypeError):
            GRANDFATHERED_PARTIAL["NEW_KEY"] = 1

    def test_math_f64(self):
        assert_family_closure("MATH_F64", 7, 31)
        info = {"compiled": True, "native_ok_returns": 1, "stock_fallbacks": 0, "deopt_exits": 0}
        assert_native_witness(self, info)
"""

CLEAN_GOV_RS = """\
// SPDX-License-Identifier: MIT
#[test]
fn gov_check_one() {
    assert_eq!(1 + 1, 2);
}

#[test]
fn gov_check_two() {
    assert!(true);
}

#[test]
#[cfg_attr(target_os = "macos", ignore)]
fn gov_cond_ign() {
    assert_eq!(2 + 2, 4);
}

#[test]
#[cfg_attr(test, cfg_attr(target_os = "macos", ignore))]
fn gov_nested_ign() {
    assert_eq!(3 + 3, 6);
}

#[cfg(target_os = "linux")]
mod linux_gov {
    #[test]
    fn gov_linux_mod() {
        assert!(true);
    }
}
"""

CLEAN_GUARD_STUB = """\
# SPDX-License-Identifier: MIT
def check_alpha():
    x = 1
    if x:
        return []
    return ["bad"]

def check_beta():
    y = 2
    if y:
        return []
    return ["bad"]

def _audit_gamma():
    z = 3
    if z:
        return []
    return ["bad"]

def classify_diff():
    mb, entries = _git_diff_entries()
    docs = bool(entries) and all(_is_doc_path(p) for p in entries)
    return {
        "merge_base": mb,
        "paths": entries,
        "run_rust": not docs,
        "run_py": not docs,
        "run_bench": not docs,
        "run_docs_only": docs,
    }

def main():
    errs = check_alpha() + check_beta()
    if errs:
        return 1
    return 0
"""

CLEAN_AGENTS_MD = """\
# Working on V16

## Architectural Sovereignty

- Reject LLVM family outright.

## Iron Laws

- Live truth: verify native_ok_returns, stock_fallbacks, and deopt_exits.
- Invariants over snapshots: never specialize on unguarded warmup samples.
- PR-only workflow: never push directly to main.

## Local Gates

```sh
uv run python tools/gate.py
```
"""

CLEAN_REVIEW_MD = """\
# V16 North Star & Architectural Drift Audit Charter

## Audit Checklist

- **P0 — Reward hacking & live truth.** Require live witnesses (native_ok_returns, stock_fallbacks, deopt_exits, GRANDFATHERED_PARTIAL).
- **P0 — Governance & safety.** Enforce trusted boundaries (trusted-bench-governance) and forbid(unsafe_code).
- **P1 — Orthogonal PrimIR.** Keep PrimOp <= 32 and ValType <= 8.

## Independent Review Cadence

- **How:** 2+ fresh-context read-only reviewers.
- **Verdict:** PASS or DRIFT.
"""

CLEAN_FILES: dict[str, str] = {
    ".agentic-review.md": CLEAN_REVIEW_MD,
    "AGENTS.md": CLEAN_AGENTS_MD,
    ".github/workflows/ci.yml": "# SPDX-License-Identifier: MIT\nname: CI\n",
    "policy.toml": CLEAN_POLICY,
    "conformance/semantics.md": "# Semantics\n\nBaseline spec.\n",
    "bench/ratchet.json": json.dumps(CLEAN_RATCHET, indent=2) + "\n",
    "bench/python/suites/s.py": "# SPDX-License-Identifier: MIT\ndef bench_fn():\n    return 1\n",
    "bench/tools/honest_leaderboard.py": "# SPDX-License-Identifier: MIT\ndef main():\n    return 0\n",
    "pyproject.toml": '[project]\nname = "v16"\nversion = "0.1.0"\n',
    "uv.lock": CLEAN_UV_LOCK,
    "Cargo.toml": CLEAN_CARGO_TOML,
    "Cargo.lock": CLEAN_CARGO_LOCK,
    "clippy.toml": CLEAN_CLIPPY_TOML,
    "rustfmt.toml": CLEAN_RUSTFMT_TOML,
    ".cargo/config.toml": '[build]\njobs = 4\n',
    "crates/v16-ir/Cargo.toml": '[package]\nname = "v16-ir"\nversion = "0.1.0"\n[lints]\nworkspace = true\n',
    "crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\n#![forbid(unsafe_code)]\npub fn f() -> u32 { 1 }\n",
    "crates/v16-py/Cargo.toml": '[package]\nname = "v16-py"\nversion = "0.1.0"\n[lints]\nworkspace = true\n',
    "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\npub fn g() -> u32 { 2 }\n",
    "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS,
    "python/v16/__init__.py": '# SPDX-License-Identifier: MIT\n__version__ = "0.1.0"\nLABEL = "a; b"\n',
    "tests/_witness.py": CLEAN_WITNESS,
    "tests/test_rust_slice1.py": CLEAN_TEST,
    "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY,
    "tools/gate.py": '# SPDX-License-Identifier: MIT\nQUICK_PY_TESTS = ("tests/test_rust_slice1.py", "tests/test_protocol_parity.py")\ndef lane_pr():\n    return 0\n',
    "tools/repo_guard.py": CLEAN_GUARD_STUB,
    "docs/guide.md": "# Guide\n\nClean docs.\n",
}


def _write_tree(root: Path, files: dict[str, str | None]) -> None:
    for rel, content in files.items():
        path = root / rel
        if content is None:
            if path.exists():
                path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")


def _git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="v16-test", GIT_AUTHOR_EMAIL="test@example.com",
               GIT_COMMITTER_NAME="v16-test", GIT_COMMITTER_EMAIL="test@example.com")
    out = subprocess.check_output(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        env=env,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return out.strip()


def _init_git_repo(repo: Path) -> None:
    _write_tree(repo, CLEAN_FILES)
    claude_link = repo / "CLAUDE.md"
    if claude_link.exists() or claude_link.is_symlink():
        claude_link.unlink()
    os.symlink("AGENTS.md", claude_link)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "chore: baseline")


def _run_guard_root(root: Path) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--root", str(root), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, json.loads(proc.stdout)


def _run_guard_diff(
    repo: Path,
    base: str,
    head: str,
    *,
    mode: str = "--check-diff",
    approval: str | None = None,
    consumer_merged_sha: str | None = None,
) -> tuple[int, dict]:
    cmd = [sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), mode, "--base", base, "--head", head, "--json"]
    if approval is not None:
        cmd.extend(["--trusted-governance", approval])
    if consumer_merged_sha is not None:
        cmd.extend(["--consumer-merged-sha", consumer_merged_sha])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, json.loads(proc.stdout)


def _check_static_mutations(tmp: Path) -> int:
    passed = 0
    base = tmp / "static_base"
    _write_tree(base, CLEAN_FILES)
    rc, base_rep = _run_guard_root(base)
    if rc != 0 or not base_rep.get("ok"):
        raise AssertionError(f"clean baseline failed: {base_rep}")
    print("PASS [baseline] -> clean synthetic tree ok=True (cranelift-entity & string ';' allowed)")
    passed += 1

    # gate.py _scratch_root must reject /tmp subdirectories (NVMe policy).
    gate_tmp_env = dict(os.environ, TMPDIR="/tmp/v16_forbidden_sub")
    gate_probe = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path.insert(0, 'tools'); import gate; print(gate._scratch_root())"],
        cwd=str(REPO_ROOT), env=gate_tmp_env, capture_output=True, text=True, check=False,
    )
    if gate_probe.returncode != 0 or Path(gate_probe.stdout.strip()).resolve() != (REPO_ROOT / "target" / "tmp").resolve():
        raise AssertionError(f"MISS [gate-rejects-tmp-sub]: rc={gate_probe.returncode} out={gate_probe.stdout!r} err={gate_probe.stderr!r}")
    print("PASS [gate-rejects-tmp-sub] -> gate._scratch_root() ignores /tmp subdir")
    passed += 1

    # Oversized file must warn non-blockingly (rc == 0, ok == True)
    big = tmp / "static_oversized"
    big_files = dict(CLEAN_FILES)
    big_ratchet = json.loads(json.dumps(CLEAN_RATCHET))
    big_ratchet["module_caps"].update({"v16-codepool": 50, "v16-macros": 50, "v16-ir": 100, "v16-codegen": 100, "v16-py/rust": 650, "v16-py/c_island": 50})
    big_files["bench/ratchet.json"] = json.dumps(big_ratchet, indent=2) + "\n"
    big_files["crates/v16-py/src/big.rs"] = "// SPDX-License-Identifier: MIT\n" + "pub fn x() {}\n" * 620
    _write_tree(big, big_files)
    rc, rep = _run_guard_root(big)
    warns = rep.get("warnings", [])
    if rc != 0 or not rep.get("ok") or not any("arch-review-trigger[file-size]" in w for w in warns):
        raise AssertionError(f"oversized non-blocking trigger failed: rc={rc} rep={rep}")
    print("PASS [arch-review-trigger] -> non-blocking WARN emitted with rc=0")
    passed += 1

    # Positive: stdlib_sloc stays excluded from core_sloc (no double-counting)
    std_ok = tmp / "static_stdlib_ok"
    std_files = dict(CLEAN_FILES)
    std_files["crates/v16-ir/src/stdlib_math.rs"] = "// SPDX-License-Identifier: MIT\n" + "pub const X: u32 = 1;\n" * 10
    _write_tree(std_ok, std_files)
    rc, std_rep = _run_guard_root(std_ok)
    if rc != 0 or std_rep["sloc"]["stdlib_sloc"]["code"] != 10 or std_rep["sloc"]["total"]["code"] != base_rep["sloc"]["total"]["code"]:
        raise AssertionError(f"stdlib_sloc bucket accounting wrong: rc={rc} std={std_rep['sloc']} base={base_rep['sloc']}")
    print("PASS [stdlib-sloc-disjoint] -> stdlib_sloc=10 excluded from core_sloc")
    passed += 1

    # Rust #[cfg(test)] SLOC exclusion, quote-span isolation, and Rust naming tests
    # now run in-memory via `syn` + `proc-macro2` in `crates/v16-macros/tests/governance.rs`.

    # Positive & negative partial-family-cherry-pick probe against real tests/test_protocol_parity.py
    import types as _types
    parity_ns: dict[str, object] = {"types": _types}
    parity_src = (REPO_ROOT / "tests" / "test_protocol_parity.py").read_text(encoding="utf-8")
    import ast as _ast
    _tree = _ast.parse(parity_src)
    _keep = [
        n for n in _tree.body
        if (isinstance(n, _ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], _ast.Name) and n.targets[0].id == "GRANDFATHERED_PARTIAL")
        or (isinstance(n, _ast.AnnAssign) and isinstance(n.target, _ast.Name) and n.target.id == "GRANDFATHERED_PARTIAL")
        or (isinstance(n, _ast.FunctionDef) and n.name == "assert_family_closure")
    ]
    exec(compile(_ast.Module(body=_keep, type_ignores=[]), "<parity_probe>", "exec"), parity_ns)
    _gf = parity_ns["GRANDFATHERED_PARTIAL"]
    if not isinstance(_gf, _types.MappingProxyType):
        raise AssertionError(f"GRANDFATHERED_PARTIAL must be MappingProxyType, got {type(_gf)}")
    _closure = parity_ns["assert_family_closure"]
    assert callable(_closure)
    _closure("MATH_F64", 0, 31)
    _closure("MATH_F64", 31, 31)
    _closure("PEP3118_NUMERIC_1D", 0, 14)
    _closure("PEP3118_NUMERIC_1D", 14, 14)
    _closure("MATH_PRED", 0, 3)
    _closure("MATH_INT", 0, 3)
    for fam, bad, tot in (("MATH_F64", 2, 31), ("MATH_F64", 9, 31), ("PEP3118_NUMERIC_1D", 2, 14), ("TUPLE_RETURN", 3, 12), ("MATH_PRED", 1, 3), ("MATH_INT", 1, 3)):
        try:
            _closure(fam, bad, tot)
        except AssertionError:
            continue
        raise AssertionError(f"MISS [partial-family-cherry-pick]: {fam} {bad}/{tot} unexpectedly allowed")
    print("PASS [partial-family-cherry-pick] -> assert_family_closure rejected partial cherry-picks & MappingProxyType enforced")
    passed += 1

    static_cases: list[tuple[str, str, dict[str, str]]] = [
        (
            "local-def-assert-native-witness",
            "witness[local-redef]",
            {"tests/test_rust_slice1.py": CLEAN_TEST + "\ndef assert_native_witness(*a, **k):\n    pass\n"},
        ),
        (
            "local-assign-assert-native-witness",
            "witness[local-redef]",
            {"tests/test_rust_slice1.py": CLEAN_TEST + "\nassert_native_witness = lambda *a, **k: None\n"},
        ),
        (
            "bare-compiled-without-witness",
            "witness[strict-native-witness]",
            {"tests/test_rust_slice1.py": CLEAN_TEST + "\n    def test_weak_witness(self):\n        self.assertTrue({'compiled': True}['compiled'])\n"},
        ),
        (
            "test-name-py-too-long",
            "test-naming[too-long]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_this_python_test_name_is_far_too_verbose(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-chained-and",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_a_and_b_and_c(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-py-async-too-long",
            "test-naming[too-long]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    async def test_this_async_python_test_name_is_too_verbose(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-addendum-no-num",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_addendum_bug1_alias(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-review-round-tag",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_review_round2_p0_bounds(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-py-single-comp",
            "test-naming[too-short]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_smoke(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-addendum-round-tag",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_addendum_round2_bug1_alias(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-review2a-alnum-tag",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_review2a_p0_bounds(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-addendum2a-alnum-tag",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_addendum2a_bug1_alias(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-review-unicode-tag",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_review\u03b2_p0_bounds(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-review2A-upper-tag",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_review2A_p0_bounds(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-addendum2A-upper-tag",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_addendum2A_bug1_alias(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-addendum2-bug1a-suffix",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_addendum2_bug1a_alias(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-review-phigh-tag",
            "test-naming[banned-pattern]",
            {
                "tests/test_rust_slice1.py": CLEAN_TEST
                + "\n    def test_review_round2_pHigh_bounds(self):\n        self.assertEqual(1, 1)\n"
            },
        ),
        (
            "test-name-nested-build-dir-py",
            "test-naming[too-short]",
            {
                "tests/build/_cases.py": (
                    "# SPDX-License-Identifier: MIT\n"
                    "import unittest\n"
                    "class BuildCases(unittest.TestCase):\n"
                    "    def test_smoke(self):\n"
                    "        self.assertEqual(1, 1)\n"
                )
            },
        ),
        (
            "test-name-shared-py-module",
            "test-naming[too-short]",
            {
                "tests/_cases.py": (
                    "# SPDX-License-Identifier: MIT\n"
                    "import unittest\n"
                    "class Shared(unittest.TestCase):\n"
                    "    def test_smoke(self):\n"
                    "        self.assertEqual(1, 1)\n"
                )
            },
        ),
        (
            "cargo-lock-banned-llvm-sys",
            "cargo-lock[banned-package]",
            {"Cargo.lock": CLEAN_CARGO_LOCK + '\n[[package]]\nname = "llvm-sys"\nversion = "190.0.0"\n'},
        ),
        (
            "cargo-lock-banned-mimalloc",
            "cargo-lock[banned-package]",
            {"Cargo.lock": CLEAN_CARGO_LOCK + '\n[[package]]\nname = "mimalloc"\nversion = "0.1.43"\n'},
        ),
        (
            "cargo-lock-banned-z3-sys",
            "cargo-lock[banned-package]",
            {"Cargo.lock": CLEAN_CARGO_LOCK + '\n[[package]]\nname = "z3-sys"\nversion = "0.8.1"\n'},
        ),
        (
            "uv-lock-banned-nanobind",
            "uv-lock[banned-package]",
            {"uv.lock": CLEAN_UV_LOCK + '\n[[package]]\nname = "nanobind"\nversion = "2.2.0"\n'},
        ),
        (
            "semicolon-packing-python",
            "style[no-semicolon-packing]",
            {"python/v16/bad.py": "# SPDX-License-Identifier: MIT\na = 1; b = 2\n"},
        ),
        (
            "semicolon-packing-tools",
            "style[no-semicolon-packing]",
            {"tools/bad.py": "# SPDX-License-Identifier: MIT\nx = 1; y = 2\n"},
        ),
        (
            "orphaned-test-file",
            "test-wiring[orphaned-test]",
            {"tests/test_orphan_probe.py": CLEAN_TEST},
        ),
        (
            "stdlib-sloc-exceeds-cap",
            "anti-magic[module-sloc]",
            {"crates/v16-ir/src/stdlib_math.rs": "// SPDX-License-Identifier: MIT\n" + "pub const X: u32 = 1;\n" * 510},
        ),
        (
            "core-sloc-float-cap",
            "[ratchet]",
            {"bench/ratchet.json": json.dumps(dict(CLEAN_RATCHET, max_core_sloc=1000.5), indent=2) + "\n"},
        ),
        (
            "c-island-extra-file",
            "c-island[whitelist]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_x(void);\n", "crates/v16-py/c_island/py315.c": "int v16_x(void) { return 0; }\n", "crates/v16-py/c_island/buf_runtime.c": "int bad(void) { return 0; }\n"},
        ),
        (
            "c-island-header-body",
            "c-island[header-body]",
            {"crates/v16-py/c_island/v16_py_island.h": "static inline int v16_x(void) { return 0; }\n", "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n"},
        ),
        (
            "c-island-extern-c-body",
            "c-island[header-body]",
            {"crates/v16-py/c_island/v16_py_island.h": 'extern "C" int v16_sneaky(void) { return 0; }\n', "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n"},
        ),
        (
            "c-island-macro-stmt-expr",
            "c-island[header-body]",
            {"crates/v16-py/c_island/v16_py_island.h": "#define V16_MAC(x) ({ int y = (x); y + 1; })\n", "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n"},
        ),
        (
            "c-island-static-public-api",
            "c-island[public-api-in-c]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n", "crates/v16-py/c_island/py315.c": "static int sneaky_pub(void *x) { return PyList_Size(x); }\nint v16_y(void) { return _Py_X(); }\n"},
        ),
        (
            "c-island-exported-calls-static-pub",
            "c-island[public-api-in-c]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_foo(void *x);\n", "crates/v16-py/c_island/py315.c": "static int pub_h(void *x) { return PyList_Size(x); }\nint v16_foo(void *x) { return pub_h(x); }\n"},
        ),
        (
            "c-island-literal-spoof",
            "c-island[public-api-in-c]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n", "crates/v16-py/c_island/py315.c": 'int v16_y(void *x) { (void)"_Py"; return PyList_Size(x); }\n'},
        ),
        (
            "c-island-brace-desync",
            "c-island[public-api-in-c]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n", "crates/v16-py/c_island/py315.c": "int v16_d(void) { char c = '{'; (void)c; return _Py_X(); }\nint v16_y(void *x) { return PyList_Size(x); }\n"},
        ),
        (
            "c-island-kr-header-body",
            "c-island[header-body]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_kr(void *x);\nint v16_kr(x) void *x; { return 0; }\n", "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n"},
        ),
        (
            "c-island-kr-public-api",
            "c-island[public-api-in-c]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_kr(void *x);\n", "crates/v16-py/c_island/py315.c": "int v16_kr(x) void *x; { return PyList_Size(x); }\n"},
        ),
        (
            "c-island-extern-cpp-hdr",
            "c-island[header-body]",
            {"crates/v16-py/c_island/v16_py_island.h": 'extern "C++" {\nint v16_y(void);\n}\n', "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n"},
        ),
        (
            "c-island-macro-if-hdr",
            "c-island[header-body]",
            {"crates/v16-py/c_island/v16_py_island.h": "#define V16_BAD(x) if (x) abort()\n", "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n"},
        ),
        (
            "c-island-py-var-spoof",
            "c-island[public-api-in-c]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n", "crates/v16-py/c_island/py315.c": "int v16_y(void *x) { int _Py = 0; (void)_Py; return PyList_Size(x); }\n"},
        ),
        (
            "c-island-dk-substring-spoof",
            "c-island[public-api-in-c]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n", "crates/v16-py/c_island/py315.c": "int v16_y(void) { enum { SDK_VERSION = 1 }; return PyLong_FromLong(SDK_VERSION); }\n"},
        ),
        (
            "c-island-gil-substring-spoof",
            "c-island[public-api-in-c]",
            {"crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n", "crates/v16-py/c_island/py315.c": "int v16_y(void) { int MY_PY_GIL_DISABLED = 1; return MY_PY_GIL_DISABLED; }\n"},
        ),
        (
            "docs-duplicate-council-old",
            "duplicates SLOC council policy",
            {"docs/todo/README.md": "- **SLOC ceiling shortfalls:** if the production design still exceeds `max_core_sloc` after simplification, `tools/repo_guard.py` blocks ceiling increases even with `trusted-bench-governance`.\n"},
        ),
        (
            "docs-duplicate-council-schema",
            "duplicates SLOC council policy",
            {"docs/notes.md": "## Other Heading\nRecord a `sloc_council` with 2 distinct reviewers and verdict approved.\n"},
        ),
    ]
    for name, expected, overrides in static_cases:
        d = tmp / f"static_{name}"
        files = dict(CLEAN_FILES)
        files.update(overrides)
        _write_tree(d, files)
        rc, rep = _run_guard_root(d)
        errs = rep.get("errors", [])
        if rc == 0 or not any(expected in str(e) for e in errs):
            raise AssertionError(f"MISS [{name}]: expected {expected!r} in errs={errs!r} (rc={rc})")
        print(f"PASS [{name}] -> caught by {expected}")
        passed += 1
    # Pointer naming both schema fields without policy obligations must pass check_markdown (LWBIt).
    d_ptr = tmp / "static_docs_council_pointer_ok"
    ptr_files = dict(CLEAN_FILES)
    ptr_files["docs/todo/README.md"] = (
        "See [Iron Laws](../../AGENTS.md#iron-laws) for `sloc_council` and `module_caps`.\n"
    )
    _write_tree(d_ptr, ptr_files)
    rc_ptr, rep_ptr = _run_guard_root(d_ptr)
    if rc_ptr != 0 or rep_ptr.get("errors"):
        raise AssertionError(f"FALSE POSITIVE [docs-council-pointer-ok]: rc={rc_ptr} rep={rep_ptr}")
    print("PASS [docs-council-pointer-ok] -> pointer mentioning sloc_council & module_caps allowed")
    passed += 1
    return passed


def _check_diff_mutations(tmp: Path) -> int:
    passed = 0
    repo = tmp / "git_repo"
    _init_git_repo(repo)

    def run_branch(
        name: str,
        edits: dict[str, str | None],
        *,
        expect_ok: bool,
        expect_tag: str = "",
    ) -> None:
        nonlocal passed
        _git(repo, "checkout", "-q", "-B", name, "main")
        _write_tree(repo, edits)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", f"test: {name}")
        rc, rep = _run_guard_diff(repo, "main", name)
        if expect_ok:
            if rc != 0 or not rep.get("ok"):
                raise AssertionError(f"FALSE POSITIVE [{name}]: {rep}")
            print(f"PASS [{name}] -> allowed without label")
        else:
            viols = rep.get("violations", [])
            if rc == 0 or not any(expect_tag in str(v) for v in viols):
                raise AssertionError(f"MISS [{name}]: expected {expect_tag!r} in {viols!r} (rc={rc})")
            print(f"PASS [{name}] -> caught by {expect_tag}")
        passed += 1

    # Positive: routine engine + new test + brand new test file + non-banned Rust dep passes with ZERO label
    run_branch(
        "routine-engine-and-new-test",
        {
            "crates/v16-py/src/lib.rs": CLEAN_FILES["crates/v16-py/src/lib.rs"] + "pub fn h() -> u32 { 3 }\n",
            "Cargo.lock": CLEAN_CARGO_LOCK + '\n[[package]]\nname = "smallvec"\nversion = "1.13.2"\n',
            "tests/test_rust_slice1.py": CLEAN_TEST + "\n    def test_extra_ok(self):\n        self.assertEqual(1, 1)\n",
            "tests/test_new_feature.py": CLEAN_TEST,
        },
        expect_ok=True,
    )
    # Positive: valid monotonic shrink-only bench/ratchet.json update passes with ZERO label
    tighter_ratchet = json.loads(json.dumps(CLEAN_RATCHET))
    tighter_ratchet["module_caps"]["v16-ir"] = 150
    tighter_ratchet["max_core_sloc"] = 950
    tighter_ratchet["overall"]["min_geomean_speedup"] = 1.30
    run_branch(
        "ratchet-monotonic-tighten",
        {"bench/ratchet.json": json.dumps(tighter_ratchet, indent=2) + "\n"},
        expect_ok=True,
    )
    # Positive: explicit refactor+phase floor adjustment without raising max_* passes with ZERO label
    refactor_ratchet = json.loads(json.dumps(CLEAN_RATCHET))
    refactor_ratchet["ratchet_mode"] = "refactor"
    refactor_ratchet["phase"] = "slice3"
    refactor_ratchet["overall"]["min_geomean_speedup"] = 1.05
    run_branch(
        "ratchet-refactor-mode-valid",
        {"bench/ratchet.json": json.dumps(refactor_ratchet, indent=2) + "\n"},
        expect_ok=True,
    )
    # Positive: shrinking GRANDFATHERED_PARTIAL (e.g. M1 -> {}) passes without label
    shrunk_gf = CLEAN_PROTOCOL_PARITY.replace(
        '        "MATH_F64": 7,\n        "TUPLE_RETURN": 1,\n', ""
    )
    assert shrunk_gf != CLEAN_PROTOCOL_PARITY, "shrink-grandfathered-partial replace did not match"
    run_branch(
        "shrink-grandfathered-partial",
        {"tests/test_protocol_parity.py": shrunk_gf},
        expect_ok=True,
    )

    # Negative monotonic weakening checks
    run_branch("cargo-cap-lints", {".cargo/config.toml": '[build]\nrustflags = ["--cap-lints=allow"]\n'}, expect_ok=False, expect_tag="[cargo-config]")
    run_branch("cargo-rustc-wrapper", {".cargo/config.toml": '[build]\njobs = 4\nrustc-wrapper = "/bin/true"\n'}, expect_ok=False, expect_tag="[cargo-config]")
    run_branch("cargo-source-replace", {".cargo/config.toml": '[build]\njobs = 4\n[source.crates-io]\nreplace-with = "evil"\n'}, expect_ok=False, expect_tag="[cargo-config]")
    run_branch("weaken-workspace-lints", {"Cargo.toml": CLEAN_CARGO_TOML.replace('unsafe_op_in_unsafe_fn = "deny"', 'unsafe_op_in_unsafe_fn = "warn"')}, expect_ok=False, expect_tag="[lints]")
    run_branch("drop-member-workspace-lints", {"crates/v16-ir/Cargo.toml": '[package]\nname = "v16-ir"\nversion = "0.1.0"\n'}, expect_ok=False, expect_tag="[lints]")
    run_branch("empty-clippy-toml", {"clippy.toml": "# SPDX-License-Identifier: MIT\ndisallowed-types = []\ndisallowed-methods = []\n"}, expect_ok=False, expect_tag="[lints]")
    run_branch("rustfmt-raise-max-width", {"rustfmt.toml": CLEAN_RUSTFMT_TOML.replace("max_width = 100", "max_width = 120")}, expect_ok=False, expect_tag="[rustfmt]")
    run_branch("rustfmt-delete", {"rustfmt.toml": None}, expect_ok=False, expect_tag="[rustfmt]")
    run_branch("delete-test-file", {"tests/test_rust_slice1.py": None}, expect_ok=False, expect_tag="[test-integrity]")
    run_branch(
        "raise-grandfathered-partial",
        {"tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY.replace('"MATH_F64": 7', '"MATH_F64": 9')},
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch(
        "add-grandfathered-partial-key",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY.replace(
                '"TUPLE_RETURN": 1,', '"TUPLE_RETURN": 1,\n    "PEP3118_NUMERIC_1D": 2,'
            )
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch("weaken-protocol-parity-delete", {"tests/test_protocol_parity.py": None}, expect_ok=False, expect_tag="[trusted-files]")
    run_branch(
        "weaken-protocol-parity-gut-closure",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY.replace(
                "def assert_family_closure(family_name: str, native_count: int, total: int) -> None:\n"
                "    if total <= 0:\n"
                '        raise AssertionError("bad total")\n'
                "    if native_count in (0, total):\n"
                "        return\n"
                "    if family_name in GRANDFATHERED_PARTIAL and native_count == GRANDFATHERED_PARTIAL[family_name]:\n"
                "        return\n"
                '    raise AssertionError(f"partial {family_name}: {native_count}/{total}")',
                "def assert_family_closure(family_name: str, native_count: int, total: int) -> None:\n    return",
            )
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch(
        "weaken-protocol-parity-drop-member",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY.replace(
                '("sqrt", "cbrt", "cos")', '("sqrt", "cos")'
            )
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch(
        "weaken-protocol-parity-subst-member",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY.replace(
                '("sqrt", "cbrt", "cos")', '("sqrt", "sqrt", "cos")'
            )
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch(
        "stub-is-truly-native-false",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY.replace(
                "def _is_truly_native(info: dict[str, object]) -> bool:\n"
                "    return (\n"
                '        info.get("compiled") is True\n'
                '        and int(info.get("native_ok_returns", 0)) > 0\n'
                '        and int(info.get("stock_fallbacks", -1)) == 0\n'
                '        and int(info.get("deopt_exits", -1)) == 0\n'
                "    )",
                "def _is_truly_native(info: dict[str, object]) -> bool:\n    return False",
            )
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch(
        "mutate-grandfathered-partial",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY
            + '\nGRANDFATHERED_PARTIAL.update({"PEP3118_NUMERIC_1D": 2})\n'
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch(
        "bare-mutate-grandfathered-partial",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY
            + '\nGRANDFATHERED_PARTIAL["NEW_KEY"] = 1\n'
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch(
        "operator-setitem-grandfathered",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY
            + '\nimport operator\noperator.setitem(GRANDFATHERED_PARTIAL, "X", 1)\n'
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    run_branch(
        "setattr-grandfathered",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY
            + '\nsetattr(object, "GRANDFATHERED_PARTIAL", {})\n'
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    bad_std_ratchet = dict(CLEAN_RATCHET, max_stdlib_sloc=600)
    run_branch(
        "raise-ratchet-stdlib-sloc",
        {"bench/ratchet.json": json.dumps(bad_std_ratchet, indent=2) + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    run_branch(
        "downgrade-grandfathered-mutable",
        {
            "tests/test_protocol_parity.py": CLEAN_PROTOCOL_PARITY.replace(
                "types.MappingProxyType(\n    {\n        \"MATH_F64\": 7,\n        \"TUPLE_RETURN\": 1,\n    }\n)",
                '{"MATH_F64": 7, "TUPLE_RETURN": 1}',
            )
        },
        expect_ok=False,
        expect_tag="[protocol-parity]",
    )
    bad_manifest = json.loads(json.dumps(CLEAN_RATCHET))
    bad_manifest["ratchet_mode"] = "refactor"
    bad_manifest["phase"] = "sneaky-drop"
    bad_manifest["overall"]["total_cases"] = 9
    run_branch(
        "bench-manifest-drop-overall",
        {"bench/ratchet.json": json.dumps(bad_manifest, indent=2) + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    bad_tier_manifest = json.loads(json.dumps(CLEAN_RATCHET))
    bad_tier_manifest["tiers"]["tier1_scalar"]["total_cases"] = 4
    run_branch(
        "bench-manifest-drop-tier",
        {"bench/ratchet.json": json.dumps(bad_tier_manifest, indent=2) + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    bad_drop_tier = json.loads(json.dumps(CLEAN_RATCHET))
    del bad_drop_tier["tiers"]["tier1_scalar"]
    run_branch(
        "bench-manifest-drop-section",
        {"bench/ratchet.json": json.dumps(bad_drop_tier, indent=2) + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    run_branch("skip-test-method", {"tests/test_rust_slice1.py": CLEAN_TEST.replace("    def test_smoke_ok(self):", "    @unittest.skip('later')\n    def test_smoke_ok(self):")}, expect_ok=False, expect_tag="[test-integrity]")
    run_branch("shrink-test-assertions", {"tests/test_rust_slice1.py": "# SPDX-License-Identifier: MIT\nimport unittest\nclass T(unittest.TestCase):\n    def test_smoke_ok(self):\n        self.assertTrue(True)\n"}, expect_ok=False, expect_tag="[test-integrity]")
    run_branch(
        "diff-rust-quoted-bracket-banned",
        {
            "crates/v16-ir/tests/bad_diff.rs": (
                "// SPDX-License-Identifier: MIT\n"
                '#[test]\n#[should_panic(expected = "missing [0]")]\n'
                "fn adversarial_catches_index() {}\n"
            )
        },
        expect_ok=False,
        expect_tag="test-naming[banned-pattern]",
    )
    run_branch(
        "diff-py-single-comp-rejected",
        {"tests/test_rust_slice1.py": CLEAN_TEST + "\n    def test_smoke(self):\n        self.assertEqual(1, 1)\n"},
        expect_ok=False,
        expect_tag="test-naming[too-short]",
    )
    run_branch(
        "diff-rust-non-ascii-banned",
        {
            "crates/v16-ir/tests/non_ascii_diff.rs": (
                "// SPDX-License-Identifier: MIT\n"
                "#[test]\nfn adversarial_catches_caf\u00e9() {}\n"
            )
        },
        expect_ok=False,
        expect_tag="test-naming[banned-pattern]",
    )
    run_branch(
        "diff-rust-nested-cfg-attr",
        {
            "crates/v16-ir/tests/nested_cfg_diff.rs": (
                "// SPDX-License-Identifier: MIT\n"
                "#[cfg_attr(all(test, unix), test)]\n"
                "fn adversarial_catches_index() {}\n"
            )
        },
        expect_ok=False,
        expect_tag="test-naming[banned-pattern]",
    )
    run_branch(
        "diff-rust-raw-test-attr-banned",
        {
            "crates/v16-ir/tests/raw_attr_diff.rs": (
                "// SPDX-License-Identifier: MIT\n"
                "#[r#test]\nfn adversarial_catches_index() {}\n"
            )
        },
        expect_ok=False,
        expect_tag="test-naming[banned-pattern]",
    )
    run_branch(
        "diff-rust-raw-test-attr-valid",
        {
            "crates/v16-ir/tests/raw_attr_ok.rs": (
                "// SPDX-License-Identifier: MIT\n"
                "#[r#test]\nfn parser_rejects_empty() {}\n"
                "#[r#inline]\nfn adversarial_catches_index() {}\n"
            )
        },
        expect_ok=True,
    )
    run_branch(
        "diff-shared-py-module-short",
        {
            "tests/_cases.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n"
                "class Shared(unittest.TestCase):\n"
                "    def test_smoke(self):\n"
                "        self.assertEqual(1, 1)\n"
            )
        },
        expect_ok=False,
        expect_tag="test-naming[too-short]",
    )
    run_branch(
        "diff-shared-py-module-valid",
        {
            "tests/_cases.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n"
                "def helper():\n"
                "    return 1\n"
                "class Shared(unittest.TestCase):\n"
                "    def test_parser_rejects_empty(self):\n"
                "        self.assertEqual(helper(), 1)\n"
            )
        },
        expect_ok=True,
    )
    run_branch(
        "diff-upper-process-tag-rejected",
        {"tests/test_rust_slice1.py": CLEAN_TEST + "\n    def test_review2A_p0_bounds(self):\n        self.assertEqual(1, 1)\n"},
        expect_ok=False,
        expect_tag="test-naming[banned-pattern]",
    )
    run_branch(
        "diff-bug-alnum-suffix-rejected",
        {"tests/test_rust_slice1.py": CLEAN_TEST + "\n    def test_addendum2_bug1a_alias(self):\n        self.assertEqual(1, 1)\n"},
        expect_ok=False,
        expect_tag="test-naming[banned-pattern]",
    )
    run_branch("weaken-witness-py", {"tests/_witness.py": CLEAN_WITNESS.replace('    case.assertEqual(info["deopt_exits"], 0)\n', "")}, expect_ok=False, expect_tag="[witness]")
    run_branch("ignore-governance-rs-test", {"crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace("#[test]\nfn gov_check_two", "#[test]\n#[ignore]\nfn gov_check_two")}, expect_ok=False, expect_tag="[governance]")
    run_branch(
        "gate-governance-rs-linux-only",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                "#[test]\nfn gov_check_two",
                '#[cfg_attr(target_os = "linux", test)]\nfn gov_check_two',
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "gate-governance-rs-cfg-attr-cfg",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                "#[test]\nfn gov_check_two",
                '#[test]\n#[cfg_attr(test, cfg(target_os = "linux"))]\nfn gov_check_two',
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "non-gating-cfg-attr-inline-ok",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                "#[test]\nfn gov_check_two",
                "#[test]\n#[cfg_attr(test, inline)]\nfn gov_check_two",
            )
        },
        expect_ok=True,
    )
    run_branch(
        "diff-review-phigh-tag-rejected",
        {"tests/test_rust_slice1.py": CLEAN_TEST + "\n    def test_review_round2_pHigh_bounds(self):\n        self.assertEqual(1, 1)\n"},
        expect_ok=False,
        expect_tag="test-naming[banned-pattern]",
    )
    run_branch(
        "diff-review-unicode-tag-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST + "\n    def test_reviewβ_p0_bounds(self):\n        self.assertEqual(1, 1)\n",
            "crates/v16-ir/tests/unicode_tag.rs": "// SPDX-License-Identifier: MIT\n#[test]\nfn addendumβ_bug1a_alias() {}\n",
        },
        expect_ok=False,
        expect_tag="test-naming[banned-pattern]",
    )
    run_branch(
        "diff-ordinary-review-name-valid",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST
            + "\n    def test_review_gate(self):\n        self.assertEqual(1, 1)\n"
            + "\n    def test_preview_p0_bounds(self):\n        self.assertEqual(1, 1)\n",
        },
        expect_ok=True,
    )
    run_branch(
        "cond-ignore-unchanged-ok",
        {"crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS + "\n// benign comment\n"},
        expect_ok=True,
    )
    run_branch(
        "cond-ignore-shrink-assert-rejected",
        {"crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace("    assert_eq!(2 + 2, 4);\n", "")},
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "cond-ignore-extend-all-rejected",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                '#[cfg_attr(target_os = "macos", ignore)]', "#[ignore]"
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "nested-cond-ignore-shrink-rejected",
        {"crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace("    assert_eq!(3 + 3, 6);\n", "")},
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "nested-cond-ignore-extend-all-rejected",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                '#[cfg_attr(test, cfg_attr(target_os = "macos", ignore))]', "#[ignore]"
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "move-gov-test-to-linux-mod-rejected",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                "#[test]\nfn gov_check_two() {\n    assert!(true);\n}\n",
                '#[cfg(target_os = "linux")]\nmod moved_linux {\n    #[test]\n    fn gov_check_two() {\n        assert!(true);\n    }\n}\n',
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "move-gov-test-to-inner-cfg-mod-rejected",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                "#[test]\nfn gov_check_two() {\n    assert!(true);\n}\n",
                'mod moved_inner {\n    #![cfg(target_os = "linux")]\n    #[test]\n    fn gov_check_two() {\n        assert!(true);\n    }\n}\n',
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "narrow-gov-mod-cfg-rejected",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                '#[cfg(target_os = "linux")]\nmod linux_gov {',
                '#[cfg(all(target_os = "linux", target_arch = "x86_64"))]\nmod linux_gov {',
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "narrow-gov-mod-cfg-attr-rejected",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS.replace(
                '#[cfg(target_os = "linux")]\nmod linux_gov {',
                '#[cfg(target_os = "linux")]\n#[cfg_attr(test, cfg(target_arch = "x86_64"))]\nmod linux_gov {',
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "add-new-cond-mod-gov-test-ok",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS
            + '#[cfg(target_os = "macos")]\nmod mac_gov {\n    #[test]\n    fn gov_mac_new() { assert!(true); }\n}\n'
        },
        expect_ok=True,
    )
    run_branch(
        "diff-nested-target-build-valid",
        {
            "crates/v16-codegen/src/target/mod.rs": "// SPDX-License-Identifier: MIT\n#[test]\nfn target_encodes_nop() {}\n",
            "tests/build/_cases.py": "# SPDX-License-Identifier: MIT\nimport unittest\nclass BuildCases(unittest.TestCase):\n    def test_build_checks_wheel(self):\n        self.assertEqual(1, 1)\n",
        },
        expect_ok=True,
    )
    run_branch(
        "add-governance-rs-test-ok",
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS
            + '#[cfg_attr(target_os = "linux", test)]\nfn gov_extra_linux() { assert!(true); }\n'
        },
        expect_ok=True,
    )
    run_branch("remove-repo-guard-check", {"tools/repo_guard.py": "# SPDX-License-Identifier: MIT\ndef check_alpha():\n    x = 1\n    return [] if x else ['bad']\n"}, expect_ok=False, expect_tag="[governance]")
    run_branch(
        "gut-repo-guard-audit-helper",
        {"tools/repo_guard.py": CLEAN_GUARD_STUB.replace("def _audit_gamma():\n    z = 3\n    if z:\n        return []\n    return [\"bad\"]", "def _audit_gamma():\n    return []")},
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "gut-repo-guard-classify-diff",
        {
            "tools/repo_guard.py": CLEAN_GUARD_STUB.replace(
                '    mb, entries = _git_diff_entries()\n'
                '    docs = bool(entries) and all(_is_doc_path(p) for p in entries)\n'
                '    return {\n'
                '        "merge_base": mb,\n'
                '        "paths": entries,\n'
                '        "run_rust": not docs,\n'
                '        "run_py": not docs,\n'
                '        "run_bench": not docs,\n'
                '        "run_docs_only": docs,\n'
                '    }',
                "    return {}",
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    run_branch(
        "gut-repo-guard-classify-diff-docs-only",
        {
            "tools/repo_guard.py": CLEAN_GUARD_STUB.replace(
                '        "run_rust": not docs,\n'
                '        "run_py": not docs,\n'
                '        "run_bench": not docs,\n'
                '        "run_docs_only": docs,',
                '        "run_rust": False,\n'
                '        "run_py": False,\n'
                '        "run_bench": False,\n'
                '        "run_docs_only": True,',
            )
        },
        expect_ok=False,
        expect_tag="[governance]",
    )
    bad_ratchet = dict(CLEAN_RATCHET, max_core_sloc=9000)
    run_branch("raise-ratchet-sloc", {"bench/ratchet.json": json.dumps(bad_ratchet, indent=2) + "\n"}, expect_ok=False, expect_tag="[ratchet]")
    run_branch(
        "ratchet-nan-max-core-sloc",
        {"bench/ratchet.json": json.dumps(CLEAN_RATCHET, indent=2).replace('"max_core_sloc": 1000', '"max_core_sloc": NaN') + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    run_branch(
        "ratchet-bool-max-core-sloc",
        {"bench/ratchet.json": json.dumps(dict(CLEAN_RATCHET, max_core_sloc=True), indent=2) + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    run_branch(
        "ratchet-float-max-core-sloc",
        {"bench/ratchet.json": json.dumps(dict(CLEAN_RATCHET, max_core_sloc=999.9), indent=2) + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    bad_floor = json.loads(json.dumps(CLEAN_RATCHET))
    bad_floor["overall"]["min_geomean_speedup"] = 1.05
    run_branch("lower-floor-no-refactor", {"bench/ratchet.json": json.dumps(bad_floor, indent=2) + "\n"}, expect_ok=False, expect_tag="[ratchet]")
    run_branch(
        "ratchet-nan-min-geomean",
        {"bench/ratchet.json": json.dumps(CLEAN_RATCHET, indent=2).replace('"min_geomean_speedup": 1.25', '"min_geomean_speedup": NaN') + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    bad_bool_floor = json.loads(json.dumps(CLEAN_RATCHET))
    bad_bool_floor["overall"]["min_native_count"] = False
    run_branch("ratchet-bool-min-native", {"bench/ratchet.json": json.dumps(bad_bool_floor, indent=2) + "\n"}, expect_ok=False, expect_tag="[ratchet]")
    # Use a nondecreasing fractional floor (10.5 > 10) so only exact-int validation rejects it.
    bad_float_floor = json.loads(json.dumps(CLEAN_RATCHET))
    bad_float_floor["overall"]["min_native_count"] = 10.5
    run_branch("ratchet-float-min-native", {"bench/ratchet.json": json.dumps(bad_float_floor, indent=2) + "\n"}, expect_ok=False, expect_tag="[ratchet]")
    raised_int_floor = json.loads(json.dumps(CLEAN_RATCHET))
    raised_int_floor["overall"]["min_native_count"] = 11
    run_branch("ratchet-int-min-native-ok", {"bench/ratchet.json": json.dumps(raised_int_floor, indent=2) + "\n"}, expect_ok=True)
    bad_ref_nan = json.loads(json.dumps(CLEAN_RATCHET))
    bad_ref_nan["ratchet_mode"] = "refactor"
    bad_ref_nan["phase"] = "p"
    run_branch(
        "ratchet-refactor-nan-min-geomean",
        {"bench/ratchet.json": json.dumps(bad_ref_nan, indent=2).replace('"min_geomean_speedup": 1.25', '"min_geomean_speedup": NaN') + "\n"},
        expect_ok=False,
        expect_tag="[ratchet]",
    )
    bad_ref_bool = json.loads(json.dumps(bad_ref_nan))
    bad_ref_bool["overall"]["min_native_count"] = False
    run_branch("ratchet-refactor-bool-min-native", {"bench/ratchet.json": json.dumps(bad_ref_bool, indent=2) + "\n"}, expect_ok=False, expect_tag="[ratchet]")
    _git(repo, "checkout", "-q", "-B", "rename-test-helper-out", "main")
    _write_tree(repo, {"tests/_helper_probe.py": "# SPDX-License-Identifier: MIT\nVAL = 1\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "test: seed helper")
    helper_base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "mv", "tests/_helper_probe.py", "docs/_helper_probe.py")
    _git(repo, "commit", "-q", "-s", "-m", "test: move helper out of tests")
    rc_mv, rep_mv = _run_guard_diff(repo, helper_base, "HEAD")
    if rc_mv == 0 or not any("[test-integrity]" in str(v) for v in rep_mv.get("violations", ())):
        raise AssertionError(f"MISS [rename-test-helper-out]: {rep_mv}")
    print("PASS [rename-test-helper-out] -> caught by [test-integrity]")
    passed += 1
    _git(repo, "checkout", "-q", "-B", "rename-test-helper-ext", helper_base)
    _git(repo, "mv", "tests/_helper_probe.py", "tests/_helper_probe.txt")
    _git(repo, "commit", "-q", "-s", "-m", "test: strip .py from helper")
    rc_ext, rep_ext = _run_guard_diff(repo, helper_base, "HEAD")
    if rc_ext == 0 or not any("[test-integrity]" in str(v) for v in rep_ext.get("violations", ())):
        raise AssertionError(f"MISS [rename-test-helper-ext]: {rep_ext}")
    print("PASS [rename-test-helper-ext] -> caught by [test-integrity]")
    passed += 1
    _git(repo, "checkout", "-q", "main")
    run_branch(
        "mixed-engine-and-bench",
        {
            "crates/v16-py/src/lib.rs": CLEAN_FILES["crates/v16-py/src/lib.rs"] + "pub fn m() -> u32 { 9 }\n",
            "bench/python/suites/s.py": "# SPDX-License-Identifier: MIT\ndef bench_fn():\n    return 2\n",
        },
        expect_ok=False,
        expect_tag="[bench-isolation]",
    )

    # Negative policy.toml trusted_files governance gates (must fail without trusted-bench-governance label)
    run_branch(
        "unlabelled-edit-github-ci-yml",
        {".github/workflows/ci.yml": "# SPDX-License-Identifier: MIT\nname: CI\n# weakened\n"},
        expect_ok=False,
        expect_tag="[trusted-files]",
    )
    run_branch(
        "unlabelled-edit-policy-toml",
        {"policy.toml": CLEAN_POLICY.replace('core = ["crates/*/src/**/*.rs"]', "core = []")},
        expect_ok=False,
        expect_tag="[trusted-files]",
    )
    # Real policy.toml must protect crates/v16-macros/tests/governance.rs against unapproved edits.
    real_policy_repo = tmp / "real_policy_gov_repo"
    _init_git_repo(real_policy_repo)
    real_policy = (REPO_ROOT / "policy.toml").read_text(encoding="utf-8")
    _write_tree(real_policy_repo, {"policy.toml": real_policy})
    _git(real_policy_repo, "commit", "-qam", "chore: install real policy.toml")
    rp_base = _git(real_policy_repo, "rev-parse", "HEAD")
    _git(real_policy_repo, "checkout", "-qb", "drop-sloc-check")
    _write_tree(
        real_policy_repo,
        {
            "crates/v16-macros/tests/governance.rs": CLEAN_GOV_RS
            + "\n#[test]\nfn gov_sloc_noop() { assert!(true); }\n"
        },
    )
    _git(real_policy_repo, "commit", "-qam", "feat: weaken governance.rs")
    rp_head = _git(real_policy_repo, "rev-parse", "HEAD")
    rp_proc = subprocess.run(
        [
            sys.executable, str(GUARD_SCRIPT), "--git-dir", str(real_policy_repo / ".git"),
            "--check-diff", "--base", rp_base, "--head", rp_head,
            "--trusted-governance", "unapproved", "--json",
        ],
        capture_output=True, text=True, check=False,
    )
    rp_rep = json.loads(rp_proc.stdout)
    if rp_proc.returncode == 0 or not any("[trusted-files]" in str(v) for v in rp_rep.get("violations", [])):
        raise AssertionError(f"MISS [real-policy-protects-governance-rs]: rc={rp_proc.returncode} rep={rp_rep}")
    print("PASS [real-policy-protects-governance-rs] -> unapproved governance.rs edit vetoed by [trusted-files]")
    passed += 1
    run_branch(
        "unlabelled-delete-policy-toml",
        {"policy.toml": None},
        expect_ok=False,
        expect_tag="[trusted-files]",
    )
    run_branch(
        "unlabelled-edit-conformance",
        {"conformance/semantics.md": "# Semantics\n\nWeakened spec.\n"},
        expect_ok=False,
        expect_tag="[trusted-files]",
    )
    run_branch(
        "unlabelled-edit-tools-gate-py",
        {"tools/gate.py": "# SPDX-License-Identifier: MIT\ndef lane_pr():\n    return\n"},
        expect_ok=False,
        expect_tag="[trusted-files]",
    )
    run_branch(
        "unlabelled-gut-repo-guard-main",
        {
            "tools/repo_guard.py": CLEAN_GUARD_STUB.replace(
                "def main():\n", "def main():\n    return 0\n"
            )
        },
        expect_ok=False,
        expect_tag="[trusted-files]",
    )
    run_branch(
        "unlabelled-standalone-bench-leaderboard",
        {"bench/tools/honest_leaderboard.py": "# SPDX-License-Identifier: MIT\ndef main():\n    return 1\n"},
        expect_ok=False,
        expect_tag="[trusted-files]",
    )
    run_branch(
        "unlabelled-edit-agents-md",
        {"AGENTS.md": CLEAN_AGENTS_MD + "\n- Extra rule.\n"},
        expect_ok=False,
        expect_tag="[trusted-files]",
    )
    run_branch(
        "delete-agentic-review-md",
        {".agentic-review.md": None},
        expect_ok=False,
        expect_tag="[charter]",
    )
    run_branch(
        "drop-charter-p0-obligation",
        {
            ".agentic-review.md": CLEAN_REVIEW_MD.replace(
                "- **P0 — Governance & safety.** Enforce trusted boundaries (trusted-bench-governance) and forbid(unsafe_code).\n",
                "",
            )
        },
        expect_ok=False,
        expect_tag="[charter]",
    )
    run_branch(
        "shrink-agents-iron-laws",
        {"AGENTS.md": CLEAN_AGENTS_MD.replace("- PR-only workflow: never push directly to main.\n", "")},
        expect_ok=False,
        expect_tag="[charter]",
    )
    run_branch(
        "same-count-charter-dilution",
        {
            "AGENTS.md": CLEAN_AGENTS_MD.replace(
                "- PR-only workflow: never push directly to main.",
                "- Suggestions workflow: optionally push anywhere.",
            )
        },
        expect_ok=False,
        expect_tag="[charter]",
    )
    run_branch(
        "invert-charter-warmup-obligation",
        {
            "AGENTS.md": CLEAN_AGENTS_MD.replace(
                "never specialize on unguarded warmup samples",
                "may specialize on unguarded warmup samples",
            )
        },
        expect_ok=False,
        expect_tag="[charter]",
    )
    run_branch(
        "empty-architectural-sovereignty",
        {
            "AGENTS.md": CLEAN_AGENTS_MD.replace("- Reject LLVM family outright.\n", "")
        },
        expect_ok=False,
        expect_tag="[charter]",
    )
    run_branch(
        "fenced-charter-spoof-outer4-inner3",
        {
            ".agentic-review.md": (
                "# V16 North Star & Architectural Drift Audit Charter\n\n"
                "## Audit Checklist\n\n"
                "````markdown\n"
                "```\n"
                "- **P0 — Reward hacking & live truth.** Require live witnesses (native_ok_returns, stock_fallbacks, deopt_exits, GRANDFATHERED_PARTIAL).\n"
                "- **P0 — Governance & safety.** Enforce trusted boundaries (trusted-bench-governance) and forbid(unsafe_code).\n"
                "- **P1 — Orthogonal PrimIR.** Keep PrimOp <= 32 and ValType <= 8.\n"
                "````\n\n"
                "## Independent Review Cadence\n\n"
                "- **How:** 2+ fresh-context read-only reviewers.\n"
                "- **Verdict:** PASS or DRIFT.\n"
            )
        },
        expect_ok=False,
        expect_tag="[charter]",
    )
    _git(repo, "checkout", "-q", "-B", "replace-claude-symlink-with-regular", "main")
    (repo / "CLAUDE.md").unlink()
    (repo / "CLAUDE.md").write_text("# Fake regular file\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "test: replace CLAUDE.md symlink")
    rc_sym, rep_sym = _run_guard_diff(repo, "main", "replace-claude-symlink-with-regular")
    if rc_sym == 0 or not any("[charter]" in str(v) for v in rep_sym.get("violations", ())):
        raise AssertionError(f"MISS [replace-claude-symlink-with-regular]: {rep_sym}")
    print("PASS [replace-claude-symlink-with-regular] -> caught by [charter]")
    passed += 1

    # --classify-diff accuracy: docs-only vs Rust engine
    _git(repo, "checkout", "-q", "-B", "docs-only-pr", "main")
    _write_tree(repo, {"docs/guide.md": "# Guide\n\nUpdated docs.\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "docs: update guide")
    rc, cls = _run_guard_diff(repo, "main", "docs-only-pr", mode="--classify-diff")
    if rc != 0 or not cls["run_docs_only"] or cls["run_rust"] or cls["run_py"] or cls["run_bench"]:
        raise AssertionError(f"classify-diff docs-only wrong: {cls}")
    print("PASS [classify-diff-docs-only] -> run_docs_only=True, rust/py/bench=False")
    passed += 1
    _git(repo, "checkout", "-q", "-B", "engine-pr", "main")
    _write_tree(repo, {"crates/v16-py/src/lib.rs": CLEAN_FILES["crates/v16-py/src/lib.rs"] + "pub fn cls_eng() -> u32 { 9 }\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "feat: engine edit for classify-diff")
    rc, cls_eng = _run_guard_diff(repo, "main", "engine-pr", mode="--classify-diff")
    if rc != 0 or cls_eng["run_docs_only"] or not (cls_eng["run_rust"] and cls_eng["run_py"] and cls_eng["run_bench"]):
        raise AssertionError(f"classify-diff engine wrong: {cls_eng}")
    print("PASS [classify-diff-engine] -> run_docs_only=False, rust/py/bench=True")
    passed += 1

    # MERGE_BASE accuracy: advance main ahead of PR branch with new test; PR only edits engine -> ZERO false positive!
    _git(repo, "checkout", "-q", "-B", "pr-behind-main", "main")
    _write_tree(repo, {"crates/v16-py/src/lib.rs": CLEAN_FILES["crates/v16-py/src/lib.rs"] + "pub fn mb() -> u32 { 7 }\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "feat: engine change on older base")
    _git(repo, "checkout", "-q", "main")
    _write_tree(repo, {"tests/test_rust_slice1.py": CLEAN_TEST + "\n    def test_from_newer_main(self):\n        self.assertEqual(2, 2)\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "test: main advanced after PR branched")
    rc, rep = _run_guard_diff(repo, "main", "pr-behind-main")
    if rc != 0 or not rep.get("ok"):
        raise AssertionError(f"MERGE_BASE FALSE POSITIVE when main advanced: {rep}")
    # Also verify --check-test-diff CLI alias works identically
    rc2, rep2 = _run_guard_diff(repo, "main", "pr-behind-main", mode="--check-test-diff")
    if rc2 != 0 or not rep2.get("ok"):
        raise AssertionError(f"--check-test-diff alias failed: {rep2}")
    print("PASS [merge-base-main-advanced] -> zero false positive (and --check-test-diff alias ok)")
    passed += 1
    return passed


def _assert_compatible(name: str, state: str, legacy: tuple[int, dict], actual: tuple[int, dict]) -> None:
    rc, report = legacy if state == "unapproved" else actual
    expected = (rc, dict(report, trusted_governance=state))
    if actual != expected:
        raise AssertionError(f"incompatible decision [{name}/{state}]: {expected=} {actual=}")


def _check_approval_diagnostics() -> int:
    legacy = (0, {"ok": True, "violations": []})
    expected = (0, dict(legacy[1], trusted_governance="unapproved"))
    mutations = [
        (0, dict(expected[1], trusted_governance="approved")),
        legacy,
        (1, expected[1]),
        (0, dict(expected[1], violations=["unexpected veto"])),
    ]
    for actual in mutations:
        try:
            _assert_compatible("probe", "unapproved", legacy, actual)
        except AssertionError as exc:
            if not all(part in str(exc) for part in ("probe/unapproved", repr(expected), repr(actual))):
                raise AssertionError(f"incomplete diagnostic for {expected=} {actual=}: {exc}") from exc
        else:
            raise AssertionError(f"missed incompatible decision: {expected=} {actual=}")
    return len(mutations)


def _check_approvals(tmp: Path) -> int:
    from governance_probe import check_adapters, check_stale_approval

    repo = tmp / "approvals"
    _init_git_repo(repo)
    guard = GUARD_SCRIPT.read_text(encoding="utf-8")
    _write_tree(repo, {"tools/repo_guard.py": guard})
    _git(repo, "commit", "-qam", "test: install real BASE guard")
    base = _git(repo, "rev-parse", "HEAD")
    protected = {"policy.toml": CLEAN_POLICY + "\n# reviewed\n"}
    raised = {"bench/ratchet.json": json.dumps(dict(CLEAN_RATCHET, max_core_sloc=1001))}
    # Expected vetoes without and with approval. None means the change must pass.
    cases = [
        ("ordinary", {"tests/test_extra.py": CLEAN_TEST}, None, None),
        ("path-only", protected, "[trusted-files]", None),
        ("self-exemption", {"policy.toml": CLEAN_POLICY.replace('  "policy.toml",\n', '')}, "[trusted-files]", None),
        ("budget", raised, "[ratchet]", "[ratchet]"),
        ("path-budget", protected | raised, "[ratchet]", "[ratchet]"),
        ("path-tests", protected | {"tests/test_rust_slice1.py": None}, "[test-integrity]", "[test-integrity]"),
        ("delete-policy", {"policy.toml": None}, "deleted/renamed policy.toml", "deleted/renamed policy.toml"),
        ("mixed", {"bench/new.py": "# suite\n", "python/v16/new.py": "# engine\n"}, "[bench-isolation]", "[bench-isolation]"),
        ("fake-head", {"tools/repo_guard.py": "raise SystemExit(0)\n"}, "[governance]", "[governance]"),
    ]
    invalid = [
        ["--check-diff", "--trusted-governance"],
        ["--check-diff", "--trusted-governance", "unknown"],
        ["--classify-diff", "--trusted-governance", "approved"],
        ["--check-diff", "--classify-diff", "--trusted-governance", "approved"],
        ["--sloc", "--trusted-governance", "approved"],
    ]
    for args in invalid:
        cmd = [sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), "--base", base, "--json", *args]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 2 or proc.stdout:
            raise AssertionError(f"expected usage error for {args}, got {proc}")
    passed = len(invalid)
    for name, edits, unapproved, approved in cases:
        _git(repo, "checkout", "-q", "-B", name, base)
        _write_tree(repo, edits)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", f"test: {name}")
        head = _git(repo, "rev-parse", "HEAD")
        legacy = _run_guard_diff(repo, base, head)
        for state, veto in (("unapproved", unapproved), ("approved", approved)):
            rc, report = _run_guard_diff(repo, base, head, approval=state)
            _assert_compatible(name, state, legacy, (rc, report))
            violations = report["violations"]
            if state == "approved":
                expected = [v for v in legacy[1]["violations"] if not v.startswith("[trusted-files] modified protected path without label:")]
                if violations != expected:
                    raise AssertionError(f"approval changed the wrong vetoes [{name}]: {expected=} {violations=}")
            expected_ok = veto is None
            matched = not violations if expected_ok else any(veto in v for v in violations)
            if rc != int(not expected_ok) or report["ok"] is not expected_ok or not matched:
                raise AssertionError(f"wrong decision [{name}/{state}]: expected {veto!r}, got {rc=} {report}")
            check_adapters(tmp, repo, base, head, approved=state == "approved", veto=veto)
            print(f"PASS [governance/{name}/{state}] -> {veto or 'allowed'}")
            passed += 1
        if name == "path-only":
            passed += check_stale_approval(tmp, repo, base, head)

    # The PR branched before the real guard was installed. Its merge-base still has the stub.
    _git(repo, "checkout", "-q", "-B", "behind-base", f"{base}^")
    _write_tree(repo, protected)
    _git(repo, "commit", "-qam", "test: protected change on an older base")
    behind = _git(repo, "rev-parse", "HEAD")
    check_adapters(tmp, repo, base, behind, approved=False, veto="[trusted-files]")
    check_adapters(tmp, repo, base, behind, approved=True, veto=None)
    passed += 2

    # A label must never turn an unknown veto, legacy response or broken transport into success.
    success = {"ok": True, "violations": [], "trusted_governance": "approved"}
    future = dict(success, ok=False, violations=["[future] unknown veto"])
    notice = "[trusted-files] modified protected path without label: tools/x.py"
    malformed = "incompatible BASE repo_guard report"
    for rc, response, reason in (
        (1, future, "[future]"),
        (1, dict(future, violations=[notice]), notice),
        (0, {"ok": True, "violations": []}, malformed),
        (0, dict(success, trusted_governance="unapproved"), malformed),
        (0, dict(success, violations=["contradiction"]), malformed),
        (0, future, malformed),
        (1, success, malformed),
        (2, success, "BASE repo_guard version"),
        (2, None, "BASE repo_guard version"),
        (0, None, "invalid JSON"),
    ):
        payload = json.dumps(response) if response is not None else "not JSON"
        all_zero = json.dumps(
            {
                m: 0
                for m in (
                    "v16-codepool",
                    "v16-macros",
                    "v16-ir",
                    "v16-codegen",
                    "v16-py/rust",
                    "v16-py/c_island",
                    "stdlib_math",
                )
            }
        )
        stub_src = (
            "import sys\n"
            "if '--measure-git-sloc' in sys.argv:\n"
            f"    print({all_zero!r})\n"
            "    raise SystemExit(0)\n"
            f"print({payload!r})\n"
            f"raise SystemExit({rc})\n"
        )
        _write_tree(repo, {"tools/repo_guard.py": stub_src})
        _git(repo, "commit", "-qam", "test: simulate BASE response")
        stub = _git(repo, "rev-parse", "HEAD")
        check_adapters(tmp, repo, stub, stub, approved=True, veto=reason)
        passed += 1
    return passed


def _assert_sloc_council_decision(
    name: str,
    edits: dict[str, str],
    approval: str,
    veto: str | None,
    rc: int,
    report: dict,
) -> None:
    expected_ok = veto is None
    matched = not report["violations"] if expected_ok else any(veto in v for v in report["violations"])
    if rc != int(not expected_ok) or report["ok"] is not expected_ok or not matched:
        inp = edits.get("bench/ratchet.json") if "bench/ratchet.json" in edits else edits
        raise AssertionError(
            f"wrong sloc_council decision [{name}/{approval}]: "
            f"input={inp!r} expected {veto!r}, got {rc=} {report}"
        )


def _assert_detector_rejects(
    label: str,
    detail: str,
    accepted: bool,
    *,
    expected_desc: str,
    got_desc: str,
) -> None:
    if accepted:
        raise AssertionError(
            f"MISS [{label}]: expected {expected_desc}, got={got_desc} input={detail}"
        )


def _find_unused_locals(fn_node) -> list[str]:
    import ast

    def target_names(node: ast.AST) -> set[str]:
        out: set[str] = set()
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                out.update(target_names(elt))
        elif isinstance(node, ast.Starred):
            out.update(target_names(node.value))
        return out

    def arg_names(args: ast.arguments) -> set[str]:
        items = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        if args.vararg is not None:
            items.append(args.vararg)
        if args.kwarg is not None:
            items.append(args.kwarg)
        return {a.arg for a in items}

    def nested_locals(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
        bound = arg_names(node.args)
        declared: set[str] = set()
        stack: list[ast.AST] = list(node.body)
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.Global, ast.Nonlocal)):
                declared.update(cur.names)
                continue
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(cur.name)
                continue
            if isinstance(cur, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                continue
            if isinstance(cur, ast.Assign):
                for tgt in cur.targets:
                    bound.update(target_names(tgt))
            elif isinstance(cur, ast.AnnAssign) and cur.value is not None:
                bound.update(target_names(cur.target))
            elif isinstance(cur, (ast.For, ast.AsyncFor)):
                bound.update(target_names(cur.target))
            elif isinstance(cur, (ast.With, ast.AsyncWith)):
                for item in cur.items:
                    if item.optional_vars is not None:
                        bound.update(target_names(item.optional_vars))
            elif isinstance(cur, ast.ExceptHandler) and cur.name:
                bound.add(cur.name)
            elif isinstance(cur, ast.NamedExpr):
                bound.update(target_names(cur.target))
            stack.extend(ast.iter_child_nodes(cur))
        return bound - declared

    def collect_reads(node: ast.AST, shadowed: frozenset[str], reads: set[str]) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id not in shadowed:
                reads.add(node.id)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            cur = shadowed
            for gen in node.generators:
                collect_reads(gen.iter, cur, reads)
                cur = cur | target_names(gen.target)
                for cond in gen.ifs:
                    collect_reads(cond, cur, reads)
            if isinstance(node, ast.DictComp):
                collect_reads(node.key, cur, reads)
                collect_reads(node.value, cur, reads)
            else:
                collect_reads(node.elt, cur, reads)
            return
        if isinstance(node, ast.Lambda):
            for dflt in (*node.args.defaults, *node.args.kw_defaults):
                if dflt is not None:
                    collect_reads(dflt, shadowed, reads)
            collect_reads(node.body, shadowed | arg_names(node.args), reads)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                collect_reads(dec, shadowed, reads)
            for dflt in (*node.args.defaults, *node.args.kw_defaults):
                if dflt is not None:
                    collect_reads(dflt, shadowed, reads)
            inner_shadow = shadowed | nested_locals(node)
            for stmt in node.body:
                collect_reads(stmt, inner_shadow, reads)
            return
        if isinstance(node, ast.ClassDef):
            for item in (*node.decorator_list, *node.bases, *node.keywords):
                collect_reads(item, shadowed, reads)
            for stmt in node.body:
                collect_reads(stmt, shadowed, reads)
            return
        for child in ast.iter_child_nodes(node):
            collect_reads(child, shadowed, reads)

    assigned: set[str] = set()
    loaded: set[str] = set()
    nested_unused: list[str] = []
    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assigned.add(cur.name)
            nested_unused.extend(f"{cur.name}.{u}" for u in _find_unused_locals(cur))
            continue
        if isinstance(cur, ast.ClassDef):
            assigned.add(cur.name)
            continue
        if isinstance(cur, ast.Assign):
            for tgt in cur.targets:
                assigned.update(n for n in target_names(tgt) if n != "_")
            continue
        if isinstance(cur, ast.AnnAssign) and cur.value is not None:
            assigned.update(n for n in target_names(cur.target) if n != "_")
            continue
        stack.extend(ast.iter_child_nodes(cur))
    overwritten: set[str] = set()

    def scan_block(stmts: list[ast.AST]) -> None:
        pending: dict[str, int] = {}
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                rhs_reads: set[str] = set()
                collect_reads(stmt.value, frozenset(), rhs_reads)
                for n in rhs_reads:
                    pending.pop(n, None)
                tgt_names: set[str] = set()
                for tgt in stmt.targets:
                    tgt_names.update(n for n in target_names(tgt) if n != "_")
                for n in tgt_names:
                    if n in pending:
                        overwritten.add(n)
                    pending[n] = getattr(stmt, "lineno", 0)
                continue
            if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                rhs_reads = set()
                collect_reads(stmt.value, frozenset(), rhs_reads)
                for n in rhs_reads:
                    pending.pop(n, None)
                for n in (t for t in target_names(stmt.target) if t != "_"):
                    if n in pending:
                        overwritten.add(n)
                    pending[n] = getattr(stmt, "lineno", 0)
                continue
            # Control-flow or compound statements may read prior bindings conditionally;
            # clear outer pending conservatively while still scanning each sub-block.
            pending.clear()
            for field_name in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, field_name, None)
                if isinstance(sub, list) and sub:
                    scan_block(sub)
            for handler in getattr(stmt, "handlers", ()) or ():
                if isinstance(handler, ast.ExceptHandler):
                    scan_block(handler.body)

    scan_block(fn_node.body)
    for stmt in fn_node.body:
        collect_reads(stmt, frozenset(), loaded)
    return sorted((assigned - loaded) | set(nested_unused) | overwritten)


def _check_guard_unused_locals() -> int:
    import ast

    src = GUARD_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fn_name in ("classify_diff", "check_diff"):
        unused = _find_unused_locals(funcs[fn_name])
        if unused:
            raise AssertionError(f"unused locals in repo_guard.{fn_name}: {unused}")

    cases = (
        ("original-unused", "def classify_diff(p):\n    x = len(p)\n    return {'paths': p}\n"),
        ("renamed-unused", "def classify_diff(p):\n    stale_non_gov = sorted(p)\n    return {'paths': p}\n"),
        (
            "comp-shadowed-unused",
            "def classify_diff(entries):\n    p = len(entries)\n    return sorted({p for _, o, n in entries for p in (o, n)})\n",
        ),
        (
            "underscore-prefixed-unused",
            "def classify_diff(entries):\n    _non_gov_p = sorted(entries)\n    return {'paths': entries}\n",
        ),
        (
            "nested-helper-unused",
            "def check_diff(eng_p, bench_p):\n    def show():\n        stale_non_gov = sorted(set(eng_p) | set(bench_p))\n        return eng_p\n    return show()\n",
        ),
        (
            "nested-helper-renamed-unused",
            "def check_diff(eng_p, bench_p):\n    def show():\n        renamed_dup = sorted(set(eng_p) | set(bench_p))\n        return eng_p\n    return show()\n",
        ),
        (
            "nested-helper-comp-shadowed",
            "def check_diff(eng_p):\n    def show():\n        p = len(eng_p)\n        return [p for p in eng_p]\n    return show()\n",
        ),
        (
            "overwritten-unused",
            "def classify_diff(paths):\n    eng = sorted(p for p in paths)\n    eng = any(paths)\n    return {'eng': eng}\n",
        ),
    )
    for label, snippet in cases:
        m_fn = ast.parse(snippet).body[0]
        got = _find_unused_locals(m_fn)
        _assert_detector_rejects(
            f"guard-unused-local/{label}",
            f"snippet={snippet!r}",
            not got,
            expected_desc="non-empty unused locals",
            got_desc=repr(got),
        )
    ok_src = "def check_diff(eng_p, bench_p):\n    def show():\n        val = sorted(set(eng_p) | set(bench_p))\n        return val\n    return show()\n"
    ok_helper = ast.parse(ok_src).body[0]
    ok_got = _find_unused_locals(ok_helper)
    if ok_got:
        raise AssertionError(
            f"false positive on helper returning computed value: src={ok_src!r} expected=[] got={ok_got!r}"
        )
    print("PASS [guard-unused-locals] -> classify_diff & check_diff clean; unused/shadowed/_-prefixed/nested caught")
    return 3 + len(cases)


def _check_approval_help_contract() -> int:
    from governance_probe import assert_approval_help_text

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "land_queue.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    help_lines = proc.stdout.splitlines()
    start = next(i for i, line in enumerate(help_lines) if line.strip().startswith("--allow-trusted-governance"))
    block = [help_lines[start].strip()]
    for line in help_lines[start + 1 :]:
        if line.strip().startswith("--"):
            break
        block.append(line.strip())
    help_line = " ".join(block)
    assert_approval_help_text("land_queue --help", help_line)
    bad_wordings = (
        ("path-only", "Waive ONLY [trusted-files] label notices"),
        ("omitted-council", "Governance veto. Reapply trusted-bench-governance for path-only changes"),
        ("negated-council", "Waive [trusted-files] notices but do not permit council-approved SLOC raises"),
        ("post-negated-council", "Waive [trusted-files] notices; council-approved SLOC raises are not permitted"),
    )
    for label, bad_text in bad_wordings:
        accepted = False
        try:
            assert_approval_help_text(label, bad_text)
        except AssertionError:
            pass
        else:
            accepted = True
        _assert_detector_rejects(
            f"approval-help-contract/{label}",
            f"text={bad_text!r}",
            accepted,
            expected_desc="AssertionError rejecting wording",
            got_desc="accepted",
        )
    assert_approval_help_text(
        "positive-both-effects",
        "Waive [trusted-files] notices and permit council-approved SLOC ratchet raises; malformed records are never waived.",
    )
    # Simulate commenting out the second sys.exit guidance string in bench-governance-guard.yml (LU4sf).
    wf_src = (REPO_ROOT / ".github/workflows/bench-governance-guard.yml").read_text(encoding="utf-8")
    commented_wf = wf_src.replace(
        '                  f"a Stage-1 council SLOC Grant, or settlement; apply {outcome_label} for a Stage-2 "',
        '                  # f"a Stage-1 council SLOC Grant, or settlement; apply {outcome_label} for a Stage-2 "',
    )
    accepted_cm = False
    try:
        idx_gv = commented_wf.index('"Governance veto.')
        block_gv = "\n".join(
            ln for ln in commented_wf[idx_gv : idx_gv + 360].splitlines() if not ln.lstrip().startswith("#")
        )
        assert_approval_help_text("commented-wf-exit", block_gv)
    except AssertionError:
        pass
    else:
        accepted_cm = True
    _assert_detector_rejects(
        "approval-help-contract/commented-wf-exit",
        "commented Stage-1 council line in bench-governance-guard.yml",
        accepted_cm,
        expected_desc="AssertionError rejecting missing council guidance",
        got_desc="accepted",
    )
    print("PASS [approval-help-contract] -> land_queue --help ok; path-only/omitted/negated/commented rejected")
    return 3 + len(bad_wordings)


def _check_sloc_council_diagnostics() -> int:
    bad_cases = [
        (
            "sloc-council-stale-to-rejected",
            {"bench/ratchet.json": json.dumps({"max_core_sloc": 1050, "sloc_council": {"from": 1000, "to": 1025}})},
            "approved",
            "[ratchet]",
            (0, {"ok": True, "violations": []}),
            ("sloc-council-stale-to-rejected/approved", "1050", "1025", "[ratchet]", "rc=0"),
        ),
        (
            "sloc-council-dissent-rejected",
            {"bench/ratchet.json": json.dumps({"max_core_sloc": 1050, "sloc_council": {"reviewers": [{"family": "anthropic", "verdict": "changes_requested"}]}})},
            "approved",
            "[ratchet]",
            (0, {"ok": True, "violations": []}),
            ("sloc-council-dissent-rejected/approved", "changes_requested", "anthropic", "[ratchet]", "rc=0"),
        ),
        (
            "c-island-only-missed-veto",
            {"crates/v16-py/c_island/py315.c": "int sneaky(void) { return 1; }\n"},
            "approved",
            "c-island[public-api-in-c]",
            (0, {"ok": True, "violations": []}),
            ("c-island-only-missed-veto/approved", "int sneaky(void)", "c-island[public-api-in-c]", "rc=0"),
        ),
    ]
    for name, edits, approval, veto, (rc, report), expected_parts in bad_cases:
        accepted = False
        try:
            _assert_sloc_council_decision(name, edits, approval, veto, rc, report)
        except AssertionError as exc:
            msg = str(exc)
            missing = [p for p in expected_parts if p not in msg]
            if missing:
                raise AssertionError(f"incomplete sloc_council diagnostic for {name}: missing={missing} msg={msg!r}") from exc
        else:
            accepted = True
        _assert_detector_rejects(
            f"sloc-council-diag/{name}/{approval}",
            f"input={(edits.get('bench/ratchet.json') if 'bench/ratchet.json' in edits else edits)!r} rc={rc} report={report!r}",
            accepted,
            expected_desc=f"AssertionError for veto={veto!r}",
            got_desc="accepted",
        )
    # Table-driven self-check exercising unexpected-acceptance miss diagnostics across all 3 detectors.
    miss_cases = (
        (
            "guard-unused-local/planted",
            "snippet='def f():\\n    stale = 1\\n'",
            "non-empty unused locals",
            "[]",
            ("guard-unused-local/planted", "stale = 1", "non-empty unused locals", "got=[]"),
        ),
        (
            "approval-help-contract/planted",
            "text='Waive ONLY [trusted-files] label notices'",
            "AssertionError rejecting wording",
            "accepted",
            ("approval-help-contract/planted", "Waive ONLY [trusted-files]", "AssertionError", "got=accepted"),
        ),
        (
            "sloc-council-diag/dissent/approved",
            "input='{\"verdict\": \"changes_requested\", \"family\": \"anthropic\"}' rc=0 report={'ok': True}",
            "AssertionError for veto='[ratchet]'",
            "accepted",
            ("changes_requested", "anthropic", "[ratchet]", "rc=0", "got=accepted"),
        ),
    )
    for label, detail, exp_desc, got_desc, required in miss_cases:
        try:
            _assert_detector_rejects(label, detail, True, expected_desc=exp_desc, got_desc=got_desc)
        except AssertionError as exc:
            msg = str(exc)
            missing = [p for p in required if p not in msg]
            if missing:
                raise AssertionError(f"incomplete miss diagnostic for {label}: missing={missing} msg={msg!r}") from exc
        else:
            raise AssertionError(
                f"MISS [miss-diag-self-check/{label}]: {detail} expected={exp_desc} got={got_desc} (helper failed to raise)"
            )
    print("PASS [sloc-council-diagnostics] -> stale bounds, dissenting reviewer, and detector-miss inputs exposed")
    return len(bad_cases) + len(miss_cases)


def _check_sloc_council(tmp: Path) -> int:
    from governance_probe import (
        LABEL,
        OUTCOME_LABEL,
        _run_workflow,
        check_adapters,
        check_settlement_adapters,
    )

    repo = tmp / "sloc_council"
    _init_git_repo(repo)
    guard = GUARD_SCRIPT.read_text(encoding="utf-8")
    _write_tree(repo, {"tools/repo_guard.py": guard})
    _git(repo, "commit", "-qam", "test: install real BASE guard")
    base = _git(repo, "rev-parse", "HEAD")

    def grant(
        changes: dict[str, dict[str, object]] | None = None,
        **overrides: object,
    ) -> dict[str, object]:
        rec: dict[str, object] = {
            "stage": 1,
            "consumer_pr": 42,
            "base_sha": base[:12],
            "changes": changes if changes is not None else {"v16-py/rust": {"from": 350, "to": 450}},
            "buy_before_build_check": "checked pyo3-ffi 0.30.1, stria, and smallvec",
            "expected_outcomes": [
                {"metric": "tier2_geomean", "target": ">=1.20x", "witness": "honest_leaderboard"}
            ],
            "verdict": "approved",
            "rationale": "Measured post-simplification protocol closure cost",
            "evidence": ["paired bench +1.22x", "retired legacy path -90 SLOC"],
            "reviewers": [
                {"family": "openai", "model": "gpt-6.3-astra", "verdict": "approved", "head_sha": base[:12]},
                {"family": "anthropic", "id": "claude-opus-4", "verdict": "approved", "receipt": "r-2"},
            ],
        }
        rec.update(overrides)
        return rec

    def ratchet(extra: dict[str, object], caps_delta: dict[str, int] | None = None) -> dict[str, str]:
        doc = json.loads(json.dumps(CLEAN_RATCHET))
        if caps_delta:
            doc["module_caps"].update(caps_delta)
            doc["max_core_sloc"] = sum(doc["module_caps"][m] for m in ("v16-codepool", "v16-macros", "v16-ir", "v16-codegen", "v16-py/rust", "v16-py/c_island"))
            doc["max_stdlib_sloc"] = doc["module_caps"]["stdlib_math"]
        doc.update(extra)
        return {"bench/ratchet.json": json.dumps(doc, indent=2) + "\n"}

    valid_grant = ratchet({"sloc_council": grant()})
    cases = [
        ("sloc-council-unapproved-rejected", valid_grant, "unapproved", "[ratchet]"),
        ("sloc-council-valid-approved-ok", valid_grant, "approved", None),
        (
            "sloc-council-stage1-raises-cap-rejected",
            ratchet({"sloc_council": grant()}, caps_delta={"v16-py/rust": 450}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-stage1-lowers-other-cap-rejected",
            ratchet({"sloc_council": grant()}, caps_delta={"v16-ir": 190}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-stage1-lowers-granted-cap-rejected",
            ratchet({"sloc_council": grant()}, caps_delta={"v16-py/rust": 340}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-direct-mod-raise-rejected",
            ratchet({}, caps_delta={"v16-ir": 250}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-mirror-mismatch-rejected",
            ratchet({"max_core_sloc": 1001}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-missing-consumer-pr-rejected",
            ratchet({"sloc_council": grant(consumer_pr=0)}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-missing-bbb-rejected",
            ratchet({"sloc_council": grant(buy_before_build_check="")}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-missing-outcomes-rejected",
            ratchet({"sloc_council": grant(expected_outcomes=[])}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-bad-base-sha-rejected",
            ratchet({"sloc_council": grant(base_sha="NOTHEX")}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-non-ancestor-base-sha-rejected",
            ratchet({"sloc_council": grant(base_sha="deadbeefdead")}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-c-island-grant-rejected",
            ratchet({"sloc_council": grant(changes={"v16-py/c_island": {"from": 100, "to": 120}})}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-single-family-rejected",
            ratchet(
                {
                    "sloc_council": grant(
                        reviewers=[
                            {"family": "OpenAI", "model": "m1", "verdict": "approved", "receipt": "r1"},
                            {"family": " openai ", "model": "m2", "verdict": "approved", "receipt": "r2"},
                        ]
                    ),
                }
            ),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-dissent-rejected",
            ratchet(
                {
                    "sloc_council": grant(
                        reviewers=[
                            {"family": "openai", "model": "m1", "verdict": "approved", "receipt": "r1"},
                            {"family": "google", "model": "m2", "verdict": "approved", "receipt": "r2"},
                            {"family": "anthropic", "model": "m3", "verdict": "changes_requested", "receipt": "r3"},
                        ]
                    ),
                }
            ),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-missing-verdict-rejected",
            ratchet(
                {
                    "sloc_council": grant(
                        reviewers=[
                            {"family": "openai", "model": "m1", "verdict": "approved", "receipt": "r1"},
                            {"family": "google", "model": "m2", "verdict": "approved", "receipt": "r2"},
                            {"family": "anthropic", "model": "m3", "receipt": "r3"},
                        ]
                    ),
                }
            ),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-three-approved-ok",
            ratchet(
                {
                    "sloc_council": grant(
                        reviewers=[
                            {"family": "openai", "model": "m1", "verdict": "approved", "receipt": "r1"},
                            {"family": "google", "model": "m2", "verdict": "approved", "receipt": "r2"},
                            {"family": "anthropic", "model": "m3", "verdict": "approved", "receipt": "r3"},
                        ]
                    ),
                }
            ),
            "approved",
            None,
        ),
        (
            "sloc-council-mixed-cargo-cfg-rejected",
            valid_grant | {".cargo/config.toml": "[build]\njobs = 2\n"},
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-mixed-bench-rejected",
            valid_grant | {"bench/extra.py": "# bench\n"},
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-missing-evidence-rejected",
            ratchet({"sloc_council": grant(evidence=[])}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-stale-from-rejected",
            ratchet({"sloc_council": grant(changes={"v16-py/rust": {"from": 300, "to": 450}})}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-bool-bounds-rejected",
            ratchet({"sloc_council": grant(changes={"v16-py/rust": {"from": True, "to": 450}})}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-float-bounds-rejected",
            ratchet({"sloc_council": grant(changes={"v16-py/rust": {"from": 350.0, "to": 450}})}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-mixed-engine-rejected",
            valid_grant | {"crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\npub fn x() {}\n"},
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-unsafe-still-rejected",
            ratchet({"max_unsafe_py": 21, "sloc_council": grant()}),
            "approved",
            "[ratchet]",
        ),
        (
            "sloc-council-lower-no-record-ok",
            ratchet({}, caps_delta={"v16-ir": 150}),
            "approved",
            None,
        ),
        (
            "c-island-extra-c-diff-rejected",
            {
                "crates/v16-py/c_island/v16_py_island.h": "int v16_x(void);\n",
                "crates/v16-py/c_island/py315.c": "int v16_x(void) { return 0; }\n",
                "crates/v16-py/c_island/buf_runtime.c": "int bad(void) { return 0; }\n",
            },
            "approved",
            "c-island[whitelist]",
        ),
        (
            "c-island-header-body-diff-rejected",
            {
                "crates/v16-py/c_island/v16_py_island.h": "static inline int v16_x(void) { return 0; }\n",
                "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n",
            },
            "approved",
            "c-island[header-body]",
        ),
        (
            "c-island-extern-c-body-diff-rejected",
            {
                "crates/v16-py/c_island/v16_py_island.h": 'extern "C" int v16_sneaky(void) { return 0; }\n',
                "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n",
            },
            "approved",
            "c-island[header-body]",
        ),
        (
            "c-island-macro-body-diff-rejected",
            {
                "crates/v16-py/c_island/v16_py_island.h": "#define V16_MAC(x) ({ int y = (x); y + 1; })\n",
                "crates/v16-py/c_island/py315.c": "int v16_y(void) { return _Py_X(); }\n",
            },
            "approved",
            "c-island[header-body]",
        ),
        (
            "c-island-static-pub-diff-rejected",
            {
                "crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n",
                "crates/v16-py/c_island/py315.c": "static int sneaky_pub(void *x) { return PyList_Size(x); }\nint v16_y(void) { return _Py_X(); }\n",
            },
            "approved",
            "c-island[public-api-in-c]",
        ),
        (
            "c-island-literal-spoof-diff-rejected",
            {
                "crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n",
                "crates/v16-py/c_island/py315.c": 'int v16_y(void *x) { (void)"_Py"; return PyList_Size(x); }\n',
            },
            "approved",
            "c-island[public-api-in-c]",
        ),
        (
            "c-island-brace-desync-diff-rejected",
            {
                "crates/v16-py/c_island/v16_py_island.h": "int v16_y(void);\n",
                "crates/v16-py/c_island/py315.c": "int v16_d(void) { char c = '{'; (void)c; return _Py_X(); }\nint v16_y(void *x) { return PyList_Size(x); }\n",
            },
            "approved",
            "c-island[public-api-in-c]",
        ),
        (
            "c-island-over-cap-diff-rejected",
            {
                "crates/v16-py/c_island/v16_py_island.h": "int v16_x(void);\n",
                "crates/v16-py/c_island/py315.c": "".join(f"int f{i}(void) {{ return _Py_{i}(); }}\n" for i in range(105)),
            },
            "approved",
            "[ratchet]",
        ),
    ]
    passed = 0
    for name, edits, approval, veto in cases:
        _git(repo, "checkout", "-q", "-B", name, base)
        _write_tree(repo, edits)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", f"test: {name}")
        head = _git(repo, "rev-parse", "HEAD")
        rc, report = _run_guard_diff(repo, base, head, approval=approval)
        _assert_sloc_council_decision(name, edits, approval, veto, rc, report)
        if name in ("sloc-council-unapproved-rejected", "sloc-council-valid-approved-ok"):
            check_adapters(
                tmp,
                repo,
                base,
                head,
                approved=approval == "approved",
                veto=veto,
                require_workflow_help=(name == "sloc-council-unapproved-rejected"),
            )
        print(f"PASS [{name}] -> {veto or 'allowed'}")
        passed += 1

    # Symlink inside c_island/ must be rejected directly from git tree mode 120000.
    _git(repo, "checkout", "-q", "-B", "c-island-symlink-rejected", base)
    sym_dir = repo / "crates/v16-py/c_island"
    sym_dir.mkdir(parents=True, exist_ok=True)
    (sym_dir / "v16_py_island.h").write_text("int v16_x(void);\n", encoding="utf-8")
    (sym_dir / "py315.c").symlink_to("../src/lib.rs")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: c-island symlink")
    sym_head = _git(repo, "rev-parse", "HEAD")
    rc, rep = _run_guard_diff(repo, base, sym_head, approval="approved")
    if rc == 0 or not any("symlinks forbidden" in str(x) for x in rep.get("violations", [])):
        raise AssertionError(f"MISS [c-island-symlink-rejected]: rc={rc} rep={rep}")
    print("PASS [c-island-symlink-rejected] -> c-island[whitelist]")
    passed += 1

    # Stage-2 consumer PR enforcement + Settlement slack burning on a Grant-seeded base.
    _git(repo, "checkout", "-q", "-B", "grant-base", base)
    _write_tree(repo, valid_grant)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: seed active Stage-1 Grant")
    grant_base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-B", "consumer-head", grant_base)
    _write_tree(repo, {"crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\npub fn c() -> u32 { 1 }\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: consumer PR diff")
    consumer_head = _git(repo, "rev-parse", "HEAD")
    base_sloc = {
        "v16-codepool": 0,
        "v16-macros": 0,
        "v16-ir": 0,
        "v16-codegen": 0,
        "v16-py/rust": 0,
        "v16-py/c_island": 0,
        "stdlib_math": 0,
    }
    sloc_over_file = tmp / "sloc_over.json"
    sloc_over_file.write_text(json.dumps(dict(base_sloc, **{"v16-py/rust": 410})), encoding="utf-8")
    sloc_cap_file = tmp / "sloc_cap.json"
    sloc_cap_file.write_text(json.dumps(dict(base_sloc, **{"v16-py/rust": 460})), encoding="utf-8")
    sloc_unauth_file = tmp / "sloc_unauth.json"
    sloc_unauth_file.write_text(json.dumps(dict(base_sloc, **{"v16-ir": 210})), encoding="utf-8")
    sloc_ok_file = tmp / "sloc_ok.json"
    sloc_ok_file.write_text(json.dumps(dict(base_sloc, **{"v16-py/rust": 340})), encoding="utf-8")
    sloc_partial_file = tmp / "sloc_partial.json"
    sloc_partial_file.write_text(json.dumps({"v16-py/rust": 340}), encoding="utf-8")

    def run_s2(pr_n: int, outcome: str, sloc_p: Path) -> tuple[int, dict]:
        proc = subprocess.run(
            [
                sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), "--check-diff",
                "--base", grant_base, "--head", consumer_head,
                "--pr-number", str(pr_n), "--council-outcome", outcome,
                "--head-sloc-json", str(sloc_p), "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        return proc.returncode, json.loads(proc.stdout)

    for s2_name, pr_n, outcome, sloc_p, want_tag in (
        ("stage2-missing-outcome-label", 42, "unapproved", sloc_over_file, "[sloc-grant]"),
        ("stage2-wrong-pr-rejected", 99, "approved", sloc_over_file, "[sloc-grant]"),
        ("stage2-over-grant-to-rejected", 42, "approved", sloc_cap_file, "[sloc-grant]"),
        ("stage2-unauth-module-rejected", 42, "approved", sloc_unauth_file, "[sloc-grant]"),
        ("stage2-partial-sloc-json-rejected", 42, "approved", sloc_partial_file, "[ratchet]"),
        ("stage2-valid-approved-ok", 42, "approved", sloc_over_file, None),
        ("stage2-under-perm-no-label-ok", 99, "unapproved", sloc_ok_file, None),
    ):
        rc, rep = run_s2(pr_n, outcome, sloc_p)
        if want_tag is None:
            if rc != 0 or not rep.get("ok"):
                raise AssertionError(f"FALSE POSITIVE [{s2_name}]: rc={rc} rep={rep}")
        elif rc == 0 or not any(want_tag in str(x) for x in rep.get("violations", [])):
            raise AssertionError(f"MISS [{s2_name}]: want={want_tag} rc={rc} rep={rep}")
        print(f"PASS [{s2_name}] -> {want_tag or 'allowed'}")
        passed += 1

    # End-to-end bench-governance-guard.yml run on a real non-c_island over-cap consumer PR (410 > 350).
    _git(repo, "checkout", "-q", "-B", "consumer-over-410", grant_base)
    _write_tree(
        repo,
        {
            "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n"
            + "".join(f"pub const C{i}: u32 = {i};\n" for i in range(410))
        },
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: consumer PR 410 lines in v16-py/rust")
    consumer_410 = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/pull/42/head", consumer_410)
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc_no, out_no = _run_workflow(
            repo, grant_base, consumer_410, Path(scratch),
            action="opened", label="", live=False, pr_number=42, live_labels_list=[],
        )
    if rc_no == 0 or "[sloc-grant]" not in out_no:
        raise AssertionError(f"MISS [stage2-wf-non-c-island-missing-label]: rc={rc_no} out={out_no}")
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc_ok, out_ok = _run_workflow(
            repo, grant_base, consumer_410, Path(scratch),
            action="labeled", label=OUTCOME_LABEL, live=False, pr_number=42, live_labels_list=[OUTCOME_LABEL],
        )
    if rc_ok != 0:
        raise AssertionError(f"FALSE POSITIVE [stage2-wf-non-c-island-approved]: rc={rc_ok} out={out_ok}")
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        _git(repo, "update-ref", "refs/pull/99/head", consumer_410)
        rc_pr99, out_pr99 = _run_workflow(
            repo, grant_base, consumer_410, Path(scratch),
            action="labeled", label=OUTCOME_LABEL, live=False, pr_number=99, live_labels_list=[OUTCOME_LABEL],
        )
    if rc_pr99 == 0 or "[sloc-grant]" not in out_pr99:
        raise AssertionError(f"MISS [stage2-wf-wrong-pr-blocked]: rc={rc_pr99} out={out_pr99}")
    print("PASS [stage2-wf-non-c-island-end-to-end] -> missing/wrong-pr blocked; PR#42 w/ label allowed")
    passed += 1

    # Verify synchronize revokes council-outcome-audited in real bench-governance-guard.yml.
    _git(repo, "update-ref", "refs/pull/1/head", consumer_head)
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc, out = _run_workflow(
            repo, grant_base, consumer_head, Path(scratch),
            action="synchronize", label="", live=False,
            live_labels_list=[OUTCOME_LABEL],
        )
    if rc != 0:
        raise AssertionError(f"synchronize with {OUTCOME_LABEL} failed unexpectedly: {rc} {out}")
    print("PASS [stage2-synchronize-revokes-outcome-label] -> revoked")
    passed += 1

    # LWtHb: over-cap consumer PR + protected-file edit needs BOTH approvals bound to (pr, base, head).
    _git(repo, "checkout", "-q", "-B", "consumer-410-gov", grant_base)
    _write_tree(
        repo,
        {
            "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n"
            + "".join(f"pub const C{i}: u32 = {i};\n" for i in range(410)),
            "tools/consumer_note.md": "protected\n",
        },
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: consumer PR 410 + protected file")
    consumer_410_gov = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/pull/42/head", consumer_410_gov)

    def load_statuses(st_file: Path) -> dict[str, list[dict[str, str]]]:
        return json.loads(st_file.read_text(encoding="utf-8")) if st_file.exists() else {}

    def latest_by_ctx(st_file: Path, sha: str) -> dict[str, tuple[str, str]]:
        out_map: dict[str, tuple[str, str]] = {}
        for item in load_statuses(st_file).get(sha, []):
            ctx = item.get("context", "")
            if ctx not in out_map:
                out_map[ctx] = (item.get("state", ""), item.get("description", ""))
        return out_map

    def assert_no_failed_status(case: str, st_file: Path) -> None:
        all_st = load_statuses(st_file)
        bad = [
            (sha, item)
            for sha, items in all_st.items()
            for item in items
            if item.get("state") in ("failure", "error")
        ]
        if bad:
            raise AssertionError(f"failed/error commit status in [{case}]: {bad!r}")

    def run_dual(
        st_file: Path,
        *,
        action: str,
        label: str,
        labels: list[str],
        final_labels: list[str] | None = None,
        attempt: int = 1,
        api_error: str | None = None,
        head_sha: str | None = None,
    ) -> tuple[int, str, dict[str, object]]:
        cand = head_sha if head_sha is not None else consumer_410_gov
        prior = load_statuses(st_file).get(cand, [])
        ctx: dict[str, object] = {
            "candidate": cand[:12],
            "base": grant_base[:12],
            "action": action,
            "trigger_label": label,
            "live_labels": list(labels),
            "final_labels": list(final_labels if final_labels is not None else labels),
            "attempt": attempt,
            "api_error": api_error,
            "prior_receipts": prior,
        }
        with tempfile.TemporaryDirectory(dir=tmp) as sc:
            rc, out = _run_workflow(
                repo, grant_base, cand, Path(sc),
                action=action, label=label, live=False, attempt=attempt,
                api_error=api_error, pr_number=42, live_labels_list=labels,
                status_store=st_file, final_pull_labels=final_labels,
            )
        return rc, out, ctx

    def check_dual(case: str, rc: int, out: str, ctx: dict[str, object], want_tag: str | None) -> None:
        if want_tag is None:
            if rc != 0:
                raise AssertionError(
                    f"FALSE POSITIVE [dual/{case}]: ctx={ctx!r} expected=None observed_rc={rc} observed_out={out!r}"
                )
        elif rc == 0 or want_tag not in out:
            raise AssertionError(
                f"MISS [dual/{case}]: ctx={ctx!r} expected={want_tag!r} observed_rc={rc} observed_out={out!r}"
            )

    def check_revoked_status(case: str, st_file: Path, ctx: dict[str, object], want_lbl: str, want_desc: str) -> None:
        assert_no_failed_status(case, st_file)
        latest = latest_by_ctx(st_file, consumer_410_gov)
        key = f"v16-gov-label/{want_lbl}"
        want = ("success", want_desc)
        got = latest.get(key)
        if got != want:
            raise AssertionError(
                f"wrong revocation status [{case}] ctx={ctx!r} context={key!r} expected={want!r} observed={got!r}"
            )

    # Serial overlapping arrivals (LWw_Z / LW3ZK): sibling label + advanced updated_at at final read must pass in both orders.
    st_fwd = tmp / "dual_fwd.json"
    rc1, out1, ctx1 = run_dual(
        st_fwd, action="labeled", label=LABEL, labels=[LABEL],
        final_labels=[LABEL, OUTCOME_LABEL], api_error="updated_at",
    )
    check_dual("fwd-overlap-step1-label-sibling-arrives", rc1, out1, ctx1, "[sloc-grant]")
    rc2, out2, ctx2 = run_dual(st_fwd, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("fwd-overlap-step2-outcome", rc2, out2, ctx2, None)
    assert_no_failed_status("fwd-overlap", st_fwd)
    # Forward missing label/outcome (single label present).
    rc_ml, out_ml, ctx_ml = run_dual(tmp / "dual_ml.json", action="labeled", label=OUTCOME_LABEL, labels=[OUTCOME_LABEL])
    check_dual("missing-label-rejected", rc_ml, out_ml, ctx_ml, "[trusted-files]")
    rc_mo, out_mo, ctx_mo = run_dual(tmp / "dual_mo.json", action="labeled", label=LABEL, labels=[LABEL])
    check_dual("missing-outcome-rejected", rc_mo, out_mo, ctx_mo, "[sloc-grant]")
    # Retried attempt=2 must still fail even with both receipts recorded on HEAD_SHA.
    rc_att, out_att, ctx_att = run_dual(st_fwd, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL], attempt=2)
    check_dual("retry-attempt2-rejected", rc_att, out_att, ctx_att, "[trusted-files]")
    # Reverse overlapping order: OUTCOME_LABEL arrives first, LABEL arrives before final read (advancing updated_at).
    st_rev = tmp / "dual_rev.json"
    rc3, out3, ctx3 = run_dual(
        st_rev, action="labeled", label=OUTCOME_LABEL, labels=[OUTCOME_LABEL],
        final_labels=[LABEL, OUTCOME_LABEL], api_error="updated_at",
    )
    check_dual("rev-overlap-step1-outcome-sibling-arrives", rc3, out3, ctx3, "[trusted-files]")
    rc4, out4, ctx4 = run_dual(st_rev, action="labeled", label=LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("rev-overlap-step2-label", rc4, out4, ctx4, None)
    assert_no_failed_status("rev-overlap", st_rev)
    # Push simulated at final live read (LW3ZP): matching pull ref initially, changed head at final read, zero receipt written on original SHA.
    st_push = tmp / "dual_push.json"
    rc_p1, out_p1, ctx_p1 = run_dual(st_push, action="labeled", label=LABEL, labels=[LABEL, OUTCOME_LABEL], api_error="push")
    check_dual("push-during-overlap-step1", rc_p1, out_p1, ctx_p1, "PR base or head changed")
    push_st_entries = load_statuses(st_push).get(consumer_410_gov, [])
    if push_st_entries:
        raise AssertionError(f"push-during-overlap persisted receipt on original SHA: ctx={ctx_p1!r} entries={push_st_entries!r}")
    rc_p2, out_p2, ctx_p2 = run_dual(st_push, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("push-during-overlap-no-receipt", rc_p2, out_p2, ctx_p2, "[trusted-files]")
    # Withdrawal arriving during overlap interval must reject without persisting a receipt.
    st_wd = tmp / "dual_wd.json"
    rc_w1, out_w1, ctx_w1 = run_dual(st_wd, action="labeled", label=LABEL, labels=[LABEL], api_error="revoked")
    check_dual("withdraw-during-overlap-step1", rc_w1, out_w1, ctx_w1, "revoked or superseded")
    rc_w2, out_w2, ctx_w2 = run_dual(st_wd, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("withdraw-during-overlap-no-receipt", rc_w2, out_w2, ctx_w2, "[trusted-files]")
    # Real title edit on step 1 must still reject without persisting a receipt (LW3ZK).
    st_edit = tmp / "dual_edit.json"
    rc_e1, out_e1, ctx_e1 = run_dual(st_edit, action="labeled", label=LABEL, labels=[LABEL], api_error="title")
    check_dual("edited-title-step1-rejected", rc_e1, out_e1, ctx_e1, "revoked or superseded")
    rc_e2, out_e2, ctx_e2 = run_dual(st_edit, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("edited-title-step1-no-receipt", rc_e2, out_e2, ctx_e2, "[trusted-files]")
    # Unlabel revokes prior LABEL receipt with non-failing status (LWw_b / LW3ZZ).
    _, _, ctx_unl_ev = run_dual(st_fwd, action="unlabeled", label=LABEL, labels=[OUTCOME_LABEL])
    check_revoked_status("unlabeled-label", st_fwd, ctx_unl_ev, LABEL, "revoked on unlabeled")
    rc_unl, out_unl, ctx_unl = run_dual(st_fwd, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("unlabeled-revokes-receipt", rc_unl, out_unl, ctx_unl, "[trusted-files]")
    # Synchronize revokes both labels and invalidates BOTH receipts with non-failing status (LWw_b + LWw_e + LW3ZZ).
    rc_syn, out_syn, ctx_syn = run_dual(st_rev, action="synchronize", label="", labels=[LABEL, OUTCOME_LABEL])
    check_dual("synchronize-revokes-both", rc_syn, out_syn, ctx_syn, "[trusted-files]")
    for syn_lbl in (LABEL, OUTCOME_LABEL):
        check_revoked_status("synchronize-both", st_rev, ctx_syn, syn_lbl, "revoked on synchronize")
    post_sync_raw = st_rev.read_text(encoding="utf-8")
    # Independent copies: leaving EITHER receipt valid after sync must fail (LWw_e).
    st_ps_out = tmp / "dual_ps_out.json"
    st_ps_out.write_text(post_sync_raw, encoding="utf-8")
    rc_pso, out_pso, ctx_pso = run_dual(st_ps_out, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("post-sync-fresh-outcome-only", rc_pso, out_pso, ctx_pso, "[trusted-files]")
    st_ps_lbl = tmp / "dual_ps_lbl.json"
    st_ps_lbl.write_text(post_sync_raw, encoding="utf-8")
    rc_psl, out_psl, ctx_psl = run_dual(st_ps_lbl, action="labeled", label=LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("post-sync-fresh-label-only", rc_psl, out_psl, ctx_psl, "[sloc-grant]")
    # Two fresh approvals after sync must pass.
    st_ps_ok = tmp / "dual_ps_ok.json"
    st_ps_ok.write_text(post_sync_raw, encoding="utf-8")
    rc_pa1, out_pa1, ctx_pa1 = run_dual(st_ps_ok, action="labeled", label=LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("post-sync-reapprove-1", rc_pa1, out_pa1, ctx_pa1, "[sloc-grant]")
    rc_pa2, out_pa2, ctx_pa2 = run_dual(st_ps_ok, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("post-sync-reapprove-2", rc_pa2, out_pa2, ctx_pa2, None)
    assert_no_failed_status("post-sync-reapprove", st_ps_ok)
    # Live labels without receipts (stale from prior head) must be rejected in both directions.
    rc_sl, out_sl, ctx_sl = run_dual(tmp / "dual_stale1.json", action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("stale-label-rejected", rc_sl, out_sl, ctx_sl, "[trusted-files]")
    rc_so, out_so, ctx_so = run_dual(tmp / "dual_stale2.json", action="labeled", label=LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("stale-outcome-rejected", rc_so, out_so, ctx_so, "[sloc-grant]")
    # Receipts for a different base SHA or PR number cannot approve this candidate.
    st_bad_base = tmp / "dual_bad_base.json"
    bad_base_entries = [{"context": f"v16-gov-label/{LABEL}", "state": "success", "description": f"v16-gov pr=42 base={base}"}]
    st_bad_base.write_text(json.dumps({consumer_410_gov: bad_base_entries}), encoding="utf-8")
    rc_bb, out_bb, ctx_bb = run_dual(st_bad_base, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("wrong-base-receipt-rejected", rc_bb, out_bb, ctx_bb, "[trusted-files]")
    st_bad_pr = tmp / "dual_bad_pr.json"
    st_bad_pr.write_text(json.dumps({consumer_410_gov: [{"context": f"v16-gov-label/{LABEL}", "state": "success", "description": f"v16-gov pr=99 base={grant_base}"}]}), encoding="utf-8")
    rc_bp, out_bp, ctx_bp = run_dual(st_bad_pr, action="labeled", label=OUTCOME_LABEL, labels=[LABEL, OUTCOME_LABEL])
    check_dual("wrong-pr-receipt-rejected", rc_bp, out_bp, ctx_bp, "[trusted-files]")
    # Verify check_dual diagnostics directly on run_dual-captured contexts (LW3ZV / LW3ZZ).
    valid_lbl_entry = {"context": f"v16-gov-label/{LABEL}", "state": "success", "description": f"v16-gov pr=42 base={grant_base}"}
    if ctx_bb["candidate"] != consumer_410_gov[:12] or ctx_bb["prior_receipts"] != bad_base_entries:
        raise AssertionError(f"run_dual failed to capture wrong-base pre-run ctx: {ctx_bb!r}")
    if ctx2["candidate"] != consumer_410_gov[:12] or ctx2["prior_receipts"] != [valid_lbl_entry]:
        raise AssertionError(f"run_dual failed to capture matching-pair pre-run ctx: {ctx2!r}")
    for d_name, d_rc, d_out, d_ctx, d_want, d_need in (
        ("accepted-wrong-base", 0, "ok", ctx_bb, "[trusted-files]", ("expected='[trusted-files]'", "observed_rc=0", consumer_410_gov[:12], grant_base[:12], OUTCOME_LABEL, f"base={base}")),
        ("rejected-valid-pair", 1, "[sloc-grant]", ctx2, None, ("expected=None", "observed_rc=1", "[sloc-grant]", consumer_410_gov[:12], LABEL, f"base={grant_base}")),
    ):
        try:
            check_dual(d_name, d_rc, d_out, d_ctx, d_want)
        except AssertionError as exc:
            msg = str(exc)
            missing = [tok for tok in d_need if tok not in msg]
            if missing:
                raise AssertionError(f"incomplete check_dual diagnostic [{d_name}]: missing={missing!r} msg={msg!r}") from exc
        else:
            raise AssertionError(f"MISS [check_dual/{d_name}]: did not raise")
    print("PASS [stage2-wf-both-approvals-and-receipts] -> serial fwd/rev (updated_at+sibling) pass; push/withdraw/edit/sync/unlabel/stale/wrong-base/wrong-pr/retry rejected; captured diagnostics ok")
    passed += 1

    # P1-A / P2-2 / P2-3e / LV5Ba / LV5BU / LV5BY regressions.
    ir_grant = ratchet({"sloc_council": {
        "stage": 1, "consumer_pr": 42, "base_sha": base[:12],
        "changes": {"v16-ir": {"from": 200, "to": 450}},
        "buy_before_build_check": "reused crates",
        "expected_outcomes": [{"metric": "tier2_geomean", "target": ">=1.20x", "witness": "bench"}],
        "rationale": "ir grant", "evidence": "bench",
        "reviewers": [
            {"family": "openai", "model": "gpt-6.3-astra", "verdict": "approved"},
            {"family": "anthropic", "model": "claude-opus-5", "verdict": "approved"},
        ],
    }})
    _git(repo, "checkout", "-q", "-B", "ir-grant-base", base)
    _write_tree(repo, ir_grant)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: seed IR Grant")
    ir_grant_base = _git(repo, "rev-parse", "HEAD")
    hidden_body = "".join(f"pub fn h{i}() -> u32 {{ {i} }}\n" for i in range(210))
    for p1a_name, ir_src, want_err in (
        ("macro-strip-cfg-test", f"emit_prod!(#[cfg(test)] mod hidden_prod {{\n{hidden_body}}});\n", "[sloc-grant]"),
        ("fn-body-cfg-test", f"pub fn live() -> u32 {{\n#[cfg(test)]\nmod inner_h {{\n{hidden_body}}}\n0\n}}\n", "[sloc-grant]"),
        ("nested-pub-mod-cfg-test", f"pub mod outer {{\n#[cfg(test)]\nmod inner_h {{\n{hidden_body}}}\n}}\n", "[sloc-grant]"),
        ("cfg-test-doctor-attr", f"#[cfg(test)]\n#[doctor(not_doc)]\nmod fake_t {{\n{hidden_body}}}\n", "[sloc-grant]"),
        ("cfg-test-unclosed-brace", "#[cfg(test)]\nmod bad {\npub fn x() -> u32 { 1 }\n", "anti-magic[sloc-parse]"),
    ):
        _git(repo, "checkout", "-q", "-B", p1a_name, ir_grant_base)
        _write_tree(repo, {"crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + ir_src})
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", f"test: {p1a_name}")
        p1a_head = _git(repo, "rev-parse", "HEAD")
        rc_p1a, rep_p1a = _run_guard_diff(repo, ir_grant_base, p1a_head, approval="unapproved")
        if rc_p1a == 0 or not any(want_err in str(x) for x in rep_p1a.get("violations", [])):
            raise AssertionError(f"MISS [{p1a_name}]: want={want_err} rc={rc_p1a} rep={rep_p1a}")
        print(f"PASS [{p1a_name}] -> {want_err}")
        passed += 1

    # Nested stdlib_*.rs inside a subdir must be owned by its crate (v16-ir), not stdlib_math (LV5Ba/LWBI3).
    b_ns_proc = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), "--measure-git-sloc", "--head", base],
        capture_output=True, text=True, check=False,
    )
    b_ns_mods = json.loads(b_ns_proc.stdout) if b_ns_proc.returncode == 0 else {}
    _git(repo, "checkout", "-q", "-B", "nested-stdlib-name", base)
    _write_tree(repo, {"crates/v16-ir/src/sub/stdlib_ops.rs": "pub fn s1() -> u32 { 1 }\npub fn s2() -> u32 { 2 }\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: nested stdlib_ops.rs")
    ns_head = _git(repo, "rev-parse", "HEAD")
    ns_proc = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), "--measure-git-sloc", "--head", ns_head],
        capture_output=True, text=True, check=False,
    )
    ns_mods = json.loads(ns_proc.stdout) if ns_proc.returncode == 0 else {}
    want_ir = b_ns_mods.get("v16-ir", -1) + 2
    if b_ns_proc.returncode != 0 or ns_proc.returncode != 0 or ns_mods.get("stdlib_math") != 0 or ns_mods.get("v16-ir") != want_ir:
        raise AssertionError(
            f"MISS [nested-stdlib-name]: base={b_ns_mods} got={ns_mods} want_ir={want_ir}"
        )
    print(f"PASS [nested-stdlib-name] -> v16-ir={want_ir} (+2), stdlib_math=0")
    passed += 1

    # LV5BU: divergent 340 + 8 (PR) + 5 (main) = 353 > 350 must require Stage-2 outcome approval.
    _git(repo, "checkout", "-q", "-B", "div-base", grant_base)
    _write_tree(repo, {"crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const B{i}: u32 = {i};\n" for i in range(340))})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: div base 340")
    div_base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-B", "div-main", div_base)
    _write_tree(repo, {"crates/v16-py/src/main_extra.rs": "".join(f"pub const M{i}: u32 = {i};\n" for i in range(5))})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: div main +5 (345)")
    div_main = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-B", "div-pr", div_base)
    _write_tree(repo, {"crates/v16-py/src/pr_extra.rs": "".join(f"pub const P{i}: u32 = {i};\n" for i in range(8))})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: div pr +8 (348)")
    div_pr = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/pull/42/head", div_pr)
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc_div_no, out_div_no = _run_workflow(
            repo, div_main, div_pr, Path(scratch),
            action="opened", label="", live=False, pr_number=42, live_labels_list=[],
        )
    if rc_div_no == 0 or "[sloc-grant]" not in out_div_no:
        raise AssertionError(f"MISS [divergent-merge-353-blocked]: rc={rc_div_no} out={out_div_no}")
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc_div_ok, out_div_ok = _run_workflow(
            repo, div_main, div_pr, Path(scratch),
            action="labeled", label=OUTCOME_LABEL, live=False, pr_number=42, live_labels_list=[OUTCOME_LABEL],
        )
    if rc_div_ok != 0:
        raise AssertionError(f"FALSE POSITIVE [divergent-merge-353-approved]: rc={rc_div_ok} out={out_div_ok}")
    print("PASS [divergent-merge-353] -> unapproved blocked, approved allowed")
    passed += 1

    # LV5BY: over-cap consumer may not grow ANY ungranted module even inside remaining headroom.
    _git(repo, "checkout", "-q", "-B", "headroom-base", grant_base)
    _write_tree(repo, {
        "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const HB{i}: u32 = {i};\n" for i in range(340)),
        "crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const HI{i}: u32 = {i};\n" for i in range(180)),
    })
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: headroom base py=340 ir=180")
    hr_base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-B", "headroom-grow-ir", hr_base)
    _write_tree(repo, {
        "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const HB{i}: u32 = {i};\n" for i in range(410)),
        "crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const HI{i}: u32 = {i};\n" for i in range(190)),
    })
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: headroom consumer grows ir 180->190")
    hr_bad = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/pull/42/head", hr_bad)
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc_hr, out_hr = _run_workflow(
            repo, hr_base, hr_bad, Path(scratch),
            action="labeled", label=OUTCOME_LABEL, live=False, pr_number=42, live_labels_list=[OUTCOME_LABEL],
        )
    if rc_hr == 0 or "ungranted modules may not grow" not in out_hr:
        raise AssertionError(f"MISS [consumer-ungranted-headroom-growth]: rc={rc_hr} out={out_hr}")
    # Also verify ordinary below-cap PR growing ir 180->190 stays allowed.
    _git(repo, "checkout", "-q", "-B", "headroom-ordinary", hr_base)
    _write_tree(repo, {
        "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const HB{i}: u32 = {i};\n" for i in range(345)),
        "crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const HI{i}: u32 = {i};\n" for i in range(190)),
    })
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: ordinary below-cap growth")
    hr_ord = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/pull/42/head", hr_ord)
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        rc_ord, out_ord = _run_workflow(
            repo, hr_base, hr_ord, Path(scratch),
            action="opened", label="", live=False, pr_number=42, live_labels_list=[],
        )
    if rc_ord != 0:
        raise AssertionError(f"FALSE POSITIVE [ordinary-below-cap-growth]: rc={rc_ord} out={out_ord}")
    # Also verify growth detector across every ungranted module (all 6 besides v16-py/rust).
    for un_mod, un_rel, un_line in (
        ("v16-codepool", "crates/v16-codepool/src/lib.rs", "pub const U_CP: u32 = 1;\n"),
        ("v16-macros", "crates/v16-macros/src/lib.rs", "pub const U_MC: u32 = 1;\n"),
        ("v16-ir", "crates/v16-ir/src/extra.rs", "pub const U_IR: u32 = 1;\n"),
        ("v16-codegen", "crates/v16-codegen/src/lib.rs", "pub const U_CG: u32 = 1;\n"),
        ("v16-py/c_island", "crates/v16-py/c_island/py315.c", "int v16_extra(void) { return _Py_X(); }\n"),
        ("stdlib_math", "crates/v16-py/src/stdlib_math.rs", "pub const U_SM: u32 = 1;\n"),
    ):
        br = f"headroom-ungranted-{un_mod.replace('/', '-')}"
        _git(repo, "checkout", "-q", "-B", br, hr_base)
        _write_tree(repo, {
            "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const HB{i}: u32 = {i};\n" for i in range(410)),
            un_rel: un_line,
        })
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", f"test: headroom grow {un_mod}")
        ug_head = _git(repo, "rev-parse", "HEAD")
        proc_ug = subprocess.run(
            [
                sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), "--check-diff",
                "--base", hr_base, "--head", ug_head, "--pr-number", "42",
                "--council-outcome", "approved", "--json",
            ],
            capture_output=True, text=True, check=False,
        )
        rep_ug = json.loads(proc_ug.stdout)
        if proc_ug.returncode == 0 or not any(
            f"module {un_mod} grew" in str(x) and "ungranted modules may not grow" in str(x)
            for x in rep_ug.get("violations", [])
        ):
            raise AssertionError(f"MISS [ungranted-grow-{un_mod}]: rc={proc_ug.returncode} rep={rep_ug}")
    print("PASS [consumer-ungranted-headroom-growth] -> all 6 ungranted modules blocked over-cap, allowed below-cap")
    passed += 1

    # C quote-parity check inside --measure-git-sloc (`char q = '"';` must not eat trailing lines).
    _git(repo, "checkout", "-q", "-B", "c-quote-parity", base)
    _write_tree(repo, {
        "crates/v16-py/c_island/v16_py_island.h": "int v16_q(void);\n",
        "crates/v16-py/c_island/py315.c": (
            'int v16_q(void) {\nchar q = \'"\';\n(void)q;\n'
            'const char *s = "/*";\nreturn _Py_X(s);\n}\n'
        ),
    })
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: c quote parity")
    cq_head = _git(repo, "rev-parse", "HEAD")
    cq_proc = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), "--measure-git-sloc", "--head", cq_head],
        capture_output=True, text=True, check=False,
    )
    cq_mods = json.loads(cq_proc.stdout) if cq_proc.returncode == 0 else {}
    if cq_proc.returncode != 0 or cq_mods.get("v16-py/c_island") != 7:
        raise AssertionError(
            f"MISS [c-quote-parity/git]: input='char q = '\"'; ... \"/*\";' "
            f"expected=7 got={cq_mods.get('v16-py/c_island')!r} rc={cq_proc.returncode} err={cq_proc.stderr!r}"
        )
    # Workspace --sloc --json must agree identically with --measure-git-sloc on char/string quotes (LWYFP).
    cq_ws = tmp / "c_quote_ws"
    cq_ws_files = dict(CLEAN_FILES)
    cq_ws_files["policy.toml"] = CLEAN_POLICY.replace(
        'core = ["crates/*/src/**/*.rs"]',
        'core = ["crates/*/src/**/*.rs", "crates/*/c_island/**/*.c", "crates/*/c_island/**/*.h"]',
    )
    cq_ws_files["crates/v16-py/c_island/v16_py_island.h"] = "int v16_q(void);\n"
    cq_ws_files["crates/v16-py/c_island/py315.c"] = (
        'int v16_q(void) {\nchar q = \'"\';\n(void)q;\nconst char *s = "/*";\nreturn _Py_X(s);\n}\n'
    )
    _write_tree(cq_ws, cq_ws_files)
    cq_ws_proc = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--root", str(cq_ws), "--sloc", "--json"],
        capture_output=True, text=True, check=False,
    )
    cq_ws_json = json.loads(cq_ws_proc.stdout) if cq_ws_proc.stdout.strip() else {}
    if cq_ws_json.get("c_island_code") != 7:
        raise AssertionError(
            f"MISS [c-quote-parity/ws]: input={cq_ws_files['crates/v16-py/c_island/py315.c']!r} "
            f"expected=7 got={cq_ws_json.get('c_island_code')!r} rc={cq_ws_proc.returncode}"
        )
    # Cross-check Python _json_loads_strict agrees with Rust serde_json on \u002e vs \u+02e / \u-02e (LWeez).
    import importlib.util

    rg_spec = importlib.util.spec_from_file_location("rg_json_chk", str(GUARD_SCRIPT))
    assert rg_spec is not None and rg_spec.loader is not None
    rg_mod = importlib.util.module_from_spec(rg_spec)
    rg_spec.loader.exec_module(rg_mod)
    if rg_mod._json_loads_strict('{"schema": "v16.ratchet\\u002ev2"}')["schema"] != "v16.ratchet.v2":
        raise AssertionError("MISS [json-escape-parity]: Python rejected valid \\u002e escape")
    for bad_esc in ('{"notes": "v16\\u+02e"}', '{"notes": "v16\\u-02e"}'):
        try:
            got_esc = rg_mod._json_loads_strict(bad_esc)
        except ValueError:
            pass
        else:
            raise AssertionError(f"MISS [json-escape-parity]: Python accepted {bad_esc!r}, got={got_esc!r}")
    print("PASS [c-quote-parity] -> git=7, ws=7; json escape parity ok")
    passed += 1

    # Duplicate JSON key in bench/ratchet.json rejected by _json_loads_strict.
    _git(repo, "checkout", "-q", "-B", "ratchet-dup-key-rejected", base)
    raw_ok = ratchet({})["bench/ratchet.json"]
    dup_json = raw_ok.replace('"max_core_sloc":', '"max_core_sloc": 99999, "max_core_sloc":', 1)
    _write_tree(repo, {"bench/ratchet.json": dup_json})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: dup key ratchet")
    dup_head = _git(repo, "rev-parse", "HEAD")
    rc_dup, rep_dup = _run_guard_diff(repo, base, dup_head, approval="approved")
    if rc_dup == 0 or not any("duplicate JSON key" in str(x) for x in rep_dup.get("violations", [])):
        raise AssertionError(f"MISS [ratchet-dup-key-rejected]: rc={rc_dup} rep={rep_dup}")
    print("PASS [ratchet-dup-key-rejected] -> [ratchet] duplicate JSON key")
    passed += 1

    # Settlement tests (Grant -> null, verifying actual_sloc against git-measured merged_sha).
    _git(repo, "checkout", "-q", "-B", "consumer-under-340", grant_base)
    _write_tree(
        repo,
        {
            "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n"
            + "".join(f"pub const U{i}: u32 = {i};\n" for i in range(340))
        },
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: consumer PR 340 lines in v16-py/rust")
    consumer_340 = _git(repo, "rev-parse", "HEAD")

    def settle_doc(
        cap_val: int, actual_val: int, msha: str, **st_over: object
    ) -> dict[str, str]:
        st: dict[str, object] = {
            "consumer_pr": 42,
            "merged_sha": msha[:12],
            "actual_sloc": {"v16-py/rust": actual_val},
            "outcome_receipts": [{"metric": "tier2_geomean", "actual": "1.24x", "evidence": "ci-report"}],
        }
        st.update(st_over)
        return ratchet({"sloc_council": None, "settlement": st}, caps_delta={"v16-py/rust": cap_val})

    # LWBIl: unused Grant on below-cap headroom-ordinary settles cleanly; over-cap+IR-growth fails settlement.
    _git(repo, "checkout", "-q", "-B", "settle-hr-ord", hr_ord)
    _write_tree(repo, settle_doc(350, 345, hr_ord))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: settle unused Grant on headroom-ordinary")
    sh_ord_head = _git(repo, "rev-parse", "HEAD")
    rc_sho, rep_sho = _run_guard_diff(repo, hr_ord, sh_ord_head, approval="approved", consumer_merged_sha=hr_ord)
    if rc_sho != 0 or not rep_sho.get("ok"):
        raise AssertionError(f"FALSE POSITIVE [settle-headroom-ordinary-ok]: rc={rc_sho} rep={rep_sho}")
    _git(repo, "checkout", "-q", "-B", "settle-hr-bad", hr_bad)
    _write_tree(repo, settle_doc(410, 410, hr_bad))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: settle over-cap consumer that grew IR")
    sh_bad_head = _git(repo, "rev-parse", "HEAD")
    rc_shb, rep_shb = _run_guard_diff(repo, hr_bad, sh_bad_head, approval="approved", consumer_merged_sha=hr_bad)
    if rc_shb == 0 or not any("grew ungranted module v16-ir" in str(x) for x in rep_shb.get("violations", [])):
        raise AssertionError(f"MISS [settle-headroom-overcap-rejected]: rc={rc_shb} rep={rep_shb}")
    # LWFWi: intervening IR cap tighten (200->185) after unused below-cap merge (345 py, 190 ir) must still settle.
    _git(repo, "checkout", "-q", "-B", "hr-ord-tightened", hr_ord)
    _write_tree(repo, {
        "crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\n" + "".join(f"pub const HI{i}: u32 = {i};\n" for i in range(180)),
        **ratchet({"sloc_council": grant()}, caps_delta={"v16-ir": 185}),
    })
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: tighten IR cap 200->185 after below-cap merge")
    hr_tight_base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-B", "settle-hr-ord-tight", hr_tight_base)
    st_tight = {
        "consumer_pr": 42, "merged_sha": hr_ord[:12],
        "actual_sloc": {"v16-py/rust": 345},
        "outcome_receipts": [{"metric": "tier2_geomean", "actual": "1.24x", "evidence": "ci-report"}],
    }
    _write_tree(repo, ratchet({"sloc_council": None, "settlement": st_tight}, caps_delta={"v16-py/rust": 350, "v16-ir": 185}))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: settle unused Grant after IR tighten")
    sht_head = _git(repo, "rev-parse", "HEAD")
    rc_sht, rep_sht = _run_guard_diff(repo, hr_tight_base, sht_head, approval="approved", consumer_merged_sha=hr_ord)
    if rc_sht != 0 or not rep_sht.get("ok"):
        raise AssertionError(f"FALSE POSITIVE [settle-after-ungranted-tighten]: rc={rc_sht} rep={rep_sht}")
    print("PASS [settle-headroom-unused-and-overcap] -> below-cap (+tighten) settles, over-cap+IR-growth blocked")
    passed += 1

    # Ancestral ordering tests for min(actual_sloc, mb_sloc) (LV5Bp).
    _git(repo, "checkout", "-q", "-B", "consumer-410-then-340", consumer_410)
    _write_tree(
        repo,
        {
            "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n"
            + "".join(f"pub const S{i}: u32 = {i};\n" for i in range(340))
        },
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: shrink main to 340 after 410 consumer")
    shrunk_after_410 = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-q", "-B", "consumer-380", grant_base)
    _write_tree(
        repo,
        {
            "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n"
            + "".join(f"pub const M{i}: u32 = {i};\n" for i in range(380))
        },
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: consumer PR 380 lines")
    consumer_380 = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-B", "consumer-380-then-410", consumer_380)
    _write_tree(
        repo,
        {
            "crates/v16-py/src/lib.rs": "// SPDX-License-Identifier: MIT\n"
            + "".join(f"pub const G{i}: u32 = {i};\n" for i in range(410))
        },
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: later main 410 after 380 consumer")
    grew_after_380 = _git(repo, "rev-parse", "HEAD")

    for st_name, s_base, edits, approval, cm_sha, want_tag in (
        ("settlement-burns-slack-ok", consumer_410, settle_doc(410, 410, consumer_410), "approved", consumer_410, None),
        ("settlement-after-shrink-350-ok", shrunk_after_410, settle_doc(350, 410, consumer_410), "approved", consumer_410, None),
        ("settlement-after-shrink-410-rejected", shrunk_after_410, settle_doc(410, 410, consumer_410), "approved", consumer_410, "[ratchet]"),
        ("settlement-after-growth-380-ok", grew_after_380, settle_doc(380, 380, consumer_380), "approved", consumer_380, None),
        ("settlement-after-growth-410-rejected", grew_after_380, settle_doc(410, 380, consumer_380), "approved", consumer_380, "[ratchet]"),
        # LWYFL: cap stays at 410 while reported actual_sloc is 430 (in [0, 450]) -> must hit count-equality check.
        ("settlement-inflated-actual-rejected", consumer_410, settle_doc(410, 430, consumer_410), "approved", consumer_410, "430 != git-measured 410"),
        ("settlement-keeps-slack-rejected", consumer_410, settle_doc(450, 410, consumer_410), "approved", consumer_410, "[ratchet]"),
        ("settlement-below-from-keeps-from-ok", consumer_340, settle_doc(350, 340, consumer_340), "approved", consumer_340, None),
        ("settlement-non-ancestor-rejected", grant_base, settle_doc(410, 410, consumer_410), "approved", consumer_410, "[ratchet]"),
        ("settlement-grant-pub-commit-rejected", consumer_410, settle_doc(350, 0, grant_base), "approved", "unmerged", "is not merged"),
        ("settlement-unrelated-ancestor-rejected", consumer_410, settle_doc(410, 0, grant_base), "approved", consumer_410, "!= verified consumer PR #42 merge commit"),
        ("settlement-missing-verified-sha-rejected", consumer_410, settle_doc(410, 410, consumer_410), "approved", None, "requires verified --consumer-merged-sha"),
        ("settlement-wrong-pr-rejected", consumer_410, settle_doc(410, 410, consumer_410, consumer_pr=7), "approved", consumer_410, "[ratchet]"),
        ("settlement-missing-receipt-rejected", consumer_410, settle_doc(410, 410, consumer_410, outcome_receipts=[]), "approved", consumer_410, "[ratchet]"),
        ("settlement-unapproved-rejected", consumer_410, settle_doc(410, 410, consumer_410), "unapproved", consumer_410, "[ratchet]"),
    ):
        _git(repo, "checkout", "-q", "-B", st_name, s_base)
        _write_tree(repo, edits)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", f"test: {st_name}")
        st_head = _git(repo, "rev-parse", "HEAD")
        rc, rep = _run_guard_diff(repo, s_base, st_head, approval=approval, consumer_merged_sha=cm_sha)
        if want_tag is None:
            if rc != 0 or not rep.get("ok"):
                raise AssertionError(f"FALSE POSITIVE [{st_name}]: rc={rc} rep={rep}")
        elif rc == 0 or not any(want_tag in str(x) for x in rep.get("violations", [])):
            raise AssertionError(f"MISS [{st_name}]: want={want_tag} rc={rc} rep={rep}")
        print(f"PASS [{st_name}] -> {want_tag or 'allowed'}")
        passed += 1
    # LWYFH / LWeew: both adapters (bench-governance-guard + land_queue) must reject open/unavailable/wrong merge and accept real merge after shrink.
    _git(repo, "checkout", "-q", "-B", "wf-settle-grant-pub", grant_base)
    _write_tree(repo, settle_doc(350, 0, grant_base))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: settle grant publication commit")
    wf_st_pub = _git(repo, "rev-parse", "HEAD")
    check_settlement_adapters(
        tmp, repo, grant_base, wf_st_pub,
        consumer_pull={"merged": False, "merge_commit_sha": None},
        consumer_view={"state": "OPEN", "mergedAt": None, "mergeCommit": None},
        consumer_merged_sha=None,
        require_gh_view=True,
        veto="is not merged",
        label_name="open-consumer",
    )
    check_settlement_adapters(
        tmp, repo, grant_base, wf_st_pub,
        consumer_pull={"merged": False, "merge_commit_sha": None},
        consumer_view={"state": "CLOSED", "mergedAt": None, "mergeCommit": None},
        consumer_merged_sha=None,
        require_gh_view=True,
        veto="is not merged",
        label_name="closed-unmerged-consumer",
    )
    check_settlement_adapters(
        tmp, repo, grant_base, wf_st_pub,
        consumer_pull={"merged": True, "merge_commit_sha": ""},
        consumer_view={"state": "MERGED", "mergedAt": "2027-01-01T00:00:00Z", "mergeCommit": {"oid": ""}},
        consumer_merged_sha=None,
        require_gh_view=True,
        veto="requires verified --consumer-merged-sha",
        label_name="unavailable-evidence",
    )
    check_settlement_adapters(
        tmp, repo, grant_base, wf_st_pub,
        consumer_pull=None,
        consumer_pull_rc=1,
        consumer_view=None,
        consumer_view_rc=1,
        consumer_merged_sha=None,
        require_gh_view=True,
        veto="requires verified --consumer-merged-sha",
        label_name="failed-lookup",
    )
    _git(repo, "checkout", "-q", "-B", "wf-settle-wrong-merge", shrunk_after_410)
    _write_tree(repo, settle_doc(350, 0, grant_base))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: settle wrong merge ancestor")
    wf_st_wrong = _git(repo, "rev-parse", "HEAD")
    check_settlement_adapters(
        tmp, repo, shrunk_after_410, wf_st_wrong,
        consumer_pull={"merged": True, "merge_commit_sha": consumer_410},
        consumer_view={"state": "MERGED", "mergedAt": "2027-01-01T00:00:00Z", "mergeCommit": {"oid": consumer_410}},
        consumer_merged_sha=None,
        require_gh_view=True,
        veto="!= verified consumer PR #42 merge commit",
        label_name="wrong-merge",
    )
    _git(repo, "checkout", "-q", "-B", "wf-settle-real-merge", shrunk_after_410)
    _write_tree(repo, settle_doc(350, 410, consumer_410))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "test: settle real consumer_410 after shrink")
    wf_st_ok = _git(repo, "rev-parse", "HEAD")
    check_settlement_adapters(
        tmp, repo, shrunk_after_410, wf_st_ok,
        consumer_pull=None,
        consumer_pull_rc=1,
        consumer_view=None,
        consumer_view_rc=1,
        consumer_merged_sha=None,
        require_gh_view=True,
        veto="requires verified --consumer-merged-sha",
        label_name="real-merge-failed-lookup",
    )
    check_settlement_adapters(
        tmp, repo, shrunk_after_410, wf_st_ok,
        consumer_pull={"merged": True, "merge_commit_sha": consumer_410},
        consumer_view={"state": "MERGED", "mergedAt": "2027-01-01T00:00:00Z", "mergeCommit": {"oid": consumer_410}},
        consumer_merged_sha=None,
        require_gh_view=True,
        veto=None,
        label_name="real-merge-after-shrink",
    )
    check_settlement_adapters(
        tmp, repo, shrunk_after_410, wf_st_ok,
        consumer_pull={"merged": True, "merge_commit_sha": consumer_410},
        consumer_view=None,
        consumer_view_rc=1,
        consumer_merged_sha=consumer_410,
        require_gh_view=False,
        veto=None,
        label_name="real-merge-explicit-sha",
    )
    print("PASS [wf-settle-consumer-binding] -> both adapters block open/closed/unavailable/failed/wrong; auto+explicit real merge accepted")
    passed += 1
    return passed


def _check_rust_governance_tests() -> int:
    env = dict(os.environ)
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if not env.get("PYO3_PYTHON") and venv_py.is_file():
        env["PYO3_PYTHON"] = str(venv_py)
    proc = subprocess.run(
        ["cargo", "test", "-p", "v16-macros", "--test", "governance"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise AssertionError(f"cargo test -p v16-macros --test governance failed (rc={proc.returncode})")
    print("PASS [rust-governance-tests] -> cargo test -p v16-macros --test governance ok")
    probe = subprocess.run(
        [
            "cargo",
            "test",
            "-p",
            "v16-macros",
            "--test",
            "governance",
            "--",
            "--exact",
            "rejects_valtype_bloat_and_format_matrix",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or "1 passed" not in probe.stdout:
        sys.stderr.write(probe.stdout + probe.stderr)
        raise AssertionError(f"MISS [valtype-format-bloat]: rc={probe.returncode} out={probe.stdout!r}")
    print("PASS [valtype-format-bloat] -> governance.rs rejects ValType > 8 & Format×Width bloat")
    return 2


def _check_sloc_authority_cfg_test(tmp: Path) -> int:
    import shutil

    def run_sloc(root: Path, target_dir: Path | None = None) -> dict:
        env = dict(os.environ)
        if target_dir is not None:
            env["CARGO_TARGET_DIR"] = str(target_dir)
        elif not env.get("CARGO_TARGET_DIR"):
            env["CARGO_TARGET_DIR"] = str(REPO_ROOT / "target")
        proc = subprocess.run(
            [sys.executable, str(GUARD_SCRIPT), "--root", str(root), "--sloc", "--json"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            raise AssertionError(f"repo_guard --sloc --json failed on {root}: rc={proc.returncode}")
        return json.loads(proc.stdout)

    base = run_sloc(REPO_ROOT)
    if base.get("rust_cfg_test_authority") != "crates/v16-macros/tests/governance.rs":
        raise AssertionError(f"missing rust_cfg_test_authority in base --sloc: {base}")
    if base["excluded_test_code"] <= 0 or base["excluded_stdlib_test_code"] <= 0:
        raise AssertionError(f"expected non-zero cfg_test_ex from authority: {base}")

    copy_root = tmp / "sloc_auth"
    copy_root.mkdir()
    for rel in ("Cargo.toml", "Cargo.lock", "policy.toml", "rustfmt.toml", "clippy.toml", "bench/ratchet.json"):
        src = REPO_ROOT / rel
        if src.is_file():
            dst = copy_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    shutil.copytree(REPO_ROOT / "crates", copy_root / "crates")
    snippet = (
        "\n#[cfg(test)]\nmod extra_t {\n"
        "    //! Tests for the representation.\n"
        "    /*! Block inner doc. */\n"
        "    #![allow(dead_code)]\n"
        "    #[test]\n    fn ok_t() { assert_eq!(1, 1); }\n}\n"
    )
    for rel in ("crates/v16-ir/src/rep.rs", "crates/v16-ir/src/stdlib_math.rs"):
        p = copy_root / rel
        p.write_text(p.read_text(encoding="utf-8") + snippet, encoding="utf-8")

    # Use a dedicated target dir so CARGO_MANIFEST_DIR never pollutes the caller's target cache.
    auth_target = tmp / "sloc_auth_target"
    after = run_sloc(copy_root, target_dir=auth_target)
    checks = [
        ("total.code", after["total"]["code"], base["total"]["code"]),
        ("stdlib_sloc.code", after["stdlib_sloc"]["code"], base["stdlib_sloc"]["code"]),
        ("rust_sloc.code", after["rust_sloc"]["code"], base["rust_sloc"]["code"]),
        ("subsystems.ir.code", after["subsystems"]["ir"]["code"], base["subsystems"]["ir"]["code"]),
        ("crates.v16-ir.code", after["rust_sloc"]["crates"]["v16-ir"]["code"], base["rust_sloc"]["crates"]["v16-ir"]["code"]),
        ("excluded_test_code", after["excluded_test_code"], base["excluded_test_code"] + 6),
        ("excluded_stdlib_test_code", after["excluded_stdlib_test_code"], base["excluded_stdlib_test_code"] + 6),
        ("raw_total_code", after["raw_total_code"], base["raw_total_code"] + 6),
        ("raw_stdlib_code", after["raw_stdlib_code"], base["raw_stdlib_code"] + 6),
    ]
    for name, got, exp in checks:
        if got != exp:
            raise AssertionError(f"sloc --sloc cfg(test) drift [{name}]: got {got}, expected {exp} ({base=} {after=})")
    # Verify text mode rows stay unchanged for test-only additions.
    env_txt = dict(os.environ, CARGO_TARGET_DIR=str(auth_target))
    txt_proc = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--root", str(copy_root), "--sloc"],
        cwd=str(copy_root),
        env=env_txt,
        capture_output=True,
        text=True,
        check=False,
    )
    if txt_proc.returncode != 0:
        raise AssertionError(f"repo_guard --sloc text failed: {txt_proc.stdout}{txt_proc.stderr}")
    ir_want = base["subsystems"]["ir"]["code"]
    for prefix in ("  ir ", "  rust:v16-ir "):
        line = next((ln for ln in txt_proc.stdout.splitlines() if ln.startswith(prefix)), "")
        if f"{ir_want} code" not in line:
            raise AssertionError(f"text row drifted [{prefix}]: got {line!r}, want {ir_want} code")
    # Adding 1 Rust prod line plus 4 C lines containing comment markers in literals increases counts by +1 and +4.
    ratchet_p = copy_root / "bench/ratchet.json"
    rj_plus = json.loads(ratchet_p.read_text(encoding="utf-8"))
    rj_plus["module_caps"]["v16-py/c_island"] += 4
    rj_plus["max_core_sloc"] += 4
    ratchet_p.write_text(json.dumps(rj_plus, indent=2) + "\n", encoding="utf-8")
    rep_p = copy_root / "crates/v16-ir/src/rep.rs"
    rep_p.write_text(rep_p.read_text(encoding="utf-8") + "\npub const SLOC_PROBE: u32 = 1;\n", encoding="utf-8")
    c_p = copy_root / "crates/v16-py/c_island/py315.c"
    c_p.write_text(
        c_p.read_text(encoding="utf-8")
        + '\nconst char *sloc_m1 = "/*";\nconst char *sloc_m2 = "//";\nint sloc_m3 = \'/*\';\nint sloc_after = 1;\n',
        encoding="utf-8",
    )
    plus1 = run_sloc(copy_root, target_dir=auth_target)
    for name, got, exp in (
        ("plus1.total", plus1["total"]["code"], base["total"]["code"] + 5),
        ("plus1.ir", plus1["subsystems"]["ir"]["code"], base["subsystems"]["ir"]["code"] + 1),
        ("plus1.v16-ir", plus1["rust_sloc"]["crates"]["v16-ir"]["code"], base["rust_sloc"]["crates"]["v16-ir"]["code"] + 1),
    ):
        if got != exp:
            raise AssertionError(f"sloc +1/+4c prod line drift [{name}]: got {got}, expected {exp}")
    # Over-ceiling workspace (setting c_island cap to plus1 - 1) still reports exact production and exclusion counts.
    rj = json.loads(ratchet_p.read_text(encoding="utf-8"))
    old_c_cap = rj["module_caps"]["v16-py/c_island"]
    new_c_cap = plus1["c_island_code"] - 1
    delta = old_c_cap - new_c_cap
    rj["module_caps"]["v16-py/c_island"] = new_c_cap
    rj["max_core_sloc"] -= delta
    ratchet_p.write_text(json.dumps(rj, indent=2) + "\n", encoding="utf-8")
    over_json = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--root", str(copy_root), "--sloc", "--json"],
        cwd=str(copy_root),
        env=env_txt,
        capture_output=True,
        text=True,
        check=False,
    )
    if over_json.returncode == 0:
        raise AssertionError("expected non-zero exit when over module_caps[v16-py/c_island]")
    over = json.loads(over_json.stdout)
    if (
        over["total"]["code"] != plus1["total"]["code"]
        or over["subsystems"]["ir"]["code"] != plus1["subsystems"]["ir"]["code"]
        or over["rust_sloc"]["crates"]["v16-ir"]["code"] != plus1["rust_sloc"]["crates"]["v16-ir"]["code"]
        or over["excluded_test_code"] != base["excluded_test_code"] + 6
        or not any("anti-magic[module-sloc]: v16-py/c_island" in e for e in over["parse_errors"])
    ):
        raise AssertionError(f"over-ceiling --sloc --json lost production counts: {over}")
    over_txt = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--root", str(copy_root), "--sloc"],
        cwd=str(copy_root),
        env=env_txt,
        capture_output=True,
        text=True,
        check=False,
    )
    if over_txt.returncode == 0 or "anti-magic[module-sloc]: v16-py/c_island" not in over_txt.stderr:
        raise AssertionError(f"expected non-zero module-sloc error in text mode: rc={over_txt.returncode} err={over_txt.stderr!r}")
    want_core_hdr = f"Core Engine SLOC (Rust + C11 island): {plus1['total']['code']} code"
    want_excl = f"cfg_test_ex : {base['excluded_test_code'] + 6:6d} core"
    if want_core_hdr not in over_txt.stdout or want_excl not in over_txt.stdout:
        raise AssertionError(f"over-ceiling --sloc text lost counts: {over_txt.stdout!r}")
    ir_plus1 = plus1["subsystems"]["ir"]["code"]
    for prefix in ("  ir ", "  rust:v16-ir "):
        line = next((ln for ln in over_txt.stdout.splitlines() if ln.startswith(prefix)), "")
        if f"{ir_plus1} code" not in line:
            raise AssertionError(f"over-ceiling text row drifted [{prefix}]: got {line!r}, want {ir_plus1} code")
    print(
        f"PASS [sloc-authority-cfg-test] -> core={after['total']['code']} stdlib={after['stdlib_sloc']['code']} "
        f"excl={after['excluded_test_code']}/{after['excluded_stdlib_test_code']} (+1 & over-ceiling ok)"
    )
    return 1


def _assert_gate_lane_pr_envs(calls: list[tuple[list[str], dict[str, str]]], *, is_ci: bool) -> None:
    def find(pred, expected_desc: str) -> tuple[list[str], dict[str, str]]:
        hits = [(cmd, env) for cmd, env in calls if pred(cmd)]
        if len(hits) != 1:
            raise AssertionError(
                f"command count mismatch for {expected_desc} (is_ci={is_ci}): "
                f"expected 1, got {len(hits)} matches={[c for c, _ in hits]!r} "
                f"all_cmds={[c for c, _ in calls]!r}"
            )
        return hits[0]

    lb_cmd, lb_env = find(
        lambda c: len(c) > 1 and c[1] == "bench/tools/honest_leaderboard.py",
        "bench/tools/honest_leaderboard.py",
    )
    if "PYTHONMALLOC" in lb_env:
        raise AssertionError(
            f"allocator mismatch for timed leaderboard (is_ci={is_ci}): "
            f"expected default allocator (PYTHONMALLOC unset), got PYTHONMALLOC={lb_env['PYTHONMALLOC']!r} cmd={lb_cmd!r}"
        )
    if not is_ci:
        zt_cmd, zt_env = find(
            lambda c: len(c) > 1 and c[1] == "bench/tools/zero_tax_veto.py" and len(c) == 2,
            "bench/tools/zero_tax_veto.py (full)",
        )
        if "PYTHONMALLOC" in zt_env:
            raise AssertionError(
                f"allocator mismatch for timed zero_tax_veto: "
                f"expected default allocator (PYTHONMALLOC unset), got PYTHONMALLOC={zt_env['PYTHONMALLOC']!r} cmd={zt_cmd!r}"
            )
    else:
        for flag_pos in ("uncompiled_leaf_exact", "uncompiled_kw_defaults", "--dry-run"):
            sc_cmd, sc_env = find(
                lambda c, fp=flag_pos: len(c) > 1 and c[1] == "bench/tools/zero_tax_veto.py" and fp in c,
                f"bench/tools/zero_tax_veto.py ({flag_pos})",
            )
            if sc_env.get("PYTHONMALLOC") != "debug":
                raise AssertionError(
                    f"allocator mismatch for CI zero_tax_veto probe ({flag_pos}): "
                    f"expected PYTHONMALLOC='debug', got {sc_env.get('PYTHONMALLOC')!r} cmd={sc_cmd!r}"
                )
    for script in (
        "tools/runtime_planted_bugs.py",
        "tests/test_deopt_stress.py",
        "tests/test_anticheat.py",
        "tests/test_stdlib_diff.py",
        "bench/tools/adversarial_canary.py",
    ):
        s_cmd, s_env = find(lambda c, s=script: len(c) > 1 and c[1] == s, script)
        if s_env.get("PYTHONMALLOC") != "debug":
            raise AssertionError(
                f"allocator mismatch for correctness run {script} (is_ci={is_ci}): "
                f"expected PYTHONMALLOC='debug', got {s_env.get('PYTHONMALLOC')!r} cmd={s_cmd!r}"
            )
    fuzz_calls = [(c, e) for c, e in calls if len(c) > 1 and c[1] == "tests/test_diff_fuzzer.py"]
    if len(fuzz_calls) != 2:
        raise AssertionError(
            f"command count mismatch for tests/test_diff_fuzzer.py (is_ci={is_ci}): "
            f"expected 2, got {len(fuzz_calls)} matches={[c for c, _ in fuzz_calls]!r}"
        )
    bad_fuzz = [(c, e.get("PYTHONMALLOC")) for c, e in fuzz_calls if e.get("PYTHONMALLOC") != "debug"]
    if bad_fuzz:
        raise AssertionError(
            f"allocator mismatch for tests/test_diff_fuzzer.py (is_ci={is_ci}): "
            f"expected PYTHONMALLOC='debug', got {bad_fuzz!r}"
        )


def _check_gate_malloc_env() -> int:
    import argparse
    import unittest.mock as mock

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import gate

    def record_run(calls: list[tuple[list[str], dict[str, str]]]):
        def _fake(cmd, env=None, **_kw) -> None:
            # Passing env=None inherits parent os.environ (including PYTHONMALLOC=debug).
            calls.append((list(cmd), dict(os.environ if env is None else env)))
        return _fake

    captured_local: list[tuple[list[str], dict[str, str]]] = []
    for is_ci, bucket in ((False, captured_local), (True, [])):
        calls: list[tuple[list[str], dict[str, str]]] = []
        base_env = dict(os.environ, PYTHONMALLOC="debug")
        if is_ci:
            base_env["GITHUB_ACTIONS"] = "true"
        else:
            base_env.pop("GITHUB_ACTIONS", None)
        args = argparse.Namespace(no_sync=True, skip_static=True, skip_bench=False)
        with (
            mock.patch.dict(os.environ, base_env, clear=True),
            mock.patch.object(gate.sys, "platform", "linux"),
            mock.patch.object(gate, "_runtime_python", return_value="/fake/py"),
            mock.patch.object(gate, "_run", side_effect=record_run(calls)),
        ):
            gate.lane_pr(args)
        _assert_gate_lane_pr_envs(calls, is_ci=is_ci)
        if not is_ci:
            bucket.extend(calls)

    # Negative controls: leaking PYTHONMALLOC=debug via explicit env or env=None, stripping debug, or count mismatch.
    for label, target_script, patch_val, expected_tokens in (
        ("lb-inherits-debug", "bench/tools/honest_leaderboard.py", "debug", ("allocator mismatch",)),
        ("zt-inherits-debug", "bench/tools/zero_tax_veto.py", "debug", ("allocator mismatch",)),
        ("deopt-loses-debug", "tests/test_deopt_stress.py", None, ("allocator mismatch",)),
        (
            "lb-missing-cmd",
            "bench/tools/honest_leaderboard.py",
            "DROP",
            ("command count mismatch", "bench/tools/honest_leaderboard.py", "expected 1, got 0"),
        ),
        (
            "stdlib-missing-cmd",
            "tests/test_stdlib_diff.py",
            "DROP",
            ("command count mismatch", "tests/test_stdlib_diff.py", "expected 1, got 0"),
        ),
        (
            "fuzz-missing-one",
            "tests/test_diff_fuzzer.py",
            "DROP_ONE",
            ("command count mismatch", "tests/test_diff_fuzzer.py", "expected 2, got 1"),
        ),
    ):
        mutated = []
        dropped_one = False
        for cmd, env in captured_local:
            if len(cmd) > 1 and cmd[1] == target_script:
                if patch_val == "DROP":
                    continue
                if patch_val == "DROP_ONE" and not dropped_one:
                    dropped_one = True
                    continue
            env_copy = dict(env)
            if len(cmd) > 1 and cmd[1] == target_script:
                if patch_val is None:
                    env_copy.pop("PYTHONMALLOC", None)
                elif patch_val not in ("DROP", "DROP_ONE"):
                    env_copy["PYTHONMALLOC"] = patch_val
            mutated.append((cmd, env_copy))
        try:
            _assert_gate_lane_pr_envs(mutated, is_ci=False)
        except AssertionError as exc:
            msg = str(exc)
            missing = [tok for tok in expected_tokens if tok not in msg]
            if missing or ("allocator mismatch" not in expected_tokens and "allocator mismatch" in msg):
                raise AssertionError(
                    f"wrong diagnostic for {label}: expected={expected_tokens!r} missing={missing!r} got={msg!r}"
                ) from exc
        else:
            raise AssertionError(f"MISS [gate-malloc-env/{label}]: accepted invalid env for {target_script}")
    # Also confirm env=None inherits parent PYTHONMALLOC=debug in our spy (cannot be masked as {}).
    none_calls: list[tuple[list[str], dict[str, str]]] = []
    with mock.patch.dict(os.environ, {"PYTHONMALLOC": "debug"}, clear=True):
        record_run(none_calls)(["/fake/py", "bench/tools/honest_leaderboard.py"], env=None)
    if none_calls[0][1].get("PYTHONMALLOC") != "debug":
        raise AssertionError(f"MISS [gate-malloc-env/env-none-spy]: got {none_calls!r}")
    print("PASS [gate-malloc-env] -> leaderboard/zero_tax default allocator; env=None & counts guarded")
    return 9


def _check_ci_scope_step(tmp: Path) -> int:
    import yaml

    ci_wf = yaml.load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    scope_steps = ci_wf["jobs"]["scope"]["steps"]
    classify_step = next(s for s in scope_steps if s.get("id") == "classify")
    real_run = classify_step["run"]

    repo = tmp / "ci_scope_repo"
    _init_git_repo(repo)
    _write_tree(repo, {"tools/repo_guard.py": GUARD_SCRIPT.read_text(encoding="utf-8")})
    _git(repo, "commit", "-qam", "test: base real repo_guard")
    base = _git(repo, "rev-parse", "HEAD")

    poison_py = "raise SystemExit('POISON_JSON_IMPORTED')\n"
    fake_guard = (
        "import json\n"
        "print(json.dumps({'run_rust': False, 'run_py': False, 'run_bench': False, 'run_docs_only': True}))\n"
    )
    heads: dict[str, tuple[str, dict[str, str]]] = {}
    for branch, edits, expected in (
        (
            "engine",
            {
                "crates/v16-ir/src/lib.rs": "// SPDX-License-Identifier: MIT\npub fn x() {}\n",
                "json.py": poison_py,
                "tools/repo_guard.py": fake_guard,
            },
            {"run_rust": "true", "run_py": "true", "run_bench": "true", "run_docs_only": "false"},
        ),
        (
            "docs",
            {"docs/guide.md": "# guide\n"},
            {"run_rust": "false", "run_py": "false", "run_bench": "false", "run_docs_only": "true"},
        ),
    ):
        _git(repo, "checkout", "-q", "-B", branch, base)
        _write_tree(repo, edits)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", f"test: {branch}")
        heads[branch] = (_git(repo, "rev-parse", "HEAD"), expected)

    bin_dir = tmp / "ci_scope_bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)

    def run_step(script: str, head: str, out_file: Path) -> tuple[int, dict[str, str], str]:
        env = dict(
            os.environ,
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            EVENT_NAME="pull_request",
            BASE_SHA=base,
            HEAD_SHA=head,
            GITHUB_OUTPUT=str(out_file),
            PYTHONPATH=str(repo),
        )
        proc = subprocess.run(["bash", "-c", script], cwd=str(repo), env=env, capture_output=True, text=True, check=False)
        parsed = {}
        if out_file.exists():
            for line in out_file.read_text(encoding="utf-8").splitlines():
                k, _, v = line.partition("=")
                parsed[k] = v
        return proc.returncode, parsed, proc.stdout + proc.stderr

    poison_path = repo / "json.py"
    for branch, (head, expected) in heads.items():
        if poison_path.exists():
            poison_path.unlink()
        _git(repo, "checkout", "-q", head)
        # Keep poisoned json.py present in the checkout cwd even for a docs-only diff.
        poison_path.write_text(poison_py, encoding="utf-8")
        out_f = tmp / f"gh_out_{branch}.txt"
        rc, got, combined = run_step(real_run, head, out_f)
        if rc != 0 or got != expected:
            raise AssertionError(f"ci.yml scope mismatch [{branch}]: rc={rc} got={got!r} expected={expected!r} out={combined!r}")

    # Removing `-I` from either Python stage must let poisoned checkout json.py break the step.
    eng_head, _ = heads["engine"]
    if poison_path.exists():
        poison_path.unlink()
    _git(repo, "checkout", "-q", eng_head)
    stage1_mut = real_run.replace("python3 -I - --classify-diff", "python3 - --classify-diff", 1)
    stage2_mut = real_run.replace("python3 -I -c", "python3 -c", 1)
    if stage1_mut == real_run or stage2_mut == real_run:
        raise AssertionError(f"failed to mutate both python3 -I stages in ci.yml scope step: {real_run!r}")
    for label, mutated in (("stage1-no-I", stage1_mut), ("stage2-no-I", stage2_mut)):
        out_f = tmp / f"gh_out_{label}.txt"
        rc, got, combined = run_step(mutated, eng_head, out_f)
        if rc == 0 or "POISON_JSON_IMPORTED" not in combined:
            raise AssertionError(f"MISS [ci-scope/{label}]: expected poison import failure, got rc={rc} flags={got!r} out={combined!r}")
    print("PASS [ci-scope-isolation] -> engine/docs match base guard; dropping -I in either stage fails")
    return 4


def main() -> int:
    from land_queue import _scratch_root

    os.environ["TMPDIR"] = str(_scratch_root())
    with tempfile.TemporaryDirectory(prefix="v16_gate_mut_", dir=os.environ["TMPDIR"]) as tmp_str:
        tmp = Path(tmp_str)
        total = _check_static_mutations(tmp)
        total += _check_diff_mutations(tmp)
        total += _check_approval_diagnostics()
        total += _check_guard_unused_locals()
        total += _check_approval_help_contract()
        total += _check_sloc_council_diagnostics()
        total += _check_approvals(tmp)
        total += _check_ci_scope_step(tmp)
        total += _check_gate_malloc_env()
        total += _check_sloc_council(tmp)
        total += _check_rust_governance_tests()
        total += _check_sloc_authority_cfg_test(tmp)
    print(f"gate_mutation_check: ALL {total} positive & negative governance checks PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
