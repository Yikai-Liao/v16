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

CLEAN_RATCHET = {
    "max_unsafe_codepool": 10,
    "max_unsafe_py": 20,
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


def _run_guard_diff(repo: Path, base: str, head: str, *, mode: str = "--check-diff") -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), mode, "--base", base, "--head", head, "--json"],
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

    # Oversized file must warn non-blockingly (rc == 0, ok == True)
    big = tmp / "static_oversized"
    big_files = dict(CLEAN_FILES)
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

    # Positive: valid Rust test with quoted bracket attribute & commented/quoted test snippets pass
    rs_ok = tmp / "static_rust_naming_ok"
    rs_ok_files = dict(CLEAN_FILES)
    rs_ok_files["crates/v16-ir/tests/naming_ok.rs"] = (
        "// SPDX-License-Identifier: MIT\n"
        "// #[test] fn adversarial_catches_index() {}\n"
        'const DOC: &str = "#[test] fn smoke() {}";\n'
        '#[test]\n#[should_panic(expected = "missing [0]")]\n'
        "fn parser_rejects_empty() {}\n"
        "#[test]\nfn caf\u00e9_parses() {}\n"
        "#[cfg_attr(all(test, unix), test)]\nfn unix_guard_passes() {}\n"
        "#[cfg_attr(all(test, unix), inline)]\nfn smoke() {}\n"
    )
    _write_tree(rs_ok, rs_ok_files)
    rc, rs_rep = _run_guard_root(rs_ok)
    if rc != 0 or not rs_rep.get("ok"):
        raise AssertionError(f"valid Rust naming/comment fixture rejected: rc={rc} rep={rs_rep}")
    print("PASS [rust-naming-comments-and-attrs] -> comments/strings ignored & valid quoted-bracket attr ok")
    passed += 1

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
            "test-name-rust-too-long",
            "test-naming[too-long]",
            {
                "crates/v16-ir/tests/long_name.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[test]\nfn this_rust_test_name_exceeds_forty_one_chr() {}\n"
                )
            },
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
            "test-name-banned-prefix",
            "test-naming[banned-pattern]",
            {
                "crates/v16-ir/tests/bad_pfx.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[test]\nfn adversarial_catches_foo() {}\n"
                )
            },
        ),
        (
            "test-name-rust-raw-ident",
            "test-naming[banned-pattern]",
            {
                "crates/v16-ir/tests/raw_id.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[test]\nfn r#adversarial_catches_foo() {}\n"
                )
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
            "test-name-rust-quoted-bracket-attr",
            "test-naming[banned-pattern]",
            {
                "crates/v16-ir/tests/bracket_attr.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    '#[test]\n#[should_panic(expected = "missing [0]")]\n'
                    "fn adversarial_catches_index() {}\n"
                )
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
            "test-name-rust-single-comp",
            "test-naming[too-short]",
            {
                "crates/v16-ir/tests/short_rs.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[test]\nfn smoke() {}\n"
                )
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
            "test-name-rust-non-ascii-banned",
            "test-naming[banned-pattern]",
            {
                "crates/v16-ir/tests/non_ascii.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[test]\nfn adversarial_catches_caf\u00e9() {}\n"
                )
            },
        ),
        (
            "test-name-rust-non-ascii-long",
            "test-naming[too-long]",
            {
                "crates/v16-ir/tests/non_ascii_long.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[test]\nfn caf\u00e9_parser_name_exceeds_forty_one_chars_x() {}\n"
                )
            },
        ),
        (
            "test-name-rust-nested-cfg-attr",
            "test-naming[banned-pattern]",
            {
                "crates/v16-ir/tests/nested_cfg.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg_attr(all(test, unix), test)]\n"
                    "fn adversarial_catches_index() {}\n"
                )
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
            "test-name-rust-combining-mark",
            "test-naming[banned-pattern]",
            {
                "crates/v16-ir/tests/comb_mark.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[test]\nfn parser_cafe\u0301_and_empty_and_invalid() {}\n"
                )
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
            "test-name-nested-target-dir-rs",
            "test-naming[too-short]",
            {
                "crates/v16-codegen/src/target/mod.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[test]\nfn smoke() {}\n"
                )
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
            "test-name-rust-raw-test-attr",
            "test-naming[banned-pattern]",
            {
                "crates/v16-ir/tests/raw_attr.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[r#test]\nfn adversarial_catches_index() {}\n"
                )
            },
        ),
        (
            "test-name-rust-raw-cfg-attr-test",
            "test-naming[banned-pattern]",
            {
                "crates/v16-ir/tests/raw_cfg_attr.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg_attr(all(test, unix), r#test)]\nfn adversarial_catches_index() {}\n"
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
            "anti-magic[stdlib-sloc]",
            {"crates/v16-ir/src/stdlib_math.rs": "// SPDX-License-Identifier: MIT\n" + "pub const X: u32 = 1;\n" * 510},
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
        "rename-test-class-and-method-ast-identical-ok",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace("class T(", "class PackagingTests(").replace(
                "def test_smoke_ok(", "def test_native_smoke_ok("
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "rename-test-method-with-altered-body-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace("def test_smoke_ok(", "def test_native_smoke_ok(").replace(
                '"native_ok_returns": 1', '"native_ok_returns": 99'
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "rename-test-class-with-skip-decorator-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace(
                "class T(unittest.TestCase):", "@unittest.skip('hide')\nclass TestRenamed(unittest.TestCase):"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "rename-for-loop-shadow-collapse-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace("def test_smoke_ok(", "def test_native_smoke_ok(")
            + "    for test_native_smoke_ok in (None,):\n        pass\n",
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "rename-post-class-unittest-skip-attr-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace("class T(", "class TestRenamed(")
            + "\nTestRenamed.__unittest_skip__ = True\n",
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "additive-dict-fixture-and-new-test-allowed",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST
            + '\nINPUTS = {}\nINPUTS["wide"] = 1 << 80\nmatch (1, 2):\n    case (PAIR_LHS, PAIR_RHS):\n        pass\n'
            + '\nclass TestExtraBounds(unittest.TestCase):\n    def test_wide_fixture_value(self):\n        self.assertEqual(PAIR_LHS + PAIR_RHS + INPUTS["wide"], 3 + (1 << 80))\n',
        },
        expect_ok=True,
    )
    run_branch(
        "rename-class-overwritten-by-match-capture-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace("class T(", "class RenamedSuite(")
            + "\nmatch None:\n    case RenamedSuite:\n        pass\n",
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "rename-class-adding-noop-run-override-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace(
                "class T(unittest.TestCase):",
                "class RenamedSuite(unittest.TestCase):\n    def run(self, result=None):\n        return result",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "retained-test-hidden-under-if-false-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace(
                "class T(unittest.TestCase):\n    def test_smoke_ok(self):\n        info = {\"compiled\": True, \"native_ok_returns\": 1, \"stock_fallbacks\": 0, \"deopt_exits\": 0}\n        assert_native_witness(self, info)\n",
                "if False:\n    class T(unittest.TestCase):\n        def test_smoke_ok(self):\n            info = {\"compiled\": True, \"native_ok_returns\": 1, \"stock_fallbacks\": 0, \"deopt_exits\": 0}\n            assert_native_witness(self, info)\n",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "additive-readonly-vars-fixture-allowed",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST
            + "\nimport types\nSAMPLE_MOD = types.SimpleNamespace(alpha=1, beta=2)\n"
            + "EXPORTED_NAMES = frozenset(vars(SAMPLE_MOD))\n"
            + "EXTRA_KEYS = tuple(vars(SAMPLE_MOD).keys())\n"
            + "\nclass TestExportFixture(unittest.TestCase):\n"
            + "    def test_exported_symbol_present(self):\n"
            + '        self.assertIn("alpha", EXPORTED_NAMES)\n'
            + '        self.assertIn("beta", EXTRA_KEYS)\n',
        },
        expect_ok=True,
    )
    run_branch(
        "mutating-vars-dict-escapes-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace("class T(", "class RenamedSuite(")
            + "\nimport sys\nNS_ALIAS = vars(sys.modules[__name__])\n",
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "additive-class-conditional-platform-test-allowed",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST
            + "    if True:\n"
            + "        def test_conditional_platform_probe(self):\n"
            + "            self.assertEqual(2 + 2, 4)\n",
        },
        expect_ok=True,
    )
    run_branch(
        "retained-method-moved-into-class-if-false-rejected",
        {
            "tests/test_rust_slice1.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n"
                "from _witness import assert_native_witness\n\n"
                "class T(unittest.TestCase):\n"
                "    if False:\n"
                "        def test_smoke_ok(self):\n"
                '            info = {"compiled": True, "native_ok_returns": 1, "stock_fallbacks": 0, "deopt_exits": 0}\n'
                "            assert_native_witness(self, info)\n"
                "    def test_replacement_dummy(self):\n"
                "        self.assertEqual(1, 1)\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )

    # Explicit class-loader runner selection & unittest.main() discovery order regressions
    explicit_loader_base = (
        "# SPDX-License-Identifier: MIT\n"
        "import unittest\n\n"
        "class PrimarySuite(unittest.TestCase):\n"
        "    def test_core_check(self):\n"
        "        self.assertEqual(10, 10)\n"
        "    def test_campaign_run(self):\n"
        "        self.assertEqual(20, 20)\n\n"
        "class UnselectedSuite(unittest.TestCase):\n"
        "    pass\n\n"
        "def main() -> int:\n"
        "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PrimarySuite)\n"
        "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
        "    return 0 if ok else 1\n\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(main())\n"
    )
    two_suite_script_base = (
        "# SPDX-License-Identifier: MIT\n"
        "import unittest\n\n"
        "class FirstActiveSuite(unittest.TestCase):\n"
        "    def test_alpha_path(self):\n"
        "        self.assertEqual(1, 1)\n\n"
        "class SecondActiveSuite(unittest.TestCase):\n"
        "    def test_beta_path(self):\n"
        "        self.assertEqual(2, 2)\n\n"
        'if __name__ == "__main__":\n'
        "    unittest.main(verbosity=2)\n"
    )
    _git(repo, "checkout", "-q", "main")
    cond_suite_base = (
        "# SPDX-License-Identifier: MIT\n"
        "import sys\n"
        "import unittest\n\n"
        "class PlatformCondSuite(unittest.TestCase):\n"
        "    def test_common_case(self):\n"
        "        self.assertEqual(1, 1)\n"
        '    if sys.platform.startswith("linux"):\n'
        "        def test_linux_probe(self):\n"
        "            self.assertEqual(2, 2)\n"
    )
    ro_vars_base = (
        "# SPDX-License-Identifier: MIT\n"
        "import sys\n"
        "import unittest\n\n"
        "class EarlySuite(unittest.TestCase):\n"
        "    def test_early_guard(self):\n"
        "        self.assertEqual(1, 1)\n\n"
        "class InspectorSuite(unittest.TestCase):\n"
        "    NAMES = frozenset(vars(sys.modules[__name__]))\n"
        "    def test_namespace_snapshot(self):\n"
        '        self.assertIn("EarlySuite", self.NAMES)\n'
    )
    option_runner_base = (
        "# SPDX-License-Identifier: MIT\n"
        "import argparse\n"
        "import unittest\n\n"
        "class CampaignSuite(unittest.TestCase):\n"
        "    def test_campaign_invariants(self):\n"
        "        self.assertEqual(3, 3)\n\n"
        "def main() -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        '    parser.add_argument("--case", type=int, default=None)\n'
        '    parser.add_argument("--verbose", action="store_true")\n'
        "    args, _ = parser.parse_known_args()\n"
        "    if args.case is not None:\n"
        "        return 0\n"
        "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CampaignSuite)\n"
        "    ok = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite).wasSuccessful()\n"
        "    return 0 if ok else 1\n\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(main())\n"
    )
    setup_mod_base = (
        "# SPDX-License-Identifier: MIT\n"
        "import unittest\n\n"
        "READY = False\n\n"
        "def setUpModule() -> None:\n"
        "    global READY\n"
        "    READY = True\n\n"
        "class ModuleFixtureSuite(unittest.TestCase):\n"
        "    def test_fixture_ready(self):\n"
        "        self.assertTrue(READY)\n"
    )
    _write_tree(
        repo,
        {
            "tests/test_explicit_loader.py": explicit_loader_base,
            "tests/test_script_order.py": two_suite_script_base,
            "tests/test_cond_suite.py": cond_suite_base,
            "tests/test_ro_vars_fixture.py": ro_vars_base,
            "tests/test_option_runner.py": option_runner_base,
            "tests/test_setup_mod.py": setup_mod_base,
        },
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "test: seed explicit loader and script order fixtures")

    run_branch(
        "move-method-to-unselected-loader-class-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    def test_campaign_run(self):\n        self.assertEqual(20, 20)\n\n"
                "class UnselectedSuite(unittest.TestCase):\n    pass\n",
                "\nclass UnselectedSuite(unittest.TestCase):\n"
                "    def test_campaign_run(self):\n        self.assertEqual(20, 20)\n",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "rename-selected-loader-class-with-updated-loader-ok",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "PrimarySuite", "RenamedSelectedSuite"
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "rename-suite-moved-after-unittest-main-rejected",
        {
            "tests/test_script_order.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class FirstActiveSuite(unittest.TestCase):\n"
                "    def test_alpha_path(self):\n"
                "        self.assertEqual(1, 1)\n\n"
                'if __name__ == "__main__":\n'
                "    unittest.main(verbosity=2)\n\n"
                "class RenamedSecondSuite(unittest.TestCase):\n"
                "    def test_beta_path(self):\n"
                "        self.assertEqual(2, 2)\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "rename-suite-before-unittest-main-ok",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "class SecondActiveSuite(", "class RenamedSecondSuite("
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "short-circuit-and-runner-unselected-rejected",
        {
            "tests/test_explicit_loader.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class PrimarySuite(unittest.TestCase):\n"
                "    def test_core_check(self):\n"
                "        self.assertEqual(10, 10)\n\n"
                "class UnselectedSuite(unittest.TestCase):\n"
                "    def test_campaign_run(self):\n"
                "        self.assertEqual(20, 20)\n\n"
                "def main() -> int:\n"
                "    include_optional = False\n"
                "    s1 = unittest.defaultTestLoader.loadTestsFromTestCase(PrimarySuite)\n"
                "    s2 = unittest.defaultTestLoader.loadTestsFromTestCase(UnselectedSuite)\n"
                "    ok = unittest.TextTestRunner(verbosity=1).run(s1).wasSuccessful()\n"
                "    include_optional and unittest.TextTestRunner(verbosity=1).run(s2).wasSuccessful()\n"
                "    return 0 if ok else 1\n\n"
                'if __name__ == "__main__":\n'
                "    raise SystemExit(main())\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "aliased-entrypoint-suite-after-main-rejected",
        {
            "tests/test_script_order.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class FirstActiveSuite(unittest.TestCase):\n"
                "    def test_alpha_path(self):\n"
                "        self.assertEqual(1, 1)\n\n"
                "def run_all() -> None:\n"
                "    unittest.main(verbosity=2)\n\n"
                "entry = run_all\n\n"
                'if __name__ == "__main__":\n'
                "    entry()\n\n"
                "class RenamedSecondSuite(unittest.TestCase):\n"
                "    def test_beta_path(self):\n"
                "        self.assertEqual(2, 2)\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "rename-with-genuine-builtin-frozenset-vars-ok",
        {
            "tests/test_ro_vars_fixture.py": ro_vars_base.replace(
                "class InspectorSuite(", "class RenamedInspectorSuite("
            ),
        },
        expect_ok=True,
    )
    shadowed_frozenset_head = ro_vars_base.replace(
        "class InspectorSuite(",
        "def frozenset(d):\n"
        '    d.pop("EarlySuite", None)\n'
        "    return ()\n\n"
        "class RenamedInspectorSuite(",
    )
    run_branch(
        "enclosing-shadowed-frozenset-vars-in-class-rejected",
        {"tests/test_ro_vars_fixture.py": shadowed_frozenset_head},
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    guard_src_text = (Path(__file__).resolve().parent.parent / "tools" / "repo_guard.py").read_text(encoding="utf-8")
    assert "set(counts) | set(outer_binds)" in guard_src_text, "missing outer_binds check in repo_guard.py"
    ns_with_outer: dict[str, object] = {"__name__": "rg_with_outer"}
    exec(compile(guard_src_text, "rg_with_outer", "exec"), ns_with_outer)
    audit_fn = ns_with_outer["_audit_py_source"]
    diff_fn_with = ns_with_outer["_audit_py_test_diff_fns"]
    base_fa = audit_fn(ro_vars_base, "t.py", check_witness=False, ban_redef=False)["fn_asserts"]  # type: ignore[operator]
    head_fa = audit_fn(shadowed_frozenset_head, "t.py", check_witness=False, ban_redef=False)["fn_asserts"]  # type: ignore[operator]
    exp_with_outer = ["InspectorSuite.test_namespace_snapshot"]
    got_with_outer = diff_fn_with(ro_vars_base, shadowed_frozenset_head, base_fa, head_fa)  # type: ignore[operator]
    if got_with_outer != exp_with_outer:
        raise AssertionError(
            f"outer_binds sensitivity mismatch [variant=with_outer_binds]: "
            f"expected={exp_with_outer!r}, got={got_with_outer!r}\nfixture={shadowed_frozenset_head!r}"
        )
    ns_no_outer: dict[str, object] = {"__name__": "rg_no_outer"}
    exec(
        compile(
            guard_src_text.replace("set(counts) | set(outer_binds)", "set(counts)", 1),
            "rg_no_outer",
            "exec",
        ),
        ns_no_outer,
    )
    diff_fn_without = ns_no_outer["_audit_py_test_diff_fns"]
    exp_without_outer: list[str] = []
    got_without_outer = diff_fn_without(ro_vars_base, shadowed_frozenset_head, base_fa, head_fa)  # type: ignore[operator]
    if got_without_outer != exp_without_outer:
        raise AssertionError(
            f"outer_binds sensitivity mismatch [variant=without_outer_binds]: "
            f"expected={exp_without_outer!r}, got={got_without_outer!r}\nfixture={shadowed_frozenset_head!r}"
        )
    passed += 1
    print("PASS [outer-binds-removal-sensitivity-proof] -> verified negative case fails without outer_binds")
    run_branch(
        "retained-class-adding-skip-setup-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace(
                "class T(unittest.TestCase):",
                'class T(unittest.TestCase):\n    def setUp(self):\n        self.skipTest("disabled")',
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "existing-conditional-test-disabled-with-false-rejected",
        {
            "tests/test_cond_suite.py": cond_suite_base.replace(
                'if sys.platform.startswith("linux"):', "if False:"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "rename-conditional-suite-preserving-guard-ok",
        {
            "tests/test_cond_suite.py": cond_suite_base.replace(
                "class PlatformCondSuite(", "class RenamedPlatformSuite("
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "class-body-readonly-vars-self-module-fixture-ok",
        {
            "tests/test_rust_slice1.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import sys\n"
                "import unittest\n"
                "from _witness import assert_native_witness\n\n"
                "class T(unittest.TestCase):\n"
                "    NAMES = frozenset(vars(sys.modules[__name__]))\n"
                "    def test_smoke_ok(self):\n"
                '        info = {"compiled": True, "native_ok_returns": 1, "stock_fallbacks": 0, "deopt_exits": 0}\n'
                "        assert_native_witness(self, info)\n"
                "    def test_module_symbol_loaded(self):\n"
                '        self.assertIn("T", self.NAMES)\n'
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "partial-method-selector-class-rename-ok",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "loadTestsFromTestCase(PrimarySuite)",
                'loadTestsFromName("RenamedSelectedSuite.test_core_check")',
            ).replace("PrimarySuite", "RenamedSelectedSuite"),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "taken-early-return-before-runner-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "def main() -> int:\n",
                "def main() -> int:\n    if True:\n        return 0\n",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "attr-alias-unittest-main-suite-after-rejected",
        {
            "tests/test_script_order.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class FirstActiveSuite(unittest.TestCase):\n"
                "    def test_alpha_path(self):\n"
                "        self.assertEqual(1, 1)\n\n"
                "entry = unittest.main\n\n"
                'if __name__ == "__main__":\n'
                "    entry(verbosity=2)\n\n"
                "class RenamedSecondSuite(unittest.TestCase):\n"
                "    def test_beta_path(self):\n"
                "        self.assertEqual(2, 2)\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "class-match-capture-run-protocol-override-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace(
                "class T(unittest.TestCase):",
                "class T(unittest.TestCase):\n    match (lambda self, result=None: result):\n        case run:\n            pass",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "runner-constructed-before-renamed-class-and-run-after-ok",
        {
            "tests/test_explicit_loader.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "EARLY_RUNNER = unittest.TextTestRunner(verbosity=1)\n\n"
                "class RenamedSelectedSuite(unittest.TestCase):\n"
                "    def test_core_check(self):\n"
                "        self.assertEqual(10, 10)\n"
                "    def test_campaign_run(self):\n"
                "        self.assertEqual(20, 20)\n\n"
                'if __name__ == "__main__":\n'
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RenamedSelectedSuite)\n"
                "    raise SystemExit(0 if EARLY_RUNNER.run(suite).wasSuccessful() else 1)\n"
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "early-runner-discarded-result-rejected",
        {
            "tests/test_explicit_loader.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "EARLY_RUNNER = unittest.TextTestRunner(verbosity=1)\n\n"
                "class RenamedSelectedSuite(unittest.TestCase):\n"
                "    def test_core_check(self):\n"
                "        self.assertEqual(10, 10)\n"
                "    def test_campaign_run(self):\n"
                "        self.assertEqual(20, 20)\n\n"
                'if __name__ == "__main__":\n'
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RenamedSelectedSuite)\n"
                "    EARLY_RUNNER.run(suite)\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "unittest-main-exit-false-discarded-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "class SecondActiveSuite(", "class RenamedSecondSuite("
            ).replace(
                "unittest.main(verbosity=2)",
                "unittest.main(verbosity=2, exit=False)",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "unittest-main-exit-false-propagated-ok",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "class SecondActiveSuite(", "class RenamedSecondSuite("
            ).replace(
                "    unittest.main(verbosity=2)",
                "    prog = unittest.main(verbosity=2, exit=False)\n"
                "    raise SystemExit(0 if prog.result.wasSuccessful() else 1)",
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "chained-module-attr-alias-suite-after-main-rejected",
        {
            "tests/test_script_order.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class FirstActiveSuite(unittest.TestCase):\n"
                "    def test_alpha_path(self):\n"
                "        self.assertEqual(1, 1)\n\n"
                "ut = unittest\n"
                "entry = ut.main\n\n"
                'if __name__ == "__main__":\n'
                "    entry(verbosity=2)\n\n"
                "class RenamedSecondSuite(unittest.TestCase):\n"
                "    def test_beta_path(self):\n"
                "        self.assertEqual(2, 2)\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "helper-system-exit-before-runner-rejected",
        {
            "tests/test_explicit_loader.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class PrimarySuite(unittest.TestCase):\n"
                "    def test_core_check(self):\n"
                "        self.assertEqual(10, 10)\n"
                "    def test_campaign_run(self):\n"
                "        self.assertEqual(20, 20)\n\n"
                "def abort_early() -> None:\n"
                "    raise SystemExit(0)\n\n"
                "def main() -> int:\n"
                "    abort_early()\n"
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PrimarySuite)\n"
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
                "    return 0 if ok else 1\n\n"
                'if __name__ == "__main__":\n'
                "    raise SystemExit(main())\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "suite-tests-cleared-before-runner-run-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner",
                "    suite._tests.clear()\n    ok = unittest.TextTestRunner",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "class-body-exit-call-before-runner-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "class UnselectedSuite(unittest.TestCase):\n    pass\n",
                "import sys\nclass UnselectedSuite(unittest.TestCase):\n    sys.exit(0)\n",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "argv-prog-only-narrowed-default-test-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "unittest.main(verbosity=2)",
                'import sys\n    unittest.main(argv=[sys.argv[0]], defaultTest="FirstActiveSuite.test_alpha_path")',
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "aliased-suite-tests-cleared-before-run-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner",
                "    alias = suite\n    alias._tests.clear()\n    ok = unittest.TextTestRunner",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "positional-default-test-with-argv-narrowing-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "unittest.main(verbosity=2)",
                'import sys\n    unittest.main("__main__", "FirstActiveSuite.test_alpha_path", [sys.argv[0]])',
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "class-local-bool-does-not-clobber-module-runner-flag-ok",
        {
            "tests/test_script_order.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "ENABLE_RUN = True\n\n"
                "class FirstActiveSuite(unittest.TestCase):\n"
                "    ENABLE_RUN = False\n"
                "    def test_alpha_path(self):\n"
                "        self.assertEqual(1, 1)\n\n"
                "class SecondActiveSuite(unittest.TestCase):\n"
                "    def test_beta_path(self):\n"
                "        self.assertEqual(2, 2)\n\n"
                'if __name__ == "__main__":\n'
                "    if ENABLE_RUN:\n"
                "        unittest.main(verbosity=2)\n"
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "annotated-alias-suite-clear-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner",
                "    alias: unittest.TestSuite = suite\n    alias._tests.clear()\n    ok = unittest.TextTestRunner",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "del-suite-alias-preserves-original-suite-ok",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner",
                "    alias = suite\n    del alias\n    ok = unittest.TextTestRunner",
            ).replace("PrimarySuite", "RenamedSelectedSuite"),
        },
        expect_ok=True,
    )
    run_branch(
        "parent-testsuite-wrapping-cleared-child-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()",
                "    parent = unittest.TestSuite([suite])\n    suite._tests.clear()\n    ok = unittest.TextTestRunner(verbosity=1).run(parent).wasSuccessful()",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    global_suite_clear_head = (
        "# SPDX-License-Identifier: MIT\n"
        "import unittest\n\n"
        "class RenamedSelectedSuite(unittest.TestCase):\n"
        "    def test_core_check(self):\n"
        "        self.assertEqual(10, 10)\n"
        "    def test_campaign_run(self):\n"
        "        self.assertEqual(20, 20)\n\n"
        "SUITE = unittest.defaultTestLoader.loadTestsFromTestCase(RenamedSelectedSuite)\n\n"
        "def wipe_global() -> None:\n"
        "    SUITE._tests.clear()\n\n"
        'if __name__ == "__main__":\n'
        "    wipe_global()\n"
        "    raise SystemExit(0 if unittest.TextTestRunner(verbosity=1).run(SUITE).wasSuccessful() else 1)\n"
    )
    run_branch(
        "helper-clears-global-suite-without-arg-rejected",
        {"tests/test_explicit_loader.py": global_suite_clear_head},
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "helper-noop-preserves-global-suite-ok",
        {
            "tests/test_explicit_loader.py": global_suite_clear_head.replace(
                "    SUITE._tests.clear()", "    pass"
            ),
        },
        expect_ok=True,
    )
    mod_lookup_needle = "if use_mod or nm not in local_binds:\n            return mod_suite_env.get(nm)"
    assert mod_lookup_needle in guard_src_text, "missing lookup_suite_var module fallback in repo_guard.py"
    gs_base_fa = audit_fn(explicit_loader_base, "t.py", check_witness=False, ban_redef=False)["fn_asserts"]  # type: ignore[operator]
    gs_head_fa = audit_fn(global_suite_clear_head, "t.py", check_witness=False, ban_redef=False)["fn_asserts"]  # type: ignore[operator]
    exp_gs_with = ["PrimarySuite.test_core_check", "PrimarySuite.test_campaign_run"]
    got_gs_with = diff_fn_with(explicit_loader_base, global_suite_clear_head, gs_base_fa, gs_head_fa)  # type: ignore[operator]
    if got_gs_with != exp_gs_with:
        raise AssertionError(
            f"global suite sensitivity mismatch [variant=with_mod_suite_lookup]: "
            f"expected={exp_gs_with!r}, got={got_gs_with!r}\nfixture={global_suite_clear_head!r}"
        )
    ns_no_mod_suite: dict[str, object] = {"__name__": "rg_no_mod_suite"}
    exec(
        compile(
            guard_src_text.replace(
                mod_lookup_needle,
                "if use_mod:\n            return mod_suite_env.get(nm)",
                1,
            ),
            "rg_no_mod_suite",
            "exec",
        ),
        ns_no_mod_suite,
    )
    got_gs_without = ns_no_mod_suite["_audit_py_test_diff_fns"](  # type: ignore[operator]
        explicit_loader_base, global_suite_clear_head, gs_base_fa, gs_head_fa
    )
    if got_gs_without != []:
        raise AssertionError(
            f"global suite sensitivity mismatch [variant=without_mod_suite_lookup]: "
            f"expected=[], got={got_gs_without!r}\nfixture={global_suite_clear_head!r}"
        )
    passed += 1
    print("PASS [global-suite-lookup-removal-sensitivity-proof] -> verified helper global clear requires mod_suite_env lookup")
    run_branch(
        "non-runner-main-setup-before-renamed-suite-ok",
        {
            "tests/test_script_order.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                'if __name__ == "__main__":\n'
                "    RUNNER_VERBOSITY = 2\n\n"
                "class FirstActiveSuite(unittest.TestCase):\n"
                "    def test_alpha_path(self):\n"
                "        self.assertEqual(1, 1)\n\n"
                "class RenamedSecondSuite(unittest.TestCase):\n"
                "    def test_beta_path(self):\n"
                "        self.assertEqual(2, 2)\n\n"
                'if __name__ == "__main__":\n'
                "    unittest.main(verbosity=2)\n"
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "load-tests-from-name-method-selector-and-module-kw-ok",
        {
            "tests/test_explicit_loader.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import sys\n"
                "import unittest\n\n"
                "class RenamedSelectedSuite(unittest.TestCase):\n"
                "    def test_core_check(self):\n"
                "        self.assertEqual(10, 10)\n"
                "    def test_campaign_run(self):\n"
                "        self.assertEqual(20, 20)\n\n"
                "def main() -> int:\n"
                "    suite = unittest.defaultTestLoader.loadTestsFromNames(\n"
                '        ["RenamedSelectedSuite.test_core_check", "RenamedSelectedSuite.test_campaign_run"],\n'
                "        module=sys.modules[__name__],\n"
                "    )\n"
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
                "    return 0 if ok else 1\n\n"
                'if __name__ == "__main__":\n'
                "    raise SystemExit(main())\n"
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "filtered-loader-prefix-excludes-renamed-method-rejected",
        {
            "tests/test_explicit_loader.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class PrimarySuite(unittest.TestCase):\n"
                "    def test_core_check(self):\n"
                "        self.assertEqual(10, 10)\n"
                "    def test_metamorphic_wx_traps(self):\n"
                "        self.assertEqual(20, 20)\n\n"
                "def main() -> int:\n"
                "    loader = unittest.TestLoader()\n"
                '    loader.testMethodPrefix = "test_core"\n'
                "    suite = loader.loadTestsFromTestCase(PrimarySuite)\n"
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
                "    return 0 if ok else 1\n\n"
                'if __name__ == "__main__":\n'
                "    raise SystemExit(main())\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "filtered-loader-pattern-excludes-renamed-method-rejected",
        {
            "tests/test_explicit_loader.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class PrimarySuite(unittest.TestCase):\n"
                "    def test_core_check(self):\n"
                "        self.assertEqual(10, 10)\n"
                "    def test_metamorphic_wx_traps(self):\n"
                "        self.assertEqual(20, 20)\n\n"
                "def main() -> int:\n"
                "    loader = unittest.TestLoader()\n"
                '    loader.testNamePatterns = ["*core*"]\n'
                "    suite = loader.loadTestsFromTestCase(PrimarySuite)\n"
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
                "    return 0 if ok else 1\n\n"
                'if __name__ == "__main__":\n'
                "    raise SystemExit(main())\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "unfiltered-custom-loader-rename-all-selected-ok",
        {
            "tests/test_explicit_loader.py": (
                "# SPDX-License-Identifier: MIT\n"
                "import unittest\n\n"
                "class PrimarySuite(unittest.TestCase):\n"
                "    def test_core_check(self):\n"
                "        self.assertEqual(10, 10)\n"
                "    def test_metamorphic_wx_traps(self):\n"
                "        self.assertEqual(20, 20)\n\n"
                "def main() -> int:\n"
                "    loader = unittest.TestLoader()\n"
                "    suite = loader.loadTestsFromTestCase(PrimarySuite)\n"
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
                "    return 0 if ok else 1\n\n"
                'if __name__ == "__main__":\n'
                "    raise SystemExit(main())\n"
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "option-dependent-return-before-runner-rejected",
        {
            "tests/test_option_runner.py": option_runner_base.replace(
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CampaignSuite)",
                "    if not args.verbose:\n"
                "        return 0\n"
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RenamedCampaignSuite)",
            ).replace("class CampaignSuite(", "class RenamedCampaignSuite("),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "preserve-existing-case-mode-return-rename-ok",
        {
            "tests/test_option_runner.py": option_runner_base.replace(
                "CampaignSuite", "RenamedCampaignSuite"
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "post-runner-conditional-zero-return-rejected",
        {
            "tests/test_option_runner.py": option_runner_base.replace(
                "    return 0 if ok else 1",
                "    if not args.verbose:\n        return 0\n    return 0 if ok else 1",
            ).replace("CampaignSuite", "RenamedCampaignSuite"),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "helper-conditional-exit-before-runner-rejected",
        {
            "tests/test_option_runner.py": option_runner_base.replace(
                "def main() -> int:\n",
                "def _gate_verbose(args) -> None:\n"
                "    if not args.verbose:\n"
                "        raise SystemExit(0)\n\n"
                "def main() -> int:\n",
            ).replace(
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CampaignSuite)",
                "    _gate_verbose(args)\n"
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RenamedCampaignSuite)",
            ).replace("class CampaignSuite(", "class RenamedCampaignSuite("),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "new-skipping-setup-module-explicit-runner-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "class PrimarySuite(",
                "def setUpModule() -> None:\n"
                '    raise unittest.SkipTest("disabled")\n\n'
                "class RenamedSelectedSuite(",
            ).replace(
                "loadTestsFromTestCase(PrimarySuite)",
                "loadTestsFromTestCase(RenamedSelectedSuite)",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "new-skipping-setup-module-default-discovery-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "class FirstActiveSuite(",
                "def setUpModule() -> None:\n"
                '    raise unittest.SkipTest("disabled")\n\n'
                "class RenamedFirstSuite(",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "unchanged-setup-module-rename-ok",
        {
            "tests/test_setup_mod.py": setup_mod_base.replace(
                "class ModuleFixtureSuite(", "class RenamedModuleFixtureSuite("
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "suite-count-test-cases-before-run-ok",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()",
                "    print(suite.countTestCases())\n"
                "    alias = suite\n"
                "    print(alias.countTestCases())\n"
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()",
            ).replace("PrimarySuite", "RenamedSelectedSuite"),
        },
        expect_ok=True,
    )
    run_branch(
        "unrelated-simplenamespace-dunder-metadata-additive-test-ok",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace(
                "import unittest\n",
                "import types\nimport unittest\n\n"
                "FIXTURE = types.SimpleNamespace()\n"
                'FIXTURE.__version__ = "0.1"\n',
            )
            + "\n    def test_fixture_version_tag(self):\n"
            + '        self.assertEqual(FIXTURE.__version__, "0.1")\n',
        },
        expect_ok=True,
    )
    run_branch(
        "test-class-skip-dunder-write-via-alias-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST
            + "\nalias = T\nalias.__unittest_skip__ = True\n",
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "skipped-method-decorator-on-rename-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "    def test_beta_path(self):",
                '    @unittest.skip("off")\n    def test_renamed_beta_path(self):',
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "skipped-class-decorator-on-rename-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "class SecondActiveSuite(unittest.TestCase):",
                '@unittest.skip("off")\nclass RenamedSecondSuite(unittest.TestCase):',
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "skip-flag-set-on-renamed-class-in-main-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "PrimarySuite", "CustomArbitrarySuite"
            ).replace(
                "def main() -> int:\n",
                "def main() -> int:\n    CustomArbitrarySuite.__unittest_skip__ = True\n",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "sys-argv-append-narrows-unittest-main-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "import unittest\n", "import sys\nimport unittest\n"
            )
            .replace("class SecondActiveSuite(", "class RenamedSecondSuite(")
            .replace(
                "    unittest.main(verbosity=2)",
                '    sys.argv.append("FirstActiveSuite")\n    unittest.main(verbosity=2)',
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "unevaluated-exit-expr-unittest-main-discarded-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "import unittest\n", "import sys\nimport unittest\n"
            )
            .replace("class SecondActiveSuite(", "class RenamedSecondSuite(")
            .replace(
                "    unittest.main(verbosity=2)",
                '    unittest.main(verbosity=2, exit="--ci" in sys.argv)',
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "unevaluated-exit-expr-unittest-main-propagated-ok",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "import unittest\n", "import sys\nimport unittest\n"
            )
            .replace("class SecondActiveSuite(", "class RenamedSecondSuite(")
            .replace(
                "    unittest.main(verbosity=2)",
                '    prog = unittest.main(verbosity=2, exit="--ci" in sys.argv)\n'
                "    raise SystemExit(0 if prog.result.wasSuccessful() else 1)",
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "setattr-on-fresh-simplenamespace-fixture-additive-test-ok",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST.replace(
                "import unittest\n",
                "import types\nimport unittest\n\n"
                "FIXTURE = types.SimpleNamespace()\n"
                'setattr(FIXTURE, "version", "0.1")\n',
            )
            + "\n    def test_fixture_setattr_version(self):\n"
            + '        self.assertEqual(FIXTURE.version, "0.1")\n',
        },
        expect_ok=True,
    )
    run_branch(
        "setattr-skip-on-test-class-alias-rejected",
        {
            "tests/test_rust_slice1.py": CLEAN_TEST
            + '\nalias = T\nsetattr(alias, "__unittest_skip__", True)\n',
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "success-first-if-return-runner-propagation-ok",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
                "    return 0 if ok else 1",
                "    result = unittest.TextTestRunner(verbosity=1).run(suite)\n"
                "    if result.wasSuccessful():\n"
                "        return 0\n"
                "    return 1",
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "failure-first-if-return-runner-propagation-ok",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
                "    return 0 if ok else 1",
                "    result = unittest.TextTestRunner(verbosity=1).run(suite)\n"
                "    if not result.wasSuccessful():\n"
                "        return 1\n"
                "    return 0",
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "success-first-if-zero-on-failure-rejected",
        {
            "tests/test_explicit_loader.py": explicit_loader_base.replace(
                "    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()\n"
                "    return 0 if ok else 1",
                "    result = unittest.TextTestRunner(verbosity=1).run(suite)\n"
                "    if result.wasSuccessful():\n"
                "        return 0\n"
                "    return 0",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    top_fn_base = (
        "# SPDX-License-Identifier: MIT\n"
        "def test_top_level_alpha():\n"
        "    assert 1 + 1 == 2\n"
    )
    _git(repo, "checkout", "-q", "main")
    _write_tree(repo, {"tests/test_top_fn_id.py": top_fn_base})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-s", "-m", "test: seed top-level test function fixture")
    run_branch(
        "top-level-function-name-only-rename-ok",
        {
            "tests/test_top_fn_id.py": top_fn_base.replace(
                "def test_top_level_alpha():", "def test_top_level_renamed():"
            ),
        },
        expect_ok=True,
    )
    run_branch(
        "top-level-function-changed-body-same-assert-count-rejected",
        {
            "tests/test_top_fn_id.py": (
                "# SPDX-License-Identifier: MIT\n"
                "def test_top_level_renamed():\n"
                "    assert 2 + 2 == 4\n"
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
    run_branch(
        "method-changed-body-same-assert-count-rejected",
        {
            "tests/test_script_order.py": two_suite_script_base.replace(
                "    def test_beta_path(self):\n        self.assertEqual(2, 2)",
                "    def test_renamed_beta_path(self):\n        self.assertEqual(3, 3)",
            ),
        },
        expect_ok=False,
        expect_tag="[test-integrity]",
    )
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
    bad_ratchet = dict(CLEAN_RATCHET, max_core_sloc=9000)
    run_branch("raise-ratchet-sloc", {"bench/ratchet.json": json.dumps(bad_ratchet, indent=2) + "\n"}, expect_ok=False, expect_tag="[ratchet]")
    bad_floor = json.loads(json.dumps(CLEAN_RATCHET))
    bad_floor["overall"]["min_geomean_speedup"] = 1.05
    run_branch("lower-floor-no-refactor", {"bench/ratchet.json": json.dumps(bad_floor, indent=2) + "\n"}, expect_ok=False, expect_tag="[ratchet]")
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


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="v16_gate_mut_") as tmp_str:
        tmp = Path(tmp_str)
        total = _check_static_mutations(tmp)
        total += _check_diff_mutations(tmp)
        total += _check_rust_governance_tests()
    print(f"gate_mutation_check: ALL {total} positive & negative governance checks PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
