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
    repo: Path, base: str, head: str, *, mode: str = "--check-diff", approval: str | None = None,
) -> tuple[int, dict]:
    cmd = [sys.executable, str(GUARD_SCRIPT), "--git-dir", str(repo), mode, "--base", base, "--head", head, "--json"]
    if approval is not None:
        cmd.extend(["--trusted-governance", approval])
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

    # Positive: strictly #[cfg(test)] mod <name> { ... } excluded from core_sloc & stdlib_sloc,
    # keeping code after mod tests, nested mods, escaped quotes, raw strings, comments, and mod decls.
    cfg_ok = tmp / "static_cfg_test_sloc_ok"
    cfg_files = dict(CLEAN_FILES)
    cfg_files["crates/v16-py/src/cfg_sloc.rs"] = (
        "// SPDX-License-Identifier: MIT\n"
        "pub fn before_tests() -> u32 { 1 }\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    mod inner {\n"
        "        fn helper() -> &'static str {\n"
        '            let _ = ("}", r#"}"#, br#"}"#, cr#"}"#, \'}\', b\'}\', (\'\\\'\', \'}\'));\n'
        "            /* } /* nested } */ still comment */\n"
        "            // }\n"
        '            "ok"\n'
        "        }\n"
        "    }\n"
        "    #[cfg(test)]\n"
        "    mod nested_cfg {\n"
        "        #[test]\n"
        "        fn nested_check_ok() { assert_eq!(1, 1); }\n"
        "    }\n"
        "    #[test]\n"
        "    fn cfg_mod_passes() { assert_eq!(inner::helper(), \"ok\"); }\n"
        "}\n"
        "pub fn after_tests() -> u32 { 2 }\n"
        "#[cfg(test)]\n"
        "mod decl_only;\n"
        "pub fn after_decl() -> u32 { 3 }\n"
        "#[cfg(test)]\n"
        "fn standalone_helper() -> u32 { 4 }\n"
        "#[cfg(not(test))]\n"
        "mod prod_only {\n"
        "    pub fn prod_fn() -> u32 { 5 }\n"
        "}\n"
        "#[cfg(any(test, feature = \"extra\"))]\n"
        "mod any_cfg {\n"
        "    pub fn any_fn() -> u32 { 6 }\n"
        "}\n"
        "#[cfg(all(test, unix))]\n"
        "mod all_cfg {\n"
        "    pub fn all_fn() -> u32 { 7 }\n"
        "}\n"
        "#[cfg(test)]\n"
        "#[cfg(not(test))]\n"
        "mod mixed_cfg {\n"
        "    pub fn mixed_fn() -> u32 { 8 }\n"
        "}\n"
        "#[cfg(test)]\n"
        "#[cfg_attr(not(test), path = \"prod.rs\")]\n"
        "mod mixed_cfg_attr {\n"
        "    pub fn attr_fn() -> u32 { 9 }\n"
        "}\n"
        "#[cfg(test)]\n"
        "#[core::cfg_attr(not(test), path = \"prod.rs\")]\n"
        "mod qual_cfg_attr {\n"
        "    pub fn q_fn() -> u32 { 11 }\n"
        "}\n"
        "#[cfg(test)]\n"
        "#[allow(dead_code)]\n"
        "mod allowed_tests {\n"
        "    #[test]\n"
        "    fn allowed_check_ok() { assert!(true); }\n"
        "}\n"
        "pub fn tail_fn() -> u32 { 10 }\n"
        "pub fn inline_prefix() {} #[cfg(test)] mod inline_t { #[test] fn inline_check_ok() {} } pub fn inline_suffix() {}\n"
    )
    cfg_files["crates/v16-ir/src/stdlib_cfg.rs"] = (
        "// SPDX-License-Identifier: MIT\n"
        "pub fn std_prod() -> u32 { 1 }\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn std_check_ok() { assert_eq!(1, 1); }\n"
        "}\n"
    )
    _write_tree(cfg_ok, cfg_files)
    rc, cfg_rep = _run_guard_root(cfg_ok)
    # Count expected non-blank non-comment lines outside strictly #[cfg(test)] mod { ... }:
    # cfg_sloc.rs: before(1) + after(1) + #[cfg(test)](1) + decl_only(1) + after_decl(1)
    #   + #[cfg(test)](1) + standalone_helper(1) + prod_only(4) + any_cfg(4) + all_cfg(4)
    #   + mixed_cfg(5) + mixed_cfg_attr(5) + qual_cfg_attr(5) + tail_fn(1) + inline_line(1) = 36 code lines
    #   excluded in cfg_sloc.rs: tests(18 - 2 comment-only = 16) + allowed_tests(6) = 22 lines
    # stdlib_cfg.rs: std_prod(1), excluded=5
    exp_core = base_rep["sloc"]["total"]["code"] + 36
    exp_excl_core = 22
    exp_std = 1
    exp_excl_std = 5
    got_sloc = cfg_rep["sloc"]
    checks = {
        "total.code": (got_sloc["total"]["code"], exp_core),
        "excluded_test_code": (got_sloc["excluded_test_code"], exp_excl_core),
        "stdlib_sloc.code": (got_sloc["stdlib_sloc"]["code"], exp_std),
        "excluded_stdlib_test_code": (got_sloc["excluded_stdlib_test_code"], exp_excl_std),
    }
    mismatches = {k: {"expected": e, "actual": a} for k, (a, e) in checks.items() if a != e}
    if rc != 0 or mismatches:
        raise AssertionError(
            f"cfg(test) mod SLOC accounting wrong: rc={rc} mismatches={mismatches} "
            f"sloc={got_sloc} errs={cfg_rep.get('errors')}"
        )
    # Also ensure --sloc CLI reports cfg_test_ex and exits 0.
    exp_line = f"cfg_test_ex : {exp_excl_core:6d} core / {exp_excl_std:6d} stdlib"
    sloc_cli = subprocess.run(
        [sys.executable, str(GUARD_SCRIPT), "--root", str(cfg_ok), "--sloc"],
        capture_output=True, text=True, check=False,
    )
    if sloc_cli.returncode != 0 or exp_line not in sloc_cli.stdout:
        raise AssertionError(
            f"--sloc output wrong: rc={sloc_cli.returncode} expected_line={exp_line!r} "
            f"out={sloc_cli.stdout!r} err={sloc_cli.stderr!r}"
        )
    print("PASS [cfg-test-mod-sloc] -> excluded 22 core / 5 stdlib; prod/mixed/decl/inline counted")
    passed += 1

    # Positive: '"' char literals bracketing a blanked cfg(test) mod must never pair
    # across the removed block and hide a subsequent `"/*"` string or live function.
    quote_ok = tmp / "static_quote_across_cfg_mod"
    quote_files = dict(CLEAN_FILES)
    quote_files["crates/v16-py/src/quote_span.rs"] = (
        "// SPDX-License-Identifier: MIT\n"
        "pub const QUOTE: char = '\"';\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn quote_matches() { assert_eq!(super::QUOTE, '\"'); }\n"
        "}\n"
        'pub const OPEN: &str = "/*";\n'
        "pub fn live() -> u32 { let _ = ([1]); 42 }\n"
    )
    _write_tree(quote_ok, quote_files)
    rc_q, rep_q = _run_guard_root(quote_ok)
    exp_q_core = base_rep["sloc"]["total"]["code"] + 3
    if rc_q != 0 or rep_q["sloc"]["total"]["code"] != exp_q_core or rep_q["sloc"]["excluded_test_code"] != 5:
        raise AssertionError(
            f"quote-span SLOC wrong: rc={rc_q} exp_core={exp_q_core} exp_excl=5 "
            f"sloc={rep_q['sloc']} errs={rep_q.get('errors')}"
        )
    print("PASS [cfg-test-quote-span] -> '\"' across cfg(test) mod does not hide \"/*\" or live()")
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
        (
            "core-sloc-float-cap",
            "anti-magic[core-sloc]",
            {"bench/ratchet.json": json.dumps(dict(CLEAN_RATCHET, max_core_sloc=1000.5), indent=2) + "\n"},
        ),
        (
            "sloc-unbalanced-cfg-test-open",
            "anti-magic[sloc-parse]",
            {
                "crates/v16-py/src/bad_open.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    fn missing_close() {\n"
                    "        let x = 1;\n"
                    "}\n"
                )
            },
        ),
        (
            "sloc-unbalanced-extra-close",
            "anti-magic[sloc-parse]",
            {
                "crates/v16-py/src/bad_close.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "mod tests {}\n"
                    "}\n"
                )
            },
        ),
        (
            "sloc-unclosed-string",
            "unclosed string literal",
            {
                "crates/v16-py/src/bad_str.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "mod tests {}\n"
                    'let _ = "unclosed;\n'
                )
            },
        ),
        (
            "sloc-unclosed-raw-string",
            "unclosed raw string",
            {
                "crates/v16-py/src/bad_raw.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "mod tests {}\n"
                    'let _ = r#"unclosed;\n'
                )
            },
        ),
        (
            "sloc-unclosed-block-comment",
            "unclosed block comment",
            {
                "crates/v16-py/src/bad_cmt.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "mod tests {}\n"
                    "/* unclosed\n"
                )
            },
        ),
        (
            "sloc-crossed-paren-bracket",
            "mismatched delimiter",
            {
                "crates/v16-py/src/bad_cross_pk.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "mod tests { fn f() { let _ = ([)]; } }\n"
                )
            },
        ),
        (
            "sloc-crossed-brace-paren",
            "mismatched delimiter",
            {
                "crates/v16-py/src/bad_cross_bp.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "mod tests { fn f() { let _ = {(}); } }\n"
                )
            },
        ),
        (
            "sloc-unclosed-paren-after-mod",
            "unclosed delimiter",
            {
                "crates/v16-py/src/bad_paren.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "mod tests {}\n"
                    "fn f(\n"
                )
            },
        ),
        (
            "sloc-sneaky-raw-allow-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_raw_allow.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[r#allow]\n"
                    "#[cfg(test)]\n"
                    "mod prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                )
            },
        ),
        (
            "sloc-sneaky-cfg-not-test-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_not.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(not(test))]\n"
                    "mod prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                )
            },
        ),
        (
            "sloc-sneaky-cfg-any-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_any.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    '#[cfg(any(test, feature = "prod"))]\n'
                    "mod prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                )
            },
        ),
        (
            "sloc-sneaky-cfg-test-fn",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_fn.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "fn huge() {\n"
                    + "    let _ = 1;\n" * 1010
                    + "}\n"
                )
            },
        ),
        (
            "sloc-sneaky-mixed-cfg-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_mixed.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[cfg(test)]\n"
                    "#[cfg(not(test))]\n"
                    "mod prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                )
            },
        ),
        (
            "sloc-sneaky-macro-paren-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_mac_p.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "unwrap_mod!(\n"
                    "#[cfg(test)]\n"
                    "mod smuggled_prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                    ");\n"
                )
            },
        ),
        (
            "sloc-sneaky-macro-brace-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_mac_b.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "unwrap_mod! {\n"
                    "#[cfg(test)]\n"
                    "mod smuggled_prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                    "}\n"
                )
            },
        ),
        (
            "sloc-sneaky-macro-bracket-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_mac_k.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "unwrap_mod![\n"
                    "#[cfg(test)]\n"
                    "mod smuggled_prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                    "];\n"
                )
            },
        ),
        (
            "sloc-sneaky-proc-attr-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_attr.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[custom_attr]\n"
                    "#[cfg(test)]\n"
                    "mod prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                )
            },
        ),
        (
            "sloc-sneaky-qual-allow-mod",
            "anti-magic[core-sloc]",
            {
                "crates/v16-py/src/sneaky_qual.rs": (
                    "// SPDX-License-Identifier: MIT\n"
                    "#[evil::allow]\n"
                    "#[cfg(test)]\n"
                    "mod prod {\n"
                    + "    pub fn x() -> u32 { 1 }\n" * 1010
                    + "}\n"
                )
            },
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
        if name == "sloc-unbalanced-cfg-test-open":
            bad_sloc = subprocess.run(
                [sys.executable, str(GUARD_SCRIPT), "--root", str(d), "--sloc"],
                capture_output=True, text=True, check=False,
            )
            if bad_sloc.returncode == 0 or "anti-magic[sloc-parse]" not in bad_sloc.stderr:
                raise AssertionError(
                    f"MISS [sloc-cli-fail-closed] fixture={name}: "
                    f"expected rc!=0 and 'anti-magic[sloc-parse]' in stderr; "
                    f"actual rc={bad_sloc.returncode} out={bad_sloc.stdout!r} err={bad_sloc.stderr!r}"
                )
            print("PASS [sloc-cli-fail-closed] -> --sloc exits non-zero on unbalanced braces")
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
        _write_tree(repo, {"tools/repo_guard.py": f"print({payload!r})\nraise SystemExit({rc})\n"})
        _git(repo, "commit", "-qam", "test: simulate BASE response")
        stub = _git(repo, "rev-parse", "HEAD")
        check_adapters(tmp, repo, stub, stub, approved=True, veto=reason)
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
    from land_queue import _scratch_root

    os.environ["TMPDIR"] = str(_scratch_root())
    with tempfile.TemporaryDirectory(prefix="v16_gate_mut_", dir=os.environ["TMPDIR"]) as tmp_str:
        tmp = Path(tmp_str)
        total = _check_static_mutations(tmp)
        total += _check_diff_mutations(tmp)
        total += _check_approval_diagnostics()
        total += _check_approvals(tmp)
        total += _check_rust_governance_tests()
    print(f"gate_mutation_check: ALL {total} positive & negative governance checks PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
