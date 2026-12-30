# SPDX-License-Identifier: MIT
"""Offline zero-JS repository governance, boundary, doc, SLOC, and test-integrity gate.

Interface contract:
  - Pure Python stdlib (`tomllib`, `ast`, `re`, `pathlib`, `subprocess`). Zero npm/bun/network.
  - Reads `policy.toml` as the single authority for boundaries, SPDX headers, symlinks,
    Core Engine SLOC globs, and trusted paths.
  - Modes:
      * default: run boundaries, SPDX, symlinks, version parity, markdown checks, and test scan.
      * `--sloc`: emit Core Engine SLOC summary by subsystem and total.
      * `--check-test-diff --base <ref> [--head <ref>] [--git-dir <bare>]`: enforce protected
        test/harness integrity and engine-vs-trusted separation across a git diff.
  - Exit status: 0 when all enabled checks pass, 1 on any violation.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

PROTECTED_EXACT_FILES = frozenset({
    "bench/ratchet.json",
    "cpp/tests/mach_oracle.hpp",
    "cpp/tests/cwheel_probe.c",
    "cpp/tests/leanker_ffi_mock.cpp",
    "tools/repo_guard.py",
    "tests/test_anticheat.py",
})
REPO_PREFIXES = (
    "cpp/",
    "python/",
    "bench/",
    "tests/",
    "tools/",
    "docs/",
    "conformance/",
    ".github/",
)
CITED_EXTS = (".cpp", ".hpp", ".c", ".h", ".def", ".py", ".toml", ".yml", ".yaml", ".md", ".json")
SKIP_DIRS = frozenset({".git", "build", "target", ".venv", "node_modules", "__pycache__"})
ENGINE_PREFIXES = ("cpp/", "python/")
ENGINE_EXACT = frozenset({"CMakeLists.txt", "pyproject.toml", "uv.lock"})

_C_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.MULTILINE)
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_CPP_TEST_RE = re.compile(r"(?:^|\n)[ \t]*(?:static[ \t]+|inline[ \t]+)*(?:void|bool)[ \t]+(test_[A-Za-z0-9_]*)[ \t]*\([^;{}]*\)[ \t]*\{")
_CPP_ASSERT_RE = re.compile(
    r"\b(?:assert|check|V16_CHECK|CHECK|REQUIRE|abort)\s*\("
    r"|\bEXPECT_[A-Z0-9_]+\s*\("
    r"|\bASSERT_[A-Z0-9_]+\s*\("
    r"|\bstd::exit\s*\("
    r"|\breturn\s+(?:false|1)\b"
)
_SKIP_DECORATOR_RE = re.compile(
    r"^(?:"
    r"(?:unittest\.)?(?:skip|skipIf|skipUnless|expectedFailure)"
    r"|(?:pytest\.)?mark\.(?:skip\w*|xfail)"
    r")$"
)
_INTENTIONALLY_UNCOMPILABLE_RE = re.compile(r"#\s*INTENTIONALLY_UNCOMPILABLE:\s*\S+")
_ENV_VAR_NAME_RE = re.compile(r"^V16_[A-Z0-9_]+$")
_REGISTRY_ID_RE = re.compile(r'["\']([a-z0-9_]+/[a-z0-9_]+/[a-z0-9_@]+)["\']')


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    norm = pattern.replace("\\", "/")
    out = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        if norm.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif norm.startswith("**", i):
            out.append(".*")
            i += 2
        elif norm[i] == "*":
            out.append("[^/]*")
            i += 1
        elif norm[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(norm[i]))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def _match_any(rel_path: str, patterns: list[str] | tuple[str, ...]) -> bool:
    return any(_glob_to_regex(p).match(rel_path) for p in patterns)


def _list_repo_files(root: Path) -> list[str]:
    try:
        raw = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            stderr=subprocess.DEVNULL,
        )
        items = [p.decode("utf-8", "surrogateescape") for p in raw.split(b"\x00") if p]
        return sorted({p for p in items if (root / p).exists() or (root / p).is_symlink()})
    except (OSError, subprocess.CalledProcessError):
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            base = Path(dirpath)
            for name in filenames:
                found.append((base / name).relative_to(root).as_posix())
        return sorted(found)


def _strip_c_comments(text: str) -> str:
    return _C_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def check_boundaries(root: Path, files: list[str], policy: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for rule in policy.get("boundaries", ()):
        name = rule["name"]
        include_globs = rule.get("files", ())
        exclude_globs = rule.get("exclude", ())
        forbid_includes = [re.compile(p) for p in rule.get("forbid_includes", ())]
        forbid_patterns = [re.compile(p, re.MULTILINE) for p in rule.get("forbid_patterns", ())]
        for rel in files:
            if not _match_any(rel, include_globs) or _match_any(rel, exclude_globs):
                continue
            path = root / rel
            if path.is_symlink() or not path.is_file():
                continue
            text = _read_text(path)
            if forbid_includes:
                clean = _strip_c_comments(text)
                for m in _INCLUDE_RE.finditer(clean):
                    inc = m.group(1)
                    for cre in forbid_includes:
                        if cre.search(inc):
                            line = clean.count("\n", 0, m.start()) + 1
                            errors.append(f"boundary[{name}] {rel}:{line}: forbidden include {inc!r}")
            for cre in forbid_patterns:
                hit = cre.search(text)
                if hit:
                    line = text.count("\n", 0, hit.start()) + 1
                    errors.append(f"boundary[{name}] {rel}:{line}: forbidden pattern /{cre.pattern}/")
    return errors


def check_licenses(root: Path, files: list[str], policy: dict[str, Any]) -> list[str]:
    lic = policy.get("license")
    if not lic:
        return []
    spdx = lic["spdx"]
    needle = f"SPDX-License-Identifier: {spdx}"
    includes = lic.get("include", ())
    excludes = lic.get("exclude", ())
    errors: list[str] = []
    for rel in files:
        if not _match_any(rel, includes) or _match_any(rel, excludes):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        head = "\n".join(_read_text(path).splitlines()[:5])
        if needle not in head:
            errors.append(f"license {rel}: missing {needle!r} in first 5 lines")
    return errors


def check_symlinks(root: Path, policy: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for rel, expected_target in policy.get("symlinks", {}).items():
        path = root / rel
        if not path.is_symlink():
            errors.append(f"symlink {rel}: expected symlink -> {expected_target}")
            continue
        actual = os.readlink(path)
        if actual != expected_target:
            errors.append(f"symlink {rel}: target {actual!r} != expected {expected_target!r}")
        if not path.resolve().exists():
            errors.append(f"symlink {rel}: dangling target {actual!r}")
    return errors


def check_version_parity(root: Path) -> list[str]:
    versions: dict[str, str] = {}
    errors: list[str] = []
    pyproj = root / "pyproject.toml"
    if pyproj.is_file():
        data = tomllib.loads(_read_text(pyproj))
        ver = data.get("project", {}).get("version")
        if isinstance(ver, str):
            versions["pyproject.toml"] = ver
        else:
            errors.append("version pyproject.toml: missing [project].version")
    else:
        errors.append("version pyproject.toml: file missing")

    cmake = root / "CMakeLists.txt"
    if cmake.is_file():
        m = re.search(r"project\s*\(\s*v16\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", _read_text(cmake))
        if m:
            versions["CMakeLists.txt"] = m.group(1)
        else:
            errors.append("version CMakeLists.txt: missing project(v16 VERSION x.y.z)")
    else:
        errors.append("version CMakeLists.txt: file missing")

    init_py = root / "python/v16/__init__.py"
    if init_py.is_file():
        m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', _read_text(init_py), re.MULTILINE)
        if m:
            versions["python/v16/__init__.py"] = m.group(1)
        else:
            errors.append("version python/v16/__init__.py: missing __version__")
    else:
        errors.append("version python/v16/__init__.py: file missing")

    if len(set(versions.values())) > 1:
        errors.append(f"version parity mismatch: {versions}")
    return errors


def _slugify_heading(text: str) -> str:
    clean = re.sub(r"`([^`]*)`", r"\1", text)
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
    clean = clean.strip().lower()
    clean = re.sub(r"[^\w\s-]", "", clean)
    return re.sub(r"\s+", "-", clean)


def _extract_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    fence_char = ""
    for line in text.splitlines():
        fm = _FENCE_RE.match(line)
        if fm:
            ch = fm.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = ch
            elif ch == fence_char:
                in_fence = False
            continue
        if in_fence:
            continue
        hm = _HEADING_RE.match(line)
        if hm:
            base = _slugify_heading(hm.group(2))
            if not base:
                continue
            seen = counts.get(base, 0)
            counts[base] = seen + 1
            anchors.add(base if seen == 0 else f"{base}-{seen}")
    return anchors


def check_markdown(root: Path, files: list[str]) -> list[str]:
    errors: list[str] = []
    anchor_cache: dict[Path, set[str]] = {}

    def anchors_for(path: Path) -> set[str]:
        if path not in anchor_cache:
            anchor_cache[path] = _extract_anchors(_read_text(path))
        return anchor_cache[path]

    md_files = [rel for rel in files if rel.endswith(".md") and not (root / rel).is_symlink()]
    for rel in md_files:
        path = root / rel
        if not path.is_file():
            continue
        lines = _read_text(path).splitlines()
        in_fence = False
        fence_char = ""
        non_fenced: list[tuple[int, str]] = []
        for idx, line in enumerate(lines, start=1):
            fm = _FENCE_RE.match(line)
            if fm:
                ch = fm.group(1)[0]
                if not in_fence:
                    in_fence = True
                    fence_char = ch
                elif ch == fence_char:
                    in_fence = False
                continue
            if not in_fence:
                non_fenced.append((idx, line))

        # Stray blank line splitting markdown table rows
        for i in range(1, len(non_fenced) - 1):
            _, prev_l = non_fenced[i - 1]
            ln, cur_l = non_fenced[i]
            _, next_l = non_fenced[i + 1]
            if (
                cur_l.strip() == ""
                and prev_l.lstrip().startswith("|")
                and next_l.lstrip().startswith("|")
            ):
                errors.append(f"markdown {rel}:{ln}: stray blank line inside table")

        for ln, line in non_fenced:
            stripped_code = _INLINE_CODE_RE.sub("", line)
            for m in _LINK_RE.finditer(stripped_code):
                raw_target = m.group(1).strip().split()[0].strip("<>")
                if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "file://")):
                    continue
                rel_part, _, frag = raw_target.partition("#")
                target_path = (path.parent / rel_part).resolve() if rel_part else path.resolve()
                if rel_part and not target_path.exists():
                    errors.append(f"markdown {rel}:{ln}: broken relative link {raw_target!r}")
                    continue
                if frag and target_path.is_file() and target_path.suffix == ".md":
                    if frag not in anchors_for(target_path):
                        errors.append(f"markdown {rel}:{ln}: broken anchor #{frag} in {rel_part or rel}")

            for cm in _INLINE_CODE_RE.finditer(line):
                span = cm.group(1).strip()
                if not span.startswith(REPO_PREFIXES):
                    continue
                if any(ch in span for ch in ("*", "?", "<", ">", "{", "}", " ", "\t")):
                    continue
                if "..." in span:
                    continue
                clean_span = span.split("#", 1)[0].split(":", 1)[0].rstrip(".,;)")
                if not clean_span.endswith(CITED_EXTS):
                    continue
                if not (root / clean_span).exists():
                    errors.append(f"markdown {rel}:{ln}: cited repo path does not exist: {clean_span}")
    return errors


def _is_skip_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    txt = ast.unparse(target)
    return bool(_SKIP_DECORATOR_RE.match(txt))


def _calls_skip_in_body(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            tail = callee.rsplit(".", 1)[-1]
            if tail == "skipTest" or callee in ("pytest.skip", "pytest.xfail"):
                return True
    return False


def _has_real_assertion(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, (ast.Assert, ast.Raise)):
            return True
        if isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            tail = callee.rsplit(".", 1)[-1]
            if (
                tail.startswith(("assert", "check_", "verify_"))
                or tail in ("fail", "raises")
                or callee.endswith(".raises")
            ):
                return True
    return False


def _body_is_gutted(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    stmts = list(fn.body)
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
        stmts = stmts[1:]
    if not stmts:
        return True
    return all(
        isinstance(s, ast.Pass)
        or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        for s in stmts
    )


def count_python_tests(source: str, filename: str = "<test>") -> dict[str, Any]:
    """Count assertion-bearing, skipped, and gutted `test_*` functions via Python AST."""
    tree = ast.parse(source, filename=filename)
    active: list[str] = []
    skipped: list[str] = []
    gutted: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.name.startswith("test_"):
            continue
        if any(_is_skip_decorator(d) for d in node.decorator_list) or _calls_skip_in_body(node):
            skipped.append(node.name)
            continue
        if _body_is_gutted(node) or not _has_real_assertion(node):
            gutted.append(node.name)
            continue
        active.append(node.name)
    return {"active": len(active), "skipped": len(skipped), "gutted": gutted}


def _extract_brace_body(text: str, open_brace_idx: int) -> str:
    depth = 0
    for idx in range(open_brace_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : idx]
    return ""


def count_cpp_tests(source: str) -> dict[str, Any]:
    """Count non-trivial `void`/`bool` `test_*` functions in C/C++ test files."""
    clean = _strip_c_comments(source)
    active = 0
    gutted: list[str] = []
    for m in _CPP_TEST_RE.finditer(clean):
        name = m.group(1)
        body = _extract_brace_body(clean, m.end() - 1).strip()
        if not body or not _CPP_ASSERT_RE.search(body):
            gutted.append(name)
            continue
        active += 1
    return {"active": active, "skipped": 0, "gutted": gutted}


def _is_protected_test_path(path: str) -> bool:
    return (
        (path.startswith("tests/test_") and path.endswith(".py"))
        or (path.startswith("cpp/tests/test_") and path.endswith((".cpp", ".c")))
    )


def _git_show(git_dir: Path, rev: str, rel: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(git_dir), "show", f"{rev}:{rel}"]
    ).decode("utf-8", "replace")


def check_test_diff(
    git_dir: Path,
    base: str,
    head: str,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Audit diff between `base` and `head` for test deletion/shrinking and boundary mixing."""
    raw = subprocess.check_output(
        ["git", "-C", str(git_dir), "diff", "--name-status", "-z", "-M", f"{base}...{head}"]
    )
    tokens = [t for t in raw.split(b"\x00") if t]
    paths: list[str] = []
    deleted_tests: list[str] = []
    modified_tests: list[tuple[str, str]] = []
    added_tests: list[str] = []
    protected_exact_touched: list[str] = []
    idx = 0
    while idx < len(tokens):
        status = tokens[idx].decode("utf-8", "surrogateescape")
        idx += 1
        if status.startswith(("R", "C")):
            old_p = tokens[idx].decode("utf-8", "surrogateescape")
            new_p = tokens[idx + 1].decode("utf-8", "surrogateescape")
            idx += 2
            paths.extend((old_p, new_p))
            if old_p in PROTECTED_EXACT_FILES or new_p in PROTECTED_EXACT_FILES:
                protected_exact_touched.append(f"{old_p} -> {new_p}")
            if status.startswith("R") and _is_protected_test_path(old_p) and not _is_protected_test_path(new_p):
                deleted_tests.append(old_p)
            elif _is_protected_test_path(new_p):
                modified_tests.append((old_p, new_p))
        else:
            cur_p = tokens[idx].decode("utf-8", "surrogateescape")
            idx += 1
            paths.append(cur_p)
            if cur_p in PROTECTED_EXACT_FILES:
                protected_exact_touched.append(cur_p)
            if status == "D" and _is_protected_test_path(cur_p):
                deleted_tests.append(cur_p)
            elif status == "M" and _is_protected_test_path(cur_p):
                modified_tests.append((cur_p, cur_p))
            elif status == "A" and _is_protected_test_path(cur_p):
                added_tests.append(cur_p)

    shrunk_tests: list[str] = []
    gutted_tests: list[str] = []
    for old_p, new_p in modified_tests:
        base_blob = _git_show(git_dir, base, old_p)
        head_blob = _git_show(git_dir, head, new_p)
        if new_p.endswith(".py"):
            b = count_python_tests(base_blob, old_p)
            h = count_python_tests(head_blob, new_p)
            if h["active"] < b["active"] or h["skipped"] > b["skipped"]:
                shrunk_tests.append(
                    f"{new_p} (active {b['active']}->{h['active']}, skipped {b['skipped']}->{h['skipped']})"
                )
        else:
            b = count_cpp_tests(base_blob)
            h = count_cpp_tests(head_blob)
            if h["active"] < b["active"]:
                shrunk_tests.append(f"{new_p} (active {b['active']}->{h['active']})")
        if h["gutted"]:
            gutted_tests.append(f"{new_p}: {h['gutted']}")

    for new_p in added_tests:
        head_blob = _git_show(git_dir, head, new_p)
        h = count_python_tests(head_blob, new_p) if new_p.endswith(".py") else count_cpp_tests(head_blob)
        if h["gutted"]:
            gutted_tests.append(f"{new_p}: {h['gutted']}")

    trusted_globs = list(policy.get("trusted_files", ()))
    engine_paths = sorted({
        p for p in paths
        if (p.startswith(ENGINE_PREFIXES) and not p.startswith("cpp/tests/")) or p in ENGINE_EXACT
    })
    trusted_paths = sorted({p for p in paths if _match_any(p, trusted_globs)})
    violated = bool(deleted_tests or shrunk_tests or gutted_tests or protected_exact_touched)
    return {
        "ok": not violated,
        "mixed": bool(engine_paths and trusted_paths),
        "paths": sorted(set(paths)),
        "engine_paths": engine_paths,
        "trusted_paths": trusted_paths,
        "deleted_tests": sorted(set(deleted_tests)),
        "shrunk_tests": shrunk_tests,
        "gutted_tests": gutted_tests,
        "protected_exact_touched": sorted(set(protected_exact_touched)),
    }


def compute_sloc(root: Path, files: list[str], policy: dict[str, Any]) -> dict[str, Any]:
    code_cfg = policy.get("code", {})
    core_globs = code_cfg.get("core", ())
    exclude_globs = code_cfg.get("exclude", ())
    subsystems = code_cfg.get("subsystems", {})
    by_sub: dict[str, dict[str, int]] = {k: {"files": 0, "code": 0, "total": 0} for k in subsystems}
    total_files = total_code = total_lines = 0
    for rel in files:
        if not _match_any(rel, core_globs) or _match_any(rel, exclude_globs):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        text = _read_text(path)
        phys = len(text.splitlines())
        code_n = sum(1 for ln in _strip_c_comments(text).splitlines() if ln.strip())
        total_files += 1
        total_code += code_n
        total_lines += phys
        for sub, globs in subsystems.items():
            if _match_any(rel, globs):
                by_sub[sub]["files"] += 1
                by_sub[sub]["code"] += code_n
                by_sub[sub]["total"] += phys
    return {
        "total": {"files": total_files, "code": total_code, "total": total_lines},
        "subsystems": by_sub,
    }


def _scan_workspace_tests(root: Path, files: list[str]) -> list[str]:
    errors: list[str] = []
    for rel in files:
        if not _is_protected_test_path(rel):
            continue
        path = root / rel
        if not path.is_file():
            continue
        text = _read_text(path)
        if rel.endswith(".py"):
            try:
                stats = count_python_tests(text, rel)
            except SyntaxError as exc:
                errors.append(f"test-integrity {rel}: syntax error {exc}")
                continue
        else:
            stats = count_cpp_tests(text)
        if stats["gutted"]:
            errors.append(f"test-integrity {rel}: gutted/assertionless test(s) {stats['gutted']}")
    return errors


def check_bench_identifiers(root: Path, files: list[str], policy: dict[str, Any]) -> list[str]:
    anti = policy.get("code", {}).get("anti_specialization", {})
    if not anti.get("forbid_bench_identifiers", False):
        return []
    registry_path = root / "bench/python/suites/_registry.py"
    if not registry_path.is_file():
        return []
    workloads: set[str] = set()
    for m in _REGISTRY_ID_RE.finditer(_read_text(registry_path)):
        wid = m.group(1).split("/", 2)[1]
        if "_" in wid and len(wid) >= 10:
            workloads.add(wid)
    if not workloads:
        return []
    core_globs = policy.get("code", {}).get("core", ())
    exclude_globs = policy.get("code", {}).get("exclude", ())
    ident_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(workloads)) + r")\b")
    errors: list[str] = []
    for rel in files:
        if not _match_any(rel, core_globs) or _match_any(rel, exclude_globs):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        clean = _strip_c_comments(_read_text(path))
        for hit in ident_re.finditer(clean):
            line = clean.count("\n", 0, hit.start()) + 1
            errors.append(
                f"anti-specialization {rel}:{line}: benchmark identifier {hit.group(0)!r} in core code"
            )
    return errors


def _load_ratchet(root: Path) -> dict[str, Any]:
    ratchet_path = root / "bench/ratchet.json"
    if not ratchet_path.is_file():
        return {}
    return json.loads(_read_text(ratchet_path))


def _expr_checks_compiled(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Name) and "compiled" in expr.id:
        return True
    for sub in ast.walk(expr):
        if (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.slice, ast.Constant)
            and sub.slice.value == "compiled"
        ):
            return True
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "get"
            and sub.args
            and isinstance(sub.args[0], ast.Constant)
            and sub.args[0].value == "compiled"
        ):
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == "compiled":
            return True
    return False


def check_bare_assert_false_compiled(
    root: Path,
    files: list[str],
    ratchet: dict[str, Any],
) -> tuple[list[str], int]:
    hits: list[str] = []
    for rel in files:
        if not (rel.startswith("tests/") and rel.endswith(".py")):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        text = _read_text(path)
        lines = text.splitlines()
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            is_false_assert = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "assertFalse"
                and node.args
                and _expr_checks_compiled(node.args[0])
            ) or (
                isinstance(node, ast.Assert)
                and isinstance(node.test, ast.UnaryOp)
                and isinstance(node.test.op, ast.Not)
                and _expr_checks_compiled(node.test.operand)
            )
            if not is_false_assert:
                continue
            window = "\n".join(lines[max(0, node.lineno - 2) : node.lineno])
            if not _INTENTIONALLY_UNCOMPILABLE_RE.search(window):
                hits.append(f"{rel}:{node.lineno}")
    errors: list[str] = []
    if "max_bare_assert_false_compiled" in ratchet:
        cap = int(ratchet["max_bare_assert_false_compiled"])
        if len(hits) > cap:
            sample = ", ".join(hits[:8])
            errors.append(
                f"anti-toy[assertFalse-compiled]: {len(hits)} unannotated site(s) > "
                f"max_bare_assert_false_compiled {cap} (e.g. {sample}; annotate with "
                f"'# INTENTIONALLY_UNCOMPILABLE: <reason>')"
            )
    return errors, len(hits)


def check_except_import_error_pass(
    root: Path,
    files: list[str],
    ratchet: dict[str, Any],
) -> tuple[list[str], int]:
    hits: list[str] = []
    for rel in files:
        if not (rel.startswith("tests/") and rel.endswith(".py")):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        text = _read_text(path)
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler) or node.type is None:
                continue
            names: set[str] = set()
            if isinstance(node.type, ast.Name):
                names.add(node.type.id)
            elif isinstance(node.type, ast.Tuple):
                for elt in node.type.elts:
                    if isinstance(elt, ast.Name):
                        names.add(elt.id)
            if not (names & {"ImportError", "ModuleNotFoundError"}):
                continue
            if node.body and all(
                isinstance(stmt, (ast.Pass, ast.Continue))
                or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
                for stmt in node.body
            ):
                hits.append(f"{rel}:{node.lineno}")
    errors: list[str] = []
    if "max_except_import_error_pass" in ratchet:
        cap = int(ratchet["max_except_import_error_pass"])
        if len(hits) > cap:
            sample = ", ".join(hits[:8])
            errors.append(
                f"anti-toy[except-ImportError-pass]: {len(hits)} silent site(s) > "
                f"max_except_import_error_pass {cap} (e.g. {sample})"
            )
    return errors, len(hits)


def _extract_python_env_vars(root: Path, files: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Return (direct_env_vars, python_option_env_vars) mapping var name -> first file:line."""
    direct: dict[str, str] = {}
    py_opts: dict[str, str] = {}
    for rel in files:
        if not (rel.startswith("python/v16/") and rel.endswith(".py")):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        text = _read_text(path)
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            # Dict literals setting env vars (e.g. {"V16_MAX_COMPILES": "0"})
            if isinstance(node, ast.Dict):
                for k in node.keys:
                    if (
                        isinstance(k, ast.Constant)
                        and isinstance(k.value, str)
                        and _ENV_VAR_NAME_RE.match(k.value)
                    ):
                        direct.setdefault(k.value, f"{rel}:{k.lineno}")
            # environ.get("V16_...") / os.getenv("V16_...")
            if isinstance(node, ast.Call) and node.args:
                arg0 = node.args[0]
                if not (
                    isinstance(arg0, ast.Constant)
                    and isinstance(arg0.value, str)
                    and _ENV_VAR_NAME_RE.match(arg0.value)
                ):
                    continue
                callee = ast.unparse(node.func)
                if callee.endswith(("environ.get", "os.getenv")):
                    if rel == "python/v16/_options.py":
                        py_opts.setdefault(arg0.value, f"{rel}:{node.lineno}")
                    else:
                        direct.setdefault(arg0.value, f"{rel}:{node.lineno}")
            # environ["V16_..."]
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                val = node.slice.value
                if (
                    isinstance(val, str)
                    and _ENV_VAR_NAME_RE.match(val)
                    and ast.unparse(node.value).endswith("environ")
                ):
                    if rel == "python/v16/_options.py":
                        py_opts.setdefault(val, f"{rel}:{node.lineno}")
                    else:
                        direct.setdefault(val, f"{rel}:{node.lineno}")
    return direct, py_opts


def check_dead_env_vars(
    root: Path,
    files: list[str],
    ratchet: dict[str, Any],
) -> tuple[list[str], list[str]]:
    direct, py_opts = _extract_python_env_vars(root, files)
    reader_parts: list[str] = []
    for rel in files:
        if not rel.startswith(("cpp/src/", "crates/")):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        reader_parts.append(_read_text(path))
    reader_corpus = "\n".join(reader_parts)
    grandfathered = set(ratchet.get("grandfathered_dead_env_vars", ()))
    errors: list[str] = []
    warnings: list[str] = []
    for var, loc in sorted(direct.items()):
        if re.search(rf'"{re.escape(var)}"', reader_corpus):
            continue
        if var in grandfathered:
            warnings.append(f"tracked-debt[dead-env-var] {loc}: {var} has 0 readers in cpp/src/ or crates/")
        else:
            errors.append(
                f"anti-magic[dead-env-var] {loc}: {var} has 0 readers in cpp/src/ or crates/"
            )
    for var, loc in sorted(py_opts.items()):
        if re.search(rf'"{re.escape(var)}"', reader_corpus):
            continue
        kw_name = var[4:].lower()
        if re.search(rf'"{re.escape(kw_name)}"', reader_corpus):
            continue
        if var in grandfathered:
            warnings.append(f"tracked-debt[dead-env-var] {loc}: {var} has 0 readers in cpp/src/ or crates/")
        else:
            errors.append(
                f"anti-magic[dead-env-var] {loc}: {var} (option {kw_name!r}) has 0 readers in cpp/src/ or crates/"
            )
    return errors, warnings


def check_core_sloc_ceiling(sloc: dict[str, Any], ratchet: dict[str, Any]) -> list[str]:
    if "max_core_sloc" not in ratchet:
        return []
    cap = int(ratchet["max_core_sloc"])
    actual = int(sloc["total"]["code"])
    if actual > cap:
        return [
            f"anti-magic[core-sloc]: core_sloc {actual} > max_core_sloc {cap} "
            f"(remove dead code or reuse a crate before raising bench/ratchet.json)"
        ]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline zero-JS repository governance gate")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--git-dir", type=Path)
    parser.add_argument("--sloc", action="store_true")
    parser.add_argument("--check-test-diff", action="store_true")
    parser.add_argument("--base")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    policy_path = root / "policy.toml"
    if not policy_path.is_file():
        sys.stderr.write(f"ERROR: missing policy.toml at {policy_path}\n")
        return 1
    policy = tomllib.loads(_read_text(policy_path))

    if args.check_test_diff:
        if not args.base:
            parser.error("--check-test-diff requires --base <ref>")
        git_dir = (args.git_dir or root).resolve()
        diff_res = check_test_diff(git_dir, args.base, args.head, policy)
        if args.json:
            print(json.dumps(diff_res, indent=2))
        else:
            print(f"test-diff ok={diff_res['ok']} mixed={diff_res['mixed']} paths={len(diff_res['paths'])}")
            for key in ("deleted_tests", "shrunk_tests", "gutted_tests", "protected_exact_touched"):
                for item in diff_res[key]:
                    print(f"  [{key}] {item}")
        return 0 if diff_res["ok"] else 1

    files = _list_repo_files(root)
    sloc = compute_sloc(root, files, policy)
    if args.sloc:
        if args.json:
            print(json.dumps(sloc, indent=2))
        else:
            t = sloc["total"]
            print(f"Core Engine SLOC: {t['code']} code / {t['total']} total ({t['files']} files)")
            for sub, s in sloc["subsystems"].items():
                print(f"  {sub:12s}: {s['code']:6d} code / {s['total']:6d} total ({s['files']} files)")
        return 0

    ratchet = _load_ratchet(root)
    errors: list[str] = []
    warnings: list[str] = []
    errors.extend(check_boundaries(root, files, policy))
    errors.extend(check_bench_identifiers(root, files, policy))
    errors.extend(check_licenses(root, files, policy))
    errors.extend(check_symlinks(root, policy))
    errors.extend(check_version_parity(root))
    errors.extend(check_markdown(root, files))
    errors.extend(_scan_workspace_tests(root, files))
    af_errs, af_count = check_bare_assert_false_compiled(root, files, ratchet)
    ie_errs, ie_count = check_except_import_error_pass(root, files, ratchet)
    env_errs, env_warns = check_dead_env_vars(root, files, ratchet)
    errors.extend(af_errs)
    errors.extend(ie_errs)
    errors.extend(env_errs)
    errors.extend(check_core_sloc_ceiling(sloc, ratchet))
    warnings.extend(env_warns)

    report = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "error_count": len(errors),
        "bare_assert_false_compiled": af_count,
        "except_import_error_pass": ie_count,
        "sloc": sloc,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for warn in warnings:
            print(f"WARN: {warn}")
        for err in errors:
            print(f"ERROR: {err}")
        t = sloc["total"]
        print(
            f"repo_guard: ok={report['ok']} errors={len(errors)} warnings={len(warnings)} "
            f"core_sloc={t['code']} ({t['files']} files) "
            f"bare_af={af_count} import_pass={ie_count}"
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
