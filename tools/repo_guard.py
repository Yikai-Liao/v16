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
    "tools/repo_guard.py",
    "tests/test_anticheat.py",
})
REPO_PREFIXES = (
    "crates/",
    "python/",
    "bench/",
    "tests/",
    "tools/",
    "docs/",
    "conformance/",
    ".github/",
)
CITED_EXTS = (".rs", ".c", ".h", ".py", ".toml", ".yml", ".yaml", ".md", ".json")
SKIP_DIRS = frozenset({".git", "build", "target", ".venv", "node_modules", "__pycache__"})
ENGINE_PREFIXES = ("python/", "crates/")
ENGINE_EXACT = frozenset({"pyproject.toml", "uv.lock", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"})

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

_PURE_RUST_CRATES = ("v16-macros", "v16-ir", "v16-simd", "v16-codegen")
_UNSAFE_BUDGET_KEYS = (
    ("v16-codepool", "max_unsafe_codepool"),
    ("v16-py", "max_unsafe_py"),
)
_DEFAULT_RUST_SLOC_GLOBS = (
    "crates/*/src/**/*.rs",
    "crates/*/c_island/**/*.c",
    "crates/*/c_island/**/*.h",
)
_ALLOWED_PYCORE_RE = re.compile(r"^crates/v16-py/c_island/(?:cpython_core_island|py3\d+)\.c$")
_ALLOWED_PYCORE_DESC = "crates/v16-py/c_island/{cpython_core_island,py3<digits>}.c"
_ISLAND_DIR_REL = "crates/v16-py/c_island/"
_ISLAND_RS_REL = "crates/v16-py/src/island.rs"
_CORE_VERSION_AGNOSTIC_CRATES = ("v16-macros", "v16-ir", "v16-codegen", "v16-codepool")
_FORBID_UNSAFE_RE = re.compile(r"#\s*!\s*\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]")
_UNSAFE_ITEM_RE = re.compile(r"\bunsafe\s+(?:\{|fn\b|impl\b|trait\b|extern\b)")
_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_NO_MANGLE_RE = re.compile(r"#\s*\[\s*(?:no_mangle|unsafe\s*\(\s*no_mangle\s*\))\s*\]")
_EXTERN_C_FN_RE = re.compile(r'\bextern\s+"C(?:-unwind)?"\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)')
_FFI_GUARD_CALL_RE = re.compile(r"\bffi_guard!\s*[\(\{\[]")
_FFI_NO_PANIC_MARKER = "// FFI_NO_PANIC_PURE_C"
_PY_BUILD_CORE_DEF_RE = re.compile(r"^\s*#\s*define\s+Py_BUILD_CORE\b", re.MULTILINE)
_PYCORE_REF_RE = re.compile(r"internal/pycore_")
_PROT_LINE_RE = re.compile(r"PROT_READ[^\n;]*PROT_WRITE[^\n;]*PROT_EXEC")
_PROT_OR_GROUP_RE = re.compile(
    r"\b(?:libc::)?PROT_(?:READ|WRITE|EXEC)\b(?:\s*\|\s*(?:libc::)?PROT_(?:READ|WRITE|EXEC)\b){2,}"
)
_PROT_FLAG_RE = re.compile(r"PROT_(?:READ|WRITE|EXEC)")
_PANIC_ABORT_RE = re.compile(r'\bpanic\s*=\s*["\']abort["\']')
_RUST_BANNED_CODE_PATTERNS = (
    ("static-mut", re.compile(r"\bstatic\s+mut\b")),
    ("jit-allocator2", re.compile(r"\bjit[-_]allocator2\b")),
    ("asmkit-BLE", re.compile(r"\basmkit::aarch64::BLE\b|::BLE\b")),
)
_PROC_MACRO_ATTR_RE = re.compile(r"#\s*\[\s*proc_macro(?:_derive|_attribute)?\b")
_FN_V16_RE = re.compile(r"fn\s+(v16_[A-Za-z0-9_]*)\b")
_MACRO_RULES_V16_RE = re.compile(r"\bmacro_rules\s*!\s*(v16_[A-Za-z0-9_]*)\b")
_PY_VERSION_HEX_IF_RE = re.compile(r"#\s*(?:if|elif|ifdef|ifndef)\b(?:\\\n|[^\n])*\bPY_VERSION_HEX\b")
_PYCORE_INCLUDE_RE = re.compile(r'#\s*include\s*[<"]internal/pycore_')
_EXTERN_KW_RE = re.compile(r"\bextern\b")
_EXTERN_C_STR_RE = re.compile(r'extern\s+"C(?:-unwind)?"')
_PY_VERSION_LEAK_RE = re.compile(
    r"\b(?:PY_VERSION_HEX|LOAD_FAST_BORROW|LOAD_COMMON_CONSTANT|STORE_FAST_STORE_FAST|LOAD_SMALL_INT)\b"
)
_DEFINE_OPS_RE = re.compile(r"\bdefine_ops\s*!\s*[\{\(\[]")
_BRACE_CLOSER = {"{": "}", "(": ")", "[": "]"}
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PRIM_OP_TYPE_SUFFIX_RE = re.compile(
    r"(?:I(?:8|16|32|64|128)|U(?:8|16|32|64|128)|F(?:16|32|64))(?![0-9])"
)
_MAX_PRIM_OPS = 32
_IF_CFG_TARGET_ARCH_RE = re.compile(r"\bif\s+(?:!\s*)?cfg\s*!\s*\([^)]*\btarget_arch\b[^)]*\)")
_ELSE_KW_RE = re.compile(r"\s*else\b")
_TARGET_ARCH_VARIANT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*::(?:X86_64|AArch64|Arm64|Riscv64|LoongArch64)\b")
_CFG_NOT_TARGET_ARCH_ATTR_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*[^]]*\bnot\s*\([^]]*\btarget_arch\b[^]]*\)[^]]*\)\s*\]")
_AS_PTR_INT_RE = re.compile(r"\.as_ptr\s*\(\s*\)(?:\s+as\s+(?:usize|u64|isize)\b|\s*\.\s*addr\s*\(\s*\))")
_LET_AS_PTR_RE = re.compile(r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*[^;]*\.as_ptr\s*\(\s*\)")
_RAW_PYPTR_PARAM_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\*\s*(?:mut|const)\s+[^,)]*\bPyObject\b")
_LET_RAW_PYPTR_RE = re.compile(r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\*\s*(?:mut|const)\s+[^;=]*\bPyObject\b")
_STATIC_ONCELOCK_DECL_RE = re.compile(r"\bstatic\s+([A-Za-z_][A-Za-z0-9_]*)\s*:[^;=]*\b(?:OnceLock|LazyLock)\b")
_STATIC_ITEM_RE = re.compile(r"\bstatic\s+[A-Za-z_][A-Za-z0-9_]*\s*:[^;=]*=")
_FN_DEF_RE = re.compile(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\b")
_ONCELOCK_USE_RE = re.compile(r"\b(?:OnceLock|LazyLock)\b|\.\s*get_or_init\s*\(")
_STATIC_RET_RE = re.compile(r"->\s*&\s*'static\b")
_GUARDS_IN_LOOP_ZERO_RE = re.compile(r"\bguards_in_loop\s*:\s*0(?:_?(?:u|i)(?:8|16|32|64|128|size))?\b")
_GUARDS_IN_LOOP_SET_ITEM_ZERO_RE = re.compile(
    r'\bset_item\s*\(\s*"guards_in_loop"\s*,\s*0(?:_?(?:u|i)(?:8|16|32|64|128|size))?\b'
)
_LET_IMMUT_GUARDS_ZERO_RE = re.compile(
    r"\blet\s+guards_in_loop(?:\s*:\s*[^=]+)?\s*=\s*0(?:_?(?:u|i)(?:8|16|32|64|128|size))?\s*;"
)
_COMPILED_FALSE_RE = re.compile(r"\bcompiled\s*:\s*false\b")
_COMPILE_ONLY_MARKER_RE = re.compile(r"#\s*COMPILE_ONLY:\s*\S+")
_WITNESS_KEYS = ("native_ok_returns", "stock_fallbacks", "deopt_exits")
_BANNED_RUNTIME_DEP_PATTERNS = (
    ("mimalloc", re.compile(r"\bmimalloc\b")),
    ("z3-sys", re.compile(r"\bz3[-_]sys\b")),
    ("llvm-sys", re.compile(r"\bllvm[-_]sys\b")),
    ("inkwell", re.compile(r"\binkwell\b")),
    ("disk-v16cache", re.compile(r"\.v16cache\b")),
)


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

    cargo_toml = root / "Cargo.toml"
    if cargo_toml.is_file():
        data = tomllib.loads(_read_text(cargo_toml))
        ver = data.get("workspace", {}).get("package", {}).get("version") or data.get("package", {}).get("version")
        if isinstance(ver, str):
            versions["Cargo.toml"] = ver
        else:
            errors.append("version Cargo.toml: missing [workspace.package].version")
    else:
        errors.append("version Cargo.toml: file missing")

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
    return path.startswith("tests/test_") and path.endswith(".py")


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
        if p.startswith(ENGINE_PREFIXES) or p in ENGINE_EXACT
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
    rust_globs = code_cfg.get("rust", _DEFAULT_RUST_SLOC_GLOBS)
    exclude_globs = code_cfg.get("exclude", ())
    subsystems = code_cfg.get("subsystems", {})
    by_sub: dict[str, dict[str, int]] = {k: {"files": 0, "code": 0, "total": 0} for k in subsystems}
    total_files = total_code = total_lines = 0
    rust_files = rust_code = rust_total = 0
    rust_crates: dict[str, dict[str, int]] = {}
    for rel in files:
        if _match_any(rel, exclude_globs):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        if _match_any(rel, core_globs):
            text = _read_text(path)
            phys = len(text.splitlines())
            stripped = _lex_rust_strip(text, strip_strings=False) if rel.endswith(".rs") else _strip_c_comments(text)
            code_n = sum(1 for ln in stripped.splitlines() if ln.strip())
            total_files += 1
            total_code += code_n
            total_lines += phys
            for sub, globs in subsystems.items():
                if _match_any(rel, globs):
                    by_sub[sub]["files"] += 1
                    by_sub[sub]["code"] += code_n
                    by_sub[sub]["total"] += phys
        if _match_any(rel, rust_globs):
            text = _read_text(path)
            phys = len(text.splitlines())
            stripped = _lex_rust_strip(text, strip_strings=False) if rel.endswith(".rs") else _strip_c_comments(text)
            code_n = sum(1 for ln in stripped.splitlines() if ln.strip())
            rust_files += 1
            rust_code += code_n
            rust_total += phys
            parts = rel.split("/")
            crate = parts[1] if len(parts) > 1 and parts[0] == "crates" else "root"
            bucket = rust_crates.setdefault(crate, {"files": 0, "code": 0, "total": 0})
            bucket["files"] += 1
            bucket["code"] += code_n
            bucket["total"] += phys
    core_sloc = {"files": total_files, "code": total_code, "total": total_lines}
    rust_sloc = {
        "files": rust_files,
        "code": rust_code,
        "total": rust_total,
        "crates": dict(sorted(rust_crates.items())),
    }
    return {
        "total": core_sloc,
        "rust_sloc": rust_sloc,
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
        if not rel.startswith("crates/"):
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
            warnings.append(f"tracked-debt[dead-env-var] {loc}: {var} has 0 readers in crates/")
        else:
            errors.append(
                f"anti-magic[dead-env-var] {loc}: {var} has 0 readers in crates/"
            )
    for var, loc in sorted(py_opts.items()):
        if re.search(rf'"{re.escape(var)}"', reader_corpus):
            continue
        kw_name = var[4:].lower()
        if re.search(rf'"{re.escape(kw_name)}"', reader_corpus):
            continue
        if var in grandfathered:
            warnings.append(f"tracked-debt[dead-env-var] {loc}: {var} has 0 readers in crates/")
        else:
            errors.append(
                f"anti-magic[dead-env-var] {loc}: {var} (option {kw_name!r}) has 0 readers in crates/"
            )
    return errors, warnings


def _lex_rust_strip(text: str, *, strip_strings: bool = True) -> str:
    """Strip Rust comments (incl. nested /* */) and optionally string/char literals, keeping newlines."""
    n = len(text)
    out: list[str] = []
    i = 0

    def emit_blank(end: int) -> None:
        seg = text[i:end]
        out.append("".join("\n" if ch == "\n" else " " for ch in seg))

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            j = text.find("\n", i + 2)
            end = n if j == -1 else j
            emit_blank(end)
            i = end
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if text[j] == "/" and j + 1 < n and text[j + 1] == "*":
                    depth += 1
                    j += 2
                elif text[j] == "*" and j + 1 < n and text[j + 1] == "/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            emit_blank(j)
            i = j
            continue
        # Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#
        raw_start = -1
        if ch == "r":
            raw_start = i + 1
        elif ch in ("b", "c") and nxt == "r":
            raw_start = i + 2
        if raw_start != -1 and raw_start < n:
            j = raw_start
            while j < n and text[j] == "#":
                j += 1
            if j < n and text[j] == '"':
                hashes = j - raw_start
                closer = '"' + ("#" * hashes)
                k = text.find(closer, j + 1)
                end = n if k == -1 else k + len(closer)
                if strip_strings:
                    emit_blank(end)
                else:
                    out.append(text[i:end])
                i = end
                continue
        # Normal strings: "...", b"...", c"..."
        str_q = i if ch == '"' else (i + 1 if ch in ("b", "c") and nxt == '"' else -1)
        if str_q != -1:
            j = str_q + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            if strip_strings:
                emit_blank(j)
            else:
                out.append(text[i:j])
            i = j
            continue
        # Char literals: 'x', '\n', '\u{...}', b'{' (distinguished from lifetimes like 'a)
        chr_q = i if ch == "'" else (i + 1 if ch == "b" and nxt == "'" else -1)
        if chr_q != -1 and chr_q + 1 < n:
            end = -1
            if text[chr_q + 1] == "\\":
                j = chr_q + 2
                while j < n and text[j] not in ("'", "\n") and (j - chr_q) <= 12:
                    j += 1
                if j < n and text[j] == "'":
                    end = j + 1
            elif chr_q + 2 < n and text[chr_q + 1] not in ("'", "\n") and text[chr_q + 2] == "'":
                end = chr_q + 3
            if end != -1:
                if strip_strings:
                    emit_blank(end)
                else:
                    out.append(text[i:end])
                i = end
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_toml_comments(text: str) -> str:
    """Strip TOML # comments outside single/double/triple-quoted strings, keeping newlines."""
    n = len(text)
    out: list[str] = []
    i = 0
    quote = ""
    while i < n:
        if quote:
            if quote in ('"""', "'''"):
                if text.startswith(quote, i):
                    out.append(quote)
                    i += 3
                    quote = ""
                    continue
                if quote == '"""' and text[i] == "\\" and i + 1 < n:
                    out.append(text[i : i + 2])
                    i += 2
                    continue
                out.append(text[i])
                i += 1
                continue
            if quote == '"' and text[i] == "\\" and i + 1 < n:
                out.append(text[i : i + 2])
                i += 2
                continue
            out.append(text[i])
            if text[i] == quote:
                quote = ""
            i += 1
            continue
        if text.startswith('"""', i) or text.startswith("'''", i):
            quote = text[i : i + 3]
            out.append(quote)
            i += 3
            continue
        if text[i] in ('"', "'"):
            quote = text[i]
            out.append(quote)
            i += 1
            continue
        if text[i] == "#":
            j = text.find("\n", i + 1)
            end = n if j == -1 else j
            out.append(" " * (end - i))
            i = end
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _skip_balanced(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == open_ch:
            depth += 1
        elif text[idx] == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _strip_rust_cfg_test(clean_code: str) -> str:
    """Blank out #[cfg(test)]-gated items from comment+string-stripped Rust code, preserving newlines."""
    chars = list(clean_code)
    n = len(clean_code)
    pos = 0
    while True:
        m = _CFG_TEST_RE.search(clean_code, pos)
        if not m:
            break
        start = m.start()
        j = m.end()
        paren_d = 0
        bracket_d = 0
        end = -1
        while j < n:
            ch = clean_code[j]
            if ch == "#" and j + 1 < n and clean_code[j + 1] == "[" and paren_d == 0 and bracket_d == 0:
                close_b = _skip_balanced(clean_code, j + 1, "[", "]")
                if close_b == -1:
                    break
                j = close_b + 1
                continue
            if ch == "(":
                paren_d += 1
            elif ch == ")" and paren_d > 0:
                paren_d -= 1
            elif ch == "[":
                bracket_d += 1
            elif ch == "]" and bracket_d > 0:
                bracket_d -= 1
            elif paren_d == 0 and bracket_d == 0:
                if ch == "{":
                    close_c = _skip_balanced(clean_code, j, "{", "}")
                    end = n if close_c == -1 else close_c + 1
                    break
                if ch == ";":
                    end = j + 1
                    break
            j += 1
        if end == -1:
            pos = m.end()
            continue
        for k in range(start, end):
            if chars[k] != "\n":
                chars[k] = " "
        pos = end
    return "".join(chars)


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _skip_rust_fn_header_prefix(text: str, pos: int) -> int:
    """Skip whitespace, outer attributes, visibility, and fn qualifiers after #[no_mangle]."""
    n = len(text)
    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos < n and text[pos] == "#" and pos + 1 < n and text[pos + 1] == "[":
            close_b = _skip_balanced(text, pos + 1, "[", "]")
            if close_b == -1:
                break
            pos = close_b + 1
            continue
        pub_m = re.match(r"pub\b", text[pos:])
        if pub_m:
            pos += pub_m.end()
            while pos < n and text[pos].isspace():
                pos += 1
            if pos < n and text[pos] == "(":
                close_p = _skip_balanced(text, pos, "(", ")")
                if close_p == -1:
                    break
                pos = close_p + 1
            continue
        qual_m = re.match(r"(?:unsafe|const|async)\b", text[pos:])
        if qual_m:
            pos += qual_m.end()
            continue
        break
    return pos


_MAP_JIT_RE = re.compile(r"\bMAP_JIT\b")
_MMAP_CALL_BEFORE_PAREN_RE = re.compile(r"\b(?:libc::)?mmap\s*$")


def _is_allowed_macos_map_jit_rwx(code_only: str, rel: str, start: int, end: int) -> bool:
    """Allow RWX flags solely inside an `mmap(..., MAP_JIT, ...)` call in `os_wx.rs`."""
    if rel != "crates/v16-codepool/src/os_wx.rs":
        return False
    depth = 0
    open_p = -1
    for i in range(start - 1, -1, -1):
        ch = code_only[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                open_p = i
                break
            depth -= 1
    if open_p == -1 or not _MMAP_CALL_BEFORE_PAREN_RE.search(code_only[:open_p]):
        return False
    close_p = _skip_balanced(code_only, open_p, "(", ")")
    if close_p == -1 or end > close_p:
        return False
    return bool(_MAP_JIT_RE.search(code_only[open_p + 1 : close_p]))


def _is_non_negative_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _iter_files_under(base: Path, suffixes: tuple[str, ...] = ()) -> list[Path]:
    if not base.is_dir():
        return []
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        dpath = Path(dirpath)
        for name in sorted(filenames):
            p = dpath / name
            if p.is_symlink() or not p.is_file():
                continue
            if not suffixes or name.endswith(suffixes):
                found.append(p)
    return found


def _parse_define_ops_variants(body: str) -> list[tuple[str, int]]:
    """Extract (variant_name, relative_offset) pairs from a comment-stripped `define_ops!` body."""
    variants: list[tuple[str, int]] = []
    n = len(body)
    pos = 0
    while pos < n:
        while pos < n and (body[pos].isspace() or body[pos] in (",", ";")):
            pos += 1
        if pos >= n:
            break
        if body[pos] == "#" and pos + 1 < n and body[pos + 1] == "[":
            close_b = _skip_balanced(body, pos + 1, "[", "]")
            if close_b == -1:
                break
            pos = close_b + 1
            continue
        m = _IDENT_RE.match(body, pos)
        if not m:
            pos += 1
            continue
        name = m.group(0)
        start = m.start()
        j = m.end()
        while j < n and body[j].isspace():
            j += 1
        if j < n and body[j] == "{":
            variants.append((name, start))
            close_brace = _skip_balanced(body, j, "{", "}")
            if close_brace == -1:
                break
            pos = close_brace + 1
        elif j < n and body[j] == ":":
            pos = j + 1
            while pos < n and body[pos].isspace():
                pos += 1
            vm = _IDENT_RE.match(body, pos)
            pos = vm.end() if vm else pos
        else:
            pos = j
    return variants


def _find_enclosing_brace_span(text: str, pos: int) -> tuple[int, int] | None:
    """Return `(open_idx, close_idx)` for the innermost balanced `{...}` containing `pos`."""
    stack: list[int] = []
    for idx, ch in enumerate(text):
        if ch == "{":
            stack.append(idx)
        elif ch == "}" and stack:
            open_idx = stack.pop()
            if open_idx < pos < idx:
                return open_idx, idx
    return None


def _is_inspect_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "inspect")
            or (isinstance(node.func, ast.Name) and node.func.id == "inspect")
        )
    )


def _expr_has_inline_inspect_compiled(expr: ast.expr) -> bool:
    for sub in ast.walk(expr):
        if (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.slice, ast.Constant)
            and sub.slice.value == "compiled"
            and any(_is_inspect_call(n) for n in ast.walk(sub.value))
        ):
            return True
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "get"
            and sub.args
            and isinstance(sub.args[0], ast.Constant)
            and sub.args[0].value == "compiled"
            and any(_is_inspect_call(n) for n in ast.walk(sub.func.value))
        ):
            return True
    return False


def _test_witness_coverage(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, set[str]]:
    has_helper = False
    keys_seen: set[str] = set()
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            tail = (
                sub.func.attr
                if isinstance(sub.func, ast.Attribute)
                else (sub.func.id if isinstance(sub.func, ast.Name) else "")
            )
            if tail == "assert_native_witness":
                has_helper = True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in _WITNESS_KEYS:
            keys_seen.add(sub.value)
    return has_helper, keys_seen


def check_strict_native_witness_tests(root: Path, files: list[str]) -> list[str]:
    """Trap 15: reject bare `assertTrue(...inspect(...)["compiled"]...)` without witness checks."""
    errors: list[str] = []
    for rel in files:
        if not (
            (rel.startswith("tests/test_rust_slice") and rel.endswith(".py"))
            or rel == "tests/test_contract_honesty.py"
        ):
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
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue
            inspect_vars: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and _is_inspect_call(sub.value):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            inspect_vars.add(tgt.id)
                elif isinstance(sub, ast.AnnAssign) and sub.value and _is_inspect_call(sub.value):
                    if isinstance(sub.target, ast.Name):
                        inspect_vars.add(sub.target.id)
            has_helper, witness_keys = _test_witness_coverage(node)
            has_all_witness = has_helper or all(k in witness_keys for k in _WITNESS_KEYS)
            has_any_witness = has_helper or bool(witness_keys)
            for sub in ast.walk(node):
                expr: ast.expr | None = None
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "assertTrue"
                    and sub.args
                ):
                    expr = sub.args[0]
                elif (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in ("assertIs", "assertEqual")
                    and len(sub.args) >= 2
                    and isinstance(sub.args[1], ast.Constant)
                    and sub.args[1].value is True
                ):
                    expr = sub.args[0]
                elif isinstance(sub, ast.Assert):
                    expr = sub.test
                if expr is None:
                    continue
                line_text = lines[sub.lineno - 1] if 0 < sub.lineno <= len(lines) else ""
                if _COMPILE_ONLY_MARKER_RE.search(line_text):
                    continue
                if _expr_has_inline_inspect_compiled(expr):
                    if not has_all_witness:
                        errors.append(
                            f"rust-safety[strict-native-witness] {rel}:{sub.lineno}: "
                            f"{node.name} asserts inspect(...)[\"compiled\"] without "
                            f"assert_native_witness(...) or all of {_WITNESS_KEYS} "
                            f"(annotate '# COMPILE_ONLY: <reason>' if compile-only)"
                        )
                elif _expr_checks_compiled(expr) and not has_any_witness:
                    uses_inspect_var = any(
                        isinstance(n, ast.Name) and n.id in inspect_vars for n in ast.walk(expr)
                    )
                    if uses_inspect_var:
                        errors.append(
                            f"rust-safety[strict-native-witness] {rel}:{sub.lineno}: "
                            f"{node.name} asserts compiled without any native witness check "
                            f"{_WITNESS_KEYS} (annotate '# COMPILE_ONLY: <reason>' if compile-only)"
                        )
    return errors


def check_rust_safety_traps(root: Path, ratchet: dict[str, Any]) -> list[str]:
    """Enforce mechanical Rust, W^X, FFI panic-containment, C island, and config safety traps."""
    crates_dir = root / "crates"
    root_cargo = root / "Cargo.toml"
    if not crates_dir.is_dir() and not root_cargo.is_file():
        return []

    errors: list[str] = []

    # Trap 1: #![forbid(unsafe_code)] + zero `unsafe` in pure-Rust crates.
    for crate_name in _PURE_RUST_CRATES:
        crate_src = crates_dir / crate_name / "src"
        lib_rs = crate_src / "lib.rs"
        if not lib_rs.is_file():
            continue
        lib_clean = _lex_rust_strip(_read_text(lib_rs), strip_strings=True)
        if not _FORBID_UNSAFE_RE.search(lib_clean):
            errors.append(
                f"rust-safety[forbid-unsafe] crates/{crate_name}/src/lib.rs: "
                f"missing required #![forbid(unsafe_code)]"
            )
        for rs_path in _iter_files_under(crate_src, (".rs",)):
            rel = rs_path.relative_to(root).as_posix()
            clean = _lex_rust_strip(_read_text(rs_path), strip_strings=True)
            hit = _UNSAFE_ITEM_RE.search(clean)
            if hit:
                ln = _line_of(clean, hit.start())
                errors.append(
                    f"rust-safety[forbid-unsafe] {rel}:{ln}: "
                    f"forbidden {hit.group(0).strip()!r} in pure crate {crate_name}"
                )

    # Trap 2: Production `unsafe` ceiling ratchet (excluding #[cfg(test)] items).
    for crate_name, key in _UNSAFE_BUDGET_KEYS:
        crate_src = crates_dir / crate_name / "src"
        if not crate_src.is_dir():
            continue
        if key not in ratchet or not _is_non_negative_int(ratchet[key]):
            continue
        cap = int(ratchet[key])
        hits: list[str] = []
        for rs_path in _iter_files_under(crate_src, (".rs",)):
            rel = rs_path.relative_to(root).as_posix()
            clean = _lex_rust_strip(_read_text(rs_path), strip_strings=True)
            prod = _strip_rust_cfg_test(clean)
            for m in _UNSAFE_ITEM_RE.finditer(prod):
                hits.append(f"{rel}:{_line_of(prod, m.start())}")
        if len(hits) > cap:
            sample = ", ".join(hits[:8])
            errors.append(
                f"rust-safety[unsafe-ceiling] {crate_name}: {len(hits)} prod unsafe item(s) > "
                f"{key} {cap} (e.g. {sample})"
            )

    # Trap 3: Ban static mut, panic = "abort", jit-allocator2, PROT_READ|PROT_WRITE|PROT_EXEC, and ::BLE.
    cargo_files: list[Path] = []
    if root_cargo.is_file() and not root_cargo.is_symlink():
        cargo_files.append(root_cargo)
    for p in _iter_files_under(crates_dir, (".toml",)):
        if p.name == "Cargo.toml":
            cargo_files.append(p)
    for cargo_path in cargo_files:
        rel = cargo_path.relative_to(root).as_posix()
        clean_toml = _strip_toml_comments(_read_text(cargo_path))
        for m in _PANIC_ABORT_RE.finditer(clean_toml):
            errors.append(f"rust-safety[banned-pattern] {rel}:{_line_of(clean_toml, m.start())}: panic = \"abort\" is banned")
        for m in re.finditer(r"\bjit[-_]allocator2\b", clean_toml):
            errors.append(f"rust-safety[banned-pattern] {rel}:{_line_of(clean_toml, m.start())}: jit-allocator2 is banned")
        for m in _PROT_LINE_RE.finditer(clean_toml):
            errors.append(f"rust-safety[banned-pattern] {rel}:{_line_of(clean_toml, m.start())}: PROT_READ+PROT_WRITE+PROT_EXEC is banned")

    for crate_entry in sorted(crates_dir.iterdir()) if crates_dir.is_dir() else ():
        src_dir = crate_entry / "src"
        for rs_path in _iter_files_under(src_dir, (".rs",)):
            rel = rs_path.relative_to(root).as_posix()
            raw = _read_text(rs_path)
            no_comments = _lex_rust_strip(raw, strip_strings=False)
            code_only = _lex_rust_strip(raw, strip_strings=True)
            for label, pat in _RUST_BANNED_CODE_PATTERNS:
                for m in pat.finditer(code_only):
                    errors.append(
                        f"rust-safety[banned-pattern] {rel}:{_line_of(code_only, m.start())}: "
                        f"{label} ({m.group(0)!r}) is banned"
                    )
            for m in _PANIC_ABORT_RE.finditer(no_comments):
                errors.append(
                    f"rust-safety[banned-pattern] {rel}:{_line_of(no_comments, m.start())}: "
                    f"panic = \"abort\" is banned"
                )
            flagged_lines: set[int] = set()
            for m in _PROT_LINE_RE.finditer(code_only):
                if _is_allowed_macos_map_jit_rwx(code_only, rel, m.start(), m.end()):
                    continue
                ln = _line_of(code_only, m.start())
                flagged_lines.add(ln)
                errors.append(
                    f"rust-safety[banned-pattern] {rel}:{ln}: "
                    f"PROT_READ+PROT_WRITE+PROT_EXEC (RWX) is banned"
                )
            for m in _PROT_OR_GROUP_RE.finditer(code_only):
                flags = set(_PROT_FLAG_RE.findall(m.group(0)))
                ln = _line_of(code_only, m.start())
                if flags == {"PROT_READ", "PROT_WRITE", "PROT_EXEC"} and ln not in flagged_lines:
                    if _is_allowed_macos_map_jit_rwx(code_only, rel, m.start(), m.end()):
                        continue
                    errors.append(
                        f"rust-safety[banned-pattern] {rel}:{ln}: "
                        f"PROT_READ|PROT_WRITE|PROT_EXEC (RWX) is banned"
                    )

    # Trap 4: Mandatory ffi_guard! (or // FFI_NO_PANIC_PURE_C) on #[no_mangle] extern "C" fn in v16-py.
    v16_py_src = crates_dir / "v16-py" / "src"
    for rs_path in _iter_files_under(v16_py_src, (".rs",)):
        rel = rs_path.relative_to(root).as_posix()
        raw = _read_text(rs_path)
        raw_lines = raw.splitlines()
        no_comments = _lex_rust_strip(raw, strip_strings=False)
        no_comment_lines = no_comments.splitlines()
        prod = _strip_rust_cfg_test(_lex_rust_strip(raw, strip_strings=True))
        for m in _NO_MANGLE_RE.finditer(prod):
            hdr_pos = _skip_rust_fn_header_prefix(prod, m.end())
            fn_m = _EXTERN_C_FN_RE.match(no_comments, hdr_pos)
            if not fn_m:
                continue
            fn_name = fn_m.group(1)
            p_open = prod.find("(", fn_m.end())
            if p_open == -1:
                continue
            p_close = _skip_balanced(prod, p_open, "(", ")")
            if p_close == -1:
                continue
            j = p_close + 1
            open_brace = -1
            while j < len(prod):
                if prod[j] == ";":
                    break
                if prod[j] == "{":
                    open_brace = j
                    break
                j += 1
            if open_brace == -1:
                continue
            close_brace = _skip_balanced(prod, open_brace, "{", "}")
            if close_brace == -1:
                continue
            body = prod[open_brace + 1 : close_brace]
            if _FFI_GUARD_CALL_RE.search(body):
                continue
            attr_line = _line_of(prod, m.start())
            open_line = _line_of(prod, open_brace)
            lo = max(0, attr_line - 4)
            hi = min(len(raw_lines), open_line + 1)
            has_marker = False
            for idx in range(lo, hi):
                mm = re.search(r"//\s*FFI_NO_PANIC_PURE_C\b", raw_lines[idx])
                if mm and idx < len(no_comment_lines) and no_comment_lines[idx][mm.start() : mm.start() + 2] == "  ":
                    has_marker = True
                    break
            if has_marker:
                continue
            errors.append(
                f"rust-safety[ffi-guard] {rel}:{_line_of(prod, fn_m.start())}: "
                f"#[no_mangle] extern \"C\" fn {fn_name} must invoke ffi_guard! or be marked {_FFI_NO_PANIC_MARKER}"
            )

    # Trap 5: Ban #define Py_BUILD_CORE in .c/.h and internal/pycore_ outside c_island/py3*.c.
    for c_path in _iter_files_under(crates_dir, (".c", ".h")):
        rel = c_path.relative_to(root).as_posix()
        clean_c = _strip_c_comments(_read_text(c_path))
        for m in _PY_BUILD_CORE_DEF_RE.finditer(clean_c):
            errors.append(
                f"rust-safety[py-build-core] {rel}:{_line_of(clean_c, m.start())}: "
                f"#define Py_BUILD_CORE is forbidden inside .c/.h (pass -DPy_BUILD_CORE=1 via build system)"
            )
    for c_or_rs in _iter_files_under(crates_dir, (".c", ".h", ".rs", ".cpp", ".hpp")):
        rel = c_or_rs.relative_to(root).as_posix()
        if _ALLOWED_PYCORE_RE.match(rel):
            continue
        raw = _read_text(c_or_rs)
        stripped = _lex_rust_strip(raw, strip_strings=False) if rel.endswith(".rs") else _strip_c_comments(raw)
        for m in _PYCORE_REF_RE.finditer(stripped):
            errors.append(
                f"rust-safety[pycore-leak] {rel}:{_line_of(stripped, m.start())}: "
                f"internal/pycore_ is only permitted in {_ALLOWED_PYCORE_DESC}"
            )

    # Trap 6: policy.toml / bench/ratchet.json consistency for Rust cutover accounting.
    for _, key in _UNSAFE_BUDGET_KEYS:
        if key not in ratchet:
            errors.append(f"rust-safety[config] bench/ratchet.json: missing {key!r}")
        elif not _is_non_negative_int(ratchet[key]):
            errors.append(f"rust-safety[config] bench/ratchet.json: {key!r} must be a non-negative integer")
    mode = ratchet.get("ratchet_mode")
    if mode is not None:
        if mode not in ("strict", "refactor"):
            errors.append(f"rust-safety[config] bench/ratchet.json: invalid ratchet_mode {mode!r}")
        elif mode == "refactor":
            phase = ratchet.get("phase")
            if not isinstance(phase, str) or not phase.strip():
                errors.append(
                    "rust-safety[config] bench/ratchet.json: ratchet_mode='refactor' requires non-empty 'phase'"
                )
    if "max_core_sloc" in ratchet and (
        not _is_non_negative_int(ratchet["max_core_sloc"]) or ratchet["max_core_sloc"] == 0
    ):
        errors.append("rust-safety[config] bench/ratchet.json: 'max_core_sloc' must be a positive integer")
    policy_path = root / "policy.toml"
    if policy_path.is_file():
        policy = tomllib.loads(_read_text(policy_path))
        if policy.get("schema") != 1:
            errors.append(f"rust-safety[config] policy.toml: expected schema = 1, got {policy.get('schema')!r}")
        code_cfg = policy.get("code", {})
        for field in ("core", "rust"):
            globs = code_cfg.get(field)
            if not isinstance(globs, list) or not globs or not all(isinstance(g, str) and g for g in globs):
                errors.append(f"rust-safety[config] policy.toml: [code].{field} must be a non-empty list of globs")

    # Trap 7: Ban C-style `v16_` prefixes on Rust proc-macros and macro_rules!.
    for rs_path in _iter_files_under(crates_dir, (".rs",)):
        rel = rs_path.relative_to(root).as_posix()
        if "src" not in rs_path.relative_to(crates_dir).parts:
            continue
        code_only = _lex_rust_strip(_read_text(rs_path), strip_strings=True)
        for m in _MACRO_RULES_V16_RE.finditer(code_only):
            errors.append(
                f"rust-safety[no-v16-macro-prefix] {rel}:{_line_of(code_only, m.start())}: "
                f"macro_rules! {m.group(1)} must not use a v16_ prefix (use crate/module namespaces)"
            )
        for m in _PROC_MACRO_ATTR_RE.finditer(code_only):
            close_b = _skip_balanced(code_only, m.start() + code_only[m.start():].index("["), "[", "]")
            if close_b == -1:
                continue
            hdr_pos = _skip_rust_fn_header_prefix(code_only, close_b + 1)
            fn_m = _FN_V16_RE.match(code_only, hdr_pos)
            if fn_m:
                errors.append(
                    f"rust-safety[no-v16-macro-prefix] {rel}:{_line_of(code_only, fn_m.start())}: "
                    f"proc-macro fn {fn_m.group(1)} must not use a v16_ prefix (use crate/module namespaces)"
                )

    # Trap 8: CPython minor-version isolation in c_island/*.c and pycore include fence outside c_island/.
    island_dir = crates_dir / "v16-py" / "c_island"
    for c_path in _iter_files_under(island_dir, (".c",)):
        rel = c_path.relative_to(root).as_posix()
        clean_c = _strip_c_comments(_read_text(c_path))
        for m in _PY_VERSION_HEX_IF_RE.finditer(clean_c):
            errors.append(
                f"rust-safety[c-island-version-isolation] {rel}:{_line_of(clean_c, m.start())}: "
                f"PY_VERSION_HEX conditional is forbidden in c_island/*.c (use one py3XX.c per minor version)"
            )
    for src_path in _iter_files_under(crates_dir, (".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".hh", ".rs")):
        rel = src_path.relative_to(root).as_posix()
        if rel.startswith(_ISLAND_DIR_REL):
            continue
        raw = _read_text(src_path)
        stripped = _lex_rust_strip(raw, strip_strings=True) if rel.endswith(".rs") else _strip_c_comments(raw)
        for m in _PYCORE_INCLUDE_RE.finditer(stripped):
            errors.append(
                f"rust-safety[c-island-version-isolation] {rel}:{_line_of(stripped, m.start())}: "
                f"#include internal/pycore_* is forbidden outside {_ISLAND_DIR_REL}"
            )

    # Trap 9: Encapsulate all `extern "C"` `fn v16_*` declarations inside island.rs once it exists.
    if (root / _ISLAND_RS_REL).is_file():
        for rs_path in _iter_files_under(crates_dir, (".rs",)):
            rel = rs_path.relative_to(root).as_posix()
            if rel == _ISLAND_RS_REL:
                continue
            raw = _read_text(rs_path)
            no_comments = _lex_rust_strip(raw, strip_strings=False)
            code_only = _lex_rust_strip(raw, strip_strings=True)
            for m in _EXTERN_KW_RE.finditer(code_only):
                em = _EXTERN_C_STR_RE.match(no_comments, m.start())
                if not em:
                    continue
                pos = em.end()
                while pos < len(code_only) and code_only[pos].isspace():
                    pos += 1
                if pos < len(code_only) and code_only[pos] == "{":
                    close_b = _skip_balanced(code_only, pos, "{", "}")
                    end_b = len(code_only) if close_b == -1 else close_b
                    for fm in _FN_V16_RE.finditer(code_only, pos + 1, end_b):
                        errors.append(
                            f"rust-safety[island-ffi-encapsulation] {rel}:{_line_of(code_only, fm.start())}: "
                            f"extern \"C\" fn {fm.group(1)} must be declared only in {_ISLAND_RS_REL}"
                        )
                else:
                    fm = _FN_V16_RE.match(code_only, pos)
                    if fm:
                        errors.append(
                            f"rust-safety[island-ffi-encapsulation] {rel}:{_line_of(code_only, fm.start())}: "
                            f"extern \"C\" fn {fm.group(1)} must be declared only in {_ISLAND_RS_REL}"
                        )

    # Trap 10: Keep core compiler/runtime crates free of CPython version/opcode leaks.
    for crate_name in _CORE_VERSION_AGNOSTIC_CRATES:
        crate_src = crates_dir / crate_name / "src"
        for rs_path in _iter_files_under(crate_src, (".rs",)):
            rel = rs_path.relative_to(root).as_posix()
            no_comments = _lex_rust_strip(_read_text(rs_path), strip_strings=False)
            for m in _PY_VERSION_LEAK_RE.finditer(no_comments):
                errors.append(
                    f"rust-safety[no-py-version-leak] {rel}:{_line_of(no_comments, m.start())}: "
                    f"CPython version/opcode symbol {m.group(0)!r} leaked into {crate_name}"
                )

    # Trap 11: Keep PrimOp orthogonal (no Op×Type Cartesian suffixes) and within 1..=32 ops.
    v16_ir_src = crates_dir / "v16-ir" / "src"
    if v16_ir_src.is_dir():
        found_define_ops = False
        prim_op_count = 0
        for rs_path in _iter_files_under(v16_ir_src, (".rs",)):
            rel = rs_path.relative_to(root).as_posix()
            prod = _strip_rust_cfg_test(_lex_rust_strip(_read_text(rs_path), strip_strings=True))
            for m in _DEFINE_OPS_RE.finditer(prod):
                found_define_ops = True
                open_idx = m.end() - 1
                open_ch = prod[open_idx]
                close_idx = _skip_balanced(prod, open_idx, open_ch, _BRACE_CLOSER[open_ch])
                if close_idx == -1:
                    errors.append(
                        f"rust-safety[orthogonal-prim-ops] {rel}:{_line_of(prod, m.start())}: "
                        f"unterminated define_ops! invocation"
                    )
                    continue
                body = prod[open_idx + 1 : close_idx]
                for variant, rel_off in _parse_define_ops_variants(body):
                    prim_op_count += 1
                    ln = _line_of(prod, open_idx + 1 + rel_off)
                    suf = _PRIM_OP_TYPE_SUFFIX_RE.search(variant)
                    if suf:
                        errors.append(
                            f"rust-safety[orthogonal-prim-ops] {rel}:{ln}: "
                            f"PrimOp variant {variant!r} embeds type suffix {suf.group(0)!r} "
                            f"(keep operator algebra and ValType orthogonal)"
                        )
        if not found_define_ops:
            errors.append(
                "rust-safety[orthogonal-prim-ops] crates/v16-ir/src: "
                "missing define_ops! { ... } declaration"
            )
        elif not (1 <= prim_op_count <= _MAX_PRIM_OPS):
            errors.append(
                f"rust-safety[orthogonal-prim-ops] crates/v16-ir/src: "
                f"found {prim_op_count} PrimOp variant(s); expected 1..={_MAX_PRIM_OPS}"
            )

    # Trap 12: Ban unconditional `else { TargetArch::... }` fallback on `cfg!(target_arch = ...)`.
    for crate_entry in sorted(crates_dir.iterdir()) if crates_dir.is_dir() else ():
        src_dir = crate_entry / "src"
        for rs_path in _iter_files_under(src_dir, (".rs",)):
            rel = rs_path.relative_to(root).as_posix()
            code_only = _lex_rust_strip(_read_text(rs_path), strip_strings=True)
            for m in _IF_CFG_TARGET_ARCH_RE.finditer(code_only):
                pos = m.end()
                while pos < len(code_only) and code_only[pos].isspace():
                    pos += 1
                if pos >= len(code_only) or code_only[pos] != "{":
                    continue
                close_if = _skip_balanced(code_only, pos, "{", "}")
                if close_if == -1:
                    continue
                tail = close_if + 1
                while True:
                    em = _ELSE_KW_RE.match(code_only, tail)
                    if not em:
                        break
                    nxt = em.end()
                    while nxt < len(code_only) and code_only[nxt].isspace():
                        nxt += 1
                    if code_only.startswith("if", nxt):
                        brace = code_only.find("{", nxt)
                        if brace == -1:
                            break
                        close_ei = _skip_balanced(code_only, brace, "{", "}")
                        if close_ei == -1:
                            break
                        tail = close_ei + 1
                        continue
                    if nxt < len(code_only) and code_only[nxt] == "{":
                        close_el = _skip_balanced(code_only, nxt, "{", "}")
                        if close_el != -1:
                            else_body = code_only[nxt + 1 : close_el]
                            if _TARGET_ARCH_VARIANT_RE.search(else_body):
                                errors.append(
                                    f"rust-safety[no-arch-fallback-default] {rel}:{_line_of(code_only, m.start())}: "
                                    f"unconditional else fallback to TargetArch on cfg!(target_arch) "
                                    f"(use exhaustive #[cfg(target_arch = ...)] with compile_error!)"
                                )
                    break
            for am in _CFG_NOT_TARGET_ARCH_ATTR_RE.finditer(code_only):
                hdr = _skip_rust_fn_header_prefix(code_only, am.end())
                open_b = code_only.find("{", hdr)
                semi = code_only.find(";", hdr)
                if open_b == -1 or (semi != -1 and semi < open_b):
                    continue
                close_b = _skip_balanced(code_only, open_b, "{", "}")
                if close_b != -1 and _TARGET_ARCH_VARIANT_RE.search(code_only[open_b + 1 : close_b]):
                    errors.append(
                        f"rust-safety[no-arch-fallback-default] {rel}:{_line_of(code_only, am.start())}: "
                        f"cfg(not(target_arch)) fallback returns an architecture variant "
                        f"(use exhaustive #[cfg(target_arch = ...)] with compile_error!)"
                    )

    # Trap 13: Ban storing raw `.as_ptr() as usize|u64|isize` / `.addr()` into `static` / `OnceLock` caches in v16-py.
    v16_py_src = crates_dir / "v16-py" / "src"
    for rs_path in _iter_files_under(v16_py_src, (".rs",)):
        rel = rs_path.relative_to(root).as_posix()
        prod = _strip_rust_cfg_test(_lex_rust_strip(_read_text(rs_path), strip_strings=True))
        cache_statics = {m.group(1) for m in _STATIC_ONCELOCK_DECL_RE.finditer(prod)}
        static_call_re = (
            re.compile(
                r"\b(?:" + "|".join(re.escape(n) for n in sorted(cache_statics)) + r")\s*\.\s*(?:get_or_init|set)\s*\("
            )
            if cache_statics
            else None
        )
        for sm in _STATIC_ITEM_RE.finditer(prod):
            semi = prod.find(";", sm.end())
            init_end = len(prod) if semi == -1 else semi
            for pm in _AS_PTR_INT_RE.finditer(prod, sm.end(), init_end):
                errors.append(
                    f"rust-safety[no-unowned-pyptr-cache] {rel}:{_line_of(prod, pm.start())}: "
                    f"unowned `.as_ptr()` integer cast stored in static initializer"
                )
        for fm in _FN_DEF_RE.finditer(prod):
            open_p = prod.find("(", fm.end())
            if open_p == -1:
                continue
            close_p = _skip_balanced(prod, open_p, "(", ")")
            if close_p == -1:
                continue
            open_b = prod.find("{", close_p + 1)
            semi = prod.find(";", close_p + 1)
            if open_b == -1 or (semi != -1 and semi < open_b):
                continue
            close_b = _skip_balanced(prod, open_b, "{", "}")
            if close_b == -1:
                continue
            sig = prod[close_p + 1 : open_b]
            body = prod[open_b + 1 : close_b]
            caches_ptr = bool(
                _ONCELOCK_USE_RE.search(body)
                or _STATIC_RET_RE.search(sig)
                or (static_call_re and static_call_re.search(body))
            )
            if not caches_ptr:
                continue
            flagged_offs: set[int] = set()
            for pm in _AS_PTR_INT_RE.finditer(body):
                flagged_offs.add(pm.start())
                ln = _line_of(prod, open_b + 1 + pm.start())
                errors.append(
                    f"rust-safety[no-unowned-pyptr-cache] {rel}:{ln}: "
                    f"unowned `.as_ptr()` integer cast stored into static/OnceLock cache"
                )
            params_text = prod[open_p + 1 : close_p]
            raw_pyptr_vars = {pm.group(1) for pm in _RAW_PYPTR_PARAM_RE.finditer(params_text)}
            for lm in _LET_RAW_PYPTR_RE.finditer(body):
                raw_pyptr_vars.add(lm.group(1))
            for rvar in sorted(raw_pyptr_vars):
                cast_re = re.compile(rf"\b{re.escape(rvar)}\s*(?:as\s+(?:usize|u64|isize)\b|\.\s*addr\s*\(\s*\))")
                for cm in cast_re.finditer(body):
                    if cm.start() not in flagged_offs:
                        flagged_offs.add(cm.start())
                        ln = _line_of(prod, open_b + 1 + cm.start())
                        errors.append(
                            f"rust-safety[no-unowned-pyptr-cache] {rel}:{ln}: "
                            f"unowned raw PyObject pointer `{rvar}` cast into static/OnceLock cache"
                        )
            for lm in _LET_AS_PTR_RE.finditer(body):
                var = re.escape(lm.group(1))
                cast_re = re.compile(rf"\b{var}\s*(?:as\s+(?:usize|u64|isize)\b|\.\s*addr\s*\(\s*\))")
                for cm in cast_re.finditer(body, lm.end()):
                    if cm.start() not in flagged_offs:
                        ln = _line_of(prod, open_b + 1 + cm.start())
                        errors.append(
                            f"rust-safety[no-unowned-pyptr-cache] {rel}:{ln}: "
                            f"unowned `.as_ptr()` alias `{lm.group(1)}` cast into static/OnceLock cache"
                        )

    # Trap 14: Ban hardcoded literal `guards_in_loop: 0` in exported inspect/lift results.
    for rs_path in _iter_files_under(v16_py_src, (".rs",)):
        rel = rs_path.relative_to(root).as_posix()
        raw = _read_text(rs_path)
        no_comments = _lex_rust_strip(raw, strip_strings=False)
        prod = _strip_rust_cfg_test(_lex_rust_strip(raw, strip_strings=True))
        for m in _GUARDS_IN_LOOP_ZERO_RE.finditer(prod):
            span = _find_enclosing_brace_span(prod, m.start())
            if span is not None:
                open_b, close_b = span
                prefix = prod[max(0, open_b - 32) : open_b]
                struct_body = prod[open_b + 1 : close_b]
                if "InspectSnapshot" in prefix and _COMPILED_FALSE_RE.search(struct_body):
                    continue
            errors.append(
                f"rust-safety[no-hardcoded-zero-telemetry] {rel}:{_line_of(prod, m.start())}: "
                f"hardcoded literal `guards_in_loop: 0` in lift/inspect result"
            )
        for m in _LET_IMMUT_GUARDS_ZERO_RE.finditer(prod):
            errors.append(
                f"rust-safety[no-hardcoded-zero-telemetry] {rel}:{_line_of(prod, m.start())}: "
                f"immutable zero binding for `guards_in_loop` (count real loop guards)"
            )
        for m in _GUARDS_IN_LOOP_SET_ITEM_ZERO_RE.finditer(_strip_rust_cfg_test(no_comments)):
            errors.append(
                f"rust-safety[no-hardcoded-zero-telemetry] {rel}:{_line_of(no_comments, m.start())}: "
                f"hardcoded literal 0 exported for `guards_in_loop`"
            )

    # Trap 16: Ban mimalloc, z3-sys/llvm-sys/inkwell, and disk `.v16cache` in Cargo/Rust runtime.
    for cargo_path in cargo_files:
        rel = cargo_path.relative_to(root).as_posix()
        clean_toml = _strip_toml_comments(_read_text(cargo_path))
        for label, pat in _BANNED_RUNTIME_DEP_PATTERNS:
            for m in pat.finditer(clean_toml):
                errors.append(
                    f"rust-safety[no-banned-runtime-deps] {rel}:{_line_of(clean_toml, m.start())}: "
                    f"{label} is banned in Cargo manifests"
                )
    for crate_entry in sorted(crates_dir.iterdir()) if crates_dir.is_dir() else ():
        src_dir = crate_entry / "src"
        for rs_path in _iter_files_under(src_dir, (".rs",)):
            rel = rs_path.relative_to(root).as_posix()
            no_comments = _lex_rust_strip(_read_text(rs_path), strip_strings=False)
            for label, pat in _BANNED_RUNTIME_DEP_PATTERNS:
                for m in pat.finditer(no_comments):
                    errors.append(
                        f"rust-safety[no-banned-runtime-deps] {rel}:{_line_of(no_comments, m.start())}: "
                        f"{label} is banned in Rust runtime code"
                    )

    return errors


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
            r = sloc["rust_sloc"]
            print(f"Core Engine SLOC (Rust + C11 island): {t['code']} code / {t['total']} total ({t['files']} files)")
            print(f"  rust_sloc   : {r['code']:6d} code / {r['total']:6d} total ({r['files']} files)")
            for sub, s in sloc["subsystems"].items():
                print(f"  {sub:12s}: {s['code']:6d} code / {s['total']:6d} total ({s['files']} files)")
            for crate, cs in r["crates"].items():
                label = f"rust:{crate}"
                print(f"  {label:12s}: {cs['code']:6d} code / {cs['total']:6d} total ({cs['files']} files)")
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
    errors.extend(check_rust_safety_traps(root, ratchet))
    errors.extend(check_strict_native_witness_tests(root, files))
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
        r = sloc["rust_sloc"]
        print(
            f"repo_guard: ok={report['ok']} errors={len(errors)} warnings={len(warnings)} "
            f"core_sloc={t['code']} rust_sloc={r['code']} ({t['files']} files) "
            f"bare_af={af_count} import_pass={ie_count}"
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
