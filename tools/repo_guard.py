# SPDX-License-Identifier: MIT
"""Offline governance, SLOC, lockfile, witness, size-trigger, and monotonic diff gate."""

from __future__ import annotations

import gc
import marshal
import math
import os
import re
import sys
from functools import lru_cache

REPO_PFX = ("crates/", "python/", "bench/", "tests/", "tools/", "docs/", "conformance/", ".github/")
CITED_EXT = (".rs", ".c", ".h", ".py", ".toml", ".yml", ".yaml", ".md", ".json")
SKIP_DIRS = frozenset({".git", ".venv", ".venv-ft", "node_modules", "__pycache__"})
ROOT_SKIP_DIRS = frozenset({"build", "target", "dist"})
SKIP_EXT = (".pyc", ".so", ".dylib", ".pyd", ".o")
ENG_PFX = ("python/", "crates/")
ENG_EXACT = frozenset({"pyproject.toml", "uv.lock", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"})
RUST_EXACT = frozenset({"Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "clippy.toml", "policy.toml", "rustfmt.toml"})
BANNED_CARGO = frozenset({
    "llvm-sys", "inkwell", "cranelift-codegen", "cranelift-jit",
    "cranelift-frontend", "z3-sys", "mimalloc", "jit-allocator2",
})
BANNED_UV = frozenset({"nanobind", "scikit-build-core"})
LEGACY_WITNESS = frozenset({
    "tests/test_v16.py", "tests/test_anticheat.py",
    "tests/test_formal_soundness.py", "tests/test_wheel_compat.py",
})
LEGACY_UNSCHEDULED_TESTS = frozenset({
    # Triage (497e81c): 5/8 pass; 3 fail on deleted cwheel_probe, retired_units_pending, 1-call warmup.
    "tests/test_315t_reclaim_stress.py",
    # Triage (497e81c): 17/30 pass; 13 fail/error incl. live math.__class__ bug (L866), cpp/ refs, pending PR #171.
    "tests/test_v16.py",
    # Triage (497e81c): dead C++-era file (top-level import cwheel_probe); deletion awaits [test-integrity] retirement rule.
    "tests/test_wheel_compat.py",
})
WITNESS_KEYS = ("native_ok_returns", "stock_fallbacks", "deopt_exits")
LINT_RANK = {"allow": 0, "warn": 1, "deny": 2, "forbid": 3}
DEF_RUST_GLOBS = ("crates/*/src/**/*.rs", "crates/*/c_island/**/*.c", "crates/*/c_island/**/*.h")
PROTECTED = {
    ".agentic-review.md": "[charter]",
    "AGENTS.md": "[charter]",
    "CLAUDE.md": "[charter]",
    "Cargo.toml": "[lints]",
    "clippy.toml": "[lints]",
    ".clippy.toml": "[lints]",
    "rustfmt.toml": "[rustfmt]",
    ".rustfmt.toml": "[rustfmt]",
    "policy.toml": "[trusted-files]",
    "tests/_witness.py": "[witness]",
    "tests/test_protocol_parity.py": "[trusted-files]",
    "crates/v16-macros/tests/governance.rs": "[governance]",
    "tools/repo_guard.py": "[governance]",
    "bench/ratchet.json": "[ratchet]",
}
CHARTER_REQUIRED_SECTIONS: dict[str, tuple[str, ...]] = {
    "AGENTS.md": ("## Architectural Sovereignty", "## Iron Laws", "## Local Gates"),
    ".agentic-review.md": ("## Audit Checklist", "## Independent Review Cadence"),
}
CHARTER_REQUIRED_ANCHORS: dict[str, tuple[str, ...]] = {
    "AGENTS.md": (
        "Reject LLVM",
        "native_ok_returns",
        "stock_fallbacks",
        "deopt_exits",
        "PR-only workflow",
        "tools/gate.py",
    ),
    ".agentic-review.md": (
        "native_ok_returns",
        "stock_fallbacks",
        "deopt_exits",
        "GRANDFATHERED_PARTIAL",
        "trusted-bench-governance",
        "forbid(unsafe_code)",
        "PrimOp <= 32",
        "ValType <= 8",
    ),
}
_GLOB_RE = re.compile(r"\*\*/|\*\*|\*|\?|.")
_SLOC_RE = re.compile(r'//[^\n]*|/\*|\*/|r(#*)"[\s\S]*?"\1|"(?:\\.|[^"\\])*"')
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
MAX_RUST_TEST_NAME = 40
MAX_PY_TEST_NAME = 44
_BANNED_TEST_NAME_RE = re.compile(
    r"_and_.*_and_"
    r"|^(?:test_)?adversarial_catches_"
    r"|(?:^|_)review.*_p[^_]*(?:_|$)"
    r"|(?:^|_)addendum.*_bug[^_]*(?:_|$)",
    re.IGNORECASE,
)
_RUST_FN_SIG_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?"
    r"(?:(?:default|const|async|unsafe)\s+)*"
    r'(?:extern\s+(?:"[^"]*"\s+)?)?'
    r"fn\s+(?:r#)?([^\W0-9][^\s(<{;:,]*)"
)
_RUST_MOD_SIG_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?"
    r"(?:unsafe\s+)?"
    r"mod\s+(?:r#)?[^\W0-9][^\s{;]*\s*\{"
)
SLOC_COUNCIL_KEYS = frozenset({"max_core_sloc", "max_stdlib_sloc"})
CORE_MODULES = (
    "v16-codepool",
    "v16-macros",
    "v16-ir",
    "v16-codegen",
    "v16-py/rust",
    "v16-py/c_island",
)
ALL_MODULES = CORE_MODULES + ("stdlib_math",)
ALLOWED_C_ISLAND_FILES = frozenset({"v16_py_island.h", "py315.c"})
GRANDFATHERED_PUBLIC_C_HELPERS = frozenset({
    "append_dict_values",
    "box_deopt_slot",
    "box_hot_scalar",
    "box_hot_tuple",
    "current_tstate",
    "dict_watcher_trampoline",
    "func_watcher_trampoline",
    "hot_slot_idx",
    "map_binop",
    "set_op",
    "trampoline_wide",
    "unbox_bigint_slow",
    "v16_abi_layout_hash",
    "v16_dict_key_ascii",
    "v16_enter_fast",
    "v16_fn_set_vectorcall",
    "v16_fn_stock_vectorcall",
    "v16_hot_bump",
    "v16_hot_epoch",
    "v16_hot_init",
    "v16_register_watchers",
    "v16_unbox_scalar",
    "vectorcall_trampoline",
})
_C_INTERNAL_MARKERS = (
    "->ob_",
    "->ma_",
    "->co_",
    "->func_",
    "->vectorcall",
    "->eval_breaker",
    "->instr_ptr",
    "->interp",
    "->m_ml",
)
_PY_INTERNAL_USE_RE = re.compile(
    r"(?<![A-Za-z0-9_])_Py[A-Za-z0-9_]*\s*[\(\[\*]"
    r"|sizeof\s*\(\s*_Py[A-Za-z0-9_]*\s*\)"
    r"|(?<![A-Za-z0-9_])DK_(?:IS_|ENTRIES|MASK|LOG_SIZE|SIZE|IXSIZE|REFCOUNT|KEYS_)[A-Z0-9_]*"
    r"|(?<![A-Za-z0-9_])PY_GIL_DISABLED(?![A-Za-z0-9_])"
)
_INERT_MOD_ATTRS = frozenset({"allow", "expect", "warn", "deny", "forbid", "doc"})
_RUST_MOD_HDR_RE = re.compile(
    r"^(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(?:r#)?[A-Za-z_][A-Za-z0-9_]*\s*$"
)
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_OUTCOME_KEYS = frozenset({"metric", "target", "witness"})


@lru_cache(maxsize=None)
def _globs(pats: tuple[str, ...]) -> re.Pattern[str] | None:
    if not pats:
        return None
    tr = {"**/": r"(?:[\s\S]*/)?", "**": r"[\s\S]*", "*": r"[^/]*", "?": r"[^/]"}
    parts = [_GLOB_RE.sub(lambda m: tr.get(m.group(0), re.escape(m.group(0))), p.replace("\\", "/")) for p in pats]
    return re.compile(rf"\A(?:{'|'.join(parts)})\Z")


def _scan_files(root: str) -> tuple[list[str], dict[str, int]]:
    out, sizes, stack = [], {}, [(root, "")]
    while stack:
        dp, rd = stack.pop()
        pfx = f"{rd}/" if rd else ""
        with os.scandir(dp) as it:
            for e in it:
                nm = e.name
                if e.is_symlink():
                    continue
                if e.is_dir(follow_symlinks=False):
                    in_src_tree = rd.startswith(("crates", "tests", "python", "tools"))
                    skip_gen = (not in_src_tree) and (nm in ROOT_SKIP_DIRS or nm.startswith("build-"))
                    if nm not in SKIP_DIRS and not skip_gen and not nm.endswith(".egg-info") and not (rd == "bench" and nm == "results"):
                        stack.append((e.path, pfx + nm))
                elif nm != ".DS_Store" and not nm.endswith(SKIP_EXT):
                    rel = pfx + nm
                    out.append(rel)
                    sizes[rel] = e.stat(follow_symlinks=False).st_size
    out.sort()
    return out, sizes


def _read(root: str, rel: str, cache: dict[str, str]) -> str:
    if (txt := cache.get(rel)) is None:
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
            txt = cache[rel] = fh.read()
    return txt


def _strip_comments(text: str, nested: bool = False) -> str:
    out, pos, depth = [], 0, 0
    for m in _SLOC_RE.finditer(text):
        tok = m.group(0)
        if depth == 0:
            out.append(text[pos : m.start()])
            if tok == "/*":
                depth = 1
            elif not tok.startswith("//"):
                out.append(tok)
        else:
            out.append("\n" * text[pos : m.start()].count("\n"))
            depth += 1 if (nested and tok == "/*") else (-1 if tok == "*/" else 0)
            if tok not in ("/*", "*/"):
                out.append("\n" * tok.count("\n"))
        pos = m.end()
    out.append("\n" * text[pos:].count("\n") if depth else text[pos:])
    return "".join(out)


def compute_sloc(root: str, files: list[str], policy: dict, cache: dict[str, str], stripped: dict[str, str]) -> dict:
    cfg = policy.get("code", {})
    c_re = _globs(tuple(cfg.get("core", ())))
    std_re = _globs(tuple(cfg.get("subsystems", {}).get("stdlib", ())))
    r_re = _globs(tuple(cfg.get("rust", cfg.get("core", DEF_RUST_GLOBS))))
    e_re = _globs(tuple(cfg.get("exclude", ())))
    s_res = {k: _globs(tuple(v)) for k, v in cfg.get("subsystems", {}).items()}
    by_sub = {k: {"files": 0, "code": 0, "total": 0} for k in s_res}
    tot, rst, std, crates = (
        {"files": 0, "code": 0, "total": 0},
        {"files": 0, "code": 0, "total": 0},
        {"files": 0, "code": 0, "total": 0},
        {},
    )
    excl_core, excl_std, c_island_code = 0, 0, 0
    parse_errs: list[str] = []
    for rel in files:
        if e_re and e_re.match(rel):
            continue
        is_std = bool(std_re and std_re.match(rel))
        ic = bool(c_re and c_re.match(rel)) and not is_std
        ir = bool(r_re and r_re.match(rel)) and not is_std
        if not (is_std or ic or ir):
            continue
        txt = _read(root, rel, cache)
        clean_all = stripped[rel] = (
            _strip_c_comments_only(txt) if rel.endswith((".c", ".h")) else _strip_comments(txt, rel.endswith(".rs"))
        )
        phys = len(txt.splitlines())
        excl = 0
        if rel.endswith(".rs"):
            _, nocmt, unclosed = _lex_rust_checked(txt)
            if unclosed is not None:
                parse_errs.append(f"anti-magic[sloc-parse] {rel}: {unclosed}")
            code = sum(1 for ln in nocmt.splitlines() if ln.strip())
        else:
            code = sum(1 for ln in clean_all.splitlines() if ln.strip())
        if is_std:
            std["files"] += 1
            std["code"] += code
            std["total"] += phys
            excl_std += excl
            continue
        if ic:
            excl_core += excl
            if rel.startswith("crates/v16-py/c_island/"):
                c_island_code += code
        dst = ([tot] + [by_sub[k] for k, rx in s_res.items() if rx and rx.match(rel)]) if ic else []
        if ir:
            cr = rel.split("/")[1] if rel.startswith("crates/") and "/" in rel[7:] else "root"
            dst.extend((rst, crates.setdefault(cr, {"files": 0, "code": 0, "total": 0})))
        for b in dst:
            b["files"] += 1
            b["code"] += code
            b["total"] += phys
    has_gov_rs = os.path.isfile(os.path.join(root, "crates/v16-macros/tests/governance.rs")) and os.path.isfile(
        os.path.join(root, "crates/v16-macros/Cargo.toml")
    )
    return {
        "total": tot,
        "stdlib_sloc": std,
        "rust_sloc": {**rst, "crates": dict(sorted(crates.items()))},
        "subsystems": by_sub,
        "excluded_test_code": excl_core,
        "excluded_stdlib_test_code": excl_std,
        "c_island_code": c_island_code,
        "parse_errors": parse_errs,
        "rust_cfg_test_authority": "crates/v16-macros/tests/governance.rs" if has_gov_rs else None,
    }


def _is_exact_int(val: object) -> bool:
    return type(val) is int


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _nonempty_str(val: object) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _nonempty_str_or_list(val: object) -> bool:
    return _nonempty_str(val) or (
        isinstance(val, list) and bool(val) and all(_nonempty_str(x) for x in val)
    )


def _json_loads_strict(text: str):
    import json

    def _no_dups(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, val in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k!r}")
            out[k] = val
        return out

    return json.loads(text, object_pairs_hook=_no_dups)


def _strip_c_comments_only(src: str) -> str:
    """Strip C // and /* */ comments while respecting both \"...\" and '...' literals."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src[i : i + 2] == "//":
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src[i : i + 2] == "/*":
            j = src.find("*/", i + 2)
            seg = src[i:] if j < 0 else src[i:j]
            out.append(" " + "\n" * seg.count("\n"))
            i = n if j < 0 else j + 2
        elif c in ('"', "'"):
            q = c
            start = i
            i += 1
            while i < n and src[i] != q:
                i += 2 if src[i] == "\\" and i + 1 < n else 1
            i = min(n, i + 1)
            out.append(src[start:i])
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _strip_c_comments_and_literals(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src[i : i + 2] == "//":
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src[i : i + 2] == "/*":
            j = src.find("*/", i + 2)
            seg = src[i:] if j < 0 else src[i:j]
            out.append(" " + "\n" * seg.count("\n"))
            i = n if j < 0 else j + 2
        elif c in ('"', "'"):
            q = c
            lit_start = i
            out.append(q)
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    if src[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            # Preserve exact "C" only right after `extern ` so extern "C" passes while "C++" fails.
            if q == '"' and src[lit_start : min(n, i + 1)] == '"C"':
                pre = "".join(out[:-1]).rstrip()
                if pre.endswith("extern") and (
                    len(pre) == 6 or not (pre[-7].isalnum() or pre[-7] == "_")
                ):
                    out.append("C")
            if i < n:
                out.append(q)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _audit_c_island_header_bodies(src: str, rel: str) -> list[str]:
    joined = src.replace("\\\r\n", " ").replace("\\\n", " ")
    clean = _strip_c_comments_and_literals(joined)
    errs: list[str] = []
    for idx, line in enumerate(clean.splitlines(), 1):
        s = line.lstrip()
        if not s.startswith("#"):
            continue
        rest = s[1:].lstrip()
        if not rest.startswith("define") or len(rest) == 6 or not rest[6].isspace():
            continue
        body = rest[6:].lstrip()
        is_fn_like = "(" in body and not any(ch.isspace() for ch in body.split("(", 1)[0])
        has_stmt_expr = "({" in body or "{" in body
        has_code_stmt = is_fn_like and (
            ";" in body or bool(re.search(r"\b(?:return|if|while|for|switch|do)\b", body))
        )
        if has_stmt_expr or has_code_stmt:
            errs.append(f"c-island[header-body]: {rel}:{idx}: macro code body forbidden in header")
    cur: list[str] = []
    depth = 0
    for line in clean.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for ch in line + "\n":
            if ch == "{":
                if depth == 0:
                    decl = "".join(cur).strip()
                    if not decl:
                        errs.append(
                            f"c-island[header-body]: {rel}: K&R or bare function body forbidden in header"
                        )
                        depth = 1
                    elif decl != 'extern "C"':
                        if decl.startswith("extern "):
                            errs.append(
                                f'c-island[header-body]: {rel}: only extern "C" linkage block allowed: {decl}'
                            )
                        elif "(" in decl:
                            errs.append(
                                f"c-island[header-body]: {rel}: function body forbidden in header: {decl}"
                            )
                        depth = 1
                    cur.clear()
                    continue
                depth += 1
                cur.clear()
            elif ch == "}":
                depth = max(0, depth - 1)
                if depth == 0:
                    cur.clear()
            elif ch == ";" and depth == 0:
                cur.clear()
            elif depth == 0:
                cur.append(ch)
    return errs


def _audit_public_c_helpers(src: str, rel: str) -> list[str]:
    raw = _strip_c_comments_and_literals(src.replace("\\\r\n", "").replace("\\\n", ""))
    clean = "\n".join("" if ln.lstrip().startswith("#") else ln for ln in raw.splitlines())
    errs: list[str] = []
    funcs: list[tuple[str, bool, str]] = []
    defined: set[str] = set()
    i, depth, stmt_start, n = 0, 0, 0, len(clean)
    while i < n:
        ch = clean[i]
        if ch == "{":
            if depth == 0:
                hdr = clean[stmt_start:i].strip()
                j, bd = i + 1, 1
                while j < n and bd > 0:
                    if clean[j] == "{":
                        bd += 1
                    elif clean[j] == "}":
                        bd -= 1
                    j += 1
                if not hdr:
                    errs.append(
                        f"c-island[public-api-in-c]: {rel}: K&R or bare function body forbidden"
                    )
                elif "(" in hdr and "=" not in hdr.split("(", 1)[0] and not hdr.lstrip().startswith("typedef"):
                    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", hdr.split("(", 1)[0])
                    if toks:
                        name = toks[-1]
                        body = clean[i + 1 : max(i + 1, j - 1)]
                        funcs.append((name, "static" in toks[:-1], body))
                        defined.add(name)
                i = stmt_start = j
                continue
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == ";" and depth == 0:
            stmt_start = i + 1
        i += 1
    direct: dict[str, bool] = {}
    is_static: dict[str, bool] = {}
    calls: dict[str, set[str]] = {}
    for name, fn_static, body in funcs:
        uses_internal = bool(_PY_INTERNAL_USE_RE.search(body)) or any(
            m in body for m in _C_INTERNAL_MARKERS
        )
        direct[name] = direct.get(name, False) or uses_internal
        is_static[name] = is_static.get(name, True) and fn_static
        callees = {c for c in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", body) if c in defined and c != name}
        calls.setdefault(name, set()).update(callees)
    # Pass 1: exported or static function transitively calling a private-ABI helper.
    priv = {name for name, ok in direct.items() if ok}
    changed = True
    while changed:
        changed = False
        for name, callees in calls.items():
            if name not in priv and callees & priv:
                priv.add(name)
                changed = True
    # Pass 2: static helpers called by private-ABI code (never uncalled or public-only).
    static_ok: set[str] = set()
    changed = True
    while changed:
        changed = False
        allowed = priv | static_ok
        for caller in allowed:
            for callee in calls.get(caller, ()):
                if is_static.get(callee, False) and callee not in allowed:
                    static_ok.add(callee)
                    changed = True
    allowed_all = priv | static_ok
    for name, _, _ in funcs:
        if name not in allowed_all and name not in GRANDFATHERED_PUBLIC_C_HELPERS:
            errs.append(
                f"c-island[public-api-in-c]: {rel}: `{name}` uses only public API; implement in Rust via pyo3-ffi"
            )
    return errs


def check_c_island_layout(root: str) -> list[str]:
    errs: list[str] = []
    crates_dir = os.path.join(root, "crates")
    if not os.path.isdir(crates_dir):
        return errs
    for cname in sorted(os.listdir(crates_dir)):
        cdir = os.path.join(crates_dir, cname, "c_island")
        if not os.path.lexists(cdir):
            continue
        rel_dir = f"crates/{cname}/c_island"
        if cname != "v16-py":
            errs.append(f"c-island[whitelist]: unexpected {rel_dir}/")
            continue
        if os.path.islink(cdir) or not os.path.isdir(cdir):
            errs.append(f"c-island[whitelist]: {rel_dir} must be a real directory")
            continue
        seen: set[str] = set()
        for entry in sorted(os.listdir(cdir)):
            full = os.path.join(cdir, entry)
            rel = f"{rel_dir}/{entry}"
            if os.path.islink(full) or not os.path.isfile(full):
                errs.append(f"c-island[whitelist]: {rel}: symlinks and subdirectories forbidden")
                continue
            if entry not in ALLOWED_C_ISLAND_FILES:
                errs.append(
                    f"c-island[whitelist]: {rel}: unexpected file (allowed: {sorted(ALLOWED_C_ISLAND_FILES)})"
                )
                continue
            seen.add(entry)
            with open(full, encoding="utf-8", errors="replace") as f:
                src = f.read()
            if entry == "v16_py_island.h":
                errs.extend(_audit_c_island_header_bodies(src, rel))
            else:
                errs.extend(_audit_public_c_helpers(src, rel))
        for req in sorted(ALLOWED_C_ISLAND_FILES - seen):
            errs.append(f"c-island[whitelist]: missing required file {rel_dir}/{req}")
    return errs


def _audit_c_island_tree(git_dir: str, rev: str) -> tuple[list[str], int | None]:
    import subprocess

    proc = subprocess.run(
        ["git", "-C", git_dir, "ls-tree", "-r", "-z", rev, "--", "crates"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return [f"c-island[whitelist]: git ls-tree failed for {rev[:12]}"], None
    errs: list[str] = []
    found_v16_py = False
    seen: set[str] = set()
    c_lines = 0
    for rec in proc.stdout.split(b"\0"):
        if not rec:
            continue
        meta, raw_path = rec.split(b"\t", 1)
        mode = meta.split(b" ", 1)[0].decode("ascii", "replace")
        rel = raw_path.decode("utf-8", "replace")
        parts = rel.split("/")
        if len(parts) < 3 or parts[0] != "crates" or parts[2] != "c_island":
            continue
        if parts[1] != "v16-py":
            errs.append(f"c-island[whitelist]: unexpected {rel}")
            continue
        found_v16_py = True
        if len(parts) != 4:
            errs.append(f"c-island[whitelist]: {rel}: subdirectories forbidden")
            continue
        fname = parts[3]
        if mode == "120000":
            errs.append(f"c-island[whitelist]: {rel}: symlinks forbidden")
            continue
        if fname not in ALLOWED_C_ISLAND_FILES:
            errs.append(
                f"c-island[whitelist]: {rel}: unexpected file (allowed: {sorted(ALLOWED_C_ISLAND_FILES)})"
            )
            continue
        seen.add(fname)
        src = _git_show(git_dir, rev, rel)
        c_lines += sum(1 for ln in _strip_c_comments_only(src).splitlines() if ln.strip())
        if fname == "v16_py_island.h":
            errs.extend(_audit_c_island_header_bodies(src, rel))
        else:
            errs.extend(_audit_public_c_helpers(src, rel))
    if found_v16_py:
        for req in sorted(ALLOWED_C_ISLAND_FILES - seen):
            errs.append(f"c-island[whitelist]: missing required file crates/v16-py/c_island/{req}")
        return errs, c_lines
    return errs, None


def _is_git_ancestor(git_dir: str, anc: str, desc: str) -> bool:
    import subprocess

    proc = subprocess.run(
        ["git", "-C", git_dir, "merge-base", "--is-ancestor", anc, desc],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _rust_prod_code_lines(src: str, rel: str) -> tuple[int, str | None]:
    clean, nocmt, unclosed = _lex_rust_checked(src)
    if unclosed is not None:
        return 0, f"anti-magic[sloc-parse] {rel}: {unclosed}"
    lines = nocmt.splitlines()
    excl_lines: set[int] = set()
    attrs = list(_iter_rust_attrs(clean, inner=False))
    attr_by_start = {a[0]: i for i, a in enumerate(attrs)}
    paren_d, bracket_d = 0, 0
    brace_stack: list[bool] = []
    hdr_buf: list[str] = []
    i, n = 0, len(clean)
    # Build contiguous outer attribute groups and exclude only #[cfg(test)] mod items at module scope.
    group_end_at: dict[int, tuple[int, int, bool]] = {}
    idx_a = 0
    while idx_a < len(attrs):
        g_start = attrs[idx_a][0]
        g_end = attrs[idx_a][1]
        bodies = [attrs[idx_a][4].strip()]
        idx_b = idx_a + 1
        while idx_b < len(attrs) and not clean[g_end : attrs[idx_b][0]].strip():
            g_end = attrs[idx_b][1]
            bodies.append(attrs[idx_b][4].strip())
            idx_b += 1
        def _attr_is_inert(body_txt: str) -> bool:
            s = body_txt.strip()
            if s.replace(" ", "").replace("\t", "").replace("\n", "") == "cfg(test)":
                return True
            if s.startswith(("r#", "::")):
                return False
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(.*)$", s, re.S)
            if m is None or m.group(1) not in _INERT_MOD_ATTRS:
                return False
            tail = m.group(2).lstrip()
            return tail == "" or tail[0] in ("(", "=")

        has_cfg_test = any(b.replace(" ", "").replace("\t", "").replace("\n", "") == "cfg(test)" for b in bodies)
        all_inert = all(_attr_is_inert(b) for b in bodies)
        group_end_at[g_start] = (g_end, idx_b, has_cfg_test and all_inert)
        idx_a = idx_b
    pending_cfg_test_start: int | None = None
    while i < n:
        if i in attr_by_start:
            g_end, _next_idx, is_cfg_test = group_end_at.get(i, (attrs[attr_by_start[i]][1], 0, False))
            if paren_d == 0 and bracket_d == 0 and not brace_stack and is_cfg_test:
                pending_cfg_test_start = i
            i = g_end
            continue
        ch = clean[i]
        if ch == "(":
            paren_d += 1
        elif ch == ")":
            paren_d = max(0, paren_d - 1)
        elif ch == "[":
            bracket_d += 1
        elif ch == "]":
            bracket_d = max(0, bracket_d - 1)
        elif ch == ";":
            if paren_d == 0 and bracket_d == 0:
                hdr_buf.clear()
                pending_cfg_test_start = None
        elif ch == "{":
            if paren_d == 0 and bracket_d == 0 and not brace_stack:
                hdr = "".join(hdr_buf).strip()
                is_mod = bool(_RUST_MOD_HDR_RE.match(hdr))
                if is_mod and pending_cfg_test_start is not None:
                    bclose = _rust_brace_close(clean, i)
                    if bclose >= n:
                        return 0, f"anti-magic[sloc-parse] {rel}: unclosed brace in #[cfg(test)] mod"
                    ln_s = clean.count("\n", 0, pending_cfg_test_start) + 1
                    ln_e = clean.count("\n", 0, bclose) + 1
                    excl_lines.update(range(ln_s, ln_e + 1))
                    hdr_buf.clear()
                    pending_cfg_test_start = None
                    i = bclose + 1
                    continue
                brace_stack.append(is_mod)
            else:
                brace_stack.append(False)
            hdr_buf.clear()
            pending_cfg_test_start = None
        elif ch == "}":
            if brace_stack:
                brace_stack.pop()
            if paren_d == 0 and bracket_d == 0:
                hdr_buf.clear()
                pending_cfg_test_start = None
        elif paren_d == 0 and bracket_d == 0 and not brace_stack:
            hdr_buf.append(ch)
        i += 1
    if brace_stack:
        return 0, f"anti-magic[sloc-parse] {rel}: unclosed brace at EOF"
    return sum(1 for ln_no, ln in enumerate(lines, 1) if ln_no not in excl_lines and ln.strip()), None


def _measure_module_sloc_from_git(git_dir: str, rev: str) -> tuple[dict[str, int], list[str]]:
    import subprocess

    proc = subprocess.run(
        ["git", "-C", git_dir, "ls-tree", "-r", "-z", rev, "--", "crates"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return {}, [f"[ratchet] git ls-tree failed for {rev[:12]}"]
    mods = {m: 0 for m in ALL_MODULES}
    errs: list[str] = []
    for rec in proc.stdout.split(b"\0"):
        if not rec:
            continue
        _meta, raw_path = rec.split(b"\t", 1)
        rel = raw_path.decode("utf-8", "replace")
        parts = rel.split("/")
        if len(parts) < 4 or parts[0] != "crates":
            continue
        cname = parts[1]
        if parts[2] == "src" and rel.endswith(".rs"):
            count, err = _rust_prod_code_lines(_git_show(git_dir, rev, rel), rel)
            if err is not None:
                errs.append(err)
                continue
            tail = "/".join(parts[3:])
            if tail.startswith(("stdlib/", "stdlib_")):
                mods["stdlib_math"] += count
            else:
                key = "v16-py/rust" if cname == "v16-py" else cname
                if key in mods:
                    mods[key] += count
        elif cname == "v16-py" and parts[2] == "c_island" and len(parts) == 4 and parts[3] in ALLOWED_C_ISLAND_FILES:
            src = _git_show(git_dir, rev, rel)
            mods["v16-py/c_island"] += sum(1 for ln in _strip_c_comments_only(src).splitlines() if ln.strip())
    return mods, errs


def _validate_module_caps(caps: object, label: str = "module_caps") -> tuple[dict[str, int] | None, str | None]:
    if not isinstance(caps, dict):
        return None, f"{label} must be an object"
    got_keys = set(caps.keys())
    want_keys = set(ALL_MODULES)
    if got_keys != want_keys:
        return None, f"{label} keys mismatch: missing={sorted(want_keys - got_keys)} extra={sorted(got_keys - want_keys)}"
    out: dict[str, int] = {}
    for k in ALL_MODULES:
        v = caps[k]
        if not _is_exact_int(v) or v < 0:
            return None, f"{label}[{k}] invalid cap {v!r} (expected non-negative exact int)"
        out[k] = v
    return out, None


def _validate_ratchet_v2_schema(ratchet: dict) -> list[str]:
    errs: list[str] = []
    if ratchet.get("schema") != "v16.ratchet.v2":
        errs.append(f"[ratchet] expected schema='v16.ratchet.v2', got {ratchet.get('schema')!r}")
        return errs
    caps, err = _validate_module_caps(ratchet.get("module_caps"))
    if err is not None:
        errs.append(f"[ratchet] {err}")
        return errs
    assert caps is not None
    core_sum = sum(caps[m] for m in CORE_MODULES)
    std_cap = caps["stdlib_math"]
    if "max_core_sloc" in ratchet:
        mc = ratchet["max_core_sloc"]
        if not _is_exact_int(mc) or mc != core_sum:
            errs.append(f"[ratchet] max_core_sloc {mc!r} != derived sum(CORE) {core_sum}")
    if "max_stdlib_sloc" in ratchet:
        ms = ratchet["max_stdlib_sloc"]
        if not _is_exact_int(ms) or ms != std_cap:
            errs.append(f"[ratchet] max_stdlib_sloc {ms!r} != module_caps[stdlib_math] {std_cap}")
    if ratchet.get("sloc_council") is not None and not isinstance(ratchet.get("sloc_council"), dict):
        errs.append("[ratchet] sloc_council must be null or a Stage-1 Grant object")
    return errs


def _validate_sloc_grant(
    grant: object,
    base_caps: dict[str, int],
    *,
    non_gov_paths: list[str],
    paths_approved: bool,
    git_dir: str | None = None,
    mb: str | None = None,
) -> str | None:
    if non_gov_paths:
        return f"mixed with non-governance path(s): {non_gov_paths[0]}"
    if not isinstance(grant, dict):
        return "sloc_council Grant must be an object"
    if grant.get("stage") != 1:
        return f"sloc_council stage {grant.get('stage')!r} != 1"
    cpr = grant.get("consumer_pr")
    if not _is_exact_int(cpr) or cpr <= 0:
        return f"sloc_council consumer_pr {cpr!r} must be a positive exact int"
    base_sha = grant.get("base_sha")
    if not isinstance(base_sha, str) or not _HEX_SHA_RE.fullmatch(base_sha):
        return f"sloc_council base_sha {base_sha!r} must be lowercase hex SHA"
    if git_dir is not None and mb is not None and not _is_git_ancestor(git_dir, base_sha, mb):
        return f"sloc_council base_sha {base_sha!r} is not an ancestor of merge-base {mb[:12]}"
    changes = grant.get("changes")
    if not isinstance(changes, dict) or not changes:
        return "sloc_council changes must be a non-empty object"
    for mod, ch in changes.items():
        if mod not in ALL_MODULES:
            return f"sloc_council unknown module {mod!r}"
        if mod == "v16-py/c_island":
            return "sloc_council cannot raise v16-py/c_island (locked +0)"
        if not isinstance(ch, dict) or set(ch.keys()) != {"from", "to"}:
            return f"sloc_council changes[{mod}] must have exact keys {{from, to}}"
        c_from, c_to = ch["from"], ch["to"]
        if not (_is_exact_int(c_from) and _is_exact_int(c_to)) or c_from != base_caps[mod] or c_to <= c_from:
            return f"sloc_council changes[{mod}] bounds {c_from!r}->{c_to!r} do not match base {base_caps[mod]}"
    if not _nonempty_str_or_list(grant.get("buy_before_build_check")):
        return "sloc_council missing non-empty buy_before_build_check"
    outcomes = grant.get("expected_outcomes")
    if not isinstance(outcomes, list) or not outcomes:
        return "sloc_council expected_outcomes must be a non-empty list"
    seen_metrics: set[str] = set()
    for oc in outcomes:
        if not isinstance(oc, dict) or not _OUTCOME_KEYS.issubset(oc.keys()):
            return "sloc_council expected_outcomes entry missing metric/target/witness"
        if not all(_nonempty_str(oc.get(k)) for k in _OUTCOME_KEYS):
            return "sloc_council expected_outcomes fields must be non-empty strings"
        metric = oc["metric"].strip()
        if metric in seen_metrics:
            return f"sloc_council duplicate expected_outcomes metric {metric!r}"
        seen_metrics.add(metric)
    if grant.get("verdict") != "approved":
        return f"sloc_council verdict {grant.get('verdict')!r} != 'approved'"
    if not _nonempty_str(grant.get("rationale")):
        return "sloc_council missing non-empty rationale"
    if not _nonempty_str_or_list(grant.get("evidence")):
        return "sloc_council missing non-empty evidence"
    reviewers = grant.get("reviewers")
    if not isinstance(reviewers, list):
        return "sloc_council missing reviewers list"
    families: set[str] = set()
    for r in reviewers:
        if not isinstance(r, dict):
            return "sloc_council reviewer entry must be an object"
        fam = r.get("family")
        if not _nonempty_str(fam):
            return "sloc_council reviewer missing family"
        if not (_nonempty_str(r.get("model")) or _nonempty_str(r.get("id"))):
            return "sloc_council reviewer missing model/id"
        if r.get("verdict") != "approved":
            return f"sloc_council reviewer {fam!r} verdict {r.get('verdict')!r} != 'approved'"
        if not (_nonempty_str(r.get("receipt")) or _nonempty_str(r.get("head_sha"))):
            return f"sloc_council reviewer {fam!r} missing receipt/head_sha"
        families.add(fam.strip().lower())
    if len(families) < 2:
        return f"sloc_council requires >= 2 distinct reviewer families, got {len(families)}"
    if not paths_approved:
        return "missing trusted-bench-governance approval"
    return None


def _validate_grant_settlement(
    oj_caps: dict[str, int],
    nj: dict,
    nj_caps: dict[str, int],
    grant: dict,
    *,
    non_gov_paths: list[str],
    paths_approved: bool,
    git_dir: str | None = None,
    mb: str | None = None,
    consumer_merged_sha: str | None = None,
) -> str | None:
    if non_gov_paths:
        return f"settlement mixed with non-governance path(s): {non_gov_paths[0]}"
    if not paths_approved:
        return "settlement missing trusted-bench-governance approval"
    if nj.get("sloc_council") is not None:
        return "settlement must clear sloc_council to null"
    st = nj.get("settlement")
    if not isinstance(st, dict):
        return "settlement missing settlement record"
    if not _is_exact_int(st.get("consumer_pr")) or st.get("consumer_pr") != grant.get("consumer_pr"):
        return f"settlement consumer_pr {st.get('consumer_pr')!r} != {grant.get('consumer_pr')!r}"
    msha = st.get("merged_sha")
    if not isinstance(msha, str) or not _HEX_SHA_RE.fullmatch(msha):
        return f"settlement merged_sha {msha!r} must be lowercase hex SHA"
    if consumer_merged_sha is None:
        return f"settlement requires verified --consumer-merged-sha for consumer PR #{grant.get('consumer_pr')}"
    if consumer_merged_sha == "unmerged":
        return f"settlement consumer PR #{grant.get('consumer_pr')} is not merged"
    if not _HEX_SHA_RE.fullmatch(consumer_merged_sha):
        return f"settlement invalid --consumer-merged-sha {consumer_merged_sha!r}"
    measured: dict[str, int] | None = None
    mb_measured: dict[str, int] | None = None
    if git_dir is not None and mb is not None:
        import subprocess

        r_m = subprocess.run(
            ["git", "-C", git_dir, "rev-parse", "--verify", f"{msha}^{{commit}}"],
            capture_output=True, text=True, check=False,
        )
        r_c = subprocess.run(
            ["git", "-C", git_dir, "rev-parse", "--verify", f"{consumer_merged_sha}^{{commit}}"],
            capture_output=True, text=True, check=False,
        )
        if r_m.returncode != 0 or not r_m.stdout.strip():
            return f"settlement merged_sha {msha!r} not found in repository"
        if r_c.returncode != 0 or not r_c.stdout.strip():
            return f"settlement consumer merge commit {consumer_merged_sha!r} not found in repository"
        msha_full, c_full = r_m.stdout.strip(), r_c.stdout.strip()
        if msha_full != c_full:
            return (
                f"settlement merged_sha {msha_full[:12]} != verified consumer PR "
                f"#{grant.get('consumer_pr')} merge commit {c_full[:12]}"
            )
        if not _is_git_ancestor(git_dir, msha_full, mb):
            return f"settlement merged_sha {msha!r} is not an ancestor of merge-base {mb[:12]}"
        measured, m_errs = _measure_module_sloc_from_git(git_dir, msha_full)
        if m_errs:
            return f"settlement could not measure merged_sha {msha!r}: {m_errs[0]}"
        mb_measured, mb_errs = _measure_module_sloc_from_git(git_dir, mb)
        if mb_errs:
            return f"settlement could not measure merge-base {mb[:12]}: {mb_errs[0]}"
    changes = grant.get("changes", {})
    actual = st.get("actual_sloc")
    if not isinstance(actual, dict) or set(actual.keys()) != set(changes.keys()):
        return "settlement actual_sloc keys must match Grant changes"
    for mod, ch in changes.items():
        act = actual[mod]
        if not _is_exact_int(act) or act < 0 or act > ch["to"]:
            return f"settlement actual_sloc[{mod}] {act!r} out of range [0, {ch['to']}]"
        if measured is not None and act != measured[mod]:
            return (
                f"settlement actual_sloc[{mod}] {act} != git-measured {measured[mod]} at {msha[:12]}"
            )
        eff_actual = (
            min(measured[mod], mb_measured[mod])
            if measured is not None and mb_measured is not None
            else (measured[mod] if measured is not None else act)
        )
        want_cap = max(ch["from"], eff_actual)
        if nj_caps[mod] != want_cap:
            return f"settlement module_caps[{mod}] {nj_caps[mod]} != max(from, actual) {want_cap} (unused slack not burned)"
    for mod in ALL_MODULES:
        if mod not in changes and nj_caps[mod] > oj_caps[mod]:
            return f"settlement raised non-granted module {mod}: {oj_caps[mod]}->{nj_caps[mod]}"
    if git_dir is not None and measured is not None:
        import subprocess

        p_chk = subprocess.run(
            ["git", "-C", git_dir, "rev-parse", "--verify", f"{msha}^1"],
            capture_output=True,
            text=True,
            check=False,
        )
        if p_chk.returncode == 0 and p_chk.stdout.strip():
            par_sha = p_chk.stdout.strip()
            par_measured, par_errs = _measure_module_sloc_from_git(git_dir, par_sha)
            par_caps = oj_caps
            try:
                par_rj = _json_loads_strict(_git_show(git_dir, par_sha, "bench/ratchet.json"))
                if isinstance(par_rj, dict) and par_rj.get("schema") == "v16.ratchet.v2":
                    pc, pc_err = _validate_module_caps(par_rj.get("module_caps"), "parent module_caps")
                    if pc_err is None and pc is not None:
                        par_caps = pc
            except Exception:
                pass
            over_perm_at_merge = any(measured[m] > par_caps[m] for m in ALL_MODULES)
            if not par_errs and over_perm_at_merge:
                for mod in ALL_MODULES:
                    if mod not in changes and measured[mod] > par_measured[mod]:
                        return (
                            f"settlement merged_sha {msha[:12]} grew ungranted module {mod}: "
                            f"{par_measured[mod]}->{measured[mod]}"
                        )
    receipts = st.get("outcome_receipts")
    if not isinstance(receipts, list) or not receipts:
        return "settlement missing outcome_receipts"
    got_metrics: set[str] = set()
    for rc in receipts:
        if not isinstance(rc, dict) or not all(_nonempty_str(rc.get(k)) for k in ("metric", "actual", "evidence")):
            return "settlement outcome_receipts entry missing metric/actual/evidence"
        got_metrics.add(rc["metric"].strip())
    want_metrics = {oc["metric"].strip() for oc in grant.get("expected_outcomes", ())}
    if miss := sorted(want_metrics - got_metrics):
        return f"settlement outcome_receipts missing metrics: {miss}"
    return None


def _check_module_sloc_against_caps(
    head_module_sloc: dict[str, int],
    base_caps: dict[str, int],
    grant: dict | None,
    *,
    pr_number: int | None,
    council_outcome_approved: bool,
    base_module_sloc: dict[str, int] | None = None,
) -> list[str]:
    errs: list[str] = []
    if set(head_module_sloc.keys()) != set(ALL_MODULES):
        missing = sorted(set(ALL_MODULES) - set(head_module_sloc.keys()))
        extra = sorted(set(head_module_sloc.keys()) - set(ALL_MODULES))
        return [f"[ratchet] head_module_sloc keys mismatch (missing={missing}, extra={extra})"]
    for mod, used in sorted(head_module_sloc.items()):
        if not _is_exact_int(used) or used < 0:
            errs.append(f"[ratchet] invalid head_module_sloc[{mod}]: {used!r}")
    if errs:
        return errs
    over_perm = [mod for mod in sorted(ALL_MODULES) if head_module_sloc[mod] > base_caps[mod]]
    for mod in over_perm:
        used, cap = head_module_sloc[mod], base_caps[mod]
        if not isinstance(grant, dict):
            errs.append(f"[ratchet] module {mod} ({used}) > module_caps[{mod}] ({cap})")
            continue
        if pr_number != grant.get("consumer_pr"):
            errs.append(
                f"[sloc-grant] PR #{pr_number} exceeds module_caps[{mod}] ({used}>{cap}); "
                f"Grant reserved for PR #{grant.get('consumer_pr')}"
            )
            continue
        ch = grant.get("changes", {}).get(mod)
        if not isinstance(ch, dict):
            errs.append(f"[sloc-grant] module {mod} ({used}>{cap}) not authorized by active Grant")
        elif used > ch["to"]:
            errs.append(f"[sloc-grant] module {mod} ({used}) > Grant ceiling ({ch['to']})")
        elif not council_outcome_approved:
            errs.append(
                f"[sloc-grant] module {mod} ({used}>{cap}) missing council-outcome-audited Stage-2 approval"
            )
    if over_perm and isinstance(grant, dict) and pr_number == grant.get("consumer_pr") and base_module_sloc is not None:
        changes = grant.get("changes", {})
        for mod in sorted(ALL_MODULES):
            if mod in changes:
                continue
            b_val = base_module_sloc.get(mod)
            h_val = head_module_sloc[mod]
            if _is_exact_int(b_val) and h_val > b_val:
                errs.append(
                    f"[sloc-grant] module {mod} grew ({b_val}->{h_val}) while consuming Grant; "
                    "ungranted modules may not grow"
                )
    return errs


def check_core_sloc_ceiling(sloc: dict, ratchet: dict) -> list[str]:
    errs: list[str] = list(sloc.get("parse_errors", ()))
    # On the real repo, exact syn-AST #[cfg(test)]-excluded per-module SLOC ceilings are enforced by governance.rs.
    syn_auth = bool(sloc.get("rust_cfg_test_authority"))
    if ratchet.get("schema") == "v16.ratchet.v2":
        errs.extend(_validate_ratchet_v2_schema(ratchet))
        caps, err = _validate_module_caps(ratchet.get("module_caps"))
        if err is None and caps is not None and not syn_auth:
            crates = sloc.get("rust_sloc", {}).get("crates", {})
            c_island_code = int(sloc.get("c_island_code", 0))
            checks = {
                "v16-codepool": int(crates.get("v16-codepool", {}).get("code", 0)),
                "v16-macros": int(crates.get("v16-macros", {}).get("code", 0)),
                "v16-ir": int(crates.get("v16-ir", {}).get("code", 0)),
                "v16-codegen": int(crates.get("v16-codegen", {}).get("code", 0)),
                "v16-py/rust": int(sloc.get("rust_py_code", crates.get("v16-py", {}).get("code", 0) - c_island_code)),
                "v16-py/c_island": c_island_code,
                "stdlib_math": int(sloc.get("stdlib_sloc", {}).get("code", 0)),
            }
            for mod, used in checks.items():
                if used > caps[mod]:
                    errs.append(f"anti-magic[module-sloc]: {mod} {used} > module_caps[{mod}] {caps[mod]}")
            core_cap = sum(caps[m] for m in CORE_MODULES)
            if int(sloc["total"]["code"]) > core_cap:
                errs.append(f"anti-magic[core-sloc]: {sloc['total']['code']} > derived core cap {core_cap}")
        return errs
    cap = ratchet.get("max_core_sloc")
    if cap is not None:
        if not _is_exact_int(cap):
            errs.append(f"anti-magic[core-sloc]: invalid max_core_sloc {cap!r}")
        elif not syn_auth and int(sloc["total"]["code"]) > cap:
            errs.append(f"anti-magic[core-sloc]: {sloc['total']['code']} > max_core_sloc {cap}")
    std_cap = ratchet.get("max_stdlib_sloc")
    std_code = int(sloc.get("stdlib_sloc", {}).get("code", 0))
    if std_cap is not None:
        if not _is_exact_int(std_cap):
            errs.append(f"anti-magic[stdlib-sloc]: invalid max_stdlib_sloc {std_cap!r}")
        elif not syn_auth and std_code > std_cap:
            errs.append(f"anti-magic[stdlib-sloc]: {std_code} > max_stdlib_sloc {std_cap}")
    return errs


def check_cargo_lock(root: str, cache: dict[str, str]) -> list[str]:
    import tomllib
    if not os.path.isfile(os.path.join(root, "Cargo.lock")):
        return ["cargo-lock: missing"] if os.path.isfile(os.path.join(root, "Cargo.toml")) else []
    pkgs = tomllib.loads(_read(root, "Cargo.lock", cache)).get("package", ())
    return [
        f"cargo-lock[banned-package] Cargo.lock: {p.get('name')!r}"
        for p in pkgs if str(p.get("name", "")).lower().replace("_", "-") in BANNED_CARGO
    ]


def check_version_parity(root: str, cache: dict[str, str]) -> list[str]:
    import tomllib
    vers, errs = {}, []
    for rel, get in (
        ("pyproject.toml", lambda s: tomllib.loads(s).get("project", {}).get("version")),
        ("Cargo.toml", lambda s: (d := tomllib.loads(s)).get("workspace", {}).get("package", {}).get("version") or d.get("package", {}).get("version")),
        ("python/v16/__init__.py", lambda s: m.group(1) if (m := re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', s, re.M)) else None),
    ):
        if not os.path.isfile(os.path.join(root, rel)):
            errs.append(f"version {rel}: missing")
        elif isinstance(v := get(_read(root, rel, cache)), str):
            vers[rel] = v
        else:
            errs.append(f"version {rel}: no version")
    if not os.path.isfile(os.path.join(root, "uv.lock")):
        errs.append("version uv.lock: missing")
    else:
        v16_v = None
        for p in tomllib.loads(_read(root, "uv.lock", cache)).get("package", ()):
            nm = str(p.get("name", "")).lower().replace("_", "-")
            if nm in BANNED_UV:
                errs.append(f"uv-lock[banned-package] uv.lock: {p.get('name')!r}")
            if nm == "v16" and isinstance(p.get("version"), str):
                v16_v = p["version"]
        if v16_v is not None:
            vers["uv.lock"] = v16_v
        else:
            errs.append("version uv.lock: missing 'v16'")
    if len(set(vers.values())) > 1:
        errs.append(f"version parity mismatch: {vers}")
    return errs


def check_boundaries(root: str, files: list[str], policy: dict, cache: dict[str, str]) -> list[str]:
    errs, meta = [], set(r"\.^$*+?{}[]|()")
    for rule in policy.get("boundaries", ()):
        name = rule["name"]
        inc_re, exc_re = _globs(tuple(rule.get("files", ()))), _globs(tuple(rule.get("exclude", ())))
        if not inc_re:
            continue
        lits, regs = [], []
        for p in rule.get("forbid_patterns", ()):
            if not any(c in meta for c in p.replace(r"\.", "")):
                lits.append(p.replace(r"\.", "."))
            else:
                toks = re.findall(r"(?<![\[\\])([A-Za-z_][A-Za-z0-9_]{3,})(?![?*+{])", p.replace(r"\b", " ").replace(r"\s", " ")) if not any(c in p for c in "|([") else []
                regs.append((max(toks, key=len) if toks else "", re.compile(p, re.M)))
        for rel in files:
            if not inc_re.match(rel) or (exc_re and exc_re.match(rel)):
                continue
            txt = _read(root, rel, cache)
            for lit in lits:
                if (pos := txt.find(lit)) != -1:
                    errs.append(f"boundary[{name}] {rel}:{txt.count(chr(10), 0, pos) + 1}: {lit!r}")
                    break
            for g, cre in regs:
                if (not g or g in txt) and (hit := cre.search(txt)):
                    errs.append(f"boundary[{name}] {rel}:{txt.count(chr(10), 0, hit.start()) + 1}: {hit.group(0)!r}")
                    break
    return errs


def check_licenses_and_symlinks(root: str, files: list[str], policy: dict, cache: dict[str, str]) -> list[str]:
    errs: list[str] = []
    if lic := policy.get("license"):
        needle = f"SPDX-License-Identifier: {lic['spdx']}"
        inc_re, exc_re = _globs(tuple(lic.get("include", ()))), _globs(tuple(lic.get("exclude", ())))
        for rel in files:
            if not (inc_re and inc_re.match(rel)) or (exc_re and exc_re.match(rel)):
                continue
            if rel in cache:
                head = "\n".join(cache[rel].splitlines()[:5])
            else:
                with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
                    head = "".join(fh.readline() for _ in range(5))
            if needle not in head:
                errs.append(f"license {rel}: missing {needle!r}")
    for rel, exp in policy.get("symlinks", {}).items():
        fp = os.path.join(root, rel)
        if not os.path.islink(fp) or os.readlink(fp) != exp or not os.path.exists(fp):
            errs.append(f"symlink {rel}: expected valid -> {exp!r}")
    return errs


def check_bench_identifiers(root: str, files: list[str], policy: dict, cache: dict[str, str], stripped: dict[str, str]) -> list[str]:
    reg = "bench/python/suites/_registry.py"
    if not policy.get("code", {}).get("anti_specialization", {}).get("forbid_bench_identifiers", False):
        return []
    if not os.path.isfile(os.path.join(root, reg)):
        return []
    wids = sorted({
        w for m in re.finditer(r'["\']([a-z0-9_]+/[a-z0-9_]+/[a-z0-9_@]+)["\']', _read(root, reg, cache))
        if "_" in (w := m.group(1).split("/", 2)[1]) and len(w) >= 10
    })
    if not wids:
        return []
    c_re = _globs(tuple(policy.get("code", {}).get("core", ())) + tuple(policy.get("code", {}).get("subsystems", {}).get("stdlib", ())))
    e_re = _globs(tuple(policy.get("code", {}).get("exclude", ())))
    core_txts = [
        (rel, stripped.get(rel) or _strip_comments(_read(root, rel, cache), rel.endswith(".rs")))
        for rel in files if (c_re and c_re.match(rel)) and not (e_re and e_re.match(rel))
    ]
    joined = "\n".join(cl for _, cl in core_txts)
    hits = [w for w in wids if w in joined]
    if not hits:
        return []
    errs = []
    for rel, cl in core_txts:
        for bad in hits:
            if bad in cl and (m := re.search(rf"\b{re.escape(bad)}\b", cl)):
                errs.append(f"anti-specialization {rel}:{cl.count(chr(10), 0, m.start()) + 1}: {bad!r}")
    return errs


def check_file_size_triggers(
    root: str,
    files: list[str],
    policy: dict,
    ratchet: dict | None = None,
    sizes: dict[str, int] | None = None,
) -> list[tuple[str, str]]:
    cfg = (ratchet or {}).get("arch_review_triggers")
    if not isinstance(cfg, dict):
        cfg = policy.get("arch_review_triggers")
    if not isinstance(cfg, dict):
        return []
    max_l, max_b, warns = int(cfg.get("warn_file_lines", 600)), int(cfg.get("warn_file_bytes", 28672)), []
    for rel in files:
        if not (rel.startswith(("crates/", "python/", "tools/")) and rel.endswith((".rs", ".c", ".h", ".py"))):
            continue
        fp = os.path.join(root, rel)
        sz = sizes[rel] if sizes is not None else os.path.getsize(fp)
        if sz <= max_l and sz <= max_b:
            continue
        with open(fp, "rb") as fh:
            nl = len(fh.read().splitlines())
        if nl > max_l or sz > max_b:
            warns.append((
                rel,
                f"arch-review-trigger[file-size] {rel} ({nl} lines, {sz / 1024:.1f} KiB > {max_l} lines / {max_b / 1024:.0f} KiB): "
                "trigger /software-design-philosophy review (check mixed responsibilities, information leakage, duplicated representations; do NOT split mechanically)",
            ))
    return warns


def _unfenced(lines: list[str]) -> list[tuple[int, str]]:
    fence_ch, fence_len, out = "", 0, []
    for idx, line in enumerate(lines, 1):
        if fm := _FENCE_RE.match(line):
            marker = fm.group(1)
            rest = line[fm.end() :].strip()
            if not fence_ch:
                fence_ch, fence_len = marker[0], len(marker)
                continue
            if marker[0] == fence_ch and len(marker) >= fence_len and not rest:
                fence_ch, fence_len = "", 0
                continue
        if not fence_ch:
            out.append((idx, line))
    return out


def check_markdown(root: str, files: list[str], cache: dict[str, str]) -> list[str]:
    errs, acache = [], {}
    l_re, h_re, c_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)"), re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$"), re.compile(r"`([^`\n]+)`")

    def anchors(fp: str) -> set[str]:
        if fp not in acache:
            anc, cnt = set(), {}
            with open(fp, encoding="utf-8", errors="replace") as fh:
                for _, line in _unfenced(fh.read().splitlines()):
                    if hm := h_re.match(line):
                        raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", re.sub(r"`([^`]*)`", r"\1", hm.group(2)))
                        if base := re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", raw.strip().lower())):
                            s = cnt.get(base, 0)
                            cnt[base] = s + 1
                            anc.add(base if s == 0 else f"{base}-{s}")
            acache[fp] = anc
        return acache[fp]

    for rel in files:
        if not rel.endswith(".md"):
            continue
        fp = os.path.join(root, rel)
        rows, parent = _unfenced(_read(root, rel, cache).splitlines()), os.path.dirname(fp)
        for i in range(1, len(rows) - 1):
            if not rows[i][1].strip() and rows[i - 1][1].lstrip().startswith("|") and rows[i + 1][1].lstrip().startswith("|"):
                errs.append(f"markdown {rel}:{rows[i][0]}: stray blank line inside table")
        for ln, line in rows:
            if "(" in line:
                for m in l_re.finditer(c_re.sub("", line)):
                    tgt = m.group(1).strip().split()[0].strip("<>")
                    if not tgt or tgt.startswith(("http://", "https://", "mailto:", "file://")):
                        continue
                    rp, _, frag = tgt.partition("#")
                    tp = os.path.realpath(os.path.join(parent, rp)) if rp else os.path.realpath(fp)
                    if rp and not os.path.exists(tp):
                        errs.append(f"markdown {rel}:{ln}: broken link {tgt!r}")
                    elif frag and os.path.isfile(tp) and tp.endswith(".md") and frag not in anchors(tp):
                        errs.append(f"markdown {rel}:{ln}: broken anchor #{frag}")
            if "`" in line:
                for cm in c_re.finditer(line):
                    sp = cm.group(1).strip()
                    if sp.startswith(REPO_PFX) and "..." not in sp and not any(c in sp for c in "*?<>{} \t"):
                        cl = sp.split("#", 1)[0].split(":", 1)[0].rstrip(".,;)")
                        if cl.endswith(CITED_EXT) and not os.path.exists(os.path.join(root, cl)):
                            errs.append(f"markdown {rel}:{ln}: missing path {cl}")
        if rel not in ("AGENTS.md", "CLAUDE.md", ".agentic-review.md"):
            low = "\n".join(line for _, line in rows).lower()
            has_dup_council = (
                "sloc_council" in low
                and any(
                    t in low
                    for t in ("reviewers", "verdict", "pure-governance", "distinct", "expected_outcomes")
                )
            ) or (
                "trusted-bench-governance" in low
                and any(t in low for t in ("max_core_sloc", "max_stdlib_sloc", "ceiling", "sloc_council"))
            )
            if has_dup_council:
                errs.append(f"markdown {rel}: duplicates SLOC council policy (link AGENTS.md#iron-laws instead)")
    return errs


def check_dead_env_vars(root: str, files: list[str], ratchet: dict, cache: dict[str, str]) -> tuple[list[str], list[str]]:
    direct, py_opts, rx = {}, {}, re.compile(r'["\'](V16_[A-Z0-9_]+)["\']')
    for rel in files:
        if not (rel.startswith("python/v16/") and rel.endswith(".py")) or "V16_" not in (txt := _read(root, rel, cache)):
            continue
        b = py_opts if rel == "python/v16/_options.py" else direct
        for ln, line in enumerate(txt.splitlines(), 1):
            if not line.lstrip().startswith("#"):
                for m in rx.finditer(line.split("#", 1)[0]):
                    b.setdefault(m.group(1), f"{rel}:{ln}")
    crates = "\n".join(
        _read(root, r, cache) for r in files
        if r.startswith("crates/") and ("/src/" in r or "/c_island/" in r) and r.endswith((".rs", ".c", ".h"))
    )
    gf, errs, warns = set(ratchet.get("grandfathered_dead_env_vars", ())), [], []
    for is_opt, tbl in ((False, direct), (True, py_opts)):
        for var, loc in sorted(tbl.items()):
            if f'"{var}"' not in crates and not (is_opt and f'"{var[4:].lower()}"' in crates):
                tag = "tracked-debt" if var in gf else "anti-magic"
                (warns if var in gf else errs).append(f"{tag}[dead-env-var] {loc}: {var} has 0 readers in crates/")
    return errs, warns


def _semicolon_errs(text: str, rel: str) -> list[str]:
    if ";" not in text:
        return []
    import ast
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return [f"style[no-semicolon-packing] {rel}: syntax error {exc}"]
    bad, stack = set(), [tree.body]
    while stack:
        seen: set[int] = set()
        for s in stack.pop():
            if s.lineno in seen:
                bad.add(s.lineno)
            seen.add(s.lineno)
            for f in ("body", "orelse", "finalbody"):
                if isinstance(sub := getattr(s, f, None), list):
                    stack.append(sub)
            if isinstance(s, (ast.Try, ast.TryStar)):
                stack.extend(h.body for h in s.handlers)
            elif isinstance(s, ast.Match):
                stack.extend(c.body for c in s.cases)
    return [f"style[no-semicolon-packing] {rel}:{ln}: multiple statements on one line" for ln in sorted(bad)]


def check_no_semicolon_packing(root: str, files: list[str], cache: dict[str, str]) -> list[str]:
    errs: list[str] = []
    for r in files:
        if r.endswith(".py") and (r.startswith("python/") or (r.startswith("tools/") and "/" not in r[6:])):
            errs.extend(_semicolon_errs(_read(root, r, cache), r))
    return errs


def _audit_test_name(rel: str, ln: int, name: str, limit: int, *, is_py: bool) -> list[str]:
    errs: list[str] = []
    if len(name) > limit:
        errs.append(f"test-naming[too-long] {rel}:{ln}: {name} (len={len(name)} > {limit})")
    body = name[5:] if is_py and name.startswith("test_") else name
    if len([part for part in body.split("_") if part]) < 2:
        errs.append(
            f"test-naming[too-short] {rel}:{ln}: {name} "
            "(use <subject>_<behavior> with >=2 components)"
        )
    if _BANNED_TEST_NAME_RE.search(name):
        errs.append(
            f"test-naming[banned-pattern] {rel}:{ln}: {name} "
            "(avoid chained _and_ sentences or process/review prefixes)"
        )
    return errs


def _lex_rust_checked(src: str) -> tuple[str, str, str | None]:
    """Single-pass Rust lexer returning (blank_comments_and_strings, blank_comments_only, unclosed)."""
    out: list[str] = []
    nocmt: list[str] = []
    unclosed: str | None = None
    n, i = len(src), 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                nocmt.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            out.extend((" ", " "))
            nocmt.extend((" ", " "))
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out.extend((" ", " "))
                    nocmt.extend((" ", " "))
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out.extend((" ", " "))
                    nocmt.extend((" ", " "))
                    i += 2
                else:
                    pad = "\n" if src[i] == "\n" else " "
                    out.append(pad)
                    nocmt.append(pad)
                    i += 1
            if depth > 0 and unclosed is None:
                unclosed = "unclosed block comment"
            continue
        raw_start = i
        if ch in ("b", "c") and nxt == "r":
            raw_start = i + 1
        elif ch != "r":
            raw_start = -1
        if raw_start != -1 and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            j = raw_start + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - (raw_start + 1)
                close = '"' + "#" * hashes
                out.extend(" " * (j - i))
                out.append('"')
                nocmt.append(src[i : j + 1])
                j += 1
                end = src.find(close, j)
                stop = n if end == -1 else end
                nocmt.append(src[j:stop])
                for k in range(j, stop):
                    out.append("\n" if src[k] == "\n" else " ")
                if end != -1:
                    out.append('"')
                    out.extend(" " * hashes)
                    nocmt.append(close)
                    i = end + len(close)
                else:
                    if unclosed is None:
                        unclosed = "unclosed raw string"
                    i = n
                continue
        if ch == '"':
            out.append('"')
            nocmt.append('"')
            i += 1
            closed = False
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    out.append(" ")
                    nocmt.append(src[i : i + 2])
                    i += 2
                elif c == '"':
                    out.append('"')
                    nocmt.append('"')
                    i += 1
                    closed = True
                    break
                else:
                    out.append("\n" if c == "\n" else " ")
                    nocmt.append(c)
                    i += 1
            if not closed and unclosed is None:
                unclosed = "unclosed string literal"
            continue
        if ch == "'" and i + 2 < n:
            if nxt == "\\":
                end = src.find("'", i + 3)
                if end != -1 and end - i <= 12 and "\n" not in src[i:end]:
                    out.append("'")
                    out.extend(" " * (end - i - 1))
                    out.append("'")
                    nocmt.append(src[i : end + 1])
                    i = end + 1
                    continue
            elif src[i + 2] == "'" and nxt != "\n":
                out.extend(("'", " ", "'"))
                nocmt.append(src[i : i + 3])
                i += 3
                continue
        out.append(ch)
        nocmt.append(ch)
        i += 1
    return "".join(out), "".join(nocmt), unclosed


def _strip_rust_comments_and_strings(src: str) -> str:
    """Replace Rust comments and string/char interiors with spaces, preserving line numbers."""
    return _lex_rust_checked(src)[0]


def _norm_rust_ident(seg: str) -> str:
    s = seg.strip()
    return s[2:] if s.startswith("r#") else s


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _rust_attr_matches(body: str, target: str) -> bool:
    s = body.strip()
    if not s:
        return False
    if "(" not in s:
        head = s.split("=", 1)[0]
        return _norm_rust_ident(head.split("::")[-1]) == target
    head, _, rest = s.partition("(")
    norm_head = _norm_rust_ident(head.split("::")[-1])
    if norm_head == target:
        return True
    if norm_head == "cfg_attr" and rest.rstrip().endswith(")"):
        inner = rest.rstrip()[:-1]
        args = _split_top_level_commas(inner)
        return any(_rust_attr_matches(arg, target) for arg in args[1:])
    return False


def _is_rust_test_attr(body: str) -> bool:
    return _rust_attr_matches(body, "test")


def _is_rust_ignore_attr(body: str) -> bool:
    return _rust_attr_matches(body, "ignore")


def _is_rust_direct_ignore_attr(body: str) -> bool:
    s = body.strip()
    if not s:
        return False
    head = s.split("=", 1)[0].split("(", 1)[0]
    return _norm_rust_ident(head.split("::")[-1]) == "ignore"


def _is_rust_direct_test_attr(body: str) -> bool:
    s = body.strip()
    return bool(s) and "(" not in s and _norm_rust_ident(s.split("=", 1)[0].split("::")[-1]) == "test"


def _is_rust_cfg_attr(body: str) -> bool:
    return _rust_attr_matches(body, "cfg")


def _iter_rust_attrs(clean: str, *, inner: bool = False):
    n, i = len(clean), 0
    while i < n:
        if clean[i] == "#":
            j = i + 1
            while j < n and clean[j].isspace():
                j += 1
            if inner:
                if j >= n or clean[j] != "!":
                    i += 1
                    continue
                j += 1
                while j < n and clean[j].isspace():
                    j += 1
            if j < n and clean[j] == "[":
                body_start = j + 1
                depth = 0
                while j < n:
                    if clean[j] == "[":
                        depth += 1
                    elif clean[j] == "]":
                        depth -= 1
                        if depth == 0:
                            yield i, j + 1, body_start, j, clean[body_start:j]
                            i = j + 1
                            break
                    j += 1
                else:
                    return
                continue
        i += 1


def _rust_brace_close(clean: str, brace_open: int) -> int:
    depth, j = 0, brace_open
    while j < len(clean):
        depth += (clean[j] == "{") - (clean[j] == "}")
        if depth == 0:
            return j
        j += 1
    return len(clean)


def _rust_enclosing_cfg_scopes(src: str, clean: str) -> list[tuple[int, int, tuple[str, ...]]]:
    scopes: list[tuple[int, int, tuple[str, ...]]] = []
    attrs = list(_iter_rust_attrs(clean))
    n_attrs, i = len(attrs), 0
    while i < n_attrs:
        group = [attrs[i]]
        while i + 1 < n_attrs and clean[group[-1][1] : attrs[i + 1][0]].strip() == "":
            i += 1
            group.append(attrs[i])
        i += 1
        pos = group[-1][1]
        while pos < len(clean) and clean[pos].isspace():
            pos += 1
        mod_m = _RUST_MOD_SIG_RE.match(clean, pos)
        if mod_m is None:
            continue
        mod_cfgs = tuple(
            re.sub(r"\s+", "", src[bs:be])
            for _, _, bs, be, body in group
            if _is_rust_cfg_attr(body)
        )
        if mod_cfgs:
            b_open = mod_m.end() - 1
            scopes.append((b_open, _rust_brace_close(clean, b_open), mod_cfgs))
    brace_spans: list[tuple[int, int]] = []
    stack: list[int] = []
    for idx, ch in enumerate(clean):
        if ch == "{":
            stack.append(idx)
        elif ch == "}" and stack:
            brace_spans.append((stack.pop(), idx))
    for start, _end, bs, be, body in _iter_rust_attrs(clean, inner=True):
        if not _is_rust_cfg_attr(body):
            continue
        enclosing = [sp for sp in brace_spans if sp[0] < start < sp[1]]
        sp_start, sp_end = min(enclosing, key=lambda sp: sp[1] - sp[0]) if enclosing else (0, len(clean))
        scopes.append((sp_start, sp_end, (re.sub(r"\s+", "", src[bs:be]),)))
    return scopes


def _iter_rust_test_decls(src: str, clean: str | None = None):
    cl = _strip_rust_comments_and_strings(src) if clean is None else clean
    attrs = list(_iter_rust_attrs(cl))
    n_attrs, i = len(attrs), 0
    while i < n_attrs:
        group = [attrs[i]]
        while i + 1 < n_attrs and cl[group[-1][1] : attrs[i + 1][0]].strip() == "":
            i += 1
            group.append(attrs[i])
        i += 1
        bodies = [b for _, _, _, _, b in group]
        if not any(_is_rust_test_attr(b) for b in bodies):
            continue
        pos = group[-1][1]
        while pos < len(cl) and cl[pos].isspace():
            pos += 1
        fn_m = _RUST_FN_SIG_RE.match(cl, pos)
        if fn_m is None:
            continue
        raw_bodies = [src[bs:be] for _, _, bs, be, _ in group]
        yield fn_m.group(1), fn_m.start(1), fn_m.end(), bodies, raw_bodies


def _check_rust_test_names_src(src: str, rel: str) -> list[str]:
    errs: list[str] = []
    for name, name_pos, _end, _bodies, _raw in _iter_rust_test_decls(src):
        ln = src.count("\n", 0, name_pos) + 1
        errs.extend(_audit_test_name(rel, ln, name, MAX_RUST_TEST_NAME, is_py=False))
    return errs


def _check_py_test_names_src(src: str, rel: str) -> list[str]:
    import ast
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError:
        return []
    errs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            errs.extend(_audit_test_name(rel, node.lineno, node.name, MAX_PY_TEST_NAME, is_py=True))
    return errs


def check_test_naming(root: str, files: list[str], cache: dict[str, str]) -> list[str]:
    errs: list[str] = []
    has_gov_rs = os.path.isfile(os.path.join(root, "crates/v16-macros/tests/governance.rs")) and os.path.isfile(
        os.path.join(root, "crates/v16-macros/Cargo.toml")
    )
    for rel in files:
        if not has_gov_rs and rel.startswith("crates/") and rel.endswith(".rs"):
            errs.extend(_check_rust_test_names_src(_read(root, rel, cache), rel))
        elif rel.startswith("tests/") and rel.endswith(".py"):
            errs.extend(_check_py_test_names_src(_read(root, rel, cache), rel))
    return errs


def check_orphaned_tests(root: str, files: list[str], cache: dict[str, str]) -> list[str]:
    runners = [
        r for r in files
        if r == "tools/gate.py"
        or (r.startswith(".github/workflows/") and r.endswith((".yml", ".yaml")))
    ]
    if not runners:
        return []
    active_lines: list[str] = []
    for rel in runners:
        for line in _read(root, rel, cache).splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                active_lines.append(stripped)
    corpus = "\n".join(active_lines)
    errs: list[str] = []
    for rel in files:
        if not (rel.startswith("tests/test_") and rel.endswith(".py")):
            continue
        if rel in LEGACY_UNSCHEDULED_TESTS:
            continue
        if rel not in corpus:
            errs.append(
                f"test-wiring[orphaned-test] {rel}: not referenced in tools/gate.py or .github/workflows/*.yml"
            )
    return errs


def _audit_py_source(text: str, rel: str, *, check_witness: bool, ban_redef: bool) -> dict:
    import ast
    skip_re = re.compile(
        r"^(?:(?:unittest\.)?(?:skip|skipIf|skipUnless|expectedFailure)"
        r"|(?:pytest\.)?mark\.(?:skip\w*|xfail))$"
    )
    uncomp_re = re.compile(r"#\s*INTENTIONALLY_UNCOMPILABLE:\s*\S+")
    comp_re = re.compile(r"#\s*COMPILE_ONLY:\s*\S+")
    has_comp = "compiled" in text
    do_redef = ban_redef and ("assert_native_witness" in text)
    tree, lines = ast.parse(text, filename=rel), text.splitlines()
    active, skipped, gutted, redefs, w_errs, af, ie = {}, 0, [], [], [], [], []

    def is_str(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, str)

    def win(ln: int) -> str:
        return "\n".join(lines[max(0, ln - 2) : ln])

    def span(stmt: ast.stmt) -> str:
        return "\n".join(lines[stmt.lineno - 1 : stmt.end_lineno])

    def is_asrt(name: str) -> bool:
        return name.startswith(("assert", "check_", "verify_")) or name in ("fail", "raises")

    def dot(node: ast.AST) -> str:
        if isinstance(node, ast.Attribute):
            return f"{dot(node.value)}.{node.attr}"
        return node.id if isinstance(node, ast.Name) else ""

    def is_noop_stmt(stmt: ast.stmt) -> bool:
        return isinstance(stmt, (ast.Pass, ast.Continue)) or (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        )

    def is_invalid_witness_import(stmt: ast.stmt) -> bool:
        if isinstance(stmt, ast.Import):
            return any((a.asname or a.name) == "assert_native_witness" for a in stmt.names)
        if isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            return any(
                (a.asname or a.name) == "assert_native_witness"
                and not (mod in ("_witness", "tests._witness") and a.name == "assert_native_witness")
                for a in stmt.names
            )
        return False

    def handler_exc_names(handler: ast.ExceptHandler) -> set[str]:
        if isinstance(handler.type, ast.Name):
            return {handler.type.id}
        if isinstance(handler.type, ast.Tuple):
            return {e.id for e in handler.type.elts if isinstance(e, ast.Name)}
        return set()

    def has_comp_ex(ex: ast.AST) -> bool:
        for x in ast.walk(ex):
            if isinstance(x, ast.Subscript) and is_str(x.slice) and x.slice.value == "compiled":
                return True
            if isinstance(x, ast.Attribute) and x.attr == "compiled":
                return True
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "get":
                if x.args and is_str(x.args[0]) and x.args[0].value == "compiled":
                    return True
        return False

    if do_redef and ":=" in text:
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.NamedExpr)
                and isinstance(n.target, ast.Name)
                and n.target.id == "assert_native_witness"
            ):
                redefs.append(f"witness[local-redef] {rel}:{n.lineno}: assign assert_native_witness")

    def visit(stmts: list, ctx: dict | None, pfx: str = "") -> None:
        nonlocal skipped
        for s in stmts:
            t = type(s)
            if do_redef:
                if t in (ast.FunctionDef, ast.AsyncFunctionDef) and s.name == "assert_native_witness":
                    redefs.append(f"witness[local-redef] {rel}:{s.lineno}: def assert_native_witness")
                elif (
                    t is ast.Assign
                    and any(isinstance(tg, ast.Name) and tg.id == "assert_native_witness" for tg in s.targets)
                ) or (
                    t is ast.AnnAssign
                    and isinstance(s.target, ast.Name)
                    and s.target.id == "assert_native_witness"
                ):
                    redefs.append(f"witness[local-redef] {rel}:{s.lineno}: assign assert_native_witness")
                elif is_invalid_witness_import(s):
                    redefs.append(
                        f"witness[local-redef] {rel}:{s.lineno}: invalid assert_native_witness import"
                    )
            if t is ast.ClassDef:
                visit(s.body, ctx, f"{pfx}{s.name}.")
            elif t in (ast.FunctionDef, ast.AsyncFunctionDef):
                if ctx is None and s.name.startswith("test_"):
                    is_sk = any(
                        skip_re.match(dot(d.func if isinstance(d, ast.Call) else d))
                        for d in s.decorator_list
                    )
                    fc = {"skip": is_sk, "n": 0, "w": False, "c": []}
                    visit(s.body, fc, pfx)
                    if fc["skip"]:
                        skipped += 1
                        continue
                    has_doc = bool(s.body and isinstance(s.body[0], ast.Expr) and is_str(s.body[0].value))
                    b = s.body[1:] if has_doc else s.body
                    empty = not b or all(
                        isinstance(x, ast.Pass) or (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))
                        for x in b
                    )
                    if empty or fc["n"] == 0:
                        gutted.append(f"{pfx}{s.name}")
                    else:
                        active[f"{pfx}{s.name}"] = fc["n"]
                    if check_witness and fc["c"]:
                        str_lits = {u.value for u in ast.walk(s) if is_str(u)}
                        if not (fc["w"] or all(k in str_lits for k in WITNESS_KEYS)):
                            w_errs.extend(
                                f"witness[strict-native-witness] {rel}:{ln}: {s.name} missing witness"
                                for ln in fc["c"]
                                if not comp_re.search(win(ln))
                            )
                else:
                    visit(s.body, ctx, pfx)
            elif t is ast.Expr and isinstance(s.value, ast.Call):
                fn = s.value.func
                if isinstance(fn, ast.Attribute):
                    nm, tl = dot(fn), fn.attr
                elif isinstance(fn, ast.Name):
                    nm, tl = fn.id, fn.id
                else:
                    nm, tl = "", ""
                if ctx is not None:
                    if tl == "skipTest" or nm in ("pytest.skip", "pytest.xfail"):
                        ctx["skip"] = True
                    elif tl == "assert_native_witness":
                        ctx["n"] += 4
                        ctx["w"] = True
                    elif tl == "assert_counter_deltas":
                        ctx["n"] += 2
                    elif is_asrt(tl):
                        ctx["n"] += 1
                    if check_witness and has_comp and "compiled" in span(s):
                        ex = None
                        if tl == "assertTrue" and s.value.args:
                            ex = s.value.args[0]
                        elif (
                            tl in ("assertIs", "assertEqual")
                            and len(s.value.args) >= 2
                            and isinstance(s.value.args[1], ast.Constant)
                            and s.value.args[1].value is True
                        ):
                            ex = s.value.args[0]
                        if ex is not None and has_comp_ex(ex):
                            ctx["c"].append(s.lineno)
                if (
                    tl == "assertFalse"
                    and s.value.args
                    and has_comp
                    and "compiled" in span(s)
                    and has_comp_ex(s.value.args[0])
                    and not uncomp_re.search(win(s.lineno))
                ):
                    af.append(f"{rel}:{s.lineno}")
            elif t is ast.Assert:
                is_not = isinstance(s.test, ast.UnaryOp) and isinstance(s.test.op, ast.Not)
                if ctx is not None:
                    ctx["n"] += 1
                    if check_witness and has_comp and not is_not and "compiled" in span(s) and has_comp_ex(s.test):
                        ctx["c"].append(s.lineno)
                if (
                    is_not
                    and has_comp
                    and "compiled" in span(s)
                    and has_comp_ex(s.test.operand)
                    and not uncomp_re.search(win(s.lineno))
                ):
                    af.append(f"{rel}:{s.lineno}")
            elif t is ast.Raise and ctx is not None:
                ctx["n"] += 1
            elif (
                t is ast.Assign
                and ctx is not None
                and isinstance(s.value, ast.Call)
                and is_asrt(dot(s.value.func).rsplit(".", 1)[-1])
            ):
                ctx["n"] += 1
            else:
                if t in (ast.With, ast.AsyncWith) and ctx is not None:
                    if any(
                        isinstance(it.context_expr, ast.Call)
                        and is_asrt(dot(it.context_expr.func).rsplit(".", 1)[-1])
                        for it in s.items
                    ):
                        ctx["n"] += 1
                if t in (ast.Try, ast.TryStar):
                    for h in s.handlers:
                        nms = handler_exc_names(h)
                        if (nms & {"ImportError", "ModuleNotFoundError"}) and h.body and all(is_noop_stmt(x) for x in h.body):
                            ie.append(f"{rel}:{h.lineno}")
                        visit(h.body, ctx, pfx)
                for attr in ("body", "orelse", "finalbody"):
                    if isinstance(sub := getattr(s, attr, None), list):
                        visit(sub, ctx, pfx)

    visit(tree.body, None)
    return {
        "active": len(active),
        "skipped": skipped,
        "gutted": gutted,
        "fn_asserts": active,
        "redefs": redefs,
        "w_errs": w_errs,
        "af": af,
        "ie": ie,
    }


def _run_ast_batch(root: str, batch: list[tuple[str, str]]) -> tuple[list[str], list[str], list[str]]:
    errs, af, ie = [], [], []
    for kind, rel in batch:
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if kind == "semi":
            errs.extend(_semicolon_errs(text, rel))
            continue
        is_test = rel.startswith("tests/test_")
        if not is_test and not any(k in text for k in ("assert_native_witness", "assertFalse", "assert ", "ImportError", "ModuleNotFoundError")):
            continue
        try:
            r = _audit_py_source(text, rel, check_witness=is_test and rel not in LEGACY_WITNESS, ban_redef=rel != "tests/_witness.py")
        except SyntaxError as exc:
            errs.append(f"test-integrity {rel}: {exc}")
            continue
        errs.extend(r["redefs"])
        if is_test:
            if r["gutted"]:
                errs.append(f"test-integrity {rel}: gutted {r['gutted']}")
            errs.extend(r["w_errs"])
        af.extend(r["af"])
        ie.extend(r["ie"])
    return errs, af, ie


def _fork(fn) -> tuple[int, int]:
    r_fd, w_fd = os.pipe()
    if (pid := os.fork()) == 0:
        os.close(r_fd)
        os.write(w_fd, marshal.dumps(fn()))
        os.close(w_fd)
        os._exit(0)
    os.close(w_fd)
    return pid, r_fd


def _join(h: tuple[int, int]):
    pid, r_fd, chunks = h[0], h[1], []
    while blk := os.read(r_fd, 65536):
        chunks.append(blk)
    os.close(r_fd)
    os.waitpid(pid, 0)
    return marshal.loads(b"".join(chunks))


def check_python_tests(root: str, files: list[str], ratchet: dict, workers: list[tuple[int, int]] | None = None) -> tuple[list[str], int, int]:
    errs, af, ie = [], [], []
    if workers is not None:
        for h in workers:
            ew, aw, iw = _join(h)
            errs.extend(ew)
            af.extend(aw)
            ie.extend(iw)
    else:
        errs, af, ie = _run_ast_batch(root, [("test", r) for r in files if r.startswith("tests/") and r.endswith(".py")])
    if "max_bare_assert_false_compiled" in ratchet and len(af) > int(ratchet["max_bare_assert_false_compiled"]):
        errs.append(f"anti-toy[assertFalse-compiled]: {len(af)} > {ratchet['max_bare_assert_false_compiled']}")
    if "max_except_import_error_pass" in ratchet and len(ie) > int(ratchet["max_except_import_error_pass"]):
        errs.append(f"anti-toy[except-ImportError-pass]: {len(ie)} > {ratchet['max_except_import_error_pass']}")
    return errs, len(af), len(ie)


def _git_diff_entries(git_dir: str, base: str, head: str) -> tuple[str, list[tuple[str, str, str]]]:
    import subprocess
    mb = subprocess.check_output(["git", "-C", git_dir, "merge-base", base, head]).decode().strip()
    raw = subprocess.check_output(["git", "-C", git_dir, "diff", "--name-status", "-z", "-M", mb, head])
    toks = [t.decode("utf-8", "surrogateescape") for t in raw.split(b"\x00") if t]
    out, i = [], 0
    while i < len(toks):
        st = toks[i]
        i += 1
        if st.startswith(("R", "C")):
            out.append((st[0], toks[i], toks[i + 1]))
            i += 2
        else:
            out.append((st[0], toks[i], toks[i]))
            i += 1
    return mb, out


def _is_doc_path(path: str) -> bool:
    if path.startswith(("docs/proposals/", "docs/design/", "conformance/")):
        return False
    if path.startswith("docs/") and path.endswith(".md"):
        return True
    return "/" not in path and path.endswith(".md") and path not in ("AGENTS.md", "CLAUDE.md", ".agentic-review.md")


def classify_diff(git_dir: str, base: str, head: str) -> dict:
    mb, entries = _git_diff_entries(git_dir, base, head)
    paths = sorted({p for _, o, n in entries for p in (o, n)})
    docs = bool(paths) and all(_is_doc_path(p) for p in paths)
    eng = any(p.startswith(ENG_PFX) or p in ENG_EXACT or p.startswith(".cargo/") for p in paths)
    infra = any(
        p.startswith((".github/", "tools/", ".cargo/", "docs/design/", "docs/proposals/", "conformance/"))
        or p in RUST_EXACT or p in ("AGENTS.md", "CLAUDE.md", ".agentic-review.md")
        for p in paths
    )
    return {
        "merge_base": mb,
        "paths": paths,
        "run_rust": not docs and (any(p.startswith("crates/") for p in paths) or infra),
        "run_py": not docs and (eng or infra or any(p.startswith(("tests/", "bench/")) for p in paths)),
        "run_bench": not docs and (eng or any(p.startswith("bench/") for p in paths)),
        "run_docs_only": docs,
    }


def _rust_test_map(src: str) -> tuple[dict[str, tuple[int, tuple[str, ...]]], int]:
    as_re = re.compile(r"\b(?:(?:assert(?:_eq|_ne|_matches)?|panic)!\s*[\(\{\[]|assert_\w+\s*\()")
    cl, tests, ign = _strip_rust_comments_and_strings(src), {}, 0
    cfg_scopes = _rust_enclosing_cfg_scopes(src, cl)
    for name, name_pos, fn_end, bodies, raw_bodies in _iter_rust_test_decls(src, cl):
        if any(_is_rust_direct_ignore_attr(b) for b in bodies):
            ign += 1
            continue
        if (b := cl.find("{", fn_end)) == -1:
            continue
        j = _rust_brace_close(cl, b)
        has_direct = any(_is_rust_direct_test_attr(body) for body in bodies)
        preds = [
            re.sub(r"\s+", "", raw)
            for body, raw in zip(bodies, raw_bodies, strict=True)
            if _is_rust_cfg_attr(body)
            or _is_rust_ignore_attr(body)
            or (not has_direct and _is_rust_test_attr(body))
        ]
        for sp_start, sp_end, scope_preds in cfg_scopes:
            if sp_start <= name_pos < sp_end:
                preds.extend(scope_preds)
        cfg_preds = tuple(sorted(preds))
        cnt = len(as_re.findall(cl[b + 1 : j]))
        if name in tests:
            prev_cnt, prev_preds = tests[name]
            tests[name] = (min(prev_cnt, cnt), tuple(sorted(set(prev_preds) | set(cfg_preds))))
        else:
            tests[name] = (cnt, cfg_preds)
    return tests, ign


def _lint_level(val: object) -> int:
    raw = val.get("level", "allow") if isinstance(val, dict) else str(val)
    return LINT_RANK.get(raw, 0)


def _git_show(git_dir: str, rev: str, rel: str) -> str:
    import subprocess
    return subprocess.check_output(["git", "-C", git_dir, "show", f"{rev}:{rel}"]).decode("utf-8", "replace")


def _cargo_config_weakened(old_tbl: dict, new_tbl: dict) -> bool:
    for key, old_val in old_tbl.items():
        if key not in new_tbl:
            return True
        if isinstance(old_val, dict):
            new_val = new_tbl[key]
            if not isinstance(new_val, dict) or any(sk not in new_val for sk in old_val):
                return True
    return False


def _is_gutted_guard_fn(fn_node) -> bool:
    import ast
    body = fn_node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return True
    if isinstance(body[0], ast.Pass):
        return True
    if isinstance(body[0], ast.Return):
        rv = body[0].value
        if rv is None or isinstance(rv, ast.Constant):
            return True
        if isinstance(rv, (ast.List, ast.Tuple, ast.Set)) and not rv.elts:
            return True
        if isinstance(rv, ast.Dict) and (
            not rv.keys or all(isinstance(v, ast.Constant) for v in rv.values)
        ):
            return True
        return False
    return len(body) <= 2 and all(isinstance(s, (ast.Pass, ast.Return, ast.Expr)) for s in body)


def _classify_diff_weakened(fn_node) -> bool:
    import ast
    if _is_gutted_guard_fn(fn_node):
        return True
    calls = {
        n.func.id
        for n in ast.walk(fn_node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    if not {"_git_diff_entries", "_is_doc_path"} <= calls:
        return True
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Dict):
            continue
        for k, v in zip(node.value.keys, node.value.values):
            if not isinstance(k, ast.Constant) or not isinstance(v, ast.Constant):
                continue
            if k.value == "run_docs_only" and v.value is True:
                return True
            if k.value in ("run_rust", "run_py", "run_bench") and v.value is False:
                return True
    return False


def _count_fn_asserts(fn_node) -> int:
    import ast
    count = 0
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assert):
            count += 1
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
            if name.startswith("assert") or name == "fail":
                count += 1
    return count


def _load_base_trusted_globs(git_dir: str, base: str) -> tuple[tuple[str, ...], list[str]]:
    import subprocess
    import tomllib
    try:
        policy = tomllib.loads(_git_show(git_dir, base, "policy.toml"))
    except (subprocess.CalledProcessError, tomllib.TOMLDecodeError) as exc:
        return (), [f"[trusted-files] failed to load base policy.toml: {exc}"]
    globs = policy.get("trusted_files")
    if not isinstance(globs, list) or not globs or not all(isinstance(g, str) for g in globs):
        return (), ["[trusted-files] base policy.toml missing non-empty trusted_files list"]
    return tuple(globs), []


def _unwrap_mapping_proxy(val):
    import ast
    if isinstance(val, ast.Call) and len(val.args) == 1 and isinstance(val.args[0], ast.Dict):
        func = val.func
        is_mp = (isinstance(func, ast.Name) and func.id == "MappingProxyType") or (
            isinstance(func, ast.Attribute) and func.attr == "MappingProxyType"
        )
        if is_mp:
            return val.args[0], True
    return val, False


def _unwrap_set_call(val):
    import ast
    if (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Name)
        and val.func.id in ("frozenset", "set")
        and len(val.args) == 1
        and isinstance(val.args[0], (ast.Set, ast.Tuple, ast.List))
    ):
        return val.args[0]
    return val


def _extract_protocol_parity_state(
    src: str,
) -> tuple[dict[str, int] | None, bool, dict[str, tuple[int, frozenset[str] | None]], dict[str, object]]:
    import ast
    tree = ast.parse(src)
    gf: dict[str, int] | None = None
    gf_immutable = False
    gf_assigns = 0
    consts: dict[str, tuple[int, frozenset[str] | None]] = {}
    fns: dict[str, ast.FunctionDef] = {}
    allowed_gf_muts: set[int] = set()
    for node in tree.body:
        name = None
        val = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name, val = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, val = node.targets[0].id, node.value
        elif isinstance(node, ast.FunctionDef) and node.name in ("assert_family_closure", "_is_truly_native"):
            fns[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name in (
                    "test_active_native_probe_self_test",
                    "test_grandfathered_partial_is_immutable",
                ):
                    fns[sub.name] = sub
                    if sub.name == "test_grandfathered_partial_is_immutable":
                        for stmt in ast.walk(sub):
                            if isinstance(stmt, ast.With) and len(stmt.items) == 1:
                                ce = stmt.items[0].context_expr
                                if (
                                    isinstance(ce, ast.Call)
                                    and isinstance(ce.func, ast.Attribute)
                                    and ce.func.attr == "assertRaises"
                                    and len(ce.args) == 1
                                    and isinstance(ce.args[0], ast.Name)
                                    and ce.args[0].id == "TypeError"
                                ):
                                    for inner in stmt.body:
                                        for x in ast.walk(inner):
                                            allowed_gf_muts.add(id(x))
        if name == "GRANDFATHERED_PARTIAL" and val is not None:
            gf_assigns += 1
            inner, gf_immutable = _unwrap_mapping_proxy(val)
            lit = ast.literal_eval(inner)
            if not isinstance(lit, dict) or not all(
                isinstance(k, str) and type(x) is int and x >= 0 for k, x in lit.items()
            ):
                raise ValueError("GRANDFATHERED_PARTIAL must be dict[str, int >= 0]")
            gf = lit
        elif name and val is not None:
            uw = _unwrap_set_call(val)
            if isinstance(uw, (ast.Tuple, ast.List, ast.Set)):
                try:
                    ev = ast.literal_eval(uw)
                    members: frozenset[str] | None = frozenset(repr(x) for x in ev)
                except (ValueError, TypeError):
                    members = frozenset(ast.dump(e, include_attributes=False) for e in uw.elts)
                consts[name] = (len(uw.elts), members)
            elif isinstance(uw, ast.Dict):
                try:
                    ev = ast.literal_eval(uw)
                    members = frozenset(repr(k) for k in ev)
                except (ValueError, TypeError):
                    members = None
                consts[name] = (len(uw.keys), members)
    gf_mutated = gf_assigns > 1
    ro_methods = frozenset({"get", "items", "keys", "values", "copy"})
    for n in ast.walk(tree):
        if id(n) in allowed_gf_muts:
            continue
        if isinstance(n, ast.Call):
            fn_name = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else "")
            if (
                isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "GRANDFATHERED_PARTIAL"
                and n.func.attr not in ro_methods
            ):
                gf_mutated = True
            elif fn_name in ("setitem", "delitem") and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id == "GRANDFATHERED_PARTIAL":
                gf_mutated = True
            elif fn_name == "setattr" and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and n.args[1].value == "GRANDFATHERED_PARTIAL":
                gf_mutated = True
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.Delete)):
            targets = n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]
            for tg in targets:
                if isinstance(tg, ast.Subscript) and isinstance(tg.value, ast.Name) and tg.value.id == "GRANDFATHERED_PARTIAL":
                    gf_mutated = True
                elif (
                    isinstance(tg, ast.Subscript)
                    and isinstance(tg.slice, ast.Constant)
                    and tg.slice.value == "GRANDFATHERED_PARTIAL"
                ):
                    gf_mutated = True
    calls = sum(
        1
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "assert_family_closure"
    )
    meta: dict[str, object] = {"fns": fns, "calls": calls, "gf_mutated": gf_mutated}
    return gf, gf_immutable, consts, meta


def _audit_protocol_parity_diff(base_src: str, head_src: str) -> list[str]:
    import ast
    errs: list[str] = []
    try:
        bgf, _, bconsts, bmeta = _extract_protocol_parity_state(base_src)
    except (SyntaxError, ValueError) as exc:
        return [f"[protocol-parity] failed to parse base tests/test_protocol_parity.py: {exc}"]
    try:
        hgf, h_imm, hconsts, hmeta = _extract_protocol_parity_state(head_src)
    except (SyntaxError, ValueError) as exc:
        return [f"[protocol-parity] invalid tests/test_protocol_parity.py: {exc}"]
    bfns = bmeta["fns"]
    hfns = hmeta["fns"]
    bcalls = int(bmeta["calls"])  # type: ignore[arg-type]
    hcalls = int(hmeta["calls"])  # type: ignore[arg-type]
    if hgf is None:
        errs.append("[protocol-parity] removed GRANDFATHERED_PARTIAL")
    else:
        if not h_imm:
            errs.append("[protocol-parity] GRANDFATHERED_PARTIAL must remain immutable MappingProxyType")
        if hmeta["gf_mutated"]:
            errs.append("[protocol-parity] forbidden mutation/rebinding of GRANDFATHERED_PARTIAL")
        if bgf is not None:
            if added := sorted(set(hgf) - set(bgf)):
                errs.append(f"[protocol-parity] added GRANDFATHERED_PARTIAL key(s): {added}")
            for k, bv in bgf.items():
                if k in hgf and hgf[k] > bv:
                    errs.append(f"[protocol-parity] raised GRANDFATHERED_PARTIAL[{k!r}]: {bv}->{hgf[k]}")
    hfn = hfns.get("assert_family_closure")  # type: ignore[union-attr]
    bfn = bfns.get("assert_family_closure")  # type: ignore[union-attr]
    if hfn is None or _is_gutted_guard_fn(hfn):
        errs.append("[protocol-parity] removed/gutted assert_family_closure")
    else:
        names = {n.id for n in ast.walk(hfn) if isinstance(n, ast.Name)}
        if "GRANDFATHERED_PARTIAL" not in names or not (
            "AssertionError" in names or any(isinstance(n, ast.Assert) for n in ast.walk(hfn))
        ):
            errs.append("[protocol-parity] weakened assert_family_closure contract")
        if bfn is not None:
            b_raises = sum(1 for n in ast.walk(bfn) if isinstance(n, (ast.Raise, ast.Assert)))
            h_raises = sum(1 for n in ast.walk(hfn) if isinstance(n, (ast.Raise, ast.Assert)))
            if h_raises < b_raises:
                errs.append(f"[protocol-parity] shrunk assert_family_closure checks: {b_raises}->{h_raises}")
    htruly = hfns.get("_is_truly_native")  # type: ignore[union-attr]
    if "_is_truly_native" in bfns:  # type: ignore[operator]
        if htruly is None:
            errs.append("[protocol-parity] removed _is_truly_native")
        else:
            is_stub = (
                len(htruly.body) == 1
                and isinstance(htruly.body[0], ast.Return)
                and not (isinstance(htruly.body[0].value, ast.BoolOp) and isinstance(htruly.body[0].value.op, ast.And))
            ) or (not htruly.body or all(isinstance(s, ast.Pass) for s in htruly.body))
            lits = {n.value for n in ast.walk(htruly) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
            if is_stub:
                errs.append("[protocol-parity] gutted _is_truly_native")
            elif miss := [k for k in ("compiled", *WITNESS_KEYS) if k not in lits]:
                errs.append(f"[protocol-parity] _is_truly_native missing witness key(s): {miss}")
    if "test_active_native_probe_self_test" in bfns:  # type: ignore[operator]
        hprobe = hfns.get("test_active_native_probe_self_test")  # type: ignore[union-attr]
        if hprobe is None or _is_gutted_guard_fn(hprobe):
            errs.append("[protocol-parity] removed/gutted test_active_native_probe_self_test")
        elif not any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_is_truly_native"
            for n in ast.walk(hprobe)
        ):
            errs.append("[protocol-parity] test_active_native_probe_self_test no longer calls _is_truly_native")
    for cname, (blen, bmembers) in bconsts.items():
        if cname not in hconsts:
            errs.append(f"[protocol-parity] removed family constant {cname}")
            continue
        hlen, hmembers = hconsts[cname]
        if hlen < blen:
            errs.append(f"[protocol-parity] shrunk family constant {cname}: {blen}->{hlen}")
        if bmembers is not None and (hmembers is None or not bmembers.issubset(hmembers)):
            missing = sorted(bmembers - (hmembers or frozenset()))
            errs.append(f"[protocol-parity] dropped/substituted member(s) in {cname}: {missing}")
    if hcalls < bcalls:
        errs.append(f"[protocol-parity] removed assert_family_closure call site(s): {bcalls}->{hcalls}")
    return errs


def _parse_charter_state(rel: str, src: str) -> tuple[dict[str, int], dict[str, int], set[str], set[str]]:
    clean = re.sub(r"<!--[\s\S]*?-->", "", src)
    sec_nonempty: dict[str, int] = {}
    counts = {"iron_laws": 0, "p0": 0, "p1": 0, "cadence": 0}
    titles: set[str] = set()
    obligations: set[str] = set()
    req_secs = set(CHARTER_REQUIRED_SECTIONS.get(rel, ()))
    cur = ""
    bold_lead_re = re.compile(r"^-\s+\*\*([^*]+?)\*\*")
    colon_lead_re = re.compile(r"^-\s+([^:`\n]{3,48}):")
    lines = clean.splitlines()
    unfenced_idx = {idx for idx, _ in _unfenced(lines)}
    for idx, raw in enumerate(lines, 1):
        s = raw.strip()
        if not s:
            continue
        if idx not in unfenced_idx:
            if cur == "## Local Gates" and not _FENCE_RE.match(raw):
                sec_nonempty[cur] = sec_nonempty.get(cur, 0) + 1
            continue
        if s.startswith("## "):
            cur = s
            sec_nonempty.setdefault(cur, 0)
            continue
        if cur:
            sec_nonempty[cur] = sec_nonempty.get(cur, 0) + 1
        if cur in req_secs and raw.startswith("- "):
            obligations.add(" ".join(raw.split()))
        if rel == "AGENTS.md" and cur == "## Iron Laws" and raw.startswith("- "):
            counts["iron_laws"] += 1
            if cm := colon_lead_re.match(raw):
                titles.add(cm.group(1).strip().lower())
        elif rel == ".agentic-review.md" and cur in ("## Audit Checklist", "## Independent Review Cadence"):
            if bm := bold_lead_re.match(raw):
                lead = bm.group(1).strip().rstrip(".:")
                titles.add(lead.lower())
                if cur == "## Audit Checklist":
                    if lead.startswith(("P0 —", "P0 -")):
                        counts["p0"] += 1
                    elif lead.startswith(("P1 —", "P1 -")):
                        counts["p1"] += 1
                else:
                    counts["cadence"] += 1
    return sec_nonempty, counts, titles, obligations


def _audit_charter_diff(rel: str, base_src: str, head_src: str) -> list[str]:
    errs: list[str] = []
    req = CHARTER_REQUIRED_SECTIONS.get(rel, ())
    b_sec, b_cnt, b_titles, b_obs = _parse_charter_state(rel, base_src)
    h_sec, h_cnt, h_titles, h_obs = _parse_charter_state(rel, head_src)
    h_clean = re.sub(r"<!--[\s\S]*?-->", "", head_src)
    b_clean = re.sub(r"<!--[\s\S]*?-->", "", base_src)
    for sec in req:
        if sec in b_sec and sec not in h_sec:
            errs.append(f"[charter] removed required section {sec!r} from {rel}")
        elif sec in h_sec and b_sec.get(sec, 0) > 0 and h_sec.get(sec, 0) == 0:
            errs.append(f"[charter] emptied required section {sec!r} in {rel}")
    for key, b_val in b_cnt.items():
        if b_val > 0 and h_cnt[key] < b_val:
            errs.append(f"[charter] shrunk {rel} {key} obligations ({b_val}->{h_cnt[key]})")
    if dropped_titles := sorted(b_titles - h_titles):
        errs.append(f"[charter] dropped/renamed obligation heading(s) in {rel}: {dropped_titles}")
    if altered_obs := sorted(b_obs - h_obs):
        errs.append(
            f"[charter] modified/removed {len(altered_obs)} existing obligation(s) in {rel}: {altered_obs[0][:96]!r}"
        )
    for anchor in CHARTER_REQUIRED_ANCHORS.get(rel, ()):
        if anchor in b_clean and anchor not in h_clean:
            errs.append(f"[charter] removed mandatory invariant anchor {anchor!r} from {rel}")
    return errs


def _audit_charter_tree_modes(git_dir: str, base: str, head: str, touched: list[str]) -> list[str]:
    import subprocess
    watch = {"AGENTS.md", "CLAUDE.md", ".agentic-review.md"}
    if not (watch & set(touched)):
        return []

    def tree_modes(rev: str) -> dict[str, str]:
        raw = subprocess.check_output(
            ["git", "-C", git_dir, "ls-tree", rev, "--", "AGENTS.md", "CLAUDE.md", ".agentic-review.md"],
            text=True,
        )
        out: dict[str, str] = {}
        for ln in raw.splitlines():
            if ln.strip():
                meta, path = ln.split("\t", 1)
                out[path] = meta.split()[0]
        return out

    b_modes = tree_modes(base)
    h_modes = tree_modes(head)
    errs: list[str] = []
    for reg in ("AGENTS.md", ".agentic-review.md"):
        if reg in b_modes and h_modes.get(reg) not in ("100644", "100755"):
            errs.append(f"[charter] {reg} must remain a regular file (got mode {h_modes.get(reg)!r})")
    if "CLAUDE.md" in b_modes:
        if h_modes.get("CLAUDE.md") != "120000":
            errs.append(f"[charter] CLAUDE.md must remain a git symlink (120000), got {h_modes.get('CLAUDE.md')!r}")
        elif _git_show(git_dir, head, "CLAUDE.md") != "AGENTS.md":
            errs.append("[charter] CLAUDE.md symlink target must remain 'AGENTS.md'")
    return errs


def check_diff(
    git_dir: str,
    base: str,
    head: str,
    *,
    paths_approved: bool = False,
    pr_number: int | None = None,
    council_outcome_approved: bool = False,
    head_module_sloc: dict[str, int] | None = None,
    consumer_merged_sha: str | None = None,
) -> dict:
    """Audit merge-base..head with v16.ratchet.v2 per-module caps, c_island whitelist, and two-stage Grants."""
    import ast
    import json
    import tomllib

    mb, entries = _git_diff_entries(git_dir, base, head)
    paths = sorted({p for _, o, n in entries for p in (o, n)})
    eng_p = sorted({p for p in paths if p.startswith(ENG_PFX) or p in ENG_EXACT})
    bench_p = sorted({p for p in paths if p.startswith("bench/") and p != "bench/ratchet.json"})
    non_gov_p = sorted(set(eng_p) | set(bench_p) | {p for p in paths if p.startswith(".cargo/")})

    def show(rev: str, rel: str) -> str:
        return _git_show(git_dir, rev, rel)

    def load_toml(rev: str, rel: str) -> dict:
        return tomllib.loads(show(rev, rel))

    v: list[str] = []
    valid_settlement = False
    trusted_globs, trust_errs = _load_base_trusted_globs(git_dir, base)
    v.extend(trust_errs)
    trusted_re = _globs(trusted_globs)
    trusted_paths = sorted(p for p in paths if trusted_re and trusted_re.match(p))

    for st, op, np in entries:
        is_mod = st in ("M", "R")
        if (st == "D" or (st == "R" and np != op)) and op in PROTECTED:
            v.append(f"{PROTECTED[op]} deleted/renamed {op}")
            if st == "D":
                continue
        if op.startswith(".cargo/") or np.startswith(".cargo/"):
            if st == "D":
                v.append(f"[cargo-config] deleted {op}")
            else:
                hb = show(head, np)
                sc = re.sub(r"#[^\n]*", "", hb)
                if re.search(r"cap-lints|rustc[-_]wrapper|rustc[-_]workspace[-_]wrapper", sc, re.I) or re.search(
                    r"^\s*\[source\b", sc, re.M
                ):
                    v.append(f"[cargo-config] forbidden directive in {np}")
                elif is_mod and op.startswith(".cargo/"):
                    try:
                        if _cargo_config_weakened(load_toml(mb, op), tomllib.loads(hb)):
                            v.append(f"[cargo-config] weakened {np}")
                    except tomllib.TOMLDecodeError:
                        v.append(f"[cargo-config] invalid TOML in {np}")
        if np in ("rustfmt.toml", ".rustfmt.toml") and st != "D":
            try:
                nt = load_toml(head, np)
            except tomllib.TOMLDecodeError:
                v.append(f"[rustfmt] invalid TOML in {np}")
            else:
                if nt.get("disable_all_formatting") is True or (
                    isinstance(nt.get("max_width"), int) and nt["max_width"] > 100
                ):
                    v.append(f"[rustfmt] weakened {np}")
                elif is_mod and op in ("rustfmt.toml", ".rustfmt.toml"):
                    ot = load_toml(mb, op)
                    if "max_width" in ot and (
                        not isinstance(nt.get("max_width"), int) or nt["max_width"] > ot["max_width"]
                    ):
                        v.append(f"[rustfmt] raised/removed max_width in {np}")
        if "Cargo.toml" in (op, np) and is_mod:
            try:
                ol = load_toml(mb, op).get("workspace", {}).get("lints", {})
                nl = load_toml(head, np).get("workspace", {}).get("lints", {})
            except tomllib.TOMLDecodeError:
                v.append(f"[lints] invalid TOML in {np}")
            else:
                for tool_name, tbl in ol.items():
                    if isinstance(tbl, dict):
                        for lint_name, lint_val in tbl.items():
                            rk = _lint_level(lint_val)
                            if rk >= 2 and _lint_level(nl.get(tool_name, {}).get(lint_name, "allow")) < rk:
                                v.append(f"[lints] weakened [workspace.lints.{tool_name}].{lint_name}")
        if re.match(r"^crates/[^/]+/Cargo\.toml$", np) and st != "D":
            try:
                member_cfg = load_toml(head, np)
            except tomllib.TOMLDecodeError:
                v.append(f"[lints] invalid TOML in {np}")
            else:
                if member_cfg.get("lints", {}).get("workspace") is not True:
                    v.append(f"[lints] {np} missing [lints] workspace = true")
        if (op in ("clippy.toml", ".clippy.toml") or np in ("clippy.toml", ".clippy.toml")) and is_mod:
            try:
                oc, nc = load_toml(mb, op), load_toml(head, np)
            except tomllib.TOMLDecodeError:
                v.append(f"[lints] invalid TOML in {np}")
            else:
                for k in ("disallowed-types", "disallowed-methods"):
                    old_s = {e["path"] if isinstance(e, dict) else str(e) for e in oc.get(k, ())}
                    new_s = {e["path"] if isinstance(e, dict) else str(e) for e in nc.get(k, ())}
                    if rem := sorted(old_s - new_s):
                        v.append(f"[lints] removed from {np} {k}: {rem}")
        if op.startswith("tests/") and op != "tests/_witness.py" and (
            st == "D"
            or (st == "R" and (not np.startswith("tests/") or (op.endswith(".py") and not np.endswith(".py"))))
        ):
            v.append(f"[test-integrity] deleted/renamed {op}")
        elif op.startswith("tests/test_") and op.endswith(".py") and not (
            np.startswith("tests/test_") and np.endswith(".py")
        ):
            v.append(f"[test-integrity] deleted/renamed {op}")
        elif np.startswith("tests/") and np.endswith(".py") and np != "tests/_witness.py" and st != "D":
            try:
                head_src = show(head, np)
                hs = _audit_py_source(head_src, np, check_witness=False, ban_redef=True)
            except SyntaxError as exc:
                v.append(f"[test-integrity] syntax error in {np}: {exc}")
            else:
                v.extend(hs["redefs"])
                v.extend(_check_py_test_names_src(head_src, np))
                if np.startswith("tests/test_"):
                    if hs["gutted"]:
                        v.append(f"[test-integrity] gutted {np}: {hs['gutted']}")
                    if is_mod:
                        bs = _audit_py_source(show(mb, op), op, check_witness=False, ban_redef=False)
                        if hs["active"] < bs["active"] or hs["skipped"] > bs["skipped"]:
                            v.append(f"[test-integrity] shrunk/skipped {np}")
                        for fn, on in bs["fn_asserts"].items():
                            if hs["fn_asserts"].get(fn, -1) < on:
                                v.append(f"[test-integrity] deleted/shrunk {np}::{fn}")
        if np.startswith("crates/") and np.endswith(".rs") and st != "D":
            v.extend(_check_rust_test_names_src(show(head, np), np))
        if "tests/_witness.py" in (op, np) and is_mod:
            try:
                head_src = show(head, np)
                v.extend(_check_py_test_names_src(head_src, np))
                head_ast = ast.parse(head_src)
            except SyntaxError as exc:
                v.append(f"[witness] syntax error in {np}: {exc}")
            else:
                wfn = next(
                    (n for n in head_ast.body if isinstance(n, ast.FunctionDef) and n.name == "assert_native_witness"),
                    None,
                )
                if wfn is None:
                    v.append("[witness] removed assert_native_witness")
                else:
                    strs = {n.value for n in ast.walk(wfn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
                    if miss := [k for k in ("compiled", *WITNESS_KEYS) if k not in strs]:
                        v.append(f"[witness] missing Iron-Law check(s): {miss}")
                    base_wfn = next(
                        (
                            n for n in ast.parse(show(mb, op)).body
                            if isinstance(n, ast.FunctionDef) and n.name == "assert_native_witness"
                        ),
                        None,
                    )
                    if base_wfn is not None and _count_fn_asserts(wfn) < _count_fn_asserts(base_wfn):
                        v.append("[witness] shrunk assertions in assert_native_witness")
        if "tests/test_protocol_parity.py" in (op, np) and is_mod:
            v.extend(_audit_protocol_parity_diff(show(mb, op), show(head, np)))
        if "crates/v16-macros/tests/governance.rs" in (op, np) and is_mod:
            bt, bi = _rust_test_map(show(mb, op))
            hm, hi = _rust_test_map(show(head, np))
            if hi > bi:
                v.append(f"[governance] added #[ignore] in governance.rs ({bi}->{hi})")
            for tn, (cnt, bcfg) in bt.items():
                head_entry = hm.get(tn)
                if head_entry is None or head_entry[0] < cnt:
                    v.append(f"[governance] deleted/shrunk governance.rs::{tn}")
                elif head_entry[1] != bcfg and head_entry[1] != ():
                    v.append(f"[governance] gated governance.rs::{tn} ({bcfg}->{head_entry[1]})")
        if "tools/repo_guard.py" in (op, np) and is_mod:
            try:
                ot, nt = ast.parse(show(mb, op)), ast.parse(show(head, np))
            except SyntaxError as exc:
                v.append(f"[governance] syntax error in tools/repo_guard.py: {exc}")
            else:
                nfns = {
                    n.name: n for n in nt.body
                    if isinstance(n, ast.FunctionDef)
                    and (n.name in ("main", "classify_diff") or n.name.startswith(("check_", "_audit_")))
                }
                base_fns = sorted(
                    n.name for n in ot.body
                    if isinstance(n, ast.FunctionDef)
                    and (n.name in ("main", "classify_diff") or n.name.startswith(("check_", "_audit_")))
                )
                for fn in base_fns:
                    weakened = fn not in nfns or (
                        _classify_diff_weakened(nfns[fn])
                        if fn == "classify_diff"
                        else _is_gutted_guard_fn(nfns[fn])
                    )
                    if weakened:
                        v.append(f"[governance] removed/gutted {fn} in tools/repo_guard.py")
        if np in ("AGENTS.md", ".agentic-review.md") and is_mod and op == np:
            v.extend(_audit_charter_diff(np, show(mb, op), show(head, np)))
        if "bench/ratchet.json" in (op, np) and is_mod:
            try:
                oj, nj = _json_loads_strict(show(mb, op)), _json_loads_strict(show(head, np))
            except (json.JSONDecodeError, ValueError) as exc:
                v.append(f"[ratchet] invalid JSON in bench/ratchet.json: {exc}")
            else:
                if oj.get("schema") == "v16.ratchet.v2" or nj.get("schema") == "v16.ratchet.v2":
                    v.extend(_validate_ratchet_v2_schema(nj))
                    o_caps, o_err = _validate_module_caps(oj.get("module_caps"), "base module_caps")
                    n_caps, n_err = _validate_module_caps(nj.get("module_caps"), "head module_caps")
                    o_grant = oj.get("sloc_council")
                    n_grant = nj.get("sloc_council")
                    if o_err is None and n_err is None and o_caps is not None and n_caps is not None:
                        if o_grant is None and isinstance(n_grant, dict):
                            # Stage 1 Grant: permanent module_caps MUST remain strictly unchanged.
                            for mod in ALL_MODULES:
                                if n_caps[mod] != o_caps[mod]:
                                    v.append(
                                        f"[ratchet] Stage-1 Grant must leave permanent module_caps[{mod}] unchanged: "
                                        f"{o_caps[mod]}->{n_caps[mod]}"
                                    )
                            reason = _validate_sloc_grant(
                                n_grant,
                                o_caps,
                                non_gov_paths=non_gov_p,
                                paths_approved=paths_approved,
                                git_dir=git_dir,
                                mb=mb,
                            )
                            if reason is not None:
                                v.append(f"[ratchet] invalid Stage-1 sloc_council Grant ({reason})")
                        elif isinstance(o_grant, dict) and n_grant is None:
                            reason = _validate_grant_settlement(
                                o_caps,
                                nj,
                                n_caps,
                                o_grant,
                                non_gov_paths=non_gov_p,
                                paths_approved=paths_approved,
                                git_dir=git_dir,
                                mb=mb,
                                consumer_merged_sha=consumer_merged_sha,
                            )
                            if reason is not None:
                                v.append(f"[ratchet] invalid Grant settlement ({reason})")
                            else:
                                valid_settlement = True
                        elif isinstance(o_grant, dict) and isinstance(n_grant, dict):
                            if n_grant != o_grant:
                                v.append("[ratchet] cannot mutate active sloc_council Grant in place")
                            for mod in ALL_MODULES:
                                if n_caps[mod] > o_caps[mod]:
                                    v.append(
                                        f"[ratchet] raised module_caps[{mod}] while Grant active: "
                                        f"{o_caps[mod]}->{n_caps[mod]}"
                                    )
                        else:
                            for mod in ALL_MODULES:
                                if n_caps[mod] > o_caps[mod]:
                                    v.append(
                                        f"[ratchet] raised module_caps[{mod}] without Stage-1 Grant + settlement: "
                                        f"{o_caps[mod]}->{n_caps[mod]}"
                                    )
                    elif n_err is None and n_caps is not None and oj.get("schema") != "v16.ratchet.v2":
                        # One-time v1 -> v2 schema adoption: keep core/stdlib derived sum <= v1 ceiling.
                        if not paths_approved or non_gov_p:
                            v.append("[ratchet] v1->v2 schema adoption requires pure-governance approval")
                        core_sum = sum(n_caps[m] for m in CORE_MODULES)
                        if isinstance(oj.get("max_core_sloc"), int) and core_sum > oj["max_core_sloc"]:
                            v.append(f"[ratchet] v2 core sum {core_sum} > v1 max_core_sloc {oj['max_core_sloc']}")
                        if isinstance(oj.get("max_stdlib_sloc"), int) and n_caps["stdlib_math"] > oj["max_stdlib_sloc"]:
                            v.append(
                                f"[ratchet] v2 stdlib_math {n_caps['stdlib_math']} > v1 max_stdlib_sloc {oj['max_stdlib_sloc']}"
                            )
                    for k, ov in oj.items():
                        if k.startswith("max_") and k not in SLOC_COUNCIL_KEYS and _is_finite_num(ov):
                            nv = nj.get(k)
                            valid = _is_exact_int(nv) if _is_exact_int(ov) else _is_finite_num(nv)
                            if not valid or nv > ov:
                                v.append(f"[ratchet] raised/removed/invalid ceiling {k}: {ov}->{nv}")
                else:
                    for k, ov in oj.items():
                        if k.startswith("max_") and _is_finite_num(ov):
                            nv = nj.get(k)
                            valid = _is_exact_int(nv) if _is_exact_int(ov) else _is_finite_num(nv)
                            if not valid or nv > ov:
                                v.append(f"[ratchet] raised/removed/invalid ceiling {k}: {ov}->{nv}")
                if add_e := sorted(
                    set(nj.get("grandfathered_dead_env_vars", ())) - set(oj.get("grandfathered_dead_env_vars", ()))
                ):
                    v.append(f"[ratchet] added grandfathered_dead_env_vars: {add_e}")
                new_tiers = nj.get("tiers", {})
                if not isinstance(new_tiers, dict):
                    new_tiers = {}
                old_tiers = oj.get("tiers", {})
                if isinstance(old_tiers, dict):
                    for t in sorted(set(old_tiers) - set(new_tiers)):
                        v.append(f"[ratchet] dropped tier {t} from bench/ratchet.json")
                all_secs = [("overall", oj.get("overall", {}), nj.get("overall", {}))]
                if isinstance(old_tiers, dict):
                    all_secs.extend(
                        (f"tiers.{t}", tv, new_tiers.get(t, {}))
                        for t, tv in old_tiers.items()
                        if t in new_tiers
                    )
                for sec, os_, ns_ in all_secs:
                    if isinstance(os_, dict) and "total_cases" in os_:
                        ot = os_["total_cases"]
                        nt = ns_.get("total_cases") if isinstance(ns_, dict) else None
                        if type(nt) is not int or nt < ot:
                            v.append(f"[ratchet] lowered/removed {sec}.total_cases: {ot}->{nt}")
                is_refactor = (
                    nj.get("ratchet_mode") == "refactor"
                    and isinstance(nj.get("phase"), str)
                    and bool(nj["phase"].strip())
                )
                for sec, os_, ns_ in all_secs:
                    if not isinstance(ns_, dict):
                        ns_ = {}
                    for fk in ("min_geomean_speedup", "min_native_count"):
                        if fk not in os_:
                            continue
                        nv = ns_.get(fk)
                        valid = _is_exact_int(nv) if fk == "min_native_count" else _is_finite_num(nv)
                        if not valid:
                            v.append(f"[ratchet] invalid {sec}.{fk}: {nv!r}")
                        elif not is_refactor and nv < os_[fk]:
                            v.append(f"[ratchet] lowered/invalid {sec}.{fk} without refactor+phase")

    c_errs, _ = _audit_c_island_tree(git_dir, head)
    v.extend(c_errs)
    try:
        base_ratchet = _json_loads_strict(show(base, "bench/ratchet.json"))
    except Exception:
        base_ratchet = {}
    if (
        not valid_settlement
        and isinstance(base_ratchet, dict)
        and base_ratchet.get("schema") == "v16.ratchet.v2"
    ):
        b_caps, b_err = _validate_module_caps(base_ratchet.get("module_caps"), "base module_caps")
        if b_err is None and b_caps is not None:
            if head_module_sloc is not None:
                measured = dict(head_module_sloc)
                m_errs: list[str] = []
            else:
                measured, m_errs = _measure_module_sloc_from_git(git_dir, head)
                v.extend(m_errs)
            base_measured, b_m_errs = _measure_module_sloc_from_git(git_dir, base)
            if not m_errs or head_module_sloc is not None:
                v.extend(
                    _check_module_sloc_against_caps(
                        measured,
                        b_caps,
                        base_ratchet.get("sloc_council"),
                        pr_number=pr_number,
                        council_outcome_approved=council_outcome_approved,
                        base_module_sloc=base_measured if not b_m_errs else None,
                    )
                )

    v.extend(_audit_charter_tree_modes(git_dir, mb, head, paths))
    if not paths_approved:
        for p in trusted_paths:
            if not p.startswith("tests/") and p != "bench/ratchet.json":
                v.append(f"[trusted-files] modified protected path without label: {p}")

    if eng_p and bench_p:
        v.append(f"[bench-isolation] mixed engine ({len(eng_p)}) and bench/** ({len(bench_p)})")
    return {
        "ok": not v,
        "merge_base": mb,
        "paths": paths,
        "engine_paths": eng_p,
        "bench_paths": bench_p,
        "trusted_paths": trusted_paths,
        "violations": v,
    }


def _apply_rust_sloc_authority(root: str, sloc: dict) -> None:
    if not sloc.get("rust_cfg_test_authority") or sloc.get("parse_errors"):
        return
    import subprocess
    env = dict(os.environ)
    venv_py = os.path.join(root, ".venv", "bin", "python")
    if not env.get("PYO3_PYTHON") and os.path.isfile(venv_py):
        env["PYO3_PYTHON"] = venv_py
    proc = subprocess.run(
        [
            "cargo", "test", "--offline", "-q", "-p", "v16-macros", "--test", "governance",
            "--", "--exact", "workspace_sloc_and_rust_test_names", "--nocapture",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout + proc.stderr
    m = re.search(
        r"governance_sloc: core=(\d+)/\d+ stdlib=(\d+)/\d+ cfg_test_ex=(\d+) core / (\d+) stdlib"
        r"(?:\s+crates_excl=([A-Za-z0-9_,=-]*))?",
        out,
    )
    if m is None:
        sloc["parse_errors"].append(
            f"anti-magic[sloc-authority]: governance.rs failed (rc={proc.returncode}): {out.strip()[-240:]}"
        )
        return
    core_prod, std_prod, excl_core, excl_std = (int(m.group(i)) for i in range(1, 5))
    crates_excl: dict[str, int] = {}
    if m.group(5):
        for part in m.group(5).split(","):
            if "=" in part:
                cname, val = part.split("=", 1)
                crates_excl[cname] = int(val)
    sloc["raw_total_code"] = sloc["total"]["code"]
    sloc["raw_stdlib_code"] = sloc["stdlib_sloc"]["code"]
    sloc["total"]["code"] = core_prod
    sloc["stdlib_sloc"]["code"] = std_prod
    sloc["rust_sloc"]["code"] = sloc["rust_sloc"]["code"] - excl_core
    sloc["excluded_test_code"] = excl_core
    sloc["excluded_stdlib_test_code"] = excl_std
    for cname, ex in crates_excl.items():
        if cname in sloc["rust_sloc"]["crates"]:
            sloc["rust_sloc"]["crates"][cname]["code"] -= ex
        sub_key = cname.removeprefix("v16-")
        if sub_key in sloc["subsystems"]:
            sloc["subsystems"][sub_key]["code"] -= ex
    if proc.returncode != 0:
        # Preserve authoritative production counts while surfacing the ceiling/policy verdict.
        verdict = [
            ln.strip()
            for ln in out.splitlines()
            if ln.strip().startswith(("anti-magic[", "test-naming["))
        ]
        if verdict:
            sloc["parse_errors"].extend(verdict)
        else:
            sloc["parse_errors"].append(
                f"anti-magic[sloc-authority]: governance.rs failed (rc={proc.returncode})"
            )


def main(argv: list[str] | None = None) -> int:
    gc.disable()
    av, flags, i = list(sys.argv[1:] if argv is None else argv), set(), 0
    opts = {
        "--root": os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "--git-dir": None,
        "--base": None,
        "--head": "HEAD",
        "--trusted-governance": None,
        "--pr-number": None,
        "--council-outcome": None,
        "--head-sloc-json": None,
        "--consumer-merged-sha": None,
    }
    while i < len(av):
        if av[i] in opts:
            if i + 1 == len(av):
                sys.stderr.write(f"ERROR: missing value for {av[i]}\n")
                return 2
            opts[av[i]] = av[i + 1]
            i += 2
        elif av[i] in ("--sloc", "--measure-git-sloc", "--check-diff", "--check-test-diff", "--classify-diff", "--json"):
            flags.add(av[i])
            i += 1
        else:
            sys.stderr.write(f"ERROR: unknown arg {av[i]!r}\n")
            return 2
    root, gdir, as_json = os.path.realpath(opts["--root"]), os.path.realpath(opts["--git-dir"] or opts["--root"]), "--json" in flags
    approval = opts["--trusted-governance"]
    if approval is not None and (
        approval not in ("approved", "unapproved")
        or not flags & {"--check-diff", "--check-test-diff"}
        or flags & {"--classify-diff", "--sloc", "--measure-git-sloc"}
    ):
        sys.stderr.write("ERROR: --trusted-governance approved|unapproved requires a diff check\n")
        return 2
    outcome_approval = opts["--council-outcome"]
    if outcome_approval is not None and (
        outcome_approval not in ("approved", "unapproved")
        or not flags & {"--check-diff", "--check-test-diff"}
        or flags & {"--classify-diff", "--sloc", "--measure-git-sloc"}
    ):
        sys.stderr.write("ERROR: --council-outcome approved|unapproved requires a diff check\n")
        return 2
    pr_num: int | None = None
    if opts["--pr-number"] is not None:
        try:
            pr_num = int(opts["--pr-number"])
        except ValueError:
            sys.stderr.write("ERROR: --pr-number must be an integer\n")
            return 2
    if "--measure-git-sloc" in flags:
        import json

        mods, m_errs = _measure_module_sloc_from_git(gdir, opts["--head"])
        if m_errs:
            for e in m_errs:
                sys.stderr.write(f"ERROR: {e}\n")
            return 1
        print(json.dumps(mods, indent=2))
        return 0
    if flags & {"--classify-diff", "--check-diff", "--check-test-diff"}:
        import json
        if not opts["--base"]:
            sys.stderr.write("ERROR: --base <ref> required\n")
            return 2
        if "--classify-diff" in flags:
            res = classify_diff(gdir, opts["--base"], opts["--head"])
            print(json.dumps(res, indent=2))
            return 0
        head_sloc_map: dict[str, int] | None = None
        if opts["--head-sloc-json"] is not None:
            with open(opts["--head-sloc-json"], encoding="utf-8") as f:
                loaded = json.load(f)
            if not isinstance(loaded, dict):
                sys.stderr.write("ERROR: --head-sloc-json must be a JSON object\n")
                return 2
            head_sloc_map = loaded
        res = check_diff(
            gdir,
            opts["--base"],
            opts["--head"],
            paths_approved=approval == "approved",
            pr_number=pr_num,
            council_outcome_approved=outcome_approval == "approved",
            head_module_sloc=head_sloc_map,
            consumer_merged_sha=opts["--consumer-merged-sha"],
        )
        if approval is not None:
            res["trusted_governance"] = approval
        if as_json:
            print(json.dumps(res, indent=2))
        else:
            details = "".join(f"\n  {x}" for x in res["violations"])
            print(
                f"check-diff ok={res['ok']} merge_base={res['merge_base'][:12]} "
                f"paths={len(res['paths'])} violations={len(res['violations'])}{details}"
            )
        return 0 if res["ok"] else 1
    if not os.path.isfile(os.path.join(root, "policy.toml")):
        sys.stderr.write(f"ERROR: missing policy.toml in {root}\n")
        return 1
    import json
    import tomllib
    files, sizes = _scan_files(root)
    cache: dict[str, str] = {}
    stripped: dict[str, str] = {}
    policy = tomllib.loads(_read(root, "policy.toml", cache))
    if "--sloc" in flags:
        sloc = compute_sloc(root, files, policy, cache, stripped)
        _apply_rust_sloc_authority(root, sloc)
        t, r, s = sloc["total"], sloc["rust_sloc"], sloc["stdlib_sloc"]
        parse_errs = sloc.get("parse_errors", [])
        if as_json:
            print(json.dumps(sloc, indent=2))
        else:
            for e in parse_errs:
                sys.stderr.write(f"ERROR: {e}\n")
            raw_tot = f", raw={sloc['raw_total_code']}" if "raw_total_code" in sloc else ""
            raw_std = f", raw={sloc['raw_stdlib_code']}" if "raw_stdlib_code" in sloc else ""
            print(f"Core Engine SLOC (Rust + C11 island): {t['code']} code / {t['total']} total ({t['files']} files{raw_tot})")
            print(f"  stdlib_sloc : {s['code']:6d} code / {s['total']:6d} total ({s['files']} files{raw_std})")
            print(f"  rust_sloc   : {r['code']:6d} code / {r['total']:6d} total ({r['files']} files)")
            print(
                f"  cfg_test_ex : {sloc['excluded_test_code']:6d} core / "
                f"{sloc['excluded_stdlib_test_code']:6d} stdlib "
                f"({'authority: governance.rs' if sloc.get('rust_cfg_test_authority') else '#[cfg(test)] mod'})"
            )
            for k, sub in list(sloc["subsystems"].items()) + [(f"rust:{c}", cs) for c, cs in r["crates"].items()]:
                print(f"  {k:12s}: {sub['code']:6d} code / {sub['total']:6d} total ({sub['files']} files)")
        return 1 if parse_errs else 0
    ast_items = [("test", r) for r in files if r.startswith("tests/") and r.endswith(".py")]
    semi_items = [
        ("semi", r)
        for r in files
        if r.endswith(".py") and (r.startswith("python/") or (r.startswith("tools/") and "/" not in r[6:]))
    ]

    ratchet = json.loads(_read(root, "bench/ratchet.json", cache)) if os.path.isfile(os.path.join(root, "bench/ratchet.json")) else {}

    def run_aux(c: dict[str, str]):
        return (
            check_boundaries(root, files, policy, c)
            + check_licenses_and_symlinks(root, files, policy, c)
            + check_markdown(root, files, c),
            check_file_size_triggers(root, files, policy, ratchet, sizes),
        )
    workers = aux = None
    if hasattr(os, "fork") and len(ast_items) >= 6:
        import ast as _ast
        del _ast
        gc.freeze()
        buckets: list[list[tuple[str, str]]] = [[] for _ in range(5)]
        loads = [0] * 5
        for item in sorted(ast_items + semi_items, key=lambda x: sizes[x[1]] if x[0] == "test" else sizes[x[1]] // 4, reverse=True):
            idx = loads.index(min(loads))
            buckets[idx].append(item)
            loads[idx] += sizes[item[1]] if item[0] == "test" else sizes[item[1]] // 4
        workers = [_fork(lambda b=b: _run_ast_batch(root, b)) for b in buckets if b]
        aux = _fork(lambda: run_aux({}))
    sloc = compute_sloc(root, files, policy, cache, stripped)
    errors = (
        check_bench_identifiers(root, files, policy, cache, stripped)
        + check_core_sloc_ceiling(sloc, ratchet)
        + check_c_island_layout(root)
        + check_cargo_lock(root, cache)
        + check_version_parity(root, cache)
        + check_orphaned_tests(root, files, cache)
        + check_test_naming(root, files, cache)
    )
    e_errs, warns = check_dead_env_vars(root, files, ratchet, cache)
    errors.extend(e_errs)
    a_errs, size_warns = _join(aux) if aux is not None else run_aux(cache)
    errors.extend(a_errs)
    warns.extend(msg for _, msg in size_warns)
    if workers is None:
        errors.extend(check_no_semicolon_packing(root, files, cache))
    t_errs, af_n, ie_n = check_python_tests(root, files, ratchet, workers)
    errors.extend(t_errs)
    rep = {
        "ok": not errors,
        "errors": errors,
        "warnings": warns,
        "error_count": len(errors),
        "bare_assert_false_compiled": af_n,
        "except_import_error_pass": ie_n,
        "sloc": sloc,
    }
    if as_json:
        print(json.dumps(rep, indent=2))
    else:
        for w in warns:
            print(f"WARN: {w}")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            for rel, msg in size_warns:
                print(f"::warning file={rel}::{msg}")
        for e in errors:
            print(f"ERROR: {e}")
        t, r, s = sloc["total"], sloc["rust_sloc"], sloc["stdlib_sloc"]
        sloc_note = " (raw; exact via governance.rs)" if sloc.get("rust_cfg_test_authority") else ""
        print(
            f"repo_guard: ok={rep['ok']} errors={len(errors)} warnings={len(warns)} "
            f"core_sloc={t['code']}{sloc_note} stdlib_sloc={s['code']} rust_sloc={r['code']} ({t['files']} files) "
            f"bare_af={af_n} import_pass={ie_n}"
        )
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
