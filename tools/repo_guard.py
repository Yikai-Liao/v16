# SPDX-License-Identifier: MIT
"""Offline governance, SLOC, lockfile, witness, size-trigger, and monotonic diff gate."""

from __future__ import annotations

import gc
import marshal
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
    "tests/test_315t_reclaim_stress.py",
    "tests/test_formal_soundness.py",
    "tests/test_v16.py",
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
    for rel in files:
        if e_re and e_re.match(rel):
            continue
        is_std = bool(std_re and std_re.match(rel))
        ic = bool(c_re and c_re.match(rel)) and not is_std
        ir = bool(r_re and r_re.match(rel)) and not is_std
        if not (is_std or ic or ir):
            continue
        txt = _read(root, rel, cache)
        clean = stripped[rel] = _strip_comments(txt, rel.endswith(".rs"))
        phys, code = len(txt.splitlines()), sum(1 for ln in clean.splitlines() if ln.strip())
        if is_std:
            std["files"] += 1
            std["code"] += code
            std["total"] += phys
            continue
        dst = ([tot] + [by_sub[k] for k, rx in s_res.items() if rx and rx.match(rel)]) if ic else []
        if ir:
            cr = rel.split("/")[1] if rel.startswith("crates/") and "/" in rel[7:] else "root"
            dst.extend((rst, crates.setdefault(cr, {"files": 0, "code": 0, "total": 0})))
        for b in dst:
            b["files"] += 1
            b["code"] += code
            b["total"] += phys
    return {
        "total": tot,
        "stdlib_sloc": std,
        "rust_sloc": {**rst, "crates": dict(sorted(crates.items()))},
        "subsystems": by_sub,
    }


def check_core_sloc_ceiling(sloc: dict, ratchet: dict) -> list[str]:
    errs: list[str] = []
    cap = ratchet.get("max_core_sloc")
    if cap is not None and int(sloc["total"]["code"]) > int(cap):
        errs.append(f"anti-magic[core-sloc]: {sloc['total']['code']} > max_core_sloc {cap}")
    std_cap = ratchet.get("max_stdlib_sloc")
    std_code = int(sloc.get("stdlib_sloc", {}).get("code", 0))
    if std_cap is not None and std_code > int(std_cap):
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


def _strip_rust_comments_and_strings(src: str) -> str:
    """Replace Rust comments and string/char interiors with spaces, preserving line numbers."""
    out: list[str] = []
    n, i = len(src), 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            out.extend((" ", " "))
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out.extend((" ", " "))
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out.extend((" ", " "))
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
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
                j += 1
                end = src.find(close, j)
                stop = n if end == -1 else end
                for k in range(j, stop):
                    out.append("\n" if src[k] == "\n" else " ")
                if end != -1:
                    out.append('"')
                    out.extend(" " * hashes)
                    i = end + len(close)
                else:
                    i = n
                continue
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    out.append(" ")
                    i += 2
                elif c == '"':
                    out.append('"')
                    i += 1
                    break
                else:
                    out.append("\n" if c == "\n" else " ")
                    i += 1
            continue
        if ch == "'" and i + 2 < n:
            if nxt == "\\":
                end = src.find("'", i + 2)
                if end != -1 and end - i <= 12 and "\n" not in src[i:end]:
                    out.append("'")
                    out.extend(" " * (end - i - 1))
                    out.append("'")
                    i = end + 1
                    continue
            elif src[i + 2] == "'" and nxt != "\n":
                out.extend(("'", " ", "'"))
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out)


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
    for rel in files:
        if rel.startswith("crates/") and rel.endswith(".rs"):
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


_SKIP_DECORATOR_RE = re.compile(
    r"^(?:(?:unittest\.)?(?:skip|skipIf|skipUnless|expectedFailure)"
    r"|(?:pytest\.)?mark\.(?:skip\w*|xfail))$"
)


def _ast_dot_name(node) -> str:
    import ast

    if isinstance(node, ast.Attribute):
        lhs = _ast_dot_name(node.value)
        return f"{lhs}.{node.attr}" if lhs else ""
    return node.id if isinstance(node, ast.Name) else ""


def _has_skip_decorator(decs: list) -> bool:
    import ast

    return any(
        _SKIP_DECORATOR_RE.match(_ast_dot_name(d.func if isinstance(d, ast.Call) else d))
        for d in decs
    )


def _audit_py_source(text: str, rel: str, *, check_witness: bool, ban_redef: bool) -> dict:
    import ast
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
                    is_sk = _has_skip_decorator(s.decorator_list)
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
        if isinstance(rv, ast.Dict) and not rv.keys:
            return True
        return False
    return len(body) <= 2 and all(isinstance(s, (ast.Pass, ast.Return, ast.Expr)) for s in body)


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


_TESTCASE_PROTOCOL_ATTRS: frozenset[str] | None = None
_MODULE_LIFECYCLE_HOOKS = frozenset({"setUpModule", "tearDownModule"})
_RO_VARS_BUILTINS = frozenset(
    {"frozenset", "set", "dict", "list", "tuple", "sorted", "len", "bool", "iter", "reversed"}
)
_RO_VARS_METHODS = frozenset({"keys", "values", "items", "copy", "get"})


def _is_testcase_protocol_attr(name: str) -> bool:
    global _TESTCASE_PROTOCOL_ATTRS
    if _TESTCASE_PROTOCOL_ATTRS is None:
        import unittest

        _TESTCASE_PROTOCOL_ATTRS = frozenset(dir(unittest.TestCase)) | {
            "__test__",
            "__unittest_skip__",
            "__unittest_skip_why__",
            "__unittest_expecting_failure__",
        }
    return name in _TESTCASE_PROTOCOL_ATTRS or (name.startswith("__") and name.endswith("__"))


def _py_scope_analysis(
    stmts: list,
    outer_binds: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict[str, int], set[str], bool]:
    import ast
    from collections import Counter

    counts: Counter[str] = Counter()
    tainted_names: set[str] = set()
    ro_builtins_used: set[str] = set()
    attr_targets: list[ast.Attribute] = []
    setattr_calls: list[ast.Call] = []
    types_mods: set[str] = set()
    sns_names: set[str] = set()
    plain_classes: set[str] = set()
    single_rhs: dict[str, ast.AST] = {}
    alias_pairs: list[tuple[str, str]] = []
    global_taint = False
    DYNAMIC_NAMESPACE_FNS = frozenset({"globals", "locals", "exec", "eval"})

    def is_sensitive_attr(attr: str) -> bool:
        return (
            attr.startswith("test_")
            or attr in _MODULE_LIFECYCLE_HOOKS
            or _is_testcase_protocol_attr(attr)
        )

    def root_name(node: ast.AST) -> str | None:
        cur = node
        while isinstance(cur, (ast.Attribute, ast.Subscript)):
            cur = cur.value
        return cur.id if isinstance(cur, ast.Name) else None

    def bind_ident(nm: str) -> None:
        counts[nm] += 1
        if is_sensitive_attr(nm):
            tainted_names.add(nm)

    def add_pattern(pat: ast.pattern) -> None:
        if isinstance(pat, ast.MatchAs):
            if pat.name:
                bind_ident(pat.name)
            if pat.pattern is not None:
                add_pattern(pat.pattern)
        elif isinstance(pat, ast.MatchStar):
            if pat.name:
                bind_ident(pat.name)
        elif isinstance(pat, ast.MatchMapping):
            for p in pat.patterns:
                add_pattern(p)
            if pat.rest:
                bind_ident(pat.rest)
        elif isinstance(pat, (ast.MatchSequence, ast.MatchOr)):
            for p in pat.patterns:
                add_pattern(p)
        elif isinstance(pat, ast.MatchClass):
            for p in pat.patterns:
                add_pattern(p)
            for p in pat.kwd_patterns:
                add_pattern(p)

    def add_target(t: ast.AST | None) -> None:
        nonlocal global_taint
        if t is None:
            return
        if isinstance(t, ast.Name):
            counts[t.id] += 1
            if is_sensitive_attr(t.id):
                tainted_names.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                add_target(e)
        elif isinstance(t, ast.Starred):
            add_target(t.value)
        elif isinstance(t, ast.Attribute):
            attr_targets.append(t)
        elif isinstance(t, ast.Subscript):
            if isinstance(t.value, ast.Call) or (
                isinstance(t.value, ast.Attribute) and t.value.attr in ("__dict__", "modules")
            ):
                global_taint = True

    def is_ro_vars_child(parent: ast.AST, child: ast.AST, parent_ro: bool) -> bool:
        if isinstance(parent, ast.IfExp) and parent_ro and child in (parent.body, parent.orelse):
            return True
        if (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Name)
            and parent.func.id in _RO_VARS_BUILTINS
            and len(parent.args) == 1
            and not parent.keywords
            and parent.args[0] is child
        ):
            ro_builtins_used.add(parent.func.id)
            return True
        if (
            isinstance(parent, ast.Call)
            and parent.func is child
            and isinstance(child, ast.Attribute)
            and child.attr in _RO_VARS_METHODS
        ):
            return True
        if (
            isinstance(parent, ast.Attribute)
            and parent_ro
            and parent.value is child
            and parent.attr in _RO_VARS_METHODS
        ):
            return True
        if (
            isinstance(parent, ast.Compare)
            and child in parent.comparators
            and all(isinstance(op, (ast.In, ast.NotIn)) for op in parent.ops)
        ):
            return True
        if (
            isinstance(parent, ast.Subscript)
            and parent.value is child
            and isinstance(parent.ctx, ast.Load)
        ):
            return True
        if isinstance(parent, ast.comprehension) and parent.iter is child:
            return True
        return False

    def scan_exprs(node: ast.AST, ro_vars_ok: bool = False) -> None:
        nonlocal global_taint
        for sub in ast.iter_child_nodes(node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            child_ro = is_ro_vars_child(node, sub, ro_vars_ok)
            if isinstance(sub, ast.NamedExpr):
                add_target(sub.target)
            elif isinstance(sub, ast.Call):
                fn_name = (
                    sub.func.id
                    if isinstance(sub.func, ast.Name)
                    else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                )
                if fn_name in DYNAMIC_NAMESPACE_FNS:
                    global_taint = True
                elif fn_name in ("setattr", "delattr"):
                    if isinstance(sub.func, ast.Name):
                        setattr_calls.append(sub)
                    else:
                        global_taint = True
                elif fn_name == "vars":
                    if len(sub.args) != 1 or sub.keywords or not child_ro:
                        global_taint = True
            scan_exprs(sub, child_ro)

    def is_plain_non_test_class(cls_node: ast.ClassDef) -> bool:
        if cls_node.bases or cls_node.keywords or cls_node.decorator_list:
            return False
        if cls_node.name.startswith("Test"):
            return False
        for n in ast.walk(cls_node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_"):
                return False
        return True

    def scan_stmt(s: ast.stmt) -> None:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            counts[s.name] += 1
            if isinstance(s, ast.ClassDef) and is_plain_non_test_class(s):
                plain_classes.add(s.name)
            for dec in s.decorator_list:
                scan_exprs(dec)
            return
        if type(s).__name__ == "TypeAlias" and hasattr(s, "name"):
            add_target(getattr(s, "name"))
            return
        if isinstance(s, ast.Assign):
            if len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                dst_nm = s.targets[0].id
                single_rhs.setdefault(dst_nm, s.value)
                if isinstance(s.value, ast.Name):
                    alias_pairs.append((dst_nm, s.value.id))
            for tg in s.targets:
                add_target(tg)
        elif isinstance(s, ast.AnnAssign):
            if isinstance(s.target, ast.Name) and s.value is not None:
                single_rhs.setdefault(s.target.id, s.value)
                if isinstance(s.value, ast.Name):
                    alias_pairs.append((s.target.id, s.value.id))
            add_target(s.target)
        elif isinstance(s, ast.AugAssign):
            add_target(s.target)
        elif isinstance(s, ast.Delete):
            for tg in s.targets:
                add_target(tg)
        elif isinstance(s, (ast.For, ast.AsyncFor)):
            add_target(s.target)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            for it in s.items:
                add_target(it.optional_vars)
        elif isinstance(s, ast.Import):
            for a in s.names:
                nm = (a.asname or a.name).split(".", 1)[0]
                counts[nm] += 1
                if a.name == "types":
                    types_mods.add(nm)
        elif isinstance(s, ast.ImportFrom):
            for a in s.names:
                nm = (a.asname or a.name).split(".", 1)[0]
                counts[nm] += 1
                if s.module == "types" and a.name == "SimpleNamespace":
                    sns_names.add(nm)
        elif isinstance(s, ast.Match):
            scan_exprs(s.subject)
            for mc in s.cases:
                add_pattern(mc.pattern)
                if mc.guard is not None:
                    scan_exprs(mc.guard)
                for sub in mc.body:
                    scan_stmt(sub)
            return
        scan_exprs(s)
        for attr in ("body", "orelse", "finalbody"):
            for sub in getattr(s, attr, ()) or ():
                if isinstance(sub, ast.stmt):
                    scan_stmt(sub)
        if isinstance(s, (ast.Try, ast.TryStar)):
            for h in s.handlers:
                if h.name:
                    bind_ident(h.name)
                for sub in h.body:
                    scan_stmt(sub)

    for st in stmts:
        scan_stmt(st)

    alias_changed = True
    while alias_changed:
        alias_changed = False
        for dst, src in alias_pairs:
            if counts.get(dst, 0) != 1 or dst in outer_binds or counts.get(src, 0) != 1 or src in outer_binds:
                continue
            for aset in (types_mods, sns_names, plain_classes):
                if src in aset and dst not in aset:
                    aset.add(dst)
                    alias_changed = True

    fresh_non_test_vars: set[str] = set()
    for nm, rhs in single_rhs.items():
        if counts.get(nm, 0) != 1 or nm in outer_binds:
            continue
        if isinstance(rhs, (ast.Dict, ast.List, ast.Set)):
            fresh_non_test_vars.add(nm)
        elif isinstance(rhs, ast.Call):
            rf = rhs.func
            if (
                isinstance(rf, ast.Name)
                and counts.get(rf.id, 0) == 1
                and rf.id not in outer_binds
                and (rf.id in sns_names or rf.id in plain_classes)
            ):
                fresh_non_test_vars.add(nm)
            elif (
                isinstance(rf, ast.Attribute)
                and rf.attr == "SimpleNamespace"
                and isinstance(rf.value, ast.Name)
                and counts.get(rf.value.id, 0) == 1
                and rf.value.id not in outer_binds
                and rf.value.id in types_mods
            ):
                fresh_non_test_vars.add(nm)

    for t in attr_targets:
        rn = root_name(t.value)
        if rn is not None:
            tainted_names.add(rn)
        isolated_fixture = isinstance(t.value, ast.Name) and t.value.id in fresh_non_test_vars
        if (is_sensitive_attr(t.attr) and not isolated_fixture) or rn is None:
            global_taint = True

    for sc in setattr_calls:
        fname = sc.func.id  # type: ignore[union-attr]
        want_len = 3 if fname == "setattr" else 2
        rn = root_name(sc.args[0]) if sc.args else None
        if rn is not None:
            tainted_names.add(rn)
        isolated_builtin = (
            fname not in counts
            and fname not in outer_binds
            and not sc.keywords
            and len(sc.args) == want_len
            and isinstance(sc.args[0], ast.Name)
            and sc.args[0].id in fresh_non_test_vars
            and isinstance(sc.args[1], ast.Constant)
            and isinstance(sc.args[1].value, str)
        )
        if not isolated_builtin:
            global_taint = True

    if ro_builtins_used & (set(counts) | set(outer_binds)):
        global_taint = True
    return dict(counts), tainted_names, global_taint


def _collect_expr_loads(node, in_fn: bool) -> tuple[set[str], set[str]]:
    import ast

    direct_loads: set[str] = set()
    fn_loads: set[str] = set()

    def walk(cur: ast.AST, fn_ctx: bool) -> None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for dec in getattr(cur, "decorator_list", ()):
                walk(dec, fn_ctx)
            for df in cur.args.defaults + [d for d in cur.args.kw_defaults if d is not None]:
                walk(df, fn_ctx)
            if isinstance(cur, ast.Lambda):
                walk(cur.body, True)
            else:
                for b in cur.body:
                    walk(b, True)
            return
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
            if fn_ctx:
                fn_loads.add(cur.id)
            else:
                direct_loads.add(cur.id)
        for ch in ast.iter_child_nodes(cur):
            walk(ch, fn_ctx)

    walk(node, in_fn)
    return direct_loads, fn_loads


def _collect_scope_defs(
    stmts: list,
    is_cls_scope: bool,
    outer_binds: set[str] | frozenset[str],
    include_receiver_calls: bool = False,
) -> dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]]:
    import ast

    defs: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]] = {}

    def receiver_root(expr: ast.AST) -> str | None:
        cur = expr
        while isinstance(cur, (ast.Attribute, ast.Subscript)):
            cur = cur.value
        return cur.id if isinstance(cur, ast.Name) else None

    for st in stmts:
        sd = ast.dump(st)
        d_loads, f_loads = _collect_expr_loads(st, not (is_cls_scope or include_receiver_calls))
        entry = (sd, tuple(sorted(d_loads)), tuple(sorted(f_loads)))
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.setdefault(st.name, []).append(entry)
        elif isinstance(st, (ast.Import, ast.ImportFrom)):
            for a in st.names:
                defs.setdefault((a.asname or a.name).split(".", 1)[0], []).append(entry)
        else:
            sb, st_taint, _ = _py_scope_analysis([st], outer_binds)
            keys = set(sb)
            if include_receiver_calls:
                keys |= st_taint
                if (
                    isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Attribute)
                ):
                    rr = receiver_root(st.value.func.value)
                    if rr is not None:
                        keys.add(rr)
            for k in keys:
                defs.setdefault(k, []).append(entry)
    return defs


def _resolve_guard_token(
    sign: str,
    test_expr,
    sub_defs: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]],
    sub_tainted: set[str],
    mod_defs: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]],
    mod_tainted: set[str],
    sub_kind: str,
) -> str:
    import ast

    d_loads, f_loads = _collect_expr_loads(test_expr, sub_kind == "none")
    if sub_kind == "cls":
        queue: list[tuple[str, str]] = [("cls", nm) for nm in sorted(d_loads)] + [
            ("mod", nm) for nm in sorted(f_loads)
        ]
    elif sub_kind == "loc":
        queue = [("loc", nm) for nm in sorted(d_loads | f_loads)]
    else:
        queue = [("mod", nm) for nm in sorted(d_loads | f_loads)]
    seen = set(queue)
    resolved: dict[str, str] = {}
    idx = 0
    while idx < len(queue):
        sc, nm = queue[idx]
        idx += 1
        key = f"{sc}:{nm}"
        if sc in ("cls", "loc"):
            if sc == "cls" and nm in sub_tainted:
                resolved[key] = "<tainted>"
            elif nm in sub_defs:
                entries = sub_defs[nm]
                resolved[key] = repr([sd for sd, _, _ in entries])
                for _, dl, fl in entries:
                    if sc == "cls":
                        for r in dl:
                            if ("cls", r) not in seen:
                                seen.add(("cls", r))
                                queue.append(("cls", r))
                        for r in fl:
                            if ("mod", r) not in seen:
                                seen.add(("mod", r))
                                queue.append(("mod", r))
                    else:
                        for r in (*dl, *fl):
                            if ("loc", r) not in seen:
                                seen.add(("loc", r))
                                queue.append(("loc", r))
                if sc == "loc":
                    continue
            elif sc == "loc" and nm in sub_tainted:
                resolved[key] = "<tainted>"
                continue
        if nm in mod_tainted:
            resolved[f"mod:{nm}"] = "<tainted>"
            continue
        if nm in mod_defs:
            entries = mod_defs[nm]
            resolved[f"mod:{nm}"] = repr([sd for sd, _, _ in entries])
            for _, dl, fl in entries:
                for r in (*dl, *fl):
                    if ("mod", r) not in seen:
                        seen.add(("mod", r))
                        queue.append(("mod", r))
    dep_parts = [f"{k}={resolved[k]}" for k in sorted(resolved)]
    return f"{sign}{ast.dump(test_expr)}|{';'.join(dep_parts)}"


def _py_runner_selection(
    tree,
    mod_binds: dict[str, int],
    mod_tainted: set[str],
    mod_defs: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]],
) -> tuple[
    bool,
    dict[str, int],
    dict[str, tuple[tuple[str, ...], ...]],
    set[str],
    tuple[str, ...],
    set[str],
    bool,
]:
    import ast
    from collections import Counter
    from fnmatch import fnmatchcase

    def is_clean_mod_bind(nm: str) -> bool:
        return mod_binds.get(nm, 0) == 1 and nm not in mod_tainted

    ut_mods: set[str] = set()
    ut_main_names: set[str] = set()
    ut_runner_names: set[str] = set()
    ut_suite_names: set[str] = set()
    ut_loader_names: set[str] = set()
    ut_default_loader_names: set[str] = set()
    sys_mods: set[str] = set()
    os_mods: set[str] = set()
    mod_argv_aliases: set[str] = set()
    exit_names: set[str] = {nm for nm in ("exit", "quit") if mod_binds.get(nm, 0) == 0}
    helper_defs: dict[str, ast.FunctionDef] = {}
    alias_pairs: list[tuple[str, str]] = []
    attr_aliases: list[tuple[str, str, str]] = []
    mod_bool_consts: dict[str, bool] = {}

    for s in tree.body:
        if isinstance(s, ast.Import):
            for a in s.names:
                nm = a.asname or a.name
                if not is_clean_mod_bind(nm):
                    continue
                if a.name == "unittest":
                    ut_mods.add(nm)
                elif a.name == "sys":
                    sys_mods.add(nm)
                elif a.name == "os":
                    os_mods.add(nm)
        elif isinstance(s, ast.ImportFrom):
            if s.module == "unittest":
                for a in s.names:
                    nm = a.asname or a.name
                    if not is_clean_mod_bind(nm):
                        continue
                    if a.name == "main":
                        ut_main_names.add(nm)
                    elif a.name == "TextTestRunner":
                        ut_runner_names.add(nm)
                    elif a.name == "TestSuite":
                        ut_suite_names.add(nm)
                    elif a.name == "TestLoader":
                        ut_loader_names.add(nm)
                    elif a.name == "defaultTestLoader":
                        ut_default_loader_names.add(nm)
            elif s.module == "sys":
                for a in s.names:
                    nm = a.asname or a.name
                    if a.name == "exit" and is_clean_mod_bind(nm):
                        exit_names.add(nm)
                    elif a.name == "argv" and is_clean_mod_bind(nm):
                        mod_argv_aliases.add(nm)
            elif s.module == "os":
                for a in s.names:
                    nm = a.asname or a.name
                    if a.name == "_exit" and is_clean_mod_bind(nm):
                        exit_names.add(nm)
        elif isinstance(s, ast.FunctionDef):
            if is_clean_mod_bind(s.name):
                helper_defs[s.name] = s
        elif (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
        ):
            dst_nm = s.targets[0].id
            if isinstance(s.value, ast.Name):
                alias_pairs.append((dst_nm, s.value.id))
            elif isinstance(s.value, ast.Attribute) and isinstance(s.value.value, ast.Name):
                attr_aliases.append((dst_nm, s.value.value.id, s.value.attr))
            elif (
                is_clean_mod_bind(dst_nm)
                and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, bool)
            ):
                mod_bool_consts[dst_nm] = s.value.value
        elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None:
            dst_nm = s.target.id
            if isinstance(s.value, ast.Name):
                alias_pairs.append((dst_nm, s.value.id))
            elif isinstance(s.value, ast.Attribute) and isinstance(s.value.value, ast.Name):
                attr_aliases.append((dst_nm, s.value.value.id, s.value.attr))
            elif (
                is_clean_mod_bind(dst_nm)
                and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, bool)
            ):
                mod_bool_consts[dst_nm] = s.value.value

    alias_changed = True
    while alias_changed:
        alias_changed = False
        for dst, src in alias_pairs:
            if not is_clean_mod_bind(dst):
                continue
            for aset in (
                ut_mods,
                ut_main_names,
                ut_runner_names,
                ut_suite_names,
                ut_loader_names,
                ut_default_loader_names,
                sys_mods,
                os_mods,
                mod_argv_aliases,
                exit_names,
            ):
                if src in aset and dst not in aset:
                    aset.add(dst)
                    alias_changed = True
            if src in helper_defs and dst not in helper_defs:
                helper_defs[dst] = helper_defs[src]
                alias_changed = True
            if src in mod_bool_consts and dst not in mod_bool_consts:
                mod_bool_consts[dst] = mod_bool_consts[src]
                alias_changed = True
        for dst, mod_nm, attr_nm in attr_aliases:
            if not is_clean_mod_bind(dst):
                continue
            if mod_nm in ut_mods:
                if attr_nm == "main" and dst not in ut_main_names:
                    ut_main_names.add(dst)
                    alias_changed = True
                elif attr_nm == "TextTestRunner" and dst not in ut_runner_names:
                    ut_runner_names.add(dst)
                    alias_changed = True
                elif attr_nm == "TestSuite" and dst not in ut_suite_names:
                    ut_suite_names.add(dst)
                    alias_changed = True
                elif attr_nm == "TestLoader" and dst not in ut_loader_names:
                    ut_loader_names.add(dst)
                    alias_changed = True
                elif attr_nm == "defaultTestLoader" and dst not in ut_default_loader_names:
                    ut_default_loader_names.add(dst)
                    alias_changed = True
            elif (
                (mod_nm in sys_mods and attr_nm == "exit")
                or (mod_nm in os_mods and attr_nm == "_exit")
            ) and dst not in exit_names:
                exit_names.add(dst)
                alias_changed = True
            elif mod_nm in sys_mods and attr_nm == "argv" and dst not in mod_argv_aliases:
                mod_argv_aliases.add(dst)
                alias_changed = True

    def is_ut_main_call(c: ast.Call) -> bool:
        f = c.func
        return (isinstance(f, ast.Name) and f.id in ut_main_names) or (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and f.value.id in ut_mods
            and f.attr == "main"
        )

    def is_ut_runner_ctor(c: ast.Call) -> bool:
        f = c.func
        return (isinstance(f, ast.Name) and f.id in ut_runner_names) or (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and f.value.id in ut_mods
            and f.attr == "TextTestRunner"
        )

    def is_ut_suite_ctor(c: ast.Call) -> bool:
        f = c.func
        return (isinstance(f, ast.Name) and f.id in ut_suite_names) or (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and f.value.id in ut_mods
            and f.attr == "TestSuite"
        )

    def is_exit_call(c: ast.Call) -> bool:
        f = c.func
        if isinstance(f, ast.Name) and f.id in exit_names:
            return True
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            if f.value.id in sys_mods and f.attr == "exit":
                return True
            if f.value.id in os_mods and f.attr == "_exit":
                return True
        return False

    def is_loader_call(c: ast.Call) -> bool:
        f = c.func
        attr = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
        return attr.startswith("loadTestsFrom") or attr == "makeSuite"

    def is_ro_suite_call(c: ast.Call) -> bool:
        return (
            isinstance(c.func, ast.Attribute)
            and c.func.attr == "countTestCases"
            and not c.args
            and not c.keywords
        )

    def is_ro_loader_call(c: ast.Call) -> bool:
        return isinstance(c.func, ast.Attribute) and c.func.attr in (
            "loadTestsFromTestCase",
            "loadTestsFromModule",
            "loadTestsFromName",
            "loadTestsFromNames",
            "getTestCaseNames",
        )

    def is_main_guard(test: ast.AST) -> bool:
        if mod_binds.get("__name__", 0) != 0 or "__name__" in mod_tainted:
            return False
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
        ):
            lhs, rhs = test.left, test.comparators[0]
            if isinstance(lhs, ast.Name) and lhs.id == "__name__":
                return isinstance(rhs, ast.Constant) and rhs.value == "__main__"
            if isinstance(rhs, ast.Name) and rhs.id == "__name__":
                return isinstance(lhs, ast.Constant) and lhs.value == "__main__"
        return False

    def collect_cls_test_names(body: list[ast.stmt], acc: set[str]) -> None:
        for m in body:
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test_"):
                acc.add(m.name)
            elif isinstance(m, ast.If):
                collect_cls_test_names(m.body, acc)
                collect_cls_test_names(m.orelse, acc)

    has_runner_mode = "load_tests" in mod_binds
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and (
            is_ut_main_call(n) or is_ut_runner_ctor(n) or is_loader_call(n) or is_ut_suite_ctor(n)
        ):
            has_runner_mode = True
            break

    class _SuiteObj:
        def __init__(
            self,
            direct: Counter[str] | None = None,
            children: list | None = None,
            invalid: bool = False,
        ) -> None:
            self.direct = Counter(direct) if direct else Counter()
            self.children = list(children) if children else []
            self.invalid = invalid

        def wipe(self) -> None:
            self.direct.clear()
            self.children.clear()
            self.invalid = True

        def resolve(self, seen: set[int] | None = None) -> Counter[str]:
            if self.invalid:
                return Counter()
            vis = set() if seen is None else seen
            oid = id(self)
            if oid in vis:
                return Counter()
            vis.add(oid)
            acc = Counter(self.direct)
            for ch in self.children:
                if ch.invalid:
                    return Counter()
                acc.update(ch.resolve(vis))
            vis.discard(oid)
            return acc

    class _LoaderObj:
        def __init__(
            self,
            prefix: str = "test",
            patterns: tuple[str, ...] | None = None,
            invalid: bool = False,
        ) -> None:
            self.prefix = prefix
            self.patterns = patterns
            self.invalid = invalid

        def wipe(self) -> None:
            self.invalid = True

    live_pending_runs: list = []

    class _PendingRun:
        def __init__(self, counts: Counter[str], guards: tuple[str, ...]) -> None:
            self.counts = Counter(counts)
            self.guards = guards
            self.poisoned = False
            live_pending_runs.append(self)

    class _FlowVal:
        def __init__(self, kind: str, runs: list[_PendingRun]) -> None:
            self.kind = kind
            self.runs = list(runs)

    defined_classes: dict[str, set[str]] = {}
    defined_top_items: set[str] = set()
    ran_counts: Counter[str] = Counter()
    ran_guards_acc: dict[str, list[tuple[str, ...]]] = {}
    mod_suite_env: dict[str, _SuiteObj] = {}
    mod_runner_vars: set[str] = set()
    default_loader = _LoaderObj()
    mod_loader_env: dict[str, _LoaderObj] = {nm: default_loader for nm in ut_default_loader_names}
    mod_flow_env: dict[str, _FlowVal] = {}
    exec_tainted: set[str] = set()
    exec_global_taint = False
    sys_argv_tainted = False
    all_loaders_poisoned = False
    proc_exited = False

    def commit_runs(runs: list[_PendingRun]) -> None:
        for pr in runs:
            if pr.poisoned:
                continue
            for target, cnt in pr.counts.items():
                if cnt > 0:
                    ran_counts[target] += cnt
                    for _ in range(cnt):
                        ran_guards_acc.setdefault(target, []).append(pr.guards)

    def poison_all_pending_runs() -> None:
        for pr in live_pending_runs:
            pr.poisoned = True

    def select_class_counts(lobj: _LoaderObj | None, cls_nm: str) -> Counter[str] | None:
        if cls_nm not in defined_classes or all_loaders_poisoned:
            return None
        if lobj is not None and lobj.invalid:
            return None
        eff = default_loader if lobj is None else lobj
        if eff.invalid:
            return None
        if eff.prefix == "test" and eff.patterns is None:
            return Counter({cls_nm: 1})
        cnt: Counter[str] = Counter()
        for m in defined_classes[cls_nm]:
            if not m.startswith(eff.prefix):
                continue
            full_nm = f"__main__.{cls_nm}.{m}"
            if eff.patterns is None or any(fnmatchcase(full_nm, pat) for pat in eff.patterns):
                cnt[f"{cls_nm}.{m}"] = 1
        return cnt

    def parse_selector_const(
        node: ast.AST,
        lobj: _LoaderObj | None = None,
    ) -> Counter[str] | None:
        if all_loaders_poisoned or (lobj is not None and lobj.invalid):
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "." not in val:
                return select_class_counts(lobj, val)
            cls_nm, meth_nm = val.split(".", 1)
            if (
                "." not in meth_nm
                and cls_nm in defined_classes
                and meth_nm in defined_classes[cls_nm]
            ):
                return Counter({val: 1})
            return None
        if isinstance(node, (ast.List, ast.Tuple)):
            acc: Counter[str] = Counter()
            for e in node.elts:
                sub = parse_selector_const(e, lobj)
                if sub is None:
                    return None
                acc.update(sub)
            return acc
        return None

    def is_ut_loader_ctor(c: ast.Call) -> bool:
        f = c.func
        return (
            (isinstance(f, ast.Name) and f.id in ut_loader_names)
            or (
                isinstance(f, ast.Attribute)
                and isinstance(f.value, ast.Name)
                and f.value.id in ut_mods
                and f.attr == "TestLoader"
            )
        ) and not c.args and not c.keywords

    def lookup_loader_var(
        nm: str,
        lenv: dict[str, _LoaderObj],
        local_binds: set[str],
        use_mod: bool,
    ) -> _LoaderObj | None:
        if nm in lenv:
            return lenv[nm]
        if use_mod or nm not in local_binds:
            return mod_loader_env.get(nm)
        return None

    def eval_loader(
        node: ast.AST,
        lenv: dict[str, _LoaderObj],
        local_binds: set[str],
        use_mod: bool,
    ) -> _LoaderObj | None:
        if isinstance(node, ast.Name):
            return lookup_loader_var(node.id, lenv, local_binds, use_mod)
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in ut_mods
            and (use_mod or node.value.id not in local_binds)
            and node.attr == "defaultTestLoader"
        ):
            return default_loader
        if isinstance(node, ast.Call) and is_ut_loader_ctor(node):
            return _LoaderObj(invalid=all_loaders_poisoned)
        return None

    def is_self_module_expr(node: ast.AST, local_binds: set[str]) -> bool:
        return (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id in sys_mods
            and node.value.value.id not in local_binds
            and node.value.attr == "modules"
            and isinstance(node.slice, ast.Name)
            and node.slice.id == "__name__"
            and "__name__" not in local_binds
            and mod_binds.get("__name__", 0) == 0
        )

    def lookup_suite_var(
        nm: str,
        env: dict[str, _SuiteObj],
        local_binds: set[str],
        use_mod: bool,
    ) -> _SuiteObj | None:
        if nm in env:
            return env[nm]
        if use_mod or nm not in local_binds:
            return mod_suite_env.get(nm)
        return None

    def eval_suite(
        expr: ast.AST,
        env: dict[str, _SuiteObj],
        lenv: dict[str, _LoaderObj],
        local_binds: set[str],
        use_mod: bool,
    ) -> _SuiteObj | None:
        if isinstance(expr, ast.Name):
            return lookup_suite_var(expr.id, env, local_binds, use_mod)
        if not isinstance(expr, ast.Call):
            return None
        f = expr.func
        if (
            isinstance(f, ast.Attribute)
            and f.attr == "makeSuite"
            and isinstance(f.value, ast.Name)
            and f.value.id in ut_mods
            and (use_mod or f.value.id not in local_binds)
            and len(expr.args) == 1
            and not expr.keywords
        ):
            arg = expr.args[0]
            if isinstance(arg, ast.Name) and arg.id in defined_classes and arg.id not in local_binds:
                sel = select_class_counts(default_loader, arg.id)
                return _SuiteObj(sel) if sel is not None else _SuiteObj(invalid=True)
            return _SuiteObj(invalid=True)
        if isinstance(f, ast.Attribute):
            lobj = eval_loader(f.value, lenv, local_binds, use_mod)
            if lobj is not None:
                if f.attr == "loadTestsFromTestCase" and len(expr.args) == 1 and not expr.keywords:
                    arg = expr.args[0]
                    if (
                        isinstance(arg, ast.Name)
                        and arg.id in defined_classes
                        and arg.id not in local_binds
                    ):
                        sel = select_class_counts(lobj, arg.id)
                        return _SuiteObj(sel) if sel is not None else _SuiteObj(invalid=True)
                    return _SuiteObj(invalid=True)
                if f.attr == "loadTestsFromModule" and len(expr.args) == 1 and not expr.keywords:
                    if is_self_module_expr(expr.args[0], local_binds):
                        acc: Counter[str] = Counter()
                        for c in defined_classes:
                            sel = select_class_counts(lobj, c)
                            if sel is None:
                                return _SuiteObj(invalid=True)
                            acc.update(sel)
                        return _SuiteObj(acc)
                    return _SuiteObj(invalid=True)
                if f.attr in ("loadTestsFromName", "loadTestsFromNames"):
                    if any(kw.arg is None for kw in expr.keywords):
                        return _SuiteObj(invalid=True)
                    kw_map = {kw.arg: kw.value for kw in expr.keywords if kw.arg is not None}
                    key_nm = "name" if f.attr == "loadTestsFromName" else "names"
                    if not set(kw_map).issubset({key_nm, "module"}) or len(expr.args) > 2:
                        return _SuiteObj(invalid=True)
                    if len(expr.args) >= 1 and key_nm in kw_map:
                        return _SuiteObj(invalid=True)
                    if len(expr.args) == 2 and "module" in kw_map:
                        return _SuiteObj(invalid=True)
                    sel_arg = expr.args[0] if len(expr.args) >= 1 else kw_map.get(key_nm)
                    mod_arg = expr.args[1] if len(expr.args) == 2 else kw_map.get("module")
                    if sel_arg is None:
                        return _SuiteObj(invalid=True)
                    if mod_arg is not None and not is_self_module_expr(mod_arg, local_binds):
                        return _SuiteObj(invalid=True)
                    parsed = parse_selector_const(sel_arg, lobj)
                    return _SuiteObj(parsed) if parsed is not None else _SuiteObj(invalid=True)
        if is_ut_suite_ctor(expr) and len(expr.args) <= 1 and not expr.keywords:
            if not expr.args:
                return _SuiteObj()
            if isinstance(expr.args[0], (ast.List, ast.Tuple)):
                kids: list[_SuiteObj] = []
                for e in expr.args[0].elts:
                    ch = eval_suite(e, env, lenv, local_binds, use_mod)
                    if ch is None:
                        return _SuiteObj(invalid=True)
                    kids.append(ch)
                return _SuiteObj(children=kids)
            return _SuiteObj(invalid=True)
        return None

    def collect_global_decls(stmts: list[ast.stmt]) -> set[str]:
        gnames: set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for n in ast.walk(st):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(n, ast.Global):
                    gnames.update(n.names)
        return gnames

    helper_may_exit_cache: dict[str, bool] = {}

    def helper_may_exit(hname: str, seen_h: set[str]) -> bool:
        if hname in helper_may_exit_cache:
            return helper_may_exit_cache[hname]
        if hname in seen_h or hname not in helper_defs:
            return False
        seen_h.add(hname)
        res = block_may_abort(helper_defs[hname].body, False, seen_h)
        seen_h.discard(hname)
        helper_may_exit_cache[hname] = res
        return res

    def block_may_abort(
        stmts: list[ast.stmt],
        include_return: bool,
        seen_h: set[str] | None = None,
    ) -> bool:
        vis_h = set() if seen_h is None else seen_h
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if include_return and isinstance(st, ast.Return):
                return True
            if isinstance(st, ast.Raise):
                return True
            for n in ast.walk(st):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if include_return and isinstance(n, ast.Return):
                    return True
                if isinstance(n, ast.Raise):
                    return True
                if isinstance(n, ast.Call):
                    if is_exit_call(n) or is_ut_main_call(n):
                        return True
                    if isinstance(n.func, ast.Name) and helper_may_exit(n.func.id, vis_h):
                        return True
        return False

    def block_always_aborts(stmts: list[ast.stmt], include_return: bool) -> bool:
        for st in stmts:
            if include_return and isinstance(st, ast.Return):
                return True
            if isinstance(st, ast.Raise):
                return True
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and is_exit_call(st.value):
                return True
            if isinstance(st, ast.If) and st.orelse:
                if block_always_aborts(st.body, include_return) and block_always_aborts(
                    st.orelse, include_return
                ):
                    return True
        return False

    def is_zero_exit_const(node: ast.AST | None) -> bool:
        if node is None:
            return True
        if isinstance(node, ast.Constant):
            v = node.value
            return v is None or v is False or (isinstance(v, int) and not isinstance(v, bool) and v == 0)
        return False

    def is_nonzero_exit_const(node: ast.AST | None) -> bool:
        if not isinstance(node, ast.Constant):
            return False
        v = node.value
        if isinstance(v, bool):
            return v is True
        if isinstance(v, int):
            return v != 0
        if isinstance(v, str):
            return len(v) > 0
        return False

    def exec_block(
        stmts: list[ast.stmt],
        local_binds: set[str],
        depth: int,
        top_level: bool,
        is_mod_scope: bool = False,
        init_guards: tuple[str, ...] = (),
    ) -> tuple[bool, _FlowVal | None, tuple[str, ...]]:
        nonlocal proc_exited, all_loaders_poisoned, exec_global_taint, sys_argv_tainted
        if depth > 4 or proc_exited:
            return proc_exited, None, init_guards
        env: dict[str, _SuiteObj] = mod_suite_env if is_mod_scope else {}
        runner_vars: set[str] = mod_runner_vars if is_mod_scope else set()
        lenv: dict[str, _LoaderObj] = mod_loader_env if is_mod_scope else {}
        flow_env: dict[str, _FlowVal] = mod_flow_env if is_mod_scope else {}
        loc_argv_aliases: set[str] = mod_argv_aliases if is_mod_scope else set()
        local_bools: dict[str, bool] = {}
        global_decls = set() if is_mod_scope else collect_global_decls(stmts)
        eff_locals = local_binds - global_decls
        cur_guards: tuple[str, ...] = init_guards
        prefix_stmts: list[ast.stmt] = []
        ever_created_run = False
        checked_runs: list[_PendingRun] = []
        ret_outcomes: list[_FlowVal | None] = []
        saw_return = False

        def eval_const_bool(node: ast.AST) -> bool | None:
            if isinstance(node, ast.Constant):
                return bool(node.value)
            if isinstance(node, ast.Name):
                if node.id in local_bools:
                    return local_bools[node.id]
                if node.id not in eff_locals and node.id in mod_bool_consts:
                    return mod_bool_consts[node.id]
                return None
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                sub = eval_const_bool(node.operand)
                return (not sub) if sub is not None else None
            return None

        def expr_root_name(node: ast.AST) -> str | None:
            cur = node
            while isinstance(cur, (ast.Attribute, ast.Subscript)):
                cur = cur.value
            return cur.id if isinstance(cur, ast.Name) else None

        def is_sys_argv_expr(node: ast.AST) -> bool:
            if isinstance(node, ast.Name):
                if node.id in loc_argv_aliases:
                    return True
                if is_mod_scope or node.id not in eff_locals:
                    return node.id in mod_argv_aliases
                return False
            return (
                isinstance(node, ast.Attribute)
                and node.attr == "argv"
                and isinstance(node.value, ast.Name)
                and node.value.id in sys_mods
                and (is_mod_scope or node.value.id not in eff_locals)
            )

        def touches_sys_argv_target(node: ast.AST) -> bool:
            cur = node
            while True:
                if is_sys_argv_expr(cur):
                    return True
                if isinstance(cur, (ast.Attribute, ast.Subscript)):
                    cur = cur.value
                else:
                    return False

        def is_prog_only_argv(node: ast.AST | None) -> bool:
            if node is None or (isinstance(node, ast.Constant) and node.value is None):
                return not sys_argv_tainted
            return (
                isinstance(node, (ast.List, ast.Tuple))
                and len(node.elts) == 1
                and not isinstance(node.elts[0], ast.Starred)
            )

        def is_runner_instance(node: ast.AST) -> bool:
            if isinstance(node, ast.Call):
                return is_ut_runner_ctor(node)
            if isinstance(node, ast.Name):
                if node.id in runner_vars:
                    return True
                if is_mod_scope or node.id not in eff_locals:
                    return node.id in mod_runner_vars
            return False

        def is_system_exit_name(node: ast.AST) -> bool:
            return (
                isinstance(node, ast.Name)
                and node.id == "SystemExit"
                and node.id not in eff_locals
                and mod_binds.get("SystemExit", 0) == 0
            )

        def mutate_suite_var(nm: str | None) -> None:
            if nm is None:
                return
            sobj = lookup_suite_var(nm, env, eff_locals, is_mod_scope)
            if sobj is not None:
                sobj.wipe()

        def is_loader_cls_expr(node: ast.AST) -> bool:
            if isinstance(node, ast.Name):
                return node.id in ut_loader_names and (is_mod_scope or node.id not in eff_locals)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                return (
                    node.value.id in ut_mods
                    and (is_mod_scope or node.value.id not in eff_locals)
                    and node.attr == "TestLoader"
                )
            return False

        def mutate_loader_expr(node: ast.AST) -> None:
            nonlocal all_loaders_poisoned
            if is_loader_cls_expr(node):
                all_loaders_poisoned = True
                default_loader.wipe()
                return
            cur = node
            while isinstance(cur, (ast.Attribute, ast.Subscript)):
                if is_loader_cls_expr(cur):
                    all_loaders_poisoned = True
                    default_loader.wipe()
                    return
                if (
                    isinstance(cur, ast.Attribute)
                    and isinstance(cur.value, ast.Name)
                    and cur.value.id in ut_mods
                    and (is_mod_scope or cur.value.id not in eff_locals)
                    and cur.attr == "defaultTestLoader"
                ):
                    default_loader.wipe()
                    return
                cur = cur.value
            if isinstance(cur, ast.Name):
                if is_loader_cls_expr(cur):
                    all_loaders_poisoned = True
                    default_loader.wipe()
                    return
                lobj = lookup_loader_var(cur.id, lenv, eff_locals, is_mod_scope)
                if lobj is not None:
                    lobj.wipe()

        def is_unconditional_nonzero_exit(body: list[ast.stmt]) -> bool:
            if not body:
                return False
            st0 = body[0]
            if (
                isinstance(st0, ast.Expr)
                and isinstance(st0.value, ast.Call)
                and is_exit_call(st0.value)
                and len(st0.value.args) == 1
                and not st0.value.keywords
                and is_nonzero_exit_const(st0.value.args[0])
            ):
                return True
            if isinstance(st0, ast.Raise) and st0.exc is not None:
                if isinstance(st0.exc, ast.Call) and is_system_exit_name(st0.exc.func):
                    return (
                        len(st0.exc.args) == 1
                        and not st0.exc.keywords
                        and is_nonzero_exit_const(st0.exc.args[0])
                    )
                if not is_system_exit_name(st0.exc):
                    return True
            return False

        def is_unconditional_zero_exit(body: list[ast.stmt]) -> bool:
            if not body:
                return False
            st0 = body[0]
            if (
                isinstance(st0, ast.Expr)
                and isinstance(st0.value, ast.Call)
                and is_exit_call(st0.value)
                and len(st0.value.args) <= 1
                and not st0.value.keywords
                and is_zero_exit_const(st0.value.args[0] if st0.value.args else None)
            ):
                return True
            if isinstance(st0, ast.Raise) and st0.exc is not None:
                if is_system_exit_name(st0.exc):
                    return True
                if (
                    isinstance(st0.exc, ast.Call)
                    and is_system_exit_name(st0.exc.func)
                    and len(st0.exc.args) <= 1
                    and not st0.exc.keywords
                    and is_zero_exit_const(st0.exc.args[0] if st0.exc.args else None)
                ):
                    return True
            return False

        def is_single_const_return(body: list[ast.stmt], want_nonzero: bool) -> bool:
            if is_mod_scope or not body or not isinstance(body[0], ast.Return):
                return False
            return (
                is_nonzero_exit_const(body[0].value)
                if want_nonzero
                else is_zero_exit_const(body[0].value)
            )

        def make_path_guard(sign: str, test_expr: ast.AST) -> str:
            if is_mod_scope:
                return _resolve_guard_token(
                    sign, test_expr, {}, set(), mod_defs, mod_tainted, "none"
                )
            loc_defs = _collect_scope_defs(prefix_stmts, False, set(mod_binds), True)
            _, loc_taint, _ = _py_scope_analysis(prefix_stmts, set(mod_binds))
            return _resolve_guard_token(
                sign, test_expr, loc_defs, loc_taint, mod_defs, mod_tainted, "loc"
            )

        def visit_expr_and_flow(node: ast.AST | None) -> _FlowVal | None:
            nonlocal proc_exited, ever_created_run
            if node is None or proc_exited:
                return None
            if (
                isinstance(node, ast.Call)
                and is_system_exit_name(node.func)
                and len(node.args) == 1
                and not node.keywords
            ):
                afv = visit_expr_and_flow(node.args[0])
                if afv is not None and afv.kind in ("fail_bool", "fail_code"):
                    return _FlowVal("sysexit_fail", afv.runs)
                return None
            if isinstance(node, ast.Name):
                if node.id in flow_env:
                    return flow_env[node.id]
                if is_mod_scope or node.id not in eff_locals:
                    return mod_flow_env.get(node.id)
                return None
            if isinstance(node, ast.Attribute):
                bfv = visit_expr_and_flow(node.value)
                if proc_exited:
                    return None
                if bfv is not None and bfv.kind == "prog" and node.attr == "result":
                    return _FlowVal("result", bfv.runs)
                return None
            if isinstance(node, ast.UnaryOp):
                sfv = visit_expr_and_flow(node.operand)
                if proc_exited:
                    return None
                if isinstance(node.op, ast.Not) and sfv is not None:
                    if sfv.kind == "ok_bool":
                        return _FlowVal("fail_bool", sfv.runs)
                    if sfv.kind in ("fail_bool", "fail_code"):
                        return _FlowVal("ok_bool", sfv.runs)
                return None
            if isinstance(node, ast.BoolOp):
                want = isinstance(node.op, ast.And)
                acc_runs: list[_PendingRun] = []
                compat = True
                for val in node.values:
                    vfv = visit_expr_and_flow(val)
                    if proc_exited:
                        return None
                    cb = eval_const_bool(val)
                    if want:
                        if vfv is not None and vfv.kind == "ok_bool":
                            acc_runs.extend(vfv.runs)
                        elif cb is True:
                            pass
                        else:
                            compat = False
                            break
                    else:
                        if vfv is not None and vfv.kind in ("fail_bool", "fail_code"):
                            acc_runs.extend(vfv.runs)
                        elif cb is False:
                            pass
                        else:
                            compat = False
                            break
                    if cb is not None and cb != want:
                        break
                if compat and acc_runs:
                    return _FlowVal("ok_bool" if want else "fail_bool", acc_runs)
                return None
            if isinstance(node, ast.IfExp):
                tfv = visit_expr_and_flow(node.test)
                if proc_exited:
                    return None
                cb = eval_const_bool(node.test)
                if cb is True:
                    return visit_expr_and_flow(node.body)
                if cb is False:
                    return visit_expr_and_flow(node.orelse)
                for br in (node.body, node.orelse):
                    for n in ast.walk(br):
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                            if not is_ro_suite_call(n):
                                mutate_suite_var(expr_root_name(n.func.value))
                            if not is_ro_loader_call(n):
                                mutate_loader_expr(n.func.value)
                if tfv is not None:
                    if (
                        tfv.kind == "ok_bool"
                        and is_zero_exit_const(node.body)
                        and is_nonzero_exit_const(node.orelse)
                    ):
                        return _FlowVal("fail_code", tfv.runs)
                    if (
                        tfv.kind in ("fail_bool", "fail_code")
                        and is_nonzero_exit_const(node.body)
                        and is_zero_exit_const(node.orelse)
                    ):
                        return _FlowVal("fail_code", tfv.runs)
                return None
            if isinstance(node, ast.Call):
                func_base_fv: _FlowVal | None = None
                if isinstance(node.func, ast.Attribute):
                    func_base_fv = visit_expr_and_flow(node.func.value)
                else:
                    visit_expr_and_flow(node.func)
                if proc_exited:
                    return None
                arg_fvs: list[_FlowVal | None] = []
                for a in node.args:
                    arg_fvs.append(visit_expr_and_flow(a))
                    if proc_exited:
                        return None
                for kw in node.keywords:
                    visit_expr_and_flow(kw.value)
                    if proc_exited:
                        return None
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id in ("bool", "int")
                    and node.func.id not in eff_locals
                    and mod_binds.get(node.func.id, 0) == 0
                    and len(node.args) == 1
                    and not node.keywords
                ):
                    afv = arg_fvs[0]
                    if afv is not None:
                        if node.func.id == "bool":
                            if afv.kind in ("ok_bool", "fail_bool"):
                                return afv
                            if afv.kind == "fail_code":
                                return _FlowVal("fail_bool", afv.runs)
                        elif afv.kind in ("fail_bool", "fail_code"):
                            return _FlowVal("fail_code", afv.runs)
                    return None
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id in helper_defs
                    and node.func.id not in eff_locals
                ):
                    nonlocal sys_argv_tainted, exec_global_taint, cur_guards
                    for a in node.args:
                        mutate_suite_var(expr_root_name(a))
                        mutate_loader_expr(a)
                        if is_sys_argv_expr(a):
                            sys_argv_tainted = True
                    for kw in node.keywords:
                        mutate_suite_var(expr_root_name(kw.value))
                        mutate_loader_expr(kw.value)
                        if is_sys_argv_expr(kw.value):
                            sys_argv_tainted = True
                    hdef = helper_defs[node.func.id]
                    hbinds, h_tainted, h_gt = _py_scope_analysis(hdef.body, set(mod_binds))
                    h_gdecls = collect_global_decls(hdef.body)
                    arg_names = {
                        a.arg for a in hdef.args.posonlyargs + hdef.args.args + hdef.args.kwonlyargs
                    }
                    if hdef.args.vararg:
                        arg_names.add(hdef.args.vararg.arg)
                    if hdef.args.kwarg:
                        arg_names.add(hdef.args.kwarg.arg)
                    eff_hlocals = (set(hbinds) | arg_names) - h_gdecls
                    exec_tainted.update(h_tainted - eff_hlocals)
                    if h_gt:
                        exec_global_taint = True
                    _, h_fv, cur_guards = exec_block(
                        hdef.body, set(hbinds) | arg_names, depth + 1, False, False, cur_guards
                    )
                    if h_fv is not None:
                        ever_created_run = True
                    return h_fv
                if is_ut_main_call(node):
                    kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                    has_star_kw = any(kw.arg is None for kw in node.keywords)
                    exit_arg = node.args[5] if len(node.args) >= 6 else kw_map.get("exit")
                    guaranteed_exit = not has_star_kw and (
                        exit_arg is None or eval_const_bool(exit_arg) is True
                    )
                    stays_alive = not guaranteed_exit
                    sel_counts: Counter[str] = Counter()
                    if "load_tests" not in mod_binds:
                        mod_kw = kw_map.get("module")
                        mod_ok = (
                            "module" not in kw_map
                            or (isinstance(mod_kw, ast.Constant) and mod_kw.value in (None, "__main__"))
                            or is_self_module_expr(mod_kw, local_binds)
                        )
                        dup_kw = (
                            (len(node.args) >= 1 and "module" in kw_map)
                            or (len(node.args) >= 2 and "defaultTest" in kw_map)
                            or (len(node.args) >= 3 and "argv" in kw_map)
                            or (len(node.args) >= 5 and "testLoader" in kw_map)
                        )
                        argv_arg = node.args[2] if len(node.args) >= 3 else kw_map.get("argv")
                        tl_arg = node.args[4] if len(node.args) >= 5 else kw_map.get("testLoader")
                        main_lobj = (
                            default_loader
                            if tl_arg is None
                            else eval_loader(tl_arg, lenv, eff_locals, is_mod_scope)
                        )
                        bad_kw = (
                            dup_kw
                            or main_lobj is None
                            or main_lobj.invalid
                            or all_loaders_poisoned
                            or has_star_kw
                            or not mod_ok
                            or not is_prog_only_argv(argv_arg)
                        )
                        pos0_ok = len(node.args) == 0 or (
                            (
                                isinstance(node.args[0], ast.Constant)
                                and node.args[0].value in (None, "__main__")
                            )
                            or is_self_module_expr(node.args[0], local_binds)
                        )
                        if not bad_kw and len(node.args) <= 6 and pos0_ok:
                            dt = node.args[1] if len(node.args) >= 2 else kw_map.get("defaultTest")
                            if dt is None or (isinstance(dt, ast.Constant) and dt.value is None):
                                ok_all = True
                                for c in defined_classes:
                                    csel = select_class_counts(main_lobj, c)
                                    if csel is None:
                                        ok_all = False
                                        break
                                    sel_counts.update(csel)
                                if not ok_all:
                                    sel_counts.clear()
                            else:
                                parsed = parse_selector_const(dt, main_lobj)
                                if parsed is not None:
                                    sel_counts.update(parsed)
                    prun = _PendingRun(sel_counts, cur_guards)
                    if not stays_alive:
                        commit_runs([prun])
                        proc_exited = True
                        return None
                    ever_created_run = True
                    return _FlowVal("prog", [prun])
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "run"
                    and len(node.args) == 1
                    and not node.keywords
                    and is_runner_instance(node.func.value)
                ):
                    sobj = eval_suite(node.args[0], env, lenv, eff_locals, is_mod_scope)
                    ever_created_run = True
                    cnts = sobj.resolve() if sobj is not None else Counter()
                    return _FlowVal("result", [_PendingRun(cnts, cur_guards)])
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "wasSuccessful"
                    and not node.args
                    and not node.keywords
                    and func_base_fv is not None
                    and func_base_fv.kind == "result"
                ):
                    return _FlowVal("ok_bool", func_base_fv.runs)
                if is_exit_call(node):
                    if (
                        len(node.args) == 1
                        and not node.keywords
                        and arg_fvs[0] is not None
                        and arg_fvs[0].kind in ("fail_bool", "fail_code")
                    ):
                        commit_runs(arg_fvs[0].runs)
                    proc_exited = True
                    return None
                if isinstance(node.func, ast.Attribute):
                    if not is_ro_suite_call(node):
                        mutate_suite_var(expr_root_name(node.func.value))
                    if not is_ro_loader_call(node):
                        mutate_loader_expr(node.func.value)
                    if is_sys_argv_expr(node.func.value) and node.func.attr not in (
                        "copy",
                        "count",
                        "index",
                    ):
                        sys_argv_tainted = True
                if not is_ut_suite_ctor(node):
                    for a in node.args:
                        mutate_suite_var(expr_root_name(a))
                        mutate_loader_expr(a)
                        if is_sys_argv_expr(a):
                            sys_argv_tainted = True
                    for kw in node.keywords:
                        mutate_suite_var(expr_root_name(kw.value))
                        mutate_loader_expr(kw.value)
                        if is_sys_argv_expr(kw.value):
                            sys_argv_tainted = True
                return None
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                visit_expr_and_flow(ch)
                if proc_exited:
                    return None
            return None

        def register_top_ifs(if_stmt: ast.If) -> None:
            for sub in (*if_stmt.body, *if_stmt.orelse):
                if (
                    isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and sub.name.startswith("test_")
                    and is_clean_mod_bind(sub.name)
                ):
                    defined_top_items.add(sub.name)
                elif isinstance(sub, ast.If):
                    register_top_ifs(sub)

        def invalidate_branch_mutations(branch_stmt: ast.stmt) -> None:
            nonlocal sys_argv_tainted
            sub_binds, sub_tainted, _ = _py_scope_analysis([branch_stmt], set(mod_binds))
            for n in ast.walk(branch_stmt):
                if isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(
                    n.ctx, (ast.Store, ast.Del)
                ):
                    mutate_suite_var(expr_root_name(n))
                    mutate_loader_expr(n)
                    if touches_sys_argv_target(n):
                        sys_argv_tainted = True
                elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    if is_sys_argv_expr(n):
                        sys_argv_tainted = True
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if not is_ro_suite_call(n):
                        mutate_suite_var(expr_root_name(n.func.value))
                    if not is_ro_loader_call(n):
                        mutate_loader_expr(n.func.value)
                    if is_sys_argv_expr(n.func.value) and n.func.attr not in (
                        "copy",
                        "count",
                        "index",
                    ):
                        sys_argv_tainted = True
            for k in set(sub_binds) | sub_tainted:
                use_g = is_mod_scope or k in global_decls
                (mod_suite_env if use_g else env).pop(k, None)
                (mod_runner_vars if use_g else runner_vars).discard(k)
                (mod_loader_env if use_g else lenv).pop(k, None)
                (mod_flow_env if use_g else flow_env).pop(k, None)
                local_bools.pop(k, None)

        def walk_stmts(block: list[ast.stmt], is_top: bool) -> bool:
            nonlocal proc_exited, cur_guards, saw_return, all_loaders_poisoned, sys_argv_tainted
            for idx_s, s in enumerate(block):
                rest_stmts = block[idx_s + 1 :]
                if proc_exited:
                    return True
                if isinstance(s, ast.ClassDef):
                    for d in s.decorator_list:
                        visit_expr_and_flow(d)
                    for b in (*s.bases, *(kw.value for kw in s.keywords)):
                        visit_expr_and_flow(b)
                    if not proc_exited:
                        cls_init_stmts = [
                            st
                            for st in s.body
                            if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))
                        ]
                        cls_ibinds, _, _ = _py_scope_analysis(cls_init_stmts, set(mod_binds))
                        exec_block(cls_init_stmts, set(cls_ibinds), depth + 1, False, False, cur_guards)
                    if proc_exited:
                        return True
                    if is_top and is_clean_mod_bind(s.name):
                        methods: set[str] = set()
                        collect_cls_test_names(s.body, methods)
                        defined_classes[s.name] = methods
                        defined_top_items.add(s.name)
                    prefix_stmts.append(s)
                    continue
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if is_top:
                        for d in s.decorator_list:
                            visit_expr_and_flow(d)
                        if proc_exited:
                            return True
                        if s.name.startswith("test_") and is_clean_mod_bind(s.name):
                            defined_top_items.add(s.name)
                    prefix_stmts.append(s)
                    continue
                if is_top and isinstance(s, ast.If) and is_main_guard(s.test):
                    if walk_stmts(s.body, False):
                        return True
                    prefix_stmts.append(s)
                    continue
                if isinstance(s, ast.If):
                    if is_top:
                        register_top_ifs(s)
                    tfv = visit_expr_and_flow(s.test)
                    if proc_exited:
                        return True
                    cb = eval_const_bool(s.test)
                    if cb is True:
                        if walk_stmts(s.body, is_top):
                            return True
                        prefix_stmts.append(s)
                        continue
                    if cb is False:
                        if s.orelse and walk_stmts(s.orelse, is_top):
                            return True
                        prefix_stmts.append(s)
                        continue
                    if tfv is not None and tfv.kind in ("fail_bool", "fail_code"):
                        if not s.orelse and is_unconditional_nonzero_exit(s.body):
                            commit_runs(tfv.runs)
                            prefix_stmts.append(s)
                            continue
                        if (
                            s.orelse
                            and is_unconditional_nonzero_exit(s.body)
                            and is_unconditional_zero_exit(s.orelse)
                        ):
                            commit_runs(checked_runs + tfv.runs)
                            proc_exited = True
                            return True
                        if not s.orelse and is_single_const_return(s.body, True):
                            checked_runs.extend(tfv.runs)
                            prefix_stmts.append(s)
                            continue
                        if (
                            s.orelse
                            and is_single_const_return(s.body, True)
                            and is_single_const_return(s.orelse, False)
                        ):
                            ret_outcomes.append(_FlowVal("fail_code", checked_runs + tfv.runs))
                            saw_return = True
                            return True
                    if tfv is not None and tfv.kind == "ok_bool":
                        eff_else = s.orelse if s.orelse else rest_stmts
                        if is_single_const_return(s.body, False) and is_single_const_return(
                            eff_else, True
                        ):
                            ret_outcomes.append(_FlowVal("fail_code", checked_runs + tfv.runs))
                            saw_return = True
                            return True
                        if is_unconditional_zero_exit(s.body) and is_unconditional_nonzero_exit(
                            eff_else
                        ):
                            commit_runs(checked_runs + tfv.runs)
                            proc_exited = True
                            return True
                    inc_ret = not is_mod_scope
                    body_aborts = block_may_abort(s.body, inc_ret)
                    else_aborts = block_may_abort(s.orelse, inc_ret)
                    invalidate_branch_mutations(s)
                    if body_aborts or else_aborts:
                        poison_all_pending_runs()
                        mod_flow_env.clear()
                        if ever_created_run:
                            ret_outcomes.append(None)
                            flow_env.clear()
                            checked_runs.clear()
                        if s.orelse and block_always_aborts(s.body, inc_ret) and block_always_aborts(
                            s.orelse, inc_ret
                        ):
                            saw_return = True
                            return True
                        if body_aborts and else_aborts:
                            cur_guards = (*cur_guards, make_path_guard("?run:", s.test))
                        elif body_aborts:
                            cur_guards = (*cur_guards, make_path_guard("-run:", s.test))
                        else:
                            cur_guards = (*cur_guards, make_path_guard("+run:", s.test))
                    prefix_stmts.append(s)
                    continue
                if isinstance(s, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.Match)):
                    inc_ret = not is_mod_scope
                    invalidate_branch_mutations(s)
                    if block_may_abort([s], inc_ret):
                        poison_all_pending_runs()
                        mod_flow_env.clear()
                        if ever_created_run:
                            ret_outcomes.append(None)
                            flow_env.clear()
                            checked_runs.clear()
                        cur_guards = (*cur_guards, f"stmt:{ast.dump(s)}")
                    prefix_stmts.append(s)
                    continue
                if (
                    isinstance(s, ast.Expr)
                    and isinstance(s.value, ast.Call)
                    and isinstance(s.value.func, ast.Attribute)
                    and isinstance(s.value.func.value, ast.Name)
                    and s.value.func.attr in ("addTest", "addTests")
                    and len(s.value.args) == 1
                    and not s.value.keywords
                ):
                    sv_obj = lookup_suite_var(s.value.func.value.id, env, eff_locals, is_mod_scope)
                    if sv_obj is not None:
                        arg0 = s.value.args[0]
                        if s.value.func.attr == "addTests" and isinstance(arg0, (ast.List, ast.Tuple)):
                            items = list(arg0.elts)
                        else:
                            items = [arg0]
                        new_kids: list[_SuiteObj] = []
                        bad_add = False
                        for it in items:
                            visit_expr_and_flow(it)
                            ch = eval_suite(it, env, lenv, eff_locals, is_mod_scope)
                            if ch is None:
                                bad_add = True
                            else:
                                new_kids.append(ch)
                        if bad_add:
                            sv_obj.wipe()
                        else:
                            sv_obj.children.extend(new_kids)
                        prefix_stmts.append(s)
                        continue
                if isinstance(s, ast.Raise):
                    exc_fv = visit_expr_and_flow(s.exc) if s.exc is not None else None
                    if exc_fv is not None and exc_fv.kind == "sysexit_fail":
                        commit_runs(exc_fv.runs)
                    proc_exited = True
                    return True
                if isinstance(s, ast.Return):
                    rfv = visit_expr_and_flow(s.value) if s.value is not None else None
                    if proc_exited:
                        return True
                    if rfv is not None and rfv.kind in ("fail_bool", "fail_code"):
                        ret_outcomes.append(_FlowVal("fail_code", checked_runs + rfv.runs))
                    elif checked_runs and is_zero_exit_const(s.value):
                        ret_outcomes.append(_FlowVal("fail_code", list(checked_runs)))
                    elif ever_created_run:
                        ret_outcomes.append(None)
                    saw_return = True
                    return True
                single_name_bind: tuple[str, ast.AST] | None = None
                single_attr_bind: tuple[ast.Attribute, ast.AST] | None = None
                if isinstance(s, ast.Assign) and len(s.targets) == 1:
                    if isinstance(s.targets[0], ast.Name):
                        single_name_bind = (s.targets[0].id, s.value)
                    elif isinstance(s.targets[0], ast.Attribute):
                        single_attr_bind = (s.targets[0], s.value)
                elif isinstance(s, ast.AnnAssign) and s.value is not None:
                    if isinstance(s.target, ast.Name):
                        single_name_bind = (s.target.id, s.value)
                    elif isinstance(s.target, ast.Attribute):
                        single_attr_bind = (s.target, s.value)
                if single_name_bind is not None:
                    tname, val_node = single_name_bind
                    rhs_fv = visit_expr_and_flow(val_node)
                    if proc_exited:
                        return True
                    use_g = is_mod_scope or tname in global_decls
                    t_env = mod_suite_env if use_g else env
                    t_run = mod_runner_vars if use_g else runner_vars
                    t_ldr = mod_loader_env if use_g else lenv
                    t_flw = mod_flow_env if use_g else flow_env
                    if rhs_fv is not None:
                        t_flw[tname] = rhs_fv
                    else:
                        t_flw.pop(tname, None)
                    if isinstance(val_node, ast.Call) and is_ut_runner_ctor(val_node):
                        t_run.add(tname)
                    else:
                        t_run.discard(tname)
                    lobj_rhs = eval_loader(val_node, lenv, eff_locals, is_mod_scope)
                    if lobj_rhs is not None:
                        t_ldr[tname] = lobj_rhs
                    else:
                        t_ldr.pop(tname, None)
                    cb_val = eval_const_bool(val_node)
                    if cb_val is not None and isinstance(val_node, (ast.Constant, ast.Name, ast.UnaryOp)):
                        local_bools[tname] = cb_val
                    else:
                        local_bools.pop(tname, None)
                    sobj = eval_suite(val_node, env, lenv, eff_locals, is_mod_scope)
                    if sobj is not None:
                        t_env[tname] = sobj
                    else:
                        t_env.pop(tname, None)
                    t_argv = mod_argv_aliases if use_g else loc_argv_aliases
                    if is_sys_argv_expr(val_node):
                        t_argv.add(tname)
                    else:
                        if tname in mod_argv_aliases and use_g:
                            sys_argv_tainted = True
                        t_argv.discard(tname)
                elif single_attr_bind is not None:
                    atg, val_node = single_attr_bind
                    visit_expr_and_flow(atg.value)
                    visit_expr_and_flow(val_node)
                    if proc_exited:
                        return True
                    if touches_sys_argv_target(atg):
                        sys_argv_tainted = True
                    mutate_suite_var(expr_root_name(atg))
                    if is_loader_cls_expr(atg.value):
                        all_loaders_poisoned = True
                        default_loader.wipe()
                    else:
                        target_ldr = eval_loader(atg.value, lenv, eff_locals, is_mod_scope)
                        if target_ldr is not None and not isinstance(atg.value, ast.Call):
                            if (
                                atg.attr == "testMethodPrefix"
                                and isinstance(val_node, ast.Constant)
                                and isinstance(val_node.value, str)
                                and len(val_node.value) > 0
                            ):
                                target_ldr.prefix = val_node.value
                            elif atg.attr == "testNamePatterns":
                                if isinstance(val_node, ast.Constant) and val_node.value is None:
                                    target_ldr.patterns = None
                                elif isinstance(val_node, (ast.List, ast.Tuple)) and all(
                                    isinstance(e, ast.Constant) and isinstance(e.value, str)
                                    for e in val_node.elts
                                ):
                                    target_ldr.patterns = tuple(e.value for e in val_node.elts)
                                else:
                                    target_ldr.wipe()
                            else:
                                target_ldr.wipe()
                        else:
                            mutate_loader_expr(atg)
                else:
                    visit_expr_and_flow(s)
                    if proc_exited:
                        return True
                    if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
                        tgs = (
                            s.targets
                            if isinstance(s, (ast.Assign, ast.Delete))
                            else ([s.target] if hasattr(s, "target") else [])
                        )
                        for tg in tgs:
                            if touches_sys_argv_target(tg):
                                sys_argv_tainted = True
                            for n in ast.walk(tg):
                                if isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(
                                    n.ctx, (ast.Store, ast.Del)
                                ):
                                    mutate_suite_var(expr_root_name(n))
                                    mutate_loader_expr(n)
                                    if touches_sys_argv_target(n):
                                        sys_argv_tainted = True
                        if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                            mutate_suite_var(s.target.id)
                            mutate_loader_expr(s.target)
                        sub_binds, _, _ = _py_scope_analysis([s], set(mod_binds))
                        for k in sub_binds:
                            use_g = is_mod_scope or k in global_decls
                            (mod_suite_env if use_g else env).pop(k, None)
                            (mod_runner_vars if use_g else runner_vars).discard(k)
                            (mod_loader_env if use_g else lenv).pop(k, None)
                            (mod_flow_env if use_g else flow_env).pop(k, None)
                            local_bools.pop(k, None)
                prefix_stmts.append(s)
            return proc_exited

        exited = walk_stmts(stmts, top_level)
        if not is_mod_scope and ever_created_run and not saw_return and not proc_exited:
            ret_outcomes.append(None)
        if ret_outcomes and all(r is not None for r in ret_outcomes):
            merged: list[_PendingRun] = []
            for r in ret_outcomes:
                if r is not None:
                    merged.extend(pr for pr in r.runs if not pr.poisoned)
            if merged:
                return exited, _FlowVal("fail_code", merged), cur_guards
        return exited, None, cur_guards

    exec_block(tree.body, set(), 0, True, True, ())
    runner_raw_sig = tuple(
        ast.dump(s)
        for s in tree.body
        if not isinstance(s, ast.ClassDef)
        and not (isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name.startswith("test_"))
    )
    if "load_tests" in mod_binds:
        return True, {}, {}, defined_top_items, runner_raw_sig, exec_tainted, exec_global_taint
    ran_guards_out = {k: tuple(v) for k, v in ran_guards_acc.items()}
    return (
        has_runner_mode,
        dict(ran_counts),
        ran_guards_out,
        defined_top_items,
        runner_raw_sig,
        exec_tainted,
        exec_global_taint,
    )


def _collect_py_test_sigs(
    src: str,
) -> tuple[
    dict[str, tuple[str, int, tuple[str, ...], tuple, tuple, tuple]],
    dict[str, tuple[int, tuple[str, ...], tuple]],
    bool,
    bool,
    bool,
    tuple[str, ...],
]:
    import ast
    from collections import Counter

    def is_safe_cls_stmt(st: ast.stmt) -> bool:
        if isinstance(
            st,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Pass),
        ):
            return True
        if isinstance(st, ast.If):
            return all(is_safe_cls_stmt(sub) for sub in (*st.body, *st.orelse))
        return False

    def is_cond_only_tests(st: ast.stmt) -> bool:
        if not isinstance(st, ast.If):
            return False
        return all(
            (isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test_"))
            or isinstance(sub, ast.Pass)
            or is_cond_only_tests(sub)
            for sub in (*st.body, *st.orelse)
        )

    tree = ast.parse(src)
    out: dict[str, tuple[str, int, tuple[str, ...], tuple, tuple, tuple]] = {}
    reachable: dict[str, tuple[int, tuple[str, ...], tuple]] = {}

    def strip_doc(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:]
        return body

    mod_binds, mod_tainted, mod_global_taint = _py_scope_analysis(tree.body)
    mod_defs = _collect_scope_defs(tree.body, False, set(mod_binds))

    (
        has_runner_mode,
        ran_counts,
        ran_guards,
        defined_top_items,
        runner_raw_sig,
        exec_tainted,
        exec_global_taint,
    ) = _py_runner_selection(tree, mod_binds, mod_tainted, mod_defs)
    mod_tainted = set(mod_tainted) | exec_tainted
    mod_global_taint = mod_global_taint or exec_global_taint

    mod_lifecycle_tainted = False
    mod_lifecycle_parts: list[tuple[str, str]] = []
    top_hook_defs = {
        s.name: s
        for s in tree.body
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name in _MODULE_LIFECYCLE_HOOKS
    }
    for hk in sorted(_MODULE_LIFECYCLE_HOOKS):
        bcnt = mod_binds.get(hk, 0)
        if bcnt == 0:
            continue
        if bcnt != 1 or hk in mod_tainted or hk not in top_hook_defs:
            mod_lifecycle_tainted = True
        else:
            hk_tok = _resolve_guard_token(
                "+hook:", ast.Name(id=hk, ctx=ast.Load()), {}, set(), mod_defs, mod_tainted, "none"
            )
            mod_lifecycle_parts.append((hk, hk_tok))
    if mod_lifecycle_tainted:
        mod_global_taint = True
    mod_lifecycle_sig = tuple(mod_lifecycle_parts)

    def stmt_touches_protected_protocol(st: ast.stmt) -> bool:
        sb, st_tainted, st_gt = _py_scope_analysis([st], set(mod_binds))
        return st_gt or any(_is_testcase_protocol_attr(k) for k in (set(sb) | st_tainted))

    def build_fn_sig(st: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple:
        fb = strip_doc(st.body)
        return (
            type(st).__name__,
            ast.dump(st.args),
            tuple(ast.dump(d) for d in st.decorator_list),
            ast.dump(st.returns) if st.returns else "",
            tuple(ast.dump(tp) for tp in getattr(st, "type_params", ())),
            tuple(ast.dump(x) for x in fb),
        )

    def guard_token(
        sign: str,
        test_expr: ast.AST,
        cls_defs: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]],
        cls_tainted: set[str],
        start_in_cls: bool,
    ) -> str:
        return _resolve_guard_token(
            sign,
            test_expr,
            cls_defs,
            cls_tainted,
            mod_defs,
            mod_tainted,
            "cls" if start_in_cls else "none",
        )

    def target_run_info(cls_nm: str, qname: str) -> tuple[int, tuple[str, ...]]:
        if not has_runner_mode:
            top_nm = cls_nm if cls_nm else qname
            return (1 if top_nm in defined_top_items else 0), ()
        if not cls_nm or cls_nm not in defined_top_items:
            return 0, ()
        runs = ran_counts.get(cls_nm, 0) + ran_counts.get(qname, 0)
        g_list = ran_guards.get(cls_nm, ()) + ran_guards.get(qname, ())
        flat_g = tuple(f"run#{idx}:{'&'.join(gs)}" for idx, gs in enumerate(sorted(g_list)))
        return runs, flat_g

    def collect_cls_methods(
        stmts: list[ast.stmt],
        cls_nm: str,
        cls_core: tuple,
        other_stmts: Counter,
        cls_binds: dict[str, int],
        cls_tainted: set[str],
        cls_defs: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]],
        cls_reach_ok: bool,
        cls_rename_ok: bool,
        guards: tuple[str, ...],
    ) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name.startswith("test_"):
                if cls_binds.get(st.name, 0) != 1 or st.name in cls_tainted:
                    continue
                qname = f"{cls_nm}.{st.name}"
                runs, r_guards = target_run_info(cls_nm, qname)
                eff_guards = (*guards, *r_guards)
                no_skip = not _has_skip_decorator(st.decorator_list)
                if cls_reach_ok and no_skip:
                    reachable[qname] = (runs, eff_guards, cls_core)
                if cls_rename_ok and no_skip:
                    out[qname] = (
                        cls_nm,
                        runs,
                        eff_guards,
                        (cls_core,),
                        (other_stmts,),
                        build_fn_sig(st),
                    )
            elif isinstance(st, ast.If):
                pos_g = (*guards, guard_token("+", st.test, cls_defs, cls_tainted, True))
                neg_g = (*guards, guard_token("-", st.test, cls_defs, cls_tainted, True))
                collect_cls_methods(
                    st.body, cls_nm, cls_core, other_stmts, cls_binds, cls_tainted, cls_defs, cls_reach_ok, cls_rename_ok, pos_g
                )
                collect_cls_methods(
                    st.orelse, cls_nm, cls_core, other_stmts, cls_binds, cls_tainted, cls_defs, cls_reach_ok, cls_rename_ok, neg_g
                )

    def collect_top_fns(stmts: list[ast.stmt], guards: tuple[str, ...]) -> None:
        top_core = (True, mod_lifecycle_sig)
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name.startswith("test_"):
                if mod_binds.get(st.name, 0) != 1 or st.name in mod_tainted or mod_global_taint:
                    continue
                runs, r_guards = target_run_info("", st.name)
                eff_guards = (*guards, *r_guards)
                if not _has_skip_decorator(st.decorator_list):
                    reachable[st.name] = (runs, eff_guards, top_core)
                    out[st.name] = ("", runs, eff_guards, (top_core,), (), build_fn_sig(st))
            elif isinstance(st, ast.If) and not is_main_if(st):
                pos_g = (*guards, guard_token("+", st.test, {}, set(), False))
                neg_g = (*guards, guard_token("-", st.test, {}, set(), False))
                collect_top_fns(st.body, pos_g)
                collect_top_fns(st.orelse, neg_g)

    def is_main_if(st: ast.If) -> bool:
        return any(isinstance(n, ast.Name) and n.id == "__name__" for n in ast.walk(st.test))

    collect_top_fns(tree.body, ())

    for s in tree.body:
        if isinstance(s, ast.ClassDef):
            if s.name not in defined_top_items:
                continue
            if mod_binds.get(s.name, 0) != 1 or s.name in mod_tainted:
                continue
            cb = strip_doc(s.body)
            cls_binds, cls_tainted, cls_global_taint = _py_scope_analysis(cb, set(mod_binds))
            cls_defs = _collect_scope_defs(cb, True, set(mod_binds))
            proto_tainted = any(_is_testcase_protocol_attr(k) for k in cls_tainted) or any(
                _is_testcase_protocol_attr(k) and v > 1 for k, v in cls_binds.items()
            )
            is_discoverable_cls = bool(s.bases) or s.name.startswith("Test")
            core_stmts = [
                ast.dump(st)
                for st in cb
                if not (isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name.startswith("test_"))
                and stmt_touches_protected_protocol(st)
            ]
            other_stmts = Counter(
                ast.dump(st)
                for st in cb
                if not (isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name.startswith("test_"))
                and not isinstance(st, ast.ClassDef)
                and not stmt_touches_protected_protocol(st)
                and not is_cond_only_tests(st)
            )
            cls_core = (
                is_discoverable_cls,
                mod_lifecycle_sig,
                tuple(ast.dump(b) for b in s.bases),
                tuple(ast.dump(k) for k in s.keywords),
                tuple(ast.dump(d) for d in s.decorator_list),
                tuple(ast.dump(tp) for tp in getattr(s, "type_params", ())),
                tuple(core_stmts),
            )
            cls_reach_ok = (
                not mod_global_taint
                and not cls_global_taint
                and not proto_tainted
                and is_discoverable_cls
                and not _has_skip_decorator(s.decorator_list)
            )
            non_test_tainted = any(not k.startswith("test_") for k in cls_tainted) or any(
                not k.startswith("test_") and v > 1 for k, v in cls_binds.items()
            )
            cls_rename_ok = (
                cls_reach_ok
                and not non_test_tainted
                and all(is_safe_cls_stmt(st) for st in cb)
            )
            collect_cls_methods(
                cb, s.name, cls_core, other_stmts, cls_binds, cls_tainted, cls_defs, cls_reach_ok, cls_rename_ok, ()
            )
    has_active_runner = has_runner_mode and any(v > 0 for v in ran_counts.values())
    return out, reachable, mod_global_taint, has_runner_mode, has_active_runner, runner_raw_sig



def _audit_py_test_diff_fns(
    base_src: str,
    head_src: str,
    base_asserts: dict[str, int],
    head_asserts: dict[str, int],
) -> list[str]:
    try:
        base_sigs, base_reach, _, b_rmode, base_has_runner, b_rsig = _collect_py_test_sigs(base_src)
        head_sigs, head_reach, head_global_taint, h_rmode, head_has_runner, h_rsig = (
            _collect_py_test_sigs(head_src)
        )
    except SyntaxError:
        return [fn for fn, on in base_asserts.items() if head_asserts.get(fn, -1) < on]
    if base_has_runner and not head_has_runner:
        return list(base_asserts)
    if b_rmode and not base_has_runner and (not h_rmode or h_rsig != b_rsig):
        return list(base_asserts)
    bad: list[str] = []
    missing_old: list[tuple[str, int]] = []
    for fn, on in base_asserts.items():
        if fn in head_asserts:
            if head_asserts[fn] < on:
                bad.append(fn)
            elif fn in base_reach:
                hr = head_reach.get(fn)
                b_runs, b_guards, b_core = base_reach[fn]
                if hr is None or hr[0] < b_runs or hr[1] != b_guards or hr[2] != b_core:
                    bad.append(fn)
        else:
            missing_old.append((fn, on))
    if not missing_old:
        return bad
    if head_global_taint:
        return bad + [fn for fn, _ in missing_old]
    pool = [nfn for nfn in head_asserts if nfn not in base_asserts and nfn in head_sigs]
    adj: list[list[int]] = []
    for fn, on in missing_old:
        bsig = base_sigs.get(fn)
        edges: list[int] = []
        if bsig is not None:
            b_cls, b_runs, b_guards, b_core, b_helpers, b_fn = bsig
            for j, nfn in enumerate(pool):
                if head_asserts.get(nfn, -1) < on:
                    continue
                h_cls, h_runs, h_guards, h_core, h_helpers, h_fn = head_sigs[nfn]
                if h_runs < b_runs or h_guards != b_guards:
                    continue
                core_ok = len(b_core) == len(h_core) and all(
                    (not bc[0] or hc[0]) and bc[1:] == hc[1:] for bc, hc in zip(b_core, h_core)
                )
                helpers_ok = len(b_helpers) == len(h_helpers) and all(
                    (hc >= bc if b_cls == h_cls else hc == bc)
                    for bc, hc in zip(b_helpers, h_helpers)
                )
                if b_fn == h_fn and core_ok and helpers_ok:
                    edges.append(j)
        adj.append(edges)
    match_r = [-1] * len(pool)
    match_l = [-1] * len(missing_old)

    def dfs(u: int, seen: set[int]) -> bool:
        for v_idx in adj[u]:
            if v_idx in seen:
                continue
            seen.add(v_idx)
            if match_r[v_idx] == -1 or dfs(match_r[v_idx], seen):
                match_r[v_idx] = u
                match_l[u] = v_idx
                return True
        return False

    for i in range(len(missing_old)):
        dfs(i, set())
    for i, (fn, _) in enumerate(missing_old):
        if match_l[i] == -1:
            bad.append(fn)
    return bad

def check_diff(git_dir: str, base: str, head: str) -> dict:
    """Zero-human-burden monotonic anti-weakening + policy trusted_files diff audit over merge-base..head."""
    import ast
    import json
    import tomllib

    mb, entries = _git_diff_entries(git_dir, base, head)
    paths = sorted({p for _, o, n in entries for p in (o, n)})

    def show(rev: str, rel: str) -> str:
        return _git_show(git_dir, rev, rel)

    def load_toml(rev: str, rel: str) -> dict:
        return tomllib.loads(show(rev, rel))

    v: list[str] = []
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
        if op.startswith("tests/") and op != "tests/_witness.py" and st == "D":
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
                        base_src = show(mb, op)
                        bs = _audit_py_source(base_src, op, check_witness=False, ban_redef=False)
                        if hs["active"] < bs["active"] or hs["skipped"] > bs["skipped"]:
                            v.append(f"[test-integrity] shrunk/skipped {np}")
                        for fn in _audit_py_test_diff_fns(
                            base_src, head_src, bs["fn_asserts"], hs["fn_asserts"]
                        ):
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
                    if isinstance(n, ast.FunctionDef) and (n.name == "main" or n.name.startswith("check_"))
                }
                base_fns = sorted(
                    n.name for n in ot.body
                    if isinstance(n, ast.FunctionDef) and (n.name == "main" or n.name.startswith("check_"))
                )
                for fn in base_fns:
                    if fn not in nfns or _is_gutted_guard_fn(nfns[fn]):
                        v.append(f"[governance] removed/gutted {fn} in tools/repo_guard.py")
        if np in ("AGENTS.md", ".agentic-review.md") and is_mod and op == np:
            v.extend(_audit_charter_diff(np, show(mb, op), show(head, np)))
        if "bench/ratchet.json" in (op, np) and is_mod:
            try:
                oj, nj = json.loads(show(mb, op)), json.loads(show(head, np))
            except json.JSONDecodeError as exc:
                v.append(f"[ratchet] invalid JSON in bench/ratchet.json: {exc}")
            else:
                for k, ov in oj.items():
                    if k.startswith("max_") and isinstance(ov, (int, float)):
                        if not isinstance(nv := nj.get(k), (int, float)) or nv > ov:
                            v.append(f"[ratchet] raised/removed ceiling {k}: {ov}->{nj.get(k)}")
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
                if not is_refactor:
                    for sec, os_, ns_ in all_secs:
                        if not isinstance(ns_, dict):
                            ns_ = {}
                        for fk in ("min_geomean_speedup", "min_native_count"):
                            if fk in os_ and ns_.get(fk, -1) < os_[fk]:
                                v.append(f"[ratchet] lowered {sec}.{fk} without refactor+phase")

    v.extend(_audit_charter_tree_modes(git_dir, mb, head, paths))
    for p in trusted_paths:
        if not p.startswith("tests/") and p != "bench/ratchet.json":
            v.append(f"[trusted-files] modified protected path without label: {p}")

    eng_p = sorted({p for p in paths if p.startswith(ENG_PFX) or p in ENG_EXACT})
    bench_p = sorted({p for p in paths if p.startswith("bench/") and p != "bench/ratchet.json"})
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


def main(argv: list[str] | None = None) -> int:
    gc.disable()
    av, flags, i = list(sys.argv[1:] if argv is None else argv), set(), 0
    opts = {"--root": os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "--git-dir": None, "--base": None, "--head": "HEAD"}
    while i < len(av):
        if av[i] in opts:
            opts[av[i]] = av[i + 1]
            i += 2
        elif av[i] in ("--sloc", "--check-diff", "--check-test-diff", "--classify-diff", "--json"):
            flags.add(av[i])
            i += 1
        else:
            sys.stderr.write(f"ERROR: unknown arg {av[i]!r}\n")
            return 2
    root, gdir, as_json = os.path.realpath(opts["--root"]), os.path.realpath(opts["--git-dir"] or opts["--root"]), "--json" in flags
    if flags & {"--classify-diff", "--check-diff", "--check-test-diff"}:
        import json
        if not opts["--base"]:
            sys.stderr.write("ERROR: --base <ref> required\n")
            return 2
        if "--classify-diff" in flags:
            res = classify_diff(gdir, opts["--base"], opts["--head"])
            print(json.dumps(res, indent=2))
            return 0
        res = check_diff(gdir, opts["--base"], opts["--head"])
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
        t, r, s = sloc["total"], sloc["rust_sloc"], sloc["stdlib_sloc"]
        if as_json:
            print(json.dumps(sloc, indent=2))
        else:
            print(f"Core Engine SLOC (Rust + C11 island): {t['code']} code / {t['total']} total ({t['files']} files)")
            print(f"  stdlib_sloc : {s['code']:6d} code / {s['total']:6d} total ({s['files']} files)")
            print(f"  rust_sloc   : {r['code']:6d} code / {r['total']:6d} total ({r['files']} files)")
            for k, s in list(sloc["subsystems"].items()) + [(f"rust:{c}", cs) for c, cs in r["crates"].items()]:
                print(f"  {k:12s}: {s['code']:6d} code / {s['total']:6d} total ({s['files']} files)")
        return 0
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
        print(
            f"repo_guard: ok={rep['ok']} errors={len(errors)} warnings={len(warns)} "
            f"core_sloc={t['code']} stdlib_sloc={s['code']} rust_sloc={r['code']} ({t['files']} files) "
            f"bare_af={af_n} import_pass={ie_n}"
        )
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
