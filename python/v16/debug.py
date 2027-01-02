# SPDX-License-Identifier: MIT
"""Dedicated internal diagnostics, CI controls, and fault-bisection surface (`v16.debug`).

Consolidates internal controls away from the 8-primitive top-level `v16` API:
  - `snapshot(fn, sample_args=())`: aligns CPython 3.15 adaptive bytecode, orthogonal PrimIR,
    and symmetric ARM64 + x86_64 machine code.
  - `dry_run(fn, sample_args=(), arch="arm64", *, type_hints=True)`: dual-ISA dry compilation.
  - `bisect_command(cmd)`: isolates the first compiled function causing a crash or output
    divergence across multi-module workloads via `V16_MAX_COMPILES`.
  - `set_compile_fuel`, `set_max_code_bytes`, `set_allocator_mode`, `compiled_units`,
    `top_bailouts`, `enable_crash_diagnostics`, `memory_report`.

CLI usage:
  python -m v16.debug inspect pkg.mod:Class.method --args "[1.0, 2.0]" [--json]
  python -m v16.debug bisect -- python path/to/workload.py
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterator
from contextlib import contextmanager
import dis
import importlib
import json
import os
import subprocess
import sys
import tempfile
from typing import Any

import v16
from ._v16 import (
    _prim_schema as _raw_prim_schema,
    compile_dry_run as _compile_dry_run,
    compiled_units,
    enable_crash_diagnostics,
    memory_report,
    set_allocator_mode,
    set_compile_fuel,
    set_deopt_every,
    set_max_code_bytes,
    top_bailouts,
)

__all__ = [
    "snapshot",
    "dry_run",
    "prim_schema",
    "bisect_command",
    "set_compile_fuel",
    "set_deopt_every",
    "set_max_code_bytes",
    "set_allocator_mode",
    "compiled_units",
    "top_bailouts",
    "enable_crash_diagnostics",
    "memory_report",
]


def prim_schema() -> dict[str, list[str]]:
    """Return authoritative PrimIR op names and value types from `v16-ir` (`define_ops!`)."""
    return _raw_prim_schema()


def dry_run(
    fn: Any,
    sample_args: tuple[Any, ...] | list[Any] = (),
    arch: str = "arm64",
    *,
    type_hints: bool = True,
) -> dict[str, Any]:
    """Cross-compile `fn` to `arm64` or `x86_64` without installing executable code."""
    return _compile_dry_run(fn, tuple(sample_args), arch=arch, type_hints=type_hints)


def snapshot(fn: Any, sample_args: tuple[Any, ...] | list[Any] = ()) -> dict[str, Any]:
    """Return a typed tri-layer snapshot (CPython 3.15 IC bytecode + SSA + dual-ISA ASM)."""
    args_tup = tuple(sample_args)
    arm = dry_run(fn, args_tup, arch="arm64")
    x64 = dry_run(fn, args_tup, arch="x86_64")
    bc_rows = [
        {
            "offset": ins.offset,
            "line": ins.positions.lineno if ins.positions else None,
            "opname": ins.opname,
            "baseopname": ins.baseopname,
            "arg": ins.arg,
            "argrepr": ins.argrepr,
        }
        for ins in dis.get_instructions(fn, adaptive=True)
    ]
    st = v16.stats()
    return {
        "schema": "v16.debug.snapshot.v1",
        "qualname": fn.__qualname__,
        "filename": fn.__code__.co_filename,
        "firstlineno": fn.__code__.co_firstlineno,
        "ic_contract_verified": st.get("ic_contract_verified", False),
        "ok": bool(arm["ok"] and x64["ok"]),
        "error": arm.get("error") or x64.get("error", ""),
        "used_type_hints": arm.get("used_type_hints", False),
        "bytecode": bc_rows,
        "flat_ssa": arm.get("flat_ssa", []),
        "reg_alloc": arm.get("reg_alloc", []),
        "intrinsics": arm.get("lowered_intrinsics", []),
        "missed_optimizations": arm.get("missed_optimizations", []),
        "arm64": {"code_bytes": arm.get("code_bytes", 0), "asm": arm.get("ir_asm_map", [])},
        "x86_64": {"code_bytes": x64.get("code_bytes", 0), "asm": x64.get("ir_asm_map", [])},
    }


def _run_probe(
    cmd: list[str], env_patch: dict[str, str], timeout_sec: float, hook_dir: str = ""
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    py_dir = os.path.dirname(os.path.dirname(os.path.abspath(v16.__file__)))
    cur_pp = env.get("PYTHONPATH", "")
    parts = ([hook_dir] if hook_dir else []) + [py_dir] + ([cur_pp] if cur_pp else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env.update(env_patch)
    try:
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired as exc:
        out_s = (
            exc.stdout.decode("utf-8", "replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err_s = (
            exc.stderr.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        return subprocess.CompletedProcess(cmd, -9, out_s, err_s + "\nTIMEOUT")


def _is_sys_tmp(path: str) -> bool:
    real = os.path.realpath(path)
    return any(real == r or real.startswith(r + os.sep) for r in ("/tmp", "/private/tmp"))


@contextmanager
def _scratch_tmpdir(prefix: str = "v16_bisect_") -> Iterator[str]:
    """Create a private scratch directory outside `/tmp` and `/private/tmp`."""
    candidates: list[str] = []
    if env_tmp := os.environ.get("TMPDIR", "").strip():
        candidates.append(env_tmp)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if os.path.isfile(os.path.join(repo_root, "pyproject.toml")):
        candidates.append(os.path.join(repo_root, "target", "tmp"))
    if xdg := os.environ.get("XDG_CACHE_HOME", "").strip():
        candidates.append(os.path.join(xdg, "v16", "tmp"))
    home = os.path.expanduser("~")
    if home and home != "~":
        candidates.append(os.path.join(home, ".cache", "v16", "tmp"))
    chosen: tempfile.TemporaryDirectory[str] | None = None
    for raw in candidates:
        real = os.path.realpath(raw)
        if _is_sys_tmp(real):
            continue
        try:
            os.makedirs(real, exist_ok=True)
            chosen = tempfile.TemporaryDirectory(prefix=prefix, dir=real)
            break
        except OSError:
            continue
    if chosen is None:
        raise RuntimeError(
            "No writable non-/tmp scratch directory available; set TMPDIR to a writable NVMe directory"
        )
    with chosen as tmpdir:
        yield tmpdir


def bisect_command(
    cmd: list[str],
    *,
    warmup: int = 2,
    timeout_sec: float = 60.0,
    auto_site_hook: bool = False,
) -> dict[str, Any]:
    """Isolate the first compiled function causing crash, timeout, or stdout mismatch in O(log N) runs."""
    with _scratch_tmpdir(prefix="v16_bisect_") as tmpdir:
        hook_dir = ""
        if auto_site_hook:
            hook_dir = os.path.join(tmpdir, "site_hook")
            os.makedirs(hook_dir, exist_ok=True)
            with open(os.path.join(hook_dir, "sitecustomize.py"), "w", encoding="utf-8") as hf:
                hf.write(
                    "import os\n"
                    "w = os.environ.get('V16', '0')\n"
                    "if w not in ('', '0', 'false', 'False'):\n"
                    "    import v16, v16.debug\n"
                    "    v16.debug.enable_crash_diagnostics()\n"
                    "    v16.enable(warmup=int(w) if w.isdigit() else 8)\n"
                )
        trace_path = os.path.join(tmpdir, "compiles.jsonl")
        base = _run_probe(cmd, {"V16": "0", "V16_MAX_COMPILES": "0"}, timeout_sec, hook_dir)
        full = _run_probe(
            cmd,
            {"V16": str(warmup), "V16_DEBUG": "1", "V16_TRACE_COMPILES": trace_path},
            timeout_sec,
            hook_dir,
        )
        units: list[dict[str, Any]] = []
        if os.path.exists(trace_path):
            with open(trace_path, encoding="utf-8") as fp:
                units = [json.loads(ln) for ln in fp if ln.strip()]

        rc_mismatch = full.returncode != base.returncode

        def matches_base(cp: subprocess.CompletedProcess[str]) -> bool:
            if rc_mismatch:
                return cp.returncode == base.returncode
            return cp.returncode == base.returncode and cp.stdout == base.stdout

        if matches_base(full):
            return {
                "schema": "v16.debug.bisect.v1",
                "status": "clean",
                "compiled_count": len(units),
                "baseline_rc": base.returncode,
            }

        lo, hi = 1, max(len(units), 1)
        steps = 0
        fail_run = full
        while lo < hi:
            mid = (lo + hi) // 2
            steps += 1
            probe = _run_probe(
                cmd,
                {"V16": str(warmup), "V16_DEBUG": "1", "V16_MAX_COMPILES": str(mid)},
                timeout_sec,
                hook_dir,
            )
            if matches_base(probe):
                lo = mid + 1
            else:
                hi = mid
                fail_run = probe

        culprit = units[lo - 1] if 1 <= lo <= len(units) else {"seq": lo, "qualname": "<unknown>"}
        return {
            "schema": "v16.debug.bisect.v1",
            "status": "isolated",
            "compiled_count": len(units),
            "bisect_steps": steps,
            "culprit": culprit,
            "baseline_rc": base.returncode,
            "failure_rc": fail_run.returncode,
            "stderr_tail": fail_run.stderr[-2000:],
        }


def _resolve_target(spec: str) -> Any:
    mod_name, _, attr_path = spec.partition(":")
    if not attr_path:
        raise ValueError(f"Expected 'module:qualname', got {spec!r}")
    obj: Any = importlib.import_module(mod_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m v16.debug")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_ins = sub.add_parser("inspect", help="Snapshot bytecode, FlatSSA, and dual-ISA ASM")
    p_ins.add_argument("target", help="Import path 'module:func' or 'module:Class.method'")
    p_ins.add_argument("--args", default="()", help="Python literal sample args tuple/list")
    p_ins.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    p_bis = sub.add_parser("bisect", help="Bisect compile fuel across a target command")
    p_bis.add_argument("--warmup", type=int, default=2)
    p_bis.add_argument("--timeout", type=float, default=60.0)
    p_bis.add_argument("--json", action="store_true")
    p_bis.add_argument("cmd", nargs=argparse.REMAINDER)

    ns = ap.parse_args(argv)
    if ns.subcmd == "inspect":
        fn = _resolve_target(ns.target)
        sargs = ast.literal_eval(ns.args)
        snap = snapshot(fn, sargs if isinstance(sargs, (tuple, list)) else (sargs,))
        if ns.json:
            print(json.dumps(snap, indent=2))
        else:
            print(
                f"=== V16 Snapshot: {snap['qualname']} ({snap['filename']}:{snap['firstlineno']}) ==="
            )
            print(
                f"ok={snap['ok']} hints={snap['used_type_hints']} "
                f"arm64={snap['arm64']['code_bytes']}B x86_64={snap['x86_64']['code_bytes']}B"
            )
            for s in snap["flat_ssa"]:
                print("  SSA:", s)
            for a in snap["arm64"]["asm"][:24]:
                print(f"  ARM64 +{a['offset']:04x} [L{a['py_line']}] {a['asm']}")
        return 0 if snap["ok"] else 1

    cmd = list(ns.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("bisect requires a command after '--'")
    res = bisect_command(cmd, warmup=ns.warmup, timeout_sec=ns.timeout)
    print(json.dumps(res, indent=2))
    return 0 if res["status"] == "clean" else 2


if __name__ == "__main__":
    raise SystemExit(main())
