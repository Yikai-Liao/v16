"""Unfiltered full-suite pyperformance runner for Fulmen on Python 3.15+.

Discovers ALL `bm_*/run_benchmark.py` benchmarks shipped in `pyperformance`
without any cherry-picked allowlist. Every benchmark that executes on stock
CPython 3.15+ MUST execute and pass under Fulmen (`fulmen.enable(warmup=8)`).
"""

from __future__ import annotations
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import tomllib

import pyperf
import pyperformance


def discover_all_benchmarks(bm_root: str) -> list[tuple[str, str, list[str]]]:
    out: list[tuple[str, str, list[str]]] = []
    for script in sorted(glob.glob(os.path.join(bm_root, "bm_*", "run_benchmark.py"))):
        bdir = os.path.dirname(script)
        dname = os.path.basename(bdir)
        name = dname[3:] if dname.startswith("bm_") else dname
        extra: list[str] = []
        pp = os.path.join(bdir, "pyproject.toml")
        if os.path.exists(pp):
            with open(pp, "rb") as tf:
                extra = list(tomllib.load(tf).get("tool", {}).get("pyperformance", {}).get("extra_opts", []))
        out.append((name, script, extra))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="Fast single-value worker correctness check across all suites")
    ap.add_argument("--json-out", default="")
    ns = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    fulmen_py_dir = os.path.join(root, "build", "python")

    pkg_dir = os.path.dirname(os.path.abspath(pyperformance.__file__))
    bm_root = os.path.join(pkg_dir, "data-files", "benchmarks")
    all_bms = discover_all_benchmarks(bm_root)
    if ns.end > 0 or ns.start > 0:
        end_idx = ns.end if ns.end > 0 else len(all_bms)
        all_bms = all_bms[ns.start : end_idx]

    print(
        f"Discovered {len(all_bms)} unfiltered pyperformance {pyperformance.__version__} "
        f"benchmark suites on Python {sys.version.split()[0]} (pyperf {pyperf.__version__})"
    )

    with tempfile.TemporaryDirectory(prefix="fulmen_pyperf_") as tmpdir:
        hook_dir = os.path.join(tmpdir, "site_hook")
        os.makedirs(hook_dir, exist_ok=True)
        with open(os.path.join(hook_dir, "sitecustomize.py"), "w", encoding="utf-8") as f:
            f.write(
                "import os\n"
                "if os.environ.get('FULMEN_SUITE_ENABLE') == '1':\n"
                "    import fulmen\n"
                "    fulmen.enable_crash_diagnostics()\n"
                f"    fulmen.enable(warmup={ns.warmup})\n"
            )

        venv_bin = os.path.dirname(sys.executable)
        os.environ['PATH'] = f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"
        base_env = dict(os.environ)
        jit_env = dict(os.environ)
        existing_pp = os.environ.get("PYTHONPATH", "")
        jit_pp_parts = [hook_dir, fulmen_py_dir] + ([existing_pp] if existing_pp else [])
        jit_env["PYTHONPATH"] = os.pathsep.join(jit_pp_parts)
        jit_env["FULMEN_SUITE_ENABLE"] = "1"
        inherit_args = ["--inherit-environ", "PYTHONPATH,FULMEN_SUITE_ENABLE"]

        ratios: list[float] = []
        rows: list[dict] = []
        cpython_skipped: list[dict] = []
        jit_failures: list[dict] = []

        t_start = time.monotonic()
        mode_args = ["--worker", "--debug-single-value"] if ns.smoke else ["--fast"]
        for idx, (name, script, extra_opts) in enumerate(all_bms, 1):
            b_out = os.path.join(tmpdir, f"base_{name}.json")
            j_out = os.path.join(tmpdir, f"jit_{name}.json")

            try:
                b_cp = subprocess.run(
                    [sys.executable, script, *mode_args, *inherit_args, "-o", b_out, *extra_opts],
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=ns.timeout,
                )
            except subprocess.TimeoutExpired:
                cpython_skipped.append({"benchmark": name, "reason": "cpython_timeout"})
                print(f"[{idx:02d}/{len(all_bms)}] {name:<26} SKIP (stock CPython timeout)")
                continue

            if b_cp.returncode != 0 or not os.path.exists(b_out):
                tail = (b_cp.stderr or b_cp.stdout).strip().splitlines()
                msg = tail[-1] if tail else f"rc={b_cp.returncode}"
                cpython_skipped.append({"benchmark": name, "reason": msg[:160]})
                print(f"[{idx:02d}/{len(all_bms)}] {name:<26} SKIP (stock CPython 3.15 N/A: {msg[:72]})")
                continue

            try:
                j_cp = subprocess.run(
                    [sys.executable, script, *mode_args, *inherit_args, "-o", j_out, *extra_opts],
                    env=jit_env,
                    capture_output=True,
                    text=True,
                    timeout=ns.timeout,
                )
            except subprocess.TimeoutExpired:
                jit_failures.append({"benchmark": name, "rc": -9, "stderr": "fulmen_timeout"})
                print(f"[{idx:02d}/{len(all_bms)}] {name:<26} FAIL (Fulmen timeout!)")
                continue

            if j_cp.returncode != 0 or not os.path.exists(j_out):
                jit_failures.append({"benchmark": name, "rc": j_cp.returncode, "stderr": j_cp.stderr[-1200:]})
                print(f"[{idx:02d}/{len(all_bms)}] {name:<26} FAIL (Fulmen rc={j_cp.returncode})")
                continue

            b_suite = pyperf.BenchmarkSuite.load(b_out)
            j_suite = pyperf.BenchmarkSuite.load(j_out)
            for b_bm, j_bm in zip(b_suite.get_benchmarks(), j_suite.get_benchmarks()):
                sub_name = b_bm.get_name()
                b_mean = b_bm.mean()
                j_mean = j_bm.mean()
                sp = b_mean / j_mean
                ratios.append(sp)
                rows.append({"name": sub_name, "suite": name, "cpython_s": b_mean, "fulmen_s": j_mean, "speedup": sp})
                print(
                    f"[{idx:02d}/{len(all_bms)}] {sub_name:<26} "
                    f"CPython={b_mean*1e3:9.3f} ms | Fulmen={j_mean*1e3:9.3f} ms | {sp:7.2f}x"
                )

        elapsed = time.monotonic() - t_start
        geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else 0.0
        peak = max(ratios) if ratios else 0.0
        summary = {
            "python_version": sys.version.split()[0],
            "pyperformance_version": pyperformance.__version__,
            "discovered_suites": len(all_bms),
            "cpython_unavailable_suites": len(cpython_skipped),
            "jit_failures": jit_failures,
            "sub_benchmarks_measured": len(ratios),
            "unfiltered_geomean_speedup": geomean,
            "peak_speedup": peak,
            "elapsed_sec": elapsed,
            "results": rows,
            "cpython_skipped": cpython_skipped,
        }
        if ns.json_out:
            with open(ns.json_out, "w", encoding="utf-8") as fp:
                json.dump(summary, fp, indent=2)

        print(
            f"\nUnfiltered Geometric Mean across {len(ratios)} sub-benchmarks: {geomean:.3f}x "
            f"(Peak: {peak:.2f}x, JIT failures: {len(jit_failures)}, elapsed: {elapsed:.1f}s)"
        )
        return 1 if jit_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
