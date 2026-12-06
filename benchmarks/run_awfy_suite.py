#!/usr/bin/env python3
"""Official Are We Fast Yet (14-Benchmark Suite) Runner: CPython 3.15 vs Fulmen JIT vs Node V8."""

from __future__ import annotations
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AWFY_PY = ROOT / "benchmarks" / "_repos" / "are-we-fast-yet" / "benchmarks" / "Python"
AWFY_JS = ROOT / "benchmarks" / "_repos" / "are-we-fast-yet" / "benchmarks" / "JavaScript"
PYTHON = sys.executable
NODE = "/Users/lyk/.local/share/fnm/aliases/default/bin/node"

# Official verified AWFY inner_iterations matching both Python & JS checksums
BENCHMARKS = [
    ("DeltaBlue",  1000),
    ("Richards",   10),
    ("Json",       10),
    ("CD",         100),
    ("Havlak",     15),
    ("Bounce",     100),
    ("List",       100),
    ("Mandelbrot", 500),
    ("NBody",      250000),
    ("Permute",    100),
    ("Queens",     100),
    ("Sieve",      300),
    ("Storage",    100),
    ("Towers",     60),
]

PY_DRIVER = """
import json as _std_json, os, sys, time
del sys.modules["json"]
sys.path.insert(0, sys.argv[1])
if sys.argv[2] == "1":
    sys.path.insert(0, sys.argv[3])
    import fulmen
    fulmen.enable(warmup=2)
from run import _get_suite_from_name
cls = _get_suite_from_name(sys.argv[4])
inner = int(sys.argv[5])
iters = int(sys.argv[6])
b = cls()
# 2 warmup runs
for _ in range(2):
    assert b.inner_benchmark_loop(inner), f"{sys.argv[4]} checksum failed"
samples_us = []
for _ in range(iters):
    t0 = time.perf_counter_ns()
    ok = b.inner_benchmark_loop(inner)
    t1 = time.perf_counter_ns()
    assert ok
    samples_us.append((t1 - t0) / 1000.0)
if sys.argv[2] == "1":
    st = fulmen.stats()
    print("RESULT_JSON:" + _std_json.dumps({"samples_us": samples_us, "compiled": st["compiled_functions"], "native_calls": st["native_calls"], "bailouts": st["bailouts"]}))
else:
    print("RESULT_JSON:" + _std_json.dumps({"samples_us": samples_us}))
"""

def run_py(name: str, inner: int, use_jit: bool, iters: int = 5) -> dict:
    cmd = [PYTHON, "-c", PY_DRIVER, str(AWFY_PY), "1" if use_jit else "0", str(ROOT / "build" / "python"), name, str(inner), str(iters)]
    out = subprocess.check_output(cmd, text=True)
    for ln in out.splitlines():
        if ln.startswith("RESULT_JSON:"):
            return json.loads(ln[len("RESULT_JSON:"):])
    raise RuntimeError(f"Missing RESULT_JSON in {name}")

def run_node(name: str, inner: int, iters: int = 7) -> list[float]:
    if not os.path.exists(NODE):
        return []
    out = subprocess.check_output([NODE, "harness.js", name, str(iters), str(inner)], cwd=str(AWFY_JS), text=True)
    vals = [float(m.group(1)) for m in re.finditer(r"runtime:\s*(\d+)us", out)]
    return vals[2:] if len(vals) > 2 else vals

def main():
    rows = []
    ratios_jit = []
    ratios_v8 = []
    lines = [f"{'Benchmark':<12} {'Inner':>7} {'CPython(ms)':>12} {'Fulmen(ms)':>12} {'Speedup':>9} {'NodeV8(ms)':>11} {'Comp/Bail':>10}"]
    for name, inner in BENCHMARKS:
        py_res = run_py(name, inner, False)
        jit_res = run_py(name, inner, True)
        v8_us = run_node(name, inner)
        py_med = statistics.median(py_res["samples_us"]) / 1000.0
        jit_med = statistics.median(jit_res["samples_us"]) / 1000.0
        v8_med = (statistics.median(v8_us) / 1000.0) if v8_us else 0.0
        sp = py_med / jit_med
        ratios_jit.append(sp)
        if v8_med > 0:
            ratios_v8.append(jit_med / v8_med)
        cb = f"{jit_res['compiled']}/{jit_res['bailouts']}"
        lines.append(f"{name:<12} {inner:>7} {py_med:>12.3f} {jit_med:>12.3f} {sp:>8.2f}x {v8_med:>11.3f} {cb:>10}")
        rows.append({
            "name": name, "inner_iterations": inner,
            "cpython_median_ms": round(py_med, 4),
            "fulmen_median_ms": round(jit_med, 4),
            "speedup_vs_cpython": round(sp, 4),
            "node_v8_median_ms": round(v8_med, 4),
            "compiled_functions": jit_res["compiled"],
            "native_calls": jit_res["native_calls"],
            "bailouts": jit_res["bailouts"],
        })
    gm = math.exp(sum(math.log(x) for x in ratios_jit) / len(ratios_jit))
    lines.append(f"GEOMEAN (14/14 AWFY): {gm:.3f}x vs CPython 3.15.2")
    rep = "\n".join(lines)
    (ROOT / "benchmarks" / "awfy_results.json").write_text(json.dumps({"geomean_speedup": round(gm, 4), "benchmarks": rows}, indent=2))
    (ROOT / "build" / "awfy_report.txt").write_text(rep + "\n")
    print(f"AWFY_DONE geomean={gm:.3f}x")

if __name__ == "__main__":
    main()
