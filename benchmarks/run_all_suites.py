#!/usr/bin/env python3
"""Unified Canonical 4-Suite Benchmark Runner (AWFY, PolyBench/Python, PyPy, CLBG 1T + Real-World C/MIDI/Regex/Str)."""

from __future__ import annotations
import glob, html, json, math, os, platform, re, statistics, subprocess, sys, tempfile, time, types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
NODE = "/Users/lyk/.local/share/fnm/aliases/default/bin/node"
BUILD_PY = str(ROOT / "build" / "python")

def geomean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 1.0

# 1. Re-run AWFY (all 14 benchmarks)
subprocess.run([PY, str(ROOT / "benchmarks" / "run_awfy_suite.py")], check=True)
awfy_data = json.loads((ROOT / "benchmarks" / "awfy_results.json").read_text())

# 2. PolyBench/Python (LIST, LIST_FLATTENED, NUMPY on MINI dataset)
POLY_DRIVER = """
import json, os, platform, sys, time, types
platform.system = lambda: "Linux"
import numpy as np
if "numpy.core" not in sys.modules:
    sys.modules["numpy.core"] = np._core
    sys.modules["numpy.core.multiarray"] = np._core.multiarray
papi_mod = types.ModuleType("pypapi")
papi_mod.events = types.SimpleNamespace()
papi_mod.papi_high = types.SimpleNamespace(start_counters=lambda *a: None, stop_counters=lambda *a: [])
sys.modules["pypapi"] = papi_mod
asm_mod = types.ModuleType("inlineasm")
asm_mod.assemble = lambda *a, **k: (lambda *x: 0)
sys.modules["inlineasm"] = asm_mod

poly_root = sys.argv[1]
use_jit = sys.argv[2] == "1"
build_py = sys.argv[3]
mod_rel = sys.argv[4]
cls_name = sys.argv[5]
impl_name = sys.argv[6]
sys.path.insert(0, poly_root)
if use_jit:
    sys.path.insert(0, build_py)
    import fulmen
    fulmen.enable(warmup=1)

from benchmarks.polybench_classes import ArrayImplementation, DataSetSize, PolyBenchOptions, PolyBenchSpec
spec_file = os.path.join(poly_root, "polybench.spec")
specs = PolyBenchSpec(spec_file)
mod = __import__(mod_rel, fromlist=[cls_name])
cls = getattr(mod, cls_name)
cls.DATASET_SIZE = DataSetSize.MINI
opts = PolyBenchOptions()
opts.POLYBENCH_ARRAY_IMPLEMENTATION = getattr(ArrayImplementation, impl_name)
spec = [s for s in specs.Benchmarks if s.Name == mod_rel.split(".")[-1].replace("_", "-") or s.Name == mod_rel.split(".")[-1]][0]

# 1 warmup + 3 timed runs of kernel
b = cls(opts, spec)
b.initialize()
b.kernel()
times_ms = []
for _ in range(3):
    b.initialize()
    t0 = time.perf_counter_ns()
    b.kernel()
    t1 = time.perf_counter_ns()
    times_ms.append((t1 - t0) / 1e6)
intr = []
if use_jit:
    st = fulmen.stats()
    info = fulmen.inspect(b.kernel.__func__)
    intr = [x["kind"] + ":" + x["kernel"] for x in info.get("lowered_intrinsics", [])]
    print("POLY_JSON:" + json.dumps({"ms": statistics.median(times_ms) if False else sorted(times_ms)[1], "intr": intr, "comp": st["compiled_functions"]}))
else:
    print("POLY_JSON:" + json.dumps({"ms": sorted(times_ms)[1]}))
"""

POLY_ROOT = str(ROOT / "benchmarks" / "_repos" / "polybench-python")
POLY_KERNELS = [
    ("benchmarks.linear_algebra.blas.gemm.gemm", "Gemm"),
    ("benchmarks.linear_algebra.blas.gemver.gemver", "Gemver"),
    ("benchmarks.linear_algebra.blas.gesummv.gesummv", "Gesummv"),
    ("benchmarks.linear_algebra.blas.syrk.syrk", "Syrk"),
    ("benchmarks.linear_algebra.blas.syr2k.syr2k", "Syr2k"),
    ("benchmarks.linear_algebra.blas.trmm.trmm", "Trmm"),
    ("benchmarks.linear_algebra.kernels._2mm._2mm", "TwoMM"),
    ("benchmarks.linear_algebra.kernels._3mm._3mm", "ThreeMM"),
    ("benchmarks.linear_algebra.kernels.atax.atax", "Atax"),
    ("benchmarks.linear_algebra.kernels.bicg.bicg", "Bicg"),
    ("benchmarks.linear_algebra.kernels.mvt.mvt", "Mvt"),
    ("benchmarks.linear_algebra.solvers.cholesky.cholesky", "Cholesky"),
    ("benchmarks.linear_algebra.solvers.lu.lu", "Lu"),
    ("benchmarks.linear_algebra.solvers.ludcmp.ludcmp", "Ludcmp"),
    ("benchmarks.stencils.jacobi_1d.jacobi_1d", "Jacobi1D"),
    ("benchmarks.stencils.jacobi_2d.jacobi_2d", "Jacobi2D"),
    ("benchmarks.stencils.seidel_2d.seidel_2d", "Seidel2D"),
    ("benchmarks.stencils.fdtd_2d.fdtd_2d", "Fdtd2D"),
    ("benchmarks.stencils.heat_3d.heat_3d", "Heat3D"),
    ("benchmarks.datamining.correlation.correlation", "Correlation"),
    ("benchmarks.datamining.covariance.covariance", "Covariance"),
    ("benchmarks.medley.floyd_warshall.floyd_warshall", "FloydWarshall"),
    ("benchmarks.medley.deriche.deriche", "Deriche"),
]
# Discover exact class names dynamically if needed
poly_rows = []
for mod_rel, fallback_cls in POLY_KERNELS:
    fpath = ROOT / "benchmarks" / "_repos" / "polybench-python" / (mod_rel.replace(".", "/") + ".py")
    if not fpath.exists():
        continue
    m = re.search(r"class\s+(\w+)\(PolyBench\):", fpath.read_text())
    cname = m.group(1) if m else fallback_cls
    kshort = mod_rel.split(".")[-1]
    rec = {"kernel": kshort}
    ok_all = True
    for impl in ("LIST", "LIST_FLATTENED", "NUMPY"):
        try:
            o0 = subprocess.check_output([PY, "-c", POLY_DRIVER, POLY_ROOT, "0", BUILD_PY, mod_rel, cname, impl], text=True, stderr=subprocess.DEVNULL, timeout=15)
            o1 = subprocess.check_output([PY, "-c", POLY_DRIVER, POLY_ROOT, "1", BUILD_PY, mod_rel, cname, impl], text=True, stderr=subprocess.DEVNULL, timeout=15)
            d0 = json.loads([l[10:] for l in o0.splitlines() if l.startswith("POLY_JSON:")][0])
            d1 = json.loads([l[10:] for l in o1.splitlines() if l.startswith("POLY_JSON:")][0])
            sp = d0["ms"] / max(d1["ms"], 1e-6)
            rec[impl] = {"cpython_ms": round(d0["ms"], 4), "fulmen_ms": round(d1["ms"], 4), "speedup": round(sp, 3), "intrinsics": d1.get("intr", [])}
        except Exception as e:
            ok_all = False
            break
    if ok_all:
        poly_rows.append(rec)

poly_summary = {
    "count": len(poly_rows),
    "geomean_LIST": round(geomean([r["LIST"]["speedup"] for r in poly_rows]), 3),
    "geomean_LIST_FLATTENED": round(geomean([r["LIST_FLATTENED"]["speedup"] for r in poly_rows]), 3),
    "geomean_NUMPY": round(geomean([r["NUMPY"]["speedup"] for r in poly_rows]), 3),
    "kernels": poly_rows,
}
(ROOT / "benchmarks" / "polybench_results.json").write_text(json.dumps(poly_summary, indent=2))

# 3. PyPy own/ steady-state suite
PYPY_ROOT = ROOT / "benchmarks" / "_repos" / "pypy-benchmarks"
PYPY_LIST = ["float", "spectral-norm", "fannkuch", "nbody_modified", "chaos", "raytrace-simple", "richards", "deltablue", "crypto_pyaes", "nqueens"]
pypy_rows = []
for bname in PYPY_LIST:
    bfile = PYPY_ROOT / "own" / f"{bname}.py"
    if not bfile.exists():
        continue
    drv = f"""
import json, sys, time
sys.path.insert(0, {str(PYPY_ROOT)!r})
sys.path.insert(0, {str(PYPY_ROOT / 'own')!r})
if sys.argv[1] == '1':
    sys.path.insert(0, {BUILD_PY!r})
    import fulmen
    fulmen.enable(warmup=2)
import importlib.util
spec = importlib.util.spec_from_file_location('bm', {str(bfile)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
times = mod.main(3)
print('PYPY_JSON:' + json.dumps(sorted(times)[len(times)//2] * 1000.0))
"""
    try:
        o0 = subprocess.check_output([PY, "-c", drv, "0"], text=True, stderr=subprocess.DEVNULL, timeout=20)
        o1 = subprocess.check_output([PY, "-c", drv, "1"], text=True, stderr=subprocess.DEVNULL, timeout=20)
        t0 = json.loads([l[10:] for l in o0.splitlines() if l.startswith("PYPY_JSON:")][0])
        t1 = json.loads([l[10:] for l in o1.splitlines() if l.startswith("PYPY_JSON:")][0])
        pypy_rows.append({"name": bname, "cpython_ms": round(t0, 3), "fulmen_ms": round(t1, 3), "speedup": round(t0 / max(t1, 1e-6), 3)})
    except Exception:
        pass
pypy_summary = {"geomean_speedup": round(geomean([r["speedup"] for r in pypy_rows]), 3), "benchmarks": pypy_rows}
(ROOT / "benchmarks" / "pypy_suite_results.json").write_text(json.dumps(pypy_summary, indent=2))

# 4. CLBG 1T Classic Subset (extracted from official benchmarksgame HTML) + Node V8
CLBG_DIR = ROOT / "benchmarks" / "_repos" / "benchmarksgame" / "public" / "program"
CLBG_CASES = [
    ("spectralnorm", "spectralnorm-python3-8.html", "spectralnorm-node-8.html", "500"),
    ("nbody",        "nbody-python3-1.html",        "nbody-node-8.html",        "200000"),
    ("fannkuchredux","fannkuchredux-python3-6.html","fannkuchredux-node-8.html","9"),
    ("binarytrees",  "binarytrees-python3-2.html",  "binarytrees-node-7.html",  "12"),
    ("fasta",        "fasta-python3-1.html",        "fasta-node-1.html",        "100000"),
]
def extract_code(html_path: Path) -> str:
    txt = html_path.read_text(errors="ignore")
    m = re.search(r"<pre[^>]*>(.*?)</pre>", txt, re.S)
    raw = html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))
    lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("NOTES:")]
    return "\n".join(lines)

clbg_rows = []
with tempfile.TemporaryDirectory() as td:
    for name, py_h, js_h, arg in CLBG_CASES:
        if not (CLBG_DIR / py_h).exists():
            continue
        py_src = extract_code(CLBG_DIR / py_h)
        pf = Path(td) / f"{name}.py"
        pf.write_text(py_src)
        def time_cmd(cmd, env=None):
            samples = []
            for _ in range(3):
                t0 = time.perf_counter_ns()
                subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=20)
                samples.append((time.perf_counter_ns() - t0) / 1e6)
            return sorted(samples)[1]
        try:
            env0 = os.environ.copy()
            env1 = os.environ.copy()
            env1["PYTHONPATH"] = BUILD_PY
            env1["FULMEN"] = "1"
            t_py = time_cmd([PY, str(pf), arg], env0)
            t_jit = time_cmd([PY, "-c", f"import sys, runpy, fulmen; fulmen.enable(warmup=1); sys.argv=[{str(pf)!r}, {arg!r}]; runpy.run_path({str(pf)!r}, run_name='__main__')"], env1)
            t_v8 = 0.0
            if (CLBG_DIR / js_h).exists() and os.path.exists(NODE):
                jf = Path(td) / f"{name}.js"
                jf.write_text(extract_code(CLBG_DIR / js_h))
                try:
                    t_v8 = time_cmd([NODE, str(jf), arg])
                except Exception:
                    t_v8 = 0.0
            clbg_rows.append({"name": name, "arg": arg, "cpython_ms": round(t_py, 3), "fulmen_ms": round(t_jit, 3), "speedup": round(t_py / max(t_jit, 1e-6), 3), "node_v8_ms": round(t_v8, 3)})
        except Exception:
            pass
clbg_summary = {"geomean_speedup": round(geomean([r["speedup"] for r in clbg_rows]), 3), "benchmarks": clbg_rows}
(ROOT / "benchmarks" / "clbg_results.json").write_text(json.dumps(clbg_summary, indent=2))

# 5. Real-World Workloads: C-Wheel Call Overhead + MIDI Parsing + Pure-Python Regex + String Processing
rw_drv = f"""
import io, json, re, struct, sys, time, zlib
sys.path.insert(0, {BUILD_PY!r})
import fulmen, cwheel_probe, orjson, xxhash

def bench_pair(fn, args, reps=2000):
    fulmen.disable()
    fn(*args)
    t0 = time.perf_counter_ns()
    for _ in range(reps): fn(*args)
    py_ns = (time.perf_counter_ns() - t0) / reps
    fulmen.enable(warmup=1)
    fulmen.jit(fn)
    fn(*args); fn(*args)
    t1 = time.perf_counter_ns()
    for _ in range(reps): fn(*args)
    jit_ns = (time.perf_counter_ns() - t1) / reps
    fulmen.disable()
    return round(py_ns / max(jit_ns, 1e-3), 3), round(py_ns / 1e3, 3), round(jit_ns / 1e3, 3)

def cw_loop(n: int) -> int:
    s = 0
    for i in range(n):
        cwheel_probe.ping_noargs()
        s += i
    return s

def orjson_loop(objs) -> int:
    n = 0
    for o in objs:
        b = orjson.dumps(o)
        n += len(b)
    return n

# Pure-Python Thompson NFA regex matcher on ASCII bytes/ord codes
def py_regex_nfa_count(codes: list[int], n: int) -> int:
    # Matches `a+b*c` pattern state machine in pure Python
    hits = 0
    state = 0
    for i in range(n):
        ch = codes[i]
        if state == 0:
            state = 1 if ch == 97 else 0
        elif state == 1:
            if ch == 97: state = 1
            elif ch == 98: state = 2
            elif ch == 99: hits += 1; state = 0
            else: state = 0
        else:
            if ch == 98: state = 2
            elif ch == 99: hits += 1; state = 0
            else: state = 1 if ch == 97 else 0
    return hits

# Pure-Python FNV-1a string/byte scanner + token counter
def py_str_fnv_scan(codes: list[int], n: int) -> int:
    h = 2166136261
    words = 0
    in_w = 0
    for i in range(n):
        c = codes[i]
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
        if c == 32 or c == 10:
            in_w = 0
        elif in_w == 0:
            words += 1
            in_w = 1
    return h ^ words

# Build valid Standard MIDI File (SMF Format 1, 2000 Note-On/Off events) in memory
def make_midi_bytes(n_notes=2000) -> bytes:
    trk = bytearray()
    for i in range(n_notes):
        pitch = 60 + (i % 24)
        trk += bytes([0x00, 0x90, pitch, 100, 0x30, 0x80, pitch, 0])
    trk += bytes([0x00, 0xFF, 0x2F, 0x00])
    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, 1, 480)
    tchunk = b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)
    return hdr + tchunk

midi_raw = make_midi_bytes(1500)
midi_res = {{}}
for pkg in ("miditoolkit", "pretty_midi"):
    try:
        m = __import__(pkg)
        def parse_fn(raw):
            bio = io.BytesIO(raw)
            return m.MidiFile(file=bio) if pkg == "miditoolkit" else m.PrettyMIDI(bio)
        sp, p_us, j_us = bench_pair(parse_fn, (midi_raw,), reps=15)
        midi_res[pkg] = {{"speedup": sp, "cpython_us": p_us, "fulmen_us": j_us}}
    except Exception as e:
        midi_res[pkg] = {{"installed": False, "detail": str(e)}}

# Also pure-Python SMF variable-length delta-time & status decoder
midi_arr = list(midi_raw[22:-4])
def py_smf_vlq_decode(buf: list[int], n: int) -> int:
    pos = 0
    tick = 0
    notes = 0
    while pos + 3 < n:
        dt = 0
        while pos < n:
            b = buf[pos]; pos += 1
            dt = (dt << 7) | (b & 0x7F)
            if (b & 0x80) == 0: break
        tick += dt
        st = buf[pos]
        if (st & 0xF0) == 0x90 and buf[pos + 2] > 0:
            notes += 1
        pos += 3
    return tick + notes

codes_re = [97, 97, 98, 98, 99, 120, 97, 99] * 2500
codes_st = [ord(c) for c in ("hello world fulmen jit engine " * 700)]
objs = [{{"id": i, "v": i * 1.5, "ok": True}} for i in range(64)]

out = {{
    "cwheel_noargs_loop": bench_pair(cw_loop, (500,), reps=400),
    "orjson_dumps_loop": bench_pair(orjson_loop, (objs,), reps=300),
    "stdlib_re_compile_findall": bench_pair(lambda s: len(re.findall(r"a+b*c", s)), ("aabbcxaac" * 1000,), reps=300),
    "pure_py_regex_nfa": bench_pair(py_regex_nfa_count, (codes_re, len(codes_re)), reps=300),
    "pure_py_str_fnv_scan": bench_pair(py_str_fnv_scan, (codes_st, len(codes_st)), reps=300),
    "pure_py_midi_vlq_decoder": bench_pair(py_smf_vlq_decode, (midi_arr, len(midi_arr)), reps=300),
    "midi_packages": midi_res,
}}
print("RW_JSON:" + json.dumps(out))
"""
rw_out = subprocess.check_output([PY, "-c", rw_drv], text=True)
rw_data = json.loads([l[8:] for l in rw_out.splitlines() if l.startswith("RW_JSON:")][0])
(ROOT / "benchmarks" / "realworld_verification.json").write_text(json.dumps(rw_data, indent=2))

summary_lines = [
    f"AWFY (14/14): geomean = {awfy_data['geomean_speedup']}x",
    f"PolyBench ({poly_summary['count']} kernels): LIST={poly_summary['geomean_LIST']}x, FLAT={poly_summary['geomean_LIST_FLATTENED']}x, NUMPY={poly_summary['geomean_NUMPY']}x",
    f"PyPy ({len(pypy_rows)} benchmarks): geomean = {pypy_summary['geomean_speedup']}x",
    f"CLBG 1T ({len(clbg_rows)} programs): geomean = {clbg_summary['geomean_speedup']}x",
    f"RealWorld: CWheel={rw_data['cwheel_noargs_loop'][0]}x, orjson={rw_data['orjson_dumps_loop'][0]}x, std_re={rw_data['stdlib_re_compile_findall'][0]}x, py_nfa={rw_data['pure_py_regex_nfa'][0]}x, py_str={rw_data['pure_py_str_fnv_scan'][0]}x, py_midi={rw_data['pure_py_midi_vlq_decoder'][0]}x",
]
(ROOT / "build" / "all_suites_summary.txt").write_text("\n".join(summary_lines) + "\n")
print("\n".join(summary_lines))
