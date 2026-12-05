import glob
import math
import os
import subprocess
import sys
import tempfile

import pyperf
import pyperformance


BENCHMARKS = [
    "spectral_norm",
    "nbody",
    "float",
    "fannkuch",
    "scimark",
    "nqueens",
    "chaos",
    "raytrace",
    "richards",
    "deltablue",
    "pidigits",
    "json_dumps",
]


def locate_bench_script(bm_root: str, name: str) -> str:
    cand = os.path.join(bm_root, f"bm_{name}", "run_benchmark.py")
    if os.path.exists(cand):
        return cand
    matches = glob.glob(os.path.join(bm_root, f"*{name}*", "run_benchmark.py"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Benchmark script not found for {name} under {bm_root}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    fluxjit_so_dir = os.path.join(root, "build", "python")

    pkg_dir = os.path.dirname(os.path.abspath(pyperformance.__file__))
    bm_root = os.path.join(pkg_dir, "data-files", "benchmarks")

    with tempfile.TemporaryDirectory(prefix="fluxjit_pyperf_") as tmpdir:
        hook_dir = os.path.join(tmpdir, "site_hook")
        os.makedirs(hook_dir, exist_ok=True)
        with open(os.path.join(hook_dir, "sitecustomize.py"), "w", encoding="utf-8") as f:
            f.write(
                "import os\n"
                "if os.environ.get('FLUXJIT_ENABLE') == '1':\n"
                "    import fluxjit\n"
                "    fluxjit.enable(warmup=8)\n"
            )

        base_env = dict(os.environ)
        jit_env = dict(os.environ)
        existing_pp = os.environ.get("PYTHONPATH", "")
        jit_pp_parts = [hook_dir, fluxjit_so_dir] + ([existing_pp] if existing_pp else [])
        jit_env["PYTHONPATH"] = os.pathsep.join(jit_pp_parts)
        jit_env["FLUXJIT_ENABLE"] = "1"
        base_cmd_extra = ["--inherit-environ", "PYTHONPATH,FLUXJIT_ENABLE"]

        base_suite_path = os.path.join(tmpdir, "cpython314.json")
        jit_suite_path = os.path.join(tmpdir, "fluxjit314.json")

        ratios = []
        print(
            f"Running {len(BENCHMARKS)} official pyperformance {pyperformance.__version__} suites "
            f"(16 sub-benchmarks, pyperf {pyperf.__version__})..."
        )
        for name in BENCHMARKS:
            script = locate_bench_script(bm_root, name)
            b_out = os.path.join(tmpdir, f"base_{name}.json")
            j_out = os.path.join(tmpdir, f"jit_{name}.json")

            subprocess.run(
                [sys.executable, script, "--fast", *base_cmd_extra, "-o", b_out],
                env=base_env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [sys.executable, script, "--fast", *base_cmd_extra, "-o", j_out],
                env=jit_env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            b_suite = pyperf.BenchmarkSuite.load(b_out)
            j_suite = pyperf.BenchmarkSuite.load(j_out)

            if os.path.exists(base_suite_path):
                comb = pyperf.BenchmarkSuite.load(base_suite_path)
                for bm in b_suite:
                    comb.add_benchmark(bm)
                comb.dump(base_suite_path, replace=True)
            else:
                b_suite.dump(base_suite_path)

            if os.path.exists(jit_suite_path):
                comb = pyperf.BenchmarkSuite.load(jit_suite_path)
                for bm in j_suite:
                    comb.add_benchmark(bm)
                comb.dump(jit_suite_path, replace=True)
            else:
                j_suite.dump(jit_suite_path)

            for b_bm, j_bm in zip(b_suite.get_benchmarks(), j_suite.get_benchmarks()):
                sub_name = b_bm.get_name()
                b_mean = b_bm.mean()
                j_mean = j_bm.mean()
                sp = b_mean / j_mean
                ratios.append(sp)
                print(
                    f"  [{sub_name:<24}] CPython={b_mean*1e3:9.3f} ms | "
                    f"fluxjit={j_mean*1e3:9.3f} ms | {sp:7.2f}x"
                )

        geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        peak = max(ratios)
        print("\n=== Official pyperf compare_to Table ===")
        cmp_res = subprocess.run(
            [sys.executable, "-m", "pyperf", "compare_to", base_suite_path, jit_suite_path, "--table"],
            capture_output=True,
            text=True,
            check=False,
        )
        print(cmp_res.stdout)
        print(
            f"Overall Geometric Mean across {len(ratios)} official pyperformance sub-benchmarks: "
            f"{geomean:.3f}x (Peak: {peak:.2f}x)"
        )


if __name__ == "__main__":
    main()
