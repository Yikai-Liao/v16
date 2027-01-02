# SPDX-License-Identifier: MIT
"""Single local == CI verification runner for V16 (`uv` + `maturin` + Cargo, zero PYTHONPATH hacks)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from land_queue import _scratch_root as _shared_scratch_root

REPO_ROOT = Path(__file__).resolve().parents[1]
QUICK_PY_TESTS = (
    "tests/test_packaging.py",
    "tests/test_rust_slice0.py",
    "tests/test_rust_slice1.py",
    "tests/test_contract_honesty.py",
    "tests/test_protocol_parity.py",
    "tests/test_formal_soundness.py",
    "tests/test_lifecycle_uaf.py",
    "tests/test_315t_races.py",
    "tests/test_offline_exporters.py",
    "tests/test_cli.py",
    "tests/test_bench_worker.py",
)
WHEEL_PY_TESTS = (
    "tests/test_packaging.py",
    "tests/test_rust_slice1.py",
    "tests/test_anticheat.py",
    "tests/test_cli.py",
    "tests/test_bench_worker.py",
)


def _scratch_root() -> Path:
    return _shared_scratch_root(REPO_ROOT)


def _clean_env(extra: dict[str, str] | None = None, *, unset_pythonpath: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    if unset_pythonpath:
        env.pop("PYTHONPATH", None)
    if extra:
        env.update(extra)
    return env


def _run(cmd: list[str], *, cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _venv_python() -> str:
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.is_file():
        return str(venv_py)
    if sys.version_info >= (3, 15):
        return sys.executable
    out = subprocess.check_output(["uv", "python", "find", "3.15"], cwd=str(REPO_ROOT), text=True)
    return out.strip()


def _runtime_python(no_sync: bool) -> str:
    if no_sync and sys.version_info >= (3, 15):
        return sys.executable
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.is_file() else sys.executable


def _run_platform_agnostic_static() -> None:
    _run(["uv", "lock", "--check"])
    _run([sys.executable, "tools/repo_guard.py"])
    _run(["cargo", "fmt", "--all", "--", "--check"])


def _run_clippy(cargo_env: dict[str, str]) -> None:
    _run(["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"], env=cargo_env)


def lane_static(args: argparse.Namespace) -> None:
    py_build = os.environ.get("PYO3_PYTHON") or _venv_python()
    cargo_env = _clean_env({"PYO3_PYTHON": py_build})
    _run_platform_agnostic_static()
    _run_clippy(cargo_env)
    py = _runtime_python(args.no_sync)
    _run([py, "tools/gate_mutation_check.py"], env=_clean_env({"PYO3_PYTHON": py}))


def lane_quick(args: argparse.Namespace) -> None:
    py_build = os.environ.get("PYO3_PYTHON") or _venv_python()
    cargo_env = _clean_env({"PYO3_PYTHON": py_build})
    if not args.skip_static:
        _run_platform_agnostic_static()
    # Always lint platform-specific cfg branches (e.g. macOS/ARM64/3.15t), even with --skip-static.
    _run_clippy(cargo_env)
    _run(["cargo", "test", "--workspace"], env=cargo_env)
    if not args.no_sync:
        _run(["uv", "sync", "--locked", "--reinstall-package", "v16"])
    py = _runtime_python(args.no_sync)
    test_env = _clean_env({"PYTHONMALLOC": "debug"}, unset_pythonpath=True)
    for test_rel in QUICK_PY_TESTS:
        _run([py, test_rel], env=test_env)


def lane_pr(args: argparse.Namespace) -> None:
    lane_quick(args)
    py = _runtime_python(args.no_sync)
    if not args.skip_static:
        _run([py, "tools/gate_mutation_check.py"], env=_clean_env({"PYO3_PYTHON": py}))
    py_env = _clean_env(unset_pythonpath=True)
    _run([py, "tools/runtime_planted_bugs.py"], env=py_env)
    _run([py, "tests/test_deopt_stress.py"], env=py_env)
    _run([py, "tests/test_anticheat.py"], env=py_env)
    _run([py, "tests/test_diff_fuzzer.py"], env=py_env)
    _run([py, "tests/test_diff_fuzzer.py", "--profiles", "all", "--count", "500", "--workers", "4"], env=py_env)
    _run([py, "tests/test_stdlib_diff.py"], env=py_env)
    _run([py, "tests/test_z3_prim_ir.py"], env=py_env)
    if not args.skip_bench:
        # Timed wall-clock gates run under the baseline allocator even when callers set PYTHONMALLOC=debug.
        bench_env = dict(py_env)
        bench_env.pop("PYTHONMALLOC", None)
        _run([py, "bench/tools/adversarial_canary.py"], env=py_env)
        if sys.platform == "linux" and os.environ.get("GITHUB_ACTIONS") != "true":
            _run([py, "bench/tools/zero_tax_veto.py"], env=bench_env)
        else:
            # Shared multi-tenant CI VMs & macOS cannot satisfy 1.5% CI99 wall-clock bounds;
            # still enforce live Gate (a)/(b) zero-alloc & unhook invariants plus dry-run CLI.
            _run([py, "bench/tools/zero_tax_veto.py", "--sample", "uncompiled_leaf_exact", "--enabled"], env=py_env)
            _run([py, "bench/tools/zero_tax_veto.py", "--sample", "uncompiled_kw_defaults", "--enabled"], env=py_env)
            _run([py, "bench/tools/zero_tax_veto.py", "--dry-run"], env=py_env)
        _run([py, "bench/tools/honest_leaderboard.py", "--quick", "--check-ratchet", "bench/ratchet.json"], env=bench_env)


def lane_wheel(_args: argparse.Namespace) -> None:
    py_spec = _venv_python()
    scratch = _scratch_root()
    with tempfile.TemporaryDirectory(prefix="v16_wheel_", dir=str(scratch)) as tmp:
        tmp_path = Path(tmp)
        dist_dir = tmp_path / "dist"
        venv_dir = tmp_path / "venv"
        run_cwd = tmp_path / "run"
        run_cwd.mkdir()
        _run(["uv", "build", "--wheel", "--out-dir", str(dist_dir)])
        wheels = sorted(dist_dir.glob("v16-*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected 1 built v16 wheel in {dist_dir}, found {wheels}")
        _run(["uv", "venv", "--python", py_spec, str(venv_dir)])
        venv_py = venv_dir / "bin" / "python"
        _run(["uv", "pip", "install", "--python", str(venv_py), "--no-deps", str(wheels[0])])
        py_env = _clean_env({"TMPDIR": str(tmp_path)}, unset_pythonpath=True)
        for test_rel in WHEEL_PY_TESTS:
            _run([str(venv_py), str(REPO_ROOT / test_rel)], cwd=run_cwd, env=py_env)


def lane_cross(_args: argparse.Namespace) -> None:
    _run(["cargo", "check", "--target", "riscv64gc-unknown-linux-gnu", "-p", "v16-macros", "-p", "v16-ir", "-p", "v16-codegen"])


def lane_miri(_args: argparse.Namespace) -> None:
    miri_env = _clean_env({
        "MIRIFLAGS": "-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check",
        "PROPTEST_CASES": "16",
    })
    _run(["cargo", "+nightly", "miri", "test", "-p", "v16-macros"], env=miri_env)
    _run(["cargo", "+nightly", "miri", "test", "-p", "v16-ir"], env=miri_env)
    # Exclude x86 decode tests invoking `iced-x86` (Miri strict-provenance/Stacked Borrows);
    # cover non-exec AArch64 codegen/regalloc/decode-verify and codepool metadata under Miri.
    _run(["cargo", "+nightly", "miri", "test", "-p", "v16-codegen", "--test", "miri_codegen"], env=miri_env)
    _run([
        "cargo", "+nightly", "miri", "test", "-p", "v16-codegen", "--test", "codegen_verify", "--",
        "verify_graph_rejects_invalid_cfgs",
    ], env=miri_env)
    _run(["cargo", "+nightly", "miri", "test", "-p", "v16-codepool", "--lib", "--", "eh_frame_uses_dwarf_v1_and_terminator"], env=miri_env)
    _run(["cargo", "+nightly", "miri", "test", "-p", "v16-codepool", "--test", "miri_metadata"], env=miri_env)


def lane_fuzz(args: argparse.Namespace, extra: list[str]) -> None:
    py = _runtime_python(args.no_sync)
    _run([py, "tests/test_diff_fuzzer.py", *extra], env=_clean_env(unset_pythonpath=True))


def lane_stdlib(args: argparse.Namespace, extra: list[str]) -> None:
    py = _runtime_python(args.no_sync)
    _run([py, "tests/test_stdlib_diff.py", *extra], env=_clean_env(unset_pythonpath=True))


def lane_asan(args: argparse.Namespace) -> None:
    py = _venv_python()
    py_inc = subprocess.check_output([py, "-c", "import sysconfig; print(sysconfig.get_path('include'))"], text=True).strip()
    asan_lib = subprocess.check_output(["clang", "-print-file-name=libclang_rt.asan-x86_64.so"], text=True).strip()
    if not os.path.isfile(asan_lib):
        raise RuntimeError(f"ASan runtime library not found: {asan_lib!r}")
    san_flags = "-fsanitize=address,undefined -fno-omit-frame-pointer"
    scratch = _scratch_root()
    with tempfile.TemporaryDirectory(prefix="v16_asan_", dir=str(scratch)) as tmp:
        _run([
            "clang", "-std=c11", "-Wall", "-Wextra", "-Wmissing-prototypes",
            "-Wstrict-prototypes", "-Wshadow", "-Werror", "-fPIC", "-DPy_BUILD_CORE=1",
            *san_flags.split(), "-Icrates/v16-py/c_island", f"-I{py_inc}",
            "-c", "crates/v16-py/c_island/py315.c", "-o", os.path.join(tmp, "py315_san.o"),
        ])
        build_env = _clean_env({
            "CC": "clang",
            "PYO3_PYTHON": py,
            "RUSTUP_TOOLCHAIN": "nightly",
            "CARGO_BUILD_TARGET": "x86_64-unknown-linux-gnu",
            "CFLAGS": san_flags,
            "RUSTFLAGS": "-Z sanitizer=address",
        })
        if not args.no_sync:
            _run(["uv", "sync", "--locked", "--no-editable", "--reinstall-package", "v16", "--python", py], env=build_env)
        run_py = _runtime_python(args.no_sync)
        san_env = _clean_env({
            "LD_PRELOAD": asan_lib,
            "PYTHONMALLOC": "debug",
            "ASAN_OPTIONS": os.environ.get("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:verify_asan_link_order=0:detect_stack_use_after_return=1"),
            "UBSAN_OPTIONS": os.environ.get("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1"),
        }, unset_pythonpath=True)
        _run([run_py, "tests/test_lifecycle_uaf.py"], env=san_env)
        _run([run_py, "tests/test_contract_honesty.py"], env=san_env)
        _run([run_py, "tests/test_stdlib_diff.py"], env=san_env)
        _run([run_py, "tests/test_diff_fuzzer.py", "--profiles", "all", "--count", "1000", "--workers", "2"], env=san_env)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Single local == CI verification runner for V16")
    ap.add_argument("--lane", default="quick", choices=("static", "quick", "pr", "wheel", "cross", "fuzz", "stdlib", "miri", "asan"))
    ap.add_argument("--skip-bench", action="store_true", help="Skip benchmark scripts in the pr lane")
    ap.add_argument("--skip-static", action="store_true", help="Skip platform-agnostic static/fmt/mutation checks (keep platform Clippy)")
    ap.add_argument("--no-sync", action="store_true", help="Skip uv sync --reinstall-package v16")
    args, extra = ap.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    if args.lane == "static":
        lane_static(args)
    elif args.lane == "quick":
        lane_quick(args)
    elif args.lane == "pr":
        lane_pr(args)
    elif args.lane == "wheel":
        lane_wheel(args)
    elif args.lane == "cross":
        lane_cross(args)
    elif args.lane == "miri":
        lane_miri(args)
    elif args.lane == "fuzz":
        lane_fuzz(args, extra)
    elif args.lane == "stdlib":
        lane_stdlib(args, extra)
    elif args.lane == "asan":
        lane_asan(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
