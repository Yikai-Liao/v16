# SPDX-License-Identifier: MIT
"""Regression checks for benchmark worker column gating, catalog parity, and stdlib witness."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import time
import tomllib
import unittest
from pathlib import Path
from unittest import mock

import test_stdlib_diff

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_PY_DIR = REPO_ROOT / "bench" / "python"
WORKER_PATH = BENCH_PY_DIR / "worker.py"

sys.path.insert(0, str(BENCH_PY_DIR))
try:
    from suites import _registry
finally:
    sys.path.pop(0)


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _ipc_call(proc: subprocess.Popen[str], payload: dict[str, object]) -> dict[str, object]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        raise RuntimeError(f"worker exited early on {payload!r}: stderr={stderr!r}")
    return json.loads(line)


class TestBenchWorker(unittest.TestCase):
    def test_descriptor_gates_cpp_peer(self) -> None:
        cpp_case = next(c for c in _registry.CASES if c.cpp)
        no_cpp_case = next(c for c in _registry.CASES if not c.cpp)
        real_find_spec = importlib.util.find_spec

        def hide_peer(name: str, package: str | None = None) -> object:
            if name == "v16._bench_ref":
                return None
            return real_find_spec(name, package)

        def show_peer(name: str, package: str | None = None) -> object:
            if name == "v16._bench_ref":
                return object()
            return real_find_spec(name, package)

        with mock.patch("importlib.util.find_spec", side_effect=hide_peer):
            cols = cpp_case.descriptor().columns
        self.assertEqual(cols, [f"v16/{cpp_case.execution}", f"cpython/{cpp_case.execution}"])

        with mock.patch("importlib.util.find_spec", side_effect=show_peer):
            cols_with_peer = cpp_case.descriptor().columns
            cols_no_cpp = no_cpp_case.descriptor().columns
        self.assertEqual(
            cols_with_peer,
            [
                f"v16/{cpp_case.execution}",
                f"cpython/{cpp_case.execution}",
                f"cpp-o3/{cpp_case.execution}",
            ],
        )
        self.assertEqual(
            cols_no_cpp,
            [f"v16/{no_cpp_case.execution}", f"cpython/{no_cpp_case.execution}"],
        )

    def test_worker_list_omits_missing_peer(self) -> None:
        script = (
            "import importlib.util, runpy, sys\n"
            "real = importlib.util.find_spec\n"
            "def hide(name, package=None):\n"
            "    return None if name == 'v16._bench_ref' else real(name, package)\n"
            "importlib.util.find_spec = hide\n"
            f"sys.path.insert(0, {str(BENCH_PY_DIR)!r})\n"
            f"sys.argv = [{str(WORKER_PATH)!r}, '--worker', '--lane', 'py315']\n"
            f"runpy.run_path({str(WORKER_PATH)!r}, run_name='__main__')\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            listing = _ipc_call(proc, {"action": "list"})
            self.assertNotIn("error", listing, f"list error: {listing}")
            cases = listing["cases"]
            self.assertGreater(len(cases), 0)
            for entry in cases:
                cols = entry["columns"]
                impls = [col.split("/", 1)[0] for col in cols]
                self.assertIn("v16", impls, f"missing v16 for {entry['id']}: {cols}")
                self.assertIn("cpython", impls, f"missing cpython for {entry['id']}: {cols}")
                self.assertNotIn(
                    "cpp-o3",
                    impls,
                    f"advertised cpp-o3 without _bench_ref for {entry['id']}: {cols}",
                )
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=10)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    def test_catalog_columns_all_preparable(self) -> None:
        current_lane = "py315t" if sysconfig.get_config_var("Py_GIL_DISABLED") else "py315"
        for lane in ("py315", "py315t"):
            cat_path = REPO_ROOT / "bench" / lane / "catalog.toml"
            cat = tomllib.loads(cat_path.read_text(encoding="utf-8"))
            self.assertEqual(cat["build"]["abi_lane"], lane, f"wrong abi_lane in {cat_path}")
            self.assertEqual(cat["build"]["worker_args"], ["--worker", "--lane", lane])
            ops = {op["id"] for op in cat["operations"]}
            impls = {impl["id"] for impl in cat["implementations"]}
            lane_cases = _registry.cases_for_lane(lane)
            self.assertGreater(len(lane_cases), 0, f"no cases for lane {lane}")
            for case in lane_cases:
                self.assertIn(case.operation, ops, f"{case.id} missing operation in {cat_path}")
                for col in case.descriptor().columns:
                    impl = col.split("/", 1)[0]
                    self.assertIn(impl, impls, f"{case.id} col {col} missing in {cat_path}")

        proc = subprocess.Popen(
            [sys.executable, str(WORKER_PATH), "--worker", "--lane", current_lane],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            listing = _ipc_call(proc, {"action": "list"})
            self.assertNotIn("error", listing, f"list error on {current_lane}: {listing}")
            cases = listing["cases"]
            self.assertGreater(len(cases), 0, f"empty list on {current_lane}")
            for entry in cases:
                for col in entry["columns"]:
                    prep = _ipc_call(
                        proc,
                        {
                            "action": "prepare",
                            "case_id": entry["id"],
                            "column": col,
                            "seed": 1,
                        },
                    )
                    self.assertEqual(
                        prep.get("ready"),
                        True,
                        f"unpreparable column {col} for {entry['id']} on {current_lane}: {prep}",
                    )
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            rc = proc.wait(timeout=15)
            stderr = proc.stderr.read() if proc.stderr is not None else ""
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            self.assertEqual(rc, 0, f"worker exited {rc} on {current_lane}: {stderr}")

    def test_stdlib_witness_rejects_mixed(self) -> None:
        stock_payload = {
            "rc": 0,
            "data": {"scenarios": {"s": [["int", 1]]}, "leaks": [], "meta": {}},
            "stderr": "",
        }

        def make_jit(kernels: dict[str, dict[str, object]]) -> dict[str, object]:
            return {
                "rc": 0,
                "data": {
                    "scenarios": {"s": [["int", 1]]},
                    "leaks": [],
                    "meta": {"v16_enabled": True, "kernels": kernels, "stats": {}},
                },
                "stderr": "",
            }

        mixed_only = {
            "k_fb": {
                "compiled": True,
                "native_ok_returns": 5,
                "stock_fallbacks": 1,
                "deopt_exits": 0,
            },
            "k_deopt": {
                "compiled": True,
                "native_ok_returns": 5,
                "stock_fallbacks": 0,
                "deopt_exits": 1,
            },
        }
        with mock.patch.object(
            test_stdlib_diff, "_spawn_json", side_effect=[stock_payload, make_jit(mixed_only)]
        ):
            res_bad = test_stdlib_diff.run_mode1()
        self.assertIs(res_bad["ok"], False, f"mixed fallbacks accepted as witness: {res_bad}")
        self.assertEqual(res_bad["compiled_kernels"], [])

        one_clean = dict(mixed_only)
        one_clean["k_clean"] = {
            "compiled": True,
            "native_ok_returns": 3,
            "stock_fallbacks": 0,
            "deopt_exits": 0,
        }
        with mock.patch.object(
            test_stdlib_diff, "_spawn_json", side_effect=[stock_payload, make_jit(one_clean)]
        ):
            res_ok = test_stdlib_diff.run_mode1()
        self.assertIs(res_ok["ok"], True, f"one clean witness rejected: {res_ok}")
        self.assertEqual(res_ok["compiled_kernels"], ["k_clean"])

    def test_fuzz_seed_gate_validates(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "nightly-fuzz.yml"
        wf_text = wf_path.read_text(encoding="utf-8")
        lines = wf_text.splitlines()
        # Extract check-activity step id and seed step id/if/env/run from activity-gate.
        gate_ids: list[str] = []
        for idx, line in enumerate(lines):
            if "foundry/.github/actions/check-activity@" in line:
                for back in range(idx - 1, -1, -1):
                    if lines[back].startswith("      - id: "):
                        gate_ids.append(lines[back].split(": ", 1)[1].strip())
                        break
                    if lines[back].startswith("      - ") or (
                        lines[back] and not lines[back].startswith("        ")
                    ):
                        break
        self.assertEqual(
            len(gate_ids),
            1,
            f"expected one check-activity step with id in {wf_path}, got {gate_ids!r}",
        )
        gate_id = gate_ids[0]
        try:
            seed_idx = lines.index("      - id: seed")
        except ValueError as exc:
            self.fail(f"missing `id: seed` step in {wf_path}: {exc}")
        seed_id = lines[seed_idx].split(": ", 1)[1].strip()
        self.assertIn(
            f"active: ${{{{ steps.{gate_id}.outputs.active }}}}",
            wf_text,
            f"activity-gate.outputs.active must reference steps.{gate_id}.outputs.active",
        )
        self.assertIn(
            f"base_seed: ${{{{ steps.{seed_id}.outputs.base_seed }}}}",
            wf_text,
            f"activity-gate.outputs.base_seed must reference steps.{seed_id}.outputs.base_seed",
        )
        run_idx = None
        env_idx = None
        if_expr = None
        step_end = len(lines)
        for idx in range(seed_idx + 1, len(lines)):
            line = lines[idx]
            if line.startswith("      - ") or (line and not line.startswith("        ")):
                step_end = idx
                break
            if line.startswith("        if: "):
                if_expr = line.split(": ", 1)[1].strip()
            elif line == "        env:":
                env_idx = idx
            elif line == "        run: |":
                run_idx = idx
                break
        expected_if = f"steps.{gate_id}.outputs.active == 'true'"
        self.assertEqual(
            if_expr,
            expected_if,
            f"seed step `if:` mismatch: got {if_expr!r}, expected {expected_if!r}",
        )
        self.assertIsNotNone(env_idx, f"missing `env:` block in seed step of {wf_path}")
        self.assertIsNotNone(run_idx, f"missing `run: |` block in seed step of {wf_path}")
        assert env_idx is not None and run_idx is not None
        seed_env_keys: list[str] = []
        for line in lines[env_idx + 1 : step_end]:
            if not line.startswith("          "):
                break
            key, sep, val = line.strip().partition(":")
            if sep and val.strip() == "${{ github.event.inputs.seed }}":
                seed_env_keys.append(key.strip())
        self.assertEqual(
            len(seed_env_keys),
            1,
            f"seed step must bind exactly one env var to github.event.inputs.seed, got {seed_env_keys!r}",
        )
        seed_env_key = seed_env_keys[0]
        block: list[str] = []
        for line in lines[run_idx + 1 :]:
            if line == "" or line.startswith("          "):
                block.append(line)
            else:
                break
        seed_script = textwrap.dedent("\n".join(block)).strip("\n") + "\n"
        self.assertTrue(seed_script.strip(), f"empty seed step run block in {wf_path}")
        for fanout_job in ("nightly-fuzz", "nightly-forced-deopt-fuzz"):
            header = f"  {fanout_job}:"
            try:
                j_start = lines.index(header)
            except ValueError as exc:
                self.fail(f"missing job {fanout_job!r} in {wf_path}: {exc}")
            j_end = len(lines)
            for idx in range(j_start + 1, len(lines)):
                if lines[idx].startswith("  ") and not lines[idx].startswith("    "):
                    j_end = idx
                    break
            job_block = "\n".join(lines[j_start:j_end])
            self.assertIn(
                "\n    needs: [activity-gate]\n",
                job_block,
                f"{fanout_job} must declare needs: [activity-gate] in {wf_path}",
            )
            self.assertIn(
                "\n    if: needs.activity-gate.outputs.active == 'true'\n",
                job_block,
                f"{fanout_job} must gate on activity-gate.outputs.active == 'true' in {wf_path}",
            )
            self.assertIn(
                "BASE_SEED: ${{ needs.activity-gate.outputs.base_seed }}",
                job_block,
                f"{fanout_job} must consume needs.activity-gate.outputs.base_seed in {wf_path}",
            )

        base_env = {k: v for k, v in os.environ.items() if k != "INPUT_SEED"}
        with tempfile.TemporaryDirectory() as tmp:
            gh_out = Path(tmp) / "github_output"
            valid_cases = [
                ("", None),
                ("   ", None),
                ("0", "0"),
                ("007", "7"),
                ("42", "42"),
            ]
            for raw, expected in valid_cases:
                gh_out.write_text("", encoding="utf-8")
                day_before = str(int(time.strftime("%Y%m%d", time.gmtime())))
                proc = subprocess.run(
                    ["bash", "-c", seed_script],
                    env={**base_env, seed_env_key: raw, "GITHUB_OUTPUT": str(gh_out)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                day_after = str(int(time.strftime("%Y%m%d", time.gmtime())))
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"valid seed {raw!r} failed: rc={proc.returncode} stderr={proc.stderr!r}",
                )
                emitted = gh_out.read_text(encoding="utf-8").strip()
                allowed = (
                    {f"base_seed={day_before}", f"base_seed={day_after}"}
                    if expected is None
                    else {f"base_seed={expected}"}
                )
                self.assertIn(
                    emitted,
                    allowed,
                    f"seed {raw!r} emitted {emitted!r}, expected one of {sorted(allowed)}",
                )

            invalid_cases = ["-1", "+5", "1_000", "abc", "12.3", "٠١", "0\n1"]
            for raw in invalid_cases:
                gh_out.write_text("", encoding="utf-8")
                proc = subprocess.run(
                    ["bash", "-c", seed_script],
                    env={**base_env, seed_env_key: raw, "GITHUB_OUTPUT": str(gh_out)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(
                    proc.returncode,
                    0,
                    f"invalid seed {raw!r} was accepted: stdout={proc.stdout!r} out={gh_out.read_text(encoding='utf-8')!r}",
                )
                self.assertTrue(
                    proc.stderr.strip(),
                    f"invalid seed {raw!r} failed silently without stderr diagnostic",
                )
                self.assertEqual(
                    gh_out.read_text(encoding="utf-8"),
                    "",
                    f"invalid seed {raw!r} emitted GITHUB_OUTPUT before failing",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
