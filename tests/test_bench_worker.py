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

        def make_jit(
            kernels: dict[str, dict[str, object]],
            stats: dict[str, object] | None = None,
        ) -> dict[str, object]:
            return {
                "rc": 0,
                "data": {
                    "scenarios": {"s": [["int", 1]]},
                    "leaks": [],
                    "meta": {
                        "v16_enabled": True,
                        "kernels": kernels,
                        "stats": {"native_calls": 3} if stats is None else stats,
                    },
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
        with mock.patch.object(
            test_stdlib_diff,
            "_spawn_json",
            side_effect=[stock_payload, make_jit(one_clean, stats={"native_calls": 0})],
        ):
            res_zero = test_stdlib_diff.run_mode1()
        self.assertIs(res_zero["ok"], False, f"zero native_calls accepted: {res_zero}")
        self.assertTrue(any("native_calls floor violated" in f for f in res_zero["failures"]), res_zero)

    def test_schema_extension_reports_honest_pct(self) -> None:
        """Schema extensions import cleanly, report unmapped names, and reject stale maps."""
        op_rs = (REPO_ROOT / "crates/v16-ir/src/op.rs").read_text(encoding="utf-8")
        rep_rs = (REPO_ROOT / "crates/v16-ir/src/rep.rs").read_text(encoding="utf-8")
        idx_op = op_rs.index("define_ops!")
        end_op = op_rs.index("\n}", idx_op)
        extra_op = op_rs[:end_op] + "\n    ExtraOp { x: u32 }, category: Pure," + op_rs[end_op:]
        idx_rep = rep_rs.index("pub enum ValType")
        end_rep = rep_rs.index("}", idx_rep)
        extra_rep = rep_rs[:end_rep] + "    Obj,\n" + rep_rs[end_rep:]
        stale_op = op_rs.replace("    Cast {", "    RemovedCast {", 1)
        stale_rep = rep_rs.replace("    Bool,", "    RemovedBool,", 1)

        def run_schema_probe(new_op: str, new_rep: str) -> subprocess.CompletedProcess[str]:
            script = textwrap.dedent(f"""\
                import json, pathlib, sys
                orig_read = pathlib.Path.read_text
                op_path = pathlib.Path({str(REPO_ROOT / 'crates/v16-ir/src/op.rs')!r}).resolve()
                rep_path = pathlib.Path({str(REPO_ROOT / 'crates/v16-ir/src/rep.rs')!r}).resolve()
                overrides = {{op_path: {new_op!r}, rep_path: {new_rep!r}}}
                def patched_read(self, *args, **kwargs):
                    res = self.resolve()
                    if res in overrides:
                        return overrides[res]
                    return orig_read(self, *args, **kwargs)
                pathlib.Path.read_text = patched_read
                sys.path.insert(0, {str(BENCH_PY_DIR)!r})
                sys.path.insert(0, {str(REPO_ROOT / 'bench/tools')!r})
                import audit_conformance
                print(json.dumps(audit_conformance.coverage()))
            """)
            return subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(REPO_ROOT),
                env=_clean_env(),
                capture_output=True,
                text=True,
                check=False,
            )

        from test_anticheat import _load_source_prim_schema

        base_src_ops, base_src_reps = _load_source_prim_schema(REPO_ROOT)
        mapped_ops = {op for op, _ in _registry.PRIM_OBLIGATION_MAP}
        mapped_reps = {rep for _, rep in _registry.PRIM_OBLIGATION_MAP}
        base_unmapped_ops = [o for o in base_src_ops if o not in mapped_ops]
        base_unmapped_reps = [r for r in base_src_reps if r not in mapped_reps]
        mapped_total = len(base_src_ops) - len(base_unmapped_ops) + len(base_src_reps) - len(base_unmapped_reps)
        ext_pct = round(mapped_total / (len(base_src_ops) + len(base_src_reps) + 1) * 100.0, 1)

        proc_op = run_schema_probe(extra_op, rep_rs)
        self.assertEqual(proc_op.returncode, 0, proc_op.stderr)
        cov_op = json.loads(proc_op.stdout)
        self.assertEqual((cov_op["prim_ops"], cov_op["val_reps"]), (len(base_src_ops) + 1, len(base_src_reps)))
        self.assertEqual(cov_op["unmapped_ops"], sorted(base_unmapped_ops + ["ExtraOp"]))
        self.assertEqual(cov_op["unmapped_reps"], sorted(base_unmapped_reps))
        self.assertEqual(cov_op["coverage_percent"], ext_pct)

        proc_rep = run_schema_probe(op_rs, extra_rep)
        self.assertEqual(proc_rep.returncode, 0, proc_rep.stderr)
        cov_rep = json.loads(proc_rep.stdout)
        self.assertEqual((cov_rep["prim_ops"], cov_rep["val_reps"]), (len(base_src_ops), len(base_src_reps) + 1))
        self.assertEqual(cov_rep["unmapped_ops"], sorted(base_unmapped_ops))
        self.assertEqual(cov_rep["unmapped_reps"], sorted(base_unmapped_reps + ["obj"]))
        self.assertEqual(cov_rep["coverage_percent"], ext_pct)

        proc_stale_op = run_schema_probe(stale_op, rep_rs)
        self.assertNotEqual(proc_stale_op.returncode, 0)
        self.assertIn("Unknown PrimOp(s)", proc_stale_op.stderr)
        self.assertIn("Cast", proc_stale_op.stderr)

        proc_stale_rep = run_schema_probe(op_rs, stale_rep)
        self.assertNotEqual(proc_stale_rep.returncode, 0)
        self.assertIn("Unknown ValType(s)", proc_stale_rep.stderr)
        self.assertIn("bool", proc_stale_rep.stderr)

    def test_obligation_and_box_diagnostics(self) -> None:
        """Broken obligation maps and loop Box rows name exact keys, IDs, and rows."""
        sys.path.insert(0, str(REPO_ROOT / "bench/tools"))
        try:
            import audit_conformance
        finally:
            sys.path.pop(0)

        empty_map = dict(_registry.PRIM_OBLIGATION_MAP)
        empty_map[("Param", "i64")] = ()
        with mock.patch.object(audit_conformance, "PRIM_OBLIGATION_MAP", empty_map):
            with self.assertRaisesRegex(AssertionError, r"\('Param', 'i64'\).*empty"):
                audit_conformance.coverage()

        typo_map = dict(_registry.PRIM_OBLIGATION_MAP)
        typo_map[("Cast", "f64")] = ("scalar_algebra/typo_case",)
        with mock.patch.object(audit_conformance, "PRIM_OBLIGATION_MAP", typo_map):
            with self.assertRaisesRegex(AssertionError, r"\('Cast', 'f64'\).*scalar_algebra/typo_case"):
                audit_conformance.coverage()

        reg_src = (REPO_ROOT / "bench/python/suites/_registry.py").read_text(encoding="utf-8")
        reg_typo = reg_src.replace(
            "('Cast', 'f64'): ('scalar_algebra/libm_frame_pure/pr_core@serial',),",
            "('Cast', 'f64'): ('scalar_algebra/typo_case',),",
            1,
        )
        reg_empty = reg_src.replace(
            "('Param', 'i64'): ('scalar_algebra/int64_multiword_mix/pr_core@serial',),",
            "('Param', 'i64'): (),",
            1,
        )
        for patched, needle in ((reg_typo, "scalar_algebra/typo_case"), (reg_empty, "empty")):
            script = (
                f"import sys; sys.path.insert(0, {str(BENCH_PY_DIR)!r})\n"
                "ns = {'__file__': " + repr(str(REPO_ROOT / "bench/python/suites/_registry.py")) + ", '__name__': 'suites._registry'}\n"
                f"exec({patched!r}, ns)\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(REPO_ROOT),
                env=_clean_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(needle, proc.stderr)

        row = {"id": 7, "op": "Box", "args": [1]}
        with self.assertRaisesRegex(AssertionError, r"test_loop.*'Box'.*'id': 7"):
            audit_conformance.assert_no_loop_box_unbox([row], "test_loop")

    def test_safepoint_rejects_entry_observer(self) -> None:
        """Entry-time monitoring observer must fail both while and for safepoint checks."""
        import v16
        from v16 import debug

        sys.path.insert(0, str(REPO_ROOT / "bench/tools"))
        try:
            import audit_conformance
        finally:
            sys.path.pop(0)

        v16.enable(warmup=2)
        try:
            # Define targets after importing/enabling v16 so FUNC_EV_CREATE attaches the hook.
            def spin_while(n: int) -> int:
                i = 0
                acc = 1
                while i < n:
                    acc = (acc + i) ^ 3
                    i += 1
                return acc

            def spin_for(n: int) -> int:
                acc = 1
                for i in range(n):
                    acc = (acc + i) ^ 3
                return acc

            for fn, label in ((spin_while, "spin_while"), (spin_for, "spin_for")):
                # Compile natively first, then reserve a tool ID before worker entry
                # so py315.c diverts the worker call into stock Python.
                for _ in range(4):
                    fn(32)
                sys.monitoring.use_tool_id(sys.monitoring.OPTIMIZER_ID, "entry-observer-probe")
                try:
                    with self.assertRaisesRegex(AssertionError, "cutpoint_hits delta=0"):
                        audit_conformance._check_async_monitoring_interrupt(v16, debug, fn, label)
                finally:
                    sys.monitoring.free_tool_id(sys.monitoring.OPTIMIZER_ID)
            audit_conformance.verify_live_safepoint_poll(v16, debug)
        finally:
            v16.disable()

    def test_safepoint_rejects_bad_accounting(self) -> None:
        """Forced safepoint must reject missing fallback, extra native credit, and failed recovery."""
        import v16
        from v16 import debug

        sys.path.insert(0, str(REPO_ROOT / "bench/tools"))
        try:
            import audit_conformance
        finally:
            sys.path.pop(0)

        v16.enable(warmup=2)
        try:
            def spin_while(n: int) -> int:
                i = 0
                acc = 1
                while i < n:
                    acc = (acc + i) ^ 3
                    i += 1
                return acc

            def spin_for(n: int) -> int:
                acc = 1
                for i in range(n):
                    acc = (acc + i) ^ 3
                return acc

            def snap(nat: int, fb: int, deopt: int, cuts: int) -> dict[str, object]:
                return {
                    "compiled": True,
                    "native_ok_returns": nat,
                    "stock_fallbacks": fb,
                    "deopt_exits": deopt,
                    "compile_metrics": {"cutpoint_hits": cuts},
                }

            for fn, label in ((spin_while, "spin_while"), (spin_for, "spin_for")):
                for _ in range(4):
                    fn(32)
                cases = (
                    (
                        "missing_fallback",
                        [snap(3, 0, 0, 0), snap(3, 0, 0, 0), snap(3, 0, 0, 1)],
                        "stock_fallbacks delta=0",
                    ),
                    (
                        "extra_native_credit",
                        [snap(3, 0, 0, 0), snap(3, 0, 0, 0), snap(4, 1, 0, 1)],
                        "native_ok_returns delta=1",
                    ),
                    (
                        "failed_recovery",
                        [
                            snap(3, 0, 0, 0),
                            snap(3, 0, 0, 0),
                            snap(3, 1, 0, 1),
                            snap(3, 1, 0, 1),
                            snap(3, 2, 0, 1),
                        ],
                        "failed to recover clean native execution",
                    ),
                )
                def run_with_retry_inspect(
                    before_snap: dict[str, object],
                    tail_snaps: list[dict[str, object]],
                    *,
                    target_fn: object | None = None,
                    out_snaps: list[tuple[int, dict[str, object]]] | None = None,
                ) -> None:
                    # Keep returning `before_snap` across early-exit retries (before LINE activation
                    # with zero hits), then yield `tail_snaps` only after the final attempt exits.
                    active_fn = fn if target_fn is None else target_fn
                    real_reg = sys.monitoring.register_callback
                    real_set = sys.monitoring.set_events
                    real_thread = audit_conformance.threading.Thread
                    state = {"in_tail": False, "attempt_hit": False, "alive_at_en": False, "attempts": 0, "tail_i": 0}
                    last_thread: list[object] = [None]

                    class _SpyThread(real_thread):  # type: ignore[misc,valid-type]
                        def __init__(self, *a: object, **kw: object) -> None:
                            super().__init__(*a, **kw)
                            last_thread[0] = self
                            state["attempt_hit"] = False
                            state["alive_at_en"] = False

                    def spy_reg(tid: int, ev: int, cb: object) -> None:
                        if cb is None:
                            real_reg(tid, ev, None)
                            return

                        def wrapped(code: object, line: int) -> object:
                            if (
                                code is active_fn.__code__  # type: ignore[attr-defined]
                                and audit_conformance.threading.current_thread() is last_thread[0]
                            ):
                                state["attempt_hit"] = True
                            return cb(code, line)  # type: ignore[operator]

                        real_reg(tid, ev, wrapped)

                    def spy_set(tid: int, ev: int) -> None:
                        if ev != 0:
                            state["attempts"] += 1
                            t = last_thread[0]
                            state["alive_at_en"] = bool(t is not None and t.is_alive())  # type: ignore[attr-defined]
                        elif state["attempt_hit"] or state["alive_at_en"] or state["attempts"] >= 4:
                            state["in_tail"] = True
                        real_set(tid, ev)

                    def fake_inspect(_obj: object) -> dict[str, object]:
                        if not state["in_tail"]:
                            res = before_snap
                        else:
                            i = state["tail_i"]
                            state["tail_i"] += 1
                            res = tail_snaps[i]
                        if out_snaps is not None:
                            out_snaps.append((state["attempts"], res))
                        return res

                    with (
                        mock.patch.object(v16, "inspect", side_effect=fake_inspect),
                        mock.patch.object(audit_conformance.threading, "Thread", _SpyThread),
                        mock.patch.object(sys.monitoring, "register_callback", side_effect=spy_reg),
                        mock.patch.object(sys.monitoring, "set_events", side_effect=spy_set),
                    ):
                        audit_conformance._check_async_monitoring_interrupt(
                            v16, debug, active_fn, label
                        )

                def run_ctrl_retry(
                    baseline: dict[str, object],
                    tail_snaps: list[dict[str, object]],
                    seen_snaps: list[tuple[int, dict[str, object]]],
                ) -> None:
                    saved_cb: list[object] = [None]
                    in_worker = [False]
                    attempt_idx = [0]
                    worker_holder: list[object] = [None]
                    ctrl_thread = audit_conformance.threading.current_thread()
                    real_set_ev = sys.monitoring.set_events

                    class _Driver:
                        __code__ = fn.__code__

                        def __call__(self, n_arg: int) -> int:
                            if attempt_idx[0] == 2 and n_arg != 32:
                                cb = saved_cb[0]
                                if cb is None:
                                    raise AssertionError(
                                        f"{label} attempt={attempt_idx[0]} n_arg={n_arg}: "
                                        f"expected registered LINE callback, got {cb!r}"
                                    )
                                for _ in range(64):
                                    cb(fn.__code__, 1)  # type: ignore[operator]
                            return 0

                    class _FakeCtrlThread:
                        def __init__(self, target: object, daemon: bool = True) -> None:
                            self._target = target
                            attempt_idx[0] += 1
                            self._idx = attempt_idx[0]
                            worker_holder[0] = self

                        def _run_worker(self) -> None:
                            in_worker[0] = True
                            try:
                                self._target()  # type: ignore[operator]
                            finally:
                                in_worker[0] = False

                        def start(self) -> None:
                            if self._idx == 1:
                                self._run_worker()

                        def join(self, timeout: float | None = None) -> None:
                            if self._idx == 2:
                                self._run_worker()

                        def is_alive(self) -> bool:
                            return False

                    class _FakeStarted:
                        def set(self) -> None:
                            pass

                        def wait(self, timeout: float | None = None) -> bool:
                            return True

                    def outer_reg(_tid: int, _ev: int, cb: object) -> None:
                        saved_cb[0] = cb

                    def outer_set(tid: int, ev: int) -> None:
                        if ev == 0:
                            real_set_ev(tid, 0)
                        elif attempt_idx[0] == 1 and saved_cb[0] is not None:
                            # Controller-thread LINE event during early exit must not flip in_tail.
                            saved_cb[0](fn.__code__, 1)  # type: ignore[operator]

                    def fake_cur_thread() -> object:
                        return worker_holder[0] if in_worker[0] else ctrl_thread

                    def fake_ident() -> int:
                        return 1111 if in_worker[0] else 2222

                    with (
                        mock.patch.object(audit_conformance, "verify_dual_isa_zero_nop", return_value=None),
                        mock.patch.object(audit_conformance, "verify_hot_loop_zero_c_calls", return_value=None),
                        mock.patch.object(audit_conformance.threading, "Thread", _FakeCtrlThread),
                        mock.patch.object(audit_conformance.threading, "Event", _FakeStarted),
                        mock.patch.object(audit_conformance.threading, "current_thread", side_effect=fake_cur_thread),
                        mock.patch.object(audit_conformance.threading, "get_ident", side_effect=fake_ident),
                        mock.patch.object(audit_conformance.time, "sleep", return_value=None),
                        mock.patch.object(sys.monitoring, "register_callback", side_effect=outer_reg),
                        mock.patch.object(sys.monitoring, "set_events", side_effect=outer_set),
                    ):
                        run_with_retry_inspect(
                            baseline,
                            tail_snaps,
                            target_fn=_Driver(),
                            out_snaps=seen_snaps,
                        )

                for kind, seq, pattern in cases:
                    with self.subTest(loop=label, case=kind):
                        with self.assertRaisesRegex(AssertionError, pattern):
                            run_with_retry_inspect(seq[1], seq[2:])
                with self.subTest(loop=label, case="ctrl_line_retry_missing_fallback"):
                    baseline = snap(3, 0, 0, 0)
                    tail = snap(3, 0, 0, 1)
                    seen_snaps: list[tuple[int, dict[str, object]]] = []
                    with self.assertRaisesRegex(AssertionError, "stock_fallbacks delta=0"):
                        run_ctrl_retry(baseline, [tail], seen_snaps)
                    self.assertEqual(
                        [att for att, _ in seen_snaps],
                        [0, 0, 1, 2],
                        f"{label}: seen_snaps={seen_snaps!r}",
                    )
                    self.assertIs(seen_snaps[2][1], baseline, f"{label}: retry did not get baseline")
                    self.assertIs(seen_snaps[3][1], tail, f"{label}: after did not get tail")
                # Missing counter keys on before/after must fail loudly instead of defaulting to 0.
                for drop_key in ("native_ok_returns", "stock_fallbacks", "deopt_exits"):
                    bad_after = snap(3, 1, 0, 1)
                    bad_after.pop(drop_key)
                    with self.subTest(loop=label, missing_key=drop_key):
                        with self.assertRaisesRegex(
                            AssertionError, rf"{label}\.after: missing counter key '{drop_key}'"
                        ):
                            run_with_retry_inspect(snap(3, 0, 0, 0), [bad_after])
                    with self.subTest(loop=label, case="ctrl_line_retry_missing_key", missing_key=drop_key):
                        baseline = snap(3, 0, 0, 0)
                        seen_snaps = []
                        with self.assertRaisesRegex(
                            AssertionError, rf"{label}\.after: missing counter key '{drop_key}'"
                        ):
                            run_ctrl_retry(baseline, [bad_after], seen_snaps)
                        self.assertEqual(
                            [att for att, _ in seen_snaps],
                            [0, 0, 1, 2],
                            f"{label} ({drop_key}): seen_snaps={seen_snaps!r}",
                        )
                        self.assertIs(
                            seen_snaps[2][1], baseline, f"{label} ({drop_key}): retry did not get baseline"
                        )
                        self.assertIs(
                            seen_snaps[3][1], bad_after, f"{label} ({drop_key}): after did not get bad_after"
                        )
                # Swallowed _StopSpin returning normally must fail deterministically even with >=64 LINE hits.
                saved_cb: list[object] = [None]
                real_set_events = sys.monitoring.set_events

                class _SyncThread:
                    def __init__(self, target: object, daemon: bool = True) -> None:
                        self._target = target

                    def start(self) -> None:
                        self._target()  # type: ignore[operator]

                    def join(self, timeout: float | None = None) -> None:
                        pass

                    def is_alive(self) -> bool:
                        return False

                def capture_cb(_tool_id: int, _event: int, cb: object) -> None:
                    saved_cb[0] = cb

                def fire_and_swallow(tool_id: int, events: int) -> None:
                    if events == 0:
                        real_set_events(tool_id, 0)
                        return
                    cb = saved_cb[0]
                    if cb is None:
                        return
                    for _ in range(64):
                        try:
                            cb(fn.__code__, 1)  # type: ignore[operator]
                        except BaseException:
                            return

                with self.subTest(loop=label, case="lost_stop_spin"):
                    with (
                        mock.patch.object(
                            v16,
                            "inspect",
                            side_effect=[
                                snap(3, 0, 0, 0),
                                snap(3, 0, 0, 0),
                                snap(3, 1, 0, 1),
                                snap(3, 1, 0, 1),
                                snap(4, 1, 0, 1),
                            ],
                        ),
                        mock.patch.object(audit_conformance.threading, "Thread", _SyncThread),
                        mock.patch.object(audit_conformance.time, "sleep", return_value=None),
                        mock.patch.object(sys.monitoring, "register_callback", side_effect=capture_cb),
                        mock.patch.object(sys.monitoring, "set_events", side_effect=fire_and_swallow),
                    ):
                        with self.assertRaisesRegex(AssertionError, "without propagating _StopSpin"):
                            audit_conformance._check_async_monitoring_interrupt(
                                v16, debug, fn, label, run_n=100
                            )
        finally:
            v16.disable()

    def test_async_monitoring_retry_contract(self) -> None:
        """Retry only on early exit; live miss, stale baseline, exhaustion, and timeout fail."""
        import v16
        from v16 import debug

        sys.path.insert(0, str(REPO_ROOT / "bench/tools"))
        try:
            import audit_conformance
        finally:
            sys.path.pop(0)

        def snap(nat: int, fb: int, deopt: int, cuts: int) -> dict[str, object]:
            return {
                "compiled": True,
                "native_ok_returns": nat,
                "stock_fallbacks": fb,
                "deopt_exits": deopt,
                "compile_metrics": {"cutpoint_hits": cuts},
            }

        def make_probe_fn(label: str):
            def spin_while(n: int) -> int:
                i = 0
                acc = 1
                while i < n:
                    acc = (acc + i) ^ 3
                    i += 1
                return acc

            def spin_for(n: int) -> int:
                acc = 1
                for i in range(n):
                    acc = (acc + i) ^ 3
                return acc

            return spin_while if label == "spin_while" else spin_for

        def run_case(
            label: str,
            schedule: list[tuple[bool, str]],
            inspect_seq: list[dict[str, object]],
            *,
            run_n: int = 80_000_000,
            out_seen: list[int] | None = None,
            controller_line_on_1: bool = False,
        ) -> list[int]:
            # Each entry: (alive_at_enable, outcome) with outcome in {"miss", "hit", "hang"}.
            real_fn = make_probe_fn(label)
            saved_cb: list[object] = [None]
            seen_ns: list[int] = [] if out_seen is None else out_seen
            idx = [0]
            real_set_events = sys.monitoring.set_events

            class _Driver:
                __code__ = real_fn.__code__

                def __call__(self, n_arg: int) -> int:
                    if idx[0] == 0:
                        return 0
                    seen_ns.append(n_arg)
                    cur_entry = schedule[idx[0] - 1]
                    if cur_entry[1] == "hit" and n_arg != 32:
                        cb = saved_cb[0]
                        if cb is None:
                            raise AssertionError(
                                f"{label} attempt={idx[0]} n_arg={n_arg}: "
                                "expected registered LINE callback, got None"
                            )
                        for _ in range(64):
                            cb(real_fn.__code__, 1)  # type: ignore[operator]
                    return 0

            driver = _Driver()

            in_worker = [False]
            real_get_ident = audit_conformance.threading.get_ident

            class _FakeThread:
                def __init__(self, target: object, daemon: bool = True) -> None:
                    self._target = target
                    self._entry = schedule[idx[0]]
                    idx[0] += 1
                    self._joined = False

                def _run_as_worker(self) -> None:
                    in_worker[0] = True
                    try:
                        self._target()  # type: ignore[operator]
                    finally:
                        in_worker[0] = False

                def start(self) -> None:
                    if self._entry[1] == "miss":
                        self._run_as_worker()

                def join(self, timeout: float | None = None) -> None:
                    self._joined = True
                    if self._entry[1] == "hit":
                        self._run_as_worker()

                def is_alive(self) -> bool:
                    return self._entry[0] if not self._joined else (self._entry[1] == "hang")

            class _FakeStarted:
                def set(self) -> None:
                    pass

                def wait(self, timeout: float | None = None) -> bool:
                    return True

            def capture_cb(_tid: int, _ev: int, cb: object) -> None:
                saved_cb[0] = cb

            def fake_get_ident() -> int:
                return 1111 if in_worker[0] else 2222 if controller_line_on_1 else real_get_ident()

            def noop_events(tid: int, events: int) -> None:
                if events == 0:
                    real_set_events(tid, 0)
                elif controller_line_on_1 and idx[0] == 1 and saved_cb[0] is not None:
                    # Fire a stray controller-thread LINE event on attempt 1; must not count as worker hit.
                    saved_cb[0](real_fn.__code__, 1)  # type: ignore[operator]

            with (
                mock.patch.object(v16, "inspect", side_effect=inspect_seq),
                mock.patch.object(audit_conformance, "verify_dual_isa_zero_nop", return_value=None),
                mock.patch.object(audit_conformance, "verify_hot_loop_zero_c_calls", return_value=None),
                mock.patch.object(audit_conformance.threading, "Thread", _FakeThread),
                mock.patch.object(audit_conformance.threading, "Event", _FakeStarted),
                mock.patch.object(audit_conformance.threading, "get_ident", side_effect=fake_get_ident),
                mock.patch.object(audit_conformance.time, "sleep", return_value=None),
                mock.patch.object(sys.monitoring, "register_callback", side_effect=capture_cb),
                mock.patch.object(sys.monitoring, "set_events", side_effect=noop_events),
            ):
                audit_conformance._check_async_monitoring_interrupt(
                    v16, debug, driver, label, run_n=run_n
                )
            return seen_ns

        for label in ("spin_while", "spin_for"):
            # 1. Worker alive at enable that misses must fail on attempt 1 even if attempt 2 would hit.
            with self.subTest(loop=label, case="live_miss_no_retry"):
                seen_live: list[int] = []
                with self.assertRaisesRegex(AssertionError, r"attempts=1, n=80000000,.*alive_at_enable=True"):
                    run_case(
                        label,
                        [(True, "miss"), (True, "hit")],
                        [snap(3, 0, 0, 0), snap(3, 0, 0, 0), snap(3, 1, 0, 1)],
                        out_seen=seen_live,
                    )
                self.assertEqual(seen_live, [80_000_000], f"{label}: seen_live={seen_live!r}")
            # 2. Early exit increments native_ok_returns; retry uses fresh baseline (4, not stale 3).
            with self.subTest(loop=label, case="early_retry_recovers"):
                seen = run_case(
                    label,
                    [(False, "miss"), (True, "hit")],
                    [
                        snap(3, 0, 0, 0),  # warmup
                        snap(3, 0, 0, 0),  # attempt 1 before
                        snap(4, 0, 0, 5),  # attempt 2 fresh before (early exit incremented native)
                        snap(4, 1, 0, 6),  # after: nat=+0 fb=+1 cut=+1
                        snap(4, 1, 0, 6),  # recovery before
                        snap(5, 1, 0, 6),  # recovery after
                    ],
                )
                self.assertEqual(seen, [80_000_000, 160_000_000, 32, 32], f"{label}: seen={seen!r}")
            # 2b. Stray controller-thread LINE event on attempt 1 early exit must not suppress retry.
            with self.subTest(loop=label, case="early_retry_ctrl_line"):
                seen_ctrl = run_case(
                    label,
                    [(False, "miss"), (True, "hit")],
                    [
                        snap(3, 0, 0, 0),
                        snap(3, 0, 0, 0),
                        snap(4, 0, 0, 5),
                        snap(4, 1, 0, 6),
                        snap(4, 1, 0, 6),
                        snap(5, 1, 0, 6),
                    ],
                    controller_line_on_1=True,
                )
                self.assertEqual(seen_ctrl, [80_000_000, 160_000_000, 32, 32], f"{label}: seen_ctrl={seen_ctrl!r}")
            # 3. Early exit followed by bad final accounting fails with loop, attempt, n, and exact deltas.
            with self.subTest(loop=label, case="early_retry_bad_delta"):
                with self.assertRaisesRegex(
                    AssertionError,
                    rf"{label}.*attempt=2, n=160000000,.*stock_fallbacks delta=0.*cutpoint_hits delta=1",
                ):
                    run_case(
                        label,
                        [(False, "miss"), (True, "hit")],
                        [snap(3, 0, 0, 0), snap(3, 0, 0, 0), snap(4, 0, 0, 5), snap(4, 0, 0, 6)],
                    )
            # 4. Exhaustion stops cleanly after exactly 4 attempts at 640_000_000.
            with self.subTest(loop=label, case="exhaust_four_attempts"):
                seen_ex: list[int] = []
                with self.assertRaisesRegex(
                    AssertionError,
                    r"attempts=4, n=640000000, max_n=640000000, alive_at_enable=False",
                ):
                    run_case(
                        label,
                        [(False, "miss")] * 5,
                        [snap(3, 0, 0, 0)] * 6,
                        out_seen=seen_ex,
                    )
                self.assertEqual(
                    seen_ex,
                    [80_000_000, 160_000_000, 320_000_000, 640_000_000],
                    f"{label}: seen_ex={seen_ex!r}",
                )
            # 4b. Smaller starting workload stops after 4 attempts (no 5th attempt at 1600).
            with self.subTest(loop=label, case="exhaust_small_n_limit"):
                seen_sm: list[int] = []
                with self.assertRaisesRegex(
                    AssertionError,
                    r"attempts=4, n=800, max_n=640000000, alive_at_enable=False",
                ):
                    run_case(
                        label,
                        [(False, "miss")] * 5,
                        [snap(3, 0, 0, 0)] * 6,
                        run_n=100,
                        out_seen=seen_sm,
                    )
                self.assertEqual(seen_sm, [100, 200, 400, 800], f"{label}: seen_sm={seen_sm!r}")
            # 5. Timeout after one early finish identifies loop, attempt 2, n=160000000, and 3s limit.
            with self.subTest(loop=label, case="timeout_attempt_2_diag"):
                with self.assertRaisesRegex(AssertionError, rf"{label}.*attempt=2, n=160000000, hung > 3s"):
                    run_case(
                        label,
                        [(False, "miss"), (True, "hang")],
                        [snap(3, 0, 0, 0)] * 4,
                    )

    def test_ood_rejects_bad_counters(self) -> None:
        """OOD generalization rejects missing or bool counters on both sum_while and sum_for."""
        import v16
        from v16 import debug

        sys.path.insert(0, str(REPO_ROOT / "bench/tools"))
        try:
            import audit_conformance
        finally:
            sys.path.pop(0)

        clean_info = {
            "compiled": True,
            "native_ok_returns": 3,
            "stock_fallbacks": 0,
            "deopt_exits": 0,
            "prim_ir": ["Param", "Unary", "Binary"],
            "compile_metrics": {"guards_in_loop": 0},
        }
        v16.enable(warmup=2)
        try:
            for target_fn in ("sum_while", "sum_for"):
                for key in ("native_ok_returns", "stock_fallbacks", "deopt_exits"):
                    for mode, bad_val in (("missing", None), ("bool", False)):
                        bad = dict(clean_info)
                        if mode == "missing":
                            bad.pop(key)
                            pat = f"{target_fn}: missing counter key '{key}'"
                        else:
                            bad[key] = bad_val
                            pat = f"{target_fn}: invalid counter {key}={bad_val!r}"
                        with self.subTest(fn=target_fn, key=key, mode=mode):
                            with (
                                mock.patch.object(
                                    v16,
                                    "inspect",
                                    side_effect=lambda fn, _t=target_fn, _b=bad: _b if fn.__name__ == _t else clean_info,
                                ),
                                mock.patch.object(
                                    audit_conformance, "verify_dual_isa_zero_nop", return_value={}
                                ),
                            ):
                                with self.assertRaisesRegex(AssertionError, pat):
                                    audit_conformance.verify_ood_generalization(v16, debug)
        finally:
            v16.disable()

    def test_probe_rejects_wrong_return(self) -> None:
        """Supplemental live probes must reject wrong measured results even with clean counters."""
        import suites.scalar_algebra as s_sa
        import v16
        from v16 import debug

        sys.path.insert(0, str(REPO_ROOT / "bench/tools"))
        try:
            import audit_conformance
        finally:
            sys.path.pop(0)

        caps = _registry.BuildCapabilityContext.detect(v16)
        seven_ops = ["Param", "Constant", "Unary", "Binary", "Compare", "Cast", "SafepointPoll"]
        clean_before = {"compiled": True, "native_ok_returns": 5, "stock_fallbacks": 0, "deopt_exits": 0, "prim_ir": seven_ops}
        clean_after = {"compiled": True, "native_ok_returns": 6, "stock_fallbacks": 0, "deopt_exits": 0, "prim_ir": seven_ops}
        enabled_calls = [0]

        def fake_libm(seed: int, n: int) -> float:
            if not v16.is_enabled():
                return 123.5
            enabled_calls[0] += 1
            # Keep both warmups exact; corrupt only the measured call.
            return 0.0 if enabled_calls[0] == 3 else 123.5

        v16.enable(warmup=2)
        try:
            with (
                mock.patch.object(s_sa, "libm_frame_pure", new=fake_libm),
                mock.patch.object(v16, "inspect", side_effect=[clean_before, clean_after] * 4),
            ):
                with self.assertRaisesRegex(AssertionError, r"supplemental probe parity mismatch.*fake_libm"):
                    audit_conformance.verify_live_primitive_coverage(
                        v16, debug, "py315t", [], caps, live_windows=[]
                    )
            self.assertEqual(enabled_calls[0], 3)
        finally:
            v16.disable()

    def test_live_coverage_rejects_dry_run_only(self) -> None:
        """Dry-run IR, dirty counters, and missing keys must not satisfy live PrimIR coverage."""
        import v16
        from v16 import debug

        sys.path.insert(0, str(REPO_ROOT / "bench/tools"))
        try:
            import audit_conformance
        finally:
            sys.path.pop(0)

        caps = _registry.BuildCapabilityContext.detect(v16)
        six_ops = ["Param", "Constant", "Unary", "Binary", "Compare", "SafepointPoll"]
        seven_ops = six_ops + ["Cast"]
        before = {"compiled": True, "native_ok_returns": 5, "stock_fallbacks": 0, "deopt_exits": 0, "prim_ir": six_ops}
        after_no_cast = {"compiled": True, "native_ok_returns": 6, "stock_fallbacks": 0, "deopt_exits": 0, "prim_ir": six_ops}
        after_with_cast = {"compiled": True, "native_ok_returns": 6, "stock_fallbacks": 0, "deopt_exits": 0, "prim_ir": seven_ops}
        dirty_windows = (
            ("zero_native_delta", {"compiled": True, "native_ok_returns": 5, "stock_fallbacks": 0, "deopt_exits": 0, "prim_ir": seven_ops}),
            ("fallback_delta", {"compiled": True, "native_ok_returns": 6, "stock_fallbacks": 1, "deopt_exits": 0, "prim_ir": seven_ops}),
            ("deopt_delta", {"compiled": True, "native_ok_returns": 6, "stock_fallbacks": 0, "deopt_exits": 1, "prim_ir": seven_ops}),
            ("uncompiled_after", {"compiled": False, "native_ok_returns": 6, "stock_fallbacks": 0, "deopt_exits": 0, "prim_ir": seven_ops}),
        )
        fake_dr = {"ok": True, "flat_ssa": [{"id": i, "op": op} for i, op in enumerate(seven_ops)]}

        with (
            mock.patch.object(v16, "inspect", return_value=after_no_cast),
            mock.patch.object(debug, "dry_run", return_value=fake_dr),
        ):
            with self.assertRaisesRegex(AssertionError, r"missing=\['Cast'\].*dry_run_only=\['Cast'\]"):
                audit_conformance.verify_live_primitive_coverage(
                    v16, debug, "py315", [], caps, live_windows=[(before, after_no_cast)]
                )
            for label, dirty_after in dirty_windows:
                with self.subTest(dirty=label):
                    with self.assertRaisesRegex(AssertionError, r"missing=\['Cast'\]"):
                        audit_conformance.verify_live_primitive_coverage(
                            v16,
                            debug,
                            "py315",
                            [],
                            caps,
                            live_windows=[(before, after_no_cast), (before, dirty_after)],
                        )
            for side in ("before", "after"):
                for key in ("native_ok_returns", "stock_fallbacks", "deopt_exits"):
                    b_mut = dict(before)
                    a_mut = dict(after_with_cast)
                    (b_mut if side == "before" else a_mut).pop(key)
                    with self.subTest(side=side, missing_key=key):
                        with self.assertRaisesRegex(AssertionError, f"missing counter key '{key}'"):
                            audit_conformance.is_clean_native_delta(b_mut, a_mut)
                    b_bool = dict(before)
                    a_bool = dict(after_with_cast)
                    (b_bool if side == "before" else a_bool)[key] = False
                    with self.subTest(side=side, bool_key=key):
                        with self.assertRaisesRegex(AssertionError, f"invalid counter {key}=False"):
                            audit_conformance.is_clean_native_delta(b_bool, a_bool)

        emitted = audit_conformance.verify_live_primitive_coverage(
            v16, debug, "py315", [], caps, live_windows=[(before, after_with_cast)]
        )
        self.assertIn("Cast", emitted)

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
