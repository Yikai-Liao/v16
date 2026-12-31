# SPDX-License-Identifier: MIT
"""Forced-deopt stress suite (`V16_DEOPT_EVERY_N` / `set_deopt_every`) and `v16_resume_frame`."""

from __future__ import annotations

import dis
import gc
import math
import os
import struct
import subprocess
import sys
import threading
import traceback
import unittest

import v16
import v16.debug
from v16 import _v16


def _bit_eq(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return struct.pack("!d", a) == struct.pack("!d", b)
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_bit_eq(x, y) for x, y in zip(a, b))
    return a == b


def _sum_sq(n: int) -> int:
    acc = 0
    for i in range(n):
        acc += i * i
    return acc


def _float_pair(x: float, y: float) -> tuple[float, float]:
    return (math.hypot(x, y), x - y)


def _div_checked(a: int, b: int) -> int:
    return a // b


def _resume_loop_sum(n: int) -> int:
    acc = 0
    for i in range(n):
        acc += i * 3 + 1
    return acc


def _resume_div_exc(a: int, b: int) -> int:
    x = a + 1
    y = b - 1
    return x // y


def _resume_frame_inspect(x: int) -> tuple[int, str, int]:
    y = x + 7
    f = sys._getframe(0)
    return (y, f.f_code.co_name, f.f_locals["x"])


def _find_pc(fn: object, opname: str, occurrence: int = 0) -> int:
    seen = 0
    for ins in dis.get_instructions(fn):
        if ins.opname == opname:
            if seen == occurrence:
                return ins.offset // 2
            seen += 1
    raise AssertionError(f"opcode {opname!r} (occ={occurrence}) not found in {fn}")


class TestForcedDeoptStress(unittest.TestCase):
    """Verify `v16.debug.set_deopt_every` and `V16_DEOPT_EVERY_N` preserve exact parity."""

    def setUp(self) -> None:
        v16.debug.set_deopt_every(None)
        v16.enable(warmup=1)
        v16.stats(reset=True)

    def tearDown(self) -> None:
        v16.debug.set_deopt_every(None)
        v16.disable()

    def test_deopt_cadence_exact_counts(self) -> None:
        # Warm up so _sum_sq is compiled before toggling forced deopt.
        self.assertEqual(_sum_sq(5), 30)
        for cadence in (1, 3, 7):
            before = v16.inspect(_sum_sq)
            v16.debug.set_deopt_every(cadence)
            total = 21
            for k in range(total):
                got = _sum_sq(k)
                with v16.disabled():
                    want = _sum_sq(k)
                self.assertEqual(got, want)
            after = v16.inspect(_sum_sq)
            d_deopt = after["deopt_exits"] - before["deopt_exits"]
            d_native = after["native_ok_returns"] - before["native_ok_returns"]
            expected_deopts = total // cadence
            self.assertEqual(d_deopt, expected_deopts, f"cadence={cadence}")
            self.assertEqual(d_native, total - expected_deopts, f"cadence={cadence}")

    def test_deopt_float_edges_and_tuples(self) -> None:
        self.assertTrue(_bit_eq(_float_pair(3.0, 4.0), (5.0, -1.0)))
        v16.debug.set_deopt_every(1)
        edges = [
            (-0.0, 0.0),
            (0.0, -0.0),
            (3.0, 4.0),
            (float("nan"), 1.0),
            (float("inf"), -1.0),
            (1e-200, 1e-200),
        ]
        for x, y in edges:
            got = _float_pair(x, y)
            with v16.disabled():
                want = _float_pair(x, y)
            self.assertTrue(_bit_eq(got, want), f"mismatch for {(x, y)}: {got!r} != {want!r}")

    def test_deopt_exception_parity(self) -> None:
        self.assertEqual(_div_checked(10, 2), 5)
        v16.debug.set_deopt_every(1)
        self.assertEqual(_div_checked(9, 3), 3)
        with self.assertRaises(ZeroDivisionError):
            _div_checked(9, 0)

    def test_deopt_disable_restores_native(self) -> None:
        self.assertEqual(_sum_sq(4), 14)
        v16.debug.set_deopt_every(1)
        self.assertEqual(_sum_sq(6), 55)
        mid = v16.inspect(_sum_sq)
        v16.debug.set_deopt_every(None)
        for _ in range(5):
            self.assertEqual(_sum_sq(6), 55)
        end = v16.inspect(_sum_sq)
        self.assertEqual(end["deopt_exits"], mid["deopt_exits"])
        self.assertGreaterEqual(end["native_ok_returns"] - mid["native_ok_returns"], 5)

    def test_env_var_activates_forced_deopt(self) -> None:
        script = (
            "import v16\n"
            "v16.enable(warmup=1)\n"
            "def f(n):\n"
            "    s = 0\n"
            "    for i in range(n): s += i\n"
            "    return s\n"
            "out = [f(i) for i in range(10)]\n"
            "info = v16.inspect(f)\n"
            "assert out == [i * (i - 1) // 2 for i in range(10)], out\n"
            "assert info['deopt_exits'] >= 4, info\n"
            "assert info['native_ok_returns'] >= 4, info\n"
        )
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["V16_DEOPT_EVERY_N"] = "2"
        res = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_deopt_multithread_parity(self) -> None:
        self.assertEqual(_sum_sq(5), 30)
        v16.debug.set_deopt_every(3)
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for k in range(30):
                    want = (k - 1) * k * (2 * k - 1) // 6
                    if _sum_sq(k) != want:
                        raise AssertionError(f"mismatch for {k}")
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])
        self.assertGreater(v16.inspect(_sum_sq)["deopt_exits"], 0)


class TestResumeFrameStress(unittest.TestCase):
    """Verify `v16_resume_frame` mid-bytecode materialization, tracebacks, and refcounts."""

    def setUp(self) -> None:
        v16.debug.set_deopt_every(None)
        v16.enable(warmup=1)

    def tearDown(self) -> None:
        v16.disable()

    def test_resume_mid_loop_parity(self) -> None:
        pc = _find_pc(_resume_loop_sum, "FOR_ITER")
        # Resume _resume_loop_sum(10) halfway through: acc=22 (i=0..3), range(4, 10, 1) on stack.
        locals_slots = [
            (_v16.DEOPT_I64, 10, 0, 0, None),
            (_v16.DEOPT_I64, 22, 0, 0, None),
            (_v16.DEOPT_I64, 3, 0, 0, None),
        ]
        stack_slots = [
            (_v16.DEOPT_RANGE_ITER, 4, 10, 1, None),
        ]
        got = _v16._test_resume_frame(_resume_loop_sum, pc, locals_slots, stack_slots)
        self.assertEqual(got, _resume_loop_sum(10))

    def test_resume_exception_traceback_line(self) -> None:
        pc = _find_pc(_resume_div_exc, "BINARY_OP", occurrence=2)
        locals_slots = [
            (_v16.DEOPT_I64, 10, 0, 0, None),
            (_v16.DEOPT_I64, 1, 0, 0, None),
            (_v16.DEOPT_I64, 11, 0, 0, None),
            (_v16.DEOPT_I64, 0, 0, 0, None),
        ]
        stack_slots = [
            (_v16.DEOPT_I64, 11, 0, 0, None),
            (_v16.DEOPT_I64, 0, 0, 0, None),
        ]
        tb_res = None
        try:
            _v16._test_resume_frame(_resume_div_exc, pc, locals_slots, stack_slots)
        except ZeroDivisionError as exc:
            tb_res = traceback.extract_tb(exc.__traceback__)[-1]
        tb_stk = None
        try:
            _resume_div_exc(10, 1)
        except ZeroDivisionError as exc:
            tb_stk = traceback.extract_tb(exc.__traceback__)[-1]
        self.assertIsNotNone(tb_res)
        self.assertIsNotNone(tb_stk)
        assert tb_res is not None and tb_stk is not None
        self.assertEqual((tb_res.name, tb_res.lineno), (tb_stk.name, tb_stk.lineno))

    def test_resume_frame_introspect_and_rc(self) -> None:
        pc = _find_pc(_resume_frame_inspect, "LOAD_GLOBAL")
        marker = object()
        gc.collect()
        rc0 = sys.getrefcount(marker)
        for _ in range(16):
            locals_slots = [
                (_v16.DEOPT_I64, 5, 0, 0, None),
                (_v16.DEOPT_I64, 12, 0, 0, None),
                (_v16.DEOPT_BORROWED_OBJ, 0, 0, 0, marker),
            ]
            got = _v16._test_resume_frame(_resume_frame_inspect, pc, locals_slots, [])
            self.assertEqual(got, (12, "_resume_frame_inspect", 5))
            del locals_slots
        gc.collect()
        self.assertEqual(sys.getrefcount(marker), rc0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
