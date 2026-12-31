# SPDX-License-Identifier: MIT
"""Forced-deopt stress suite (`V16_DEOPT_EVERY_N` / `set_deopt_every`) and `v16_resume_frame`."""

from __future__ import annotations

import dis
import gc
import math
import os
import signal
import struct
import subprocess
import sys
import threading
import traceback
import unittest

import v16
import v16.debug
from _witness import assert_counter_deltas, assert_native_witness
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


def _make_sum_sq():
    def _fn(n: int) -> int:
        acc = 0
        for i in range(n):
            acc += i * i
        return acc

    return _fn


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

    def _assert_exact_int(self, got: object, want: int, context: str) -> None:
        if type(got) is not int or got != want:
            self.fail(
                f"{context}: got={got!r} ({type(got).__name__}) != want={want!r} (int)"
            )

    def test_deopt_cadence_exact_counts(self) -> None:
        sum_sq = _make_sum_sq()
        # Warm up so sum_sq is compiled before toggling forced deopt.
        self._assert_exact_int(sum_sq(5), 30, "warmup sum_sq(5)")
        assert_native_witness(self, v16.inspect(sum_sq), min_calls=1, label="warmup sum_sq")
        for cadence in (1, 3, 7):
            before = v16.inspect(sum_sq)
            v16.debug.set_deopt_every(cadence)
            total = 21
            for idx in range(1, total + 1):
                k = idx - 1
                pre = v16.inspect(sum_sq)
                got = sum_sq(k)
                post = v16.inspect(sum_sq)
                with v16.disabled():
                    want = sum_sq(k)
                self._assert_exact_int(got, want, f"cadence={cadence} call={idx} k={k}")
                expect_deopt = 1 if idx % cadence == 0 else 0
                assert_counter_deltas(
                    self,
                    pre,
                    post,
                    native_ok_returns=1 - expect_deopt,
                    deopt_exits=expect_deopt,
                    stock_fallbacks=0,
                    label=f"cadence={cadence} call={idx}",
                )
            after = v16.inspect(sum_sq)
            expected_deopts = total // cadence
            assert_counter_deltas(
                self,
                before,
                after,
                deopt_exits=expected_deopts,
                native_ok_returns=total - expected_deopts,
                stock_fallbacks=0,
                label=f"cadence={cadence} total",
            )
        # Resetting a partially consumed cadence must restart phase at tick 0 (call 3, not 1).
        v16.debug.set_deopt_every(3)
        for idx in (1, 2):
            pre = v16.inspect(sum_sq)
            want = (idx - 1) * idx * (2 * idx - 1) // 6
            self._assert_exact_int(sum_sq(idx), want, f"pre-reset call={idx}")
            assert_counter_deltas(
                self,
                pre,
                v16.inspect(sum_sq),
                native_ok_returns=1,
                deopt_exits=0,
                stock_fallbacks=0,
                label=f"pre-reset call={idx}",
            )
        v16.debug.set_deopt_every(3)
        for idx in (1, 2, 3):
            pre = v16.inspect(sum_sq)
            got = sum_sq(idx)
            post = v16.inspect(sum_sq)
            want = (idx - 1) * idx * (2 * idx - 1) // 6
            self._assert_exact_int(got, want, f"post-reset call={idx}")
            expect_deopt = 1 if idx == 3 else 0
            assert_counter_deltas(
                self,
                pre,
                post,
                native_ok_returns=1 - expect_deopt,
                deopt_exits=expect_deopt,
                stock_fallbacks=0,
                label=f"post-reset call={idx}",
            )

    def test_deopt_float_edges_and_tuples(self) -> None:
        warm_args = (3.0, 4.0)
        warm_want = (5.0, -1.0)
        warm_got = _float_pair(*warm_args)
        self.assertTrue(
            _bit_eq(warm_got, warm_want),
            f"warmup mismatch for {warm_args}: got={warm_got!r} != want={warm_want!r}",
        )
        assert_native_witness(
            self, v16.inspect(_float_pair), min_calls=1, label="warmup _float_pair"
        )
        before = v16.inspect(_float_pair)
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
            self.assertTrue(
                _bit_eq(got, want),
                f"mismatch for {(x, y)}: got={got!r} != want={want!r}",
            )
        after = v16.inspect(_float_pair)
        assert_counter_deltas(
            self,
            before,
            after,
            deopt_exits=len(edges),
            native_ok_returns=0,
            stock_fallbacks=0,
            label="forced _float_pair",
        )
        self.assertGreater(after["native_ok_returns"], 0, f"expected native warmup: {after}")
        self.assertGreater(after["deopt_exits"], 0, f"expected forced deopts: {after}")

    def test_deopt_exception_parity(self) -> None:
        self._assert_exact_int(_div_checked(10, 2), 5, "warmup _div_checked(10, 2)")
        assert_native_witness(
            self, v16.inspect(_div_checked), min_calls=1, label="warmup _div_checked"
        )
        v16.debug.set_deopt_every(1)
        before_ok = v16.inspect(_div_checked)
        self._assert_exact_int(_div_checked(9, 3), 3, "forced _div_checked(9, 3)")
        after_ok = v16.inspect(_div_checked)
        assert_counter_deltas(
            self,
            before_ok,
            after_ok,
            deopt_exits=1,
            native_ok_returns=0,
            stock_fallbacks=0,
            label="forced _div_checked(9, 3)",
        )
        before_zero = v16.inspect(_div_checked)
        with self.assertRaises(ZeroDivisionError):
            _div_checked(9, 0)
        after_zero = v16.inspect(_div_checked)
        assert_counter_deltas(
            self,
            before_zero,
            after_zero,
            deopt_exits=1,
            native_ok_returns=0,
            stock_fallbacks=0,
            label="forced _div_checked(9, 0)",
        )
        self.assertGreater(after_zero["native_ok_returns"], 0, f"expected native warmup: {after_zero}")
        self.assertGreater(after_zero["deopt_exits"], 0, f"expected forced deopts: {after_zero}")

    def test_deopt_disable_restores_native(self) -> None:
        sum_sq = _make_sum_sq()
        self._assert_exact_int(sum_sq(4), 14, "warmup sum_sq(4)")
        assert_native_witness(self, v16.inspect(sum_sq), min_calls=1, label="warmup sum_sq")
        before_force = v16.inspect(sum_sq)
        v16.debug.set_deopt_every(1)
        self._assert_exact_int(sum_sq(6), 55, "forced sum_sq(6)")
        mid = v16.inspect(sum_sq)
        assert_counter_deltas(
            self,
            before_force,
            mid,
            deopt_exits=1,
            native_ok_returns=0,
            stock_fallbacks=0,
            label="forced single call",
        )
        v16.debug.set_deopt_every(None)
        for idx in range(5):
            self._assert_exact_int(sum_sq(6), 55, f"restored call={idx}")
        end = v16.inspect(sum_sq)
        assert_counter_deltas(
            self,
            mid,
            end,
            native_ok_returns=5,
            deopt_exits=0,
            stock_fallbacks=0,
            label="disabled restore",
        )

    def test_env_var_activates_forced_deopt(self) -> None:
        script = (
            "import v16\n"
            "v16.enable(warmup=1)\n"
            "def f(n):\n"
            "    s = 0\n"
            "    for i in range(n): s += i\n"
            "    return s\n"
            "out = [f(i) for i in range(10)]\n"
            "want = [i * (i - 1) // 2 for i in range(10)]\n"
            "if any(type(a) is not int or a != b for a, b in zip(out, want)):\n"
            "    raise RuntimeError(f'parity mismatch: out={out!r} want={want!r}')\n"
            "info = v16.inspect(f)\n"
            "if info.get('deopt_exits', 0) < 4:\n"
            "    raise RuntimeError(f'expected deopt_exits >= 4 under V16_DEOPT_EVERY_N=2, got {info!r}')\n"
            "if info.get('native_ok_returns', 0) < 4:\n"
            "    raise RuntimeError(f'expected native_ok_returns >= 4 under V16_DEOPT_EVERY_N=2, got {info!r}')\n"
            "if info.get('stock_fallbacks', -1) != 0:\n"
            "    raise RuntimeError(f'expected stock_fallbacks == 0 under V16_DEOPT_EVERY_N=2, got {info!r}')\n"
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
        self.assertEqual(res.returncode, 0, f"stderr={res.stderr}\nstdout={res.stdout}")

    def test_deopt_multithread_parity(self) -> None:
        sum_sq = _make_sum_sq()
        self._assert_exact_int(sum_sq(5), 30, "warmup sum_sq(5)")
        assert_native_witness(self, v16.inspect(sum_sq), min_calls=1, label="warmup sum_sq")
        expected = tuple((k, (k - 1) * k * (2 * k - 1) // 6) for k in range(30))
        before = v16.inspect(sum_sq)
        v16.debug.set_deopt_every(3)
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for k, want in expected:
                    got = sum_sq(k)
                    if type(got) is not int or got != want:
                        raise AssertionError(
                            f"k={k}: got={got!r} ({type(got).__name__}) != want={want!r} (int)"
                        )
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])
        after = v16.inspect(sum_sq)
        assert_counter_deltas(
            self,
            before,
            after,
            deopt_exits=40,
            native_ok_returns=80,
            stock_fallbacks=0,
            label="multithread sum_sq",
        )

    def test_deopt_preserves_safepoint(self) -> None:
        if not (hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")):
            self.skipTest("SIGALRM/setitimer unavailable")

        def spin_sum(n: int, bias: int) -> int:
            acc = bias
            for i in range(n):
                acc += i ^ 7
            return acc

        self._assert_exact_int(
            spin_sum(32, 5), 5 + sum(i ^ 7 for i in range(32)), "warmup spin_sum"
        )
        assert_native_witness(self, v16.inspect(spin_sum), min_calls=1, label="warmup spin_sum")
        n_iters = 6_000_000
        with v16.disabled():
            expected = spin_sum(n_iters, 11)

        prev_handler = signal.getsignal(signal.SIGALRM)
        fired = [0]
        in_handler: list[dict[str, object]] = []
        pre_snap: dict[str, object] | None = None
        post_snap: dict[str, object] | None = None
        try:
            def on_alrm(_signum: int, _frame: object) -> None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                fired[0] += 1
                in_handler.append(v16.inspect(spin_sum))

            signal.signal(signal.SIGALRM, on_alrm)
            v16.debug.set_deopt_every(1)
            for _ in range(8):
                fired_before = fired[0]
                in_handler.clear()
                pre = v16.inspect(spin_sum)
                signal.setitimer(signal.ITIMER_REAL, 0.0005)
                got = spin_sum(n_iters, 11)
                signal.setitimer(signal.ITIMER_REAL, 0)
                post = v16.inspect(spin_sum)
                self._assert_exact_int(got, expected, "safepoint spin_sum")
                if fired[0] > fired_before:
                    pre_snap, post_snap = pre, post
                    break
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev_handler)
        self.assertIsNotNone(post_snap, f"SIGALRM never interrupted spin_sum (fired={fired[0]})")
        assert pre_snap is not None and post_snap is not None
        self.assertTrue(in_handler, f"SIGALRM handler did not record inspect snapshot: pre={pre_snap} post={post_snap}")
        mid_snap = in_handler[0]
        pre_cuts = int(pre_snap["compile_metrics"]["cutpoint_hits"])
        mid_cuts = int(mid_snap["compile_metrics"]["cutpoint_hits"])
        post_cuts = int(post_snap["compile_metrics"]["cutpoint_hits"])
        self.assertGreaterEqual(
            mid_cuts - pre_cuts,
            1,
            f"expected native cutpoint before handler ran (not direct stock fallback): "
            f"pre={pre_snap} mid={mid_snap} post={post_snap}",
        )
        assert_counter_deltas(
            self,
            pre_snap,
            mid_snap,
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=0,
            label="inside SIGALRM handler",
        )
        self.assertGreaterEqual(
            post_cuts - pre_cuts,
            1,
            f"expected cutpoint_hits delta >= 1 after safepoint: pre={pre_snap} post={post_snap}",
        )
        assert_counter_deltas(
            self,
            pre_snap,
            post_snap,
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=1,
            label="forced tick on SIGALRM safepoint",
        )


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
