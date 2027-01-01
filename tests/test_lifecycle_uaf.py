# SPDX-License-Identifier: MIT
"""Lifecycle & UAF chaos suite designed for `PYTHONMALLOC=debug` and ASan runs."""

from __future__ import annotations

import gc
import importlib
import importlib.util
import math
import os
import signal
import sys
import traceback
import unittest
from typing import Any

from _witness import assert_counter_deltas, assert_native_witness


def _load_v16() -> Any:
    name = os.environ.get("V16_MODULE", "").strip()
    if name:
        return importlib.import_module(name)
    return importlib.import_module("v16")


_V16 = _load_v16()


class TestLifecycleUaf(unittest.TestCase):
    def setUp(self) -> None:
        _V16.enable(warmup=1)

    def tearDown(self) -> None:
        _V16.disable()
        if "math" not in sys.modules:
            importlib.import_module("math")

    def test_math_unload_decoy_reuse_and_reimport(self) -> None:
        ns: dict[str, Any] = {"math": math, "SCALE": 3}
        exec(
            "def f_math_global(x):\n"
            "    return math.floor(math.sqrt(x) * SCALE) + SCALE\n",
            ns,
        )
        fn = ns["f_math_global"]
        for _ in range(4):
            self.assertEqual(fn(16.0), 15)
            self.assertIs(type(fn(16.0)), int)

        # Drop references to the cached math module/dict to exercise GC + allocator reuse.
        orig_math_id = id(ns.pop("math"))
        del fn
        ns.clear()
        saved_global = globals().pop("math", None)
        try:
            sys.modules.pop("math", None)
            gc.collect()
            decoys = [{f"d{j}": (j, j + 1, j * 3) for j in range(16)} for _ in range(512)]
            self.assertEqual(len(decoys), 512)
            del decoys
            gc.collect()

            reloaded = importlib.import_module("math")
            self.assertIsNotNone(reloaded)
            ns2: dict[str, Any] = {"math": reloaded, "SCALE": 5}
            exec(
                "def f_math_reloaded(x):\n"
                "    return math.floor(math.sqrt(x) * SCALE) + SCALE\n",
                ns2,
            )
            fn2 = ns2["f_math_reloaded"]
            for _ in range(4):
                self.assertEqual(fn2(25.0), 30)
                self.assertIs(type(fn2(25.0)), int)
            self.assertGreaterEqual(orig_math_id, 0)
        finally:
            if saved_global is not None:
                globals()["math"] = saved_global

    def test_ephemeral_fn_dict_1000_cycles(self) -> None:
        probe_obj = 987654321
        rc0 = sys.getrefcount(probe_obj)
        for idx in range(1000):
            ns: dict[str, Any] = {"K": idx, "math": math}
            exec(
                f"def ephem_{idx}(a, b):\n"
                f"    return (a + b + K) + math.floor(abs(a) + 0.5)\n",
                ns,
            )
            fn = ns[f"ephem_{idx}"]
            expected = (probe_obj + 7 + idx) + math.floor(abs(probe_obj) + 0.5)
            self.assertEqual(fn(probe_obj, 7), expected)
            self.assertEqual(fn(probe_obj, 7), expected)
            ns["K"] = idx + 11
            self.assertEqual(fn(probe_obj, 7), expected + 11)
            del fn, ns
            if idx % 200 == 199:
                gc.collect()
                _ = [{"junk": j} for j in range(64)]
        gc.collect()
        self.assertEqual(sys.getrefcount(probe_obj), rc0)

    def test_math_survives_dict_clear(self) -> None:
        ns: dict[str, Any] = {"math": math, "BIAS": 2}
        exec(
            "def f_floor_ceil(n):\n"
            "    return math.floor(n) + math.ceil(n) + BIAS\n",
            ns,
        )
        fn = ns["f_floor_ceil"]
        big = (1 << 53) + 1
        self.assertEqual(fn(big), big + big + 2)
        ns["BIAS"] = 9
        self.assertEqual(fn(big), big + big + 9)
        ns.pop("math")
        gc.collect()
        with self.assertRaises(NameError):
            fn(big)
        ns["math"] = math
        self.assertEqual(fn(big), big + big + 9)

    def test_pending_argument_ownership(self) -> None:
        if not hasattr(signal, "setitimer"):
            self.skipTest("setitimer unavailable")

        def spin(n):
            i = 0
            while i < n:
                i += 1
            return i

        arg = int("4000000")
        spin(32)
        assert_native_witness(self, _V16.inspect(spin))
        samples = []

        def record(signum, frame):
            samples.append((frame.f_code is spin.__code__, sys.getrefcount(arg)))

        def run():
            signal.setitimer(signal.ITIMER_REAL, 0.001)
            try:
                self.assertEqual(spin(arg), arg)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)

        prev = signal.signal(signal.SIGALRM, record)
        try:
            with _V16.disabled():
                run()
            before = _V16.inspect(spin)
            run()
        finally:
            signal.signal(signal.SIGALRM, prev)
        self.assertEqual(len(samples), 2)
        self.assertTrue(samples[0][0])
        self.assertEqual(samples[1], samples[0])
        assert_counter_deltas(self, before, _V16.inspect(spin), native_ok_returns=0, stock_fallbacks=1, deopt_exits=0)

    def test_pending_work_keeps_active_call(self) -> None:
        """A callback may change the next call, never rebind the interrupted one."""
        if not hasattr(signal, "setitimer"):
            self.skipTest("setitimer unavailable")

        class Interrupted(Exception):
            pass

        def replacement(*args):
            return -1

        def wrong_arity():
            return -2

        explicit = getattr(_V16, "_v16", _V16).call
        # Exercise both caches, uncached wide calls and explicit dispatch.
        for arity, action in ((1, "replace"), (9, "resize"), (33, "raise"), (1, "profile")):
            with self.subTest(arity=arity, action=action):
                params = ", ".join(f"x{i}" for i in range(arity))
                ns: dict[str, Any] = {}
                exec(
                    f"def spin({params}):\n"
                    "    i = 0\n"
                    "    while i < x0:\n"
                    "        i += 1\n"
                    "    return i\n",
                    ns,
                )
                fn = ns["spin"]
                original = fn.__code__
                tail = (1,) * (arity - 1)
                for _ in range(4):
                    self.assertEqual(fn(32, *tail), 32)
                before = _V16.inspect(fn)
                assert_native_witness(self, before, min_calls=4)
                cuts = before["compile_metrics"]["cutpoint_hits"]
                hits = []
                entries = []

                def profile(frame, event, arg):
                    if event == "call" and frame.f_code is original:
                        entries.append(event)

                def interrupt(signum, frame):
                    mid = _V16.inspect(fn)
                    hits.append((frame.f_code is original, mid["compile_metrics"]["cutpoint_hits"] - cuts))
                    if action == "raise":
                        raise Interrupted(signum)
                    if action == "profile":
                        sys.setprofile(profile)
                    else:
                        fn.__code__ = (replacement if action == "replace" else wrong_arity).__code__

                prev = signal.signal(signal.SIGALRM, interrupt)
                prev_profile = sys.getprofile()
                n = 4_000_000
                try:
                    signal.setitimer(signal.ITIMER_REAL, 0.001)
                    try:
                        result = explicit(fn, n) if action == "profile" else fn(n, *tail)
                    except Interrupted as exc:
                        self.assertEqual(action, "raise")
                        self.assertEqual(exc.args, (signal.SIGALRM,))
                        self.assertIn(original, [f.f_code for f, _ in traceback.walk_tb(exc.__traceback__)])
                    else:
                        self.assertNotEqual(action, "raise")
                        self.assertEqual(result, n)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    sys.setprofile(prev_profile)
                    signal.signal(signal.SIGALRM, prev)
                self.assertEqual(hits, [(True, 1)])
                self.assertEqual(entries, [])
                assert_counter_deltas(
                    self, before, _V16.inspect(fn), native_ok_returns=0, stock_fallbacks=1, deopt_exits=0,
                )
                if action == "replace":
                    self.assertEqual(fn(10), -1)
                elif action == "resize":
                    self.assertEqual(fn(), -2)
                else:
                    self.assertEqual(fn(10, *tail), 10)

    def test_signal_safepoint_reentrancy_chaos(self) -> None:
        if not (hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")):
            self.skipTest("SIGALRM/setitimer unavailable")
        raw_mod = getattr(_V16, "_v16", _V16)

        ns: dict[str, Any] = {"STEP": 3}
        exec(
            "def spin_sum(n, bias):\n"
            "    acc = bias\n"
            "    for i in range(n):\n"
            "        acc += (i ^ 7)\n"
            "    return acc\n"
            "def watched_fn(x):\n"
            "    return x + STEP\n",
            ns,
        )
        spin_sum = ns["spin_sum"]
        watched_fn = ns["watched_fn"]
        self.assertEqual(watched_fn(10), 13)
        self.assertEqual(spin_sum(32, 5), 5 + sum(i ^ 7 for i in range(32)))
        self.assertEqual(spin_sum(32, 5), 5 + sum(i ^ 7 for i in range(32)))
        self.assertIs(_V16.inspect(spin_sum)["compiled"], True)

        def helper(a: int, b: int) -> int:
            return a * 3 + b

        n_iters = 4_000_000
        with _V16.disabled():
            expected = spin_sum(n_iters, 11)

        prev_handler = signal.getsignal(signal.SIGALRM)
        try:
            # Round 1: re-entrant verify() + gc.collect() + watched global mutation mid-safepoint.
            fired1 = [0]

            def on_alrm_verify(_signum: int, _frame: Any) -> None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                fired1[0] += 1
                ns["STEP"] = 100 + fired1[0]
                if hasattr(_V16, "verify"):
                    rep = _V16.verify(helper, (4, 5), runs=3)
                    assert rep["ok"] is True
                gc.collect()

            signal.signal(signal.SIGALRM, on_alrm_verify)
            cuts0 = _V16.stats()["cutpoint_hits"]
            arg_bias = 11
            rc0 = sys.getrefcount(arg_bias)
            for _ in range(8):
                signal.setitimer(signal.ITIMER_REAL, 0.001)
                got = spin_sum(n_iters, arg_bias)
                signal.setitimer(signal.ITIMER_REAL, 0)
                self.assertEqual(got, expected)
                if fired1[0] > 0:
                    break
            self.assertGreater(fired1[0], 0, "SIGALRM never fired mid-JIT-loop")
            self.assertGreater(_V16.stats()["cutpoint_hits"], cuts0)
            self.assertEqual(sys.getrefcount(arg_bias), rc0)
            self.assertEqual(watched_fn(10), 10 + ns["STEP"])

            # Round 2: _end_verify removes FnRecord + drops registry Arc<FnCounters> mid-safepoint!
            _V16.disable()
            ns2: dict[str, Any] = {}
            exec(
                "def ephem_spin(n, bias):\n"
                "    acc = bias\n"
                "    for i in range(n):\n"
                "        acc += (i ^ 7)\n"
                "    return acc\n",
                ns2,
            )
            ephem_spin = ns2["ephem_spin"]
            tok = raw_mod._begin_verify(ephem_spin)
            ended = [False]
            fired2 = [0]
            try:
                self.assertEqual(ephem_spin(32, 11), 11 + sum(i ^ 7 for i in range(32)))
                self.assertEqual(ephem_spin(32, 11), 11 + sum(i ^ 7 for i in range(32)))
                self.assertIs(_V16.inspect(ephem_spin)["compiled"], True)

                def on_alrm_end_verify(_signum: int, _frame: Any) -> None:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    fired2[0] += 1
                    if not ended[0]:
                        ended[0] = True
                        raw_mod._end_verify(ephem_spin, tok)
                        ns2.clear()
                        gc.collect()

                signal.signal(signal.SIGALRM, on_alrm_end_verify)
                for _ in range(8):
                    signal.setitimer(signal.ITIMER_REAL, 0.001)
                    got2 = ephem_spin(n_iters, 11)
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    self.assertEqual(got2, expected)
                    if fired2[0] > 0:
                        break
                self.assertGreater(fired2[0], 0, "SIGALRM never fired during _end_verify chaos")
            finally:
                if not ended[0]:
                    raw_mod._end_verify(ephem_spin, tok)
                _V16.enable(warmup=1)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev_handler)


if __name__ == "__main__":
    unittest.main()
