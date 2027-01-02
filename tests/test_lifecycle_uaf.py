# SPDX-License-Identifier: MIT
"""Lifecycle & UAF chaos suite designed for `PYTHONMALLOC=debug` and ASan runs."""

from __future__ import annotations

import ast
import faulthandler
import gc
import importlib
import importlib.util
import math
import os
import signal
import subprocess
import sys
import traceback
import unittest
import weakref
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
        def spin(n):
            i = 0
            while i < n:
                i += 1
            return i

        # Keep the native window longer than a coalesced timer tick on CI.
        arg = int("32000000")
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
        self.assertTrue(samples[0][0], samples)
        self.assertEqual(samples[1], samples[0])
        assert_counter_deltas(self, before, _V16.inspect(spin), native_ok_returns=0, stock_fallbacks=1, deopt_exits=0)

    def test_pending_work_keeps_active_call(self) -> None:
        """A callback may change the next call, never rebind the interrupted one."""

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
                n = 32_000_000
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

        def run_until_alrm(fn: Any, bias: int, fired: list[int], label: str) -> None:
            # Double iteration count on miss so fast CPUs cannot finish before ITIMER_REAL fires.
            cur_n = 4_000_000
            for attempt in range(8):
                # Multiple of 8: XOR by 7 permutes each 8-element block, so the sum is exact O(1).
                want = bias + (cur_n * (cur_n - 1)) // 2
                signal.setitimer(signal.ITIMER_REAL, 0.0005)
                got = fn(cur_n, bias)
                signal.setitimer(signal.ITIMER_REAL, 0)
                self.assertEqual(
                    got, want, f"{label} attempt={attempt} n={cur_n}: got={got!r} want={want!r}"
                )
                if fired[0] > 0:
                    return
                cur_n = min(cur_n * 2, 256_000_000)
            self.fail(f"{label}: SIGALRM never fired mid-JIT-loop (max n={cur_n})")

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
            run_until_alrm(spin_sum, arg_bias, fired1, "round1")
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
                run_until_alrm(ephem_spin, 11, fired2, "_end_verify chaos")
            finally:
                if not ended[0]:
                    raw_mod._end_verify(ephem_spin, tok)
                _V16.enable(warmup=1)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev_handler)

    def test_gc_cycle_resurrection_reclaims(self) -> None:
        """Cyclic closure + __del__ resurrection eventually frees CodeUnit and syms."""
        gc.collect()
        m0 = _V16.debug.memory_report()
        resurrected: list[Any] = []
        del_calls: list[int] = []

        class _Resurrector:
            def __init__(self, fn: Any) -> None:
                self.fn = fn
                self.revived = False

            def __del__(self) -> None:
                del_calls.append(1)
                if not self.revived:
                    self.revived = True
                    resurrected.append(self)

        def make_cycle() -> tuple[weakref.ref[Any], weakref.ref[Any]]:
            box: list[Any] = []

            def cyc_hot(x: int) -> int:
                acc = x
                for i in range(6):
                    acc += i + 1
                return acc

            for _ in range(4):
                self.assertEqual(cyc_hot(3), 24)
            assert_native_witness(self, _V16.inspect(cyc_hot), min_calls=1, label="cyc_hot")
            holder = _Resurrector(cyc_hot)
            box.append(holder)
            # Create cross-FFI cycle linking function globals/closure -> holder -> fn.
            holder.cycle = box
            cyc_hot._self_cycle = holder  # type: ignore[attr-defined]
            return weakref.ref(cyc_hot), weakref.ref(holder)

        fn_wr, h_wr = make_cycle()
        gc.collect()
        gc.collect()
        self.assertIsNotNone(h_wr(), "expected __del__ resurrection to keep holder alive once")
        self.assertIsNotNone(fn_wr())
        resurrected.clear()
        gc.collect()
        gc.collect()
        self.assertIsNone(h_wr())
        self.assertIsNone(fn_wr())
        # PEP 442 invokes __del__ once per object even after resurrection.
        self.assertEqual(del_calls, [1])
        m1 = _V16.debug.memory_report()
        self.assertLessEqual(m1["active_units"], m0["active_units"], (m0, m1))
        self.assertLessEqual(m1["live_syms"], m0["live_syms"], (m0, m1))
        self.assertGreaterEqual(m1["reclaimed_units"] - m0["reclaimed_units"], 1, (m0, m1))

    def test_vma_and_memory_2000_cycles(self) -> None:
        """2,000 compile/invalidate/drop cycles keep memory_report and Linux VMAs bounded."""
        def maps_stats() -> tuple[int, int] | None:
            if not os.path.exists("/proc/self/maps"):
                return None
            with open("/proc/self/maps", encoding="utf-8") as fh:
                lines = fh.readlines()
            rwx = sum(1 for ln in lines if "rwx" in ln.split(" ", 2)[1])
            return len(lines), rwx

        # Warm one-time arena/allocator pools before capturing baseline.
        for idx in range(32):
            ns: dict[str, Any] = {"K": idx}
            exec(f"def warm_{idx}(x): return x + K", ns)
            ns[f"warm_{idx}"](5)
            ns[f"warm_{idx}"](5)
            ns.clear()
        gc.collect()
        m0 = _V16.debug.memory_report()
        inv0 = _V16.stats()["watcher_invalidations"]
        v0 = maps_stats()

        for idx in range(2000):
            ns = {"K": idx}
            exec(f"def vma_{idx}(a, b): return (a + b) ^ K", ns)
            fn = ns[f"vma_{idx}"]
            self.assertEqual(fn(3, 5), 8 ^ idx)
            self.assertEqual(fn(3, 5), 8 ^ idx)
            if idx % 250 == 0:
                assert_native_witness(self, _V16.inspect(fn), min_calls=1, label=f"vma_{idx}")
            ns["K"] = idx + 7
            self.assertEqual(fn(3, 5), 8 ^ (idx + 7))
            del fn
            ns.clear()
            if idx % 250 == 249:
                gc.collect()
        gc.collect()
        m1 = _V16.debug.memory_report()
        inv1 = _V16.stats()["watcher_invalidations"]
        self.assertGreaterEqual(inv1 - inv0, 1900, (inv0, inv1))
        self.assertLessEqual(m1["active_units"], m0["active_units"] + 4, (m0, m1))
        self.assertLessEqual(m1["live_syms"], m0["live_syms"] + 4, (m0, m1))
        self.assertLessEqual(m1["tracked_functions"], m0["tracked_functions"] + 4, (m0, m1))
        self.assertGreaterEqual(m1["reclaimed_units"] - m0["reclaimed_units"], 1900, (m0, m1))
        v1 = maps_stats()
        if v0 is not None and v1 is not None:
            self.assertEqual(v1[1], 0, f"forbidden RWX mapping detected: {v1}")
            self.assertLessEqual(v1[0] - v0[0], 64, f"VMA leak over 2000 cycles: {v0} -> {v1}")

    def test_sigalrm_faulthandler_unwind(self) -> None:
        """SIGALRM + faulthandler.dump_traceback unwinds cleanly inside a native JIT loop."""
        def unwind_spin(n: int, bias: int) -> int:
            acc = bias
            for i in range(n):
                acc += i ^ 7
            return acc

        self.assertEqual(unwind_spin(32, 3), 3 + sum(i ^ 7 for i in range(32)))
        self.assertEqual(unwind_spin(32, 3), 3 + sum(i ^ 7 for i in range(32)))
        assert_native_witness(self, _V16.inspect(unwind_spin), min_calls=1, label="unwind_spin")

        n_iters = 4_000_000
        bias_val = 123456
        with _V16.disabled():
            expected = unwind_spin(n_iters, bias_val)
        rc0 = sys.getrefcount(bias_val)
        r_fd, w_fd = os.pipe()
        fired = [0]
        prev = signal.getsignal(signal.SIGALRM)
        try:
            def on_alrm(_signum: int, _frame: Any) -> None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                fired[0] += 1
                faulthandler.dump_traceback(file=w_fd, all_threads=False)

            signal.signal(signal.SIGALRM, on_alrm)
            pre_sig: dict[str, Any] | None = None
            post_sig: dict[str, Any] | None = None
            for _ in range(8):
                pre_sig = _V16.inspect(unwind_spin)
                signal.setitimer(signal.ITIMER_REAL, 0.001)
                got = unwind_spin(n_iters, bias_val)
                signal.setitimer(signal.ITIMER_REAL, 0)
                self.assertEqual(got, expected)
                if fired[0] > 0:
                    post_sig = _V16.inspect(unwind_spin)
                    break
            os.close(w_fd)
            w_fd = -1
            tb_text = os.read(r_fd, 65536).decode("utf-8", "replace")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev)
            if w_fd >= 0:
                os.close(w_fd)
            os.close(r_fd)

        self.assertGreater(fired[0], 0, "SIGALRM never fired inside unwind_spin")
        if pre_sig is None or post_sig is None:
            raise AssertionError("missing inspect snapshot for SIGALRM call")
        # SIGALRM trips SafepointPoll inside native code and yields to stock CPython where the handler runs.
        pre_hits = int(pre_sig.get("compile_metrics", {}).get("cutpoint_hits", 0))
        post_hits = int(post_sig.get("compile_metrics", {}).get("cutpoint_hits", 0))
        if post_hits - pre_hits < 1:
            raise AssertionError(f"expected SafepointPoll cutpoint delta >= 1: {pre_sig} -> {post_sig}")
        fb_delta = post_sig["stock_fallbacks"] - pre_sig["stock_fallbacks"]
        deopt_delta = post_sig["deopt_exits"] - pre_sig["deopt_exits"]
        if fb_delta < 1 or deopt_delta != 0:
            raise AssertionError(
                f"expected safepoint fallback delta >= 1 and deopt delta == 0 on SIGALRM call: "
                f"fb={fb_delta} deopt={deopt_delta} {pre_sig} -> {post_sig}"
            )
        self.assertEqual(sys.getrefcount(bias_val), rc0)
        self.assertIn("unwind_spin", tb_text, tb_text)

    def test_legal_lifecycle_transitions(self) -> None:
        """Legal state transitions across fuel, byte budget, disable/enable, and finalization."""
        # 1. Fuel=0 keeps candidate on stock; clearing fuel recovers native execution.
        _V16.debug.set_compile_fuel(0)
        try:
            def fuel_target(a: int, b: int) -> int:
                return a * 3 + b

            for _ in range(3):
                self.assertEqual(fuel_target(4, 5), 17)
            fuel_info = _V16.inspect(fuel_target)
            self.assertIs(fuel_info["compiled"], False, fuel_info)
            self.assertEqual(fuel_info["native_ok_returns"], 0, fuel_info)
        finally:
            _V16.debug.set_compile_fuel(None)
        before_fuel = _V16.inspect(fuel_target)
        for _ in range(3):
            self.assertEqual(fuel_target(4, 5), 17)
        assert_counter_deltas(
            self,
            before_fuel,
            _V16.inspect(fuel_target),
            native_ok_returns=3,
            stock_fallbacks=0,
            deopt_exits=0,
            label="fuel recovery",
        )

        # 2. Max code bytes=0 keeps candidate on stock; clearing budget recovers native execution.
        _V16.debug.set_max_code_bytes(0)
        try:
            def budget_target(a: int, b: int) -> int:
                return a * 5 - b

            for _ in range(3):
                self.assertEqual(budget_target(4, 3), 17)
            budget_info = _V16.inspect(budget_target)
            self.assertIs(budget_info["compiled"], False, budget_info)
            self.assertEqual(budget_info["native_ok_returns"], 0, budget_info)
        finally:
            _V16.debug.set_max_code_bytes(None)
        before_budget = _V16.inspect(budget_target)
        for _ in range(3):
            self.assertEqual(budget_target(4, 3), 17)
        assert_counter_deltas(
            self,
            before_budget,
            _V16.inspect(budget_target),
            native_ok_returns=3,
            stock_fallbacks=0,
            deopt_exits=0,
            label="budget recovery",
        )

        # 3. Single-protocol hostile objects drive trigger -> callback -> effect -> recovery.
        events: list[str] = []

        class _TrapIndex:
            def __init__(self, v: int) -> None:
                self.v = v

            def __index__(self) -> int:
                events.append("idx")
                return self.v

        class _TrapBool:
            def __init__(self, v: bool) -> None:
                self.v = v

            def __bool__(self) -> bool:
                events.append("bool")
                return self.v

        class _TrapAdd:
            def __init__(self, v: int) -> None:
                self.v = v

            def __add__(self, other: object) -> int:
                events.append("add")
                return self.v + (int(other) if isinstance(other, int) else 0)

        def trap_fn(a: Any, b: Any) -> Any:
            return (a + b) if b else 0

        for _ in range(3):
            self.assertEqual(trap_fn(3, 4), 7)
        with _V16.disabled():
            exp_trap = trap_fn(_TrapAdd(5), _TrapBool(True))
        got_trap = trap_fn(_TrapAdd(5), _TrapBool(True))
        self.assertEqual(got_trap, exp_trap)
        self.assertEqual(events.count("add"), 2)
        self.assertEqual(events.count("bool"), 2)
        self.assertEqual([10, 20, 30][_TrapIndex(1)], 20)
        # Zero-API-call hot recovery interval.
        before_st = _V16.inspect(trap_fn)
        self.assertEqual(trap_fn(6, 7), 13)
        self.assertEqual(trap_fn(8, 9), 17)
        assert_counter_deltas(
            self,
            before_st,
            _V16.inspect(trap_fn),
            native_ok_returns=2,
            stock_fallbacks=0,
            deopt_exits=0,
            label="trap_fn recovery",
        )

        # 4. Isolated subprocess invoking a compiled function inside __del__ during shutdown.
        py_dir = os.path.dirname(os.path.dirname(os.path.abspath(_V16.__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = py_dir

        def _assert_no_assert_calls(src: str) -> None:
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Assert) and any(isinstance(sub, ast.Call) for sub in ast.walk(node.test)):
                    raise AssertionError(f"subprocess script hides call inside assert: line {node.lineno}")

        def _shutdown_script(expected_final: int) -> str:
            return (
                "import v16\n"
                "v16.enable(warmup=1)\n"
                "def fin_hot(x):\n"
                "    return x * 2 + 1\n"
                "for _ in range(3):\n"
                "    got = fin_hot(4)\n"
                "    if got != 9:\n"
                "        raise SystemExit(f'warmup mismatch: fin_hot(4) returned {got!r}, expected 9')\n"
                "info = v16.inspect(fin_hot)\n"
                "if not (info['compiled'] is True and info['native_ok_returns'] > 0 "
                "and info['stock_fallbacks'] == 0 and info['deopt_exits'] == 0):\n"
                "    raise SystemExit(f'bad witness: {info!r}')\n"
                "class _Fin:\n"
                "    def __del__(self):\n"
                "        got = fin_hot(7)\n"
                f"        if got != {expected_final}:\n"
                f"            raise SystemExit(f'shutdown mismatch: fin_hot(7) returned {{got!r}}, expected {expected_final}')\n"
                "        print('FIN_OK')\n"
                "_f = _Fin()\n"
            )

        script = _shutdown_script(15)
        _assert_no_assert_calls(script)
        with self.assertRaises(AssertionError):
            _assert_no_assert_calls("def _f():\n    assert renamed_fn(7) == 15\n")
        cp = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30)
        diag = f"stdout={cp.stdout!r} stderr={cp.stderr!r}"
        self.assertEqual(cp.returncode, 0, diag)
        self.assertEqual(cp.stdout.strip(), "FIN_OK", diag)
        self.assertEqual(cp.stderr, "", diag)
        def _check_mismatch(rc: int, out: str, err: str) -> None:
            bad_diag = f"rc={rc} stdout={out!r} stderr={err!r}"
            self.assertEqual(rc, 0, bad_diag)
            self.assertNotIn("FIN_OK", out, bad_diag)
            self.assertIn("fin_hot(7) returned 15, expected 16", err, bad_diag)

        bad_script = _shutdown_script(16)
        _assert_no_assert_calls(bad_script)
        bad_cp = subprocess.run([sys.executable, "-O", "-c", bad_script], env=env, capture_output=True, text=True, timeout=30)
        _check_mismatch(bad_cp.returncode, bad_cp.stdout, bad_cp.stderr)
        with self.assertRaises(AssertionError):
            _check_mismatch(-6, bad_cp.stdout, bad_cp.stderr)

    def test_smr_mid_call_disable_no_uaf(self) -> None:
        """Invalidating and disabling mid-call via SIGALRM must not UAF live code.

        On GIL-enabled builds SIGALRM runs at eval-breaker boundaries rather than inside
        a C call; concurrent free-threaded reclamation is covered by test_315t_races.
        """
        self.assertTrue(
            hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"),
            "SIGALRM/setitimer unavailable",
        )
        _V16.enable(warmup=1)
        ns: dict[str, Any] = {"BIAS": 7}
        exec(
            "def live_spin(n, bias):\n"
            "    b = BIAS\n"
            "    acc = bias\n"
            "    for i in range(n):\n"
            "        acc += (i ^ 3) + b\n"
            "    return acc\n",
            ns,
        )
        live_spin = ns["live_spin"]
        self.assertEqual(live_spin(16, 5), 5 + sum((i ^ 3) + 7 for i in range(16)))
        self.assertEqual(live_spin(16, 5), 5 + sum((i ^ 3) + 7 for i in range(16)))
        assert_native_witness(self, _V16.inspect(live_spin), min_calls=2)
        inv_before = _V16.stats()["watcher_invalidations"]
        n_iters = 4_000_000
        with _V16.disabled():
            want = live_spin(n_iters, 5)
        live_spin_ref = live_spin
        orig_code = live_spin.__code__
        fired = [0]
        hits: list[tuple[bool, int]] = []
        cuts_before = [0]
        prev = signal.getsignal(signal.SIGALRM)

        def on_alrm(_signum: int, frame: Any) -> None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            fired[0] += 1
            mid = _V16.inspect(live_spin_ref)
            hits.append((frame.f_code is orig_code, mid["compile_metrics"]["cutpoint_hits"] - cuts_before[0]))
            fn_obj = ns.pop("live_spin", None)
            if fn_obj is not None:
                # Mutating __defaults__ fires FUNC_EV_INVALIDATE -> retires PublishedSpec.
                fn_obj.__defaults__ = (5,)
            _V16.disable()
            gc.collect()

        signal.signal(signal.SIGALRM, on_alrm)
        try:
            attempt_before: dict[str, Any] | None = None
            attempt_after: dict[str, Any] | None = None
            for attempt in range(8):
                attempt_before = _V16.inspect(live_spin)
                cuts_before[0] = attempt_before["compile_metrics"]["cutpoint_hits"]
                signal.setitimer(signal.ITIMER_REAL, 0.001)
                got = live_spin(n_iters, 5)
                signal.setitimer(signal.ITIMER_REAL, 0)
                attempt_after = _V16.inspect(live_spin)
                self.assertEqual(
                    got,
                    want,
                    f"attempt={attempt} n_iters={n_iters}: got={got!r} want={want!r}",
                )
                if fired[0] > 0:
                    break
            self.assertGreater(fired[0], 0, "SIGALRM never fired mid-call during SMR teardown")
            self.assertEqual(hits, [(True, 1)], f"expected native safepoint hit on live_spin: {hits!r}")
            assert attempt_before is not None and attempt_after is not None
            assert_counter_deltas(
                self,
                attempt_before,
                attempt_after,
                native_ok_returns=0,
                stock_fallbacks=1,
                deopt_exits=0,
            )
            self.assertGreater(_V16.stats()["watcher_invalidations"], inv_before)
            del live_spin, live_spin_ref
            _V16.disable()
            gc.collect()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev)


if __name__ == "__main__":
    unittest.main()
