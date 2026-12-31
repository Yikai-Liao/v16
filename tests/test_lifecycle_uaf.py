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
import unittest
from typing import Any


def _load_v16() -> Any:
    name = os.environ.get("V16_MODULE", "").strip()
    if name:
        return importlib.import_module(name)
    return importlib.import_module("v16")


_V16 = _load_v16()


def _format_ephem_l1_failure(observed: list[tuple[int, tuple[int, int, int]]]) -> str:
    expected = (1, 1, 1)
    collisions = [(it, tri) for it, tri in observed if tri[0] == 1 and tri != expected]
    absent = [(it, tri) for it, tri in observed if tri[0] != 1]
    if collisions and not absent:
        last_it, last_tri = collisions[-1]
        return (
            f"all {len(observed)} ephemeral L1 probes collided with siblings before refill; "
            f"iter={last_it} observed (ephem, hot_keep, victim)={last_tri} != {expected}"
        )
    if absent and not collisions:
        last_it, last_tri = absent[-1]
        return (
            f"no ephemeral function established an L1 slot across {len(observed)} probes; "
            f"iter={last_it} observed (ephem, hot_keep, victim)={last_tri} != {expected}"
        )
    return (
        f"no probe achieved coexistence (ephem, hot_keep, victim)={expected} across {len(observed)} attempts; "
        f"ephem_absent={len(absent)} (last={absent[-1] if absent else None}), "
        f"sibling_collisions={len(collisions)} (last={collisions[-1] if collisions else None})"
    )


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

    def test_ephemeral_fn_gc_preserves_sibling_hot(self) -> None:
        from _witness import assert_native_witness

        def hot_keep(a: int, b: int) -> int:
            return (a * 3) ^ (b + 7)

        def victim(x: int) -> int:
            return x + 5

        for _ in range(4):
            self.assertEqual(hot_keep(11, 4), 42, "initial hot_keep mismatch")
            self.assertEqual(victim(10), 15, "initial victim mismatch")
        raw_mod = getattr(_V16, "_v16", _V16)
        has_l1 = not bool(raw_mod.abi_layout()["is_free_threaded"])
        keep_pool = []
        for _ in range(32):
            if not has_l1 or (
                _V16.inspect(hot_keep)["hot_slots"] == 1
                and _V16.inspect(victim)["hot_slots"] == 1
            ):
                break
            keep_pool.append(hot_keep)
            ns_alt: dict[str, Any] = {}
            exec("def hot_keep_cand(a: int, b: int) -> int:\n    return (a * 3) ^ (b + 7)\n", ns_alt)
            hot_keep = ns_alt["hot_keep_cand"]
            for _ in range(4):
                self.assertEqual(hot_keep(11, 4), 42)
                self.assertEqual(victim(10), 15)
        pre = _V16.inspect(hot_keep)
        assert_native_witness(self, pre, min_calls=1, label="hot_keep_pre")
        if has_l1:
            self.assertEqual(pre["hot_slots"], 1, f"hot_keep missing L1 slot: {pre}")
            self.assertEqual(_V16.inspect(victim)["hot_slots"], 1, "victim missing L1 slot")
        ok0 = pre["native_ok_returns"]

        diag_collide = _format_ephem_l1_failure([(0, (1, 0, 1)), (1, (1, 0, 1))])
        diag_absent = _format_ephem_l1_failure([(0, (0, 1, 1)), (1, (0, 1, 1))])
        self.assertNotEqual(diag_collide, diag_absent)
        self.assertIn("collided with siblings", diag_collide)
        self.assertIn("iter=1 observed (ephem, hot_keep, victim)=(1, 0, 1) != (1, 1, 1)", diag_collide)
        self.assertIn("no ephemeral function established an L1 slot", diag_absent)
        self.assertIn("iter=1 observed (ephem, hot_keep, victim)=(0, 1, 1) != (1, 1, 1)", diag_absent)

        # 1. Create plain L1-resident ephemeral functions, destroy via GC, and check sibling BEFORE any re-call.
        saw_ephem_hot = False
        observed_probes: list[tuple[int, tuple[int, int, int]]] = []
        for j in range(64):
            ns_ephem: dict[str, Any] = {}
            exec(f"def ephem_plain(y: int) -> int:\n    return y + {j}\n", ns_ephem)
            ephem = ns_ephem["ephem_plain"]
            for _ in range(4):
                self.assertEqual(ephem(1), j + 1, f"ephem({j}) mismatch")
            if has_l1:
                tri = (
                    _V16.inspect(ephem)["hot_slots"],
                    _V16.inspect(hot_keep)["hot_slots"],
                    _V16.inspect(victim)["hot_slots"],
                )
                observed_probes.append((j, tri))
                if tri == (1, 1, 1):
                    saw_ephem_hot = True
                elif tri[0] == 1:
                    # Rare 1/256 direct-mapped slot collision with ephem: refill hot_keep/victim and continue.
                    for _ in range(2):
                        self.assertEqual(hot_keep(11, 4), 42)
                        self.assertEqual(victim(10), 15)
            ns_ephem.clear()
            del ephem
        gc.collect()
        if has_l1:
            self.assertTrue(saw_ephem_hot, _format_ephem_l1_failure(observed_probes))
            self.assertEqual(
                _V16.inspect(hot_keep)["hot_slots"],
                1,
                "ephemeral function GC flushed sibling L1 slot before re-invocation",
            )

        # 2. Nested verification retains hook; _end_verify teardown while enabled evicts only target.
        t_outer = raw_mod._begin_verify(hot_keep)
        t_inner = raw_mod._begin_verify(hot_keep)
        raw_mod._end_verify(hot_keep, t_inner)
        if has_l1:
            self.assertEqual(_V16.inspect(hot_keep)["hot_slots"], 1, "nested _end_verify evicted active sibling")
        raw_mod._end_verify(hot_keep, t_outer)

        def uncomp_verify_fn(v: int = 1) -> int:
            return v + 1

        tok_uncomp = raw_mod._begin_verify(uncomp_verify_fn)
        self.assertEqual(uncomp_verify_fn(4), 5)
        raw_mod._end_verify(uncomp_verify_fn, tok_uncomp)
        if has_l1:
            self.assertEqual(
                _V16.inspect(hot_keep)["hot_slots"],
                1,
                "_end_verify non-hook restore flushed sibling L1 slot before re-invocation",
            )
        ok0 = _V16.inspect(hot_keep)["native_ok_returns"]

        # 3. Mutate victim.__code__ (FUNC_EV_INVALIDATE); check sibling BEFORE any re-call.
        def replacement(x: int) -> int:
            return x * 9

        victim.__code__ = replacement.__code__
        if has_l1:
            self.assertEqual(_V16.inspect(victim)["hot_slots"], 0, "victim L1 slot not evicted")
            self.assertEqual(
                _V16.inspect(hot_keep)["hot_slots"],
                1,
                "sibling L1 slot flushed before any re-invocation (global bump regression)",
            )
        self.assertEqual(victim(10), 90, "invalidated victim ran stale native slot")

        for _ in range(8):
            self.assertEqual(hot_keep(11, 4), 42, "post-evict hot_keep mismatch")
        post = _V16.inspect(hot_keep)
        assert_native_witness(self, post, min_calls=ok0 + 8, label="hot_keep_post")
        self.assertEqual(post["stock_fallbacks"], 0, f"unexpected fallback on sibling: {post}")
        self.assertEqual(post["deopt_exits"], 0, f"unexpected deopt on sibling: {post}")

    @staticmethod
    def _verify_prebox_recursion_sweep(run_at_depth: Any, max_depth: int = 130) -> int:
        expected_marker = "while resuming JIT frame"
        last_exc = "none"
        for target_d in range(1, max_depth + 1):
            try:
                run_at_depth(target_d)
            except ValueError as exc:
                last_exc = f"{type(exc).__name__}({exc})"
                continue
            except RecursionError as exc:
                actual = f"{type(exc).__name__}({exc})"
                if expected_marker not in str(exc):
                    raise AssertionError(
                        f"recursion guard mismatch at depth={target_d}: "
                        f"expected marker {expected_marker!r}, got {actual}"
                    ) from None
                return target_d
            except BaseException as exc:
                raise AssertionError(
                    f"unexpected exception at depth={target_d}: "
                    f"expected RecursionError({expected_marker!r}), got {type(exc).__name__}({exc})"
                ) from None
        raise AssertionError(
            f"exhausted depths 1..{max_depth} without hitting RecursionError({expected_marker!r}); "
            f"last={last_exc}"
        )

    def test_resume_frame_recursion_limit_raises(self) -> None:
        import dis

        # Self-test recursion sweep diagnostics on wrong recursion message and all-boxing-error sweep.
        with self.assertRaises(AssertionError) as wrong_msg_cm:
            self._verify_prebox_recursion_sweep(
                lambda d: (_ for _ in ()).throw(RecursionError("plain python recursion limit"))
                if d == 7
                else (_ for _ in ()).throw(ValueError("range() arg 3 must not be zero")),
                max_depth=10,
            )
        diag_wrong = str(wrong_msg_cm.exception)
        self.assertIn("depth=7", diag_wrong)
        self.assertIn("while resuming JIT frame", diag_wrong)
        self.assertIn("plain python recursion limit", diag_wrong)

        with self.assertRaises(AssertionError) as exhausted_cm:
            self._verify_prebox_recursion_sweep(
                lambda _d: (_ for _ in ()).throw(ValueError("range() arg 3 must not be zero")),
                max_depth=5,
            )
        diag_exhaust = str(exhausted_cm.exception)
        self.assertIn("1..5", diag_exhaust)
        self.assertIn("while resuming JIT frame", diag_exhaust)
        self.assertIn("ValueError(range() arg 3 must not be zero)", diag_exhaust)

        raw_mod = getattr(_V16, "_v16", _V16)

        def bounce(depth: int, marker: list[int]) -> int:
            marker.append(depth)
            if depth <= 0:
                return len(marker)
            return resume_step(depth - 1, marker)

        pc = next(
            i.offset // 2
            for i in dis.get_instructions(bounce)
            if i.opname != "RESUME" and i.offset > 0
        )

        def resume_step(d: int, m: list[int]) -> int:
            return int(
                raw_mod._test_resume_frame(
                    bounce,
                    pc,
                    [
                        (raw_mod.DEOPT_I64, d, 0, 0, None),
                        (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, m),
                    ],
                    [],
                )
            )

        marker: list[int] = []
        gc.collect()
        rc_before = sys.getrefcount(marker)
        self.assertEqual(resume_step(3, marker), 4, f"shallow resume mismatch: {marker}")
        marker.clear()

        def loop_box_probe(n: int) -> int:
            acc = 0
            for k in range(n):
                acc += k
            return acc

        for_pc = next(
            i.offset // 2 for i in dis.get_instructions(loop_box_probe) if i.opname == "FOR_ITER"
        )
        load_global_end = next(
            i.offset // 2 + 1
            for i in dis.get_instructions(loop_box_probe)
            if i.opname == "LOAD_GLOBAL"
        )
        with self.assertRaises(ValueError, msg="mid-CACHE offset not rejected"):
            raw_mod._test_resume_frame(
                loop_box_probe, load_global_end, [(raw_mod.DEOPT_I64, 4, 0, 0, None)], []
            )
        with self.assertRaises(ValueError, msg="non-iterator stack at FOR_ITER not rejected"):
            raw_mod._test_resume_frame(
                loop_box_probe,
                for_pc,
                [(raw_mod.DEOPT_I64, 4, 0, 0, None), (raw_mod.DEOPT_I64, 0, 0, 0, None)],
                [(raw_mod.DEOPT_I64, 1, 0, 0, None), (raw_mod.DEOPT_I64, 2, 0, 0, None)],
            )
        with self.assertRaises(ValueError, msg="NULL local feeding LOAD_FAST not rejected"):
            raw_mod._test_resume_frame(
                bounce,
                pc,
                [(raw_mod.DEOPT_NULL, 0, 0, 0, None), (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, marker)],
                [],
            )

        def exhaust_until_prebox_guard() -> None:
            raw_mod._test_resume_frame(
                loop_box_probe,
                for_pc,
                [
                    (raw_mod.DEOPT_I64, 4, 0, 0, None),
                    (raw_mod.DEOPT_I64, 0, 0, 0, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, marker),
                ],
                [(raw_mod.DEOPT_RANGE_ITER, 0, 4, 0, None)],
            )

        old_limit = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(120)

            def trigger_at_zero(d: int) -> None:
                if d <= 0:
                    exhaust_until_prebox_guard()
                    return
                trigger_at_zero(d - 1)

            hit_depth = self._verify_prebox_recursion_sweep(trigger_at_zero, max_depth=130)
            self.assertGreater(hit_depth, 0)
            with self.assertRaises(RecursionError, msg="deep mid-frame resume bypassed limit"):
                resume_step(5_000, marker)
        finally:
            sys.setrecursionlimit(old_limit)
        marker.clear()
        gc.collect()
        self.assertEqual(
            sys.getrefcount(marker),
            rc_before,
            f"borrowed local leaked across RecursionError unwind: {rc_before} -> {sys.getrefcount(marker)}",
        )

        # Exercise stack-slab (32) and heap-slab (33, 36) normal resume, invalid-tag rejection,
        # and Phase-2 range(step=0) boxing error cleanup after borrowed references are pinned.
        for n_slots in (32, 33, 36):
            with self.subTest(n_slots=n_slots):
                ns_wide: dict[str, Any] = {}
                last_idx = n_slots - 1
                arg_list = ", ".join(f"x{k}" for k in range(n_slots))
                sum_expr = " + ".join(f"x{k}" for k in range(n_slots - 2))
                exec(
                    f"def wide_resume({arg_list}):\n"
                    f"    x{last_idx}.append({sum_expr})\n"
                    f"    return x{last_idx}[-1]\n",
                    ns_wide,
                )
                wide_fn = ns_wide["wide_resume"]
                wide_pc = next(
                    i.offset // 2
                    for i in dis.get_instructions(wide_fn)
                    if i.opname != "RESUME" and i.offset > 0
                )
                marker.clear()
                ok_slots = (
                    [(raw_mod.DEOPT_I64, k + 1, 0, 0, None) for k in range(n_slots - 2)]
                    + [(raw_mod.DEOPT_I64, 0, 0, 0, None)]
                    + [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, marker)]
                )
                exp_sum = (n_slots - 2) * (n_slots - 1) // 2
                self.assertEqual(
                    raw_mod._test_resume_frame(wide_fn, wide_pc, ok_slots, []),
                    exp_sum,
                    f"wide {n_slots}-slot slab resume mismatch",
                )
                phase2_fail_slots = list(ok_slots)
                phase2_fail_slots[n_slots - 2] = (raw_mod.DEOPT_RANGE_ITER, 0, 5, 0, None)
                with self.assertRaisesRegex(
                    ValueError,
                    r"range\(\) arg 3 must not be zero",
                    msg=f"n_slots={n_slots}: Phase-2 step=0 error not raised",
                ):
                    raw_mod._test_resume_frame(wide_fn, wide_pc, phase2_fail_slots, [])
                if n_slots == 36:
                    bad_tag_slots = list(ok_slots)
                    bad_tag_slots[34] = (255, 0, 0, 0, None)
                    with self.assertRaises(
                        ValueError, msg=f"n_slots={n_slots}: invalid tag not rejected"
                    ):
                        raw_mod._test_resume_frame(wide_fn, wide_pc, bad_tag_slots, [])
                    del bad_tag_slots
                del ok_slots, phase2_fail_slots
                marker.clear()
                gc.collect()
                self.assertEqual(
                    sys.getrefcount(marker),
                    rc_before,
                    f"borrowed local leaked on {n_slots}-slot Phase-2 boxing failure: "
                    f"{rc_before} -> {sys.getrefcount(marker)}",
                )

    def test_resume_plain_call_sentinel(self) -> None:
        import dis

        raw_mod = getattr(_V16, "_v16", _V16)

        def call0() -> int:
            return int()

        def call1(x: int) -> int:
            return abs(x)

        def call2(a: int, b: int) -> tuple[int, int]:
            return divmod(a, b)

        c0_pc = next(i.offset // 2 for i in dis.get_instructions(call0) if i.opname == "CALL")
        c1_pc = next(i.offset // 2 for i in dis.get_instructions(call1) if i.opname == "CALL")
        c2_pc = next(i.offset // 2 for i in dis.get_instructions(call2) if i.opname == "CALL")

        self.assertEqual(
            raw_mod._test_resume_frame(
                call0,
                c0_pc,
                [],
                [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, int), (raw_mod.DEOPT_NULL, 0, 0, 0, None)],
            ),
            call0(),
        )
        self.assertEqual(
            raw_mod._test_resume_frame(
                call1,
                c1_pc,
                [(raw_mod.DEOPT_I64, -3, 0, 0, None)],
                [
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, abs),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_I64, -3, 0, 0, None),
                ],
            ),
            3,
        )
        self.assertEqual(
            raw_mod._test_resume_frame(
                call2,
                c2_pc,
                [(raw_mod.DEOPT_I64, 17, 0, 0, None), (raw_mod.DEOPT_I64, 5, 0, 0, None)],
                [
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, divmod),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_I64, 17, 0, 0, None),
                    (raw_mod.DEOPT_I64, 5, 0, 0, None),
                ],
            ),
            call2(17, 5),
        )
        # Sentinel moved into an ordinary argument or arithmetic operand must still raise ValueError.
        with self.assertRaises(ValueError):
            raw_mod._test_resume_frame(
                call1,
                c1_pc,
                [(raw_mod.DEOPT_I64, -3, 0, 0, None)],
                [
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, abs),
                    (raw_mod.DEOPT_I64, -3, 0, 0, None),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                ],
            )

        def add_op(a: int, b: int) -> int:
            return a + b

        bin_pc = next(i.offset // 2 for i in dis.get_instructions(add_op) if i.opname == "BINARY_OP")
        with self.assertRaises(ValueError):
            raw_mod._test_resume_frame(
                add_op,
                bin_pc,
                [(raw_mod.DEOPT_I64, 1, 0, 0, None), (raw_mod.DEOPT_I64, 2, 0, 0, None)],
                [(raw_mod.DEOPT_NULL, 0, 0, 0, None), (raw_mod.DEOPT_I64, 2, 0, 0, None)],
            )

    def test_resume_checked_local_and_calls(self) -> None:
        import dis
        import struct

        raw_mod = getattr(_V16, "_v16", _V16)

        def cond_assign(flag: bool) -> int:
            if flag:
                x = 7
            return x

        cond_entry_pc = next(
            i.offset // 2 for i in dis.get_instructions(cond_assign) if i.opname == "RESUME"
        )
        cond_chk_pc = next(
            i.offset // 2 for i in dis.get_instructions(cond_assign) if i.opname == "LOAD_FAST_CHECK"
        )
        _V16.disable()
        try:
            stock_true = cond_assign(True)
            with self.assertRaises(UnboundLocalError):
                cond_assign(False)
        finally:
            _V16.enable(warmup=1)
        self.assertEqual(
            raw_mod._test_resume_frame(
                cond_assign,
                cond_entry_pc,
                [(raw_mod.DEOPT_BOOL, 1, 0, 0, None), (raw_mod.DEOPT_NULL, 0, 0, 0, None)],
                [],
            ),
            stock_true,
        )
        with self.assertRaises(UnboundLocalError):
            raw_mod._test_resume_frame(
                cond_assign,
                cond_entry_pc,
                [(raw_mod.DEOPT_BOOL, 0, 0, 0, None), (raw_mod.DEOPT_NULL, 0, 0, 0, None)],
                [],
            )
        self.assertEqual(
            raw_mod._test_resume_frame(
                cond_assign,
                cond_chk_pc,
                [(raw_mod.DEOPT_BOOL, 1, 0, 0, None), (raw_mod.DEOPT_I64, 7, 0, 0, None)],
                [],
            ),
            stock_true,
        )
        with self.assertRaises(UnboundLocalError):
            raw_mod._test_resume_frame(
                cond_assign,
                cond_chk_pc,
                [(raw_mod.DEOPT_BOOL, 0, 0, 0, None), (raw_mod.DEOPT_NULL, 0, 0, 0, None)],
                [],
            )

        def unchecked_sum(a: int, b: int) -> int:
            return a + b

        unchk_entry_pc = next(
            i.offset // 2 for i in dis.get_instructions(unchecked_sum) if i.opname == "RESUME"
        )
        with self.assertRaises(ValueError):
            raw_mod._test_resume_frame(
                unchecked_sum,
                unchk_entry_pc,
                [(raw_mod.DEOPT_I64, 1, 0, 0, None), (raw_mod.DEOPT_NULL, 0, 0, 0, None)],
                [],
            )

        def append_item(xs: list[int]) -> Any:
            return xs.append(7)

        meth_call_pc = next(
            i.offset // 2 for i in dis.get_instructions(append_item) if i.opname == "CALL"
        )
        stock_buf = [10]
        _V16.disable()
        try:
            stock_meth_ret = append_item(stock_buf)
        finally:
            _V16.enable(warmup=1)
        self.assertEqual(stock_buf, [10, 7])

        recv_buf = [10]
        self.assertIs(
            raw_mod._test_resume_frame(
                append_item,
                meth_call_pc,
                [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, recv_buf)],
                [
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, list.append),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, recv_buf),
                    (raw_mod.DEOPT_I64, 7, 0, 0, None),
                ],
            ),
            stock_meth_ret,
        )
        self.assertEqual(recv_buf, [10, 7])

        bound_buf = [10]
        self.assertIs(
            raw_mod._test_resume_frame(
                append_item,
                meth_call_pc,
                [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, bound_buf)],
                [
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, bound_buf.append),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_I64, 7, 0, 0, None),
                ],
            ),
            stock_meth_ret,
        )
        self.assertEqual(bound_buf, [10, 7])

        with self.assertRaises(ValueError):
            raw_mod._test_resume_frame(
                append_item,
                meth_call_pc,
                [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, recv_buf)],
                [
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, list.append),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, recv_buf),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                ],
            )
        self.assertEqual(recv_buf, [10, 7])

        kw_hits = 0

        def _kw_helper(base: int, *, scale: int = 1, bias: int = 0) -> int:
            nonlocal kw_hits
            kw_hits += 1
            return base * scale + bias

        def pos_after(x: int, y: int) -> tuple[int, int]:
            return divmod(x, y)

        def kw_round(x: float) -> float:
            return round(x, ndigits=1)

        def kw_multi(x: int) -> int:
            return _kw_helper(x, scale=3, bias=4)

        pos_ret_pc = next(
            i.offset // 2 for i in dis.get_instructions(pos_after) if i.opname == "RETURN_VALUE"
        )
        kw1_call_pc = next(
            i.offset // 2 for i in dis.get_instructions(kw_round) if i.opname == "CALL_KW"
        )
        kw1_ret_pc = next(
            i.offset // 2 for i in dis.get_instructions(kw_round) if i.opname == "RETURN_VALUE"
        )
        kw3_ret_pc = next(
            i.offset // 2 for i in dis.get_instructions(kw_multi) if i.opname == "RETURN_VALUE"
        )

        _V16.disable()
        try:
            exp_pos = pos_after(17, 5)
            exp_kw1 = kw_round(1.25)
            exp_kw3 = kw_multi(10)
        finally:
            _V16.enable(warmup=1)
        kw_hits = 0

        self.assertEqual(
            raw_mod._test_resume_frame(
                pos_after,
                pos_ret_pc,
                [(raw_mod.DEOPT_I64, 17, 0, 0, None), (raw_mod.DEOPT_I64, 5, 0, 0, None)],
                [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, exp_pos)],
            ),
            exp_pos,
        )
        self.assertEqual(
            raw_mod._test_resume_frame(
                kw_round,
                kw1_ret_pc,
                [(raw_mod.DEOPT_F64, 0, 0, 0, None)],
                [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, exp_kw1)],
            ),
            exp_kw1,
        )
        self.assertEqual(
            raw_mod._test_resume_frame(
                kw_multi,
                kw3_ret_pc,
                [(raw_mod.DEOPT_I64, 10, 0, 0, None)],
                [(raw_mod.DEOPT_I64, exp_kw3, 0, 0, None)],
            ),
            exp_kw3,
        )
        self.assertEqual(kw_hits, 0, "completed keyword call replayed on RETURN_VALUE resume")

        kwnames_ndigits = ("ndigits",)
        x_bits = struct.unpack("<q", struct.pack("<d", 1.25))[0]
        self.assertEqual(
            raw_mod._test_resume_frame(
                kw_round,
                kw1_call_pc,
                [(raw_mod.DEOPT_F64, x_bits, 0, 0, None)],
                [
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, round),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_F64, x_bits, 0, 0, None),
                    (raw_mod.DEOPT_I64, 1, 0, 0, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, kwnames_ndigits),
                ],
            ),
            exp_kw1,
        )
        for bad_kw_slot in (
            (raw_mod.DEOPT_I64, 1, 0, 0, None),
            (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, ["ndigits"]),
            (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, ()),
            (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, (123,)),
            (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, ("a", "b", "c")),
            (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, ("ndigits", "ndigits")),
        ):
            with self.assertRaises(ValueError, msg=f"bad kwnames accepted: {bad_kw_slot!r}"):
                raw_mod._test_resume_frame(
                    kw_round,
                    kw1_call_pc,
                    [(raw_mod.DEOPT_F64, x_bits, 0, 0, None)],
                    [
                        (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, round),
                        (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                        (raw_mod.DEOPT_F64, x_bits, 0, 0, None),
                        (raw_mod.DEOPT_I64, 1, 0, 0, None),
                        bad_kw_slot,
                    ],
                )
        with self.assertRaises(ValueError):
            raw_mod._test_resume_frame(
                kw_round,
                kw1_ret_pc,
                [(raw_mod.DEOPT_F64, x_bits, 0, 0, None)],
                [],
            )

        # Synthetic bytecode where CALL_KW kwnames comes from LOAD_FAST (unproven local) or non-tuple LOAD_CONST must fail.
        import types

        kw_insns = list(dis.get_instructions(kw_round))
        lc_insn = next(i for i in kw_insns if i.opname == "LOAD_CONST")
        raw_bc = bytearray(kw_round.__code__.co_code)
        raw_bc[lc_insn.offset] = dis.opmap["LOAD_FAST"]
        raw_bc[lc_insn.offset + 1] = 1
        forged_local_kw_code = kw_round.__code__.replace(
            co_code=bytes(raw_bc),
            co_nlocals=2,
            co_varnames=("x", "kw"),
        )
        forged_local_kw_fn = types.FunctionType(forged_local_kw_code, globals(), "forged_local_kw")
        with self.assertRaises(ValueError):
            raw_mod._test_resume_frame(
                forged_local_kw_fn,
                0,
                [
                    (raw_mod.DEOPT_F64, x_bits, 0, 0, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, ["ndigits"]),
                ],
                [],
            )
        forged_bad_const_code = kw_round.__code__.replace(
            co_consts=tuple(["ndigits"] if c == ("ndigits",) else c for c in kw_round.__code__.co_consts)
        )
        forged_bad_const_fn = types.FunctionType(forged_bad_const_code, globals(), "forged_bad_const")
        with self.assertRaises(ValueError):
            raw_mod._test_resume_frame(
                forged_bad_const_fn,
                0,
                [(raw_mod.DEOPT_F64, x_bits, 0, 0, None)],
                [],
            )

        # Resume directly at CALL_KW inside repeated loops across keyword arities (1-kw and 2-kw).
        def loop_kw1(x: float) -> float:
            for i in range(2):
                x = round(x, ndigits=1)
            return x

        loop_kw2_calls = 0

        def _step_kw2(v: int, *, mul: int, add: int) -> int:
            nonlocal loop_kw2_calls
            loop_kw2_calls += 1
            return v * mul + add

        def loop_kw2(v: int) -> int:
            for i in range(3):
                v = _step_kw2(v, mul=2, add=1)
            return v

        lkw1_pc = next(i.offset // 2 for i in dis.get_instructions(loop_kw1) if i.opname == "CALL_KW")
        lkw2_pc = next(i.offset // 2 for i in dis.get_instructions(loop_kw2) if i.opname == "CALL_KW")
        _V16.disable()
        try:
            exp_lkw1 = loop_kw1(1.25)
            exp_lkw2 = loop_kw2(3)
        finally:
            _V16.enable(warmup=1)
        loop_kw2_calls = 0
        self.assertEqual(
            raw_mod._test_resume_frame(
                loop_kw1,
                lkw1_pc,
                [(raw_mod.DEOPT_F64, x_bits, 0, 0, None), (raw_mod.DEOPT_I64, 0, 0, 0, None)],
                [
                    (raw_mod.DEOPT_RANGE_ITER, 1, 2, 1, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, round),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_F64, x_bits, 0, 0, None),
                    (raw_mod.DEOPT_I64, 1, 0, 0, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, ("ndigits",)),
                ],
            ),
            exp_lkw1,
        )
        self.assertEqual(
            raw_mod._test_resume_frame(
                loop_kw2,
                lkw2_pc,
                [(raw_mod.DEOPT_I64, 3, 0, 0, None), (raw_mod.DEOPT_I64, 0, 0, 0, None)],
                [
                    (raw_mod.DEOPT_RANGE_ITER, 1, 3, 1, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, _step_kw2),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_I64, 3, 0, 0, None),
                    (raw_mod.DEOPT_I64, 2, 0, 0, None),
                    (raw_mod.DEOPT_I64, 1, 0, 0, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, ("mul", "add")),
                ],
            ),
            exp_lkw2,
        )
        self.assertEqual(loop_kw2_calls, 3)
        loop_kw2_calls = 0
        with self.assertRaises(ValueError):
            raw_mod._test_resume_frame(
                loop_kw2,
                lkw2_pc,
                [(raw_mod.DEOPT_I64, 3, 0, 0, None), (raw_mod.DEOPT_I64, 0, 0, 0, None)],
                [
                    (raw_mod.DEOPT_RANGE_ITER, 1, 3, 1, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, _step_kw2),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_I64, 3, 0, 0, None),
                    (raw_mod.DEOPT_I64, 2, 0, 0, None),
                    (raw_mod.DEOPT_I64, 1, 0, 0, None),
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, ["mul", "add"]),
                ],
            )
        self.assertEqual(loop_kw2_calls, 0, "invalid loop CALL_KW kwnames must fail before call runs")

        # Starred unpacking (UNPACK_EX): leading, middle, and trailing stars at entry and RETURN_VALUE.
        unpack_iters = 0

        class _CountingSeq:
            def __init__(self, items: list[int]) -> None:
                self._items = items

            def __iter__(self):
                nonlocal unpack_iters
                unpack_iters += 1
                return iter(self._items)

        def star_trailing(xs: Any) -> tuple[int, list[int]]:
            head, *tail = xs
            return head, tail

        def star_leading(xs: Any) -> tuple[list[int], int]:
            *init, last = xs
            return init, last

        def star_middle(xs: Any) -> tuple[int, list[int], int]:
            first, *mid, last = xs
            return first, mid, last

        for star_fn, sample, post_locals in (
            (star_trailing, [7, 8, 9], [7, [8, 9]]),
            (star_leading, [7, 8, 9], [[7, 8], 9]),
            (star_middle, [7, 8, 9, 10], [7, [8, 9], 10]),
        ):
            with self.subTest(star_fn=star_fn.__name__):
                _V16.disable()
                try:
                    exp_star = star_fn(list(sample))
                finally:
                    _V16.enable(warmup=1)
                st_entry = next(
                    i.offset // 2 for i in dis.get_instructions(star_fn) if i.opname == "RESUME"
                )
                st_ret = next(
                    i.offset // 2 for i in dis.get_instructions(star_fn) if i.opname == "RETURN_VALUE"
                )
                seq_entry = _CountingSeq(list(sample))
                n_extra = len(post_locals)
                self.assertEqual(
                    raw_mod._test_resume_frame(
                        star_fn,
                        st_entry,
                        [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, seq_entry)]
                        + [(raw_mod.DEOPT_NULL, 0, 0, 0, None)] * n_extra,
                        [],
                    ),
                    exp_star,
                )
                unpack_iters = 0
                seq_post = _CountingSeq(list(sample))
                loc_post = [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, seq_post)] + [
                    (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, lv) for lv in post_locals
                ]
                self.assertEqual(
                    raw_mod._test_resume_frame(
                        star_fn,
                        st_ret,
                        loc_post,
                        [(raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, exp_star)],
                    ),
                    exp_star,
                )
                self.assertEqual(unpack_iters, 0, f"{star_fn.__name__} replayed completed unpack")
                with self.assertRaises(ValueError):
                    raw_mod._test_resume_frame(star_fn, st_ret, loc_post, [])

    def test_resume_dynamic_frame_bounds(self) -> None:
        import dis

        raw_mod = getattr(_V16, "_v16", _V16)

        # Verify local counts on both sides of the former 256-local cutoff (256 and 257 params).
        for n_params in (256, 257):
            with self.subTest(n_params=n_params):
                ns_loc: dict[str, Any] = {}
                params = ", ".join(f"p{i}" for i in range(n_params))
                exec(
                    f"def many_params({params}):\n"
                    f"    return p0 + p{n_params - 1}\n",
                    ns_loc,
                )
                fn_loc = ns_loc["many_params"]
                first_load_pc = next(
                    i.offset // 2
                    for i in dis.get_instructions(fn_loc)
                    if i.opname != "RESUME" and i.offset > 0
                )
                py_args = list(range(10, 10 + n_params))
                loc_slots = [(raw_mod.DEOPT_I64, v, 0, 0, None) for v in py_args]
                self.assertEqual(
                    raw_mod._test_resume_frame(fn_loc, first_load_pc, loc_slots, []),
                    fn_loc(*py_args),
                    f"n_params={n_params} resume mismatch",
                )
                missing_first = list(loc_slots)
                missing_first[0] = (raw_mod.DEOPT_NULL, 0, 0, 0, None)
                with self.assertRaises(
                    ValueError, msg=f"n_params={n_params}: missing unchecked p0 accepted"
                ):
                    raw_mod._test_resume_frame(fn_loc, first_load_pc, missing_first, [])
                missing_last = list(loc_slots)
                missing_last[-1] = (raw_mod.DEOPT_NULL, 0, 0, 0, None)
                with self.assertRaises(
                    UnboundLocalError,
                    msg=f"n_params={n_params}: missing checked p{n_params - 1} did not raise UnboundLocalError",
                ):
                    raw_mod._test_resume_frame(fn_loc, first_load_pc, missing_last, [])
                with self.assertRaises(
                    ValueError, msg=f"n_params={n_params}: unexpected stack operand accepted"
                ):
                    raw_mod._test_resume_frame(
                        fn_loc, first_load_pc, loc_slots, [(raw_mod.DEOPT_I64, 1, 0, 0, None)]
                    )

        # Verify code length on both sides of the former 8,192-codeunit cutoff + EXTENDED_ARG.
        for n_stmts in (400, 3000):
            with self.subTest(n_stmts=n_stmts):
                ns_len: dict[str, Any] = {}
                body = "\n".join("    x = x + 1" for _ in range(n_stmts))
                exec(f"def long_chain(x):\n{body}\n    return x\n", ns_len)
                fn_len = ns_len["long_chain"]
                unit_len = len(fn_len.__code__.co_code) // 2
                if n_stmts == 3000:
                    self.assertGreater(unit_len, 8192, f"n_stmts={n_stmts} unit_len={unit_len}")
                entry_pc = next(
                    i.offset // 2 for i in dis.get_instructions(fn_len) if i.opname == "RESUME"
                )
                self.assertEqual(
                    raw_mod._test_resume_frame(
                        fn_len, entry_pc, [(raw_mod.DEOPT_I64, 5, 0, 0, None)], []
                    ),
                    fn_len(5),
                    f"n_stmts={n_stmts} entry resume mismatch",
                )
                # Specialize inline caches via hot execution, then verify mid-cache offset rejection.
                for _ in range(4):
                    self.assertEqual(
                        fn_len(2), 2 + n_stmts, f"n_stmts={n_stmts} hot warmup mismatch"
                    )
                first_bin = next(
                    i.offset // 2 for i in dis.get_instructions(fn_len) if i.opname == "BINARY_OP"
                )
                with self.assertRaises(
                    ValueError,
                    msg=f"n_stmts={n_stmts}: mid-inline-cache pc={first_bin + 1} accepted",
                ):
                    raw_mod._test_resume_frame(
                        fn_len,
                        first_bin + 1,
                        [(raw_mod.DEOPT_I64, 5, 0, 0, None)],
                        [(raw_mod.DEOPT_I64, 5, 0, 0, None), (raw_mod.DEOPT_I64, 1, 0, 0, None)],
                    )

        # Grow chain length and local count together: doubling both must stay linear (never ~4x).
        measured_bytes: list[int] = []
        for n_params, n_stmts in ((129, 750), (258, 1500), (516, 3000)):
            with self.subTest(n_params=n_params, n_stmts=n_stmts):
                ns_scale: dict[str, Any] = {}
                params = ", ".join(f"p{i}" for i in range(n_params))
                body = "\n".join("    p0 = p0 + 1" for _ in range(n_stmts))
                exec(
                    f"def scaled_chain({params}):\n{body}\n    return p0 + p{n_params - 1}\n",
                    ns_scale,
                )
                fn_sc = ns_scale["scaled_chain"]
                sc_entry = next(
                    i.offset // 2 for i in dis.get_instructions(fn_sc) if i.opname == "RESUME"
                )
                sc_slots = [(raw_mod.DEOPT_I64, i + 1, 0, 0, None) for i in range(n_params)]
                self.assertEqual(
                    raw_mod._test_resume_frame(fn_sc, sc_entry, sc_slots, []),
                    1 + n_stmts + n_params,
                    f"scaled ({n_params}, {n_stmts}) resume mismatch",
                )
                measured_bytes.append(raw_mod._test_last_verifier_bytes())
                bad_slots = list(sc_slots)
                bad_slots[0] = (raw_mod.DEOPT_NULL, 0, 0, 0, None)
                with self.assertRaises(
                    ValueError,
                    msg=f"scaled ({n_params}, {n_stmts}): missing unchecked p0 accepted",
                ):
                    raw_mod._test_resume_frame(fn_sc, sc_entry, bad_slots, [])
        self.assertGreater(measured_bytes[0], 0)
        r1 = measured_bytes[1] / measured_bytes[0]
        r2 = measured_bytes[2] / measured_bytes[1]
        self.assertLess(
            r1,
            2.1,
            f"doubling (params, stmts) grew scratch quadratically: {measured_bytes} (ratio={r1:.3f})",
        )
        self.assertLess(
            r2,
            2.1,
            f"doubling (params, stmts) grew scratch quadratically: {measured_bytes} (ratio={r2:.3f})",
        )

        # Definite-local intersection (not union!) before an UNCHECKED parameter load at a join.
        def one_branch_restore(flag: bool, x: int) -> int:
            if flag:
                x = 7
            return x + 1

        def both_branches_restore(flag: bool, x: int) -> int:
            if flag:
                x = 7
            else:
                x = 9
            acc = x * 3
            acc = acc + x
            return acc + 1

        self.assertEqual(
            sum(i.opname == "RETURN_VALUE" for i in dis.get_instructions(both_branches_restore)),
            1,
            "both_branches_restore must join before a single shared RETURN_VALUE",
        )

        unchecked_x_loads = [
            i.opname
            for i in dis.get_instructions(one_branch_restore)
            if i.opname in ("LOAD_FAST", "LOAD_FAST_BORROW") and i.argval == "x"
        ]
        self.assertTrue(
            unchecked_x_loads,
            f"expected unchecked LOAD_FAST/LOAD_FAST_BORROW for parameter x, got {list(dis.get_instructions(one_branch_restore))}",
        )
        ob_entry = next(
            i.offset // 2 for i in dis.get_instructions(one_branch_restore) if i.opname == "RESUME"
        )
        bb_entry = next(
            i.offset // 2 for i in dis.get_instructions(both_branches_restore) if i.opname == "RESUME"
        )
        # Missing x at entry must fail even when flag=True selects the assigning branch (catches & -> |).
        with self.assertRaises(
            ValueError,
            msg="one-branch local assignment accepted before unchecked join load (union instead of intersection)",
        ):
            raw_mod._test_resume_frame(
                one_branch_restore,
                ob_entry,
                [(raw_mod.DEOPT_BOOL, 1, 0, 0, None), (raw_mod.DEOPT_NULL, 0, 0, 0, None)],
                [],
            )
        # Valid when x is supplied at entry on both flag values, or assigned on both paths before join.
        self.assertEqual(
            raw_mod._test_resume_frame(
                one_branch_restore,
                ob_entry,
                [(raw_mod.DEOPT_BOOL, 1, 0, 0, None), (raw_mod.DEOPT_I64, 3, 0, 0, None)],
                [],
            ),
            8,
        )
        self.assertEqual(
            raw_mod._test_resume_frame(
                one_branch_restore,
                ob_entry,
                [(raw_mod.DEOPT_BOOL, 0, 0, 0, None), (raw_mod.DEOPT_I64, 3, 0, 0, None)],
                [],
            ),
            4,
        )
        self.assertEqual(
            raw_mod._test_resume_frame(
                both_branches_restore,
                bb_entry,
                [
                    (raw_mod.DEOPT_BOOL, 1, 0, 0, None),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                ],
                [],
            ),
            29,
        )
        self.assertEqual(
            raw_mod._test_resume_frame(
                both_branches_restore,
                bb_entry,
                [
                    (raw_mod.DEOPT_BOOL, 0, 0, 0, None),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                    (raw_mod.DEOPT_NULL, 0, 0, 0, None),
                ],
                [],
            ),
            37,
        )

    def test_resume_verifier_oom_clean(self) -> None:
        import dis

        raw_mod = getattr(_V16, "_v16", _V16)

        def oom_target(x: int, box: list[int]) -> int:
            box.append(x + 9)
            return box[-1]

        entry_pc = next(
            i.offset // 2 for i in dis.get_instructions(oom_target) if i.opname == "RESUME"
        )
        marker: list[int] = []
        valid_locals = [
            (raw_mod.DEOPT_I64, 33, 0, 0, None),
            (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, marker),
        ]
        gc.collect()
        rc_before = sys.getrefcount(marker)
        oom_hits = 0
        try:
            for nth in range(1, 16):
                raw_mod._test_set_verifier_oom_nth(nth)
                raised_oom = False
                try:
                    got = raw_mod._test_resume_frame(oom_target, entry_pc, valid_locals, [])
                except MemoryError:
                    raised_oom = True
                raw_mod._test_set_verifier_oom_nth(0)
                if raised_oom:
                    oom_hits += 1
                    gc.collect()
                    self.assertEqual(
                        sys.getrefcount(marker),
                        rc_before,
                        f"borrowed ref leaked on verifier OOM nth={nth}",
                    )
                else:
                    self.assertEqual(got, 42)
                    break
            self.assertEqual(oom_hits, 8, f"expected 8 verifier allocations faulted, got {oom_hits}")

            def oom_kw_target(x: float, box: list[float]) -> float:
                box.append(round(x, ndigits=1))
                return box[-1]

            kw_entry_pc = next(
                i.offset // 2 for i in dis.get_instructions(oom_kw_target) if i.opname == "RESUME"
            )
            kw_box: list[float] = []
            kw_locals = [
                (raw_mod.DEOPT_F64, 0, 0, 0, None),
                (raw_mod.DEOPT_BORROWED_OBJ, 0, 0, 0, kw_box),
            ]
            raw_mod._test_set_verifier_oom_nth(9)
            with self.assertRaises(MemoryError):
                raw_mod._test_resume_frame(oom_kw_target, kw_entry_pc, kw_locals, [])
            raw_mod._test_set_verifier_oom_nth(0)
            marker.clear()
            self.assertEqual(
                raw_mod._test_resume_frame(oom_target, entry_pc, valid_locals, []),
                42,
            )
            with self.assertRaises(ValueError):
                raw_mod._test_resume_frame(
                    oom_target, entry_pc, valid_locals, [(raw_mod.DEOPT_I64, 1, 0, 0, None)]
                )
        finally:
            raw_mod._test_set_verifier_oom_nth(0)
        marker.clear()
        gc.collect()
        self.assertEqual(sys.getrefcount(marker), rc_before)


if __name__ == "__main__":
    unittest.main()