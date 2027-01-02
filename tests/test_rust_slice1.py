# SPDX-License-Identifier: MIT
"""Live CPython 3.15 integration tests for Rust Slice 1B (`v16._v16`)."""

from __future__ import annotations

import gc
import math
import os
import pathlib
import struct
import subprocess
import sys
import threading
import types
import unittest

import v16
from v16 import _v16

from _witness import assert_native_witness


def _fhex(x: float) -> str:
    return "nan" if math.isnan(x) else struct.pack("!d", x).hex()


class _MyInt(int):
    def __add__(self, other: object) -> object:
        return _MyInt(int(self) + int(other) + 100)  # type: ignore[arg-type]


class TestRustSlice1B(unittest.TestCase):
    def setUp(self) -> None:
        _v16.enable(warmup=1)

    def tearDown(self) -> None:
        _v16.disable()

    def test_wide_sig_reject_wrong_arity(self) -> None:
        def f_kw9(a0, a1, a2, a3, a4, a5, a6, a7, a8, *, kw):
            return a0

        def f_var9(a0, a1, a2, a3, a4, a5, a6, a7, a8, *rest):
            return a0 + len(rest)

        def f_one(x):
            return x + 1

        for _ in range(8):
            self.assertEqual(f_kw9(*range(9), kw=1), 0)
            with self.assertRaises(TypeError):
                f_kw9(*range(9))
            self.assertEqual(f_var9(*range(12)), 3)
            self.assertEqual(f_one(7), 8)
        self.assertIs(v16.inspect(f_kw9)["compiled"], False)
        self.assertIs(v16.inspect(f_var9)["compiled"], False)
        assert_native_witness(self, v16.inspect(f_one))
        info = v16.inspect(f_one)
        compiled = (info["entries"], info["compile_metrics"]["compile_ns"])
        for size in (9, 65536):
            with self.assertRaises(TypeError):
                f_one(*range(size))
            info = v16.inspect(f_one)
            self.assertEqual((info["entries"], info["compile_metrics"]["compile_ns"]), compiled)

    def test_hot_cache_wide_and_tuple_signatures(self) -> None:
        def wide(a, b, c, d, e, f, g, h, i, j, k, last):
            return a + last

        def triple(a, b, c):
            return a, b, c

        for _ in range(16):
            for value in (3, 1.5, True):
                args = (value,) * 12
                self.assertEqual(wide(*args), value + value)
                self.assertEqual(triple(value, value, value), (value,) * 3)
            self.assertEqual(wide(1, 2.5, True, 4, 5.5, False, 7, 8.5, True, 10, 11.5, 12), 13)
            self.assertEqual(triple(1, 2.5, True), (1, 2.5, True))
        for fn in (wide, triple):
            assert_native_witness(self, v16.inspect(fn))
            self.assertEqual(v16.inspect(fn)["stock_fallbacks"], 0)
        big = 1 << 100
        self.assertEqual(wide(*((big,) * 12)), big * 2)
        self.assertEqual(triple(big, 2.5, True), (big, 2.5, True))
        self.assertEqual(wide(*((3,) * 12)), 6)

    def test_hot_cache_inline_boundaries(self) -> None:
        for arity in (0, 8, 9, 16, 17, 32, 33):
            params = ", ".join(f"a{i}" for i in range(arity))
            expr = f"a{arity - 1}" if arity else "7"
            scope = {}
            exec(f"def leaf({params}): return {expr}", scope)
            leaf = scope["leaf"]
            for _ in range(8):
                for value in (3, 1.5, True):
                    args = (0,) * max(0, arity - 1) + ((value,) if arity else ())
                    self.assertEqual(leaf(*args), value if arity else 7)
            assert_native_witness(self, v16.inspect(leaf))
            with self.assertRaises(TypeError):
                leaf(*((0,) * (arity + 1)))

        def octet(a, b, c):
            return a, b, c, a, b, c, a, b

        for _ in range(16):
            self.assertEqual(octet(1, 2.5, True), (1, 2.5, True, 1, 2.5, True, 1, 2.5))
        assert_native_witness(self, v16.inspect(octet))

    def test_abi_layout_contract(self) -> None:
        layout = _v16.abi_layout()
        self.assertEqual(layout["py_major"], sys.version_info.major)
        self.assertEqual(layout["py_minor"], sys.version_info.minor)
        self.assertGreater(layout["struct_size"], 0)
        self.assertGreater(layout["caps"], 0)
        self.assertEqual(layout["iter_stack_slots"], 2)

    def test_cfg_branches_loops_tuple_swap(self) -> None:
        def branch_chain(a: int, b: int, c: int) -> int:
            if a < b < c:
                r = 10
            elif a == b:
                r = 20
            else:
                r = 30
            return r + (1 if c >= 0 else -1)

        def for_break_continue(n: int) -> int:
            acc = 0
            for i in range(n):
                if i == 2:
                    continue
                if i == 7:
                    break
                acc += i * 3
            return acc

        def for_range_3arg(lo: int, hi: int, step: int) -> int:
            s = 0
            for i in range(lo, hi, step):
                s += i
            return s

        def while_loop(x: int, lim: int) -> tuple[int, int]:
            c = 0
            while x < lim and c < 5:
                c += 1
                x += 2
            a, b = x, c
            a, b = b, a
            return (a, b)

        self.assertEqual(branch_chain(1, 2, 3), 11)
        self.assertEqual(branch_chain(2, 2, -1), 19)
        self.assertEqual(branch_chain(5, 2, 1), 31)
        self.assertEqual(for_break_continue(10), sum(i * 3 for i in range(7) if i != 2))
        self.assertEqual(for_break_continue(0), 0)
        self.assertEqual(for_range_3arg(10, 2, -3), sum(range(10, 2, -3)))
        self.assertEqual(for_range_3arg(5, 1, 1), 0)
        self.assertEqual(while_loop(1, 9), (4, 9))

        for fn in (branch_chain, for_break_continue, for_range_3arg, while_loop):
            info = _v16.inspect(fn)
            assert_native_witness(self, info, label=fn.__name__)
            self.assertEqual(info["guards_in_loop"], 0)

    def test_store_fast_pair_return_order(self) -> None:
        def swap_pair(a: int, b: float) -> tuple[float, int]:
            x, y = a, b
            x, y = y, x
            return (x, y)

        res = swap_pair(7, -0.0)
        self.assertEqual(_fhex(res[0]), _fhex(-0.0))
        self.assertEqual(res[1], 7)
        self.assertIs(type(res[0]), float)
        self.assertIs(type(res[1]), int)
        assert_native_witness(self, _v16.inspect(swap_pair), label="swap_pair")

    def test_f64_libm_and_domain_deopts(self) -> None:
        def math_kernel(a: float, b: float) -> tuple[float, int]:
            h = math.hypot(a, b)
            s = math.sin(a) + math.cos(b) + math.fabs(a) + math.sqrt(abs(b))
            q = math.floor(s) + math.ceil(h)
            return (h + s, q)

        got = math_kernel(1.25, -2.5)
        _v16.disable()
        exp = math_kernel(1.25, -2.5)
        _v16.enable(warmup=1)
        self.assertEqual(_fhex(got[0]), _fhex(exp[0]))
        self.assertEqual(got[1], exp[1])
        self.assertIs(type(got[1]), int)

        def sin_fn(x: float) -> float:
            return math.sin(x)

        self.assertEqual(_fhex(sin_fn(0.5)), _fhex(math.sin(0.5)))
        assert_native_witness(self, _v16.inspect(sin_fn), label="sin_fn")
        with self.assertRaises(ValueError):
            sin_fn(float("inf"))

        def sqrt_fn(x: float) -> float:
            return math.sqrt(x)

        self.assertEqual(_fhex(sqrt_fn(-0.0)), _fhex(-0.0))
        assert_native_witness(self, _v16.inspect(sqrt_fn), label="sqrt_fn")
        with self.assertRaises(ValueError):
            sqrt_fn(-1.0)

        assert_native_witness(self, _v16.inspect(math_kernel), label="math_kernel")

    def test_global_math_shadow_invalidation(self) -> None:
        ns: dict[str, object] = {"math": math}
        exec(
            "def f_range(n):\n"
            "    s = 0\n"
            "    for i in range(n):\n"
            "        s += i\n"
            "    return s\n"
            "def f_abs(x):\n"
            "    return abs(x) + 1\n"
            "def f_math(x):\n"
            "    return math.sqrt(x)\n",
            ns,
        )
        f_range, f_abs, f_math = ns["f_range"], ns["f_abs"], ns["f_math"]
        self.assertEqual(f_range(5), 10)  # type: ignore[operator]
        self.assertEqual(f_abs(-3), 4)  # type: ignore[operator]
        self.assertEqual(f_math(9.0), 3.0)  # type: ignore[operator]
        for name, fn in (("f_range", f_range), ("f_abs", f_abs), ("f_math", f_math)):
            assert_native_witness(self, _v16.inspect(fn), label=name)
        inv0 = _v16.stats()["watcher_invalidations"]

        ns["range"] = lambda n: [i + 1 for i in range(n)]
        ns["abs"] = lambda x: x * 10
        ns["math"] = types.SimpleNamespace(sqrt=lambda x: 0.25)

        self.assertEqual(f_range(4), 10)  # type: ignore[operator]
        self.assertEqual(f_abs(2), 21)  # type: ignore[operator]
        self.assertEqual(f_math(9.0), 0.25)  # type: ignore[operator]
        self.assertGreaterEqual(_v16.stats()["watcher_invalidations"], inv0 + 3)

    def test_defaults_and_code_invalidation(self) -> None:
        def f_def(a: int, b: int) -> int:
            return a + b

        self.assertEqual(f_def(5, 1), 6)
        assert_native_witness(self, _v16.inspect(f_def), label="f_def")
        inv0 = _v16.stats()["watcher_invalidations"]
        f_def.__defaults__ = (100,)
        self.assertEqual(f_def(5), 105)
        self.assertEqual(f_def(-9223372036854775808), -9223372036854775708)
        self.assertEqual(f_def((1 << 62) - 1), (1 << 62) + 99)
        # INTENTIONALLY_UNCOMPILABLE: invalidated after __defaults__ mutation
        self.assertFalse(_v16.inspect(f_def)["compiled"])
        self.assertGreaterEqual(_v16.stats()["watcher_invalidations"], inv0 + 1)
        f_def.__defaults__ = None
        self.assertEqual(f_def(5, 1), 6)

        def f_code(a: int, b: int) -> int:
            return a + b

        def f_alt(a: int, b: int) -> int:
            return a * b

        self.assertEqual(f_code(3, 4), 7)
        assert_native_witness(self, _v16.inspect(f_code), label="f_code")
        f_code.__code__ = f_alt.__code__
        self.assertEqual(f_code(3, 4), 12)
        # INTENTIONALLY_UNCOMPILABLE: invalidated after __code__ replacement
        self.assertFalse(_v16.inspect(f_code)["compiled"])

    def test_thread_eval_breaker_monitoring(self) -> None:
        def hot_sum(n: int) -> int:
            acc = 0
            for i in range(n):
                acc += i
            return acc

        results: list[int] = []
        # Thread.start() waits for the new thread's bootstrap notification.
        # Let it return before compiling: a parent waiting to reacquire the GIL
        # can otherwise request a safepoint during the first native call.
        start = threading.Event()

        def worker() -> None:
            start.wait()
            for _ in range(10):
                results.append(hot_sum(100))

        t = threading.Thread(target=worker)
        t.start()
        start.set()
        t.join()
        self.assertEqual(results, [4950] * 10)
        assert_native_witness(self, _v16.inspect(hot_sum), label="hot_sum")

        seen_lines: list[int] = []
        tid = sys.monitoring.DEBUGGER_ID
        sys.monitoring.use_tool_id(tid, "v16_slice1b_test")
        try:
            def on_line(code: types.CodeType, lineno: int) -> None:
                if code is hot_sum.__code__:
                    seen_lines.append(lineno)

            sys.monitoring.register_callback(tid, sys.monitoring.events.LINE, on_line)
            sys.monitoring.set_events(tid, sys.monitoring.events.LINE)
            self.assertEqual(hot_sum(5), 10)
            self.assertTrue(seen_lines, "sys.monitoring LINE callback did not fire")
        finally:
            sys.monitoring.set_events(tid, 0)
            sys.monitoring.register_callback(tid, sys.monitoring.events.LINE, None)
            sys.monitoring.free_tool_id(tid)

    def test_myint_refcount_destroy_stress(self) -> None:
        def add2(a: int, b: int) -> int:
            return a + b

        self.assertEqual(add2(3, 4), 7)
        mi = _MyInt(5)
        r_mi = add2(mi, 2)
        self.assertEqual(r_mi, 107)
        self.assertIs(type(r_mi), _MyInt)
        r_str = add2("hi", "!")  # type: ignore[arg-type]
        self.assertEqual(r_str, "hi!")
        self.assertGreaterEqual(_v16.inspect(add2)["stock_fallbacks"], 2)

        # Bool arguments compile natively without value-baking.
        def bool_pick(flag: bool, x: int) -> int:
            return x + 10 if flag else x - 10

        self.assertEqual(bool_pick(False, 25), 15)
        self.assertEqual(bool_pick(True, 25), 35)
        self.assertEqual(bool_pick(False, 40), 30)
        self.assertEqual(bool_pick(True, 40), 50)
        b_info = _v16.inspect(bool_pick)
        assert_native_witness(self, b_info, min_calls=4, label="bool_pick")
        self.assertEqual(len(b_info["entries"]), 1)

        r_b = add2(True, False)
        self.assertEqual(r_b, 1)
        self.assertIs(type(r_b), int)
        self.assertEqual(add2(True, True), 2)

        # CPython test_list_overwrite_local regression: zero extra ref held across fallback.
        def foo(x: object) -> None:
            self.assertEqual(sys.getrefcount(x), 2)

        items = [object()]
        foo(items[0])
        self.assertEqual(sys.getrefcount(items[0]), 2)

        # Destroy/pointer-reuse stress (no leak or UAF across 500 ephemeral functions/dicts).
        for idx in range(500):
            ns: dict[str, object] = {}
            exec(f"def tmp_{idx}(a):\n    return a + {idx}\n", ns)
            fn = ns[f"tmp_{idx}"]
            self.assertEqual(fn(10), 10 + idx)  # type: ignore[operator]
        gc.collect()

    def test_zero_tax_veto_and_zero_rwx(self) -> None:
        def uncomp(x: int) -> dict[str, int]:
            return {"v": x + 1}

        self.assertEqual(uncomp(4), {"v": 5})
        self.assertEqual(uncomp(5), {"v": 6})
        # INTENTIONALLY_UNCOMPILABLE: returns a freshly constructed dict literal.
        self.assertFalse(_v16.inspect(uncomp)["compiled"])

        if sys.platform.startswith("linux"):
            maps = pathlib.Path("/proc/self/maps").read_text(encoding="utf-8")
            rwx = [
                line for line in maps.splitlines()
                if len(line.split()) >= 2 and "w" in line.split()[1] and "x" in line.split()[1]
            ]
            self.assertEqual(rwx, [], f"found RWX mappings: {rwx}")

    def test_math_floor_ceil_exact_big_int(self) -> None:
        def fl(x: int) -> int:
            return math.floor(x)

        def cl(x: int) -> int:
            return math.ceil(x)

        big = (1 << 53) + 1
        i64_max = (1 << 63) - 1
        neg_big = -((1 << 53) + 1)
        self.assertEqual(fl(big), 9007199254740993)
        self.assertEqual(cl(big), 9007199254740993)
        self.assertEqual(fl(i64_max), i64_max)
        self.assertEqual(cl(i64_max), i64_max)
        self.assertEqual(fl(neg_big), neg_big)
        self.assertEqual(cl(neg_big), neg_big)
        self.assertIs(type(fl(big)), int)
        self.assertIs(type(cl(big)), int)
        assert_native_witness(self, _v16.inspect(fl), label="fl")
        assert_native_witness(self, _v16.inspect(cl), label="cl")

    def test_delete_math_module_lifecycle_no_uaf(self) -> None:
        orig_math = sys.modules["math"]
        try:
            def use_sqrt(x: float) -> float:
                return math.sqrt(x)

            self.assertEqual(use_sqrt(16.0), 4.0)
            assert_native_witness(self, _v16.inspect(use_sqrt), label="use_sqrt")
            arg = 25.0
            rc0 = sys.getrefcount(arg)
            del sys.modules["math"]
            gc.collect()
            gc.collect()
            for _ in range(10):
                self.assertEqual(use_sqrt(arg), 5.0)
            self.assertEqual(sys.getrefcount(arg), rc0)
            assert_native_witness(self, _v16.inspect(use_sqrt), label="use_sqrt_after_del")
        finally:
            sys.modules["math"] = orig_math

    def test_toggle_rehooks_existing_fn(self) -> None:
        def add_rehook(a: int, b: int) -> int:
            return a + b

        self.assertEqual(add_rehook(3, 4), 7)
        info0 = _v16.inspect(add_rehook)
        assert_native_witness(self, info0, label="add_rehook_before")
        n0 = info0["native_ok_returns"]

        _v16.disable()
        self.assertEqual(add_rehook(5, 6), 11)
        self.assertEqual(_v16.inspect(add_rehook)["native_ok_returns"], n0)

        _v16.enable(warmup=1)
        self.assertEqual(add_rehook(7, 8), 15)
        info1 = _v16.inspect(add_rehook)
        assert_native_witness(self, info1, label="add_rehook_after")
        self.assertGreater(info1["native_ok_returns"], n0)

    def test_unrelated_global_no_invalidate(self) -> None:
        ns: dict[str, object] = {"math": math}
        exec(
            "def hot_fn(x):\n"
            "    return abs(x) + 1\n",
            ns,
        )
        hot_fn = ns["hot_fn"]
        self.assertEqual(hot_fn(-5), 6)  # type: ignore[operator]
        info0 = _v16.inspect(hot_fn)
        assert_native_witness(self, info0, label="hot_fn_init")
        inv0 = _v16.stats()["watcher_invalidations"]
        n0 = info0["native_ok_returns"]

        ns["other_var"] = 123
        ns["res"] = hot_fn(-9)  # type: ignore[operator]
        self.assertEqual(ns["res"], 10)
        info1 = _v16.inspect(hot_fn)
        assert_native_witness(self, info1, label="hot_fn_after_unrelated")
        self.assertGreater(info1["native_ok_returns"], n0)
        self.assertEqual(_v16.stats()["watcher_invalidations"], inv0)

    def test_polymorphic_int_and_float_both_native(self) -> None:
        def poly_add(a, b):  # type: ignore[no-untyped-def]
            return a + b

        self.assertEqual(poly_add(2, 3), 5)
        info0 = _v16.inspect(poly_add)
        assert_native_witness(self, info0, label="poly_add_int")
        n0 = info0["native_ok_returns"]

        self.assertEqual(poly_add(1.5, 2.5), 4.0)
        info1 = _v16.inspect(poly_add)
        assert_native_witness(self, info1, label="poly_add_float")
        self.assertGreater(info1["native_ok_returns"], n0)

        self.assertEqual(poly_add(4, 6), 10)
        info2 = _v16.inspect(poly_add)
        assert_native_witness(self, info2, label="poly_add_int_again")
        self.assertGreater(info2["native_ok_returns"], info1["native_ok_returns"])

    def test_global_mutate_respecializes(self) -> None:
        ns: dict[str, object] = {}
        exec(
            "def f_abs_restore(x):\n"
            "    return abs(x) + 1\n",
            ns,
        )
        fn = ns["f_abs_restore"]
        self.assertEqual(fn(-3), 4)  # type: ignore[operator]
        assert_native_witness(self, _v16.inspect(fn), label="f_abs_restore_init")

        ns["abs"] = lambda x: x * 10
        self.assertEqual(fn(2), 21)  # type: ignore[operator]
        self.assertEqual(fn(3), 31)  # type: ignore[operator]

        ns["abs"] = abs
        self.assertEqual(fn(-7), 8)  # type: ignore[operator]
        info1 = _v16.inspect(fn)
        self.assertIs(info1["compiled"], True)
        n1 = info1["native_ok_returns"]
        self.assertEqual(fn(-8), 9)  # type: ignore[operator]
        info2 = _v16.inspect(fn)
        self.assertIs(info2["compiled"], True)
        self.assertGreater(info2["native_ok_returns"], n1)
        self.assertEqual(info2["deopt_exits"], 0)

    def test_explicit_call_watched_global(self) -> None:
        ns: dict[str, object] = {}
        exec(
            "def g_abs_explicit(x):\n"
            "    return abs(x) + 1\n",
            ns,
        )
        fn = ns["g_abs_explicit"]
        self.assertTrue(_v16.compile(fn))
        self.assertEqual(_v16.call(fn, -4), 5)
        assert_native_witness(self, _v16.inspect(fn), label="g_abs_explicit_init")

        ns["abs"] = lambda x: x * 100
        self.assertEqual(_v16.call(fn, 2), 201)
        self.assertGreaterEqual(_v16.inspect(fn)["stock_fallbacks"], 1)

    def test_loop_guard_reports_nonzero(self) -> None:
        def loop_sin(n: int, x: float) -> float:
            acc = 0.0
            for _ in range(n):
                acc += math.sin(x)
            return acc

        def loop_div(n: int, a: int, b: int) -> float:
            acc = 0.0
            for _ in range(n):
                acc += a / b
            return acc

        self.assertAlmostEqual(loop_sin(4, 0.5), 4 * math.sin(0.5))
        self.assertAlmostEqual(loop_div(4, 7, 2), 14.0)
        for name, fn in (("loop_sin", loop_sin), ("loop_div", loop_div)):
            info = _v16.inspect(fn)
            assert_native_witness(self, info, label=name)
            self.assertGreater(info["guards_in_loop"], 0, f"{name} expected guards_in_loop > 0")

    def test_nested_loop_single_safepoint(self) -> None:
        def nested_while(size: int) -> int:
            total = 0
            y = 0
            while y < size:
                ci = y * 0.25 - 1.0
                x = 0
                while x < size:
                    zr = 0.0
                    zi = 0.0
                    cr = x * 0.25 - 1.5
                    z = 0
                    keep = True
                    esc = 0
                    while keep and z < 12:
                        tmp = zr * zr - zi * zi + cr
                        zi = 2.0 * zr * zi + ci
                        zr = tmp
                        if zr * zr + zi * zi > 4.0:
                            keep = False
                            esc = 1
                        z += 1
                    total += esc
                    x += 1
                y += 1
            return total

        def nested_for(n: int) -> int:
            acc = 0
            for i in range(n):
                row = i * 3
                for j in range(n):
                    tmp = row + j * 2
                    acc ^= tmp
            return acc

        for fn, args in ((nested_while, (8,)), (nested_while, (15,)), (nested_for, (10,))):
            _v16.disable()
            expected = fn(*args)
            _v16.enable(warmup=1)
            self.assertEqual(fn(*args), expected)

        w_info = _v16.inspect(nested_while)
        assert_native_witness(self, w_info, min_calls=2, label="nested_while")
        self.assertEqual(w_info["op_names"].count("SafepointPoll"), 3, w_info["op_names"])
        f_info = _v16.inspect(nested_for)
        assert_native_witness(self, f_info, min_calls=1, label="nested_for")
        self.assertEqual(f_info["op_names"].count("SafepointPoll"), 2, f_info["op_names"])

    def test_large_locals_and_over_512_insns_native(self) -> None:
        inits = "\n".join(f"    v{i} = seed + {i}" for i in range(128))
        updates = "\n".join(f"        v{i} += i" for i in range(128))
        total = " + ".join(f"v{i}" for i in range(128))
        src = (
            "def scalar_128(seed: int, n: int) -> int:\n"
            f"{inits}\n"
            "    for i in range(n):\n"
            f"{updates}\n"
            f"    return {total}\n"
        )
        ns: dict[str, object] = {}
        exec(src, ns)
        fn = ns["scalar_128"]
        _v16.disable()
        expected = fn(7, 5)  # type: ignore[operator]
        _v16.enable(warmup=1)
        self.assertEqual(fn(7, 5), expected)  # type: ignore[operator]
        self.assertEqual(fn(3, 4), sum(3 + i for i in range(128)) + 128 * sum(range(4)))  # type: ignore[operator]
        info = _v16.inspect(fn)
        assert_native_witness(self, info, min_calls=2, label="scalar_128")
        self.assertEqual(info["op_names"].count("SafepointPoll"), 1, info["op_names"])

    def test_range_const_dyn_step_parity(self) -> None:
        def r1(n: int) -> int:
            s = 0
            for i in range(n):
                s += i
            return s

        def r2(a: int, b: int) -> int:
            s = 0
            for i in range(a, b):
                s += i
            return s

        def r3_neg(a: int, b: int) -> int:
            s = 0
            for i in range(a, b, -3):
                s += i
            return s

        def r3_dyn(a: int, b: int, step: int) -> int:
            s = 0
            for i in range(a, b, step):
                s += i
            return s

        cases = [
            (r1, [(0,), (-5,), (1,), (10,)]),
            (r2, [(0, 0), (-5, 4), (5, 1), (-10, -2)]),
            (r3_neg, [(10, 2), (10, 10), (1, 5), (3, -10), (-1, -12)]),
            (r3_dyn, [(10, 2, -3), (2, 10, 3), (-5, 5, 2), (5, -5, -2), (5, 1, 1), (1, 5, -1), (0, 0, 1)]),
        ]
        for fn, arg_list in cases:
            for args in arg_list:
                _v16.disable()
                expected = fn(*args)  # type: ignore[operator]
                _v16.enable(warmup=1)
                self.assertEqual(fn(*args), expected, f"{fn.__name__}{args}")  # type: ignore[operator]
            info = _v16.inspect(fn)
            assert_native_witness(self, info, min_calls=len(arg_list), label=fn.__name__)
            self.assertEqual(info["guards_in_loop"], 0)

        # Constant-step loops emit only a single directional Compare (no dynamic step > 0 branch).
        self.assertEqual(_v16.inspect(r1)["op_names"].count("Compare"), 1)
        self.assertEqual(_v16.inspect(r2)["op_names"].count("Compare"), 1)
        self.assertEqual(_v16.inspect(r3_neg)["op_names"].count("Compare"), 1)
        self.assertEqual(_v16.inspect(r3_dyn)["op_names"].count("Compare"), 4)

        # Overflow bounds and zero step match CPython exactly via deopt.
        i64_max = (1 << 63) - 1
        i64_min = -(1 << 63)
        for args in ((i64_max - 2, i64_max, 5), (i64_min + 2, i64_min, -5), (0, -10, i64_min)):
            self.assertEqual(r3_dyn(*args), sum(range(*args)))
        with self.assertRaises(ValueError):
            r3_dyn(0, 5, 0)

    def test_maglev_loop_invariant_kills(self) -> None:
        # Loop-invariant locals pinned across an if/else join inside a nested loop.
        def nested_invariants(n: int, k1: int, k2: int, k3: float) -> float:
            acc = 0.0
            i = 0
            while i < n:
                row = k1 + i * k2
                j = 0
                while j < n:
                    if (i + j) & 1:
                        acc += row * k3
                    else:
                        acc -= k2 * k3
                    j += 1
                i += 1
            return acc

        # STORE_FAST kill on one branch before backward jump, read on the other, plus continue/break.
        def kill_and_continue(n: int, seed: int) -> int:
            v = seed
            acc = 0
            i = 0
            while i < n:
                if i % 3 == 0:
                    tmp = i * 2
                    v = tmp + 1
                    i += 1
                    continue
                acc += v
                j = 0
                while j < 4:
                    if j == 2 and i > 3:
                        break
                    acc += j
                    j += 1
                i += 1
            return acc + v

        # Multi-entry loop header (fwd_preds == 2): invariant k must be threaded cleanly.
        def multi_entry_header(flag: bool, n: int) -> int:
            if flag:
                k = 10
            else:
                k = 20
            acc = 0
            i = 0
            while i < n:
                acc += k + i
                i += 1
            return acc

        for fn, arg_list, exp_sp in (
            (nested_invariants, [(6, 3, 5, 0.5), (0, 1, 2, 1.5)], 2),
            (kill_and_continue, [(8, 7), (1, -3), (0, 42)], 2),
            (multi_entry_header, [(True, 5), (False, 5), (True, 0)], 1),
        ):
            for args in arg_list:
                _v16.disable()
                expected = fn(*args)  # type: ignore[operator]
                _v16.enable(warmup=1)
                self.assertEqual(fn(*args), expected, f"{fn.__name__}{args}")  # type: ignore[operator]
            info = _v16.inspect(fn)
            assert_native_witness(self, info, min_calls=len(arg_list), label=fn.__name__)
            self.assertEqual(info["op_names"].count("SafepointPoll"), exp_sp, info["op_names"])
        self.assertEqual(_v16.inspect(nested_invariants)["compile_metrics"]["spilled_vregs"], 0)

    def test_nested_break_continue_range(self) -> None:
        # Blind-review P1 regression: outer header reads x untouched by inner loop.
        def nested_header_live(n: int, m: int, seed: int) -> int:
            x = seed
            i = 0
            while x > 0 and i < n:
                j = 0
                while j < m:
                    j += 1
                i += 1
            return i

        # Nested loop with break/continue + outer-live local + kill.
        def nested_break_cont(n: int, m: int, seed: int) -> int:
            x = seed
            i = 0
            acc = 0
            while x > 0 and i < n:
                j = 0
                while j < m:
                    j += 1
                    if j == 2:
                        continue
                    if j == 4:
                        break
                    acc += j
                if i == 3:
                    x = 0
                i += 1
            return acc + i

        # Constant-step range overflow deopt + bool bounds + dynamic zero step.
        def range_const_ovf() -> int:
            s = 0
            for i in range((1 << 63) - 2, (1 << 63) - 1, 5):
                s += i
            return s

        def range_bool_bounds(flag: bool) -> int:
            s = 0
            for i in range(flag, 5):
                s += i
            return s

        def range_bool_step(flag: bool) -> int:
            s = 0
            for i in range(flag, 10, flag):
                s += i
            return s

        for fn, arg_list, exp_sp in (
            (nested_header_live, [(5, 3, 1), (5, 3, 0), (5, 3, -1), (0, 3, 1), (4, 0, 2)], 2),
            (nested_break_cont, [(6, 6, 1), (2, 1, 1), (5, 5, 0), (1, 5, 3)], 2),
            (range_bool_bounds, [(True,), (False,)], 1),
        ):
            for args in arg_list:
                _v16.disable()
                expected = fn(*args)  # type: ignore[operator]
                _v16.enable(warmup=1)
                self.assertEqual(fn(*args), expected, f"{fn.__name__}{args}")  # type: ignore[operator]
            info = _v16.inspect(fn)
            assert_native_witness(self, info, min_calls=len(arg_list), label=fn.__name__)
            self.assertEqual(info["op_names"].count("SafepointPoll"), exp_sp, info["op_names"])

        self.assertEqual(range_const_ovf(), (1 << 63) - 2)
        self.assertEqual(range_bool_step(True), sum(range(1, 10, 1)))
        with self.assertRaises(ValueError):
            range_bool_step(False)

        def range_const_zero() -> int:
            s = 0
            for i in range(0, 5, 0):
                s += i
            return s

        with self.assertRaises(ValueError):
            range_const_zero()

    def test_exp_copysign_const_tuple_ret(self) -> None:
        def exp_fn(x: float) -> float:
            return math.exp(x)

        for x in (0.0, -0.0, 1.5, -2.0, 709.782712893384, math.inf, -math.inf, math.nan):
            self.assertEqual(_fhex(exp_fn(x)), _fhex(math.exp(x)))
        assert_native_witness(self, _v16.inspect(exp_fn), min_calls=8, label="exp_fn")
        with self.assertRaises(OverflowError):
            exp_fn(710.0)
        self.assertEqual(_v16.inspect(exp_fn)["deopt_exits"], 1)

        def copysign_fn(a: float, b: float) -> float:
            return math.copysign(a, b)

        for a, b in ((0.0, -1.0), (1.0, -0.0), (-2.0, 0.0), (math.nan, -1.0)):
            self.assertEqual(_fhex(copysign_fn(a, b)), _fhex(math.copysign(a, b)))
        assert_native_witness(self, _v16.inspect(copysign_fn), min_calls=4, label="copysign_fn")

        def float_const_fn(seed: int, n: int) -> tuple[float, float, bool, float]:
            total = float(seed)
            tiny = float.fromhex("0x0.0000000000001p-1022")
            nan = float("nan")
            for i in range(n):
                total += tiny if nan < i else math.copysign(0.0, -1.0)
            return total, math.copysign(1.0, -0.0), nan != nan, tiny

        got4 = float_const_fn(3, 16)
        with v16.disabled():
            exp4 = float_const_fn(3, 16)
        self.assertEqual(_fhex(got4[0]), _fhex(exp4[0]))
        self.assertEqual(_fhex(got4[1]), _fhex(exp4[1]))
        self.assertIs(got4[2], True)
        self.assertEqual(_fhex(got4[3]), _fhex(exp4[3]))
        assert_native_witness(self, _v16.inspect(float_const_fn), label="float_const_fn")

        # load_method=False path (LOAD_ATTR + PUSH_NULL via non-method binding).
        def float_fromhex_attr(x: float) -> float:
            fh = float.fromhex
            return x + fh("0x1.8p+1")

        # Tuple arities 3, 4, and > 8 (10 elements -> Vec fallback in dispatch).
        def tup3(x: int) -> tuple[int, int, int]:
            return x + 1, x * 2, x - 3

        def tup10(x: int) -> tuple[int, ...]:
            return (x, x + 1, x + 2, x + 3, x + 4, x + 5, x + 6, x + 7, x + 8, x + 9)

        self.assertEqual(tup3(10), (11, 20, 7))
        self.assertEqual(tup10(5), tuple(range(5, 15)))
        assert_native_witness(self, _v16.inspect(tup3), label="tup3")
        assert_native_witness(self, _v16.inspect(tup10), label="tup10")

        # Invalid float strings veto cleanly so CPython raises ValueError.
        def bad_float_str() -> float:
            return float("not_a_float")

        with self.assertRaises(ValueError):
            bad_float_str()
        # INTENTIONALLY_UNCOMPILABLE: invalid float string literal vetoes compile
        self.assertFalse(_v16.inspect(bad_float_str)["compiled"])

        def bad_fromhex_str() -> float:
            return float.fromhex("zz")

        with self.assertRaises(ValueError):
            bad_fromhex_str()
        # INTENTIONALLY_UNCOMPILABLE: invalid hex float string literal vetoes compile
        self.assertFalse(_v16.inspect(bad_fromhex_str)["compiled"])

        # Shadowing float invalidates float("nan") / float.fromhex(...).
        ns: dict[str, object] = {}
        exec(
            "def f_shadow(x):\n"
            "    return float('1.5') + x\n",
            ns,
        )
        f_shadow = ns["f_shadow"]
        self.assertEqual(f_shadow(2.0), 3.5)  # type: ignore[operator]
        assert_native_witness(self, _v16.inspect(f_shadow), label="f_shadow")
        ns["float"] = lambda s: 99.0
        self.assertEqual(f_shadow(2.0), 101.0)  # type: ignore[operator]

        # Smoke-check float_fromhex_attr isn't miscompiled if rejected (store of callable).
        self.assertEqual(float_fromhex_attr(0.5), 3.5)

    def test_stdlib_math_table_deopts(self) -> None:
        unary_cases = [
            ("cbrt", -27.0), ("tan", 0.5), ("asin", 0.5), ("acos", 0.5), ("atan", 1.2),
            ("sinh", 0.5), ("cosh", 0.5), ("tanh", 0.5), ("asinh", -1.5), ("acosh", 2.0),
            ("atanh", 0.25), ("exp2", 3.5), ("expm1", 0.25), ("log", 2.5), ("log2", 8.0),
            ("log10", 100.0), ("log1p", 0.5), ("degrees", 1.0), ("radians", 90.0),
        ]
        for name, val in unary_cases:
            ns: dict[str, object] = {"math": math}
            exec(f"def fn(x):\n    return math.{name}(x)\n", ns)
            fn = ns["fn"]
            self.assertEqual(_fhex(fn(val)), _fhex(getattr(math, name)(val)), name)  # type: ignore[operator]
            assert_native_witness(self, _v16.inspect(fn), label=name)

        def trunc_f(x: float) -> int:
            return math.trunc(x)

        def trunc_i(x: int) -> int:
            return math.trunc(x)

        self.assertEqual(trunc_f(-3.9), -3)
        self.assertIs(type(trunc_f(-3.9)), int)
        self.assertEqual(trunc_i((1 << 53) + 1), (1 << 53) + 1)
        assert_native_witness(self, _v16.inspect(trunc_f), label="trunc_f")
        assert_native_witness(self, _v16.inspect(trunc_i), label="trunc_i")

        def atan2_fn(y: float, x: float) -> float:
            return math.atan2(y, x)

        def pow_fn(x: float, y: float) -> float:
            return math.pow(x, y)

        self.assertEqual(_fhex(atan2_fn(-0.0, -1.0)), _fhex(math.atan2(-0.0, -1.0)))
        assert_native_witness(self, _v16.inspect(atan2_fn), label="atan2_fn")
        for a, b in ((2.0, 3.0), (-2.0, 2.0), (-1.0, math.inf), (1.0, math.nan), (math.nan, 0.0), (-0.0, -math.inf)):
            self.assertEqual(_fhex(pow_fn(a, b)), _fhex(math.pow(a, b)))
        assert_native_witness(self, _v16.inspect(pow_fn), min_calls=6, label="pow_fn")
        for bad_a, bad_b, exc in ((-2.0, 0.5, ValueError), (0.0, -1.0, ValueError), (1e308, 2.0, OverflowError)):
            with self.assertRaises(exc):
                pow_fn(bad_a, bad_b)

        # NaN inputs pass through natively without false deopt.
        def sin_nan(x: float) -> float:
            return math.sin(x)

        def sqrt_nan(x: float) -> float:
            return math.sqrt(x)

        self.assertTrue(math.isnan(sin_nan(math.nan)))
        self.assertTrue(math.isnan(sqrt_nan(math.nan)))
        assert_native_witness(self, _v16.inspect(sin_nan), label="sin_nan")
        assert_native_witness(self, _v16.inspect(sqrt_nan), label="sqrt_nan")

        # Domain/pole/overflow errors deopt cleanly to CPython.
        deopt_cases = [
            ("log", -1.0, ValueError), ("log", 0.0, ValueError), ("log2", 0.0, ValueError),
            ("log10", -0.5, ValueError), ("asin", 2.0, ValueError), ("acos", -1.5, ValueError),
            ("acosh", 0.5, ValueError), ("atanh", 1.0, ValueError), ("log1p", -1.0, ValueError),
            ("tan", math.inf, ValueError), ("sinh", 711.0, OverflowError),
            ("cosh", -711.0, OverflowError), ("exp2", 1024.0, OverflowError),
            ("expm1", 710.0, OverflowError), ("exp", 710.0, OverflowError),
        ]
        for name, bad_x, exc in deopt_cases:
            ns = {"math": math}
            exec(f"def dfn(x):\n    return math.{name}(x)\n", ns)
            dfn = ns["dfn"]
            self.assertIsNotNone(dfn(0.5 if name not in ("acosh",) else 2.0), name)  # type: ignore[operator]
            with self.assertRaises(exc, msg=f"{name}({bad_x})"):
                dfn(bad_x)  # type: ignore[operator]
            self.assertEqual(_v16.inspect(dfn)["deopt_exits"], 1, name)

        # 2-arg math.log(x, base) rejects cleanly and still returns exact result.
        def log_base(x: float) -> float:
            return math.log(x, 2.0)

        self.assertEqual(log_base(8.0), 3.0)
        # INTENTIONALLY_UNCOMPILABLE: 2-arg math.log not in unary float table
        self.assertFalse(_v16.inspect(log_base)["compiled"])

        # Class detector: ALL 27 unary + ALL 4 binary math.* ops with NaN on live host.
        all_unary = [
            "sqrt", "cbrt", "sin", "cos", "tan", "asin", "acos", "atan",
            "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
            "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
            "fabs", "floor", "ceil", "trunc", "degrees", "radians",
        ]
        for name in all_unary:
            ns = {"math": math}
            exec(f"def nfn(x):\n    return math.{name}(x)\n", ns)
            nfn = ns["nfn"]
            if name in ("floor", "ceil", "trunc"):
                with self.assertRaises(ValueError, msg=name):
                    nfn(math.nan)  # type: ignore[operator]
                self.assertEqual(_v16.inspect(nfn)["deopt_exits"], 1, name)
            else:
                res = nfn(math.nan)  # type: ignore[operator]
                self.assertTrue(math.isnan(res), name)
                info = _v16.inspect(nfn)
                assert_native_witness(self, info, label=f"{name}_nan")
                self.assertEqual(info["deopt_exits"], 0, name)
        for name in ("hypot", "atan2", "copysign", "pow"):
            ns = {"math": math}
            exec(f"def nfn2(a, b):\n    return math.{name}(a, b)\n", ns)
            nfn2 = ns["nfn2"]
            for a, b in ((math.nan, 1.0), (1.0, math.nan), (math.nan, math.nan), (math.inf, math.nan)):
                with v16.disabled():
                    exp_v = nfn2(a, b)  # type: ignore[operator]
                got_v = nfn2(a, b)  # type: ignore[operator]
                self.assertEqual(_fhex(got_v), _fhex(exp_v), f"{name}({a},{b})")
            info = _v16.inspect(nfn2)
            assert_native_witness(self, info, min_calls=4, label=f"{name}_nan")
            self.assertEqual(info["deopt_exits"], 0, name)


class TestResumeFrame(unittest.TestCase):
    """Live witnesses for CPython 3.15 / 3.15t resumable mid-loop frame materialization."""

    @staticmethod
    def _slot(tag: int, a: int = 0, b: int = 0, c: int = 0, obj: object = None) -> tuple:
        return (tag, a, b, c, obj)

    @staticmethod
    def _resume(fn: object, pc: int, local_slots: tuple = (), stack_slots: tuple = ()) -> object:
        return _v16._test_resume_frame(fn, pc, list(local_slots), list(stack_slots))

    @staticmethod
    def _op_pc(fn: object, *opnames: str) -> int:
        import dis

        return next(i.offset // 2 for i in dis.get_instructions(fn) if i.opname in opnames)

    def test_resume_rejects_bad_frames(self) -> None:
        def target(x: int) -> int:
            return x + 1

        def gen() -> object:
            yield 1

        async def coro() -> int:
            return 1

        with self.assertRaises(ValueError):
            self._resume(target, 0xFFFFFFFF)
        for fn in (gen, coro):
            with self.assertRaises(ValueError):
                self._resume(fn, 1)
        with self.assertRaises((AttributeError, TypeError, ValueError)):
            self._resume(1, 1)

    def test_resume_local_iter_refcounts(self) -> None:
        import gc

        def target(n: int, buf: list[int]) -> int:
            total = 0
            for value in range(n):
                buf.append(value)
                total += value
            return total

        for_pc = self._op_pc(target, "FOR_ITER")
        buf: list[int] = []
        gc.collect()
        before = sys.getrefcount(buf)
        for _ in range(1000):
            buf.clear()
            got = self._resume(
                target,
                for_pc,
                (
                    self._slot(_v16.DEOPT_I64, 10),
                    self._slot(_v16.DEOPT_BORROWED_OBJ, obj=buf),
                    self._slot(_v16.DEOPT_I64, 0),
                    self._slot(_v16.DEOPT_NULL),
                ),
                (self._slot(_v16.DEOPT_RANGE_ITER, 5, 10, 1),),
            )
            self.assertEqual(got, 35)
            self.assertEqual(buf, [5, 6, 7, 8, 9])
        gc.collect()
        self.assertEqual(sys.getrefcount(buf), before)

    def test_resume_exc_unwind_refcounts(self) -> None:
        import gc

        def boom(x: int, y: int) -> int:
            return x // y

        div_pc = self._op_pc(boom, "BINARY_OP")
        token = object()
        gc.collect()
        before = sys.getrefcount(token)
        for _ in range(1000):
            try:
                self._resume(
                    boom,
                    div_pc,
                    (
                        self._slot(_v16.DEOPT_I64, 10),
                        self._slot(_v16.DEOPT_BORROWED_OBJ, obj=token),
                    ),
                    (self._slot(_v16.DEOPT_I64, 10), self._slot(_v16.DEOPT_I64, 0)),
                )
                self.fail("expected ZeroDivisionError")
            except ZeroDivisionError as exc:
                tb = exc.__traceback__
                while tb is not None and tb.tb_next is not None:
                    tb = tb.tb_next
                self.assertIsNotNone(tb)
                self.assertIs(tb.tb_frame.f_code, boom.__code__)  # type: ignore[union-attr]
                del exc, tb
        gc.collect()
        self.assertEqual(sys.getrefcount(token), before)

    def test_resume_closure_copy_free_vars(self) -> None:
        def make_adder(k: int):
            def inner(x: int) -> int:
                return x + k

            return inner

        cl = make_adder(100)
        load_pc = self._op_pc(cl, "LOAD_FAST_BORROW", "LOAD_FAST")
        self.assertEqual(self._resume(cl, load_pc, (self._slot(_v16.DEOPT_I64, 7),)), 107)
        with self.assertRaises(ValueError):
            self._resume(cl, 0, (self._slot(_v16.DEOPT_I64, 7),))

    def test_resume_recursion_limit_recovery(self) -> None:
        def make_adder(k: int):
            def inner(x: int) -> int:
                return x + k

            return inner

        cl = make_adder(100)
        add_pc = self._op_pc(cl, "LOAD_FAST_BORROW", "LOAD_FAST")

        def rec(n: int) -> int:
            if n <= 0:
                return 0
            return 1 + int(self._resume(rec, rec_pc, (self._slot(_v16.DEOPT_I64, n - 1),)))

        rec_pc = self._op_pc(rec, "LOAD_FAST_BORROW", "LOAD_FAST")
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(120)
        try:
            self.assertEqual(rec(40), 40)
            headroom_val = None
            try:
                rec(200)
                self.fail("expected RecursionError")
            except RecursionError:
                headroom_val = self._resume(cl, add_pc, (self._slot(_v16.DEOPT_I64, 5),))
            self.assertEqual(headroom_val, 105)
        finally:
            sys.setrecursionlimit(old_limit)

    def test_resume_pep669_and_thread_tlbc(self) -> None:
        import threading

        def mon_target(n: int) -> int:
            total = 0
            for i in range(n):
                total += i
            return total

        for_pc = self._op_pc(mon_target, "FOR_ITER")
        seen: list[int] = []
        tool = sys.monitoring.DEBUGGER_ID
        sys.monitoring.use_tool_id(tool, "v16-resume-frame-witness")
        try:
            sys.monitoring.register_callback(
                tool,
                sys.monitoring.events.LINE,
                lambda code, ln: seen.append(ln) if code is mon_target.__code__ else None,
            )
            sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
            res = self._resume(
                mon_target,
                for_pc,
                (
                    self._slot(_v16.DEOPT_I64, 5),
                    self._slot(_v16.DEOPT_I64, 0),
                    self._slot(_v16.DEOPT_NULL),
                ),
                (self._slot(_v16.DEOPT_RANGE_ITER, 0, 5, 1),),
            )
            self.assertEqual(res, 10)
            self.assertGreaterEqual(len(seen), 5)
        finally:
            sys.monitoring.set_events(tool, 0)
            sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
            sys.monitoring.free_tool_id(tool)

        # Fresh worker thread that never executed RESUME on `thread_target` exercises 3.15t TLBC.
        def thread_target(n: int) -> int:
            acc = 0
            for i in range(n):
                acc += i * 2
            return acc

        t_pc = self._op_pc(thread_target, "FOR_ITER")
        out: list[object] = []

        def worker() -> None:
            out.append(
                self._resume(
                    thread_target,
                    t_pc,
                    (
                        self._slot(_v16.DEOPT_I64, 8),
                        self._slot(_v16.DEOPT_I64, 0),
                        self._slot(_v16.DEOPT_NULL),
                    ),
                    (self._slot(_v16.DEOPT_RANGE_ITER, 3, 8, 1),),
                )
            )

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        self.assertEqual(out, [50])


class TestPlainDefaultArgs(unittest.TestCase):
    def setUp(self) -> None:
        _v16.enable(warmup=1)

    def tearDown(self) -> None:
        _v16.disable()

    def test_pos_defaults_fill_and_reuse(self) -> None:
        def scale(x: int, k: int = 3, bias: float = 0.5) -> float:
            acc = 0.0
            for i in range(4):
                acc += (x + i) * k + bias
            return acc

        def flag_mul(x: int, neg: bool = True) -> int:
            return -x if neg else x

        for args in ((2,), (2, 5), (2, 5, 1.5), (4,)):
            _v16.disable()
            exp = scale(*args)  # type: ignore[arg-type]
            _v16.enable(warmup=1)
            self.assertEqual(scale(*args), exp, f"scale{args}")  # type: ignore[arg-type]
        scale_info = _v16.inspect(scale)
        assert_native_witness(self, scale_info, min_calls=4, label="scale")
        self.assertEqual(
            [e["param_types"] for e in scale_info["entries"]],
            [["i64", "i64", "f64"]],
            f"scale entries mismatch: {scale_info}",
        )
        dr = v16.debug.dry_run(scale, (2,), arch="x86_64")
        self.assertTrue(
            dr["ok"],
            f"dry_run(scale, (2,), arch='x86_64') failed: {dr.get('error')!r}",
        )

        def mask(x: int, m: float = 0.5) -> int:
            return x & m  # type: ignore[operator]

        for arch in ("x86_64", "arm64"):
            for sample_args, want_ok in (((2,), False), ((2, 0.5), False), ((2, 1), True)):
                mdr = v16.debug.dry_run(mask, sample_args, arch=arch)
                self.assertIs(
                    mdr["ok"],
                    want_ok,
                    f"dry_run(mask, {sample_args!r}, arch={arch!r}) expected ok={want_ok}, got {mdr}",
                )

        self.assertEqual(flag_mul(7), -7)
        self.assertEqual(flag_mul(7, False), 7)
        fm_info = _v16.inspect(flag_mul)
        assert_native_witness(self, fm_info, min_calls=2, label="flag_mul")
        self.assertEqual(
            [e["param_types"] for e in fm_info["entries"]],
            [["i64", "bool"]],
            f"flag_mul omitted bool default not bound as bool: {fm_info}",
        )

    def test_pos_defaults_wide_and_zero_args(self) -> None:
        def all_def(a: int = 1, b: float = 2.5, c: bool = True) -> float:
            return a + b + (10 if c else 0)

        def wide10(
            a0: int,
            a1: int,
            a2: int,
            a3: int,
            a4: int,
            a5: int,
            a6: int,
            a7: int = 8,
            a8: int = 9,
            a9: int = 10,
        ) -> tuple[int, int, int]:
            return (a7, a8, a9)

        def wide11_from9(
            a0: int,
            a1: int,
            a2: int,
            a3: int,
            a4: int,
            a5: int,
            a6: int,
            a7: int,
            a8: int,
            a9: int = 10,
            a10: int = 11,
        ) -> tuple[int, int, int]:
            return (a8, a9, a10)

        self.assertEqual(all_def(), 13.5)
        self.assertEqual(all_def(2), 14.5)
        self.assertEqual(all_def(2, 3.5, False), 5.5)
        ad_info = _v16.inspect(all_def)
        assert_native_witness(self, ad_info, min_calls=3, label="all_def")
        self.assertEqual(
            [e["param_types"] for e in ad_info["entries"]],
            [["i64", "f64", "bool"]],
            f"all_def entries mismatch: {ad_info}",
        )
        self.assertEqual(wide10(1, 2, 3, 4, 5, 6, 7), (8, 9, 10))
        self.assertEqual(wide10(1, 2, 3, 4, 5, 6, 7, 100), (100, 9, 10))
        assert_native_witness(self, _v16.inspect(wide10), min_calls=2, label="wide10")
        self.assertEqual(wide11_from9(1, 2, 3, 4, 5, 6, 7, 8, 9), (9, 10, 11))
        self.assertEqual(wide11_from9(1, 2, 3, 4, 5, 6, 7, 8, 9, 99), (9, 99, 11))
        assert_native_witness(self, _v16.inspect(wide11_from9), min_calls=2, label="wide11_from9")
        # Generated arities 9..13 verify ordered trailing-default binding across wide entry.
        for arity in range(9, 14):
            params = ", ".join(f"p{i}" + (f"={i + 100}" if i >= arity - 3 else "") for i in range(arity))
            tail = ", ".join(f"p{i}" for i in range(arity - 3, arity))
            ns: dict[str, object] = {}
            exec(f"def gen_w({params}):\n    return ({tail})\n", ns)
            gfn = ns["gen_w"]
            base_args = tuple(range(arity - 3))
            _v16.disable()
            exp_base = gfn(*base_args)  # type: ignore[operator]
            exp_ov = gfn(*base_args, 777)  # type: ignore[operator]
            _v16.enable(warmup=1)
            self.assertEqual(gfn(*base_args), exp_base, f"gen_w arity={arity} args={base_args}")  # type: ignore[operator]
            self.assertEqual(gfn(*base_args, 777), exp_ov, f"gen_w arity={arity} override=777")  # type: ignore[operator]
            assert_native_witness(self, _v16.inspect(gfn), min_calls=2, label=f"gen_w_{arity}")

    def test_pos_defaults_errors_and_mutate(self) -> None:
        def f(a: int, b: int = 10) -> int:
            return a + b

        self.assertEqual(f(5), 15)
        assert_native_witness(self, _v16.inspect(f), min_calls=1, label="f")
        self.assertEqual(f(5, b=20), 25)
        with self.assertRaises(TypeError):
            f()  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            f(1, 2, 3)  # type: ignore[call-arg]
        inv0 = _v16.stats()["watcher_invalidations"]
        f.__defaults__ = (99,)
        self.assertEqual(f(5), 104)
        f_info = _v16.inspect(f)
        # INTENTIONALLY_UNCOMPILABLE: invalidated after __defaults__ mutation
        self.assertFalse(
            f_info["compiled"],
            f"f(5) after f.__defaults__=(99,) expected compiled=False, got {f_info}",
        )
        self.assertGreaterEqual(_v16.stats()["watcher_invalidations"], inv0 + 1)

        def non_scalar_def(a: int, b: object = None) -> int:
            return a if b is None else a + int(b)  # type: ignore[arg-type]

        def kw_def(a: int, b: int = 3, *, c: int = 5) -> int:
            return a + b + c

        self.assertEqual(non_scalar_def(7), 7)
        ns_info = _v16.inspect(non_scalar_def)
        # INTENTIONALLY_UNCOMPILABLE: non-scalar default argument (None)
        self.assertFalse(
            ns_info["compiled"],
            f"non_scalar_def(7) expected compiled=False, got {ns_info}",
        )
        for _ in range(4):
            self.assertEqual(non_scalar_def(7), 7)
        ns_after = _v16.inspect(non_scalar_def)
        self.assertFalse(
            ns_after["vectorcall_bound"],
            f"non_scalar_def(7) x5 expected vectorcall_bound=False, got {ns_after}",
        )
        self.assertEqual(kw_def(1), 9)
        kw_info = _v16.inspect(kw_def)
        self.assertFalse(
            kw_info["vectorcall_bound"],
            f"kw_def(1) expected vectorcall_bound=False, got {kw_info}",
        )

    def test_nan_default_identity(self) -> None:
        sentinel = float("nan")

        def pick(x: float = sentinel) -> float:
            return x

        def pick_tup(x: float = sentinel) -> tuple[float, int]:
            return x, 1

        def pick_cmp(x: float = sentinel) -> float:
            return x * 1.0

        self.assertIs(pick(), sentinel)
        self.assertEqual({sentinel: 1}[pick()], 1)
        self.assertIs(pick(sentinel), sentinel)
        self.assertIs(pick_tup()[0], sentinel)
        self.assertEqual({sentinel: 1}[pick_tup()[0]], 1)
        self.assertEqual(pick_tup()[1], 1)
        # Computed float result does not alias the input object and still executes natively.
        got_c = pick_cmp()
        self.assertNotEqual(got_c, got_c)
        assert_native_witness(self, _v16.inspect(pick_cmp), min_calls=1, label="pick_cmp")

    def test_watcher_exhaustion_safe(self) -> None:
        script = (
            "import ctypes, v16\n"
            "CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)\n"
            "cbs, wids = [], []\n"
            "add = ctypes.pythonapi.PyFunction_AddWatcher\n"
            "add.argtypes = [CB]\n"
            "add.restype = ctypes.c_int\n"
            "clr = ctypes.pythonapi.PyFunction_ClearWatcher\n"
            "clr.argtypes = [ctypes.c_int]\n"
            "clr.restype = ctypes.c_int\n"
            "try:\n"
            "    while True:\n"
            "        cb = CB(lambda ev, fn, nv: 0)\n"
            "        try:\n"
            "            wid = add(cb)\n"
            "        except RuntimeError:\n"
            "            break\n"
            "        if wid < 0:\n"
            "            break\n"
            "        cbs.append(cb)\n"
            "        wids.append(wid)\n"
            "    def f(a, b=2):\n"
            "        return a + b\n"
            "    def mul(a, b=2):\n"
            "        return a * b\n"
            "    assert v16._v16.compile(f) is False\n"
            "    assert v16._v16.call(f, 3) == 5\n"
            "    f.__code__ = mul.__code__\n"
            "    got = v16._v16.call(f, 3)\n"
            "    assert got == 6, f'stale code returned {got} instead of 6'\n"
            "    v16.enable(warmup=1)\n"
            "    assert f(3) == 6\n"
            "    assert not v16._v16.inspect(f)['compiled']\n"
            "finally:\n"
            "    for wid in wids:\n"
            "        clr(wid)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"watcher exhaustion subprocess failed: stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )

    def test_pos_defaults_race_315t(self) -> None:
        def target(a: int, b: int = 10) -> int:
            return a + b

        self.assertEqual(target(1), 11)
        assert_native_witness(self, _v16.inspect(target), min_calls=1, label="target")
        errors: list[BaseException] = []

        def mutator() -> None:
            try:
                for step in range(200):
                    target.__defaults__ = (20,) if step % 2 == 0 else (10,)
            except BaseException as exc:  # noqa: BLE001 - capture worker thread failure
                errors.append(exc)

        def caller() -> None:
            try:
                for step in range(200):
                    got = target(step)
                    if got not in (step + 10, step + 20):
                        raise AssertionError(f"bad result {got} for step={step}")
            except BaseException as exc:  # noqa: BLE001 - capture worker thread failure
                errors.append(exc)

        ts = [threading.Thread(target=mutator), threading.Thread(target=caller)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=15)
            self.assertFalse(t.is_alive(), "default-arg race thread hung")
        self.assertEqual(errors, [])
        t_info = _v16.inspect(target)
        # INTENTIONALLY_UNCOMPILABLE: invalidated after __defaults__ mutation storm
        self.assertFalse(
            t_info["compiled"],
            f"target(step) after __defaults__ mutation storm expected compiled=False, got {t_info}",
        )


if __name__ == "__main__":
    unittest.main()
