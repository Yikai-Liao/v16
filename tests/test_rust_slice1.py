# SPDX-License-Identifier: MIT
"""Live CPython 3.15 integration tests for Rust Slice 1B (`v16._v16`)."""

from __future__ import annotations

import gc
import math
import pathlib
import struct
import sys
import textwrap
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

        def octet_box(a, b, c):
            return a + 1, b + 1.0, not c, a + 2, b + 2.0, not c, a + 3, b + 3.0

        want_box_tys = (int, float, bool, int, float, bool, int, float)
        for _ in range(16):
            self.assertEqual(octet(1, 2.5, True), (1, 2.5, True, 1, 2.5, True, 1, 2.5))
            for flag in (True, False):
                got_box = octet_box(1, 2.5, flag)
                want_box = (2, 3.5, not flag, 3, 4.5, not flag, 4, 5.5)
                self.assertEqual(got_box, want_box)
                self.assertEqual(tuple(map(type, got_box)), want_box_tys, got_box)
        assert_native_witness(self, v16.inspect(octet))
        dh_pre = _v16.stats()["direct_hot_hits"]
        for i in range(8):
            flag = (i & 1) == 0
            got_box = octet_box(1, 2.5, flag)
            want_box = (2, 3.5, not flag, 3, 4.5, not flag, 4, 5.5)
            self.assertEqual(got_box, want_box)
            self.assertEqual(tuple(map(type, got_box)), want_box_tys, got_box)
        dh_post = _v16.stats()["direct_hot_hits"]
        assert_native_witness(self, v16.inspect(octet_box))
        if not sys._is_gil_enabled():
            self.assertGreaterEqual(dh_post - dh_pre, 8)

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
            self.assertGreater(
                info["guards_in_loop"], 0, f"{name} expected guards_in_loop > 0"
            )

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
        self.assertNotEqual(_fhex(got4[3]), _fhex(0.0))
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


class TestReturnIdentityAndCredit(unittest.TestCase):
    def setUp(self) -> None:
        _v16.enable(warmup=1)

    def tearDown(self) -> None:
        _v16.disable()

    def test_ret_identity_and_nan_lookup(self) -> None:
        def id_fn(x):
            return x

        def dup_arg(x):
            return x, x

        def swap_id(a, b):
            x, y = a, b
            x, y = y, x
            return x, y

        nan = float("nan")
        neg0 = -0.0
        big = int("100001")
        mid = int("1001")
        table = {nan: 1}
        for sample in (nan, neg0, big, mid, True):
            got = id_fn(sample)
            self.assertIs(got, sample, f"id_fn({sample!r}) lost object identity")
            pair = dup_arg(sample)
            self.assertIs(pair[0], sample, f"dup_arg[0]({sample!r}) lost identity")
            self.assertIs(pair[1], sample, f"dup_arg[1]({sample!r}) lost identity")
        self.assertEqual(table[id_fn(nan)], 1)
        self.assertEqual(table[dup_arg(nan)[0]], 1)
        self.assertEqual(_fhex(id_fn(neg0)), _fhex(-0.0))
        sw = swap_id(nan, big)
        self.assertIs(sw[0], big)
        self.assertIs(sw[1], nan)
        self.assertEqual(table[sw[1]], 1)
        for name, fn, n in (("id_fn", id_fn, 7), ("dup_arg", dup_arg, 6), ("swap_id", swap_id, 1)):
            assert_native_witness(self, _v16.inspect(fn), min_calls=n, label=name)

    def test_ret_share_vs_fresh_eval(self) -> None:
        def shared_f(x: float) -> tuple[float, float]:
            y = x + 1.0
            return y, y

        def fresh_f(x: float) -> tuple[float, float]:
            return x + 1.0, x + 1.0

        def shared_i(x: int) -> tuple[int, int]:
            y = x + 1
            return y, y

        def fresh_i(x: int) -> tuple[int, int]:
            return x + 1, x + 1

        def add_zero(x: int) -> int:
            return x + 0

        def mul_one(x: int) -> int:
            return x * 1

        def const_pair() -> tuple[int, int]:
            p = 100001
            q = 100001
            return p, q

        def zero_signs() -> tuple[float, float]:
            a = -0.0
            b = 0.0
            return a, b

        sf = shared_f(1.5)
        ff = fresh_f(1.5)
        big_in = int("100000")
        big = int("100001")
        si = shared_i(big_in)
        fi = fresh_i(big_in)
        self.assertIs(sf[0], sf[1], "shared_f must share one object")
        self.assertIsNot(ff[0], ff[1], "fresh_f must not GVN-merge distinct evals")
        self.assertIs(si[0], si[1], "shared_i must share one object")
        self.assertIsNot(fi[0], fi[1], "fresh_i must not GVN-merge distinct evals")
        self.assertIsNot(add_zero(big), big, "add_zero must return fresh int")
        self.assertIs(type(add_zero(True)), int)
        self.assertIsNot(mul_one(big), big, "mul_one must return fresh int")
        cp = const_pair()
        self.assertIs(cp[0], cp[1], "const_pair must share co_consts int")
        zs = zero_signs()
        self.assertIsNot(zs[0], zs[1])
        self.assertNotEqual(_fhex(zs[0]), _fhex(zs[1]))
        for fn in (shared_f, fresh_f, shared_i, fresh_i, add_zero, mul_one, const_pair, zero_signs):
            assert_native_witness(self, _v16.inspect(fn), min_calls=1, label=fn.__name__)

    def test_ret_phi_identity_and_credit(self) -> None:
        def pick_phi_f(x: float, c: bool) -> float:
            return x if c else 0.0

        def pick_phi_i(x: int, c: bool) -> int:
            return x if c else 0

        def loop_phi_i(x: int, lim: int) -> int:
            while x < lim:
                x += 2
            return x

        def const_phi_tup(c: bool) -> tuple[float, float]:
            x = 1.5
            y = x if c else 2.5
            return x, y

        def branch_recipe(x: float, c: bool) -> tuple[float, float]:
            a = x + 1.0
            return (a, a) if c else (x + 1.0, x + 1.0)

        nan = float("nan")
        big = int("100001")
        self.assertIs(pick_phi_f(nan, True), nan)
        self.assertEqual({nan: 1}[pick_phi_f(nan, True)], 1)
        self.assertIs(pick_phi_i(big, True), big)
        ct = const_phi_tup(True)
        self.assertIs(ct[0], ct[1])
        br_t = branch_recipe(1.5, True)
        br_f = branch_recipe(1.5, False)
        self.assertIs(br_t[0], br_t[1])
        self.assertIsNot(br_f[0], br_f[1])
        # Small int succeeds natively; uncached int falls back without native credit.
        self.assertEqual(loop_phi_i(1, 5), 5)
        pre = _v16.inspect(loop_phi_i)
        assert_native_witness(self, pre, min_calls=1, label="loop_phi_i_small")
        got_big = loop_phi_i(big, 10)
        post = _v16.inspect(loop_phi_i)
        self.assertIs(got_big, big)
        self.assertEqual(
            post["native_ok_returns"],
            pre["native_ok_returns"],
            f"CheckSmallI64 fallback must not credit native_ok_returns: pre={pre} post={post}",
        )
        self.assertEqual(
            post["deopt_exits"],
            pre["deopt_exits"] + 1,
            f"CheckSmallI64 fallback must record deopt_exit: pre={pre} post={post}",
        )

    def test_ret_global_abs_and_tup(self) -> None:
        ns: dict[str, object] = {
            "G_BIG": int("100001"),
            "G_FLT": 1.5,
        }
        exec(
            textwrap.dedent("""
                def ret_g_big():
                    return G_BIG

                def ret_g_flt():
                    return G_FLT

                def use_g_big(x: int) -> int:
                    return x + G_BIG

                def abs_i(x: int) -> int:
                    return abs(x)

                def abs_g():
                    return abs(G_BIG)

                def abs_after_add(x: int) -> tuple[int, int]:
                    y = x + 1
                    return y, abs(y)

                def abs_dup_eval(x: int) -> tuple[int, int]:
                    y = x + 1
                    return abs(y), abs(y)

                def phi_val_pair(x: int, c: bool) -> tuple[int, int]:
                    a = x + 1
                    b = a if c else x + 2
                    return a, b

                def tup_ambig_const(c: bool) -> tuple[int, int]:
                    a = 100001 if c else 100002
                    b = 100001 if c else 100003
                    return a, b

                def arg_and_abs(x: int) -> tuple[int, int]:
                    return x, abs(x)

                def arg_and_const_i(x: int) -> tuple[int, int]:
                    return x, 100001

                def arg_and_small_i(x: int) -> tuple[int, int]:
                    return x, 0

                def pair_op(x: int) -> tuple[int, int]:
                    y = x + 1
                    return y, op(y)

                def pair_op2(x: int) -> tuple[int, int]:
                    y = x + 1
                    return y, op2(y)

                def pair_mc(x):
                    return x, op_mc(100001)
            """),
            ns,
        )
        ns["op"] = int
        ns["op2"] = abs
        ns["op_mc"] = int
        big = ns["G_BIG"]
        flt = ns["G_FLT"]
        ret_g_big = ns["ret_g_big"]
        ret_g_flt = ns["ret_g_flt"]
        use_g_big = ns["use_g_big"]
        abs_i = ns["abs_i"]
        abs_g = ns["abs_g"]
        abs_after_add = ns["abs_after_add"]
        abs_dup_eval = ns["abs_dup_eval"]
        phi_val_pair = ns["phi_val_pair"]
        tup_ambig_const = ns["tup_ambig_const"]
        arg_and_abs = ns["arg_and_abs"]
        arg_and_const_i = ns["arg_and_const_i"]
        arg_and_small_i = ns["arg_and_small_i"]
        pair_op = ns["pair_op"]
        pair_op2 = ns["pair_op2"]
        pair_mc = ns["pair_mc"]
        for fn, want in ((ret_g_big, big), (ret_g_flt, flt), (abs_g, big)):
            got = fn()  # type: ignore[operator]
            self.assertIs(got, want, f"{fn.__name__}() lost global identity")
            nat = _v16.inspect(fn)["native_ok_returns"]
            self.assertEqual(nat, 0, f"{fn.__name__}() native_ok_returns={nat} want=0")
        self.assertEqual(use_g_big(2), 100003)  # type: ignore[operator]
        assert_native_witness(self, _v16.inspect(use_g_big), min_calls=1, label="use_g_big")
        self.assertEqual(abs_i(-100001), 100001)  # type: ignore[operator]
        pre = _v16.inspect(abs_i)
        assert_native_witness(self, pre, min_calls=1, label="abs_i_neg")
        self.assertIs(abs_i(big), big)  # type: ignore[operator]
        post = _v16.inspect(abs_i)
        self.assertEqual(post["native_ok_returns"], pre["native_ok_returns"])
        self.assertEqual(post["deopt_exits"], pre["deopt_exits"] + 1)
        self.assertIs(type(abs_i(True)), int)  # type: ignore[operator]
        def multi_abs(x: int, flag: bool) -> int:
            if flag:
                return abs(x)
            return abs(abs(x))

        self.assertEqual(multi_abs(-100001, True), 100001)
        self.assertEqual(multi_abs(-100001, False), 100001)
        ma_pre = _v16.inspect(multi_abs)
        assert_native_witness(self, ma_pre, min_calls=2, label="multi_abs_neg")
        self.assertIs(multi_abs(big, True), big)
        self.assertIs(multi_abs(big, False), big)
        ma_post = _v16.inspect(multi_abs)
        self.assertEqual(ma_post["native_ok_returns"], ma_pre["native_ok_returns"], ma_post)
        self.assertEqual(ma_post["deopt_exits"], ma_pre["deopt_exits"] + 2, ma_post)
        for fn, args in (
            (abs_after_add, (100000,)),
            (abs_dup_eval, (100000,)),
            (phi_val_pair, (100000, True)),
            (tup_ambig_const, (True,)),
        ):
            pair = fn(*args)  # type: ignore[operator]
            self.assertIs(pair[0], pair[1], f"{fn.__name__}{args!r} must preserve tuple identity")
            nat = _v16.inspect(fn)["native_ok_returns"]
            self.assertEqual(nat, 0, f"{fn.__name__}{args!r} native_ok_returns={nat} want=0")
        # LWURj: BoxErr::Fallback after a forwarded arg slot must deopt cleanly with balanced rc.
        neg_big = int("-100001")
        rc_neg = sys.getrefcount(neg_big)
        na, nb = arg_and_abs(neg_big)  # type: ignore[operator]
        self.assertIs(na, neg_big)
        self.assertEqual(nb, 100001)
        self.assertIsNot(nb, neg_big)
        del na, nb
        self.assertEqual(sys.getrefcount(neg_big), rc_neg)
        aa_pre = _v16.inspect(arg_and_abs)
        assert_native_witness(self, aa_pre, min_calls=1, label="arg_and_abs_neg")
        rc_big = sys.getrefcount(big)
        pa, pb = arg_and_abs(big)  # type: ignore[operator]
        self.assertIs(pa, big)
        self.assertIs(pb, big)
        del pa, pb
        self.assertEqual(sys.getrefcount(big), rc_big)
        aa_post = _v16.inspect(arg_and_abs)
        self.assertEqual(aa_post["native_ok_returns"], aa_pre["native_ok_returns"], aa_post)
        self.assertEqual(aa_post["deopt_exits"], aa_pre["deopt_exits"] + 1, aa_post)
        # LWURb: tuple mixing Arg and non-small Const must preserve identity; LoadSmallInt stays native.
        ci_val = next(c for c in arg_and_const_i.__code__.co_consts if c == 100001)  # type: ignore[attr-defined]
        cia, cib = arg_and_const_i(ci_val)  # type: ignore[operator]
        self.assertIs(cia, cib)
        self.assertEqual(_v16.inspect(arg_and_const_i)["native_ok_returns"], 0)
        sia, sib = arg_and_small_i(0)  # type: ignore[operator]
        self.assertIs(sia, sib)
        assert_native_witness(self, _v16.inspect(arg_and_small_i), min_calls=1, label="arg_small_i")
        # LWURf: op = int -> abs -> int must recover native tuple returns when op returns to int.
        o1a, o1b = pair_op(100000)  # type: ignore[operator]
        self.assertIs(o1a, o1b)
        po_pre = _v16.inspect(pair_op)
        assert_native_witness(self, po_pre, min_calls=1, label="pair_op_int")
        ns["op"] = abs
        o2a, o2b = pair_op(100000)  # type: ignore[operator]
        self.assertIs(o2a, o2b)
        po_mid = _v16.inspect(pair_op)
        self.assertEqual(po_mid["native_ok_returns"], po_pre["native_ok_returns"], po_mid)
        ns["op"] = int
        o3a, o3b = pair_op(100000)  # type: ignore[operator]
        self.assertIs(o3a, o3b)
        po_post = _v16.inspect(pair_op)
        self.assertEqual(po_post["native_ok_returns"], po_mid["native_ok_returns"] + 1, po_post)
        p2a, p2b = pair_op2(100000)  # type: ignore[operator]
        self.assertIs(p2a, p2b)
        p2_pre = _v16.inspect(pair_op2)
        self.assertEqual(p2_pre["native_ok_returns"], 0, p2_pre)
        # LWbSj: float call stays native while int signature is blocked by op2=abs.
        p2f_a, p2f_b = pair_op2(1.5)  # type: ignore[operator]
        self.assertEqual((p2f_a, p2f_b), (2.5, 2.5))
        p2_flt = _v16.inspect(pair_op2)
        self.assertEqual(p2_flt["native_ok_returns"], p2_pre["native_ok_returns"] + 1, p2_flt)
        ns["op2"] = int
        p2r_a, p2r_b = pair_op2(100000)  # type: ignore[operator]
        self.assertIs(p2r_a, p2r_b)
        p2c, p2d = pair_op2(100000)  # type: ignore[operator]
        self.assertIs(p2c, p2d)
        p2_post = _v16.inspect(pair_op2)
        self.assertIs(p2_post["compiled"], True, p2_post)
        self.assertEqual(p2_post["native_ok_returns"], p2_flt["native_ok_returns"] + 1, p2_post)
        self.assertEqual(p2_post["stock_fallbacks"], p2_flt["stock_fallbacks"] + 1, p2_post)
        self.assertEqual(p2_post["deopt_exits"], 0, p2_post)
        # LWbSj: mixed-const operand with op_mc=int keeps float native and recovers on op_mc=float.
        mc_ci = next(c for c in pair_mc.__code__.co_consts if c == 100001)  # type: ignore[attr-defined]
        mca, mcb = pair_mc(mc_ci)  # type: ignore[operator]
        self.assertIs(mca, mcb)
        mc_pre = _v16.inspect(pair_mc)
        self.assertEqual(mc_pre["native_ok_returns"], 0, mc_pre)
        mcf_a, mcf_b = pair_mc(1.5)  # type: ignore[operator]
        self.assertEqual((mcf_a, mcf_b), (1.5, 100001))
        self.assertIs(type(mcf_a), float)
        self.assertIs(type(mcf_b), int)
        mc_flt = _v16.inspect(pair_mc)
        self.assertEqual(mc_flt["native_ok_returns"], mc_pre["native_ok_returns"] + 1, mc_flt)
        ns["op_mc"] = float
        self.assertEqual(pair_mc(100000), (100000, 100001.0))  # type: ignore[operator]
        mci_a, mci_b = pair_mc(100000)  # type: ignore[operator]
        self.assertEqual((mci_a, mci_b), (100000, 100001.0))
        self.assertIs(type(mci_a), int)
        self.assertIs(type(mci_b), float)
        mc_post = _v16.inspect(pair_mc)
        self.assertEqual(mc_post["native_ok_returns"], mc_flt["native_ok_returns"] + 1, mc_post)
        # LWbSm: churned abs-tuple functions must not block surviving recovery on op mutation.
        surv_ns: dict[str, object] = {"op_s": abs}
        exec("def surv(x: int) -> tuple[int, int]:\n    y = x + 1\n    return y, op_s(y)\n", surv_ns)
        surv = surv_ns["surv"]
        sa0, sb0 = surv(100000)  # type: ignore[operator]
        self.assertIs(sa0, sb0)
        self.assertEqual(_v16.inspect(surv)["native_ok_returns"], 0)
        for churn_i in range(250):
            tmp_ns: dict[str, object] = {}
            exec("def tf(x: int) -> tuple[int, int]:\n    y = x + 1\n    return y, abs(y)\n", tmp_ns)
            tf = tmp_ns["tf"]
            ta, tb = tf(100000)  # type: ignore[operator]
            self.assertIs(ta, tb, f"churn_i={churn_i} x=100000 got=({ta!r}, {tb!r})")
        surv_ns["op_s"] = int
        sa1, sb1 = surv(100000)  # type: ignore[operator]
        self.assertIs(sa1, sb1)
        self.assertEqual(_v16.inspect(surv)["native_ok_returns"], 1)
        # LWkcU: explicit _v16.call honors valid global & blocked_sigs blocks past 8 calls and recovers.
        flag_val = int("100001")
        ex_ns: dict[str, object] = {"FLAG": flag_val, "op_c": abs}
        exec(
            "def flag_fn():\n    return FLAG\n"
            "def pair_c(x: int) -> tuple[int, int]:\n    y = x + 1\n    return y, op_c(y)\n",
            ex_ns,
        )
        flag_fn, pair_c = ex_ns["flag_fn"], ex_ns["pair_c"]
        lifts0 = _v16.stats()["lift_attempts"]
        for k in range(12):
            got_f = _v16.call(flag_fn)  # type: ignore[arg-type]
            self.assertIs(got_f, flag_val, f"flag call={k} got={got_f!r}")
        self.assertLessEqual(_v16.stats()["lift_attempts"] - lifts0, 2)
        self.assertEqual(_v16.inspect(flag_fn)["native_ok_returns"], 0)
        ex_ns["FLAG"] = True
        self.assertIs(_v16.call(flag_fn), True)  # type: ignore[arg-type]
        self.assertEqual(_v16.inspect(flag_fn)["native_ok_returns"], 1)
        lifts1 = _v16.stats()["lift_attempts"]
        for k in range(12):
            pca, pcb = _v16.call(pair_c, 100000)  # type: ignore[arg-type]
            self.assertIs(pca, pcb, f"pair_c call={k} got=({pca!r}, {pcb!r})")
        self.assertLessEqual(_v16.stats()["lift_attempts"] - lifts1, 2)
        self.assertEqual(_v16.inspect(pair_c)["native_ok_returns"], 0)
        ex_ns["op_c"] = int
        pcr_a, pcr_b = _v16.call(pair_c, 100000)  # type: ignore[arg-type]
        self.assertIs(pcr_a, pcr_b)
        self.assertEqual(_v16.inspect(pair_c)["native_ok_returns"], 1)
        # LWsBP: plain mixed-const tuple caches default-sig refusal across explicit _v16.call.
        def plain_mc(x: int) -> tuple[int, int]:
            return x, 100001

        pm_val = next(c for c in plain_mc.__code__.co_consts if c == 100001)
        lifts_pm = _v16.stats()["lift_attempts"]
        for k in range(12):
            pma, pmb = _v16.call(plain_mc, pm_val)
            self.assertIs(pma, pmb, f"plain_mc call={k} got=({pma!r}, {pmb!r})")
        self.assertLessEqual(_v16.stats()["lift_attempts"] - lifts_pm, 2)
        self.assertEqual(_v16.inspect(plain_mc)["native_ok_returns"], 0)
        # LWsBK: scalar identity refusals retain callable op epoch (no retry on unrelated writes).
        sc_ns: dict[str, object] = {"G": int("100001"), "op_g": int, "UNREL": 0, "op_alt": abs}
        exec(
            "def conv_g():\n    return op_g(G)\n"
            "def alt_op(x: int, flag: bool) -> int:\n"
            "    if flag:\n        return x\n    return op_alt(x)\n",
            sc_ns,
        )
        conv_g, alt_op = sc_ns["conv_g"], sc_ns["alt_op"]
        self.assertIs(conv_g(), sc_ns["G"])  # type: ignore[operator]
        cg_lifts = _v16.stats()["lift_attempts"]
        sc_ns["UNREL"] = 1
        self.assertIs(conv_g(), sc_ns["G"])  # type: ignore[operator]
        self.assertEqual(_v16.stats()["lift_attempts"], cg_lifts)
        self.assertEqual(_v16.inspect(conv_g)["native_ok_returns"], 0)
        sc_ns["op_g"] = float
        self.assertEqual(conv_g(), 100001.0)  # type: ignore[operator]
        self.assertEqual(_v16.inspect(conv_g)["native_ok_returns"], 1)
        self.assertIs(alt_op(sc_ns["G"], True), sc_ns["G"])  # type: ignore[operator]
        ao_lifts = _v16.stats()["lift_attempts"]
        sc_ns["UNREL"] = 2
        self.assertIs(alt_op(sc_ns["G"], True), sc_ns["G"])  # type: ignore[operator]
        self.assertEqual(_v16.stats()["lift_attempts"], ao_lifts)
        sc_ns["op_alt"] = int
        self.assertIs(alt_op(sc_ns["G"], True), sc_ns["G"])  # type: ignore[operator]
        self.assertEqual(_v16.inspect(alt_op)["native_ok_returns"], 1)
        # LWsBL: verify() while enabled leaves a retry path for numeric -> bool global recovery.
        vf_ns: dict[str, object] = {"VFLAG": int("100001")}
        exec("def vflag_fn():\n    return VFLAG\n", vf_ns)
        vflag_fn = vf_ns["vflag_fn"]
        tok = _v16._begin_verify(vflag_fn)
        try:
            self.assertIs(vflag_fn(), vf_ns["VFLAG"])  # type: ignore[operator]
        finally:
            _v16._end_verify(vflag_fn, tok)
        self.assertEqual(_v16.inspect(vflag_fn)["native_ok_returns"], 0)
        vf_ns["VFLAG"] = True
        self.assertIs(vflag_fn(), True)  # type: ignore[operator]
        self.assertEqual(_v16.inspect(vflag_fn)["native_ok_returns"], 1)

    def test_ret_fresh_float_and_range(self) -> None:
        def two_nan() -> tuple[float, float]:
            return float("nan"), float("nan")

        def two_hex_nan() -> tuple[float, float]:
            return float.fromhex("nan"), float.fromhex("nan")

        def conv_and_lit() -> tuple[float, float]:
            return float("1.5"), 1.5

        def shared_nan() -> tuple[float, float]:
            y = float("nan")
            return y, y

        def range_first_phi(x: int) -> int:
            i = x
            for i in range(x, x + 1):
                break
            return i

        def range_first_only(x: int) -> int:
            for i in range(x, x + 1):
                break
            return i

        def range_empty(x: int) -> int:
            i = x
            for i in range(x, x):
                break
            return i

        def range_later(x: int) -> int:
            i = x
            for i in range(x, x + 3):
                pass
            return i

        a, b = two_nan()
        self.assertIsNot(a, b)
        self.assertNotIn(b, {a: 1})
        ha, hb = two_hex_nan()
        self.assertIsNot(ha, hb)
        self.assertNotIn(hb, {ha: 1})
        ca, cb = conv_and_lit()
        self.assertIsNot(ca, cb)
        sa, sb = shared_nan()
        self.assertIs(sa, sb)
        self.assertIn(sb, {sa: 1})
        for fn in (two_nan, two_hex_nan, conv_and_lit, shared_nan):
            assert_native_witness(self, _v16.inspect(fn), min_calls=1, label=fn.__name__)
        big = int("100001")
        for sample in (5, big):
            want_is = sample == 5
            for fn in (range_first_only, range_first_phi):
                got = fn(sample)
                self.assertIs(
                    got is sample,
                    want_is,
                    f"{fn.__name__}({sample!r}) returned {got!r} (id={id(got)}), "
                    f"sample_id={id(sample)}, want_is={want_is}",
                )
            self.assertIs(range_empty(sample), sample)
            self.assertEqual(range_later(sample), sample + 2)
        self.assertEqual(range_first_phi(5), 5)
        self.assertEqual(range_first_only(big), big)
        self.assertEqual(_v16.inspect(range_first_only)["native_ok_returns"], 0)
        self.assertEqual(_v16.inspect(range_empty)["native_ok_returns"], 0)

    def test_ret_global_recover_and_swap(self) -> None:
        ns: dict[str, object] = {"FLAG": True}
        exec(
            textwrap.dedent("""
                def flag_fn():
                    return FLAG

                def swap_loop(a: int, b: int, n: int) -> int:
                    for _ in range(n):
                        a, b = b, a
                    return a
            """),
            ns,
        )
        flag_fn = ns["flag_fn"]
        swap_loop = ns["swap_loop"]
        self.assertIs(flag_fn(), True)  # type: ignore[operator]
        assert_native_witness(self, _v16.inspect(flag_fn), min_calls=1, label="flag_true")
        big = int("100001")
        ns["FLAG"] = big
        pre = _v16.inspect(flag_fn)
        for _ in range(2):
            self.assertIs(flag_fn(), big)  # type: ignore[operator]
        mid = _v16.inspect(flag_fn)
        self.assertEqual(mid["native_ok_returns"], pre["native_ok_returns"], mid)
        ns["FLAG"] = True
        self.assertIs(flag_fn(), True)  # type: ignore[operator]
        self.assertIs(flag_fn(), True)  # type: ignore[operator]
        post = _v16.inspect(flag_fn)
        self.assertGreater(post["native_ok_returns"], mid["native_ok_returns"], post)
        x = int("100001")
        y = int("100001")
        self.assertIsNot(x, y)
        for _ in range(3):
            self.assertIs(swap_loop(x, y, 2), x)  # type: ignore[operator]
            self.assertIs(swap_loop(x, y, 3), y)  # type: ignore[operator]
        sw_info = _v16.inspect(swap_loop)
        self.assertEqual(sw_info["native_ok_returns"], 0, sw_info)
        self.assertEqual(sw_info["deopt_exits"], 0, sw_info)

    def test_ret_branch_budget_and_phi(self) -> None:
        lines = ["def many_add(x: int) -> int:", "    y = -1"]
        for k in range(128):
            lines.append(f"    if x == {k}:")
            lines.append(f"        y = {k}")
        lines.append("    return y + 1")
        ns: dict[str, object] = {}
        exec("\n".join(lines), ns)
        many_add = ns["many_add"]
        self.assertEqual(many_add(50), 51)  # type: ignore[operator]
        assert_native_witness(self, _v16.inspect(many_add), min_calls=1, label="many_add")
        # LV-BJ: distinct same-bit NaN objects in `co_consts` must not share identity.
        def const_nan_tpl() -> tuple[float, float]:
            a = 1.25
            b = 2.5
            return a, b

        n1 = float("nan")
        n2 = float("nan")
        base_consts = const_nan_tpl.__code__.co_consts
        distinct_fn = types.FunctionType(
            const_nan_tpl.__code__.replace(
                co_consts=tuple(n1 if c == 1.25 else (n2 if c == 2.5 else c) for c in base_consts)
            ),
            const_nan_tpl.__globals__,
        )
        da, db = distinct_fn()
        self.assertIsNot(da, db)
        self.assertNotIn(db, {da: 1})
        assert_native_witness(self, _v16.inspect(distinct_fn), min_calls=1, label="distinct_nan_const")
        shared_fn = types.FunctionType(
            const_nan_tpl.__code__.replace(
                co_consts=tuple(n1 if c in (1.25, 2.5) else c for c in base_consts)
            ),
            const_nan_tpl.__globals__,
        )
        # Bytecode references two distinct `co_consts` slots holding the same `n1` object.
        sa, sb = shared_fn()
        self.assertIs(sa, sb)
        self.assertIn(sb, {sa: 1})
        assert_native_witness(self, _v16.inspect(shared_fn), min_calls=1, label="shared_nan_const")
        # LWURb: tuple mixing Arg and substituted float NaN const must preserve identity and dict key.
        def arg_const_f(x: float) -> tuple[float, float]:
            return x, 1.5

        ac_fn = types.FunctionType(
            arg_const_f.__code__.replace(
                co_consts=tuple(n1 if c == 1.5 else c for c in arg_const_f.__code__.co_consts)
            ),
            arg_const_f.__globals__,
        )
        aca, acb = ac_fn(n1)
        self.assertIs(aca, acb)
        self.assertIn(acb, {aca: 1})
        self.assertEqual(_v16.inspect(ac_fn)["native_ok_returns"], 0)
        # LWUQ5/LWbSq/LWbSr: 33-arg native calc alternates int/float in slot 32 (SigKey::overflow).
        params33 = ", ".join(f"a{i}" for i in range(33))
        c33_ns: dict[str, object] = {}
        exec(f"def calc33({params33}):\n    return a32 + 1\n", c33_ns)
        calc33 = c33_ns["calc33"]
        args33: list[object] = [10 + i for i in range(33)]
        args33[0] = 100
        for call_no, (val, want, want_ty) in enumerate(
            ((3, 4, int), (3.5, 4.5, float), (7, 8, int), (7.5, 8.5, float)),
            start=1,
        ):
            args33[32] = val
            got = calc33(*args33)  # type: ignore[operator]
            ctx = f"call={call_no} arg=32 args={args33!r}: got={got!r} ({type(got).__name__}) want={want!r}"
            self.assertIs(type(got), want_ty, ctx)
            self.assertEqual(got, want, ctx)
        c33_info = _v16.inspect(calc33)
        assert_native_witness(self, c33_info, min_calls=4, label="calc33")
        self.assertEqual(len(c33_info["entries"]), 2, c33_info)
        # LV-BR: CheckSmallI64 arg-index boundaries 15, 16, 31 inside DirectHot256 (nargs <= 32).
        for p_idx in (15, 16, 31):
            if p_idx == 31:
                params = ", ".join(f"a{i}" for i in range(32))
                src = (
                    f"def phi_p({params}):\n"
                    "    x = a31\n"
                    "    while x < 100005:\n"
                    "        x += 2\n"
                    "    return x\n"
                )
                other_args = [10 + i for i in range(32)]
                run_args = list(other_args)
                run_args[31] = 100001
                zero_big = int("100010")
                zero_args = list(other_args)
                zero_args[31] = zero_big
            else:
                params = ", ".join(f"a{i}" for i in range(p_idx + 1)) + ", lim"
                src = (
                    f"def phi_p({params}):\n"
                    f"    x = a{p_idx}\n"
                    "    while x < lim:\n"
                    "        x += 2\n"
                    "    return x\n"
                )
                other_args = [10 + i for i in range(p_idx + 1)]
                run_args = [*other_args, 100005]
                run_args[p_idx] = 100001
                zero_big = int("100001")
                zero_args = [*other_args, 10]
                zero_args[p_idx] = zero_big
            p_ns: dict[str, object] = {}
            exec(src, p_ns)
            phi_p = p_ns["phi_p"]
            # Call twice so the second call hits DirectHot256 on both GIL and 3.15t.
            for call_no in (1, 2):
                got_run = phi_p(*run_args)  # type: ignore[operator]
                self.assertEqual(
                    got_run,
                    100005,
                    f"p={p_idx} call={call_no} args={run_args!r}: got={got_run!r} want=100005",
                )
            pre = _v16.inspect(phi_p)
            assert_native_witness(self, pre, min_calls=2, label=f"phi_p{p_idx}_run")
            got_zero = phi_p(*zero_args)  # type: ignore[operator]
            self.assertIs(got_zero, zero_big, f"p={p_idx}: {got_zero!r} is not {zero_big!r}")
            post = _v16.inspect(phi_p)
            self.assertEqual(post["native_ok_returns"], pre["native_ok_returns"], f"p={p_idx}: {pre}->{post}")
            self.assertEqual(post["deopt_exits"], pre["deopt_exits"] + 1, f"p={p_idx}: {pre}->{post}")

    def test_ret_box_oom_no_credit(self) -> None:
        import os
        import shutil
        import subprocess
        import tempfile

        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        self.assertIsNotNone(cc, "C compiler required for OOM allocator probe")
        assert cc is not None
        c_src = textwrap.dedent("""
            #include <stdatomic.h>
            #include <stddef.h>
            typedef struct {
                void *ctx;
                void *(*malloc)(void *, size_t);
                void *(*calloc)(void *, size_t, size_t);
                void *(*realloc)(void *, void *, size_t);
                void (*free)(void *, void *);
            } PyMemAllocatorEx;
            extern void PyMem_GetAllocator(int domain, PyMemAllocatorEx *allocator);
            extern void PyMem_SetAllocator(int domain, PyMemAllocatorEx *allocator);
            extern void *PyObject_CallOneArg(void *callable, void *arg);
            extern void *PyLong_FromLongLong(long long v);
            extern void *PyTuple_New(long n);
            extern void PyErr_Clear(void);
            extern int PyErr_ExceptionMatches(void *exc);
            extern void *PyExc_MemoryError;
            extern void Py_DecRef(void *op);
            static PyMemAllocatorEx g_orig;
            static _Atomic int g_on = 0, g_left = 0, g_fired = 0;
            static void *oom_malloc(void *ctx, size_t size) {
                if (atomic_load(&g_on) && atomic_load(&g_left) > 0 &&
                    atomic_fetch_sub(&g_left, 1) == 1) {
                    atomic_store(&g_fired, 1);
                    return NULL;
                }
                return g_orig.malloc(ctx, size);
            }
            int probe_oom(void *fn, void *arg, int k) {
                void *keep[96];
                for (int i = 0; i < 32; i++) keep[i] = PyLong_FromLongLong((1LL << 40) + i);
                for (int i = 32; i < 64; i++) keep[i] = PyTuple_New(2);
                for (int i = 64; i < 96; i++) keep[i] = PyTuple_New(3);
                PyMem_GetAllocator(2, &g_orig);
                PyMemAllocatorEx hook = g_orig;
                hook.malloc = oom_malloc;
                PyMem_SetAllocator(2, &hook);
                atomic_store(&g_fired, 0);
                atomic_store(&g_left, k);
                atomic_store(&g_on, 1);
                void *r = PyObject_CallOneArg(fn, arg);
                atomic_store(&g_on, 0);
                atomic_store(&g_left, 0);
                int fired = atomic_load(&g_fired);
                int is_mem = (r == NULL && PyErr_ExceptionMatches(PyExc_MemoryError));
                if (r != NULL) Py_DecRef(r);
                else PyErr_Clear();
                PyMem_SetAllocator(2, &g_orig);
                for (int i = 0; i < 96; i++) {
                    if (keep[i] != NULL) Py_DecRef(keep[i]);
                }
                return (is_mem && fired) ? 1 : (r != NULL ? 0 : -1);
            }
        """)
        base_tmp = os.environ.get("TMPDIR") or None
        with tempfile.TemporaryDirectory(dir=base_tmp) as td:
            c_path = pathlib.Path(td) / "oom_probe.c"
            so_path = pathlib.Path(td) / "oom_probe.so"
            c_path.write_text(c_src)
            link = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
            subprocess.check_call([cc, "-fPIC", *link, "-O2", str(c_path), "-o", str(so_path)])
            probe = textwrap.dedent("""
                import ctypes, sys
                from v16 import _v16
                lib = ctypes.PyDLL(sys.argv[1])
                lib.probe_oom.argtypes = [ctypes.py_object, ctypes.py_object, ctypes.c_int]
                lib.probe_oom.restype = ctypes.c_int
                def slow_tup(x):
                    return x, x + (1 << 40)
                def hot_i(x):
                    return x + (1 << 40)
                def hot_tup(x):
                    return x + (1 << 40), x + (1 << 41), x + (1 << 42)
                _v16.enable(warmup=1)
                big_arg = int("100001")
                try:
                    for fn in (slow_tup, hot_i, hot_tup):
                        for _ in range(3):
                            fn(big_arg)
                    is_ft = not sys._is_gil_enabled()
                    for name, fn, ks in (
                        ("slow_tup", slow_tup, (1, 2)),
                        ("hot_i", hot_i, (1,)),
                        ("hot_tup", hot_tup, (1, 2, 3)),
                    ):
                        for k in ks:
                            pre = _v16.inspect(fn)
                            dh_pre = _v16.stats()["direct_hot_hits"]
                            rc_pre = sys.getrefcount(big_arg)
                            rc = lib.probe_oom(fn, big_arg, k)
                            post = _v16.inspect(fn)
                            dh_post = _v16.stats()["direct_hot_hits"]
                            if rc != 1:
                                raise AssertionError(f"{name} k={k}: expected MemoryError, rc={rc}")
                            if post["native_ok_returns"] != pre["native_ok_returns"]:
                                raise AssertionError(f"{name} k={k}: credited OOM {pre} -> {post}")
                            if is_ft and dh_post != dh_pre:
                                raise AssertionError(f"{name} k={k}: credited direct_hot_hits {dh_pre} -> {dh_post}")
                            if sys.getrefcount(big_arg) != rc_pre:
                                raise AssertionError(f"{name} k={k}: arg rc {rc_pre} -> {sys.getrefcount(big_arg)}")
                        pre_ok = _v16.inspect(fn)
                        fn(big_arg)
                        post_ok = _v16.inspect(fn)
                        if post_ok["native_ok_returns"] != pre_ok["native_ok_returns"] + 1:
                            raise AssertionError(f"{name}: post-OOM ok delta {pre_ok} -> {post_ok}")
                finally:
                    _v16.disable()
            """)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            proc = subprocess.run(
                [sys.executable, "-c", probe, str(so_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")


if __name__ == "__main__":
    unittest.main()
