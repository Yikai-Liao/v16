# SPDX-License-Identifier: MIT
"""Live CPython 3.15 integration tests for Rust Slice 1B (`_v16_rs`)."""

from __future__ import annotations

import gc
import math
import pathlib
import struct
import sys
import threading
import types
import unittest

import _v16_rs


def _fhex(x: float) -> str:
    return "nan" if math.isnan(x) else struct.pack("!d", x).hex()


class _MyInt(int):
    def __add__(self, other: object) -> object:
        return _MyInt(int(self) + int(other) + 100)  # type: ignore[arg-type]


class TestRustSlice1B(unittest.TestCase):
    def setUp(self) -> None:
        _v16_rs.enable(warmup=1)

    def tearDown(self) -> None:
        _v16_rs.disable()

    def test_abi_layout_contract(self) -> None:
        layout = _v16_rs.abi_layout()
        self.assertEqual(layout["py_major"], sys.version_info.major)
        self.assertEqual(layout["py_minor"], sys.version_info.minor)
        self.assertGreater(layout["struct_size"], 0)
        self.assertGreater(layout["caps"], 0)
        self.assertEqual(layout["iter_stack_slots"], 2)

    def test_cfg_if_elif_else_for_while_and_tuple_swap(self) -> None:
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
            info = _v16_rs.inspect(fn)
            self.assertTrue(info["compiled"], f"{fn.__name__} did not compile")
            self.assertGreater(info["native_ok_returns"], 0)
            self.assertEqual(info["guards_in_loop"], 0)

    def test_store_fast_store_fast_and_pair_return_order(self) -> None:
        def swap_pair(a: int, b: float) -> tuple[float, int]:
            x, y = a, b
            x, y = y, x
            return (x, y)

        res = swap_pair(7, -0.0)
        self.assertEqual(_fhex(res[0]), _fhex(-0.0))
        self.assertEqual(res[1], 7)
        self.assertIs(type(res[0]), float)
        self.assertIs(type(res[1]), int)
        self.assertTrue(_v16_rs.inspect(swap_pair)["compiled"])

    def test_f64_libm_and_domain_deopts(self) -> None:
        def math_kernel(a: float, b: float) -> tuple[float, int]:
            h = math.hypot(a, b)
            s = math.sin(a) + math.cos(b) + math.fabs(a) + math.sqrt(abs(b))
            q = math.floor(s) + math.ceil(h)
            return (h + s, q)

        got = math_kernel(1.25, -2.5)
        _v16_rs.disable()
        exp = math_kernel(1.25, -2.5)
        _v16_rs.enable(warmup=1)
        self.assertEqual(_fhex(got[0]), _fhex(exp[0]))
        self.assertEqual(got[1], exp[1])
        self.assertIs(type(got[1]), int)

        def sin_fn(x: float) -> float:
            return math.sin(x)

        self.assertEqual(_fhex(sin_fn(0.5)), _fhex(math.sin(0.5)))
        with self.assertRaises(ValueError):
            sin_fn(float("inf"))

        def sqrt_fn(x: float) -> float:
            return math.sqrt(x)

        self.assertEqual(_fhex(sqrt_fn(-0.0)), _fhex(-0.0))
        with self.assertRaises(ValueError):
            sqrt_fn(-1.0)

        self.assertTrue(_v16_rs.inspect(math_kernel)["compiled"])

    def test_global_builtin_and_math_shadow_invalidation(self) -> None:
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
        inv0 = _v16_rs.stats()["watcher_invalidations"]

        ns["range"] = lambda n: [i + 1 for i in range(n)]
        ns["abs"] = lambda x: x * 10
        ns["math"] = types.SimpleNamespace(sqrt=lambda x: 0.25)

        self.assertEqual(f_range(4), 10)  # type: ignore[operator]
        self.assertEqual(f_abs(2), 21)  # type: ignore[operator]
        self.assertEqual(f_math(9.0), 0.25)  # type: ignore[operator]
        self.assertGreaterEqual(_v16_rs.stats()["watcher_invalidations"], inv0 + 3)

    def test_modify_defaults_and_modify_code_invalidation(self) -> None:
        def f_def(a: int, b: int = 1) -> int:
            return a + b

        self.assertEqual(f_def(5), 6)
        f_def.__defaults__ = (100,)
        self.assertEqual(f_def(5), 105)
        self.assertEqual(f_def(-9223372036854775808), -9223372036854775708)
        self.assertEqual(f_def((1 << 62) - 1), (1 << 62) + 99)

        def f_code(a: int, b: int) -> int:
            return a + b

        def f_alt(a: int, b: int) -> int:
            return a * b

        self.assertEqual(f_code(3, 4), 7)
        self.assertTrue(_v16_rs.inspect(f_code)["compiled"])
        f_code.__code__ = f_alt.__code__
        self.assertEqual(f_code(3, 4), 12)
        # INTENTIONALLY_UNCOMPILABLE: invalidated after __code__ replacement
        self.assertFalse(_v16_rs.inspect(f_code)["compiled"])

    def test_worker_thread_eval_breaker_and_monitoring_detach(self) -> None:
        def hot_sum(n: int) -> int:
            acc = 0
            for i in range(n):
                acc += i
            return acc

        results: list[int] = []

        def worker() -> None:
            for _ in range(10):
                results.append(hot_sum(100))

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        self.assertEqual(results, [4950] * 10)
        self.assertTrue(_v16_rs.inspect(hot_sum)["compiled"])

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

    def test_myint_bool_refcount_list_overwrite_and_destroy_stress(self) -> None:
        def add2(a: int, b: int) -> int:
            return a + b

        self.assertEqual(add2(3, 4), 7)
        mi = _MyInt(5)
        r_mi = add2(mi, 2)
        self.assertEqual(r_mi, 107)
        self.assertIs(type(r_mi), _MyInt)
        r_b = add2(True, False)
        self.assertEqual(r_b, 1)
        self.assertIs(type(r_b), int)
        self.assertGreaterEqual(_v16_rs.inspect(add2)["stock_fallbacks"], 2)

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
        self.assertFalse(_v16_rs.inspect(uncomp)["compiled"])

        if sys.platform.startswith("linux"):
            maps = pathlib.Path("/proc/self/maps").read_text(encoding="utf-8")
            rwx = [
                line for line in maps.splitlines()
                if len(line.split()) >= 2 and "w" in line.split()[1] and "x" in line.split()[1]
            ]
            self.assertEqual(rwx, [], f"found RWX mappings: {rwx}")


if __name__ == "__main__":
    unittest.main()
