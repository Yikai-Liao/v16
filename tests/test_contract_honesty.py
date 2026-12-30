# SPDX-License-Identifier: MIT
"""Contract-honesty tests ensuring live native witnesses, zero fake telemetry, and re-specialization."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import unittest
from typing import Any

from _witness import assert_counter_deltas, assert_native_witness


def _load_v16() -> Any:
    name = os.environ.get("V16_MODULE", "").strip()
    if name:
        return importlib.import_module(name)
    return importlib.import_module("v16")


_V16 = _load_v16()


class TestContractHonesty(unittest.TestCase):
    def setUp(self) -> None:
        _V16.enable(warmup=1)

    def tearDown(self) -> None:
        _V16.disable()

    def test_polymorphic_int_and_float_both_execute_natively(self) -> None:
        def poly_add(a, b):
            return a + b

        self.assertEqual(poly_add(3, 4), 7)
        self.assertEqual(poly_add(5, 6), 11)
        info_int = _V16.inspect(poly_add)
        assert_native_witness(self, info_int, label="poly_add(int,int)")
        n_int = info_int["native_ok_returns"]

        self.assertEqual(poly_add(1.5, 2.25), 3.75)
        self.assertEqual(poly_add(4.0, 5.5), 9.5)
        info_flt = _V16.inspect(poly_add)
        assert_native_witness(self, info_flt, label="poly_add(float,float)")
        self.assertGreater(info_flt["native_ok_returns"], n_int)

    def test_unrelated_global_assignment_preserves_native_execution(self) -> None:
        ns: dict[str, Any] = {"USED": 10, "UNRELATED": 1}
        exec("def hot_g(x):\n    return x + USED\n", ns)
        fn = ns["hot_g"]
        self.assertEqual(fn(5), 15)
        self.assertEqual(fn(6), 16)
        info0 = _V16.inspect(fn)
        assert_native_witness(self, info0, label="hot_g before unrelated write")

        ns["UNRELATED"] = 999
        self.assertEqual(fn(7), 17)
        info1 = _V16.inspect(fn)
        assert_native_witness(self, info1, label="hot_g after unrelated write")
        self.assertGreater(info1["native_ok_returns"], info0["native_ok_returns"])

    def test_watched_global_mutate_fallback_restore_respecializes(self) -> None:
        ns: dict[str, Any] = {"RATE": 2}
        exec("def scaled(x):\n    return x * RATE\n", ns)
        fn = ns["scaled"]
        self.assertEqual(fn(4), 8)
        self.assertEqual(fn(5), 10)
        info0 = _V16.inspect(fn)
        assert_native_witness(self, info0, label="scaled initial")

        ns["RATE"] = 5
        self.assertEqual(fn(4), 20)
        self.assertEqual(fn(6), 30)
        info_mut = _V16.inspect(fn)
        self.assertGreater(info_mut["stock_fallbacks"], 0)

        ns["RATE"] = 2
        self.assertEqual(fn(3), 6)
        self.assertEqual(fn(7), 14)
        info_rest = _V16.inspect(fn)
        self.assertIs(info_rest.get("compiled"), True, f"did not re-specialize: {info_rest}")
        self.assertGreater(info_rest["native_ok_returns"], info0["native_ok_returns"])

    def test_disable_then_enable_rehooks_preexisting_hot_fn(self) -> None:
        def f_rehook(a: int, b: int) -> int:
            return a + b * 2

        self.assertEqual(f_rehook(1, 2), 5)
        self.assertEqual(f_rehook(3, 4), 11)
        info0 = _V16.inspect(f_rehook)
        assert_native_witness(self, info0, label="f_rehook initial")

        _V16.disable()
        self.assertEqual(f_rehook(2, 3), 8)
        _V16.enable(warmup=1)
        self.assertEqual(f_rehook(5, 6), 17)
        self.assertEqual(f_rehook(7, 8), 23)
        info1 = _V16.inspect(f_rehook)
        assert_native_witness(self, info1, label="f_rehook after re-enable")
        self.assertGreater(info1["native_ok_returns"], info0["native_ok_returns"])

    def test_explicit_call_respects_watched_global_mutation(self) -> None:
        ns: dict[str, Any] = {"FACTOR": 3}
        exec("def mul_g(x):\n    return x * FACTOR\n", ns)
        fn = ns["mul_g"]
        call_fn = getattr(_V16, "call", None) or getattr(getattr(_V16, "_v16", None), "call", None)
        if call_fn is not None:
            self.assertEqual(call_fn(fn, 7), 21)
            self.assertEqual(call_fn(fn, 8), 24)
            info0 = _V16.inspect(fn)
            assert_native_witness(self, info0, label="mul_g explicit call")
            ns["FACTOR"] = 11
            self.assertEqual(call_fn(fn, 7), 77)
        else:
            self.assertEqual(fn(7), 21)
            self.assertEqual(fn(8), 24)
            info0 = _V16.inspect(fn)
            assert_native_witness(self, info0, label="mul_g direct call")
            ns["FACTOR"] = 11
            self.assertEqual(fn(7), 77)

    def test_math_floor_exact_int_above_2_pow_53_native(self) -> None:
        ns: dict[str, Any] = {"math": math}
        exec(
            "def f_floor(x):\n    return math.floor(x)\n"
            "def f_ceil(x):\n    return math.ceil(x)\n",
            ns,
        )
        f_floor, f_ceil = ns["f_floor"], ns["f_ceil"]
        edge = (1 << 53) + 1
        neg_edge = -((1 << 53) + 1)
        for fn, val in ((f_floor, edge), (f_floor, neg_edge), (f_ceil, edge)):
            got = fn(val)
            self.assertEqual(got, val)
            self.assertIs(type(got), int)
            self.assertEqual(fn(val), val)
            assert_native_witness(self, _V16.inspect(fn), label=f"{fn.__name__}({val})")

    def test_loop_with_guard_reports_nonzero_guards_in_loop(self) -> None:
        def guarded_loop(n: int, step: int) -> float:
            acc = 0.0
            for i in range(n):
                acc += step / (i + 1)
            return acc

        def guard_free_loop(n: int) -> int:
            acc = 0
            for i in range(n):
                acc ^= i
            return acc

        self.assertAlmostEqual(guarded_loop(10, 3), sum(3 / (i + 1) for i in range(10)))
        self.assertAlmostEqual(guarded_loop(12, 2), sum(2 / (i + 1) for i in range(12)))
        guarded_info = _V16.inspect(guarded_loop)
        assert_native_witness(self, guarded_info, min_calls=2, label="guarded_loop")
        self.assertGreater(
            guarded_info["guards_in_loop"],
            0,
            f"expected guarded loop guards_in_loop > 0: {guarded_info}",
        )
        self.assertGreater(
            guarded_info["compile_metrics"]["guards_in_loop"],
            0,
            f"expected guarded loop compile_metrics.guards_in_loop > 0: {guarded_info}",
        )

        self.assertEqual(guard_free_loop(10), 0 ^ 1 ^ 2 ^ 3 ^ 4 ^ 5 ^ 6 ^ 7 ^ 8 ^ 9)
        self.assertEqual(guard_free_loop(16), 0)
        free_info = _V16.inspect(guard_free_loop)
        assert_native_witness(self, free_info, min_calls=2, label="guard_free_loop")
        self.assertEqual(
            free_info["guards_in_loop"],
            0,
            f"expected guard-free loop guards_in_loop == 0: {free_info}",
        )
        self.assertEqual(
            free_info["compile_metrics"]["guards_in_loop"],
            0,
            f"expected guard-free loop compile_metrics.guards_in_loop == 0: {free_info}",
        )

    def test_non_ascii_global_mutation_invalidates(self) -> None:
        ns: dict[str, Any] = {"é": 2}
        exec("def add_non_ascii(x):\n    return x + é\n", ns)
        fn = ns["add_non_ascii"]
        self.assertEqual(fn(1), 3)
        self.assertEqual(fn(4), 6)
        assert_native_witness(self, _V16.inspect(fn), label="add_non_ascii initial")

        ns["é"] = 9
        self.assertEqual(fn(1), 10)
        self.assertEqual(fn(2), 11)
        self.assertGreaterEqual(_V16.inspect(fn)["stock_fallbacks"], 1)

    def test_nested_while_loop_guard_before_inner_loop_counts_guards_in_loop(self) -> None:
        def nested_guard(n: int, a: int, b: int) -> float:
            acc = 0.0
            i = 0
            while i < n:
                acc += a / b
                j = 0
                while j < n:
                    acc += j
                    j += 1
                i += 1
            return acc

        expected = sum((7 / 2) + sum(range(4)) for _ in range(4))
        self.assertAlmostEqual(nested_guard(4, 7, 2), expected)
        self.assertAlmostEqual(nested_guard(4, 7, 2), expected)
        info = _V16.inspect(nested_guard)
        assert_native_witness(self, info, label="nested_guard")
        self.assertGreater(info["guards_in_loop"], 0, f"expected guards_in_loop > 0: {info}")

    def test_explicit_call_under_enable_single_deopt_and_fallback_telemetry(self) -> None:
        call_fn = getattr(_V16, "call", None) or getattr(getattr(_V16, "_v16", None), "call", None)
        self.assertIsNotNone(call_fn, "expected v16._v16.call")

        def ovf_add(a: int, b: int) -> int:
            return a + b

        self.assertEqual(call_fn(ovf_add, 3, 4), 7)
        info0 = _V16.inspect(ovf_add)
        assert_native_witness(self, info0, label="ovf_add_warm")
        self.assertTrue(info0["vectorcall_bound"], f"ovf_add must be hooked under enable(): {info0}")

        # Single overflow call under enable(warmup=1) must increment deopt_exits by exactly 1.
        res_ovf = call_fn(ovf_add, 2**62, 2**62)
        self.assertEqual(res_ovf, 2**63)
        self.assertIs(type(res_ovf), int)
        info1 = _V16.inspect(ovf_add)
        assert_counter_deltas(
            self,
            info0,
            info1,
            native_ok_returns=0,
            deopt_exits=1,
            stock_fallbacks=0,
            label="single overflow deopt",
        )

        # Single bool fallback call under enable(warmup=1) must increment stock_fallbacks by exactly 1.
        res_bool = call_fn(ovf_add, True, False)
        self.assertEqual(res_bool, 1)
        self.assertIs(type(res_bool), int)
        info2 = _V16.inspect(ovf_add)
        assert_counter_deltas(
            self,
            info1,
            info2,
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=1,
            label="single bool fallback",
        )


if __name__ == "__main__":
    unittest.main()
