# SPDX-License-Identifier: MIT
"""Permanent formal-verification soundness regression suite (F-01 through F-09 + Addendum #2).

Locks down every concrete counterexample from the formal-verification audits of V16,
comparing V16 JIT execution bit-for-bit against Stock CPython on return values,
exceptions, object identity (`is`), reference counts, side-effect counts, exception-path
dirty writebacks, IEEE-754 bit patterns, watcher invalidation, and memory safety.
"""

from __future__ import annotations

import array
import gc
import math
import struct
import sys
import threading
import types
import unittest

import v16
from _witness import assert_counter_deltas, assert_native_witness


def _f64_bits(x: float) -> bytes:
    assert isinstance(x, float), f"expected float, got {type(x).__name__}"
    return struct.pack("!d", x)


def _assert_ieee_equal(tc: unittest.TestCase, actual, expected, msg: str = "") -> None:
    tc.assertIs(type(actual), type(expected), msg or f"type mismatch: {type(actual)} vs {type(expected)}")
    if isinstance(expected, float):
        if math.isnan(expected):
            tc.assertTrue(math.isnan(actual), msg or f"expected NaN, got {actual!r}")
        else:
            tc.assertEqual(_f64_bits(actual), _f64_bits(expected), msg or f"bit mismatch: {actual!r} vs {expected!r}")
    elif isinstance(expected, list):
        tc.assertEqual(len(actual), len(expected), msg)
        for idx, (a, e) in enumerate(zip(actual, expected)):
            _assert_ieee_equal(tc, a, e, f"{msg}[{idx}]")
    elif isinstance(expected, tuple):
        tc.assertEqual(len(actual), len(expected), msg)
        for idx, (a, e) in enumerate(zip(actual, expected)):
            _assert_ieee_equal(tc, a, e, f"{msg}[{idx}]")
    else:
        tc.assertEqual(actual, expected, msg)


class TestFormalSoundness(unittest.TestCase):
    def test_cpython_hypot_host_witnesses(self):
        witnesses = (
            ("0x1.5bfc6d19e19c8p-854", "-0x1.57cddbb8543d7p-854", 0x0A9E92DAF98BD1C1),
            ("-0x1.bc6a004c00000p+19", "-0x1.a79fffe800000p+19", 0x41332FC74C931B7B),
            ("0x1.c0daac37a5c39p+86", "0x1.52fa971244850p+60", 0x455C0DAAC37A5C39),
            ("0x1.5158105667dc1p-127", "0x1.25deee9d227a3p-153", 0x3805158105667DC2),
        )
        v16.enable(warmup=1)
        def norm(x: float, y: float) -> float:
            return math.hypot(x, y)

        for _ in range(4):
            self.assertEqual(norm(3.0, 4.0), 5.0)
        assert_native_witness(self, v16.inspect(norm), min_calls=1, label="math.hypot warmup")
        for x, y, bits in witnesses:
            args = (float.fromhex(x), float.fromhex(y))
            expected = struct.pack("!Q", bits)
            with self.subTest(x=x, y=y):
                before_case = v16.inspect(norm)
                with v16.disabled():
                    self.assertEqual(_f64_bits(norm(*args)), expected)
                for _ in range(4):
                    self.assertEqual(_f64_bits(norm(*args)), expected)
                assert_counter_deltas(
                    self,
                    before_case,
                    v16.inspect(norm),
                    native_ok_returns=4,
                    stock_fallbacks=0,
                    deopt_exits=0,
                    label=f"math.hypot ({x}, {y})",
                )
        self.assertTrue(v16.verify(norm, (3.0, 4.0))["ok"])

    def test_prim_export_mixed_compare(self):
        import pathlib
        from test_anticheat import _load_source_prim_schema
        from v16 import debug

        root = pathlib.Path(__file__).resolve().parents[1]
        ops_list, reps_list = _load_source_prim_schema(root)
        schema = v16._v16._prim_schema()
        self.assertEqual(debug.prim_schema(), schema)
        self.assertEqual(schema["ops"], ops_list)
        self.assertEqual(schema["reps"], reps_list)
        self.assertTrue(1 <= len(ops_list) <= 32, ops_list)
        self.assertTrue(1 <= len(reps_list) <= 8, reps_list)
        ops = set(ops_list)
        reps = {name: code for code, name in enumerate(reps_list)}

        def greater(a: int, b: float) -> bool:
            return a > b

        # A lossy int-to-double comparison is a known violating implementation.
        self.assertFalse(float((1 << 53) + 1) > float(1 << 53))
        cases = (((1 << 53) + 1, float(1 << 53)),
                 ((1 << 53) - 1, float(1 << 53)),
                 (-(1 << 53) + 1, -float(1 << 53)),
                 (1 << 53, float(1 << 53)), (0, float("nan")),
                 ((1 << 63) - 1, float(1 << 63)), (0, float("inf")))
        v16.enable(warmup=1)
        for args in cases:
            with v16.disabled():
                expected = greater(*args)
            for _ in range(4):
                self.assertIs(greater(*args), expected)
        # Mixed comparisons deliberately retain the exact CPython fallback.
        self.assertFalse(v16.inspect(greater)["compiled"])
        def add(a: int, b: int) -> int:
            return a + b

        for arch in ("arm64", "x86_64"):
            guarded = debug.dry_run(greater, cases[0], arch=arch)
            self.assertTrue(guarded["ok"], guarded)
            g_ops = [row["op"] for row in guarded["flat_ssa"]]
            self.assertGreaterEqual(g_ops.count("Compare"), 3, g_ops)
            self.assertIn("Cast", g_ops)
            report = debug.dry_run(add, (3, 4), arch=arch)
            self.assertTrue(report["ok"], report)
            self.assertGreater(report["code_bytes"], 0)
            rows = report["flat_ssa"]
            self.assertTrue(rows)
            self.assertEqual(len({row["id"] for row in rows}), len(rows))
            for row in rows:
                self.assertIs(type(row["id"]), int)
                self.assertIn(row["op"], ops)
                # Current projection exports id/op only. Check rep when provided.
                if "rep" in row:
                    self.assertIn(row["rep"], reps if isinstance(row["rep"], str) else reps.values())
            self.assertTrue(v16.verify(add, (3, 4))["ok"])

    def setUp(self):
        v16.disable()

    def tearDown(self):
        v16.disable()

    # ------------------------------------------------------------------
    # F-01: Single-authority ABI layout offsets (GIL 3.15 & 3.15t safe)
    # ------------------------------------------------------------------
    def test_f01_abi_containers_dual_isa(self):
        class InlineBox:
            def __init__(self, x: float, n: int):
                self.x = x
                self.n = n

        class SlottedBox:
            __slots__ = ("x", "n")

            def __init__(self, x: float, n: int):
                self.x = x
                self.n = n

        v16.enable(warmup=1)
        def exercise_abi(
            bs: bytes,
            ba: bytearray,
            arr,
            lst: list[float],
            tup,
            ib: InlineBox,
            sb: SlottedBox,
        ):
            a, b = tup
            s = float(bs[1] + ba[2] + len(bs) + len(ba) + len(lst) + len(tup) + a + b)
            arr[1] = arr[0] + 2.5
            lst[0] = lst[1] + 1.5
            ib.x = ib.x + 1.0
            ib.n = ib.n + 3
            sb.x = sb.x + 2.0
            sb.n = sb.n + 4
            return s + arr[1] + lst[0] + ib.x + float(ib.n) + sb.x + float(sb.n)

        def make_inputs():
            return (
                b"abcd",
                bytearray(b"wxyz"),
                array.array("d", [3.0, 4.0, 5.0]),
                [1.0, 2.0, 3.0],
                (10, 20),
                InlineBox(1.5, 7),
                SlottedBox(2.5, 8),
            )

        with v16.disabled():
            expected = exercise_abi(*make_inputs())

        for _ in range(4):
            args = make_inputs()
            got = exercise_abi(*args)
            _assert_ieee_equal(self, got, expected)
            self.assertEqual(args[2][1], 5.5)
            self.assertEqual(args[3][0], 3.5)
            self.assertEqual((args[5].x, args[5].n), (2.5, 10))
            self.assertEqual((args[6].x, args[6].n), (4.5, 12))

        self.assertFalse(v16.inspect(exercise_abi)["compiled"])

        def exercise_abi_read(
            bs: bytes,
            ba: bytearray,
            arr,
            lst: list[float],
            tup,
            ib: InlineBox,
            sb: SlottedBox,
        ):
            a, b = tup
            s = float(bs[1] + ba[2] + len(bs) + len(ba) + len(lst) + len(tup) + a + b)
            return s + arr[0] + arr[1] + lst[0] + lst[1] + ib.x + float(ib.n) + sb.x + float(sb.n)

        rep = v16.verify(exercise_abi_read, make_inputs())
        self.assertTrue(rep["ok"], rep)

        def scalar_dual_isa(n: int, step: float) -> float:
            acc = 0.0
            for _ in range(n):
                acc = acc + step
            return acc

        rep_scalar = v16.verify(scalar_dual_isa, (8, 1.25))
        self.assertTrue(rep_scalar["ok"] and rep_scalar["compiled"], rep_scalar)
        self.assertGreater(rep_scalar["arm64_bytes"], 0, rep_scalar)
        self.assertGreater(rep_scalar["x86_64_bytes"], 0, rep_scalar)
        self.assertEqual(rep["bailout_calls"], 0, rep)

    # ------------------------------------------------------------------
    # F-02: Removing unsound VirtList1 preserves mutations & aliasing
    # ------------------------------------------------------------------
    def test_f02_build_list_1_mutation_and_aliasing(self):
        v16.enable(warmup=1)
        def append_single_int(x: int):
            a = [x]
            a.append(99)
            return a

        v16.enable(warmup=1)
        def alias_single_float(x: float):
            a = [x]
            b = a
            b.append(99.5)
            return a, b, (a is b)

        v16.enable(warmup=1)
        def mutate_single_index(x: int):
            a = [x]
            a[0] = x + 5
            return a

        v16.enable(warmup=1)
        def repeat_single_elem(x: int, n: int):
            a = [x] * n
            a[0] = x + 1
            return a

        for _ in range(4):
            self.assertEqual(append_single_int(10), [10, 99])
            a, b, same = alias_single_float(3.5)
            self.assertEqual(a, [3.5, 99.5])
            self.assertEqual(b, [3.5, 99.5])
            self.assertTrue(same)
            self.assertIs(a, b)
            self.assertEqual(mutate_single_index(10), [15])
            self.assertEqual(repeat_single_elem(7, 4), [8, 7, 7, 7])

    # ------------------------------------------------------------------
    # F-03: Exact `is` / `is not` semantics & official [-5, 256] small ints
    # ------------------------------------------------------------------
    def test_f03_is_identity_small_int(self):
        v16.enable(warmup=1)
        def add_i64(a: int, b: int) -> int:
            return a + b

        # Warm up add_i64 so it executes compiled native code
        for _ in range(4):
            self.assertEqual(add_i64(1, 2), 3)
        assert_native_witness(self, v16.inspect(add_i64), min_calls=1, label="add_i64 warmup")
        self.assertIs(add_i64(20, 22), 42)

        # V16 int boxing identity MUST match Stock CPython across the entire old [-256, 2048] range:
        # same immortal singleton where CPython interns, and distinct fresh objects where CPython does not!
        def stock_add(a: int, b: int) -> int:
            return a + b

        vals = (-256, -200, -6, -5, -1, 0, 1, 42, 255, 256, 257, 500, 1024, 1025, 1500, 2048)
        for v in vals:
            with self.subTest(v=v):
                with v16.disabled():
                    s1, s2 = stock_add(v - 1, 1), stock_add(v - 1, 1)
                before_v = v16.inspect(add_i64)
                r1, r2 = add_i64(v - 1, 1), add_i64(v - 1, 1)
                self.assertEqual(r1, v)
                self.assertEqual(r2, v)
                self.assertEqual(r1 is r2, s1 is s2, f"identity mismatch vs Stock CPython for int {v}")
                if s1 is s2:
                    self.assertIs(r1, s1, f"V16 singleton for {v} differs from Stock CPython singleton")
                assert_counter_deltas(
                    self,
                    before_v,
                    v16.inspect(add_i64),
                    native_ok_returns=2,
                    stock_fallbacks=0,
                    deopt_exits=0,
                    label=f"add_i64 ({v})",
                )
        stock_info = v16.inspect(stock_add)
        self.assertIs(stock_info["compiled"], False, stock_info)
        self.assertEqual(stock_info["native_ok_returns"], 0, stock_info)
        # Explicitly verify values outside CPython 3.15's small-int range (-200, -6, 1025, 2048) are NOT privately interned
        for v in (-200, -6, 1025, 2048):
            self.assertIsNot(add_i64(v - 1, 1), add_i64(v - 1, 1), f"int {v} must not be privately interned")

        # `is` on unboxed float / int / virtual tuple MUST enter the compiler (via arithmetic work)
        # and cleanly refuse unsound re-boxing so identity matches Stock CPython.
        v16.enable(warmup=1)
        def float_is_self(x: float):
            y = x + 0.0
            return (x is x, y is y)

        v16.enable(warmup=1)
        def float_is_elem(x: float, xs: list):
            _ = x + 0.0
            return x is xs[0]

        v16.enable(warmup=1)
        def int_is_elem(x: int, xs: list):
            _ = x + 0
            return x is xs[0]

        v16.enable(warmup=1)
        def tuple_is_self(a: int, b: int):
            t = (a + 0, b + 0)
            return t is t

        v16.enable(warmup=1)
        def none_and_bool_is(x: float, y: int, z: bool):
            x2 = x + 0.0
            y2 = y + 0
            return (x2 is None, x2 is not None, y2 is None, y2 is not None, z is True, z is False)

        v16.enable(warmup=1)
        def canonical_obj_is(a, b):
            same = (a == a)
            return (a is b, a is not b, same)

        fval = 1.25
        ival = 100000
        sentinel = object()
        for _ in range(4):
            self.assertEqual(float_is_self(fval), (True, True))
            self.assertTrue(float_is_elem(fval, [fval]))
            self.assertFalse(float_is_elem(fval, [float("1.25")]))
            self.assertTrue(int_is_elem(ival, [ival]))
            self.assertFalse(int_is_elem(ival, [int("100000")]))
            self.assertTrue(tuple_is_self(1000, 2000))
            self.assertEqual(none_and_bool_is(1.5, 42, True), (False, True, False, True, True, False))
            self.assertEqual(none_and_bool_is(1.5, 42, False), (False, True, False, True, False, True))
            self.assertEqual(canonical_obj_is(sentinel, sentinel), (True, False, True))
            self.assertEqual(canonical_obj_is(sentinel, object()), (False, True, True))

        self.assertFalse(v16.inspect(float_is_self)["compiled"])
        self.assertFalse(v16.inspect(tuple_is_self)["compiled"])
        self.assertFalse(v16.inspect(none_and_bool_is)["compiled"])
        self.assertFalse(v16.inspect(canonical_obj_is)["compiled"])

    # ------------------------------------------------------------------
    # F-04: Method PIC & guarded inline respect shadowing & __getattribute__
    # ------------------------------------------------------------------
    def test_f04_method_shadow_getattribute(self):
        class Worker:
            def __init__(self, base: int):
                self.base = base

            def run(self, x: int) -> int:
                return self.base + x

            def run_loop(self, n: int) -> int:
                s = self.base
                for i in range(n):
                    s += i
                return s

            def flag(self) -> bool:
                return True

        class CustomGA(Worker):
            def __getattribute__(self, name: str):
                if name == "run":
                    return lambda x: x * 1000 + 7
                return super().__getattribute__(name)

        v16.enable(warmup=1)
        def call_inline(w, x: int):
            return w.run(x)

        v16.enable(warmup=1)
        def call_pic(w, n: int):
            return w.run_loop(n)

        v16.enable(warmup=1)
        def call_flag(w):
            return w.flag()

        # Warm up both guarded-inline & 4-way Method PIC sites on normal Worker
        w1 = Worker(10)
        w2 = Worker(20)
        for _ in range(16):
            self.assertEqual(call_inline(w1, 5), 15)
            self.assertEqual(call_pic(w1, 4), 16)
            self.assertIs(call_flag(w1), True)

        # 1. Inline-values shadowing on w1 (no __dict__ materialization beforehand)
        w1.run = lambda x: x * 100
        w1.run_loop = lambda n: n * 777
        w1.flag = lambda: 42
        self.assertEqual(call_inline(w1, 5), 500)
        self.assertEqual(call_pic(w1, 4), 3108)
        self.assertEqual(call_flag(w1), 42)
        self.assertIs(type(call_flag(w1)), int)

        # Unshadowed sibling instance w2 still works normally
        self.assertEqual(call_inline(w2, 5), 25)
        self.assertEqual(call_pic(w2, 4), 26)
        self.assertIs(call_flag(w2), True)

        # Removing shadow restores class method
        del w1.run
        del w1.run_loop
        del w1.flag
        self.assertEqual(call_inline(w1, 5), 15)
        self.assertEqual(call_pic(w1, 4), 16)
        self.assertIs(call_flag(w1), True)

        # 2. Materialized __dict__ shadowing
        _ = w2.__dict__
        w2.__dict__["run"] = lambda x: x + 9000
        w2.__dict__["run_loop"] = lambda n: n + 8000
        self.assertEqual(call_inline(w2, 5), 9005)
        self.assertEqual(call_pic(w2, 4), 8004)

        # 3. Custom __getattribute__ subclass
        cg = CustomGA(1)
        for _ in range(6):
            self.assertEqual(call_inline(cg, 5), 5007)

        # 4. Self-recursive method shadowed on instance
        class Rec:
            def __init__(self, k: int):
                self.k = k

            v16.enable(warmup=1)
            def down(self, n: int) -> int:
                if n <= 0:
                    return self.k
                return self.down(n - 1) + 1

        r = Rec(10)
        for _ in range(4):
            self.assertEqual(r.down(5), 15)
        r.down = lambda n: -999
        self.assertEqual(Rec.down(r, 3), -998)

    # ------------------------------------------------------------------
    # F-05: Inlined PyFunctionObject reverse invalidation + dunder type watch
    # ------------------------------------------------------------------
    def test_f05_inline_dunder_invalidation(self):
        # Case A: global JIT disabled; only caller is v16.enable (leaf is NOT in funcs_!)
        def leaf(x: int, k: int = 10) -> int:
            return x + k

        v16.enable(warmup=1)
        def caller(x: int) -> int:
            return leaf(x)

        for _ in range(4):
            self.assertEqual(caller(5), 15)
        self.assertFalse(v16.inspect(caller)["compiled"])

        # Mutate leaf.__defaults__ -> caller MUST be invalidated & observe new default
        leaf.__defaults__ = (100,)
        self.assertEqual(caller(5), 105)

        # Mutate leaf.__code__ -> caller MUST observe new code
        def leaf_v2(x: int, k: int = 10) -> int:
            return x * 20 + k

        leaf.__code__ = leaf_v2.__code__
        self.assertEqual(caller(5), 200)

        # Case B: inlined arithmetic dunder & __getitem__ & __setitem__ + type mutation
        class Vec:
            def __init__(self, x: int = 1):
                self.x = x

            def __add__(self, other, bias: int = 0):
                return self.x + other.x + bias

            def __getitem__(self, idx: int):
                return self.x + idx

            def __setitem__(self, idx: int, val: int):
                self.x = val + idx

        v16.enable(warmup=1)
        def use_vec(a: Vec, b: Vec, i: int):
            a[i] = a[i] + 1
            return a + b

        v16.enable(warmup=1)
        def make_vec_default():
            return Vec().x

        for _ in range(4):
            self.assertEqual(use_vec(Vec(10), Vec(20), 2), 35)
            self.assertEqual(make_vec_default(), 1)

        # Mutate Vec.__init__.__defaults__
        Vec.__init__.__defaults__ = (77,)
        self.assertEqual(make_vec_default(), 77)

        # Mutate Vec.__add__.__defaults__
        Vec.__add__.__defaults__ = (500,)
        self.assertEqual(use_vec(Vec(10), Vec(20), 2), 535)

        # Replace Vec.__add__, Vec.__getitem__, Vec.__setitem__ on heap type
        Vec.__add__ = lambda self, other: self.x * other.x
        self.assertEqual(use_vec(Vec(10), Vec(20), 2), 300)

        Vec.__getitem__ = lambda self, idx: self.x * 10 + idx
        self.assertEqual(use_vec(Vec(10), Vec(20), 2), 2100)

        Vec.__setitem__ = lambda self, idx, val: setattr(self, "x", val + 1000)
        self.assertEqual(use_vec(Vec(10), Vec(20), 2), 22060)

    # ------------------------------------------------------------------
    # F-06: Spliced vec-loop signed bounds overflow & RangeIter step overflow
    # ------------------------------------------------------------------
    def test_f06_vec_bounds_range_overflow(self):
        v16.enable(warmup=1)
        def vec_copy_offset(a: list[float], b: list[float], base: int, n: int):
            for i in range(n):
                a[base + i] = b[i] + 1.0

        a = [0.0] * 32
        b = [float(i) for i in range(32)]
        for _ in range(4):
            vec_copy_offset(a, b, 0, 16)
        self.assertEqual(a[:16], [float(i) + 1.0 for i in range(16)])

        # Signed 64-bit wraparound: base = (1<<63) - 2 MUST NOT bypass bounds check!
        a_snap = list(a)
        for bad_base in ((1 << 63) - 2, (1 << 63) - 8, (1 << 63) - 1, -(1 << 63), -100):
            with self.assertRaises(IndexError):
                vec_copy_offset(a, b, bad_base, 16)
            self.assertEqual(a, a_snap, f"heap list mutated on bad_base={bad_base}")

        # RangeIter positive & negative step overflow MUST terminate (never infinite-loop!)
        v16.enable(warmup=1)
        def collect_range_pos2(start: int, stop: int):
            out = []
            for i in range(start, stop, 2):
                out.append(i)
            return out

        v16.enable(warmup=1)
        def collect_range_neg2(start: int, stop: int):
            out = []
            for i in range(start, stop, -2):
                out.append(i)
            return out

        for _ in range(4):
            self.assertEqual(collect_range_pos2(0, 6), [0, 2, 4])
            self.assertEqual(collect_range_neg2(6, 0), [6, 4, 2])

        self.assertEqual(
            collect_range_pos2((1 << 63) - 2, (1 << 63) - 1),
            list(range((1 << 63) - 2, (1 << 63) - 1, 2)),
        )
        self.assertEqual(
            collect_range_pos2((1 << 63) - 5, (1 << 63) - 1),
            list(range((1 << 63) - 5, (1 << 63) - 1, 2)),
        )
        self.assertEqual(
            collect_range_neg2(-(1 << 63) + 1, -(1 << 63)),
            list(range(-(1 << 63) + 1, -(1 << 63), -2)),
        )
        self.assertEqual(
            collect_range_neg2(-(1 << 63) + 4, -(1 << 63)),
            list(range(-(1 << 63) + 4, -(1 << 63), -2)),
        )

    # ------------------------------------------------------------------
    # F-07: IEEE-754 exactness for //, **, min/max, no-FMA, no-reassoc
    # ------------------------------------------------------------------
    def test_f07_ieee754_ops_strict_defaults(self):
        # 1. Float //
        v16.enable(warmup=1)
        def f_fdiv(a: float, b: float) -> float:
            return a // b

        for a, b in (
            (1.0, 0.1),
            (-1.0, 0.1),
            (float("inf"), 1.0),
            (float("inf"), -1.0),
            (1.0, float("inf")),
            (-1.0, float("inf")),
            (-0.0, 1.0),
            (0.0, -1.0),
            (float("nan"), 1.0),
            (1.0, float("nan")),
        ):
            _assert_ieee_equal(self, f_fdiv(a, b), a // b, f"{a!r} // {b!r}")
        with self.assertRaises(ZeroDivisionError):
            f_fdiv(1.0, 0.0)

        # 2. Float ** (before & after side effect, complex, OverflowError, ±0.0, ±inf)
        v16.enable(warmup=1)
        def f_pow_const_m05(x: float):
            return x ** -0.5

        v16.enable(warmup=1)
        def f_pow_se_m05(log: list, x: float):
            log.append(1)
            return x ** -0.5

        v16.enable(warmup=1)
        def f_pow_sq(x: float) -> float:
            return x ** 2.0

        v16.enable(warmup=1)
        def f_pow_half(x: float):
            return x ** 0.5

        v16.enable(warmup=1)
        def f_pow_gen(a: float, b: float):
            return a ** b

        for _ in range(4):
            _assert_ieee_equal(self, f_pow_const_m05(4.0), 4.0 ** -0.5)
            _assert_ieee_equal(self, f_pow_sq(3.0), 9.0)
            _assert_ieee_equal(self, f_pow_half(4.0), 2.0)
            _assert_ieee_equal(self, f_pow_gen(2.0, 3.0), 8.0)

        # Negative base to non-integer power -> complex (NEVER nan!), zero side-effect replay!
        self.assertEqual(f_pow_const_m05(-4.0), (-4.0) ** -0.5)
        log: list[int] = []
        self.assertEqual(f_pow_se_m05(log, 4.0), 0.5)
        self.assertEqual(len(log), 1)
        res_c = f_pow_se_m05(log, -4.0)
        self.assertIsInstance(res_c, complex)
        self.assertEqual(res_c, (-4.0) ** -0.5)
        self.assertEqual(len(log), 2)

        # OverflowError on finite base
        for fn, args in (
            (f_pow_sq, (1e200,)),
            (f_pow_gen, (1e200, 2.0)),
            (f_pow_gen, (1e200, 3.0)),
            (f_pow_gen, (1e-300, -1.5)),
        ):
            with self.assertRaises(OverflowError):
                fn(*args)

        # Non-overflowing special values
        _assert_ieee_equal(self, f_pow_sq(float("inf")), float("inf") ** 2.0)
        _assert_ieee_equal(self, f_pow_sq(float("nan")), float("nan") ** 2.0)
        _assert_ieee_equal(self, f_pow_half(-0.0), (-0.0) ** 0.5)
        _assert_ieee_equal(self, f_pow_half(-float("inf")), (-float("inf")) ** 0.5)
        _assert_ieee_equal(self, f_pow_gen(-0.0, 3.0), (-0.0) ** 3.0)
        with self.assertRaises(ZeroDivisionError):
            f_pow_const_m05(0.0)

        # 3. Builtin min / max NaN stickiness & ±0.0 sign preservation
        v16.enable(warmup=1)
        def f_minmax(a: float, b: float):
            return min(a, b), max(a, b)

        for a, b in (
            (1.0, float("nan")),
            (float("nan"), 1.0),
            (+0.0, -0.0),
            (-0.0, +0.0),
            (1.0, 2.0),
            (2.0, 1.0),
        ):
            _assert_ieee_equal(self, f_minmax(a, b), (min(a, b), max(a, b)), f"minmax({a!r}, {b!r})")

        v16.enable(warmup=1)
        def f_min_mixed(a: int, b: float):
            return min(a, b)

        for _ in range(4):
            r = f_min_mixed(1, 1.0)
            self.assertEqual(r, 1)
            self.assertIs(type(r), int)

        # 4. Strict IEEE-754 default: NO silent FMA contraction (tripwire b = 1+2**-27, c = 1-2**-27, a = -1)
        b_val = 1.0 + 2.0**-27
        c_val = 1.0 - 2.0**-27
        a_val = -1.0
        n = 32
        aa = [a_val] * n
        bb = [b_val] * n
        cc = [c_val] * n
        out_add = [0.0] * n
        out_sub = [0.0] * n

        v16.enable(warmup=1)
        def vec_mul_add(out: list[float], a: list[float], b: list[float], c: list[float], n: int):
            for i in range(n):
                out[i] = b[i] * c[i] + a[i]

        v16.enable(warmup=1)
        def vec_mul_sub(out: list[float], a: list[float], b: list[float], c: list[float], n: int):
            for i in range(n):
                out[i] = (-a[i]) - b[i] * c[i]

        for _ in range(4):
            vec_mul_add(out_add, aa, bb, cc, n)
            vec_mul_sub(out_sub, aa, bb, cc, n)
        _assert_ieee_equal(self, out_add, [b_val * c_val + a_val] * n, "vec_mul_add no-FMA")
        _assert_ieee_equal(self, out_sub, [(-a_val) - b_val * c_val] * n, "vec_mul_sub no-FNMA")

        # L1-tiled comprehension scale+bias MUST also avoid FMA & preserve -0.0 on pure scale
        v16.enable(warmup=1)
        def tiled_fma_trip(xs: list[float]) -> list[float]:
            return [x * (1.0 - 2.0**-27) + (-1.0) for x in xs]

        v16.enable(warmup=1)
        def tiled_neg_zero(xs: list[float]) -> list[float]:
            return [x * 2.0 for x in xs]

        xs_fma = [b_val] * 2050
        xs_nz = [-0.0] * 2050
        for _ in range(3):
            _assert_ieee_equal(self, tiled_fma_trip(xs_fma), [x * (1.0 - 2.0**-27) + (-1.0) for x in xs_fma])
            _assert_ieee_equal(self, tiled_neg_zero(xs_nz), [x * 2.0 for x in xs_nz])

        # 5. Strict IEEE-754 default: NO cross-lane FP reassociation in reductions!
        v16.enable(warmup=1)
        def sum_strict(xs: list[float]) -> float:
            s = 0.0
            for x in xs:
                s += x
            return s

        v16.enable(warmup=1)
        def dot_strict(a: list[float], b: list[float], n: int) -> float:
            s = 0.0
            for i in range(n):
                s += a[i] * b[i]
            return s

        reassoc_xs = [1e16, 1.0, 1.0, 1.0, -1e16, 0.0, 0.0, 0.0] * 300
        ones = [1.0] * len(reassoc_xs)
        with v16.disabled():
            exp_sum = sum_strict(reassoc_xs)
            exp_dot = dot_strict(reassoc_xs, ones, len(reassoc_xs))
        for _ in range(4):
            _assert_ieee_equal(self, sum_strict(reassoc_xs), exp_sum, "sum_strict no-reassoc")
            _assert_ieee_equal(self, dot_strict(reassoc_xs, ones, len(reassoc_xs)), exp_dot, "dot_strict no-reassoc")

    # ------------------------------------------------------------------
    # F-08: Zero post-side-effect bailout replay + exception writeback
    # ------------------------------------------------------------------
    def test_f08_post_effect_no_replay(self):
        v16.enable(warmup=1)
        def se_add(log: list, x: int, y: int):
            log.append("add")
            return x + y

        v16.enable(warmup=1)
        def se_sub(log: list, x: int, y: int):
            log.append("sub")
            return x - y

        v16.enable(warmup=1)
        def se_mul(log: list, x: int, y: int):
            log.append("mul")
            return x * y

        v16.enable(warmup=1)
        def se_lshift(log: list, x: int, y: int):
            log.append("shl")
            return x << y

        v16.enable(warmup=1)
        def se_neg_abs(log: list, x: int):
            log.append("na")
            return -x, abs(x)

        v16.enable(warmup=1)
        def se_loop_ovf(log: list, xs: list):
            s = 0
            for x in xs:
                s = s + x
                log.append(x)
            return s

        # Warm up on in-range int64
        for _ in range(4):
            self.assertEqual(se_add([], 1, 2), 3)
            self.assertEqual(se_sub([], 5, 2), 3)
            self.assertEqual(se_mul([], 3, 4), 12)
            self.assertEqual(se_lshift([], 1, 4), 16)
            self.assertEqual(se_neg_abs([], -5), (5, 5))
            self.assertEqual(se_loop_ovf([], [1, 2, 3]), 6)

        # Trigger int64 overflow AFTER side effect: EVERY log must grow by EXACTLY 1!
        log: list = []
        self.assertEqual(se_add(log, (1 << 63) - 1, 1), 1 << 63)
        self.assertEqual(log, ["add"])

        log = []
        self.assertEqual(se_sub(log, -(1 << 63), 1), -(1 << 63) - 1)
        self.assertEqual(log, ["sub"])

        log = []
        self.assertEqual(se_mul(log, 1 << 40, 1 << 40), 1 << 80)
        self.assertEqual(log, ["mul"])

        log = []
        self.assertEqual(se_lshift(log, 1, 100), 1 << 100)
        self.assertEqual(log, ["shl"])

        log = []
        self.assertEqual(se_neg_abs(log, -(1 << 63)), (1 << 63, 1 << 63))
        self.assertEqual(log, ["na"])

        log = []
        big_xs = [1, 1 << 62, 1 << 62]
        self.assertEqual(se_loop_ovf(log, big_xs), sum(big_xs))
        self.assertEqual(log, big_xs)

        # Deep self-recursion past native limit (900) with side effects: zero replay!
        v16.enable(warmup=1)
        def deep_rec(log: list, n: int) -> int:
            log.append(n)
            if n <= 0:
                return 0
            return deep_rec(log, n - 1) + 1

        old_lim = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old_lim, 2000))
        try:
            for _ in range(4):
                self.assertEqual(deep_rec([], 5), 5)
            log = []
            self.assertEqual(deep_rec(log, 920), 920)
            self.assertEqual(len(log), 921)
        finally:
            sys.setrecursionlimit(old_lim)

        # Self-recursion with overflow at base case after caller logged
        v16.enable(warmup=1)
        def rec_ovf_base(log: list, n: int, x: int):
            if n <= 0:
                return x + x
            log.append(n)
            return rec_ovf_base(log, n - 1, x)

        for _ in range(4):
            self.assertEqual(rec_ovf_base([], 2, 5), 10)
        log = []
        self.assertEqual(rec_ovf_base(log, 2, 1 << 62), 1 << 63)
        self.assertEqual(log, [2, 1])

        # Exception unwind MUST flush promoted_self_fields (root & guarded-inlined method)
        class Counter:
            def __init__(self, count: int, total: float):
                self.count = count
                self.total = total

            v16.enable(warmup=1)
            def bump_and_div(self, denom: int) -> float:
                self.count = self.count + 1
                self.total = self.total + 2.5
                return 10.0 / float(denom)

            def inner_bump_and_div(self, denom: int) -> float:
                self.count = self.count + 1
                self.total = self.total + 3.5
                return 10.0 / float(denom)

        v16.enable(warmup=1)
        def call_inner_bump(c: Counter, denom: int):
            return c.inner_bump_and_div(denom)

        c = Counter(0, 0.0)
        for _ in range(6):
            self.assertEqual(c.bump_and_div(2), 5.0)
            self.assertEqual(call_inner_bump(c, 2), 5.0)
        c.count = 10
        c.total = 1.0
        with self.assertRaises(ZeroDivisionError):
            c.bump_and_div(0)
        self.assertEqual(c.count, 11, "root promoted_self_fields dropped on exception unwind!")
        self.assertEqual(c.total, 3.5, "root promoted float field dropped on exception unwind!")

        c.count = 20
        c.total = 2.0
        with self.assertRaises(ZeroDivisionError):
            call_inner_bump(c, 0)
        self.assertEqual(c.count, 21, "inlined promoted_self_fields dropped on exception unwind!")
        self.assertEqual(c.total, 5.5, "inlined promoted float field dropped on exception unwind!")

        # Exception unwind MUST flush dirty ArenaTensorSlot back to caller list!
        v16.enable(warmup=1)
        def mutate_tensor_then_oob(xs: list[float], idx: int) -> float:
            for i in range(len(xs)):
                xs[i] = xs[i] + 1.0
            return xs[idx]

        arr_xs = [1.0, 2.0, 3.0, 4.0]
        for _ in range(4):
            self.assertEqual(mutate_tensor_then_oob(arr_xs, 0), arr_xs[0])
        before = list(arr_xs)
        with self.assertRaises(IndexError):
            mutate_tensor_then_oob(arr_xs, 999)
        self.assertEqual(arr_xs, [v + 1.0 for v in before], "ArenaTensorSlot writes dropped on IndexError!")

    # ------------------------------------------------------------------
    # F-09 + Bug #6: Refcount accuracy, array type ref, thread-safe caches
    # ------------------------------------------------------------------
    def test_f09_refcount_array_mt_cache(self):
        class Token:
            pass

        v16.enable(warmup=1)
        def repeat_tok(tok, n: int):
            return [tok] * n

        tok = Token()
        gc.collect()
        rc0 = sys.getrefcount(tok)
        for _ in range(4):
            lst = repeat_tok(tok, 100)
            self.assertEqual(len(lst), 100)
            self.assertEqual(sys.getrefcount(tok), rc0 + 100)
            del lst
        self.assertEqual(sys.getrefcount(tok), rc0)

        # Multi-threaded FastAllocAndInit + small-int + array('d') stress
        class Pair:
            def __init__(self, a: int, b: float):
                self.a = a
                self.b = b

        v16.enable(warmup=1)
        def make_pair_and_read_arr(a: int, arr) -> float:
            p = Pair(a, arr[0])
            return float(p.a) + p.b

        errs: list[Exception] = []

        def worker(tid: int):
            try:
                buf = array.array("d", [float(tid) + 0.5, 1.0])
                for k in range(100):
                    got = make_pair_and_read_arr(k - 10, buf)
                    if got != float(k - 10) + float(tid) + 0.5:
                        raise AssertionError(f"mismatch: {got}")
            except Exception as e:
                errs.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errs, [])

    # ------------------------------------------------------------------
    # Addendum #2 Bugs #1, #2, #3, #4, #5, #9, #10
    # ------------------------------------------------------------------
    def test_pic_vcmethod_bailout_no_replay(self):
        class Callee:
            v16.enable(warmup=1)
            def work(self, log: list, x: int):
                log.append(x)
                s = 0
                for _ in range(2):
                    s += x
                return s

        v16.enable(warmup=1)
        def driver(obj, log: list, x):
            return obj.work(log, x)

        c = Callee()
        for _ in range(8):
            self.assertEqual(driver(c, [], 3), 6)

        # Trigger type-guard bailout on `Callee.work` via 4-way Method PIC (`x` is a string):
        # MUST invoke `orig_vectorcall`, NEVER double-executing `FastEntry`!
        log: list = []
        with self.assertRaises(TypeError):
            driver(c, log, "bad")
        self.assertEqual(log, ["bad"])

        # Also test non-raising bailout (large int > int64):
        log2: list = []
        big = 1 << 70
        self.assertEqual(driver(c, log2, big), big * 2)
        self.assertEqual(log2, [big])

    def test_heap_instance_key_order_guard(self):
        class Pt:
            def __init__(self, x: int, y: int):
                self.x = x
                self.y = y

        # Populate Pt's ht_cached_keys in REVERSE order ('y', 'x') BEFORE JIT compiles SROA!
        p0 = Pt.__new__(Pt)
        p0.y = 1
        p0.x = 2
        self.assertEqual((p0.x, p0.y), (2, 1))

        v16.enable(warmup=1)
        def make_pt(x: int, y: int):
            return Pt(x, y)

        for _ in range(6):
            p = make_pt(10, 20)
            self.assertEqual(p.x, 10, "Pt.x and Pt.y were swapped by ht_cached_keys mismatch!")
            self.assertEqual(p.y, 20, "Pt.x and Pt.y were swapped by ht_cached_keys mismatch!")

    def test_i64_min_divmod_minus_one(self):
        INT64_MIN = -(1 << 63)

        v16.enable(warmup=1)
        def div_i64(a: int, b: int):
            return a // b

        v16.enable(warmup=1)
        def mod_i64(a: int, b: int):
            return a % b

        v16.enable(warmup=1)
        def se_div_i64(log: list, a: int, b: int):
            log.append(1)
            return a // b

        v16.enable(warmup=1)
        def rec_div(n: int, a: int, b: int) -> int:
            if n <= 0:
                return a // b
            return rec_div(n - 1, a, b)

        for _ in range(4):
            self.assertEqual(div_i64(10, 3), 3)
            self.assertEqual(mod_i64(10, 3), 1)
            self.assertEqual(se_div_i64([], 10, 3), 3)
            self.assertEqual(rec_div(2, 10, 3), 3)

        self.assertEqual(div_i64(INT64_MIN, -1), 1 << 63)
        self.assertEqual(mod_i64(INT64_MIN, -1), 0)

        log: list[int] = []
        self.assertEqual(se_div_i64(log, INT64_MIN, -1), 1 << 63)
        self.assertEqual(log, [1])

        self.assertEqual(rec_div(2, INT64_MIN, -1), 1 << 63)

    def test_released_and_0d_memoryview(self):
        v16.enable(warmup=1)
        def tiled_scale(xs: memoryview) -> list[float]:
            return [x * 2.0 + 1.0 for x in xs]

        buf = array.array("d", [1.0, 2.0, 3.0, 4.0])
        mv_ok = memoryview(buf)
        for _ in range(4):
            self.assertEqual(tiled_scale(mv_ok), [3.0, 5.0, 7.0, 9.0])

        # 1. Released memoryview MUST raise ValueError (never UAF!)
        mv_rel = memoryview(array.array("d", [1.0, 2.0, 3.0, 4.0]))
        mv_rel.release()
        with self.assertRaises(ValueError):
            tiled_scale(mv_rel)

        # 2. 0-D memoryview MUST raise TypeError (never OOB!)
        mv_0d = memoryview(array.array("d", [42.0])).cast("B").cast("d", shape=())
        with self.assertRaises(TypeError):
            tiled_scale(mv_0d)

        # 3. Non-contiguous strided memoryview MUST match Stock CPython!
        mv_strided = memoryview(array.array("d", [float(i) for i in range(20)]))[::2]
        self.assertEqual(tiled_scale(mv_strided), [x * 2.0 + 1.0 for x in mv_strided])

    def test_func_builtins_isolation(self):
        src = "def use_abs(x):\n    return abs(x)\n"
        co_mod = compile(src, "<builtins_test>", "exec")
        fn_code = [c for c in co_mod.co_consts if isinstance(c, types.CodeType)][0]

        shared_globals = {"__builtins__": __builtins__}
        fn_std = types.FunctionType(fn_code, shared_globals)

        custom_builtins = dict(vars(__builtins__) if isinstance(__builtins__, types.ModuleType) else __builtins__)
        custom_builtins["abs"] = lambda x: x + 1000
        g_custom = {"__builtins__": custom_builtins}
        fn_custom = types.FunctionType(fn_code, g_custom)

        # Also test two functions with IDENTICAL func_globals dict pointer but different func_builtins!
        # (Constructed by mutating __builtins__ inside shared_globals between FunctionType creations)
        g_same = {"__builtins__": __builtins__}
        fn_same_std = types.FunctionType(fn_code, g_same)
        g_same["__builtins__"] = custom_builtins
        fn_same_custom = types.FunctionType(fn_code, g_same)

        v16.enable(warmup=1)
        try:
            for _ in range(6):
                self.assertEqual(fn_std(-5), 5)
                self.assertEqual(fn_same_std(-5), 5)
            for _ in range(6):
                self.assertEqual(fn_custom(-5), 995)
                self.assertEqual(fn_same_custom(-5), 995)
        finally:
            v16.disable()

    def test_arena_tensor_alias_huge_dims(self):
        v16.enable(warmup=1)
        def bump_2d(mat: list, rows: int, cols: int):
            for r in range(rows):
                for c in range(cols):
                    mat[r][c] = mat[r][c] + 1.0

        # Warm up on clean 2D list
        m_ok = [[1.0, 2.0], [3.0, 4.0]]
        for _ in range(4):
            bump_2d(m_ok, 2, 2)

        # Self-aliased rows MUST match Stock CPython (each row incremented twice!)
        row = [1.0, 2.0]
        m_alias = [row, row]
        bump_2d(m_alias, 2, 2)
        self.assertEqual(row, [3.0, 4.0])

    def test_f08_self_field_after_effect(self):
        class MiniVec:
            def __init__(self):
                self._storage = [None] * 6
                self._first_idx = 0
                self._last_idx = 0

            def append(self, elem):
                self._storage[self._last_idx] = elem
                self._last_idx += 1

            def is_empty(self):
                return self._last_idx == self._first_idx

            def remove_first(self):
                if self.is_empty():
                    return None
                self._first_idx += 1
                return self._storage[self._first_idx - 1]

        v16.enable(warmup=1)
        def drain_vec(vec):
            out = []
            while not vec.is_empty():
                out.append(vec.remove_first())
            return out

        for _ in range(5):
            mv = MiniVec()
            mv.append(101)
            mv.append(202)
            self.assertEqual(drain_vec(mv), [101, 202])
            self.assertEqual((mv._first_idx, mv._last_idx), (2, 2))

        class Counter:
            def __init__(self):
                self.count = 0

            v16.enable(warmup=1)
            def bump_after_side_effect(self, log: list):
                self.count += 1
                log.append(self.count)
                self.count += 1
                return self.count

        c = Counter()
        log: list = []
        for i in range(1, 6):
            res = c.bump_after_side_effect(log)
            self.assertEqual(res, 2 * i)
            self.assertEqual(c.count, 2 * i)
        self.assertEqual(log, [1, 3, 5, 7, 9])

    def test_is_none_spec_attr_mul_none(self):
        class Box:
            def __init__(self, x):
                self.x = x

        v16.enable(warmup=1)
        def check_attr_is_none(b):
            v = b.x
            return v is None

        b_list = Box([1.0, 2.0])
        for _ in range(5):
            self.assertFalse(check_attr_is_none(b_list))
        b_list.x = None
        self.assertTrue(check_attr_is_none(b_list))

        v16.enable(warmup=1)
        def check_arr_is_none(b):
            v = b.x
            return v is None

        b_arr = Box(array.array("d", [1.0, 2.0]))
        for _ in range(5):
            self.assertFalse(check_arr_is_none(b_arr))
        b_arr.x = None
        self.assertTrue(check_arr_is_none(b_arr))

        class Holder:
            def __init__(self, items):
                self.items = items

        class MulNone:
            def __mul__(self, _n):
                return None

        v16.enable(warmup=1)
        def check_mul_is_none(h, n: int):
            return (h.items * n) is None

        h = Holder([1])
        for _ in range(5):
            self.assertFalse(check_mul_is_none(h, 3))
        h.items = MulNone()
        self.assertTrue(check_mul_is_none(h, 3))

    def test_mut_default_callee_no_replay(self):
        acc = [0]

        def bump(x, a=acc):
            a[0] = a[0] + 1
            return x + a[0]

        ns = {"bump": bump, "v16": v16}
        exec(
            "v16.enable(warmup=1)\n"
            "def caller(x: int):\n"
            "    y = bump(x)\n"
            "    return x + x + y\n",
            ns,
        )
        caller = ns["caller"]
        for i in range(1, 5):
            self.assertEqual(caller(3), 9 + i)
        acc[0] = 0
        big = 1 << 62
        got = caller(big)
        self.assertEqual(acc, [1])
        self.assertEqual(got, big + big + (big + 1))

    def test_loop_effect_fake_math_len(self):
        log_m: list = []

        class FakeMath:
            def sin(self, x):
                log_m.append(x)
                return 0.0

        v16.enable(warmup=1)
        def loop_fake_math(xs, m):
            s = 0
            for x in xs:
                s = s + x
                m.sin(x)
            return s

        fm = FakeMath()
        for _ in range(4):
            log_m.clear()
            self.assertEqual(loop_fake_math([1, 2, 3], fm), 6)
            self.assertEqual(log_m, [1, 2, 3])
        log_m.clear()
        big_xs = [1, 1 << 62, 1 << 62]
        self.assertEqual(loop_fake_math(big_xs, fm), sum(big_xs))
        self.assertEqual(log_m, big_xs)

        log_l: list = []

        def shadowed_len(x):
            log_l.append(x)
            return 1

        ns = {"len": shadowed_len, "v16": v16}
        exec(
            "v16.enable(warmup=1)\n"
            "def loop_shadowed_len(xs):\n"
            "    s = 0\n"
            "    for x in xs:\n"
            "        s = s + x\n"
            "        len(x)\n"
            "    return s\n",
            ns,
        )
        loop_shadowed_len = ns["loop_shadowed_len"]
        for _ in range(4):
            log_l.clear()
            self.assertEqual(loop_shadowed_len([1, 2, 3]), 6)
            self.assertEqual(log_l, [1, 2, 3])
        log_l.clear()
        self.assertEqual(loop_shadowed_len(big_xs), sum(big_xs))
        self.assertEqual(log_l, big_xs)

    def test_custom_huge_len_no_wraparound(self):
        class Holder:
            def __init__(self, items):
                self.items = items

        class HugeLen:
            def __len__(self):
                return 1 << 62

        v16.enable(warmup=1)
        def double_len(h, log):
            log.append(1)
            n = len(h.items)
            return n + n

        h = Holder([1, 2, 3])
        log: list = []
        for _ in range(5):
            self.assertEqual(double_len(h, log), 6)
        log.clear()
        h.items = HugeLen()
        self.assertEqual(double_len(h, log), 1 << 63)
        self.assertEqual(log, [1])

    def test_pow_neg_inf_neg_zero_tiled(self):
        v16.enable(warmup=1)
        def fpow(a: float, b: float) -> float:
            return a ** b

        for _ in range(5):
            self.assertEqual(fpow(2.0, 3.0), 8.0)
        for z in (0.0, -0.0):
            got = fpow(z, float("-inf"))
            self.assertTrue(math.isinf(got) and got > 0.0)
            self.assertEqual(struct.pack("!d", got), struct.pack("!d", z ** float("-inf")))

        v16.enable(warmup=1)
        def sum_from_neg_zero(xs: list[float]) -> float:
            s = -0.0
            for x in xs:
                s += x
            return s

        for _ in range(4):
            self.assertEqual(sum_from_neg_zero([1.0, 2.0]), 3.0)
        for empty_or_neg0 in ([], [-0.0], [-0.0, -0.0]):
            expected = -0.0
            for v in empty_or_neg0:
                expected += v
            got = sum_from_neg_zero(empty_or_neg0)
            self.assertEqual(struct.pack("!d", got), struct.pack("!d", expected))

        v16.enable(warmup=1)
        def strict_dot_ieee(a, b):
            s = 0.0
            for i in range(len(a)):
                s += a[i] * b[i]
            return s

        a_trip = array.array("d", [1.0 + 2.0 ** -27, -1.0])
        b_trip = array.array("d", [1.0 - 2.0 ** -27, 1.0])
        ref_dot = 0.0
        for i in range(len(a_trip)):
            ref_dot += a_trip[i] * b_trip[i]
        for _ in range(5):
            got_dot = strict_dot_ieee(a_trip, b_trip)
            self.assertEqual(struct.pack("!d", got_dot), struct.pack("!d", ref_dot))

    def test_list_f64_del_backedge_effect(self):
        # 1. Entry-validated list[float] rejects __del__/non-float elements before any STORE_SUBSCR
        hits: list[int] = []

        class PoisonDel:
            def __del__(self):
                hits.append(99)

        def _leaf_k(i: int, j: int) -> float:
            ij = i + j
            return 1.0 / (ij * (ij + 1) * 0.5 + i + 1.0)

        v16.enable(warmup=1)
        def kernel_list_f64(u: list[float], out: list[float], n: int) -> None:
            for i in range(n):
                s = 0.0
                for j in range(n):
                    s += _leaf_k(i, j) * u[j]
                out[i] = s

        for _ in range(4):
            u0 = [1.0, 2.0, 3.0]
            o0 = [0.0, 0.0, 0.0]
            kernel_list_f64(u0, o0, 3)

        # Aliased u is out with all floats must match CPython exactly
        a_jit = [1.0, 2.0, 3.0]
        a_ref = [1.0, 2.0, 3.0]
        kernel_list_f64(a_jit, a_jit, 3)
        for i in range(3):
            s = 0.0
            for j in range(3):
                s += _leaf_k(i, j) * a_ref[j]
            a_ref[i] = s
        self.assertEqual(a_jit, a_ref)

        # Poison element in `out` must bail BEFORE any mutation or double-__del__
        hits.clear()
        u_bad = [1.0, 2.0]
        out_bad: list = [PoisonDel(), 0.0]
        kernel_list_f64(u_bad, out_bad, 2)
        self.assertEqual(hits, [99])

        # 2. Self-recursive function with Evil.__add__ side effect before recursive bailout must not double side effects
        rec_hits: list[int] = []

        class EvilNum:
            def __add__(self, other):
                rec_hits.append(1)
                return 7

        v16.enable(warmup=1)
        def rec_tree_sum(node):
            item, left, right = node
            if left is None:
                return item
            return (item + rec_tree_sum(left)) + rec_tree_sum(right)

        good_tree = (1, (2, None, None), (3, None, None))
        for _ in range(5):
            self.assertEqual(rec_tree_sum(good_tree), 6)
        rec_hits.clear()
        bad_tree = (EvilNum(), (1, None, None), "NOT_A_TUPLE")
        with self.assertRaises(ValueError):
            rec_tree_sum(bad_tree)
        self.assertEqual(rec_hits, [1])

        # 3. Dynamic loop-backedge side effect via Evil.__add__ after an overflow site on iteration 1
        loop_hits: list[int] = []

        class EvilAddLoop:
            def __add__(self, other):
                loop_hits.append(1)
                return self

        v16.enable(warmup=1)
        def loop_backedge_se(x, big: int) -> int:
            acc = 0
            for i in range(2):
                if i == 1:
                    acc = big + big
                _ = x + 1
            return acc

        for _ in range(5):
            self.assertEqual(loop_backedge_se(10, 5), 10)
        loop_hits.clear()
        self.assertEqual(loop_backedge_se(EvilAddLoop(), 1 << 62), 1 << 63)
        self.assertEqual(loop_hits, [1, 1])

        v16.enable(warmup=1)
        def loop_backedge_se_obj(x, big: int) -> int:
            acc = 0
            for i in range(2):
                if i == 1:
                    acc = big + big
                _ = x + 1
            return acc

        for _ in range(5):
            self.assertEqual(loop_backedge_se_obj(EvilAddLoop(), 5), 10)
        loop_hits.clear()
        self.assertEqual(loop_backedge_se_obj(EvilAddLoop(), 1 << 62), 1 << 63)
        self.assertEqual(loop_hits, [1, 1])

    def test_inplace_list_bool_int0_tiled(self):
        # 1. P0 (#245): in-place `+=` on aliased `list[float]` must invalidate proven_all_f64 (no OOB read of None)
        v16.enable(warmup=1)
        def oob_read_none_indexed(a: list[float], n: int) -> float:
            b = a
            b += (None,)
            s = 0.0
            for i in range(n):
                s += a[i]
            return s

        v16.enable(warmup=1)
        def oob_read_none_iter(a: list[float]) -> float:
            b = a
            b += (None,)
            s = 0.0
            for x in a:
                s += x
            return s

        for _ in range(4):
            self.assertEqual(oob_read_none_indexed([1.0], 1), 1.0)
        with self.assertRaises(TypeError):
            oob_read_none_indexed([1.0], 2)
        for _ in range(4):
            with self.assertRaises(TypeError):
                oob_read_none_iter([1.0])

        # 2. P0 (#245): `proven_schema` HEAPTYPE item with custom `__bool__` must not replay side effects on mid-loop overflow
        bool_hits: list[int] = []

        class BoolItem:
            __slots__ = ("val",)

            def __init__(self, val: float):
                self.val = val

            def __bool__(self):
                bool_hits.append(1)
                return True

        class Container:
            __slots__ = ("items",)

            def __init__(self, items):
                self.items = items

            v16.enable(warmup=1)
            def run(self, n: int) -> int:
                acc = 1
                for item in self.items:
                    if item:
                        acc = acc * n
                return acc

        c = Container([BoolItem(1.0), BoolItem(2.0), BoolItem(3.0)])
        for _ in range(5):
            self.assertEqual(c.run(2), 8)
        bool_hits.clear()
        self.assertEqual(c.run(1 << 24), (1 << 24) ** 3)
        self.assertEqual(bool_hits, [1, 1, 1])

        # 3. P1 (#245): `s = 0` (int) accumulator must return exact `int 0` on empty seqs and exact `int` on int lists
        v16.enable(warmup=1)
        def sum_int0(xs: list[float]):
            s = 0
            for x in xs:
                s += x
            return s

        v16.enable(warmup=1)
        def dot_int0(a, b):
            s = 0
            for i in range(len(a)):
                s += a[i] * b[i]
            return s

        warm_f = [1.0] * 2050
        warm_a = array.array("d", [1.0] * 64)
        for _ in range(5):
            self.assertEqual(sum_int0(warm_f), 2050.0)
            self.assertEqual(dot_int0(warm_a, warm_a), 64.0)

        got_empty_sum = sum_int0([])
        self.assertIs(type(got_empty_sum), int)
        self.assertEqual(got_empty_sum, 0)

        got_int_sum = sum_int0([1, 2, 3])
        self.assertIs(type(got_int_sum), int)
        self.assertEqual(got_int_sum, 6)

        empty_arr = array.array("d")
        got_empty_dot = dot_int0(empty_arr, empty_arr)
        self.assertIs(type(got_empty_dot), int)
        self.assertEqual(got_empty_dot, 0)
if __name__ == "__main__":
    unittest.main(verbosity=2)
