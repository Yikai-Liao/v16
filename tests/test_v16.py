# SPDX-License-Identifier: MIT
import array
import contextlib
import gc
import json
import math
import os
import random
import subprocess
import sys
import threading
import types
import unittest
from pathlib import Path

import v16
import v16.debug

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "python"))
import suites._registry as suite_registry


class SlottedOrder:
    __slots__ = ("score", "bonus", "tag")

    def __init__(self, score: float, bonus: float, tag: int):
        self.score = score
        self.bonus = bonus
        self.tag = tag


class RegularOrder:
    def __init__(self, score: float, bonus: float, tag: int):
        self.score = score
        self.bonus = bonus
        self.tag = tag


class Vec3:
    __slots__ = ("x", "y", "z")

    def __init__(self, v: float):
        self.x = math.sin(v)
        self.y = math.cos(v)
        self.z = v * 0.5

    def scale_in_place(self, s: float):
        self.x = self.x * s
        self.y = self.y * s
        self.z = self.z * s


GLOBAL_FACTOR = 7



def top_rec_fib(n: int) -> int:
    if n < 2:
        return n
    return top_rec_fib(n - 1) + top_rec_fib(n - 2)


def bitmix_loop(n: int) -> int:
    acc = 0
    for i in range(n):
        acc += (i * 3) ^ (i >> 1)
    return acc


def general_list_mutations(n: int) -> int:
    # Arbitrary pop(idx), insert(idx, v), and arbitrary stepped slice assignment (not just idx=0!)
    a = list(range(n))
    b = a[:]
    v = a.pop(2)
    a.insert(n - 2, v)
    b[1:5] = a[4:0:-1]
    s = 0
    for i in range(n):
        s += a[i] * 3 + b[i]
    return s


def aos_sroa_pipeline(n: int) -> float:
    pts = [None] * n
    for i in range(n):
        pts[i] = Vec3(float(i) * 0.1 + 0.5)
    for p in pts:
        p.scale_in_place(1.25)
    last = pts[n - 1]
    return last.x + last.y + last.z


def trig_energy(n: int, step: float) -> float:
    acc = 0.0
    for i in range(n):
        x = i * step + 0.1
        acc += math.sin(x) * math.cos(x) + math.sqrt(x)
    return acc


def py_floor_div_mod(a: int, b: int) -> int:
    return (a // b) * 1000 + (a % b)


def dot_buf(a, b) -> float:
    acc = 0.0
    for i in range(len(a)):
        acc += a[i] * b[i]
    return acc


def watched_global_fn(x: int) -> int:
    return x * GLOBAL_FACTOR + 1


def sort_orders_in_jit(items):
    items.sort(key=lambda o: o.score * 0.8 + o.bonus)
    return items


def _process_enable_scan_probe(value: int) -> int:
    return value + 1


class TestKernelCohortTelemetry(unittest.TestCase):
    def test_native_calls_cohort_telemetry(self):
        def target(value):
            return value * 2

        def inner_a(value):
            return value + 1

        def inner_b(value):
            return value + 2

        class Runtime:
            def __init__(self, stats, per_fn):
                self._stats = stats
                self._per_fn = per_fn

            def stats(self):
                return self._stats

            def inspect(self, fn):
                return self._per_fn[fn]

            def disabled(self):
                return contextlib.nullcontext()

        def snap(compiled, calls):
            return {
                "compiled": compiled,
                "native_calls": calls,
                "native_ok_returns": calls,
                "deopt_exits": 0,
                "stock_fallbacks": 0,
                "compile_metrics": None,
                "recompile_epoch": None,
            }

        def verify(native_calls_after):
            kernel = suite_registry.Kernel.__new__(suite_registry.Kernel)
            kernel.runtime = Runtime(
                {"compiled_functions": 1, "native_calls": native_calls_after, "unit_allocs": 14},
                {target: snap(True, native_calls_after)},
            )
            kernel.case = types.SimpleNamespace(lane="py315", id="telemetry/probe/pr_core@serial")
            kernel.mode = "v16"
            kernel.compile_stats = {}
            kernel.capabilities = types.SimpleNamespace(prim_metrics=False)
            kernel.hot_targets = [target]
            kernel.before_targets = [snap(True, 40)]
            kernel.before = {"compiled_functions": 0, "native_calls": 40, "unit_allocs": 10}
            kernel.python = target
            kernel.base = 5
            kernel.outputs = [target(5), target(6), target(7)]
            kernel.digest = "probe"
            return kernel.verify(3).aux

        inactive = verify(40)
        self.assertEqual(inactive["compiled_functions"], 1.0)
        self.assertEqual(inactive["native_calls"], 0.0)
        self.assertEqual(inactive["execution_tier"], 0.0)
        self.assertEqual(inactive["fallback"], 1.0)
        self.assertEqual(inactive["unit_allocs"], 4.0)

        active = verify(43)
        self.assertEqual(active["compiled_functions"], 1.0)
        self.assertEqual(active["native_calls"], 3.0)
        self.assertEqual(active["execution_tier"], 1.0)
        self.assertEqual(active["fallback"], 0.0)

        # Uncompiled outer target without compiled inner targets must stay honest (fallback=1).
        kernel = suite_registry.Kernel.__new__(suite_registry.Kernel)
        kernel.runtime = Runtime(
            {"compiled_functions": 2, "native_calls": 43, "unit_allocs": 14},
            {target: snap(False, 0)},
        )
        kernel.case = types.SimpleNamespace(lane="py315", id="telemetry/uncompiled/pr_core@serial")
        kernel.mode = "v16"
        kernel.compile_stats = {}
        kernel.capabilities = types.SimpleNamespace(prim_metrics=False)
        kernel.hot_targets = [target]
        kernel.before_targets = [snap(False, 0)]
        kernel.before = {"compiled_functions": 1, "native_calls": 40, "unit_allocs": 10}
        kernel.python = target
        kernel.base = 5
        kernel.outputs = [target(5), target(6), target(7)]
        kernel.digest = "uncompiled"
        uncompiled = kernel.verify(3).aux
        self.assertEqual(uncompiled["compiled_functions"], 0.0)
        self.assertEqual(uncompiled["native_calls"], 0.0)
        self.assertEqual(uncompiled["execution_tier"], 0.0)
        self.assertEqual(uncompiled["fallback"], 1.0)

        # The outer target can remain uncompiled while tracked compiled inner callees execute.
        kernel = suite_registry.Kernel.__new__(suite_registry.Kernel)
        kernel.runtime = Runtime(
            {"compiled_functions": 2, "native_calls": 43, "unit_allocs": 14},
            {target: snap(False, 0), inner_a: snap(True, 22), inner_b: snap(True, 21)},
        )
        kernel.case = types.SimpleNamespace(lane="py315", id="telemetry/inner/pr_core@serial")
        kernel.mode = "v16"
        kernel.compile_stats = {}
        kernel.capabilities = types.SimpleNamespace(prim_metrics=False)
        kernel.hot_targets = [target, inner_a, inner_b]
        kernel.before_targets = [snap(False, 0), snap(True, 20), snap(True, 20)]
        kernel.before = {"compiled_functions": 1, "native_calls": 40, "unit_allocs": 10}
        kernel.python = target
        kernel.base = 5
        kernel.outputs = [target(5), target(6), target(7)]
        kernel.digest = "inner"
        inner = kernel.verify(3).aux
        self.assertEqual(inner["compiled_functions"], 2.0)
        self.assertEqual(inner["native_calls"], 3.0)
        self.assertEqual(inner["execution_tier"], 1.0)
        self.assertEqual(inner["fallback"], 0.0)


class TestV16Conformance(unittest.TestCase):
    def test_failed_range_no_global_watch(self):
        v16.enable(warmup=1)
        fallback_globals = globals()
        exec(
            "def fallback():\n"
            "    values = {}\n"
            "    for i in range(400):\n"
            "        values[str(i)] = i\n"
            "    return len(values)",
            fallback_globals,
        )
        fallback = fallback_globals["fallback"]
        for _ in range(20):
            self.assertEqual(fallback(), 400)
        self.assertFalse(v16.inspect(fallback)["compiled"])
        before = v16.stats()["watcher_invalidations"]
        fallback_globals["range"] = lambda stop: ()
        self.assertEqual(fallback(), 0)
        self.assertEqual(v16.stats()["watcher_invalidations"] - before, 0)
        del fallback_globals["range"]

        compiled_globals = globals()
        exec(
            "def compiled(bias):\n"
            "    total = bias - bias\n"
            "    for i in range(400):\n"
            "        total += i\n"
            "    return total",
            compiled_globals,
        )
        compiled = compiled_globals["compiled"]
        for _ in range(20):
            self.assertEqual(compiled(1), sum(range(400)))
        self.assertTrue(v16.inspect(compiled)["compiled"])
        before = v16.stats()["watcher_invalidations"]
        compiled_globals["range"] = lambda stop: ()
        self.assertEqual(compiled(1), 0)
        self.assertGreater(v16.stats()["watcher_invalidations"] - before, 0)
        del compiled_globals["range"]

    def test_range_const_bounds_exc_handlers(self):
        def sum_const_stop(bias):
            total = 0
            for i in range(256):
                total += i
            return total

        def sum_large_const_stop(bias):
            total = 0
            for i in range(1000):
                total += i
            return total

        def sum_const_start_stop(bias):
            total = 0
            for i in range(10, 500):
                total += i
            return total

        def sum_negative_start(bias):
            total = 0
            for i in range(-5, 300):
                total += i
            return total

        def sum_mixed_start(stop):
            total = 0
            for i in range(stop, 500):
                total += i
            return total

        def sum_mixed_stop(start):
            total = 0
            for i in range(start, 500):
                total += i
            return total

        def empty_zero(bias):
            total = 0
            for i in range(0):
                total += i
            return total

        def empty_negative(bias):
            total = 0
            for i in range(-10):
                total += i
            return total

        def caught_inside_loop():
            total = 0
            for i in range(400):
                try:
                    total += 100 // (i - 200)
                except ZeroDivisionError:
                    total += 7
            return total

        cases = [
            (sum_const_stop, (1,), sum(range(256))),
            (sum_large_const_stop, (1,), sum(range(1000))),
            (sum_const_start_stop, (1,), sum(range(10, 500))),
            (sum_negative_start, (1,), sum(range(-5, 300))),
            (sum_mixed_start, (10,), sum(range(10, 500))),
            (sum_mixed_stop, (-5,), sum(range(-5, 500))),
            (empty_zero, (1,), 0),
            (empty_negative, (1,), 0),
            (caught_inside_loop, (), sum(7 if i == 200 else 100 // (i - 200) for i in range(400))),
        ]
        for function, args, expected in cases:
            with self.subTest(function=function.__name__):
                for _ in range(20):
                    self.assertEqual(function(*args), expected)
                should_compile = function in (
                    sum_const_stop,
                    sum_large_const_stop,
                    sum_const_start_stop,
                    sum_negative_start,
                    sum_mixed_start,
                    sum_mixed_stop,
                    empty_zero,
                    empty_negative,
                )
                self.assertIs(v16.inspect(function)["compiled"], should_compile)

        def float_bound():
            for i in range(1.5):
                return i
            return 0

        def bool_bound():
            total = 0
            for i in range(True):
                total += i + 1
            return total

        def overflow_bound():
            total = 0
            for i in range(1267650600228229401496703205376, 1267650600228229401496703205376):
                total += i
            return total

        with self.assertRaises(TypeError):
            float_bound()
        self.assertEqual(bool_bound(), 1)
        self.assertEqual(overflow_bound(), 0)
        for function in (float_bound, bool_bound, overflow_bound):
            for _ in range(20):
                try:
                    function()
                except TypeError:
                    pass
            self.assertFalse(v16.inspect(function)["compiled"])

    def setUp(self):
        v16.debug.set_compile_fuel(None)
        v16.debug.set_max_code_bytes(None)
        v16.debug.set_allocator_mode("auto")
        v16.stats(reset=True)
        v16.enable(warmup=4)

    def tearDown(self):
        v16.disable()
        v16.debug.set_compile_fuel(None)
        v16.debug.set_max_code_bytes(None)
        v16.debug.set_allocator_mode("auto")

    def test_process_enable_cli_and_env_autoload(self):
        v16.disable()

        v16.enable(warmup=1)
        def sq_sum(n: int) -> int:
            s = 0
            for i in range(n):
                s += i * i
            return s

        for _ in range(4):
            self.assertEqual(sq_sum(20), sum(i * i for i in range(20)))
        self.assertTrue(v16.inspect(sq_sum)["compiled"])

        # Verify `python -m v16 -c "..."` CLI entry point & `V16=1` env var!
        env = dict(os.environ)
        out = subprocess.check_output(
            [sys.executable, "-m", "v16", "-c", "import v16; assert v16.is_enabled(); print('CLI_OK')"],
            env=env,
            text=True,
        )
        self.assertEqual(out.strip(), "CLI_OK")

    def test_general_list_slice_and_aos_sroa(self):
        v16.disable()
        ref_list = general_list_mutations(12)
        ref_aos = aos_sroa_pipeline(16)
        v16.enable(warmup=2)
        for _ in range(5):
            self.assertEqual(general_list_mutations(12), ref_list)
            self.assertAlmostEqual(aos_sroa_pipeline(16), ref_aos, places=12)
        # List/slice/SROA PrimIR slices are not yet lowered; functions must run cleanly via stock CPython.
        self.assertFalse(v16.inspect(general_list_mutations)["compiled"])
        self.assertFalse(v16.inspect(aos_sroa_pipeline)["compiled"])

    def test_dict_watch_rollback_dry_run(self):
        ns = {"g": float}
        locals_src = "\n".join(f"    local_{i} = {i}" for i in range(1024))
        exec(f"def fn(x):\n{locals_src}\n    return g(x + 1)\n", ns)
        fn = ns["fn"]
        for _ in range(4):
            self.assertEqual(fn(2.0), 3.0)
        self.assertTrue(v16.inspect(fn)["compiled"])
        self.assertFalse(v16.debug.dry_run(fn, [1])["ok"])
        ns["g"] = lambda value: 99.0
        self.assertEqual(fn(2.0), 99.0)

    def test_dict_watch_rollback_second_sig(self):
        ns = {"g": float}
        locals_src = "\n".join(f"    local_{i} = {i}" for i in range(1024))
        exec(f"def fn(x):\n{locals_src}\n    return g(x + 1)\n", ns)
        fn = ns["fn"]
        for _ in range(4):
            self.assertEqual(fn(2.0), 3.0)
        self.assertTrue(v16.inspect(fn)["compiled"])
        self.assertEqual(fn(1), 2.0)
        ns["g"] = lambda value: 99.0
        self.assertEqual(fn(2.0), 99.0)

    def test_overflow_floordiv_invalidation(self):
        def mul_add(a: int, b: int, c: int) -> int:
            return a * b + c

        for _ in range(10):
            self.assertEqual(mul_add(12, 34, 5), 413)
        self.assertTrue(v16.inspect(mul_add)["compiled"])
        self.assertEqual(mul_add(10**16, 10**16, 99), 10**32 + 99)
        self.assertEqual(mul_add("ab", 3, "c"), "abababc")

        for a, b in [(17, 5), (-17, 5), (17, -5), (-17, -5), (-20, 4), (19, 8)]:
            for _ in range(6):
                self.assertEqual(py_floor_div_mod(a, b), (a // b) * 1000 + (a % b))
        with self.assertRaises(ZeroDivisionError):
            py_floor_div_mod(10, 0)

        global GLOBAL_FACTOR
        GLOBAL_FACTOR = 7

        for _ in range(8):
            self.assertEqual(watched_global_fn(10), 71)
        GLOBAL_FACTOR = 100
        self.assertEqual(watched_global_fn(10), 1001)
        GLOBAL_FACTOR = 7


    def test_dual_isa_float_zero_nop(self):
        # Both ARM64 and x86_64 MUST compile full floating-point + libm + array loops with ZERO nop shells!
        def fp_poly_loop(n: int, step: float) -> float:
            acc = 0.0
            x = step
            for _ in range(n):
                acc = acc + x * x - 0.25 * x
                x = x + step
            return acc

        for arch in ("arm64", "x86_64"):
            res = v16.debug.dry_run(fp_poly_loop, [100, 0.05], arch=arch)
            self.assertTrue(res["ok"], f"{arch} FP compile failed: {res}")
            self.assertEqual(res["target"], arch)
            self.assertGreater(res["code_bytes"], 64)
            nops = [ins for ins in res["ir_asm_map"] if ins["asm"] == "nop"]
            self.assertEqual(len(nops), 0, f"Unexpected nop shell in {arch}: {nops}")
            parsed = json.loads(res["jsonl"])
            self.assertEqual(parsed["target"], arch)

        for arch in ("arm64", "x86_64"):
            res = v16.debug.dry_run(bitmix_loop, [100], arch=arch)
            self.assertTrue(res["ok"], f"{arch} failed: {res}")
            self.assertEqual([ins for ins in res["ir_asm_map"] if "nop" in ins["asm"].lower()], [])

    def test_pep649_pep814_tiling_recursion(self):
        # 1. PEP 649 Type-Hint Cold-Start BEFORE Call #1 + PEP 484 int->float acceptance
        def cold_hint(x: float, n: int) -> float:
            s = 0.0
            for i in range(n):
                s += x * (i + 1)
            return s

        self.assertAlmostEqual(cold_hint(42, 50), 42 * 1275, places=9)
        self.assertAlmostEqual(cold_hint(2.5, 50), 2.5 * 1275, places=9)
        ih = v16.inspect(cold_hint)
        self.assertEqual(ih["bailout_calls"], 0)

        # 2. 3-Strike Type-Hint Distrust & Automatic Empirical Recompilation
        def dishonest_hint(x: int):
            acc = x
            for _ in range(3):
                acc = acc + x
            return acc

        self.assertEqual(dishonest_hint(5), 20)
        for _ in range(5):
            self.assertEqual(dishonest_hint("xy"), "xyxyxyxy")
        self.assertEqual(dishonest_hint(5), 20)

        # 3. PEP 814 frozendict constant folding + L1-Tiled 8KiB Highway comprehension & reduction
        CFG = frozendict({"scale": 1.75, "offset": -0.5})

        def use_frozendict(n: int) -> float:
            s = 0.0
            for i in range(n):
                s += i * CFG["scale"] + CFG["offset"]
            return s

        def tiled_comp(xs: list[float]) -> list[float]:
            return [x * 2.5 - 1.25 for x in xs]


        self.assertAlmostEqual(use_frozendict(100), sum(i * 1.75 - 0.5 for i in range(100)), places=9)
        big = [float(i) * 0.125 for i in range(4096)]
        mapped = tiled_comp(big)
        self.assertEqual(len(mapped), 4096)
        self.assertAlmostEqual(mapped[3333], big[3333] * 2.5 - 1.25, places=9)
        self.assertEqual(top_rec_fib(18), 2584)
        vrep = v16.verify(aos_sroa_pipeline, [12])
        self.assertTrue(vrep['ok'])
        self.assertEqual(top_rec_fib(10), 55)


    def test_sort_and_pep3118_simd(self):
        arr_a = array.array("d", [i * 0.5 for i in range(256)])
        arr_b = array.array("d", [(i % 11) * 1.25 for i in range(256)])
        ref = sum(x * y for x, y in zip(arr_a, arr_b))
        for _ in range(8):
            self.assertAlmostEqual(dot_buf(arr_a, arr_b), ref, places=9)

        rng = random.Random(42)
        slotted = [SlottedOrder(float(rng.randint(-15, 15)), float(rng.randint(0, 4)), i) for i in range(200)]
        s_ref = sorted(slotted, key=lambda o: o.score * 0.8 + o.bonus)
        for _ in range(8):
            cp = list(slotted)
            sort_orders_in_jit(cp)
            self.assertEqual([o.tag for o in cp], [o.tag for o in s_ref])

    def test_no_shadow_interp_in_lifter(self):
        """Mechanical gate: forbid C-API bytecode escape hatches in the PrimIR lifter."""
        import re
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[1]
        forbidden = re.compile(
            r"\b(call_frame_pure|py_operation_steal|py_[a-z0-9_]+_steal|py_lift_[a-z0-9_]+"
            r"|PyObject_GetAttr|PyObject_SetAttr|PyObject_GetItem|PyObject_SetItem"
            r"|PyObject_GetIter|PyIter_Next|PyDict_New|PyList_Append|PySlice_New)\b"
        )
        for rel in ("cpp/src/v16/lift_py315.cpp", "cpp/src/v16/runtime_bridge.cpp"):
            text = (repo_root / rel).read_text(encoding="utf-8")
            hits = forbidden.findall(text)
            self.assertEqual(hits, [], f"Shadow-interpreter escape hatch found in {rel}: {hits}")

    def test_scalar_cfg_division_and_wide_dispatch(self):
        def joined(x):
            if x > 0:
                y = x + 1
            elif x == 0:
                y = 7
            else:
                y = x - 1
            return y

        def divide(a, b):
            return a / b

        def truth(x):
            if x:
                return 1
            return 0

        def loop(n, x):
            while n > 0:
                x = x * x + 0.125
                n -= 1
            return x

        namespace = {}
        exec("def wide(" + ",".join(f"a{i}" for i in range(12)) + "):\n"
             "    return " + "+".join(f"a{i}" for i in range(12)), namespace)
        wide = namespace["wide"]
        cases = [(joined, (2,)), (divide, (7, 2)), (truth, (0.5,)),
                 (loop, (3, 0.25)), (wide, tuple(range(12)))]
        for fn, args in cases:
            with v16.disabled():
                expected = fn(*args)
            for arch in ("arm64", "x86_64"):
                self.assertTrue(v16.debug.dry_run(fn, args, arch=arch)["ok"])
            v16.enable(warmup=1)
            for _ in range(4):
                self.assertEqual(fn(*args), expected)
            self.assertTrue(v16.inspect(fn)["compiled"])
            self.assertGreater(v16.inspect(fn)["native_calls"], 0)
        with self.assertRaises(ZeroDivisionError):
            divide(7, 0)
        # Exact Python rounding for large int true division (> 2**53).
        big_a, big_b = -1427512363003067526, -6355281454798040183
        with v16.disabled():
            expected_big = divide(big_a, big_b)
        self.assertEqual(divide(big_a, big_b).hex(), expected_big.hex())
        self.assertEqual(joined(-2), -3)
        self.assertEqual(joined(0), 7)
        self.assertEqual(truth(float("nan")), 1)
        # Mixed float+int >4-arg calls and mismatched tuple return shapes stay exact.
        def wide_mix(a0, a1, a2, a3, a4):
            return a0 + a1 + a2 + a3 + a4

        def bad_tuple_arity(flag, x):
            if flag:
                return (x, x + 1)
            return (x, x + 1, x + 2)

        def bad_tuple_reps(flag, x):
            if flag:
                return (x, 1)
            return (x, 1.5)

        v16.enable(warmup=1)
        for _ in range(4):
            self.assertEqual(wide_mix(1, 2.5, 3, 4, 5), 15.5)
            self.assertEqual(wide_mix(1, 2, 3, 4, 5.5), 15.5)
            self.assertEqual(bad_tuple_arity(True, 3), (3, 4))
            self.assertEqual(bad_tuple_arity(False, 3), (3, 4, 5))
            self.assertEqual(bad_tuple_reps(True, 3), (3, 1))
            self.assertEqual(bad_tuple_reps(False, 3), (3, 1.5))

        # Tuple returns taking overflow deopt into resume_boxed must preserve full arity/reps.
        def pair_ovf(x):
            return x + 1, x

        def triple_ovf(x):
            return x, x - 1, True

        def quad_ovf(x):
            return x + 1, 2.5, x - 1, False

        for _ in range(4):
            self.assertEqual(pair_ovf(5), (6, 5))
            self.assertEqual(triple_ovf(5), (5, 4, True))
            self.assertEqual(quad_ovf(5), (6, 2.5, 4, False))
        self.assertTrue(v16.inspect(pair_ovf)["compiled"])
        self.assertTrue(v16.inspect(triple_ovf)["compiled"])
        self.assertTrue(v16.inspect(quad_ovf)["compiled"])
        hi = (1 << 63) - 1
        lo = -(1 << 63)
        res2 = pair_ovf(hi)
        self.assertEqual(res2, (1 << 63, hi))
        self.assertEqual(sys.getrefcount(res2[0]), 2)
        self.assertEqual(triple_ovf(lo), (lo, lo - 1, True))
        self.assertEqual(quad_ovf(hi), (1 << 63, 2.5, hi - 1, False))

        # Wide 14-arg signatures with identical 16-bit multiply-by-33 overflow_hash must not collide.
        marker_a = object()
        marker_b = object()
        args_a = (1, 2, 3, 4, 5, 6, 7, 8, 9, True, False, True, marker_a, False)
        args_b = (1, 2, 3, 4, 5, 6, 7, 8, True, False, True, 9, True, marker_b)
        rc_a0, rc_b0 = sys.getrefcount(marker_a), sys.getrefcount(marker_b)

        def col12_ab(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13):
            return a12

        def col12_ba(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13):
            return a12

        def col13_ba(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13):
            return a13

        for _ in range(3):
            self.assertIs(col12_ab(*args_a), marker_a)
        self.assertTrue(v16.inspect(col12_ab)["compiled"])
        for _ in range(3):
            got_b = col12_ab(*args_b)
            self.assertIs(got_b, True)
            self.assertIs(type(got_b), bool)
            self.assertIs(col12_ab(*args_a), marker_a)

        for _ in range(3):
            got_b0 = col12_ba(*args_b)
            self.assertIs(got_b0, True)
            self.assertIs(type(got_b0), bool)
            self.assertIs(col13_ba(*args_b), marker_b)
        self.assertTrue(v16.inspect(col12_ba)["compiled"])
        self.assertTrue(v16.inspect(col13_ba)["compiled"])
        for _ in range(3):
            self.assertIs(col12_ba(*args_a), marker_a)
            got_a13 = col13_ba(*args_a)
            self.assertIs(got_a13, False)
            self.assertIs(type(got_a13), bool)
            self.assertIs(col13_ba(*args_b), marker_b)
        for extra in (
            (1, 2, 3, 4, 5, 6, 7, 8, True, True, False, 9, marker_a, True),
            (1, 2, 3, 4, 5, 6, 7, 8, False, True, True, 9, True, marker_b),
            (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, True, False, marker_a, marker_b),
        ):
            for _ in range(3):
                self.assertIs(col12_ab(*extra), extra[12])
        del extra
        self.assertEqual(sys.getrefcount(marker_a), rc_a0)
        self.assertEqual(sys.getrefcount(marker_b), rc_b0)

        # Box a mixed-representation tuple while watcher invalidation reclaims units.
        import time
        gate_ns = {}
        exec(
            "def race_tuple(x):\n"
            "    return (abs(x) + 1, 2.5, x * 2, True) if x > 0 else (abs(x) - 1, 2.5, x * 2, False)\n",
            gate_ns,
        )
        race_fn = gate_ns["race_tuple"]
        expected_pos = (8, 2.5, 14, True)
        expected_neg = (2, 2.5, -6, False)
        for _ in range(3):
            self.assertEqual(race_fn(7), expected_pos)
            self.assertEqual(race_fn(-3), expected_neg)
        info0 = v16.inspect(race_fn)
        self.assertTrue(info0["compiled"])
        self.assertGreater(info0["native_calls"], 0)
        st0 = v16.stats()
        start_bar = threading.Barrier(5)
        stop_ev = threading.Event()
        errs = []

        def caller():
            try:
                start_bar.wait()
                while not stop_ev.is_set():
                    if race_fn(7) != expected_pos or race_fn(-3) != expected_neg:
                        errs.append("mismatch")
                        break
            except Exception as exc:
                errs.append(repr(exc))

        workers = [threading.Thread(target=caller) for _ in range(4)]
        for th in workers:
            th.start()
        start_bar.wait()
        for step in range(32):
            if step % 2 == 0:
                gate_ns["abs"] = abs
            else:
                gate_ns.pop("abs", None)
            for _ in range(200):
                if v16.inspect(race_fn)["compiled"]:
                    break
                time.sleep(0.0005)
        stop_ev.set()
        for th in workers:
            th.join()
        self.assertEqual(errs, [])
        st1 = v16.stats()
        self.assertGreaterEqual(st1["watcher_invalidations"] - st0["watcher_invalidations"], 16)
        self.assertGreaterEqual(st1["unit_reclaims"] - st0["unit_reclaims"], 16)
        self.assertGreater(v16.inspect(race_fn)["native_calls"], info0["native_calls"] + 32)

    def test_watched_libm_domain_and_invalidation(self):
        def sqrt_probe(x):
            return math.sqrt(x)

        v16.enable(warmup=1)
        for _ in range(5):
            self.assertEqual(sqrt_probe(9.0), 3.0)
        self.assertTrue(v16.inspect(sqrt_probe)["compiled"])
        with self.assertRaises(ValueError):
            sqrt_probe(-1.0)
        original = math.sqrt
        try:
            math.sqrt = lambda value: value + 20.0
            self.assertEqual(sqrt_probe(9.0), 29.0)
        finally:
            math.sqrt = original
        # sin/cos/tan domain errors on +-inf while NaN returns NaN.
        def trig_probe(x):
            return math.sin(x) + math.cos(x) + math.tan(x)

        v16.enable(warmup=1)
        for _ in range(4):
            self.assertAlmostEqual(trig_probe(0.5), math.sin(0.5) + math.cos(0.5) + math.tan(0.5))
        for bad in (float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                trig_probe(bad)
        self.assertTrue(math.isnan(trig_probe(float("nan"))))
        # Spoofed ModuleType("math") must not be specialized to real stdlib math.
        fake_math = types.ModuleType("math")
        fake_math.sin = lambda v: v + 100.0
        ns = {"math": fake_math}
        exec("def spoofed(x): return math.sin(x)", ns)
        v16.enable(warmup=1)
        for _ in range(4):
            self.assertEqual(ns["spoofed"](1.0), 101.0)
        # Reassigning math.__class__ to a subclass overriding __getattribute__ must not be bypassed.
        class MathSub(types.ModuleType):
            def __getattribute__(self, name):
                if name == "sqrt":
                    return lambda v: 123.0
                return super().__getattribute__(name)

        def sub_probe(x):
            return math.sqrt(x)

        def loop_probe(n):
            acc = 0.0
            for i in range(n):
                acc += math.sqrt(i + 1.0) + math.hypot(i, 0.5)
            return acc

        v16.enable(warmup=1)
        for _ in range(4):
            self.assertEqual(sub_probe(9.0), 3.0)
            self.assertAlmostEqual(
                loop_probe(8),
                sum(math.sqrt(i + 1.0) + math.hypot(i, 0.5) for i in range(8)),
            )
        self.assertTrue(v16.inspect(sub_probe)["compiled"])
        self.assertTrue(v16.inspect(loop_probe)["compiled"])
        rc_before = sys.getrefcount(math)
        for _ in range(200):
            self.assertEqual(sub_probe(9.0), 3.0)
            loop_probe(4)
        self.assertEqual(sys.getrefcount(math), rc_before)
        orig_cls = math.__class__
        try:
            math.__class__ = MathSub
            self.assertEqual(sub_probe(9.0), 123.0)
            self.assertAlmostEqual(
                loop_probe(4),
                sum(123.0 + math.hypot(i, 0.5) for i in range(4)),
            )
        finally:
            math.__class__ = orig_cls

        # Direct global function alias from math ignores math.__class__ attribute hook, matching CPython.
        from math import sqrt as direct_sqrt
        d_ns = {"direct_sqrt": direct_sqrt}
        exec("def direct_probe(x): return direct_sqrt(x)", d_ns)
        direct_probe = d_ns["direct_probe"]

        for _ in range(4):
            self.assertEqual(direct_probe(16.0), 4.0)
        self.assertTrue(v16.inspect(direct_probe)["compiled"])
        try:
            math.__class__ = MathSub
            self.assertEqual(direct_probe(16.0), 4.0)
        finally:
            math.__class__ = orig_cls

        # Replacing sys.modules["math"] with cmath must not mis-lower cmath C functions to real libm.
        import cmath
        saved_sys_math = sys.modules["math"]
        try:
            sys.modules["math"] = cmath
            c_ns = {"math": cmath, "csin": cmath.sin}
            exec("def cmath_attr(x): return math.sin(x)\ndef cmath_alias(x): return csin(x)", c_ns)
            for _ in range(4):
                r_attr = c_ns["cmath_attr"](1.0)
                r_alias = c_ns["cmath_alias"](1.0)
                self.assertIs(type(r_attr), complex)
                self.assertIs(type(r_alias), complex)
                self.assertEqual(r_attr, cmath.sin(1.0))
                self.assertEqual(r_alias, cmath.sin(1.0))
        finally:
            sys.modules["math"] = saved_sys_math

        # Bit-exact 0-ULP CPython math.hypot parity on 1-ULP libm discriminating inputs.
        def hypot_probe(x, y):
            return math.hypot(x, y)

        for hx, hy in (
            ("0x1.c0daac37a5c39p+86", "0x1.52fa971244850p+60"),
            ("0x1.530fbfe5fbaf8p-174", "0x1.269e336ec8890p-200"),
            ("0x1.5158105667dc1p-127", "0x1.25deee9d227a3p-153"),
        ):
            fx, fy = float.fromhex(hx), float.fromhex(hy)
            for _ in range(4):
                got = hypot_probe(fx, fy)
                self.assertEqual(got.hex(), math.hypot(fx, fy).hex())
        self.assertTrue(v16.inspect(hypot_probe)["compiled"])

        # A rejected pre-import abs binding remains on the CPython fallback after restoration.
        # Pre-import builtins.abs rebinding must not poison abs/round or mutate builtins.abs.
        pre_import_out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import builtins\n"
                "orig_abs = builtins.abs\n"
                "builtins.abs = builtins.round\n"
                "import v16\n"
                "assert builtins.abs is builtins.round\n"
                "v16.enable(warmup=1)\n"
                "def f(x): return abs(x)\n"
                "for _ in range(4):\n"
                "    r = f(1.5)\n"
                "    assert r == 2 and type(r) is int, (r, type(r))\n"
                "r_alias = orig_abs if False else builtins.round\n"
                "def g(x): return r_alias(x)\n"
                "for _ in range(4):\n"
                "    rg = g(1.5)\n"
                "    assert rg == 2 and type(rg) is int, (rg, type(rg))\n"
                "builtins.abs = orig_abs\n"
                "def h(x): return abs(x)\n"
                "for _ in range(4):\n"
                "    ra = f(-3.5)\n"
                "    rh = h(-3.5)\n"
                "    assert ra == 3.5 and type(ra) is float, (ra, type(ra))\n"
                "    assert rh == 3.5 and type(rh) is float, (rh, type(rh))\n"
                "assert not v16.inspect(h)['compiled']\n"
                "print('PRE_IMPORT_ABS_OK')\n",
            ],
            text=True,
        )
        self.assertEqual(pre_import_out.strip(), "PRE_IMPORT_ABS_OK")

    def test_pre_import_stdlib_intrinsic_rebinding(self):
        child_args = [sys.executable]
        if sys._xoptions.get("gil") == "0":
            child_args.extend(["-X", "gil=0"])

        abs_out = subprocess.check_output(
            child_args
            + [
                "-c",
                "import builtins\n"
                "builtins.abs = builtins.hash\n"
                "expected = builtins.hash(1.5)\n"
                "import v16\n"
                "v16.enable(warmup=1)\n"
                "def f(x): return abs(x)\n"
                "for _ in range(4):\n"
                "    result = f(1.5)\n"
                "    assert result == expected and type(result) is int, (result, type(result))\n"
                "assert builtins.abs is builtins.hash\n"
                "print('PRE_IMPORT_ABS_HASH_OK')\n",
            ],
            text=True,
        )
        self.assertEqual(abs_out.strip(), "PRE_IMPORT_ABS_HASH_OK")

        sin_out = subprocess.check_output(
            child_args
            + [
                "-c",
                "import math\n"
                "math.sin = math.cos\n"
                "expected = math.cos(0.0)\n"
                "expected_cos = math.cos(0.5)\n"
                "import v16\n"
                "v16.enable(warmup=1)\n"
                "def f(x): return math.sin(x)\n"
                "for _ in range(4):\n"
                "    result = f(0.0)\n"
                "    assert result == expected == 1.0 and type(result) is float, result\n"
                "    result = f(0.5)\n"
                "    assert result == expected_cos and type(result) is float, result\n"
                "assert math.sin is math.cos\n"
                "print('PRE_IMPORT_MATH_SIN_COS_OK')\n",
            ],
            text=True,
        )
        self.assertEqual(sin_out.strip(), "PRE_IMPORT_MATH_SIN_COS_OK")

        cmath_out = subprocess.check_output(
            child_args
            + [
                "-c",
                "import cmath, sys\n"
                "sys.modules['math'] = cmath\n"
                "import v16\n"
                "v16.enable(warmup=1)\n"
                "def f(x): return cmath.sin(x)\n"
                "for _ in range(4):\n"
                "    r = f(1.0)\n"
                "    assert type(r) is complex and r == cmath.sin(1.0), (r, type(r))\n"
                "print('PRE_IMPORT_CMATH_SHADOW_OK')\n",
            ],
            text=True,
        )
        self.assertEqual(cmath_out.strip(), "PRE_IMPORT_CMATH_SHADOW_OK")

    def test_ic_contract_and_agent_debug_surface(self):
        import v16.debug as fdbg

        snap = fdbg.snapshot(bitmix_loop, [8])
        self.assertEqual(snap["schema"], "v16.debug.snapshot.v1")
        self.assertTrue(snap["ok"])
        self.assertTrue(len(snap["bytecode"]) > 0 and len(snap["flat_ssa"]) > 0)
        self.assertTrue(snap["arm64"]["code_bytes"] > 0 and snap["x86_64"]["code_bytes"] > 0)


    def test_semantic_edge_contracts(self):
        # 1. Shared PyCodeObject closures read their own func_closure via callable_ctx
        def make_scaler(k):
            v16.enable(warmup=1)
            def apply(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + k
                return s
            return apply

        c10, c25 = make_scaler(10), make_scaler(25)
        for _ in range(4):
            self.assertEqual(c10(5), sum(i + 10 for i in range(5)))
            self.assertEqual(c25(5), sum(i + 25 for i in range(5)))
        self.assertFalse(v16.inspect(c10).get("compiled"))

        # 2. LOAD_FAST_CHECK raises UnboundLocalError without crashing
        v16.enable(warmup=1)
        def maybe_unbound(flag: bool) -> object:
            for _ in range(2):
                if flag:
                    val = "ok_val"
            return val

        self.assertEqual(maybe_unbound(True), "ok_val")
        with self.assertRaises(UnboundLocalError):
            maybe_unbound(False)

        # 3. Non-bool COMPARE_OP rich comparison & bool bitwise preservation
        class SymExpr:
            def __init__(self, name): self.name = name
            def __eq__(self, other): return ("eq_node", self.name, other)

        v16.enable(warmup=1)
        def cmp_rich_and_bool(e, rhs, b1: bool, b2: bool):
            for _ in range(2):
                r = (e == rhs)
                bx = (b1 ^ b2) & True
            return r, bx

        ro, bo = cmp_rich_and_bool(SymExpr("x"), 7, True, False)
        self.assertEqual(ro, ("eq_node", "x", 7))
        self.assertIs(bo, True)

        # 4. int(float) arbitrary magnitude / NaN error & Sum1D Highway tiling
        v16.enable(warmup=1)
        def conv_f2i(x: float):
            for _ in range(2):
                out = int(x)
            return out

        self.assertEqual(conv_f2i(1e25), int(1e25))
        with self.assertRaises(ValueError):
            conv_f2i(float("nan"))

        v16.enable(warmup=1)
        def tiled_sum1d(xs: list[float]) -> float:
            s = 0.0
            for x in xs:
                s += x
            return s

        vals = [float(i) * 0.5 for i in range(2050)]
        self.assertEqual(tiled_sum1d(vals), sum(vals))
        self.assertFalse(v16.inspect(tiled_sum1d)["compiled"])

        # 5. Borrowed list[0] survival across mutation + zero side-effect replay on ZeroDivisionError
        v16.enable(warmup=1)
        def overwrite_head(xs: list):
            for _ in range(1):
                keep = xs[0]
                xs[0] = "replaced"
            return keep

        unique_str = "".join(["u", "n", "i", "q", "_12345"])
        box = [unique_str]
        del unique_str
        self.assertEqual(overwrite_head(box), "uniq_12345")

        v16.enable(warmup=1)
        def side_effect_then_div0(log: list, denom: int) -> int:
            log.append(1)
            for _ in range(1):
                q = 10 // denom
            return q

        ev = []
        self.assertEqual(side_effect_then_div0(ev, 2), 5)
        self.assertEqual(ev, [1])
        with self.assertRaises(ZeroDivisionError):
            side_effect_then_div0(ev, 0)
        self.assertEqual(ev, [1, 1])  # Exactly ONE append before ZeroDivisionError, zero replay!



    def test_py315_pyperformance_regressions(self):
        # 1. UNARY_NEGATIVE must invoke __neg__, NOT 0 - x (__rsub__) (SymPy signsimp regression)
        class NegExpr:
            def __init__(self, v): self.v = v
            def __neg__(self): return NegExpr(-self.v)
            def __rsub__(self, other): raise RuntimeError("__rsub__ must never be called for -x")

        v16.enable(warmup=1)
        def double_neg(e):
            return (-(-e)).v

        for _ in range(4):
            self.assertEqual(double_neg(NegExpr(19)), 19)

        # 2. Side-effecting function reading int-initialized attribute holding int-subclass (_ZeroSentinel)
        class ZeroSub(int): pass
        class FlagState:
            def __init__(self, f): self.flags = f

        v16.enable(warmup=1)
        def consume_and_or(it_list: list, st: FlagState) -> int:
            tok = it_list.pop(0)
            st.flags |= tok
            return int(st.flags)

        s1 = FlagState(0)
        self.assertEqual(consume_and_or([2], s1), 2)
        s2 = FlagState(ZeroSub(0))
        q = [4, 99]
        self.assertEqual(consume_and_or(q, s2), 4)
        self.assertEqual(q, [99])  # Must NOT replay pop(0)!

        # 3. Re-entrant recursive invalidation keeps active CompiledPyUnit alive (raytrace/sphinx 0x1a8 regression)
        class BaseNode:
            def eval_rec(self, children):
                s = 1
                for c in children:
                    s += c.eval_rec([])
                return s
        class SubNode(BaseNode): pass

        b, sub = BaseNode(), SubNode()
        for _ in range(10):
            self.assertEqual(b.eval_rec([b, b]), 3)
        self.assertEqual(b.eval_rec([sub, sub, sub, sub, sub]), 6)

    def test_public_api_surface_and_shared_options(self):
        expected_public = {
            "enable",
            "disable",
            "is_enabled",
            "disabled",
            "inspect",
            "stats",
            "verify",
        }
        self.assertEqual(set(v16.__all__), expected_public)
        self.assertNotIn("jit", v16.__all__)
        self.assertFalse(hasattr(v16, "jit"))
        v16.disable()
        v16.enable(warmup=1)
        self.assertEqual(_process_enable_scan_probe(4), 5)
        self.assertTrue(v16.inspect(_process_enable_scan_probe)["compiled"])

        def created_after_enable(value: int) -> int:
            return value + 2

        self.assertEqual(created_after_enable(4), 6)
        self.assertTrue(v16.inspect(created_after_enable)["active"])
        v16.enable(warmup=4)
        for moved in (
            "reset_stats",
            "compile_dry_run",
            "compiled_units",
            "set_compile_fuel",
            "enable_crash_diagnostics",
            "top_bailouts",
        ):
            self.assertFalse(hasattr(v16, moved), f"{moved} should live in v16.debug, not v16")

        expected_debug = {
            "snapshot",
            "dry_run",
            "bisect_command",
            "set_compile_fuel",
            "set_max_code_bytes",
            "set_allocator_mode",
            "compiled_units",
            "top_bailouts",
            "enable_crash_diagnostics",
            "memory_report",
        }
        self.assertTrue(expected_debug.issubset(set(v16.debug.__all__)))

        # Validate allocator mode and memory_report controls
        for mode in ("stock", "manual", "auto"):
            v16.debug.set_allocator_mode(mode)
        with self.assertRaises(ValueError):
            v16.debug.set_allocator_mode("invalid_mode")

        # Validate CLI and env share the same option parser
        env = dict(os.environ)
        env["V16"] = "3"
        env["V16_TYPE_HINTS"] = "0"
        env["V16_PARALLEL_LOOPS"] = "1"
        out_env = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import v16; st = v16.stats(); "
                "assert st['enabled'] and st['warmup_threshold'] == 3 and "
                "not st['type_hints'] and st['parallel_loops']; print('ENV_OK')",
            ],
            env=env,
            text=True,
        )
        self.assertEqual(out_env.strip(), "ENV_OK")

        env_clean = dict(os.environ)
        env_clean.pop("V16", None)
        env_clean.pop("V16_TYPE_HINTS", None)
        env_clean.pop("V16_PARALLEL_LOOPS", None)
        out_cli = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "v16",
                "--warmup=5",
                "--no-type-hints",
                "--parallel-loops",
                "-c",
                "import v16; st = v16.stats(); "
                "assert st['enabled'] and st['warmup_threshold'] == 5 and "
                "not st['type_hints'] and st['parallel_loops']; print('CLI_OPTS_OK')",
            ],
            env=env_clean,
            text=True,
        )
        self.assertEqual(out_cli.strip(), "CLI_OPTS_OK")

    def test_process_wide_enable_disable(self):
        v16.disable()
        self.assertFalse(v16.is_enabled())

        v16.enable(warmup=2)

        def process_sum(n: int) -> int:
            total = 0
            for value in range(n):
                total += value
            return total

        self.assertTrue(v16.is_enabled())
        for _ in range(4):
            self.assertEqual(process_sum(20), 190)
        self.assertTrue(v16.inspect(process_sum)["compiled"])

        with v16.disabled():
            self.assertFalse(v16.is_enabled())
            self.assertEqual(process_sum(20), 190)
        self.assertTrue(v16.is_enabled())
        self.assertEqual(process_sum(20), 190)

        v16.disable()
        self.assertFalse(v16.is_enabled())
        self.assertEqual(process_sum(20), 190)
        v16.enable(warmup=2)
        self.assertTrue(v16.is_enabled())
        self.assertEqual(process_sum(20), 190)

    def test_nested_concurrent_disabled(self):
        v16.enable(warmup=2)

        v16.enable(warmup=2)

        def global_sum(n: int) -> int:
            s = 0
            for i in range(n):
                s += i
            return s

        def explicit_sum(n: int) -> int:
            s = 0
            for i in range(n):
                s += i * 2
            return s

        for _ in range(4):
            self.assertEqual(global_sum(20), 190)
            self.assertEqual(explicit_sum(20), 380)
        self.assertTrue(v16.inspect(global_sum)["active"])
        self.assertTrue(v16.inspect(explicit_sum)["active"])

        # Nested `with v16.disabled():` preserves `user_enabled` and resumes with zero recompilation.
        with v16.disabled():
            self.assertFalse(v16.is_enabled())
            self.assertFalse(v16.inspect(global_sum)["active"])
            self.assertFalse(v16.inspect(explicit_sum)["active"])
            with v16.disabled():
                self.assertFalse(v16.is_enabled())
                self.assertEqual(global_sum(15), 105)
                self.assertEqual(explicit_sum(15), 210)
            self.assertFalse(v16.is_enabled())

        self.assertTrue(v16.is_enabled())
        self.assertTrue(v16.inspect(global_sum)["active"])
        self.assertTrue(v16.inspect(explicit_sum)["active"])
        self.assertEqual(global_sum(20), 190)
        self.assertEqual(explicit_sum(20), 380)

        # Calling `v16.disable()` INSIDE `with v16.disabled():` keeps global JIT off on exit,
        # while `v16.enable` resumes!
        with v16.disabled():
            v16.disable()
            self.assertFalse(v16.is_enabled())
        self.assertFalse(v16.is_enabled())
        self.assertFalse(v16.inspect(global_sum)["active"])
        self.assertFalse(v16.inspect(explicit_sum)["active"])

        # Calling `v16.enable()` INSIDE `with v16.disabled():` stays paused until exit!
        with v16.disabled():
            v16.enable(warmup=2)
            self.assertFalse(v16.is_enabled())
            self.assertFalse(v16.inspect(global_sum)["active"])
        self.assertTrue(v16.is_enabled())
        self.assertTrue(v16.inspect(global_sum)["active"])

        # Multi-threaded stress on concurrent `with v16.disabled():` + native calls
        errors: list[BaseException] = []
        barrier = threading.Barrier(4)

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for k in range(40):
                    if (k + tid) % 5 == 0:
                        with v16.disabled():
                            assert global_sum(10) == 45
                            assert explicit_sum(10) == 90
                    else:
                        assert global_sum(10) == 45
                        assert explicit_sum(10) == 90
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertTrue(v16.is_enabled())

    def test_function_destroy_cleanup_no_leak_or_uaf(self):
        v16.enable(warmup=1)
        gc.collect()
        base_tracked = v16.stats()["tracked_functions"]
        sentinel = object()
        rc_before = sys.getrefcount(sentinel)

        def template(n: int) -> int:
            s = 0
            for i in range(n):
                s += i + 1
            return s

        # Repeatedly create, compile, invoke, and destroy both closures and fresh FunctionTypes.
        for idx in range(150):
            def make_closure(k: int, tag: object):
                def inner(n: int) -> int:
                    s = 0
                    for i in range(n):
                        s += i + k
                    return s if tag is not None else -1
                return inner

            cl = make_closure(idx, sentinel)
            self.assertEqual(cl(12), sum(i + idx for i in range(12)))
            self.assertEqual(cl(12), sum(i + idx for i in range(12)))

            fresh_code = template.__code__.replace(co_name=f"_dyn_destroy_{idx}")
            fresh_fn = types.FunctionType(fresh_code, globals(), f"_dyn_destroy_{idx}")
            fresh_fn.__annotations__ = {"n": int, "return": int}
            self.assertEqual(fresh_fn(10), 55)
            self.assertEqual(fresh_fn(10), 55)
            del cl, fresh_fn, fresh_code

        gc.collect()
        st = v16.stats()
        self.assertLessEqual(st["tracked_functions"], base_tracked + 4)
        if not st["free_threaded"]:
            self.assertEqual(st["retired_units_pending"], 0)
        self.assertEqual(sys.getrefcount(sentinel), rc_before)

    def test_verify_non_mutation_and_stats_reset(self):
        def mutate_and_sum(xs: list[float]) -> float:
            s = 0.0
            for i in range(len(xs)):
                xs[i] = xs[i] + 1.0
                s += xs[i]
            return s

        # 1. Global JIT OFF: verify(thorough=False/True) MUST NOT enable global JIT,
        #    MUST NOT promote into global slot or leak bindings, and MUST NOT false-fail
        #    refcount checks on custom class instances!
        class CustomBox:
            def __init__(self, x: float):
                self.x = x

        def read_custom_box(b: CustomBox, n: int) -> float:
            s = 0.0
            for _ in range(n):
                s += b.x
            return s

        v16.disable()
        gc.collect()
        st_off_before = v16.stats()
        def scalar_verify_sum(n: int) -> int:
            s = 0
            for i in range(n):
                s += i * 3 + 1
            return s

        rep_fast = v16.verify(scalar_verify_sum, [16], runs=4, thorough=False)
        self.assertTrue(rep_fast["ok"] and rep_fast["compiled"] and not rep_fast["thorough"])
        self.assertFalse(v16.is_enabled())
        self.assertFalse(v16.inspect(scalar_verify_sum)["active"])
        self.assertFalse(v16.inspect(scalar_verify_sum)["compiled"])

        rep_thorough = v16.verify(scalar_verify_sum, [16], runs=4, thorough=True)
        self.assertTrue(rep_thorough["ok"] and rep_thorough["compiled"] and rep_thorough["thorough"])
        self.assertNotIn("dry_run_no_hints", rep_thorough)
        self.assertFalse(v16.is_enabled())

        custom_obj = CustomBox(2.5)
        rep_custom = v16.verify(read_custom_box, (custom_obj, 5), runs=4, thorough=True)
        self.assertTrue(rep_custom["ok"] and rep_custom["thorough"])
        self.assertFalse(v16.inspect(read_custom_box)["compiled"])
        self.assertFalse(v16.inspect(read_custom_box)["active"])

        gc.collect()
        st_off_after = v16.stats()
        self.assertLessEqual(st_off_after["tracked_functions"], st_off_before["tracked_functions"])
        self.assertEqual(st_off_after["warmup_threshold"], st_off_before["warmup_threshold"])
        self.assertEqual(st_off_after["type_hints"], st_off_before["type_hints"])
        self.assertEqual(st_off_after["parallel_loops"], st_off_before["parallel_loops"])

        # 2. Global JIT ON with custom options: verify() MUST preserve every global setting!
        v16.enable(warmup=11, type_hints=False, parallel_loops=True)
        rep_on = v16.verify(scalar_verify_sum, [10], runs=4, thorough=True)
        self.assertTrue(rep_on["ok"] and rep_on["compiled"])
        st_on = v16.stats()
        self.assertTrue(st_on["enabled"])
        self.assertEqual(st_on["warmup_threshold"], 11)
        self.assertFalse(st_on["type_hints"])
        self.assertTrue(st_on["parallel_loops"])

        # 3. `stats(reset=True)` returns pre-reset snapshot & zeroes sharded counters cleanly.
        v16.enable(warmup=1, type_hints=True, parallel_loops=False)
        v16.stats(reset=True)
        self.assertEqual(v16.stats()["native_calls"], 0)
        self.assertEqual(v16.stats()["bailouts"], 0)
        self.assertEqual(v16.stats()["watcher_invalidations"], 0)

        v16.enable(warmup=1)
        def count_target(n: int) -> int:
            s = 0
            for i in range(n):
                s += i
            return s

        for _ in range(5):
            self.assertEqual(count_target(10), 45)
        pre_reset = v16.stats(reset=True)
        self.assertGreaterEqual(pre_reset["native_calls"], 5)
        self.assertIn("free_threaded", pre_reset)
        self.assertIn("gil_enabled", pre_reset)
        self.assertIn("watcher_invalidations", pre_reset)
        post_reset = v16.stats()
        self.assertEqual(post_reset["native_calls"], 0)
        self.assertEqual(post_reset["bailouts"], 0)
        self.assertEqual(post_reset["watcher_invalidations"], 0)

    def test_verify_exact_and_heap_rc(self):
        """verify() checks NaN/-0.0/type/exception parity and heap-scalar refcounts."""
        def make_toggle_fn(seq):
            idx = 0

            def f(x):
                nonlocal idx
                val = seq[min(idx, len(seq) - 1)]
                idx += 1
                if isinstance(val, BaseException):
                    raise val
                return val

            return f

        def nan_fn(x: float) -> float:
            return float("nan") if x != x else x

        rep_nan = v16.verify(nan_fn, (float("nan"),), runs=3, thorough=True)
        self.assertTrue(rep_nan["ok"], f"nan_fn verify failed: {rep_nan!r}")

        with self.assertRaisesRegex(AssertionError, "-0.0|0.0|float:"):
            v16.verify(make_toggle_fn([0.0, -0.0]), (1.0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "bool|int"):
            v16.verify(make_toggle_fn([1, True]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "int|float"):
            v16.verify(make_toggle_fn([1, 1.0]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "EXC\\(builtins.ValueError"):
            v16.verify(make_toggle_fn([ValueError("a"), ValueError("b")]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "got=EXC\\("):
            v16.verify(make_toggle_fn([1, ValueError("boom")]), (0,), runs=3)
        rep_exc = v16.verify(make_toggle_fn([ValueError("ok"), ValueError("ok")]), (0,), runs=3)
        self.assertTrue(rep_exc["ok"], f"matching exception verify failed: {rep_exc!r}")
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([{"a": 1, "b": 2}, {"b": 2, "a": 1}]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([frozenset({1}), frozenset({True})]), (0,), runs=3)

        # Subclass diagnostics preserve exact class names and float hex bits.
        class _FSub(float):
            pass

        class _TSub(tuple):
            pass

        with self.assertRaisesRegex(AssertionError, r"0\.0<float:0000000000000000>.*0\.0<_FSub:0000000000000000>"):
            v16.verify(make_toggle_fn([0.0, _FSub(0.0)]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, r"\(0\.0<float:0000000000000000>,\).*_TSub\(0\.0<_FSub:0000000000000000>,\)"):
            v16.verify(make_toggle_fn([(0.0,), _TSub((_FSub(0.0),))]), (0,), runs=3)

        # Complex subclass overriding real/imag still compares raw C components.
        class _CSub(complex):
            @property
            def real(self) -> float:
                return 0.0

            @property
            def imag(self) -> float:
                return 0.0

        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([_CSub(1.0, 2.0), _CSub(3.0, 2.0)]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([_CSub(0.0, 0.0), _CSub(-0.0, 0.0)]), (0,), runs=3)
        rep_cnan = v16.verify(make_toggle_fn([_CSub(float("nan"), 1.0), _CSub(float("nan"), 1.0)]), (0,), runs=3)
        self.assertTrue(rep_cnan["ok"], f"matching NaN _CSub verify failed: {rep_cnan!r}")

        # Self-referential lists/dicts (shared and distinct) terminate cleanly while catching scalar diffs.
        cyc_list: list[object] = [1]
        cyc_list.append(cyc_list)
        cyc_list_b: list[object] = [2]
        cyc_list_b.append(cyc_list_b)
        cyc_dict: dict[str, object] = {"k": 1}
        cyc_dict["self"] = cyc_dict
        cyc_dict_b: dict[str, object] = {"k": 2}
        cyc_dict_b["self"] = cyc_dict_b
        rep_cl = v16.verify(lambda: cyc_list, (), runs=3)
        self.assertTrue(rep_cl["ok"], f"cyclic list verify failed: {rep_cl!r}")
        rep_cd = v16.verify(lambda: cyc_dict, (), runs=3)
        self.assertTrue(rep_cd["ok"], f"cyclic dict verify failed: {rep_cd!r}")
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([cyc_list, cyc_list_b]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([cyc_dict, cyc_dict_b]), (0,), runs=3)

        def make_cyc_list(val: int) -> list[object]:
            xs: list[object] = []
            xs.append(xs)
            xs.append(val)
            return xs

        def make_cyc_dict(val: int) -> dict[str, object]:
            d: dict[str, object] = {}
            d["self"] = d
            d["k"] = val
            return d

        # Back-reference appears before scalar on freshly allocated objects (defeats identity-only guard).
        rep_dcl = v16.verify(lambda: make_cyc_list(1), (), runs=3)
        self.assertTrue(rep_dcl["ok"], f"distinct cyclic list verify failed: {rep_dcl!r}")
        rep_dcd = v16.verify(lambda: make_cyc_dict(1), (), runs=3)
        self.assertTrue(rep_dcd["ok"], f"distinct cyclic dict verify failed: {rep_dcd!r}")
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([make_cyc_list(1), make_cyc_list(2)]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([make_cyc_dict(1), make_cyc_dict(2)]), (0,), runs=3)

        # Self-containing hashable set subclasses terminate cleanly and still catch scalar diffs.
        class _SelfSet(set):
            def __hash__(self) -> int:
                return 0

        ss_a = _SelfSet()
        ss_a.add(ss_a)
        ss_b = _SelfSet()
        ss_b.add(ss_b)
        ss_b.add(1)
        ss_c = _SelfSet()
        ss_c.add(ss_c)
        ss_c.add(2)
        rep_ss = v16.verify(lambda: ss_a, (), runs=3)
        self.assertTrue(rep_ss["ok"], f"self-containing set verify failed: {rep_ss!r}")
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([ss_b, ss_c]), (0,), runs=3)

        # Rejected set candidates must not poison `_seen` for subsequent tuple fields.
        ta, tb = (-1,), (-2,)
        sx, sy = {ta, tb}, {tb, ta}
        self.assertNotEqual(next(iter(sx)), next(iter(sy)), "collision setup failed to invert set order")
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            v16.verify(make_toggle_fn([(sx, next(iter(sx))), (sy, next(iter(sy)))]), (0,), runs=3)
        rep_sx = v16.verify(make_toggle_fn([(sx, ta), (sy, ta)]), (0,), runs=3)
        self.assertTrue(rep_sx["ok"], f"matching tuple after colliding set failed: {rep_sx!r}")

        # Large exact integer sets stay linear (no recursive scans or front removals).
        from unittest import mock
        import v16._oracle as oracle_mod

        big_set_a = set(range(4000))
        big_set_b = set(reversed(range(4000)))
        def list_remove_eq(s0: set[int], s1: set[int]) -> bool:
            remaining = list(s1)
            try:
                for item in s0:
                    remaining.remove(item)
            except ValueError:
                return False
            return True

        import time as _time
        for label, pair in (("same", [big_set_a, set(range(4000))]), ("rev", [big_set_a, big_set_b])):
            with mock.patch.object(oracle_mod, "values_equal", wraps=oracle_mod.values_equal) as spy_eq:
                rep_set = v16.verify(make_toggle_fn(pair), (0,), runs=3)
            self.assertTrue(rep_set["ok"], f"big int set ({label}) verify failed: {rep_set!r}")
            self.assertLessEqual(spy_eq.call_count, 3, f"non-linear set comparison ({label}): calls={spy_eq.call_count}")
        s_big_a, s_big_b = set(range(20000)), set(range(20000))
        t_fast_samples = []
        for _ in range(3):
            t0 = _time.perf_counter()
            fast_ok = oracle_mod.values_equal(s_big_a, s_big_b)
            self.assertTrue(fast_ok, f"values_equal rejected equal int sets (len={len(s_big_a)}): {fast_ok!r}")
            t_fast_samples.append(_time.perf_counter() - t0)
        t_fast = sorted(t_fast_samples)[1]
        t0 = _time.perf_counter()
        quad_ok = list_remove_eq(s_big_a, s_big_b)
        self.assertTrue(quad_ok, f"list_remove_eq rejected equal int sets (len={len(s_big_a)}): {quad_ok!r}")
        t_quad = _time.perf_counter() - t0
        self.assertLess(
            t_fast * 5.0,
            t_quad,
            f"non-linear exact-int set (n=20000): fast={t_fast:.5f}s quad={t_quad:.5f}s",
        )

        def count_oracle_lines(n: int) -> int:
            s0, s1 = set(range(n)), set(reversed(range(n)))
            hits = 0
            code_obj = oracle_mod.values_equal.__code__

            def tracer(frame: object, event: str, _arg: object) -> object:
                nonlocal hits
                if event == "line" and getattr(frame, "f_code", None) is code_obj:
                    hits += 1
                return tracer

            prev = sys.gettrace()
            sys.settrace(tracer)
            try:
                ok = oracle_mod.values_equal(s0, s1)
            finally:
                sys.settrace(prev)
            self.assertTrue(ok, f"reversed int set n={n} failed equality")
            return hits

        lines_40 = count_oracle_lines(40)
        lines_400 = count_oracle_lines(400)
        self.assertLess(lines_400, lines_40 * 20, f"quadratic set scan detected: 40->{lines_40}, 400->{lines_400}")

        # `import v16` must not eagerly import `v16._oracle`.
        lazy_chk = subprocess.run(
            [sys.executable, "-c", "import sys, v16; assert 'v16._oracle' not in sys.modules, list(sys.modules)"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(lazy_chk.returncode, 0, f"v16 imported _oracle eagerly: {lazy_chk.stderr}")

        def tb_line_flip(x):
            tb_line_flip.calls += 1
            if tb_line_flip.calls == 1:
                raise ValueError("same")
            raise ValueError("same")

        tb_line_flip.calls = 0
        with self.assertRaisesRegex(AssertionError, "\\(line\\):"):
            v16.verify(tb_line_flip, (0,), runs=3)

        def mut_flip(xs: list[float]) -> int:
            call_no = mut_flip.calls
            mut_flip.calls += 1
            xs[0] = 0.0 if call_no == 0 else -0.0
            return 1

        mut_flip.calls = 0
        with self.assertRaisesRegex(AssertionError, "Mutated arg\\[0\\]"):
            v16.verify(mut_flip, ([1.0],), runs=3, thorough=True)

        # Heap-allocated (non-immortal) int/float/str/bytes pass when clean and fail on a planted leak.
        # Construct at runtime because CPython 3.15t immortalizes constant-folded co_consts.
        def make_heap_scalars(tag: str) -> tuple[object, ...]:
            return (
                int("1" + "0" * 5),
                float("1.234567"),
                "".join(["dyn_", tag * 24]),
                b"".join([b"dyn_", tag.encode() * 24]),
            )

        leaked: list[object] = []

        def id_scalar(x):
            return x

        for sample in make_heap_scalars("x"):
            self.assertLess(sys.getrefcount(sample), 1 << 30, repr(sample))
            rep_s = v16.verify(id_scalar, (sample,), runs=3)
            self.assertTrue(rep_s["ok"], f"heap scalar {type(sample).__name__}({sample!r}) failed: {rep_s!r}")

        def leak_scalar(x):
            leaked.append(x)
            return 0

        for sample in make_heap_scalars("y"):
            self.assertLess(sys.getrefcount(sample), 1 << 30, repr(sample))
            leaked.clear()
            with self.assertRaisesRegex(AssertionError, "Refcount leak/underflow on arg\\[0\\]"):
                v16.verify(leak_scalar, (sample,), runs=3)
        leaked.clear()

        # capture_obs must break traceback cycles immediately without waiting for cyclic GC.
        from v16._oracle import capture_obs

        def raise_on_sub(x):
            return x[0]

        probe_arg = float("1.234567")
        self.assertLess(sys.getrefcount(probe_arg), 1 << 30)
        rc_arg0, rc_fn0 = sys.getrefcount(probe_arg), sys.getrefcount(raise_on_sub)
        for _ in range(10):
            obs = capture_obs(raise_on_sub, (probe_arg,))
            self.assertEqual(obs[0], "exc")
            del obs
        self.assertEqual(sys.getrefcount(probe_arg), rc_arg0)
        self.assertEqual(sys.getrefcount(raise_on_sub), rc_fn0)

    def test_bisect_nvme_tmpdir(self):
        """bisect_command avoids /tmp, /private/tmp, symlinks to them, and read-only TMPDIR."""
        from unittest import mock

        sys_roots = ("/tmp", "/private/tmp")

        def is_sys_tmp(path: str) -> bool:
            real = os.path.realpath(path)
            return any(real == r or real.startswith(r + os.sep) for r in sys_roots)

        seen_dirs: list[tuple[object, str]] = []
        orig_tmp = v16.debug.tempfile.TemporaryDirectory

        def spy_tmp(*args, **kwargs):
            raw_dir = kwargs["dir"] if "dir" in kwargs else (args[2] if len(args) > 2 else None)
            td = orig_tmp(*args, **kwargs)
            seen_dirs.append((raw_dir, td.name))
            return td

        # 1. TMPDIR=/tmp falls through to a writable non-system directory.
        with (
            mock.patch.dict(os.environ, {"TMPDIR": "/tmp"}, clear=False),
            mock.patch.object(v16.debug.tempfile, "TemporaryDirectory", side_effect=spy_tmp),
        ):
            res = v16.debug.bisect_command([sys.executable, "-c", "print('ok')"], warmup=2, timeout_sec=15.0)
        self.assertEqual(res["status"], "clean", res)
        self.assertEqual(len(seen_dirs), 1, seen_dirs)
        raw0, actual0 = seen_dirs[0]
        self.assertTrue(
            isinstance(raw0, str) and raw0 and not is_sys_tmp(raw0) and not is_sys_tmp(actual0),
            seen_dirs,
        )

        # 2. Symlink into /tmp and existing read-only TMPDIR both fall through cleanly.
        with v16.debug._scratch_tmpdir(prefix="v16_ro_test_") as base:
            ro_dir = os.path.join(base, "ro")
            link_tmp = os.path.join(base, "link_tmp")
            cache_dir = os.path.join(base, "cache")
            os.makedirs(ro_dir, mode=0o555)
            os.makedirs(cache_dir)
            os.symlink("/tmp", link_tmp)

            def fail_ro(*args, **kwargs):
                if kwargs.get("dir") == os.path.realpath(ro_dir):
                    raise PermissionError("read-only TMPDIR")
                return orig_tmp(*args, **kwargs)

            seen_links: list[str] = []
            def spy_links(*args, **kwargs):
                seen_links.append(str(kwargs.get("dir", "")))
                return fail_ro(*args, **kwargs)

            try:
                with (
                    mock.patch.dict(os.environ, {"TMPDIR": link_tmp, "XDG_CACHE_HOME": cache_dir}, clear=False),
                    mock.patch.object(v16.debug.tempfile, "TemporaryDirectory", side_effect=spy_links),
                ):
                    with v16.debug._scratch_tmpdir() as got_dir:
                        self.assertFalse(is_sys_tmp(got_dir), got_dir)
                self.assertTrue(seen_links and not any(is_sys_tmp(d) for d in seen_links), seen_links)

                seen_ro: list[str] = []
                def spy_ro(*args, **kwargs):
                    seen_ro.append(str(kwargs.get("dir", "")))
                    return fail_ro(*args, **kwargs)

                with (
                    mock.patch.dict(os.environ, {"TMPDIR": ro_dir, "XDG_CACHE_HOME": cache_dir}, clear=False),
                    mock.patch.object(v16.debug.tempfile, "TemporaryDirectory", side_effect=spy_ro),
                ):
                    with v16.debug._scratch_tmpdir() as got_dir:
                        self.assertFalse(is_sys_tmp(got_dir), got_dir)
                self.assertGreaterEqual(len(seen_ro), 2, seen_ro)
                self.assertFalse(is_sys_tmp(seen_ro[-1]), seen_ro)
            finally:
                os.chmod(ro_dir, 0o755)

            # 3. Exhausting all candidates raises an actionable RuntimeError mentioning TMPDIR.
            with (
                mock.patch.dict(os.environ, {"TMPDIR": "/tmp", "XDG_CACHE_HOME": "/tmp"}, clear=False),
                mock.patch.object(v16.debug.tempfile, "TemporaryDirectory", side_effect=PermissionError("no")),
            ):
                with self.assertRaisesRegex(RuntimeError, "TMPDIR"):
                    with v16.debug._scratch_tmpdir():
                        pass

    def test_code_budget_type_code_watchers(self):
        # 1. `v16.debug.set_max_code_bytes(0)` blocks installing new native code cleanly
        v16.enable(warmup=1)
        v16.debug.set_max_code_bytes(0)

        v16.enable(warmup=1)
        def blocked_by_budget(n: int) -> int:
            s = 0
            for i in range(n):
                s += i
            return s

        for _ in range(4):
            self.assertEqual(blocked_by_budget(10), 45)
        self.assertFalse(v16.inspect(blocked_by_budget)["compiled"])
        v16.debug.set_max_code_bytes(None)

        # 2. Type watcher invalidates method-specialized unit when class attribute changes
        class Box:
            scale = 2

            def __init__(self, v: int):
                self.v = v

            def compute(self) -> int:
                return self.v * self.scale

        def run_box(b: Box) -> int:
            s = 0
            for _ in range(4):
                s += b.compute()
            return s

        bx = Box(5)
        for _ in range(6):
            self.assertEqual(run_box(bx), 40)
        self.assertFalse(v16.inspect(run_box)["compiled"])
        Box.scale = 10
        self.assertEqual(run_box(bx), 200)

        # 3. `PyFunction_EVENT_MODIFY_CODE` invalidates old unit and re-binds cleanly
        def f_a(n: int) -> int:
            s = 0
            for i in range(n):
                s += i
            return s

        def f_b(n: int) -> int:
            s = 0
            for i in range(n):
                s += i * 3
            return s

        for _ in range(4):
            self.assertEqual(f_a(10), 45)
        self.assertTrue(v16.inspect(f_a)["compiled"])
        f_a.__code__ = f_b.__code__
        self.assertEqual(f_a(10), 135)
        self.assertEqual(f_a(10), 135)

    def test_wave2b0_safety_regressions(self):
        # 1. Bug #8: STORE_ATTR Float64 after obj.__dict__ materialization
        class InlineFloatBox:
            def __init__(self, x: float, y: float):
                self.x = x
                self.y = y

        v16.enable(warmup=1)
        def write_float_attr(o: InlineFloatBox, v: float) -> float:
            o.x = v + 0.5
            return o.x

        box = InlineFloatBox(1.0, 2.0)
        for k in range(6):
            self.assertAlmostEqual(write_float_attr(box, float(k)), k + 0.5, places=12)
        self.assertFalse(v16.inspect(write_float_attr)["compiled"])

        d = box.__dict__
        del box.x
        self.assertNotIn("x", d)
        self.assertAlmostEqual(write_float_attr(box, 42.0), 42.5, places=12)
        self.assertIn("x", d)
        self.assertEqual(d["x"], 42.5)
        self.assertEqual(box.x, 42.5)
        self.assertEqual(len(d), 2)

        prev = d["x"]
        self.assertAlmostEqual(write_float_attr(box, 99.0), 99.5, places=12)
        self.assertEqual(prev, 42.5)
        self.assertEqual(d["x"], 99.5)
        self.assertEqual(box.x, 99.5)

        # 2. Bug #1: tp_version_tag == 0 fresh class + repeated class mutation invalidation
        class FreshMutClass:
            __slots__ = ("v",)
            scale = 3

            def __init__(self, v: int):
                self.v = v

            def calc(self) -> int:
                return self.v * self.scale

        v16.enable(warmup=1)
        def eval_fresh(obj: FreshMutClass) -> int:
            s = 0
            for _ in range(3):
                s += obj.calc()
            return s

        inst = FreshMutClass(4)
        self.assertEqual(eval_fresh(inst), 36)
        self.assertFalse(v16.inspect(eval_fresh)["compiled"])

        # Mutation #1 resets `tp_version_tag` to 0; recompilation must reassign a tag
        FreshMutClass.calc = lambda self: self.v * 10
        self.assertEqual(eval_fresh(inst), 120)
        self.assertEqual(eval_fresh(inst), 120)
        self.assertFalse(v16.inspect(eval_fresh)["compiled"])

        # Mutation #2 must still trigger type-watcher invalidation
        FreshMutClass.calc = lambda self: self.v * 25
        self.assertEqual(eval_fresh(inst), 300)

        # Fresh class compiled cold-start BEFORE any instantiation (`tp_version_tag == 0`):
        # SROA must assign a version tag and watch the class so mutating `__init__` invalidates!
        sroa_ns: dict[str, object] = {"__builtins__": __builtins__, "v16": v16}
        exec(
            "class FreshSroaPoint:\n"
            "    __slots__ = ('x', 'y')\n"
            "    def __init__(self, a: float, b: float):\n"
            "        self.x = a + 1.0\n"
            "        self.y = b + 2.0\n"
            "v16.enable(warmup=1)\n"
            "def use_fresh_sroa(a: float, b: float) -> float:\n"
            "    total = 0.0\n"
            "    for _ in range(2):\n"
            "        p = FreshSroaPoint(a, b)\n"
            "        total += p.x + p.y\n"
            "    return total\n",
            sroa_ns,
        )
        FreshSroaPoint = sroa_ns["FreshSroaPoint"]
        use_fresh_sroa = sroa_ns["use_fresh_sroa"]
        self.assertAlmostEqual(use_fresh_sroa(1.0, 2.0), 12.0, places=12)
        sroa_info = v16.inspect(use_fresh_sroa)
        self.assertFalse(sroa_info["compiled"])

        def _mut_init(self, a: float, b: float):
            self.x = a * 10.0
            self.y = b * 10.0

        FreshSroaPoint.__init__ = _mut_init
        self.assertAlmostEqual(use_fresh_sroa(1.0, 2.0), 60.0, places=12)

        # 2b. Bug #3: fail-closed when globals dict cannot be watched (dict subclass)
        class CustomGlobals(dict):
            pass

        cg = CustomGlobals({"__builtins__": __builtins__, "FACTOR": 5})
        exec("def custom_g_fn(x: int) -> int:\n    return x * FACTOR\n", cg)
        v16.enable(warmup=1)
        custom_g_fn = cg["custom_g_fn"]
        for _ in range(5):
            self.assertEqual(custom_g_fn(7), 35)
        self.assertFalse(v16.inspect(custom_g_fn)["compiled"])
        cg["FACTOR"] = 11
        self.assertEqual(custom_g_fn(7), 77)

        # 3. Bug #10a: >64 rare bailouts with high call count must NOT permanently blacklist
        v16.enable(warmup=1)
        def rare_ovf_add(a: int, b: int) -> int:
            return a + b

        for _ in range(1000):
            self.assertEqual(rare_ovf_add(3, 4), 7)
        half_max = 1 << 62
        for _ in range(70):
            self.assertEqual(rare_ovf_add(half_max, half_max), 1 << 63)
            for _ in range(10):
                self.assertEqual(rare_ovf_add(1, 2), 3)
        info_rare = v16.inspect(rare_ovf_add)
        self.assertGreaterEqual(info_rare["native_calls"], 1000)

        v16.enable(warmup=1)
        def frequent_ovf_add(a: int, b: int) -> int:
            return a + b

        for _ in range(4):
            self.assertEqual(frequent_ovf_add(3, 4), 7)
        self.assertTrue(v16.inspect(frequent_ovf_add)["active"])
        for _ in range(20):
            self.assertEqual(frequent_ovf_add(half_max, half_max), 1 << 63)
        self.assertFalse(v16.inspect(frequent_ovf_add)["active"])

        # 4. Bug #10b: unannotated function must NOT trip `distrust_hints`
        v16.enable(warmup=1)
        def unannotated_add(a, b):
            return a + b

        for _ in range(100):
            self.assertEqual(unannotated_add(3, 4), 7)
        info_u0 = v16.inspect(unannotated_add)
        self.assertTrue(info_u0["compiled"] and info_u0["active"])

        for _ in range(6):
            self.assertEqual(unannotated_add("a", "b"), "ab")
        self.assertEqual(unannotated_add(10, 20), 30)
        info_u1 = v16.inspect(unannotated_add)
        self.assertTrue(info_u1["compiled"] and info_u1["active"])
        self.assertEqual(info_u1["native_calls"], info_u0["native_calls"] + 1)

        # 5. Bug #7: vectorcall method call stack-safety (`PY_VECTORCALL_ARGUMENTS_OFFSET` + `args[-1]`)
        class MethodTargetObj:
            def __init__(self, base: int):
                self.base = base

            def combine(self, a, b, c, d, e, f, g, h):
                return self.base + a + b + c + d + e + f + g + h

        class CallableAttrObj:
            def __init__(self, scale: int):
                self.scale = scale
                self.combine = lambda a, b, c, d, e, f, g, h: scale * (a + b + c + d + e + f + g + h)

        v16.enable(warmup=1)
        def call_poly_method(objs, x: int) -> int:
            acc = 0
            for o in objs:
                acc += o.combine(x, x + 1, x + 2, x + 3, x + 4, x + 5, x + 6, x + 7)
            return acc

        v16.enable(warmup=1)
        def call_kw_method(objs, x: int) -> int:
            acc = 0
            for o in objs:
                acc += o.combine(x, x + 1, x + 2, x + 3, x + 4, x + 5, g=x + 6, h=x + 7)
            return acc

        mixed_objs = [MethodTargetObj(10), CallableAttrObj(2), MethodTargetObj(20), CallableAttrObj(3)]
        expected = sum(o.combine(5, 6, 7, 8, 9, 10, 11, 12) for o in mixed_objs)
        for _ in range(6):
            self.assertEqual(call_poly_method(mixed_objs, 5), expected)
            self.assertEqual(call_kw_method(mixed_objs, 5), expected)
        vrep = v16.verify(call_poly_method, [mixed_objs, 5])
        self.assertTrue(vrep["ok"])
        vrep_kw = v16.verify(call_kw_method, [mixed_objs, 5])
        self.assertTrue(vrep_kw["ok"])

    def test_post_effect_f64_bytearray(self):
        class CounterBox:
            def __init__(self):
                self.hits = 0

        class SymbolicVal:
            def __init__(self, tag: str):
                self.tag = tag

            def __radd__(self, other):
                return SymbolicVal(f"{other:.1f}+{self.tag}")

            def __add__(self, other):
                return SymbolicVal(f"{self.tag}+{other:.1f}")

            def __rmul__(self, other):
                return SymbolicVal(f"{other:.1f}*({self.tag})")

            def __neg__(self):
                return SymbolicVal(f"-({self.tag})")

            def __truediv__(self, other):
                return SymbolicVal(f"({self.tag})/{other:.1f}")

            def __lt__(self, other):
                return True

            def __gt__(self, other):
                return True

            def __eq__(self, other):
                return isinstance(other, SymbolicVal) and self.tag == other.tag

        v16.enable(warmup=1)
        def stencil_step(a, b, denoms, box):
            n = len(a)
            peaks = 0
            for i in range(1, n - 1):
                box.hits += 1
                ai, aim1, aip1, bi = a[i], a[i - 1], a[i + 1], b[i]
                for j in range(1, n - 1):
                    v = 0.2 * (ai[j] + ai[j - 1] + ai[j + 1] + aip1[j] + aim1[j])
                    if -v < -0.5 and v > 0.5:
                        peaks += 1
                    bi[j] = v / denoms[j]
            return peaks

        def make_grid(n: int, bias: float):
            return [[(r * 1.25 + c * 0.5 + bias) for c in range(n)] for r in range(n)]

        for step in range(4):
            ga, gb = make_grid(6, step * 0.25), make_grid(6, 0.1)
            ra, rb = make_grid(6, step * 0.25), make_grid(6, 0.1)
            den = [1.0, 2.0, 0.5, 4.0, 1.25, 1.0]
            cb_j, cb_p = CounterBox(), CounterBox()
            got = stencil_step(ga, gb, den, cb_j)
            with v16.disabled():
                exp = stencil_step(ra, rb, den, cb_p)
            self.assertEqual(got, exp)
            self.assertEqual(gb, rb)
            self.assertEqual(cb_j.hits, cb_p.hits)

        info = v16.inspect(stencil_step)
        self.assertFalse(info["compiled"])
        self.assertEqual(info["bailout_calls"], 0)

        # Mid-grid custom __radd__/__add__/__rmul__/__neg__ object without side-effect replay
        sym = SymbolicVal("S")
        ga_s, gb_s = make_grid(4, 1.0), make_grid(4, 0.0)
        ra_s, rb_s = make_grid(4, 1.0), make_grid(4, 0.0)
        ga_s[1][2] = sym
        ra_s[1][2] = sym
        cb_sj, cb_sp = CounterBox(), CounterBox()
        got_s = stencil_step(ga_s, gb_s, [1.0, 1.0, 1.0, 1.0], cb_sj)
        with v16.disabled():
            exp_s = stencil_step(ra_s, rb_s, [1.0, 1.0, 1.0, 1.0], cb_sp)
        self.assertEqual(got_s, exp_s)
        self.assertEqual(gb_s, rb_s)
        self.assertEqual(cb_sj.hits, 2)

        # Exact ZeroDivisionError after side effects without re-running loop prefix
        ga_z, gb_z = make_grid(4, 1.0), make_grid(4, 0.0)
        cb_z = CounterBox()
        with self.assertRaises(ZeroDivisionError):
            stencil_step(ga_z, gb_z, [1.0, 2.0, 0.0, 1.0], cb_z)
        self.assertEqual(cb_z.hits, 1)

        # Post-side-effect bytes/bytearray reads, writes, ValueError, and IndexError
        v16.enable(warmup=1)
        def rw_bytearray(src: bytes, dst: bytearray, idx: int, val: int, box) -> int:
            local_ba = bytearray(b"\x10\x20\x30")
            box.hits += 1
            local_ba[-1] = src[0] ^ 0x0F
            dst[idx] = val
            return src[-1] + dst[idx] + local_ba[2]

        src_b = b"\x05\x09\x7f"
        dst_b = bytearray(b"\x01\x02\x03\x04")
        cb_b = CounterBox()
        for k in range(4):
            val_k = (k * 50) & 0xFF
            exp_k = 0x7F + val_k + (0x05 ^ 0x0F)
            self.assertEqual(rw_bytearray(src_b, dst_b, k, val_k, cb_b), exp_k)
        self.assertEqual(bytes(dst_b), bytes([0, 50, 100, 150]))
        self.assertEqual(rw_bytearray(src_b, dst_b, -1, 255, cb_b), 0x7F + 255 + (0x05 ^ 0x0F))
        self.assertEqual(dst_b[3], 255)
        self.assertFalse(v16.inspect(rw_bytearray)["compiled"])

        for bad_val in (-1, 256):
            before_hits = cb_b.hits
            with self.assertRaises(ValueError):
                rw_bytearray(src_b, dst_b, 0, bad_val, cb_b)
            self.assertEqual(cb_b.hits, before_hits + 1)

        for bad_idx in (4, -5):
            before_hits = cb_b.hits
            with self.assertRaises(IndexError):
                rw_bytearray(src_b, dst_b, bad_idx, 42, cb_b)
            self.assertEqual(cb_b.hits, before_hits + 1)

    def test_store_fast_range_continue(self):
        v16.enable(warmup=1)

        def pair(a: int, b: int):
            x, y = a, b
            return (x, y)

        def swap(a: int, b: int):
            a, b = b, a
            return (a, b)

        def fib_swap(n: int) -> int:
            a, b = 0, 1
            for _ in range(n):
                a, b = b, a + b
            return a

        for _ in range(4):
            self.assertEqual(pair(10, 20), (10, 20))
            self.assertEqual(swap(10, 20), (20, 10))
            self.assertEqual(fib_swap(10), 55)
        for fn in (pair, swap, fib_swap):
            info = v16.inspect(fn)
            self.assertTrue(info["compiled"], f"{fn.__name__} must compile")
            self.assertGreater(info["native_ok_returns"], 0)
            self.assertGreater(len(info["prim_ir"]), 0)

        def single_continue(n: int) -> int:
            acc = 0
            for i in range(n):
                if i % 2 == 0:
                    continue
                acc += i
            return acc

        def multi_continue(n: int) -> int:
            acc = 0
            for i in range(n):
                if i % 3 == 0:
                    continue
                if i % 5 == 0:
                    continue
                acc += i
            return acc

        def break_and_continue(n: int) -> int:
            acc = 0
            for i in range(n):
                if i == 17:
                    break
                if i % 2 == 0:
                    continue
                acc += i
            return acc

        def nested_range_continue(n: int) -> int:
            acc = 0
            for i in range(n):
                if i % 3 == 0:
                    continue
                for j in range(n):
                    if j % 2 == 0:
                        continue
                    acc += i * 10 + j
            return acc

        def range_with_inner_while(n: int) -> int:
            acc = 0
            for i in range(n):
                if i == 2:
                    continue
                k = 0
                while k < i:
                    acc += k
                    k += 1
            return acc

        cases = [
            (single_continue, (25,)),
            (multi_continue, (40,)),
            (break_and_continue, (40,)),
            (nested_range_continue, (10,)),
            (range_with_inner_while, (12,)),
        ]
        for fn, args in cases:
            with v16.disabled():
                expected = fn(*args)
            for _ in range(4):
                self.assertEqual(fn(*args), expected)
            info = v16.inspect(fn)
            self.assertTrue(info["compiled"], f"{fn.__name__} must compile")
            self.assertGreater(info["native_ok_returns"], 0)
            self.assertIn("safepoint_poll", info["prim_ir"])

        # Rebinding range invalidates a compiled range+continue loop.
        ns = {}
        exec(
            "def watched_cont(n):\n"
            "    acc = 0\n"
            "    for i in range(n):\n"
            "        if i % 2 == 0:\n"
            "            continue\n"
            "        acc += i\n"
            "    return acc\n",
            ns,
        )
        wc = ns["watched_cont"]
        for _ in range(4):
            self.assertEqual(wc(10), 25)
        self.assertTrue(v16.inspect(wc)["compiled"])
        inv0 = v16.stats()["watcher_invalidations"]
        ns["range"] = lambda n: ()
        self.assertEqual(wc(10), 0)
        self.assertGreater(v16.stats()["watcher_invalidations"], inv0)

    def test_counters_ir_schema_safepoint(self):
        import time

        v16.stats(reset=True)
        v16.enable(warmup=1)

        schema = v16._v16._prim_schema()
        self.assertEqual(schema, v16.debug.prim_schema())
        self.assertEqual(len(schema["ops"]), 32)
        self.assertEqual(len(schema["val_reps"]), 16)

        def add_i64(a: int, b: int) -> int:
            return a + b

        def uncompiled_fn(xs: list[int]) -> int:
            return len(xs)

        for _ in range(5):
            self.assertEqual(add_i64(10, 20), 30)
            self.assertEqual(uncompiled_fn([1, 2]), 2)
        info_ok = v16.inspect(add_i64)
        self.assertTrue(info_ok["compiled"])
        self.assertGreaterEqual(info_ok["native_ok_returns"], 4)
        self.assertEqual(info_ok["deopt_exits"], 0)
        self.assertEqual(info_ok["stock_fallbacks"], 0)
        self.assertIn("binary", info_ok["prim_ir"])

        info_un = v16.inspect(uncompiled_fn)
        self.assertFalse(info_un["compiled"])
        self.assertEqual(info_un["native_ok_returns"], 0)
        self.assertGreater(info_un["stock_fallbacks"], 0)
        self.assertEqual(info_un["prim_ir"], [])

        # Keyword call falls back to stock CPython and increments stock_fallbacks.
        self.assertEqual(add_i64(a=3, b=4), 7)
        self.assertGreaterEqual(v16.inspect(add_i64)["stock_fallbacks"], 1)

        # Overflow triggers boxed deopt continuation and increments deopt_exits + cutpoint telemetry.
        st0 = v16.stats()
        self.assertEqual(add_i64((1 << 63) - 1, 1), 1 << 63)
        info_ovf = v16.inspect(add_i64)
        st1 = v16.stats()
        self.assertEqual(info_ovf["deopt_exits"], 1)
        self.assertGreaterEqual(info_ovf["compile_metrics"]["cutpoint_hits"], 1)
        self.assertGreaterEqual(info_ovf["compile_metrics"]["resume_steps"], 1)
        self.assertGreaterEqual(st1["cutpoint_hits"] - st0["cutpoint_hits"], 1)
        self.assertGreaterEqual(st1["resume_steps"] - st0["resume_steps"], 1)

        # Live sys.monitoring.events.LINE interruption on a `for range` loop.
        def range_spin(n: int) -> int:
            acc = 1
            for i in range(n):
                acc = (acc + i) ^ 3
            return acc

        for _ in range(3):
            range_spin(32)
        self.assertTrue(v16.inspect(range_spin)["compiled"])
        self.assertIn("safepoint_poll", v16.inspect(range_spin)["prim_ir"])

        tool = sys.monitoring.PROFILER_ID
        hits = []
        started = threading.Event()
        err = []

        def runner():
            try:
                started.set()
                range_spin(60_000_000)
            except BaseException as exc:
                err.append(exc)

        sys.monitoring.use_tool_id(tool, "v16-range-safepoint-test")
        try:
            sys.monitoring.register_callback(
                tool,
                sys.monitoring.events.LINE,
                lambda *a: (hits.append(1) if len(hits) < 64 else sys.monitoring.DISABLE),
            )
            worker = threading.Thread(target=runner, daemon=True)
            worker.start()
            self.assertTrue(started.wait(timeout=2.0))
            time.sleep(0.005)
            sys.monitoring.set_local_events(tool, range_spin.__code__, sys.monitoring.events.LINE)
            sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
            worker.join(timeout=4.0)
            self.assertFalse(worker.is_alive(), "for-range loop hung under sys.monitoring LINE")
        finally:
            sys.monitoring.set_events(tool, 0)
            sys.monitoring.set_local_events(tool, range_spin.__code__, 0)
            sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
            sys.monitoring.free_tool_id(tool)
        self.assertEqual(err, [])
        self.assertGreater(len(hits), 0)

    def test_load_attr_method_form_math_libm_parity(self):
        v16.enable(warmup=2)

        def def_sqrt(x):
            return math.sqrt(x)

        def def_nested(x):
            return float(math.sin(math.sqrt(x)))

        ns = {"math": math}
        exec("def exec_sqrt(x):\n    return math.sqrt(x)\n", ns)
        exec("def exec_nested(x):\n    return float(math.sin(math.sqrt(x)))\n", ns)
        for fn in (def_sqrt, ns["exec_sqrt"], def_nested, ns["exec_nested"]):
            for _ in range(4):
                got = fn(2.25)
            with v16.disabled():
                exp = fn(2.25)
            self.assertEqual(got, exp)
            info = v16.inspect(fn)
            self.assertTrue(info["compiled"], fn.__name__)
            self.assertGreater(info["native_ok_returns"], 0, fn.__name__)
            for arch in ("arm64", "x86_64"):
                dr = v16.debug.dry_run(fn, (2.25,), arch=arch)
                self.assertTrue(dr["ok"], (fn.__name__, arch, dr.get("error")))
                self.assertTrue(
                    all(row.get("asm") != "nop" for row in dr["ir_asm_map"]),
                    (fn.__name__, arch),
                )

    def test_monitoring_detach_keeps_loops(self):
        v16.enable(warmup=2)

        def hot_sum(n):
            acc = 0
            for i in range(n):
                acc += (i * 3) ^ (i >> 1)
            return acc

        for _ in range(4):
            hot_sum(64)
        pre = v16.inspect(hot_sum)
        self.assertTrue(pre["compiled"])
        self.assertEqual(pre["deopt_exits"], 0)
        self.assertEqual(pre["compile_metrics"]["cutpoint_hits"], 0)

        tool = sys.monitoring.PROFILER_ID
        sys.monitoring.use_tool_id(tool, "v16-detach-test")
        try:
            sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, lambda *a: sys.monitoring.DISABLE)
            sys.monitoring.set_local_events(tool, hot_sum.__code__, sys.monitoring.events.LINE)
            hot_sum(16)
        finally:
            sys.monitoring.set_local_events(tool, hot_sum.__code__, 0)
            sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
            sys.monitoring.free_tool_id(tool)

        mid = v16.inspect(hot_sum)
        deopt_mid = mid["deopt_exits"]
        cp_mid = mid["compile_metrics"]["cutpoint_hits"]
        ok_mid = mid["native_ok_returns"]
        for _ in range(4):
            hot_sum(64)
        post = v16.inspect(hot_sum)
        self.assertTrue(post["compiled"])
        self.assertEqual(post["deopt_exits"], deopt_mid)
        self.assertEqual(post["compile_metrics"]["cutpoint_hits"], cp_mid)
        self.assertGreaterEqual(post["native_ok_returns"], ok_mid + 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
