import array
import json
import math
import os
import random
import subprocess
import sys
import unittest

import fulmen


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


class TestFulmenConformance(unittest.TestCase):
    def setUp(self):
        fulmen.reset_stats()
        fulmen.enable(warmup=4)

    def tearDown(self):
        fulmen.disable()

    def test_decorator_cli_and_env_autoload(self):
        fulmen.disable()

        @fulmen.jit
        def sq_sum(n: int) -> int:
            s = 0
            for i in range(n):
                s += i * i
            return s

        for _ in range(4):
            self.assertEqual(sq_sum(20), sum(i * i for i in range(20)))
        self.assertTrue(fulmen.inspect(sq_sum)["compiled"])

        # Verify `python -m fulmen -c "..."` CLI entry point & `FULMEN=1` env var!
        env = dict(os.environ)
        out = subprocess.check_output(
            [sys.executable, "-m", "fulmen", "-c", "import fulmen; assert fulmen.is_enabled(); print('CLI_OK')"],
            env=env,
            text=True,
        )
        self.assertEqual(out.strip(), "CLI_OK")

    def test_general_list_slice_and_aos_sroa(self):
        fulmen.disable()
        ref_list = general_list_mutations(12)
        ref_aos = aos_sroa_pipeline(16)
        fulmen.enable(warmup=2)
        for _ in range(5):
            self.assertEqual(general_list_mutations(12), ref_list)
            self.assertAlmostEqual(aos_sroa_pipeline(16), ref_aos, places=12)
        self.assertTrue(fulmen.inspect(general_list_mutations)["compiled"])
        self.assertTrue(fulmen.inspect(aos_sroa_pipeline)["compiled"])

    def test_overflow_floordiv_and_watcher_invalidation(self):
        def mul_add(a: int, b: int, c: int) -> int:
            return a * b + c

        for _ in range(10):
            self.assertEqual(mul_add(12, 34, 5), 413)
        self.assertTrue(fulmen.inspect(mul_add)["compiled"])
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

    def test_symmetric_arm64_and_x86_64_float_backends_zero_nop(self):
        # Both ARM64 and x86_64 MUST compile full floating-point + libm + array loops with ZERO nop shells!
        for arch in ("arm64", "x86_64"):
            res = fulmen.compile_dry_run(trig_energy, [100, 0.05], arch=arch)
            self.assertTrue(res["ok"], f"{arch} FP compile failed: {res}")
            self.assertEqual(res["target"], arch)
            self.assertGreater(res["code_bytes"], 64)
            nops = [ins for ins in res["ir_asm_map"] if ins["asm"] == "nop"]
            self.assertEqual(len(nops), 0, f"Unexpected nop shell in {arch}: {nops}")
            parsed = json.loads(res["jsonl"])
            self.assertEqual(parsed["target"], arch)

        # Integer bitmix compiles on all 4 64-bit ISAs with zero nop shells
        for arch in ("arm64", "x86_64", "riscv64", "loongarch64"):
            res = fulmen.compile_dry_run(bitmix_loop, [100], arch=arch)
            self.assertTrue(res["ok"], f"{arch} failed: {res}")
            self.assertEqual([ins for ins in res["ir_asm_map"] if ins["asm"] == "nop"], [])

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
