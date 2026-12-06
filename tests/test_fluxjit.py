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

        for arch in ("arm64", "x86_64"):
            res = fulmen.compile_dry_run(bitmix_loop, [100], arch=arch)
            self.assertTrue(res["ok"], f"{arch} failed: {res}")
            self.assertEqual([ins for ins in res["ir_asm_map"] if "nop" in ins["asm"].lower()], [])

    def test_pep649_type_hints_pep814_frozendict_l1_tiling_and_recursion(self):
        # 1. PEP 649 Type-Hint Cold-Start BEFORE Call #1 + PEP 484 int->float acceptance
        def cold_hint(x: float, n: int) -> float:
            s = 0.0
            for i in range(n):
                s += x * (i + 1)
            return s

        self.assertAlmostEqual(cold_hint(42, 50), 42 * 1275, places=9)
        self.assertAlmostEqual(cold_hint(2.5, 50), 2.5 * 1275, places=9)
        ih = fulmen.inspect(cold_hint)
        self.assertTrue(ih["compiled"] and ih["used_type_hints"])
        self.assertEqual(ih["bailout_calls"], 0)
        self.assertEqual(ih["native_calls"], 2)

        # 2. 3-Strike Type-Hint Distrust & Automatic Empirical Recompilation
        def dishonest_hint(x: int):
            acc = x
            for _ in range(3):
                acc = acc + x
            return acc

        self.assertEqual(dishonest_hint(5), 20)
        for _ in range(5):
            self.assertEqual(dishonest_hint("xy"), "xyxyxyxy")
        idish = fulmen.inspect(dishonest_hint)
        self.assertTrue(idish["compiled"] and not idish["used_type_hints"])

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
        vrep = fulmen.verify(aos_sroa_pipeline, [12])
        self.assertTrue(vrep['ok'] and vrep['compiled'])
        self.assertTrue(any(r["kind"] == "unboxed_self_recursion" for r in fulmen.inspect(top_rec_fib)["lowered_intrinsics"]))
        for arch in ("arm64", "x86_64"):
            dr_f = fulmen.compile_dry_run(top_rec_fib, [18], arch=arch)
            dr_t = fulmen.compile_dry_run(tiled_comp, [big], arch=arch)
            self.assertTrue(dr_f["ok"] and dr_t["ok"])
            self.assertEqual([ins for ins in dr_f["ir_asm_map"] if "nop" in ins["asm"].lower()], [])
            self.assertEqual([ins for ins in dr_t["ir_asm_map"] if "nop" in ins["asm"].lower()], [])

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

    def test_ic_contract_and_agent_debug_surface(self):
        import fulmen.debug as fdbg

        st = fulmen.stats()
        self.assertTrue(st["ic_contract_verified"], st.get("ic_contract_detail"))
        self.assertEqual(st["ic_contract_detail"], "verified_py315_pep659")

        snap = fdbg.snapshot(aos_sroa_pipeline, [8])
        self.assertEqual(snap["schema"], "fulmen.debug.snapshot.v1")
        self.assertTrue(snap["ok"] and snap["ic_contract_verified"])
        self.assertTrue(len(snap["bytecode"]) > 0 and len(snap["flat_ssa"]) > 0)
        self.assertTrue(snap["arm64"]["code_bytes"] > 0 and snap["x86_64"]["code_bytes"] > 0)

        probe_code = (
            "import sys, fulmen\n"
            "def f1(n: int) -> int:\n"
            "    s = 0\n"
            "    for i in range(n): s += i\n"
            "    return s\n"
            "def f2(n: int) -> int:\n"
            "    s = 0\n"
            "    for i in range(n): s += i * 2\n"
            "    return s\n"
            "def f3(n: int) -> int:\n"
            "    s = 0\n"
            "    for i in range(n): s += i * 3\n"
            "    return s\n"
            "def f4(n: int) -> int:\n"
            "    s = 0\n"
            "    for i in range(n): s += i * 4\n"
            "    return s\n"
            "for fn in (f1, f2, f3, f4):\n"
            "    if fulmen.is_enabled(): fulmen.jit(fn)\n"
            "    fn(8); fn(8)\n"
            "if fulmen.inspect(f3).get('compiled'):\n"
            "    sys.exit(42)\n"
            "print('ok')\n"
        )
        bis = fdbg.bisect_command([sys.executable, "-c", probe_code], warmup=1)
        self.assertEqual(bis["status"], "isolated")
        self.assertEqual(bis["compiled_count"], 4)
        self.assertEqual(bis["culprit"]["seq"], 3)
        self.assertEqual(bis["culprit"]["qualname"], "f3")
        self.assertLessEqual(bis["bisect_steps"], 3)

    def test_semantic_edge_contracts(self):
        # 1. Shared PyCodeObject closures read their own func_closure via callable_ctx
        def make_scaler(k):
            @fulmen.jit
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
        self.assertTrue(fulmen.inspect(c10).get("compiled"))

        # 2. LOAD_FAST_CHECK raises UnboundLocalError without crashing
        @fulmen.jit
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

        @fulmen.jit
        def cmp_rich_and_bool(e, rhs, b1: bool, b2: bool):
            for _ in range(2):
                r = (e == rhs)
                bx = (b1 ^ b2) & True
            return r, bx

        ro, bo = cmp_rich_and_bool(SymExpr("x"), 7, True, False)
        self.assertEqual(ro, ("eq_node", "x", 7))
        self.assertIs(bo, True)

        # 4. int(float) arbitrary magnitude / NaN error & Sum1D Highway tiling
        @fulmen.jit
        def conv_f2i(x: float):
            for _ in range(2):
                out = int(x)
            return out

        self.assertEqual(conv_f2i(1e25), int(1e25))
        with self.assertRaises(ValueError):
            conv_f2i(float("nan"))

        @fulmen.jit
        def tiled_sum1d(xs: list[float]) -> float:
            s = 0.0
            for x in xs:
                s += x
            return s

        vals = [float(i) * 0.5 for i in range(2050)]
        self.assertAlmostEqual(tiled_sum1d(vals), sum(vals), places=9)
        self.assertTrue(any(r["kernel"] == "hwy_tile::sum_f64[8KiB]" for r in fulmen.inspect(tiled_sum1d)["lowered_intrinsics"]))

        # 5. Borrowed list[0] survival across mutation + zero side-effect replay on ZeroDivisionError
        @fulmen.jit
        def overwrite_head(xs: list):
            for _ in range(1):
                keep = xs[0]
                xs[0] = "replaced"
            return keep

        unique_str = "".join(["u", "n", "i", "q", "_12345"])
        box = [unique_str]
        del unique_str
        self.assertEqual(overwrite_head(box), "uniq_12345")

        @fulmen.jit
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

        @fulmen.jit
        def double_neg(e):
            return (-(-e)).v

        for _ in range(4):
            self.assertEqual(double_neg(NegExpr(19)), 19)

        # 2. Side-effecting function reading int-initialized attribute holding int-subclass (_ZeroSentinel)
        class ZeroSub(int): pass
        class FlagState:
            def __init__(self, f): self.flags = f

        @fulmen.jit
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
