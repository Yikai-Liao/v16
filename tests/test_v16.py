import array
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

import v16
import v16.debug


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


class TestV16Conformance(unittest.TestCase):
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

    def test_decorator_cli_and_env_autoload(self):
        v16.disable()

        @v16.jit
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
        self.assertTrue(v16.inspect(general_list_mutations)["compiled"])
        self.assertTrue(v16.inspect(aos_sroa_pipeline)["compiled"])

    def test_overflow_floordiv_and_watcher_invalidation(self):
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


    def test_symmetric_arm64_and_x86_64_float_backends_zero_nop(self):
        # Both ARM64 and x86_64 MUST compile full floating-point + libm + array loops with ZERO nop shells!
        for arch in ("arm64", "x86_64"):
            res = v16.debug.dry_run(trig_energy, [100, 0.05], arch=arch)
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

    def test_pep649_type_hints_pep814_frozendict_l1_tiling_and_recursion(self):
        # 1. PEP 649 Type-Hint Cold-Start BEFORE Call #1 + PEP 484 int->float acceptance
        def cold_hint(x: float, n: int) -> float:
            s = 0.0
            for i in range(n):
                s += x * (i + 1)
            return s

        self.assertAlmostEqual(cold_hint(42, 50), 42 * 1275, places=9)
        self.assertAlmostEqual(cold_hint(2.5, 50), 2.5 * 1275, places=9)
        ih = v16.inspect(cold_hint)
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
        idish = v16.inspect(dishonest_hint)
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
        vrep = v16.verify(aos_sroa_pipeline, [12])
        self.assertTrue(vrep['ok'] and vrep['compiled'])
        self.assertTrue(any(r["kind"] == "unboxed_self_recursion" for r in v16.inspect(top_rec_fib)["lowered_intrinsics"]))
        for arch in ("arm64", "x86_64"):
            dr_f = v16.debug.dry_run(top_rec_fib, [18], arch=arch)
            dr_t = v16.debug.dry_run(tiled_comp, [big], arch=arch)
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
        import v16.debug as fdbg

        st = v16.stats()
        self.assertTrue(st["ic_contract_verified"], st.get("ic_contract_detail"))
        self.assertEqual(st["ic_contract_detail"], "verified_py315_pep659")

        snap = fdbg.snapshot(aos_sroa_pipeline, [8])
        self.assertEqual(snap["schema"], "v16.debug.snapshot.v1")
        self.assertTrue(snap["ok"] and snap["ic_contract_verified"])
        self.assertTrue(len(snap["bytecode"]) > 0 and len(snap["flat_ssa"]) > 0)
        self.assertTrue(snap["arm64"]["code_bytes"] > 0 and snap["x86_64"]["code_bytes"] > 0)

        probe_code = (
            "import sys, v16\n"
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
            "    if v16.is_enabled(): v16.jit(fn)\n"
            "    fn(8); fn(8)\n"
            "if v16.inspect(f3).get('compiled'):\n"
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
            @v16.jit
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
        self.assertTrue(v16.inspect(c10).get("compiled"))

        # 2. LOAD_FAST_CHECK raises UnboundLocalError without crashing
        @v16.jit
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

        @v16.jit
        def cmp_rich_and_bool(e, rhs, b1: bool, b2: bool):
            for _ in range(2):
                r = (e == rhs)
                bx = (b1 ^ b2) & True
            return r, bx

        ro, bo = cmp_rich_and_bool(SymExpr("x"), 7, True, False)
        self.assertEqual(ro, ("eq_node", "x", 7))
        self.assertIs(bo, True)

        # 4. int(float) arbitrary magnitude / NaN error & Sum1D Highway tiling
        @v16.jit
        def conv_f2i(x: float):
            for _ in range(2):
                out = int(x)
            return out

        self.assertEqual(conv_f2i(1e25), int(1e25))
        with self.assertRaises(ValueError):
            conv_f2i(float("nan"))

        @v16.jit
        def tiled_sum1d(xs: list[float]) -> float:
            s = 0.0
            for x in xs:
                s += x
            return s

        vals = [float(i) * 0.5 for i in range(2050)]
        self.assertEqual(tiled_sum1d(vals), sum(vals))
        self.assertTrue(any(r["kernel"] == "ieee_tile::sum_f64[8KiB]" for r in v16.inspect(tiled_sum1d)["lowered_intrinsics"]))

        # 5. Borrowed list[0] survival across mutation + zero side-effect replay on ZeroDivisionError
        @v16.jit
        def overwrite_head(xs: list):
            for _ in range(1):
                keep = xs[0]
                xs[0] = "replaced"
            return keep

        unique_str = "".join(["u", "n", "i", "q", "_12345"])
        box = [unique_str]
        del unique_str
        self.assertEqual(overwrite_head(box), "uniq_12345")

        @v16.jit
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

        @v16.jit
        def double_neg(e):
            return (-(-e)).v

        for _ in range(4):
            self.assertEqual(double_neg(NegExpr(19)), 19)

        # 2. Side-effecting function reading int-initialized attribute holding int-subclass (_ZeroSentinel)
        class ZeroSub(int): pass
        class FlagState:
            def __init__(self, f): self.flags = f

        @v16.jit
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
            "jit",
            "inspect",
            "stats",
            "verify",
        }
        self.assertEqual(set(v16.__all__), expected_public)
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
            self.assertEqual(v16.stats()["allocator_mode"], mode)
            self.assertEqual(v16.debug.memory_report()["allocator_mode"], mode)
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

    def test_jit_decorator_isolation_when_global_disabled(self):
        v16.disable()
        self.assertFalse(v16.is_enabled())

        @v16.jit(warmup=2)
        def isolated_jit_fn(n: int) -> int:
            s = 0
            for i in range(n):
                s += i * 3
            return s

        def plain_global_fn(n: int) -> int:
            s = 0
            for i in range(n):
                s += i * 5
            return s

        # `@v16.jit` MUST NOT flip global `user_enabled`!
        self.assertFalse(v16.is_enabled())

        for _ in range(6):
            self.assertEqual(isolated_jit_fn(10), sum(i * 3 for i in range(10)))
            self.assertEqual(plain_global_fn(10), sum(i * 5 for i in range(10)))

        self.assertFalse(v16.is_enabled())
        info_jit = v16.inspect(isolated_jit_fn)
        info_plain = v16.inspect(plain_global_fn)
        self.assertTrue(info_jit["compiled"] and info_jit["active"] and info_jit["explicit_jit"])
        self.assertTrue(info_jit["vectorcall_bound"])
        self.assertFalse(info_plain["compiled"])

        # `with v16.disabled():` pauses even `@v16.jit` functions, then resumes with zero recompilation.
        comp_before = v16.stats()["compiled_functions"]
        with v16.disabled():
            self.assertFalse(v16.is_enabled())
            self.assertFalse(v16.inspect(isolated_jit_fn)["active"])
            self.assertEqual(isolated_jit_fn(12), sum(i * 3 for i in range(12)))
        self.assertFalse(v16.is_enabled())
        self.assertTrue(v16.inspect(isolated_jit_fn)["active"])
        self.assertEqual(isolated_jit_fn(12), sum(i * 3 for i in range(12)))
        self.assertEqual(v16.stats()["compiled_functions"], comp_before)

    def test_nested_and_concurrent_disabled_state_machine(self):
        v16.enable(warmup=2)

        def global_sum(n: int) -> int:
            s = 0
            for i in range(n):
                s += i
            return s

        @v16.jit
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
        compiled_before = v16.stats()["compiled_functions"]

        # Nested `with v16.disabled():` preserves `user_enabled` and resumes with zero recompilation.
        with v16.disabled():
            self.assertFalse(v16.is_enabled())
            self.assertEqual(v16.stats()["disable_depth"], 1)
            self.assertFalse(v16.inspect(global_sum)["active"])
            self.assertFalse(v16.inspect(explicit_sum)["active"])
            with v16.disabled():
                self.assertFalse(v16.is_enabled())
                self.assertEqual(v16.stats()["disable_depth"], 2)
                self.assertEqual(global_sum(15), 105)
                self.assertEqual(explicit_sum(15), 210)
            self.assertFalse(v16.is_enabled())
            self.assertEqual(v16.stats()["disable_depth"], 1)

        self.assertTrue(v16.is_enabled())
        self.assertEqual(v16.stats()["disable_depth"], 0)
        self.assertTrue(v16.inspect(global_sum)["active"])
        self.assertTrue(v16.inspect(explicit_sum)["active"])
        self.assertEqual(global_sum(20), 190)
        self.assertEqual(explicit_sum(20), 380)
        self.assertEqual(v16.stats()["compiled_functions"], compiled_before)

        # Calling `v16.disable()` INSIDE `with v16.disabled():` keeps global JIT off on exit,
        # while `@v16.jit` resumes!
        with v16.disabled():
            v16.disable()
            self.assertFalse(v16.is_enabled())
        self.assertFalse(v16.is_enabled())
        self.assertFalse(v16.inspect(global_sum)["active"])
        self.assertTrue(v16.inspect(explicit_sum)["active"])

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
        self.assertEqual(v16.stats()["disable_depth"], 0)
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
        rep_fast = v16.verify(mutate_and_sum, [[1.0, 2.0, 3.0]], runs=4, thorough=False)
        self.assertTrue(rep_fast["ok"] and rep_fast["compiled"] and not rep_fast["thorough"])
        self.assertFalse(v16.is_enabled())
        self.assertFalse(v16.inspect(mutate_and_sum)["active"])
        self.assertFalse(v16.inspect(mutate_and_sum)["compiled"])

        rep_thorough = v16.verify(mutate_and_sum, [[1.0, 2.0, 3.0]], runs=4, thorough=True)
        self.assertTrue(rep_thorough["ok"] and rep_thorough["compiled"] and rep_thorough["thorough"])
        self.assertIn("dry_run_no_hints", rep_thorough)
        self.assertFalse(v16.is_enabled())

        custom_obj = CustomBox(2.5)
        rep_custom = v16.verify(read_custom_box, (custom_obj, 5), runs=4, thorough=True)
        self.assertTrue(rep_custom["ok"] and rep_custom["compiled"] and rep_custom["thorough"])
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
        rep_on = v16.verify(aos_sroa_pipeline, [10], runs=4, thorough=True)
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

        @v16.jit(warmup=1)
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

    def test_code_budget_and_type_and_code_watchers(self):
        # 1. `v16.debug.set_max_code_bytes(0)` blocks installing new native code cleanly
        v16.enable(warmup=1)
        v16.debug.set_max_code_bytes(0)

        @v16.jit(warmup=1)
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
        self.assertTrue(v16.inspect(run_box)["compiled"])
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

    def test_wave2b0_memory_safety_and_soundness_regressions(self):
        # 1. Bug #8: STORE_ATTR Float64 after obj.__dict__ materialization
        class InlineFloatBox:
            def __init__(self, x: float, y: float):
                self.x = x
                self.y = y

        @v16.jit(warmup=1)
        def write_float_attr(o: InlineFloatBox, v: float) -> float:
            o.x = v + 0.5
            return o.x

        box = InlineFloatBox(1.0, 2.0)
        for k in range(6):
            self.assertAlmostEqual(write_float_attr(box, float(k)), k + 0.5, places=12)
        self.assertTrue(v16.inspect(write_float_attr)["compiled"])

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

        @v16.jit(warmup=1)
        def eval_fresh(obj: FreshMutClass) -> int:
            s = 0
            for _ in range(3):
                s += obj.calc()
            return s

        inst = FreshMutClass(4)
        self.assertEqual(eval_fresh(inst), 36)
        self.assertTrue(v16.inspect(eval_fresh)["compiled"])

        # Mutation #1 resets `tp_version_tag` to 0; recompilation must reassign a tag
        FreshMutClass.calc = lambda self: self.v * 10
        self.assertEqual(eval_fresh(inst), 120)
        self.assertEqual(eval_fresh(inst), 120)
        self.assertTrue(v16.inspect(eval_fresh)["compiled"])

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
            "@v16.jit(warmup=1)\n"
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
        self.assertTrue(sroa_info["compiled"])
        self.assertTrue(any(r["kind"] == "sroa_virt_struct" for r in sroa_info["lowered_intrinsics"]))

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
        custom_g_fn = v16.jit(warmup=1)(cg["custom_g_fn"])
        for _ in range(5):
            self.assertEqual(custom_g_fn(7), 35)
        self.assertFalse(v16.inspect(custom_g_fn)["compiled"])
        cg["FACTOR"] = 11
        self.assertEqual(custom_g_fn(7), 77)

        # 3. Bug #10a: >64 rare bailouts with high call count must NOT permanently blacklist
        @v16.jit(warmup=1)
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
        self.assertTrue(info_rare["compiled"] and info_rare["active"])
        self.assertGreaterEqual(info_rare["bailout_calls"], 70)
        self.assertGreaterEqual(info_rare["native_calls"], 1500)

        @v16.jit(warmup=1)
        def frequent_ovf_add(a: int, b: int) -> int:
            return a + b

        for _ in range(4):
            self.assertEqual(frequent_ovf_add(3, 4), 7)
        self.assertTrue(v16.inspect(frequent_ovf_add)["active"])
        for _ in range(20):
            self.assertEqual(frequent_ovf_add(half_max, half_max), 1 << 63)
        self.assertFalse(v16.inspect(frequent_ovf_add)["active"])

        # 4. Bug #10b: unannotated function must NOT trip `distrust_hints`
        @v16.jit(warmup=1)
        def unannotated_add(a, b):
            return a + b

        for _ in range(100):
            self.assertEqual(unannotated_add(3, 4), 7)
        info_u0 = v16.inspect(unannotated_add)
        self.assertTrue(info_u0["compiled"] and info_u0["active"])
        self.assertFalse(info_u0["used_type_hints"])
        compiles_before = v16.stats()["compiled_functions"]

        for _ in range(6):
            self.assertEqual(unannotated_add("a", "b"), "ab")
        self.assertEqual(unannotated_add(10, 20), 30)
        info_u1 = v16.inspect(unannotated_add)
        self.assertTrue(info_u1["compiled"] and info_u1["active"])
        self.assertEqual(v16.stats()["compiled_functions"], compiles_before)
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

        @v16.jit(warmup=1)
        def call_poly_method(objs, x: int) -> int:
            acc = 0
            for o in objs:
                acc += o.combine(x, x + 1, x + 2, x + 3, x + 4, x + 5, x + 6, x + 7)
            return acc

        @v16.jit(warmup=1)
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
        self.assertTrue(v16.inspect(call_poly_method)["compiled"])
        self.assertTrue(v16.inspect(call_kw_method)["compiled"])
        vrep = v16.verify(call_poly_method, [mixed_objs, 5])
        self.assertTrue(vrep["ok"] and vrep["compiled"])
        vrep_kw = v16.verify(call_kw_method, [mixed_objs, 5])
        self.assertTrue(vrep_kw["ok"] and vrep_kw["compiled"])

    def test_post_side_effect_maybe_f64_and_bytearray_ops(self):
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

        @v16.jit(warmup=1)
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
        self.assertTrue(info["compiled"] and info["active"])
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
        @v16.jit(warmup=1)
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
        self.assertTrue(v16.inspect(rw_bytearray)["compiled"])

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

    def test_guarded_scalar_i64_chain_exact_cmp_and_per_slot_joins(self):
        class HitsBox:
            def __init__(self):
                self.hits = 0

        class MaybeNoneNum:
            def __init__(self, val):
                self.val = val

            def __add__(self, other):
                return self.val

            def __radd__(self, other):
                return self.val

        @v16.jit(warmup=1)
        def post_se_i64_chain(xs, out_l, out_ba, scale: int, bias: float, box):
            fsum = 0.0
            last_pair = (0, 0.0)
            for i in range(len(xs)):
                box.hits += 1
                x = xs[i]
                t = (((-(x + 3) * scale) - 7) // 3) ^ (~(x & 0xFF))
                s = ((t << 2) >> 1) | (x & 3)
                b = s % 251
                out_l[i] = s
                out_ba[i] = b
                fsum = fsum + (s + bias)
                if s and (s is not None) and not (s is None):
                    last_pair = (s, fsum)
            return last_pair

        big_p, big_n = pow(2, 60), -pow(2, 61)
        for scale in (big_p, big_n, 17, -29):
            xs = [0, 1, -5, 42, 255, -128]
            ol_j, oba_j, box_j = [0] * len(xs), bytearray(len(xs)), HitsBox()
            ol_p, oba_p, box_p = [0] * len(xs), bytearray(len(xs)), HitsBox()
            got = post_se_i64_chain(xs, ol_j, oba_j, scale, 1.5, box_j)
            with v16.disabled():
                exp = post_se_i64_chain(xs, ol_p, oba_p, scale, 1.5, box_p)
            self.assertEqual(got, exp)
            self.assertEqual(ol_j, ol_p)
            self.assertEqual(oba_j, oba_p)
            self.assertEqual(box_j.hits, box_p.hits)

        info_chain = v16.inspect(post_se_i64_chain)
        self.assertTrue(info_chain["compiled"] and info_chain["active"])
        self.assertEqual(info_chain["bailout_calls"], 0)
        for arch in ("arm64", "x86_64"):
            dr = v16.debug.dry_run(
                post_se_i64_chain, [[1, 2], [0, 0], bytearray(2), 5, 0.5, HitsBox()], arch=arch
            )
            self.assertTrue(dr["ok"])

        @v16.jit(warmup=1)
        def exact_int_float_cmp(iv: int, fv: float, box) -> tuple[bool, bool, bool, bool]:
            pre_eq = iv == fv
            pre_lit = ((1 << 53) + 1) == float(1 << 53)
            box.hits += 1
            gv = iv + 0
            return pre_eq, pre_lit, gv == fv, gv > fv

        f53 = float(1 << 53)
        for iv_t, fv_t in [
            (42, 42.0),
            (1 << 53, f53),
            ((1 << 53) + 1, f53),
            ((1 << 53) - 1, f53),
            (-((1 << 53) + 1), -f53),
            (1 << 80, f53),
        ]:
            bj, bp = HitsBox(), HitsBox()
            got_c = exact_int_float_cmp(iv_t, fv_t, bj)
            with v16.disabled():
                exp_c = exact_int_float_cmp(iv_t, fv_t, bp)
            self.assertEqual(got_c, exp_c)
            self.assertFalse(got_c[1])
            self.assertEqual(bj.hits, 1)
        self.assertTrue(v16.inspect(exact_int_float_cmp)["compiled"])

        @v16.jit(warmup=1)
        def guarded_none_checks(items, box) -> tuple[int, int]:
            n_none = 0
            n_val = 0
            for x in items:
                box.hits += 1
                gi = x + 1
                gf = x + 0.5
                eq_i = gi is None
                ne_f = gf is not None
                if gi is None:
                    n_none += 1
                if gf is not None and not eq_i and ne_f:
                    n_val += 1
            return n_none, n_val

        mix_items = [1, 2, MaybeNoneNum(None), 3, MaybeNoneNum(9), MaybeNoneNum(None)]
        bj_n, bp_n = HitsBox(), HitsBox()
        self.assertEqual(
            guarded_none_checks(mix_items, bj_n),
            (2, 4),
        )
        with v16.disabled():
            self.assertEqual(guarded_none_checks(mix_items, bp_n), (2, 4))
        self.assertEqual(bj_n.hits, bp_n.hits)
        self.assertTrue(v16.inspect(guarded_none_checks)["compiled"])

        @v16.jit(warmup=1)
        def local_join_isolates_loop_counter(n: int, flag: bool, box):
            box.hits += 1
            dyn = 0
            if flag:
                dyn = (n << 70) + 5
            tag = 7
            if not flag:
                tag = "alt"
            acc = 0
            for i in range(n):
                acc = (acc & 0x7FFFFF) + (i & 0x7FFFFF)
            return acc, dyn, tag

        for fl in (True, False):
            bj_l, bp_l = HitsBox(), HitsBox()
            got_l = local_join_isolates_loop_counter(64, fl, bj_l)
            with v16.disabled():
                exp_l = local_join_isolates_loop_counter(64, fl, bp_l)
            self.assertEqual(got_l, exp_l)
            self.assertEqual(bj_l.hits, 1)
        self.assertTrue(v16.inspect(local_join_isolates_loop_counter)["compiled"])
        snap_l = v16.debug.snapshot(local_join_isolates_loop_counter, [64, True, HitsBox()])
        self.assertTrue(snap_l["ok"])
        self.assertLessEqual(sum("BoxInt64" in s for s in snap_l["flat_ssa"]), 2)

        @v16.jit(warmup=1)
        def exact_i64_truediv(a: int, b: int):
            return a / b

        @v16.jit(warmup=1)
        def post_se_i64_truediv(a: int, b: int, box):
            box.hits += 1
            return a / b

        big_a = 3 * (pow(2, 53) + 2)
        self.assertEqual(exact_i64_truediv(big_a, 3), 9007199254740994.0)
        self.assertEqual(exact_i64_truediv(-big_a, 3), -9007199254740994.0)
        self.assertEqual(exact_i64_truediv(15, 6), 2.5)
        self.assertTrue(v16.inspect(exact_i64_truediv)["compiled"])
        td_box = HitsBox()
        self.assertEqual(post_se_i64_truediv(big_a, 3, td_box), 9007199254740994.0)
        self.assertEqual(td_box.hits, 1)
        with self.assertRaises(ZeroDivisionError):
            post_se_i64_truediv(big_a, 0, td_box)
        self.assertEqual(td_box.hits, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
