"""Differential Oracle #5: Zero-STW EntryStubTable + Batch EBR + stria WatcherGraph stress test.

Verifies under 8 concurrent threads:
  - Concurrent closure & FunctionType create/compile/destroy with bounded `retired_units_pending`;
  - Module-dict invalidations (fine-grained `(dict, key)` partition isolation, identity no-op,
    non-interned dynamic string keys, and JSC sticky `WatchpointSet`);
  - Tight JIT loops exercising per-thread 16-slot `call_cache` flush and collision eviction;
  - `time.sleep` inside active JIT frames (zero-STW EBR protects live frames across GIL release);
  - Ephemeral heap-type weakref cleanup (`watched_types_` ABA elimination);
  - Accurate `native_calls`, 0 refcount leaks, 0 crashes, 0 deadlocks.
"""

from __future__ import annotations

import gc
import sys
import threading
import time
import types
import unittest

import v16
import v16.debug

PART_A = 11
PART_B = 23
PART_UNRELATED = 0
STRESS_MULT = 3


def _partition_fn_a(x: int) -> int:
    s = 0
    for i in range(x):
        s += i + PART_A
    return s


def _partition_fn_b(x: int) -> int:
    s = 0
    for i in range(x):
        s += i + PART_B
    return s


def _partition_fn_pure(x: int) -> int:
    s = 0
    for i in range(x):
        s += i * 2
    return s


def _stress_global_loop(n: int) -> int:
    s = 0
    for i in range(n):
        s += i * STRESS_MULT
    return s


def _sleep_inside_jit(n: int, delay: float) -> int:
    s = 0
    for i in range(n):
        s += i + 1
    time.sleep(delay)
    for i in range(n):
        s += i
    return s


class TestReclaimAndWatcherStress(unittest.TestCase):
    def setUp(self) -> None:
        v16.debug.set_compile_fuel(None)
        v16.debug.set_max_code_bytes(None)
        v16.enable(warmup=1)
        v16.stats(reset=True)

    def tearDown(self) -> None:
        v16.disable()
        v16.debug.set_compile_fuel(None)
        v16.debug.set_max_code_bytes(None)

    def test_binding_partition_granularity_noop_and_sticky_watchpoint(self) -> None:
        global PART_A, PART_B, PART_UNRELATED
        PART_A = 11
        PART_B = 23
        PART_UNRELATED = 0

        for _ in range(4):
            self.assertEqual(_partition_fn_a(10), sum(i + 11 for i in range(10)))
            self.assertEqual(_partition_fn_b(10), sum(i + 23 for i in range(10)))
            self.assertEqual(_partition_fn_pure(10), sum(i * 2 for i in range(10)))

        self.assertTrue(v16.inspect(_partition_fn_a)["active"])
        self.assertTrue(v16.inspect(_partition_fn_b)["active"])
        self.assertTrue(v16.inspect(_partition_fn_pure)["active"])

        inv0 = v16.stats()["watcher_invalidations"]

        # 1. Mutating an unrelated module global MUST cause 0 invalidations!
        for k in range(100):
            PART_UNRELATED = k
        self.assertEqual(v16.stats()["watcher_invalidations"], inv0)
        self.assertTrue(v16.inspect(_partition_fn_a)["active"])
        self.assertTrue(v16.inspect(_partition_fn_b)["active"])
        self.assertTrue(v16.inspect(_partition_fn_pure)["active"])

        # 2. Identity-preserving re-assignment (`PART_A = PART_A`) MUST be a no-op!
        same_obj = PART_A
        globals()["PART_A"] = same_obj
        self.assertEqual(v16.stats()["watcher_invalidations"], inv0)
        self.assertTrue(v16.inspect(_partition_fn_a)["active"])

        # 3. Mutating PART_A via a NON-INTERNED dynamic string key invalidates ONLY fn_a!
        dyn_key = "".join(["PART", "_", "A"])
        globals()[dyn_key] = 41
        self.assertTrue(v16.inspect(_partition_fn_b)["active"])
        self.assertTrue(v16.inspect(_partition_fn_pure)["active"])
        self.assertEqual(_partition_fn_a(10), sum(i + 41 for i in range(10)))
        self.assertEqual(_partition_fn_b(10), sum(i + 23 for i in range(10)))

        # 4. Subsequent mutations to PART_A hit sticky WatchpointState::Invalidated without thrashing!
        for val in range(50, 75):
            PART_A = val
            self.assertEqual(_partition_fn_a(8), sum(i + val for i in range(8)))
        PART_A = 11

    def test_heap_type_weakref_cleanup_prevents_aba_leak(self) -> None:
        gc.collect()
        base_types = v16.stats()["watched_types"]

        for idx in range(48):
            cls = type(f"_EphemeralBox_{idx}", (), {"x": 0.0})

            def make_reader(c: type):
                def reader(obj: c, n: int) -> float:  # type: ignore[valid-type]
                    s = 0.0
                    for _ in range(n):
                        s += obj.x
                    return s

                return reader

            fn = make_reader(cls)
            inst = cls()
            inst.x = float(idx) + 0.5
            for _ in range(3):
                self.assertAlmostEqual(fn(inst, 4), (float(idx) + 0.5) * 4.0)
            del inst, fn, cls

        gc.collect()
        after_types = v16.stats()["watched_types"]
        self.assertLessEqual(
            after_types,
            base_types + 2,
            f"watched_types leaked dead heap types: before={base_types} after={after_types}",
        )

    def test_entry_stub_dual_isa_geometry(self) -> None:
        def sample_fn(x: int) -> int:
            return x * 3 + 1

        for arch in ("arm64", "x86_64"):
            res = v16.debug.dry_run(sample_fn, [7], arch=arch)
            self.assertTrue(res["ok"])
            self.assertGreater(res["code_bytes"], 0)

    def test_call_cache_eviction_and_accurate_native_calls(self) -> None:
        v16.stats(reset=True)
        # Create 24 distinct functions (> 16 call_cache slots) and invoke each 70 times (> 64 flush threshold)
        fns = []
        for k in range(24):
            def make_fn(c: int):
                def f(n: int) -> int:
                    s = 0
                    for i in range(n):
                        s += i + c
                    return s

                return f

            fns.append(make_fn(k))

        expected_calls = 0
        for _ in range(70):
            for idx, fn in enumerate(fns):
                self.assertEqual(fn(6), sum(i + idx for i in range(6)))
                expected_calls += 1

        st = v16.stats()
        # Every function compiles on call #1 (cold-start annotated loop) so native_calls == expected_calls!
        self.assertGreaterEqual(st["native_calls"], expected_calls - len(fns))
        self.assertLessEqual(st["native_calls"], expected_calls)

    def test_eight_thread_zero_stw_reclaim_stress(self) -> None:
        global STRESS_MULT
        STRESS_MULT = 3
        gc.collect()
        v16.stats(reset=True)

        sentinel = object()
        rc_before = sys.getrefcount(sentinel)
        errors: list[BaseException] = []
        peak_retired = [0]
        peak_lock = threading.Lock()
        barrier = threading.Barrier(8)

        def template_fn(n: int) -> int:
            s = 0
            for i in range(n):
                s += i + 2
            return s

        # Pre-warm shared functions so threads race on both compiled and freshly compiled units.
        for _ in range(3):
            self.assertEqual(_stress_global_loop(10), sum(i * 3 for i in range(10)))
            self.assertEqual(_sleep_inside_jit(8, 0.0005), 36 + 28)

        # Threads 0..1: rapid closure + FunctionType create/compile/destroy churn across EBR epochs
        def closure_churn_worker(tid: int) -> None:
            try:
                barrier.wait()
                for idx in range(120):
                    def make_cl(k: int, tag: object):
                        def inner(n: int) -> int:
                            s = 0
                            for i in range(n):
                                s += i + k
                            return s if tag is not None else -1

                        return inner

                    cl = make_cl(idx + tid * 200, sentinel)
                    exp = sum(i + idx + tid * 200 for i in range(10))
                    assert cl(10) == exp
                    assert cl(10) == exp

                    fresh_code = template_fn.__code__.replace(co_name=f"_t{tid}_dyn_{idx}")
                    fresh_fn = types.FunctionType(fresh_code, globals(), f"_t{tid}_dyn_{idx}")
                    fresh_fn.__annotations__ = {"n": int, "return": int}
                    assert fresh_fn(10) == 65
                    assert fresh_fn(10) == 65
                    del cl, fresh_fn, fresh_code

                    if idx % 16 == 15:
                        time.sleep(0.003)
                        st = v16.stats()
                        with peak_lock:
                            peak_retired[0] = max(peak_retired[0], st["retired_units_pending"])
            except BaseException as exc:
                errors.append(exc)

        # Threads 2..3: tight JIT loops exercising call_cache[16] & EntryStub hot path
        def tight_loop_worker(_tid: int) -> None:
            try:
                def local_hot(n: int) -> int:
                    s = 0
                    for i in range(n):
                        s += (i * 3) ^ (i >> 1)
                    return s

                exp_hot = sum((i * 3) ^ (i >> 1) for i in range(32))
                barrier.wait()
                for _ in range(500):
                    assert local_hot(32) == exp_hot
                    # Also call shared global-dependent JIT function concurrently
                    got = _stress_global_loop(12)
                    assert got % 66 == 0
            except BaseException as exc:
                errors.append(exc)

        # Threads 4..5: `time.sleep` inside active JIT frames (EBR epoch pinned across GIL release!)
        def sleeper_worker(_tid: int) -> None:
            try:
                barrier.wait()
                for _ in range(25):
                    assert _sleep_inside_jit(12, 0.002) == (78 + 66)
            except BaseException as exc:
                errors.append(exc)

        # Threads 6..7: concurrent module-dict mutation + `with v16.disabled():` toggles
        def mutator_worker(tid: int) -> None:
            global STRESS_MULT
            try:
                barrier.wait()
                for step in range(40):
                    STRESS_MULT = 3 + ((step + tid) % 5)
                    globals()[f"_UNRELATED_STRESS_{tid}"] = step
                    if step % 10 == 5:
                        with v16.disabled():
                            assert _stress_global_loop(10) % 45 == 0
                    else:
                        got = _stress_global_loop(10)
                        assert got % 45 == 0
                    time.sleep(0.0005)
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=closure_churn_worker, args=(0,)),
            threading.Thread(target=closure_churn_worker, args=(1,)),
            threading.Thread(target=tight_loop_worker, args=(2,)),
            threading.Thread(target=tight_loop_worker, args=(3,)),
            threading.Thread(target=sleeper_worker, args=(4,)),
            threading.Thread(target=sleeper_worker, args=(5,)),
            threading.Thread(target=mutator_worker, args=(6,)),
            threading.Thread(target=mutator_worker, args=(7,)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
            self.assertFalse(t.is_alive(), "Deadlock detected in 8-thread stress test!")

        self.assertEqual(errors, [])

        gc.collect()
        st_final = v16.stats()
        self.assertEqual(st_final["disable_depth"], 0)
        self.assertEqual(
            st_final["retired_units_pending"],
            0,
            f"Retired units failed to drain after stress: {st_final}",
        )
        # Bounded retirement during live stress (never unbounded growth across 360+ closures!)
        self.assertLess(peak_retired[0], 128, f"Unbounded retired_units_pending peak={peak_retired[0]}")
        self.assertGreater(st_final["native_calls"], 800)
        self.assertEqual(sys.getrefcount(sentinel), rc_before, "Refcount leak on closure sentinel!")
        STRESS_MULT = 3

    def test_exact_multithread_native_calls_across_thread_exit(self) -> None:
        v16.disable()

        @v16.jit(warmup=1)
        def isolated_counter(n: int) -> int:
            s = 0
            for i in range(n):
                s += i
            return s

        # Pre-compile once, then reset stats and verify exact cross-thread accounting after exit!
        self.assertEqual(isolated_counter(10), 45)
        self.assertTrue(v16.inspect(isolated_counter)["active"])
        v16.stats(reset=True)

        errs: list[BaseException] = []
        bar = threading.Barrier(4)

        def run_200() -> None:
            try:
                bar.wait()
                for _ in range(200):
                    assert isolated_counter(10) == 45
            except BaseException as exc:
                errs.append(exc)

        ts = [threading.Thread(target=run_200) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=15.0)
        self.assertEqual(errs, [])
        self.assertEqual(v16.stats()["native_calls"], 800)

    def test_inlined_callee_func_subscribers_invalidation(self) -> None:
        """F-05: mutating inlined callee __defaults__ or __code__ invalidates caller."""
        # Case 1: standalone @v16.jit (callee NOT tracked in funcs_!)
        v16.disable()
        ns: dict[str, object] = {}
        exec(
            "import v16\n"
            "def leaf(x, k=10):\n"
            "    return x + k\n"
            "@v16.jit(warmup=1)\n"
            "def entry(n):\n"
            "    s = 0\n"
            "    for i in range(n):\n"
            "        s += leaf(i)\n"
            "    return s\n",
            ns,
        )
        leaf = ns["leaf"]
        entry = ns["entry"]
        self.assertEqual(entry(5), 60)
        self.assertEqual(entry(5), 60)
        self.assertTrue(v16.inspect(entry)["active"])

        # Mutate leaf.__defaults__ -> entry MUST invalidate and recompute with k=1000!
        leaf.__defaults__ = (1000,)
        self.assertFalse(v16.inspect(entry)["active"])
        self.assertEqual(entry(5), 5010)
        self.assertEqual(entry(5), 5010)

        # Mutate leaf.__code__ -> entry MUST invalidate again!
        def leaf_v2(x, k=1000):
            return x * 2 + k

        leaf.__code__ = leaf_v2.__code__
        self.assertFalse(v16.inspect(entry)["active"])
        self.assertEqual(entry(5), 5020)

        # Case 2: global v16.enable() + inlined method C.m.__defaults__ mutation
        v16.enable(warmup=1)
        ns2: dict[str, object] = {}
        exec(
            "class Box:\n"
            "    def __init__(self, v):\n"
            "        self.v = v\n"
            "    def add(self, d=7):\n"
            "        return self.v + d\n"
            "def drive(b, n):\n"
            "    s = 0\n"
            "    for _ in range(n):\n"
            "        s += b.add()\n"
            "    return s\n",
            ns2,
        )
        Box = ns2["Box"]
        drive = ns2["drive"]
        b = Box(3)
        self.assertEqual(drive(b, 4), 40)
        self.assertEqual(drive(b, 4), 40)
        Box.add.__defaults__ = (100,)
        self.assertEqual(drive(b, 4), 412)
        self.assertEqual(drive(b, 4), 412)

    def test_pep649_annotation_mutation_not_swallowed_and_builtins_guard(self) -> None:
        """Bug #3 (PEP 649 watcher during compile) & Bug #9 (compiled_builtins guard)."""
        import types

        v16.enable(warmup=1)
        ns: dict[str, object] = {"G": 5}
        exec(
            "def reader(n: int) -> int:\n"
            "    s = 0\n"
            "    for i in range(n):\n"
            "        s += G\n"
            "    return s\n",
            ns,
        )
        reader = ns["reader"]
        self.assertEqual(reader(4), 20)
        self.assertEqual(reader(4), 20)
        self.assertTrue(v16.inspect(reader)["active"])

        # Define a second function whose PEP 649 lazy annotation mutates ns["G"] during compile!
        def flip_g() -> type:
            ns["G"] = 99
            return int

        ns["flip_g"] = flip_g
        exec(
            compile(
                "def trigger(x: flip_g()) -> int:\n"
                "    s = 0\n"
                "    for i in range(x):\n"
                "        s += i\n"
                "    return s\n",
                "<pep649_trigger>",
                "exec",
                dont_inherit=True,
            ),
            ns,
        )
        trigger = ns["trigger"]
        self.assertEqual(ns["G"], 5)
        self.assertEqual(trigger(4), 6)
        self.assertEqual(trigger(4), 6)
        # Watcher MUST NOT have been swallowed during trigger's compile!
        self.assertEqual(ns["G"], 99)
        self.assertFalse(v16.inspect(reader)["active"])
        self.assertEqual(reader(4), 396)

        # Bug #9: compiled_builtins guard — IDENTICAL PyCodeObject & IDENTICAL func_globals dict,
        # but different func_builtins pointers captured at FunctionType creation time!
        v16.disable()
        stock_builtins = dict(vars(__builtins__)) if not isinstance(__builtins__, dict) else dict(__builtins__)
        custom_builtins = dict(stock_builtins)
        custom_builtins["abs"] = lambda v: 100
        shared_g: dict[str, object] = {"__builtins__": custom_builtins}
        exec(
            "def use_abs(x):\n"
            "    s = 0\n"
            "    for i in range(x):\n"
            "        s += abs(i - 2)\n"
            "    return s\n",
            shared_g,
        )
        fn_alt = v16.jit(warmup=1)(shared_g["use_abs"])
        shared_g["__builtins__"] = stock_builtins
        fn_stock = v16.jit(warmup=1)(types.FunctionType(fn_alt.__code__, shared_g))
        self.assertIs(fn_stock.__globals__, fn_alt.__globals__)
        self.assertIsNot(fn_stock.__builtins__, fn_alt.__builtins__)
        self.assertEqual(fn_stock(4), 4)
        self.assertEqual(fn_stock(4), 4)
        self.assertEqual(fn_alt(4), 400)
        self.assertEqual(fn_alt(4), 400)
        self.assertEqual(fn_stock(4), 4)

    def test_non_exact_str_and_custom_eq_dict_key_invalidation(self) -> None:
        """Fail closed on str subclasses and custom __eq__ dict keys shadowing globals."""
        v16.enable(warmup=1)

        class MyStr(str):
            pass

        class AliasKey:
            def __init__(self, target: str) -> None:
                self.target = target

            def __hash__(self) -> int:
                return hash(self.target)

            def __eq__(self, other: object) -> bool:
                return other == self.target

        # 1. `str` subclass key mutation (`MyStr("K_SUB")`)
        ns1: dict[object, object] = {"K_SUB": 10}
        exec(
            "def f_sub(n):\n"
            "    s = 0\n"
            "    for i in range(n):\n"
            "        s += i + K_SUB\n"
            "    return s\n",
            ns1,
        )
        f_sub = ns1["f_sub"]
        self.assertEqual(f_sub(5), 60)
        self.assertEqual(f_sub(5), 60)
        self.assertTrue(v16.inspect(f_sub)["active"])
        ns1[MyStr("K_SUB")] = 200
        self.assertFalse(v16.inspect(f_sub)["active"])
        self.assertEqual(f_sub(5), 1010)

        # 2. Custom `__hash__`/`__eq__` object key matching `"K_EQ"`
        ns2: dict[object, object] = {"K_EQ": 7}
        exec(
            "def f_eq(n):\n"
            "    s = 0\n"
            "    for i in range(n):\n"
            "        s += i + K_EQ\n"
            "    return s\n",
            ns2,
        )
        f_eq = ns2["f_eq"]
        self.assertEqual(f_eq(5), 45)
        self.assertEqual(f_eq(5), 45)
        self.assertTrue(v16.inspect(f_eq)["active"])
        ns2[AliasKey("K_EQ")] = 300
        self.assertFalse(v16.inspect(f_eq)["active"])
        self.assertEqual(f_eq(5), 1510)

        # 3. `dict.clear()` prunes `subscribed_dict_keys` cleanly so subsequent GC is safe
        ns3: dict[object, object] = {"K_CLR": 3}
        exec(
            "def f_clr(n):\n"
            "    s = 0\n"
            "    for i in range(n):\n"
            "        s += i + K_CLR\n"
            "    return s\n",
            ns3,
        )
        f_clr = ns3["f_clr"]
        self.assertEqual(f_clr(4), 18)
        self.assertEqual(f_clr(4), 18)
        self.assertTrue(v16.inspect(f_clr)["active"])
        wd_before = v16.inspect(f_clr)["deps"]["watched_dicts"]
        self.assertGreaterEqual(wd_before, 2)
        ns3.clear()
        self.assertFalse(v16.inspect(f_clr)["active"])
        # All `{ns3, *}` entries pruned from `subscribed_dict_keys`, leaving only builtins!
        self.assertLess(v16.inspect(f_clr)["deps"]["watched_dicts"], wd_before)
        del ns3, f_clr
        gc.collect()

    def test_stale_entry_stub_slot_reuse_aba_falls_back_to_callee(self) -> None:
        """PRRT_kwDOWH-NZ87AX4Uq: stale EntryStub invoked after slot reuse checks func_code."""
        import cwheel_probe

        v16.disable()

        # 1. Direct stale-stub call: invoke fn2's active EntryStub[S] passing fn1 (same globals,
        # same builtins, same arity=1, DIFFERENT func_code) — both untracked & compiled fn1!
        @v16.jit(warmup=1)
        def fn2(n: int) -> int:
            s = 0
            for i in range(n):
                s += i + 2000
            return s

        def fn1_untracked(n: int) -> int:
            s = 0
            for i in range(n):
                s += i + 1
            return s

        @v16.jit(warmup=1)
        def fn1_compiled(n: int) -> int:
            s = 0
            for i in range(n):
                s += i + 7
            return s

        self.assertEqual(fn2(5), sum(i + 2000 for i in range(5)))
        self.assertEqual(fn2(5), sum(i + 2000 for i in range(5)))
        self.assertEqual(fn1_compiled(5), sum(i + 7 for i in range(5)))
        self.assertEqual(fn1_compiled(5), sum(i + 7 for i in range(5)))
        self.assertTrue(v16.inspect(fn2)["active"])
        self.assertTrue(v16.inspect(fn1_compiled)["active"])
        self.assertIs(fn1_untracked.__globals__, fn2.__globals__)
        self.assertIs(fn1_untracked.__builtins__, fn2.__builtins__)

        stub_fn2 = cwheel_probe.capture_vectorcall(fn2)
        # Invoking fn2's live EntryStub with fn1 MUST execute fn1's body, NEVER fn2's!
        self.assertEqual(
            cwheel_probe.invoke_raw_vectorcall(stub_fn2, fn1_untracked, 5),
            sum(i + 1 for i in range(5)),
        )
        self.assertEqual(
            cwheel_probe.invoke_raw_vectorcall(stub_fn2, fn1_compiled, 5),
            sum(i + 7 for i in range(5)),
        )
        self.assertEqual(fn2(5), sum(i + 2000 for i in range(5)))

        # 2. End-to-end EBR slot recycling ABA: destroy ephemeral fn_old, force EBR reclaim
        # so its EntryStub slot address S is recycled onto fn_new, then invoke stale S on fn1!
        ns_shared = globals()
        ephemeral = []
        captured_stubs: set[int] = set()
        for k in range(80):
            ns_tmp: dict[str, object] = {}
            exec(
                f"def ephem_{k}(n: int) -> int:\n"
                f"    s = 0\n"
                f"    for i in range(n):\n"
                f"        s += i + {5000 + k}\n"
                f"    return s\n",
                ns_shared,
                ns_tmp,
            )
            f = v16.jit(warmup=1)(ns_tmp[f"ephem_{k}"])
            self.assertEqual(f(4), sum(i + 5000 + k for i in range(4)))
            self.assertEqual(f(4), sum(i + 5000 + k for i in range(4)))
            captured_stubs.add(cwheel_probe.capture_vectorcall(f))
            ephemeral.append(f)

        del ephemeral
        gc.collect()
        # Trigger forced EBR reclaim so all 80 freed stub slot IDs return to the freelist!
        v16.stats()

        reused_stub = 0
        reused_fn = None
        for k in range(80):
            ns_tmp2: dict[str, object] = {}
            exec(
                f"def reused_{k}(n: int) -> int:\n"
                f"    s = 0\n"
                f"    for i in range(n):\n"
                f"        s += i + {9000 + k}\n"
                f"    return s\n",
                ns_shared,
                ns_tmp2,
            )
            f2 = v16.jit(warmup=1)(ns_tmp2[f"reused_{k}"])
            self.assertEqual(f2(4), sum(i + 9000 + k for i in range(4)))
            self.assertEqual(f2(4), sum(i + 9000 + k for i in range(4)))
            vc2 = cwheel_probe.capture_vectorcall(f2)
            if vc2 in captured_stubs:
                reused_stub = vc2
                reused_fn = f2
                break

        self.assertNotEqual(reused_stub, 0, "Expected EBR to recycle a freed EntryStub slot!")
        assert reused_fn is not None
        # Invoking the recycled stale stub address S on fn1_untracked (same globals/builtins/arity)
        # MUST NOT run reused_fn's native body; it must cleanly fall back to fn1_untracked!
        self.assertEqual(
            cwheel_probe.invoke_raw_vectorcall(reused_stub, fn1_untracked, 5),
            sum(i + 1 for i in range(5)),
        )
        self.assertEqual(
            cwheel_probe.invoke_raw_vectorcall(reused_stub, fn1_compiled, 5),
            sum(i + 7 for i in range(5)),
        )

    def test_call_cache_eviction_and_thread_exit_preserves_exact_unit_calls(self) -> None:
        """PRRT_kwDOWH-NZ87AYBBV: call_cache[16] eviction & thread exit never lose pending calls."""
        v16.disable()
        # 20 distinct compiled units guarantee pigeonhole collisions in the 16-slot call_cache.
        # Calling via default arg (`f()`, nargs=0 != expected_nargs=1) routes through
        # `handle_slow_dispatch -> resolve_vectorcall_args -> record_unit_call_pinned`,
        # directly exercising `call_cache[16]` collision evictions AND thread-exit shard release!
        fns = []
        for k in range(20):
            ns: dict[str, object] = {}
            exec(
                f"def cc_unit_{k}(n: int = 5) -> int:\n"
                f"    s = 0\n"
                f"    for i in range(n):\n"
                f"        s += i + {k}\n"
                f"    return s\n",
                ns,
            )
            f = v16.jit(warmup=1)(ns[f"cc_unit_{k}"])
            self.assertEqual(f(5), sum(i + k for i in range(5)))
            self.assertTrue(v16.inspect(f)["active"])
            fns.append((k, f))

        base_counts = [v16.inspect(f)["native_calls"] for _, f in fns]

        # 1. Force >8 consecutive misses on every colliding slot on main thread (12 calls each):
        for _ in range(12):
            for k, f in fns:
                self.assertEqual(f(), sum(i + k for i in range(5)))

        # 2. Run 10 calls each on 2 worker threads that exit cleanly (flushing call_cache on teardown):
        errs: list[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(10):
                    for k, f in fns:
                        assert f() == sum(i + k for i in range(5))
            except BaseException as exc:
                errs.append(exc)

        ts = [threading.Thread(target=worker) for _ in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=15.0)
        self.assertEqual(errs, [])

        # Every single unit's `total_native_calls()` MUST equal base + 12 + 20 = base + 32 exactly!
        for idx, (k, f) in enumerate(fns):
            got = v16.inspect(f)["native_calls"]
            self.assertEqual(
                got,
                base_counts[idx] + 32,
                f"Unit {k} lost pending call_cache calls on eviction/thread-exit: got {got}, expected {base_counts[idx] + 32}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
