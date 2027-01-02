# SPDX-License-Identifier: MIT
"""Free-threaded (CPython 3.15t) concurrency & watcher-race stress suite."""

from __future__ import annotations

import gc
import importlib
import importlib.util
import os
import sys
import threading
import types
import unittest
from typing import Any

from _witness import assert_native_witness


def _load_v16() -> Any:
    name = os.environ.get("V16_MODULE", "").strip()
    if name:
        return importlib.import_module(name)
    return importlib.import_module("v16")


_V16 = _load_v16()


class TestFreeThreadedRaces(unittest.TestCase):
    def tearDown(self) -> None:
        _V16.disable()

    def test_runtime_free_threaded_flag_contract(self) -> None:
        abi_fn = getattr(_V16, "abi_layout", None) or getattr(getattr(_V16, "_v16", None), "abi_layout", None)
        if os.environ.get("V16_REQUIRE_FREE_THREADED") == "1":
            self.assertIsNotNone(abi_fn, "abi_layout required under 3.15t gate")
            layout = abi_fn()
            self.assertTrue(layout["is_free_threaded"], f"expected free-threaded build, got {layout}")
        elif abi_fn is not None:
            layout = abi_fn()
            self.assertIsInstance(layout["is_free_threaded"], bool)

    def test_8thread_lifecycle_mutation_storm(self) -> None:
        _V16.enable(warmup=1)
        g_base = 1 << 42
        g_init = g_base + 3
        ns: dict[str, Any] = {"G": g_init}
        exec(
            "def hot_fn(a, b):\n"
            "    acc = a + b + G\n"
            "    for i in range(6):\n"
            "        acc += i\n"
            "    return acc\n"
            "def def_fn(a, b):\n"
            "    return a + b + G\n",
            ns,
        )
        hot_fn = ns["hot_fn"]
        def_fn = ns["def_fn"]
        # Prime both plain functions and prove real native compilation before spawning threads.
        self.assertEqual(hot_fn(10, 2), 10 + 2 + g_init + 15)
        self.assertEqual(def_fn(10, 2), 10 + 2 + g_init)
        hot_prime = _V16.inspect(hot_fn)
        assert_native_witness(self, hot_prime, label="hot_fn_prime")
        assert_native_witness(self, _V16.inspect(def_fn), label="def_fn_prime")
        n_hot_prime = hot_prime["native_ok_returns"]

        race_mod_name = "_v16_race_storm_mod"
        race_mod = types.ModuleType(race_mod_name)
        sys.modules[race_mod_name] = race_mod
        ephem_mod_names = [f"_v16_race_ephem_{i}" for i in range(4)]

        n_threads = 8
        n_steps = 80
        barrier = threading.Barrier(n_threads, timeout=15)
        errors: list[BaseException] = []
        err_lock = threading.Lock()
        done_counts = [0] * n_threads

        valid_int_gs = {g_init} | {g_base + s for s in range(0, n_steps, 2)}
        valid_flt_gs = {float(s) + 0.25 for s in range(1, n_steps, 2)}

        def check_val(out: Any, base: int, what: str) -> None:
            if type(out) is int:
                if (out - base) not in valid_int_gs:
                    raise AssertionError(f"{what} impossible int {out} (base={base})")
            elif type(out) is float:
                if (out - base) not in valid_flt_gs:
                    raise AssertionError(f"{what} impossible float {out} (base={base})")
            else:
                raise AssertionError(f"{what} unexpected type {type(out)}: {out!r}")

        def record_err(exc: BaseException) -> None:
            with err_lock:
                errors.append(exc)

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for step in range(n_steps):
                    if tid == 0:
                        if step % 4 == 0:
                            _V16.disable()
                        else:
                            _V16.enable(warmup=1)
                    elif tid == 1:
                        # Fresh non-immortal refcnt==1 int (>2**40) and float objects.
                        if step % 2 == 0:
                            ns["G"] = g_base + step
                        else:
                            ns["G"] = float(step) + 0.25
                    elif tid == 2:
                        # Dynamically attach/clear defaults on a previously compiled plain function.
                        def_fn.__defaults__ = (5,) if (step % 2 == 0) else None
                    elif tid == 3:
                        # Concurrently mutate a sys.modules module dict & sys.modules itself during enable().
                        key = f"dyn_{step % 8}"
                        tmp_ns: dict[str, Any] = {}
                        exec(f"def eph_{step}(x):\n    return x * 2 + {step}\n", tmp_ns)
                        fn = tmp_ns[f"eph_{step}"]
                        race_mod.__dict__[key] = fn
                        if step % 3 == 0:
                            race_mod.__dict__.pop(f"dyn_{(step + 3) % 8}", None)
                        ename = ephem_mod_names[step % len(ephem_mod_names)]
                        if step % 2 == 0:
                            em = types.ModuleType(ename)
                            em.__dict__["f"] = fn
                            sys.modules[ename] = em
                        else:
                            sys.modules.pop(ename, None)
                        res = fn(step)
                        if res != step * 2 + step:
                            raise AssertionError(f"ephem mismatch: {res} != {step * 3}")
                        del fn, tmp_ns
                    else:
                        for _ in range(4):
                            out = hot_fn(step, 2)
                            check_val(out, step + 2 + 15, f"hot_fn({step}, 2)")
                        out_d = def_fn(step, 2)
                        check_val(out_d, step + 2, f"def_fn({step}, 2)")
                        try:
                            out_d1 = def_fn(step)
                        except TypeError:
                            pass
                        else:
                            check_val(out_d1, step + 5, f"def_fn({step})")
                    done_counts[tid] += 1
            except BaseException as exc:  # noqa: BLE001 - capture worker thread failures for main-thread assertion
                record_err(exc)

        try:
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
                self.assertFalse(t.is_alive(), "worker thread deadlocked")
        finally:
            sys.modules.pop(race_mod_name, None)
            for ename in ephem_mod_names:
                sys.modules.pop(ename, None)

        self.assertEqual(errors, [], f"race errors: {errors!r}")
        self.assertEqual(done_counts, [n_steps] * n_threads)
        # Ensure hot_fn actually executed natively under the storm, and def_fn was invalidated.
        self.assertGreater(_V16.inspect(hot_fn)["native_ok_returns"], n_hot_prime)
        # INTENTIONALLY_UNCOMPILABLE: invalidated after __defaults__ mutation storm
        self.assertFalse(_V16.inspect(def_fn)["compiled"])
        gc.collect()

    def test_enable_with_sys_modules_mutation(self) -> None:
        mod_name = "_v16_mod_dict_race"
        mod = types.ModuleType(mod_name)
        mod_ns = mod.__dict__
        exec("def target_add(a, b):\n    return a + b * 3\n", mod_ns)
        sys.modules[mod_name] = mod

        barrier = threading.Barrier(4, timeout=15)
        errors: list[BaseException] = []
        err_lock = threading.Lock()

        def enabler() -> None:
            try:
                barrier.wait()
                for _ in range(60):
                    _V16.enable(warmup=1)
            except BaseException as exc:  # noqa: BLE001 - capture concurrent enable() race failures for join check
                with err_lock:
                    errors.append(exc)

        def mutator(tid: int) -> None:
            try:
                barrier.wait()
                for step in range(120):
                    k = f"fn_{tid}_{step % 12}"
                    ns: dict[str, Any] = {}
                    exec(f"def {k}(x):\n    return x + {step}\n", ns)
                    mod_ns[k] = ns[k]
                    mod_ns.pop(f"fn_{tid}_{(step + 5) % 12}", None)
                    tmp_m = f"_v16_tmp_m_{tid}_{step % 4}"
                    if step % 2 == 0:
                        sys.modules[tmp_m] = types.ModuleType(tmp_m)
                    else:
                        sys.modules.pop(tmp_m, None)
            except BaseException as exc:  # noqa: BLE001 - capture concurrent sys.modules churn failures for join check
                with err_lock:
                    errors.append(exc)

        try:
            threads = [
                threading.Thread(target=enabler),
                threading.Thread(target=enabler),
                threading.Thread(target=mutator, args=(0,)),
                threading.Thread(target=mutator, args=(1,)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
                self.assertFalse(t.is_alive(), "module-dict race thread deadlocked")
            self.assertEqual(errors, [], f"module-dict race errors: {errors!r}")

            _V16.enable(warmup=1)
            target_add = mod_ns["target_add"]
            self.assertEqual(target_add(4, 5), 19)
            self.assertEqual(target_add(7, 2), 13)
            assert_native_witness(self, _V16.inspect(target_add), label="target_add")
        finally:
            sys.modules.pop(mod_name, None)
            for tid in (0, 1):
                for s in range(4):
                    sys.modules.pop(f"_v16_tmp_m_{tid}_{s}", None)

    def test_toggle_watcher_reg_bounded(self) -> None:
        # Probe repeated cold enable/disable cycles with plain compiled functions.
        st0 = _V16.stats() if hasattr(_V16, "stats") else {}
        for cycle in range(200):
            _V16.enable(warmup=1)

            def local_f(x: int, k: int) -> int:
                return x + k

            self.assertEqual(local_f(5, cycle), 5 + cycle)
            if cycle in (0, 199):
                assert_native_witness(self, _V16.inspect(local_f), label=f"local_f_{cycle}")
            _V16.disable()
        _V16.enable(warmup=1)

        def final_f(x: int) -> int:
            return x + 1

        self.assertEqual(final_f(41), 42)
        assert_native_witness(self, _V16.inspect(final_f), label="final_f")
        self.assertTrue(_V16.is_enabled())
        st1 = _V16.stats() if hasattr(_V16, "stats") else {}
        self.assertIsInstance(st0, dict)
        self.assertIsInstance(st1, dict)

    def test_pre_specialized_site_invalidated(self) -> None:
        """Enabling V16 must invalidate pre-specialized CALL_PY_EXACT_ARGS call sites."""
        _V16.disable()
        mod_name = "_v16_pre_spec_site_mod"
        mod = types.ModuleType(mod_name)
        mod_ns = mod.__dict__
        sys.modules[mod_name] = mod
        try:
            exec(
                "def target_a(x, y):\n"
                "    return x + y * 2\n"
                "def target_b(x, y):\n"
                "    return x * 3 - y\n"
                "def caller(x, y, n):\n"
                "    acc = 0\n"
                "    for i in range(n):\n"
                "        acc += target_a(x + i, y) + target_b(x, y + i)\n"
                "    return acc\n",
                mod_ns,
            )
            target_a = mod_ns["target_a"]
            target_b = mod_ns["target_b"]
            caller = mod_ns["caller"]
            # Specialize both call sites in stock CPython before V16 attaches.
            want_pre = caller(3, 4, 30)
            want_post = caller(5, 6, 4)
            exp_pre = sum((3 + i) + 4 * 2 + 3 * 3 - (4 + i) for i in range(30))
            self.assertEqual(
                want_pre, exp_pre, f"warmup caller(3, 4, 30): got={want_pre} want={exp_pre}"
            )
            for name, fn in (("target_a", target_a), ("target_b", target_b)):
                pre = _V16.inspect(fn)
                self.assertEqual(
                    pre["native_ok_returns"], 0, f"pre-enable {name} caller(3, 4, 30): {pre}"
                )

            _V16.enable(warmup=1)
            got = caller(5, 6, 4)
            self.assertEqual(got, want_post, f"post caller(5, 6, 4): got={got} want={want_post}")
            assert_native_witness(
                self, _V16.inspect(target_a), min_calls=2, label="target_a/caller(5, 6, 4)"
            )
            assert_native_witness(
                self, _V16.inspect(target_b), min_calls=2, label="target_b/caller(5, 6, 4)"
            )
        finally:
            sys.modules.pop(mod_name, None)

    def test_single_flight_compiles_once(self) -> None:
        """Eight concurrent threads warming one cold function must allocate only one unit."""
        _V16.enable(warmup=1)
        is_ft = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()
        body = "\n".join(f"    acc = acc + (a ^ {k}) + (b ^ {k + 1})" for k in range(1, 65))
        fbody = "\n".join(f"    acc = acc + a + b + {float(k)}" for k in range(1, 65))
        targets = (
            ("cold_sf_int", f"def cold_sf_int(a, b):\n    acc = 0\n{body}\n    return acc\n", 1, 2),
            (
                "cold_sf_flt",
                f"def cold_sf_flt(a, b):\n    acc = 0.0\n{fbody}\n    return acc\n",
                1.5,
                2.25,
            ),
        )
        for name, src, base_a, base_b in targets:
            ns: dict[str, Any] = {}
            exec(src, ns)
            fn = ns[name]
            ref_ns: dict[str, Any] = {}
            exec(src, ref_ns)
            ref_fn = ref_ns[name]
            with _V16.disabled():
                expected_grid = {(t, i): ref_fn(base_a + t + i, base_b + i) for t in range(8) for i in range(40)}
            s0 = _V16.stats()
            bar = threading.Barrier(8, timeout=15)
            errs: list[BaseException] = []

            def racer(tid: int) -> None:
                try:
                    bar.wait()
                    for i in range(40):
                        got = fn(base_a + tid + i, base_b + i)
                        want = expected_grid[(tid, i)]
                        if got != want:
                            raise AssertionError(
                                f"{name} tid={tid} i={i} args=({base_a + tid + i!r}, {base_b + i!r}) "
                                f"got={got!r} want={want!r}"
                            )
                except BaseException as exc:  # noqa: BLE001 - capture single-flight worker failure for join check
                    errs.append(exc)

            ts = [threading.Thread(target=racer, args=(t,)) for t in range(8)]
            for t in ts:
                t.start()
            for tid_idx, t in enumerate(ts):
                t.join(timeout=30)
                self.assertFalse(t.is_alive(), f"single-flight racer tid={tid_idx} target={name} timed out")
            self.assertEqual(errs, [])
            s1 = _V16.stats()
            self.assertEqual(s1["unit_allocs"] - s0["unit_allocs"], 1, (name, s0, s1))
            sf_info = _V16.inspect(fn)
            self.assertTrue(sf_info["compiled"], (name, sf_info))
            self.assertGreater(sf_info["native_ok_returns"], 0, (name, sf_info))
            self.assertEqual(sf_info["deopt_exits"], 0, (name, sf_info))
            if is_ft:
                self.assertGreaterEqual(
                    sf_info["stock_fallbacks"],
                    1,
                    f"{name}: expected at least 1 contended stock fallback on 3.15t, got {sf_info}",
                )
            self.assertEqual(
                sf_info["native_ok_returns"] + sf_info["stock_fallbacks"] + sf_info["deopt_exits"],
                8 * 40,
                (name, sf_info),
            )
            # Clean post-race sequential native witness window.
            for i in range(4):
                got = fn(base_a + i, base_b + i)
                want = expected_grid[(0, i)]
                self.assertEqual(
                    got,
                    want,
                    f"{name} post-race ({base_a + i!r}, {base_b + i!r}): got={got!r} want={want!r}",
                )
            sf_post = _V16.inspect(fn)
            label = f"{name} post-race inputs=0..3"
            self.assertEqual(
                sf_post["native_ok_returns"] - sf_info["native_ok_returns"],
                4,
                (label, sf_info, sf_post),
            )
            self.assertEqual(
                sf_post["stock_fallbacks"] - sf_info["stock_fallbacks"],
                0,
                (label, sf_info, sf_post),
            )
            self.assertEqual(
                sf_post["deopt_exits"] - sf_info["deopt_exits"],
                0,
                (label, sf_info, sf_post),
            )

    def test_direct_hot_315t_and_toggle(self) -> None:
        """DirectHot256 narrow/wide calls must survive disable/enable on local closures."""
        _V16.enable(warmup=1)

        def narrow(a: int, b: int) -> int:
            return a + b + 5

        def wide(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int) -> int:
            return a + b + c + d + e + f + g + h + i

        for i in range(60):
            got_n = narrow(i, 2)
            self.assertEqual(got_n, i + 7, f"warm enabled=True narrow({i}, 2): got={got_n!r} want={i + 7!r}")
            got_w = wide(i, 1, 2, 3, 4, 5, 6, 7, 8)
            self.assertEqual(
                got_w,
                i + 36,
                f"warm enabled=True wide({i}, 1..8): got={got_w!r} want={i + 36!r}",
            )
        assert_native_witness(self, _V16.inspect(narrow), min_calls=50, label="narrow")
        assert_native_witness(self, _V16.inspect(wide), min_calls=50, label="wide")
        is_ft = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()
        if is_ft:
            dh_pre = _V16.stats()["direct_hot_hits"]
            for i in range(10):
                got_w = wide(i, 1, 2, 3, 4, 5, 6, 7, 8)
                self.assertEqual(
                    got_w,
                    i + 36,
                    f"direct-hot wide({i}, 1..8): got={got_w!r} want={i + 36!r}",
                )
            dh_post = _V16.stats()["direct_hot_hits"]
            self.assertEqual(
                dh_post - dh_pre,
                10,
                f"wide direct_hot_hits delta: pre={dh_pre} post={dh_post} want=10",
            )
        _V16.disable()
        pre_dis = _V16.inspect(narrow)["native_ok_returns"]
        for i in range(10):
            got_n = narrow(i, 2)
            self.assertEqual(
                got_n,
                i + 7,
                f"toggle enabled=False narrow({i}, 2): got={got_n!r} want={i + 7!r}",
            )
        self.assertEqual(_V16.inspect(narrow)["native_ok_returns"], pre_dis)
        _V16.enable(warmup=1)
        for i in range(10):
            got_n = narrow(i, 2)
            self.assertEqual(
                got_n,
                i + 7,
                f"toggle enabled=True narrow({i}, 2): got={got_n!r} want={i + 7!r}",
            )
        self.assertEqual(_V16.inspect(narrow)["native_ok_returns"], pre_dis + 10)

    def test_reentrant_shadow_compile(self) -> None:
        """Clearing a shadow or fuel block inside fallback lets nested calls compile immediately."""
        import builtins

        real_abs = builtins.abs
        _V16.enable(warmup=1)
        for case, initial_fuel, restore_fuel, want_nat, want_fb in (
            ("shadow", None, False, 1, 1),
            ("fuel_still_blocked", 0, False, 0, 2),
            ("fuel_restored", 0, True, 1, 1),
        ):
            ns: dict[str, Any] = {}
            exec("def f(x):\n    return abs(x) + 1\n", ns)
            f = ns["f"]
            restored = [False]
            nested: dict[str, Any] = {}

            def spy_abs(
                v: int,
                _f: Any = f,
                _restored: list[bool] = restored,
                _nested: dict[str, Any] = nested,
                _restore_fuel: bool = restore_fuel,
            ) -> int:
                if not _restored[0]:
                    _restored[0] = True
                    builtins.abs = real_abs
                    if _restore_fuel:
                        _V16.debug.set_compile_fuel(None)
                    _nested["val"] = _f(-7)
                    _nested["info"] = _V16.inspect(_f)
                return real_abs(v)

            _V16.debug.set_compile_fuel(initial_fuel)
            builtins.abs = spy_abs
            try:
                outer = f(-7)
            finally:
                builtins.abs = real_abs
                _V16.debug.set_compile_fuel(None)
            with self.subTest(case=case):
                self.assertTrue(restored[0], f"{case}: spy_abs never executed")
                self.assertEqual(outer, 8, f"{case} outer f(-7): got={outer!r} want=8")
                self.assertEqual(nested.get("val"), 8, f"{case} nested f(-7): got={nested.get('val')!r} want=8")
                inner_info = nested["info"]
                self.assertEqual(inner_info["native_ok_returns"], want_nat, f"{case}: {inner_info}")
                self.assertEqual(inner_info["stock_fallbacks"], want_fb, f"{case}: {inner_info}")
                self.assertEqual(inner_info["deopt_exits"], 0, f"{case}: {inner_info}")

    def test_mon_toggle_race_315t(self) -> None:
        """Concurrent sys.monitoring PY_START toggles must never crash, bypass, or miss recovery."""
        mon = sys.monitoring
        tid = mon.OPTIMIZER_ID
        _V16.enable(warmup=1)

        def target(x: int) -> int:
            return x * 3 + 1

        for i in range(10):
            got = target(i)
            self.assertEqual(got, i * 3 + 1, f"warmup target({i}): got={got!r} want={i * 3 + 1!r}")
        assert_native_witness(self, _V16.inspect(target), min_calls=5, label="mon_target")
        bar = threading.Barrier(5, timeout=15)
        errs: list[BaseException] = []

        def worker() -> None:
            try:
                bar.wait()
                for i in range(400):
                    got = target(i)
                    want = i * 3 + 1
                    if got != want:
                        raise AssertionError(f"race target({i}): got={got!r} want={want!r}")
            except BaseException as exc:  # noqa: BLE001 - capture monitoring race worker failure for join check
                errs.append(exc)

        def toggler() -> None:
            try:
                bar.wait()
                for _ in range(30):
                    mon.use_tool_id(tid, "v16_race_probe")
                    try:
                        mon.set_events(tid, mon.events.PY_START)
                        mon.set_events(tid, 0)
                    finally:
                        mon.free_tool_id(tid)
            except BaseException as exc:  # noqa: BLE001 - capture monitoring toggler failure for join check
                errs.append(exc)

        ts = [threading.Thread(target=worker) for _ in range(4)] + [threading.Thread(target=toggler)]
        for t in ts:
            t.start()
        for idx, t in enumerate(ts):
            role = "worker" if idx < 4 else "toggler"
            t.join(timeout=30)
            self.assertFalse(t.is_alive(), f"mon_toggle stress {role} idx={idx} timed out")
        self.assertEqual(errs, [])
        # Synchronized PY_START witness on a warmed worker's TLS cache and same-worker recovery.
        seen_codes: list[Any] = []
        worker_warmed = threading.Event()
        mon_on = threading.Event()
        worker_mon_done = threading.Event()
        mon_off = threading.Event()
        sync_obs: dict[str, Any] = {}
        sync_errs: list[BaseException] = []

        def mon_cb(code: Any, _offset: int) -> None:
            if code is target.__code__:
                seen_codes.append(code)

        def sync_worker() -> None:
            try:
                for i in range(10):
                    got = target(i)
                    want = i * 3 + 1
                    if got != want:
                        raise AssertionError(f"sync warmup target({i}): got={got!r} want={want!r}")
                worker_warmed.set()
                if not mon_on.wait(timeout=15):
                    raise AssertionError("timed out waiting for PY_START activation")
                pre_mon = _V16.inspect(target)
                got = target(7)
                post_mon = _V16.inspect(target)
                if got != 22:
                    raise AssertionError(f"mon active target(7): got={got!r} want=22")
                sync_obs["mon"] = (pre_mon, post_mon)
                worker_mon_done.set()
                if not mon_off.wait(timeout=15):
                    raise AssertionError("timed out waiting for PY_START teardown")
                pre_rec = _V16.inspect(target)
                for i in range(10):
                    got = target(i)
                    want = i * 3 + 1
                    if got != want:
                        raise AssertionError(f"sync recovery target({i}): got={got!r} want={want!r}")
                post_rec = _V16.inspect(target)
                sync_obs["rec"] = (pre_rec, post_rec)
            except BaseException as exc:  # noqa: BLE001 - capture synchronized monitoring worker failure
                sync_errs.append(exc)
                worker_warmed.set()
                worker_mon_done.set()

        wt = threading.Thread(target=sync_worker)
        wt.start()
        try:
            self.assertTrue(worker_warmed.wait(timeout=15), "sync worker failed to warm")
            mon.use_tool_id(tid, "v16_py_start_probe")
            try:
                mon.register_callback(tid, mon.events.PY_START, mon_cb)
                mon.set_events(tid, mon.events.PY_START)
                mon_on.set()
                self.assertTrue(worker_mon_done.wait(timeout=15), "sync worker failed during PY_START")
            finally:
                mon.set_events(tid, 0)
                mon.register_callback(tid, mon.events.PY_START, None)
                mon.free_tool_id(tid)
            mon_off.set()
        finally:
            mon_on.set()
            mon_off.set()
            wt.join(timeout=30)
            self.assertFalse(wt.is_alive(), "mon_toggle sync_worker PY_START/recovery timed out")
        self.assertEqual(sync_errs, [])
        self.assertIn(target.__code__, seen_codes, "cached worker bypassed PY_START callback")
        pre_mon, post_mon = sync_obs["mon"]
        self.assertEqual(post_mon["native_ok_returns"] - pre_mon["native_ok_returns"], 0, (pre_mon, post_mon))
        self.assertEqual(post_mon["stock_fallbacks"] - pre_mon["stock_fallbacks"], 1, (pre_mon, post_mon))
        self.assertEqual(post_mon["deopt_exits"] - pre_mon["deopt_exits"], 0, (pre_mon, post_mon))
        pre_rec, post_rec = sync_obs["rec"]
        self.assertEqual(post_rec["native_ok_returns"] - pre_rec["native_ok_returns"], 10, (pre_rec, post_rec))
        self.assertEqual(post_rec["stock_fallbacks"] - pre_rec["stock_fallbacks"], 0, (pre_rec, post_rec))
        self.assertEqual(post_rec["deopt_exits"] - pre_rec["deopt_exits"], 0, (pre_rec, post_rec))
        pre = _V16.inspect(target)["native_ok_returns"]
        for i in range(10):
            got = target(i)
            self.assertEqual(got, i * 3 + 1, f"main recovery target({i}): got={got!r} want={i * 3 + 1!r}")
        self.assertEqual(_V16.inspect(target)["native_ok_returns"], pre + 10)

    def test_hot_global_builtin_race_315t(self) -> None:
        """Hot global/builtin reads on 3.15t must never lag behind an observed write."""
        import builtins

        bname = "_v16_race_rate"
        is_ft = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()
        _V16.enable(warmup=1)
        try:
            for mode in ("global", "builtin", "shadow"):
                setattr(builtins, bname, 2)
                ns: dict[str, Any] = {} if mode != "global" else {bname: 2}
                exec(f"def mul(x):\n    return x * {bname}\n", ns)
                mul = ns["mul"]
                # Warm DirectHot256 slot with verified native witness before concurrent mutation.
                for i in range(60):
                    got = mul(i)
                    self.assertEqual(
                        got, i * 2, f"initial warmup mode={mode} i={i}: got={got!r} want={i * 2!r}"
                    )
                assert_native_witness(self, _V16.inspect(mul), min_calls=50, label=f"mul_{mode}")
                for rnd in range(40):
                    if mode == "global":
                        ns[bname] = 2
                    elif mode == "builtin":
                        setattr(builtins, bname, 2)
                    else:
                        ns.pop(bname, None)
                        setattr(builtins, bname, 2)
                    for i in range(8):
                        got = mul(i)
                        self.assertEqual(
                            got,
                            i * 2,
                            f"round reset mode={mode} rnd={rnd} i={i}: got={got!r} want={i * 2!r}",
                        )
                    dh_pre = _V16.stats()["direct_hot_hits"]
                    warm_bar = threading.Barrier(5, timeout=15)
                    bar = threading.Barrier(5, timeout=15)
                    written = threading.Event()
                    errs: list[BaseException] = []

                    def reader() -> None:
                        try:
                            # Populate this thread's own TLS DirectHot256 slot before the write.
                            for k in range(4):
                                got = mul(k)
                                want = k * 2
                                if got != want:
                                    raise AssertionError(
                                        f"reader warmup mode={mode} rnd={rnd} k={k}: got={got!r} want={want!r}"
                                    )
                            warm_bar.wait()
                            bar.wait()
                            for j in range(120):
                                was_written = written.is_set()
                                if mode == "global":
                                    saw_new = ns[bname] == 5
                                elif mode == "builtin":
                                    saw_new = getattr(builtins, bname) == 5
                                else:
                                    saw_new = ns.get(bname) == 5
                                got = mul(3)
                                if saw_new and got != 15:
                                    raise AssertionError(
                                        f"stale mode={mode} rnd={rnd} j={j} arg=3: saw 5 got={got!r} want=15"
                                    )
                                if got not in (6, 15):
                                    raise AssertionError(
                                        f"bad value mode={mode} rnd={rnd} j={j} arg=3: got={got!r}"
                                    )
                                if was_written and got != 15:
                                    raise AssertionError(
                                        f"post-write stale mode={mode} rnd={rnd} j={j} arg=3: got={got!r} want=15"
                                    )
                        except BaseException as exc:  # noqa: BLE001 - capture hot-read race failure for join check
                            errs.append(exc)

                    def writer() -> None:
                        try:
                            warm_bar.wait()
                            if is_ft:
                                dh_now = _V16.stats()["direct_hot_hits"]
                                if dh_now - dh_pre <= 0:
                                    raise AssertionError(
                                        f"no direct hot_exec_315t hits pre-write mode={mode} rnd={rnd}: "
                                        f"dh_pre={dh_pre} dh_now={dh_now}"
                                    )
                            bar.wait()
                            if mode == "global":
                                ns[bname] = 5
                            elif mode == "builtin":
                                setattr(builtins, bname, 5)
                            else:
                                ns[bname] = 5
                            written.set()
                        except BaseException as exc:  # noqa: BLE001 - capture hot-write race failure for join check
                            errs.append(exc)

                    ts = [threading.Thread(target=reader) for _ in range(4)] + [
                        threading.Thread(target=writer)
                    ]
                    for t in ts:
                        t.start()
                    for idx, t in enumerate(ts):
                        role = "reader" if idx < 4 else "writer"
                        t.join(timeout=30)
                        self.assertFalse(
                            t.is_alive(),
                            f"hot_global_builtin {role} idx={idx} mode={mode} rnd={rnd} timed out",
                        )
                    self.assertEqual(errs, [])
                    got_post = mul(4)
                    self.assertEqual(
                        got_post,
                        20,
                        f"post-write check mode={mode} rnd={rnd} arg=4: got={got_post!r} want=20",
                    )
        finally:
            if hasattr(builtins, bname):
                delattr(builtins, bname)

    def test_loop_global_refused_315t(self) -> None:
        """Mutable loop globals are refused on 3.15t so concurrent updates make progress."""
        is_ft = not getattr(sys, "_is_gil_enabled", lambda: True)()
        _V16.enable(warmup=1)
        ns: dict[str, Any] = {"BIAS": 2, "STOP": 0}
        exec(
            "def sum_bias(n):\n"
            "    acc = 0\n"
            "    for _ in range(n):\n"
            "        acc += BIAS\n"
            "    return acc\n"
            "def spin_stop():\n"
            "    n = 0\n"
            "    while STOP == 0:\n"
            "        n += 1\n"
            "    return n\n",
            ns,
        )
        sum_bias, spin_stop = ns["sum_bias"], ns["spin_stop"]
        for _ in range(3):
            self.assertEqual(sum_bias(5), 10)
        sb_info = _V16.inspect(sum_bias)
        if is_ft:
            self.assertIs(
                sb_info["compiled"],
                False,
                f"3.15t loop baked mutable global BIAS: {sb_info}",
            )
            # Warm spin_stop with STOP=1 first (would bake STOP==1 if F5 regressed).
            ns["STOP"] = 1
            for _ in range(3):
                self.assertEqual(spin_stop(), 0)
            st_info = _V16.inspect(spin_stop)
            self.assertIs(
                st_info["compiled"],
                False,
                f"3.15t loop baked mutable global STOP: {st_info}",
            )
            # Deterministic Barrier rendezvous: writer flips STOP after reader starts.
            ns["STOP"] = 0
            bar = threading.Barrier(2)
            done = threading.Event()
            res: list[int] = []

            def reader() -> None:
                bar.wait()
                res.append(spin_stop())
                done.set()

            rt = threading.Thread(target=reader)
            rt.start()
            bar.wait()
            ns["STOP"] = 1
            self.assertTrue(done.wait(timeout=2.0), "spin_stop missed STOP=1 update on 3.15t")
            rt.join(timeout=2.0)
            self.assertFalse(rt.is_alive(), "spin_stop reader thread still alive")
            self.assertEqual(len(res), 1)
        else:
            assert_native_witness(self, sb_info, min_calls=1, label="gil_sum_bias")
            ns["BIAS"] = 7
            self.assertEqual(sum_bias(5), 35)

    def test_watcher_fault_publish_race(self) -> None:
        """Call admitted before a watcher fault cannot poison post-fault hot cache during verify."""
        import subprocess
        import textwrap

        is_ft = not getattr(sys, "_is_gil_enabled", lambda: True)()
        # Fault-free verify() hot hits continue crediting native execution on both ABIs.
        _V16.enable(warmup=1)
        ns: dict[str, Any] = {"G": 10}
        exec("def gv(x): return x + G\n", ns)
        gv = ns["gv"]
        self.assertEqual(gv(5), 15)
        self.assertEqual(gv(5), 15)
        tok = _V16._v16._begin_verify(gv)
        self.assertNotEqual(tok, 0, f"expected nonzero verify token, got {tok!r}")
        try:
            pre_v = _V16.inspect(gv)
            self.assertEqual(pre_v["stock_fallbacks"], 0, pre_v)
            self.assertEqual(pre_v["deopt_exits"], 0, pre_v)
            dh_pre = _V16.stats()["direct_hot_hits"] if is_ft else 0
            r1 = gv(5)
            r2 = gv(5)
            dh_post = _V16.stats()["direct_hot_hits"] if is_ft else 0
            self.assertEqual((r1, r2), (15, 15))
            post_v = _V16.inspect(gv)
            self.assertGreaterEqual(post_v["native_ok_returns"], pre_v["native_ok_returns"] + 2)
            self.assertEqual(post_v["stock_fallbacks"], 0, post_v)
            self.assertEqual(post_v["deopt_exits"], 0, post_v)
            if is_ft:
                self.assertEqual(
                    dh_post,
                    dh_pre + 2,
                    f"verify direct_hot_hits: pre={dh_pre} post={dh_post} want=+2",
                )
        finally:
            _V16._v16._end_verify(gv, tok)

        if not is_ft:
            return

        script = textwrap.dedent("""
            import importlib, sys, threading, time
            def expect_eq(actual, expected, op):
                if actual != expected:
                    raise AssertionError(f"{op}: expected={expected!r} actual={actual!r}")
            v16 = importlib.import_module(sys.argv[1])
            v16.enable(warmup=1)
            ns = {"G": 10}
            exec("def g(x): return x + G\\n", ns)
            g = ns["g"]
            expect_eq(g(5), 15, "warmup #1")
            expect_eq(g(5), 15, "warmup #2")
            tok = v16._v16._begin_verify(g)
            if not tok:
                raise AssertionError(f"expected nonzero verify token, got {tok!r}")
            try:
                pre_v = v16.inspect(g)
                if pre_v["native_ok_returns"] < 1:
                    raise AssertionError(f"warmup native_ok_returns pre_v={pre_v!r}")
                expect_eq(pre_v["stock_fallbacks"], 0, f"warmup stock_fallbacks pre_v={pre_v!r}")
                expect_eq(pre_v["deopt_exits"], 0, f"warmup deopt_exits pre_v={pre_v!r}")
                # Isolate repeated g(5) calls while tok is live and require direct_hot_hits += 2.
                dh_pre = v16.stats()["direct_hot_hits"]
                r1 = g(5)
                r2 = g(5)
                dh_post = v16.stats()["direct_hot_hits"]
                expect_eq((r1, r2), (15, 15), "verify hot hits")
                expect_eq(dh_post, dh_pre + 2, f"verify direct_hot_hits pre={dh_pre} post={dh_post}")
                pre = v16.inspect(g)
                if pre["native_ok_returns"] < pre_v["native_ok_returns"] + 2:
                    raise AssertionError(f"verify native_ok missed: pre_v={pre_v!r} pre={pre!r}")
                expect_eq(pre["stock_fallbacks"], 0, f"verify stock_fallbacks pre={pre!r}")
                expect_eq(pre["deopt_exits"], 0, f"verify deopt_exits pre={pre!r}")
                expect_eq(pre["active"], True, f"pre active={pre!r}")

                v16._v16._test_arm_watcher_panic(1)
                v16._v16._test_watcher_gate_hook(1, g)
                out = []
                def worker():
                    # Fresh thread has an empty _Thread_local hot cache so call #1 enters dispatch_slow.
                    out.append(g(5))
                    out.append(g(5))
                t = threading.Thread(target=worker)
                t.start()
                deadline = time.monotonic() + 2.0
                while v16._v16._test_watcher_gate_hook(2) != 2 and time.monotonic() < deadline:
                    time.sleep(0.001)
                expect_eq(v16._v16._test_watcher_gate_hook(2), 2, "worker paused past watcher gate")
                try:
                    ns["G"] = 99
                finally:
                    v16._v16._test_watcher_gate_hook(3)
                t.join(timeout=5.0)
                expect_eq(t.is_alive(), False, "worker hung")
                expect_eq(out, [104, 104], f"worker post-fault results={out!r}")
                expect_eq(g(5), 104, "main post-fault g(5)")
                expect_eq(v16.is_enabled(), False, "is_enabled after watcher panic")
                post = v16.inspect(g)
                expect_eq(post["active"], False, f"post active={post!r}")
                expect_eq(post["native_ok_returns"], pre["native_ok_returns"], f"post native_ok={post!r}")
                expect_eq(post["stock_fallbacks"], 0, f"post stock_fallbacks={post!r}")
                expect_eq(post["deopt_exits"], 0, f"post deopt_exits={post!r}")
            finally:
                v16._v16._end_verify(g, tok)
        """)
        proc = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"watcher fault publish race stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )


if __name__ == "__main__":
    unittest.main()
