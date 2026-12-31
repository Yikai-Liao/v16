# SPDX-License-Identifier: MIT
"""Live CPython 3.15 integration tests for Rust Slice 1B (`v16._v16`)."""

from __future__ import annotations

import gc
import math
import pathlib
import struct
import subprocess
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


class TestM2ACollectorReturnClosure(unittest.TestCase):
    def setUp(self) -> None:
        _v16.enable(warmup=1)

    def tearDown(self) -> None:
        _v16.disable()

    def test_staticmethod_and_uninit_module(self) -> None:
        _v16.disable()
        module_name = "_v16_m2a_heap_mod"
        uninitialized_name = "_v16_m2a_uninitialized"
        module = types.ModuleType(module_name)
        uninitialized = types.ModuleType.__new__(types.ModuleType)

        class Heap:
            def plain(x):
                return x + 1

            @staticmethod
            def twice(x):
                return x * 2

        module.Heap = Heap
        sys.modules[module_name] = module
        sys.modules[uninitialized_name] = uninitialized
        try:
            _v16.enable(warmup=1)
            for _ in range(8):
                self.assertEqual(Heap.twice(9), 18)
                self.assertEqual(Heap.plain(9), 10)
            assert_native_witness(self, v16.inspect(Heap.twice), label="Heap.twice")
            plain_info = v16.inspect(Heap.plain)
            self.assertIs(plain_info["compiled"], False, f"Heap.plain should not be swept: {plain_info}")
            self.assertIs(plain_info["vectorcall_bound"], False, f"Heap.plain should stay unbound: {plain_info}")
            compiled_plain = _v16.compile(Heap.plain)
            self.assertTrue(compiled_plain, f"_v16.compile(Heap.plain) returned {compiled_plain!r}, inspect={v16.inspect(Heap.plain)}")
            plain_out = _v16.call(Heap.plain, 9)
            self.assertEqual(plain_out, 10, f"_v16.call(Heap.plain, 9)={plain_out!r} != 10")
            assert_native_witness(self, v16.inspect(Heap.plain), label="Heap.plain")
        finally:
            sys.modules.pop(module_name, None)
            sys.modules.pop(uninitialized_name, None)

    def test_closure_code_sharing_live_cells(self) -> None:
        if not getattr(sys, "_is_gil_enabled", lambda: True)():
            f, set_value = (lambda value: (lambda x: x + value, lambda new: None))(3)
            self.assertEqual(f(7), 10)
            self.assertEqual(f(8), 11)
            info = v16.inspect(f)
            self.assertIs(info["compiled"], False)
            self.assertIs(info["vectorcall_bound"], False)
            self.assertEqual(info["native_ok_returns"], 0)
            self.assertEqual(info["stock_fallbacks"], 0)
            self.assertEqual(info["deopt_exits"], 0)
            return

        def make_adder(value):
            def add(x):
                return x + value

            def set_value(new_value):
                nonlocal value
                value = new_value

            return add, set_value

        before = v16.stats()["unit_allocs"]
        for i in range(40):
            f, set_value = make_adder(i)
            for _ in range(4):
                self.assertEqual(f(7), i + 7)
            set_value(i + 100)
            for _ in range(4):
                self.assertEqual(f(7), i + 107)
            assert_native_witness(self, v16.inspect(f), min_calls=8, label=f"adder_{i}")
        self.assertLessEqual(v16.stats()["unit_allocs"] - before, 2)

        native_before = v16.inspect(f)["native_ok_returns"]
        with v16.disabled():
            set_value(-20)
            self.assertEqual(f(7), -13)
        self.assertEqual(v16.inspect(f)["native_ok_returns"], native_before)
        self.assertEqual(f(7), -13)
        self.assertGreater(v16.inspect(f)["native_ok_returns"], native_before)
        assert_native_witness(self, v16.inspect(f), min_calls=9, label="adder_resumed")

    def test_return_and_tuple_unpack_witnesses(self) -> None:
        def none_fn(x):
            return None
        def empty_fn(x):
            return ()
        def one_fn(x):
            return (x + 1,)
        def swap(n):
            a, b = 1, 2
            while n:
                a, b = b, a
                n -= 1
            return a, b
        def const_unpack(x):
            a, b = (3, 4)
            return a + b + x

        for _ in range(10):
            self.assertIsNone(none_fn(0))
            self.assertEqual(empty_fn(0), ())
            self.assertEqual(one_fn(10), (11,))
            self.assertEqual(swap(3), (2, 1))
            self.assertEqual(const_unpack(1), 8)
        for fn in (none_fn, empty_fn, one_fn, swap, const_unpack):
            assert_native_witness(self, v16.inspect(fn), label=fn.__name__)

    def test_load_deref_mutations_and_rejections(self) -> None:
        def make_int():
            x = 10
            def f(y):
                return x + y
            def set_x(value):
                nonlocal x
                x = value
            return f, set_x
        def make_float():
            x = 1.5
            def f(y):
                return x + y
            def set_x(value):
                nonlocal x
                x = value
            return f, set_x
        int_fn, set_int = make_int()
        float_fn, set_float = make_float()
        def make_loop(x):
            def f(n):
                total = 0
                for i in range(n):
                    total += x + i
                return total
            return f
        loop_fn = make_loop(3)

        def make_wide():
            a, b, c, d, e = 1, 2, 3, 4, 5
            def f(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9,
                  a10, a11, a12, a13, a14, a15, a16, a17, a18, a19,
                  a20, a21, a22, a23, a24, a25, a26, a27, a28, a29):
                return (a + b + c + d + e + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9
                        + a10 + a11 + a12 + a13 + a14 + a15 + a16 + a17 + a18 + a19
                        + a20 + a21 + a22 + a23 + a24 + a25 + a26 + a27 + a28 + a29)
            def set_a(value):
                nonlocal a
                a = value
            return f, set_a
        wide_fn, set_wide_a = make_wide()
        wide_args = tuple(range(30))
        wide_expected = 15 + sum(wide_args)
        for _ in range(8):
            self.assertEqual(int_fn(2), 12)
            self.assertEqual(float_fn(2.0), 3.5)
            self.assertEqual(loop_fn(5), 25)
            self.assertEqual(wide_fn(*wide_args), wide_expected)
        set_int(20)
        set_float(2.5)
        set_wide_a(10)
        wide_expected += 9
        self.assertEqual(int_fn(2), 22)
        self.assertEqual(float_fn(2.0), 4.5)
        self.assertEqual(wide_fn(*wide_args), wide_expected)
        if getattr(sys, "_is_gil_enabled", lambda: True)():
            for fn in (int_fn, float_fn, loop_fn, wide_fn):
                label = "wide_closure" if fn is wide_fn else fn.__name__
                assert_native_witness(self, v16.inspect(fn), label=label)
            report = v16.verify(wide_fn, wide_args)
            self.assertGreater(report["x86_64_bytes"], 0)
            self.assertGreater(report["arm64_bytes"], 0)
        else:
            for fn in (int_fn, float_fn, loop_fn, wide_fn):
                info = v16.inspect(fn)
                self.assertIs(info["compiled"], False)
                self.assertEqual(info["native_ok_returns"], 0)
                self.assertIs(info["vectorcall_bound"], False)
                self.assertEqual(info["stock_fallbacks"], 0)
                self.assertEqual(info["deopt_exits"], 0)

        def unbound_factory():
            if False:
                x = 1
            def f(y):
                return x + y
            return f
        unbound = unbound_factory()
        with self.assertRaises(NameError) as caught:
            unbound(1)
        self.assertEqual(str(caught.exception), "cannot access free variable 'x' where it is not associated with a value in enclosing scope")
        unbound_dry = v16.debug.dry_run(unbound)
        self.assertFalse(unbound_dry["ok"], f"unbound closure dry_run unexpectedly succeeded: {unbound_dry}")

        def string_factory():
            x = "safe"
            def f(y):
                return x
            return f
        string_fn = string_factory()
        self.assertEqual(string_fn(0), "safe")
        string_dry = v16.debug.dry_run(string_fn)
        self.assertFalse(string_dry["ok"], f"string closure dry_run unexpectedly succeeded: {string_dry}")

    def test_tuple_forward_nan_identity(self) -> None:
        def wrap(x):
            return (x,)

        def dup(x):
            return (x, x)

        def computed(x):
            return (x + 1.0,)

        def mixed(x):
            return (x, x + 1.0)

        def branch_f64(x, flag):
            y = x if flag else x + 1.0
            return (y,)

        def branch_int(x, flag):
            y = x if flag else x + 1
            return (y,)

        def branch_ret_int(x, flag):
            if flag:
                return (x,)
            return (x + 1,)

        def make_wrap(val):
            def f():
                return (val,)
            return f

        def make_pair(val):
            def f(y):
                return (val, y)
            return f

        def make_scalar(val):
            def f():
                return val
            return f

        def make_cond_scalar(val):
            def f(flag):
                return val if flag else val + 1
            return f

        gil = getattr(sys, "_is_gil_enabled", lambda: True)()
        nan_a = float("nan")
        nan_b = float("nan")
        big_i = 1000003
        big_f = 123456.75
        wrap_nan_closure = make_wrap(nan_a)
        pair_nan_closure = make_pair(nan_a)
        scalar_int_closure = make_scalar(big_i)
        scalar_f64_closure = make_scalar(big_f)
        scalar_nan_closure = make_scalar(nan_a)
        cond_int_closure = make_cond_scalar(big_i)

        tuple_cases = [
            ("wrap_nan", wrap, (nan_a,), [nan_a], True),
            ("wrap_int", wrap, (big_i,), [big_i], True),
            ("dup_nan", dup, (nan_a,), [nan_a, nan_a], True),
            ("mixed_nan", mixed, (nan_a,), [nan_a, None], True),
            ("branch_f64_true", branch_f64, (nan_a, 1), [nan_a], True),
            ("branch_f64_false", branch_f64, (nan_a, 0), [nan_a], True),
            ("branch_int_true", branch_int, (big_i, 1), [big_i], True),
            ("branch_int_false", branch_int, (big_i, 0), [big_i], True),
            ("branch_ret_int_true", branch_ret_int, (big_i, 1), [big_i], True),
            ("branch_ret_int_false", branch_ret_int, (big_i, 0), [big_i], True),
            ("closure_wrap_nan", wrap_nan_closure, (), [nan_a], gil),
            ("closure_pair_nan", pair_nan_closure, (nan_b,), [nan_a, nan_b], gil),
        ]
        for label, fn, args, refs, expect_native in tuple_cases:
            live_objs = [o for o in refs if o is not None]
            with v16.disabled():
                base_rc = [sys.getrefcount(o) for o in live_objs]
                exp = fn(*args)
                exp_rc_delta = [sys.getrefcount(o) - b for o, b in zip(live_objs, base_rc)]
                exp_ids = [elem is ref for elem, ref in zip(exp, refs) if ref is not None]
                exp_eq = [elem == ref for elem, ref in zip(exp, refs) if ref is not None]
                exp_tup_eq = exp == tuple(refs) if all(r is not None for r in refs) else None
                exp_vals = exp
                del exp
            for call_idx in range(4):
                before_rc = [sys.getrefcount(o) for o in live_objs]
                got = fn(*args)
                got_rc_delta = [sys.getrefcount(o) - b for o, b in zip(live_objs, before_rc)]
                got_ids = [elem is ref for elem, ref in zip(got, refs) if ref is not None]
                got_eq = [elem == ref for elem, ref in zip(got, refs) if ref is not None]
                ctx = f"{label}[call#{call_idx}] args={args!r} exp={exp_vals!r} got={got!r}"
                self.assertEqual(len(got), len(exp_vals), f"{ctx}: length mismatch")
                self.assertEqual(got_rc_delta, exp_rc_delta, f"{ctx}: refcount delta mismatch")
                self.assertEqual(got_ids, exp_ids, f"{ctx}: element identity mismatch")
                self.assertEqual(got_eq, exp_eq, f"{ctx}: element equality mismatch")
                for e_v, g_v in zip(exp_vals, got):
                    if e_v == e_v:
                        self.assertEqual(g_v, e_v, f"{ctx}: value mismatch")
                    else:
                        self.assertNotEqual(g_v, g_v, f"{ctx}: expected NaN")
                if exp_tup_eq is not None:
                    self.assertEqual(got == tuple(refs), exp_tup_eq, f"{ctx}: tuple eq mismatch")
                del got
            if expect_native:
                assert_native_witness(self, v16.inspect(fn), min_calls=4, label=label)

        scalar_cases = [
            ("scalar_closure_int", scalar_int_closure, (), big_i, gil),
            ("scalar_closure_f64", scalar_f64_closure, (), big_f, gil),
            ("scalar_closure_nan", scalar_nan_closure, (), nan_a, gil),
            ("cond_closure_int_true", cond_int_closure, (1,), big_i, gil),
            ("cond_closure_int_false", cond_int_closure, (0,), big_i, gil),
        ]
        for label, fn, args, captured, expect_native in scalar_cases:
            with v16.disabled():
                base_rc = sys.getrefcount(captured)
                exp = fn(*args)
                exp_rc_delta = sys.getrefcount(captured) - base_rc
                exp_is = exp is captured
                exp_val = exp
                del exp
            for call_idx in range(4):
                before_rc = sys.getrefcount(captured)
                got = fn(*args)
                got_rc_delta = sys.getrefcount(captured) - before_rc
                got_is = got is captured
                ctx = f"{label}[call#{call_idx}] args={args!r} exp={exp_val!r} got={got!r}"
                self.assertEqual(got_rc_delta, exp_rc_delta, f"{ctx}: refcount delta mismatch")
                self.assertEqual(got_is, exp_is, f"{ctx}: object identity mismatch")
                if exp_val == exp_val:
                    self.assertEqual(got, exp_val, f"{ctx}: value mismatch")
                else:
                    self.assertNotEqual(got, got, f"{ctx}: expected NaN")
                del got
            if expect_native:
                assert_native_witness(self, v16.inspect(fn), min_calls=4, label=label)

        for _ in range(4):
            self.assertEqual(computed(2.5), (3.5,))
        assert_native_witness(self, v16.inspect(computed), min_calls=4, label="computed_one_tuple")

    def test_return_identity_class_detector(self) -> None:
        gil = getattr(sys, "_is_gil_enabled", lambda: True)()
        nan_a = float("nan")
        big_i = 1000003
        big_f = 123456.75

        # 1. Escaping constant tuples preserve exact tuple and element identities.
        def const_one():
            return (1.25,)

        def const_pair():
            return (1.25, 2.5)

        for label, fn in (("const_one", const_one), ("const_pair", const_pair)):
            with v16.disabled():
                e1, e2 = fn(), fn()
                exp_same_tup = e1 is e2
                exp_same_elems = [a is b for a, b in zip(e1, e2)]
            for call_idx in range(6):
                g1, g2 = fn(), fn()
                ctx = f"{label}[call#{call_idx}] g1={g1!r} g2={g2!r}"
                self.assertEqual(g1, e1, f"{ctx}: value mismatch vs {e1!r}")
                self.assertEqual(g1 is g2, exp_same_tup, f"{ctx}: tuple identity mismatch")
                self.assertEqual(
                    [a is b for a, b in zip(g1, g2)],
                    exp_same_elems,
                    f"{ctx}: element identity mismatch",
                )

        # 2. Repeated computed values in closure tuples preserve element aliasing.
        def make_alias(val):
            def f():
                y = val + 1.0
                return (y, y)
            return f

        def make_alias_int(val):
            def f():
                y = val + 1000000
                return (y, y)
            return f

        alias_cases = [
            ("alias_f64", make_alias(big_f), gil),
            ("alias_nan", make_alias(nan_a), gil),
            ("alias_int", make_alias_int(big_i), gil),
        ]
        for label, fn, expect_native in alias_cases:
            with v16.disabled():
                exp = fn()
                exp_alias = exp[0] is exp[1]
                exp_eq = exp == (exp[0], exp[0])
            for call_idx in range(6):
                got = fn()
                ctx = f"{label}[call#{call_idx}] exp={exp!r} got={got!r}"
                self.assertEqual(got[0] is got[1], exp_alias, f"{ctx}: computed alias identity mismatch")
                self.assertEqual(got == (got[0], got[0]), exp_eq, f"{ctx}: aliased tuple eq mismatch")
            if expect_native:
                assert_native_witness(self, v16.inspect(fn), min_calls=6, label=label)

        # 3. Swept heap @staticmethod scalar identity and conditional forwarding.
        mod_name = "v16_identity_sweep_mod"
        mod = types.ModuleType(mod_name)
        with v16.disabled():
            class IdentityHeap:
                @staticmethod
                def ident(x):
                    return x

                @staticmethod
                def pick(x, flag):
                    return x if flag else x + 1

            mod.IdentityHeap = IdentityHeap
            sys.modules[mod_name] = mod
        try:
            _v16.enable(warmup=1)
            sweep_cases = [
                ("static_ident_int", IdentityHeap.ident, (big_i,), big_i),
                ("static_ident_f64", IdentityHeap.ident, (big_f,), big_f),
                ("static_ident_nan", IdentityHeap.ident, (nan_a,), nan_a),
                ("static_pick_int_t", IdentityHeap.pick, (big_i, 1), big_i),
                ("static_pick_int_f", IdentityHeap.pick, (big_i, 0), big_i),
                ("static_pick_nan_t", IdentityHeap.pick, (nan_a, 1), nan_a),
            ]
            for label, fn, args, obj in sweep_cases:
                with v16.disabled():
                    b0 = sys.getrefcount(obj)
                    exp = fn(*args)
                    exp_rc = sys.getrefcount(obj) - b0
                    exp_is = exp is obj
                    del exp
                for call_idx in range(6):
                    b1 = sys.getrefcount(obj)
                    got = fn(*args)
                    got_rc = sys.getrefcount(obj) - b1
                    ctx = f"{label}[call#{call_idx}] args={args!r} got={got!r}"
                    self.assertEqual(got_rc, exp_rc, f"{ctx}: refcount delta {got_rc} != {exp_rc}")
                    self.assertEqual(got is obj, exp_is, f"{ctx}: identity {got is obj} != {exp_is}")
                    del got
            assert_native_witness(self, v16.inspect(IdentityHeap.ident), min_calls=18, label="IdentityHeap.ident")
            assert_native_witness(self, v16.inspect(IdentityHeap.pick), min_calls=18, label="IdentityHeap.pick")
        finally:
            sys.modules.pop(mod_name, None)

    def test_closure_memory_report_dedup(self) -> None:
        if not getattr(sys, "_is_gil_enabled", lambda: True)():
            return
        gc.collect()
        rep0 = v16.debug.memory_report()

        ns: dict[str, object] = {}
        exec(
            "def make_adder(val):\n"
            "    def add(x):\n"
            "        return x + val\n"
            "    return add\n",
            ns,
        )
        make_adder = ns["make_adder"]
        f1 = make_adder(1)  # type: ignore[operator]
        for _ in range(4):
            self.assertEqual(f1(10), 11)
        assert_native_witness(self, v16.inspect(f1), label="mem_f1")
        rep1 = v16.debug.memory_report()
        delta_bytes_1 = rep1["code_bytes"] - rep0["code_bytes"]
        delta_units_1 = rep1["active_units"] - rep0["active_units"]
        self.assertGreater(delta_bytes_1, 0)
        self.assertEqual(delta_units_1, 1)

        siblings = [make_adder(i) for i in range(2, 8)]  # type: ignore[operator]
        for i, fn in enumerate(siblings, start=2):
            for _ in range(4):
                self.assertEqual(fn(10), 10 + i)
            assert_native_witness(self, v16.inspect(fn), label=f"mem_sib_{i}")
        rep_many = v16.debug.memory_report()
        self.assertEqual(rep_many["code_bytes"], rep1["code_bytes"])
        self.assertEqual(rep_many["active_units"], rep1["active_units"])

        for _ in range(4):
            self.assertEqual(f1(1.5), 2.5)
        rep_spec2 = v16.debug.memory_report()
        self.assertGreater(rep_spec2["code_bytes"], rep1["code_bytes"])
        self.assertEqual(rep_spec2["active_units"], rep1["active_units"] + 1)

        del f1, siblings, fn
        gc.collect()
        rep_cached_only = v16.debug.memory_report()
        self.assertEqual(rep_cached_only["code_bytes"], rep_spec2["code_bytes"])
        self.assertEqual(rep_cached_only["active_units"], rep_spec2["active_units"])

        del make_adder
        ns.clear()
        gc.collect()
        rep_evicted = v16.debug.memory_report()
        self.assertEqual(rep_evicted["code_bytes"], rep0["code_bytes"])
        self.assertEqual(rep_evicted["active_units"], rep0["active_units"])

    def test_watcher_exhaustion_retry(self) -> None:
        stages = (
            ("dict", "PyDict_AddWatcher", "PyDict_ClearWatcher", "c_int, c_void_p, c_void_p, c_void_p"),
            ("func", "PyFunction_AddWatcher", "PyFunction_ClearWatcher", "c_int, c_void_p, c_void_p"),
            ("code", "PyCode_AddWatcher", "PyCode_ClearWatcher", "c_int, c_void_p"),
        )
        for label, add_name, clear_name, cb_args in stages:
            script = textwrap.dedent(
                f"""\
                import ctypes
                from ctypes import c_int, c_void_p
                import v16

                cb_t = ctypes.CFUNCTYPE(c_int, {cb_args})
                cb = cb_t(lambda *a: 0)
                add_fn = ctypes.pythonapi.{add_name}
                add_fn.argtypes = (cb_t,)
                add_fn.restype = c_int
                clear_fn = ctypes.pythonapi.{clear_name}
                clear_fn.argtypes = (c_int,)
                clear_fn.restype = c_int

                def hot(x):
                    return x * 3 + 1

                ids = []
                try:
                    for _ in range(32):
                        try:
                            wid = add_fn(cb)
                        except RuntimeError:
                            break
                        if wid < 0:
                            break
                        ids.append(wid)
                    assert len(ids) > 0, "expected to claim watcher slots"

                    try:
                        v16.enable(warmup=1)
                    except RuntimeError as exc:
                        assert "{label}" in str(exc).lower(), f"expected {label} in error: {{exc}}"
                    else:
                        raise AssertionError("enable() succeeded despite exhausted {label} watchers")

                    assert not v16.is_enabled(), f"{label}: JIT enabled despite watcher exhaustion"
                    out_before = hot(4)
                    assert out_before == 13, f"{label}: hot(4)={{out_before!r}} != 13 before retry"
                    info_before = v16.inspect(hot)
                    assert not info_before["compiled"], f"{label}: unexpectedly compiled before retry: {{info_before}}"
                    assert not info_before["vectorcall_bound"], f"{label}: unexpectedly bound before retry: {{info_before}}"

                    cleared = clear_fn(ids.pop())
                    assert cleared == 0, f"{label}: clear_fn returned {{cleared}}"
                    v16.enable(warmup=1)
                    assert v16.is_enabled(), f"{label}: JIT disabled after retry enable()"
                    for step in range(4):
                        out_after = hot(4)
                        assert out_after == 13, f"{label}[{{step}}]: hot(4)={{out_after!r}} != 13"
                    info_after = v16.inspect(hot)
                    assert info_after["compiled"], f"{label}: not compiled after retry: {{info_after}}"
                    assert info_after["native_ok_returns"] >= 4, f"{label}: native_ok_returns < 4: {{info_after}}"
                    assert info_after["stock_fallbacks"] == 0, f"{label}: stock_fallbacks != 0: {{info_after}}"
                    assert info_after["deopt_exits"] == 0, f"{label}: deopt_exits != 0: {{info_after}}"

                    # Second enable() must not duplicate watcher registrations.
                    v16.enable(warmup=1)
                    out_second = hot(5)
                    assert out_second == 16, f"{label}: hot(5)={{out_second!r}} != 16 after second enable()"
                    v16.disable()
                finally:
                    for wid in ids:
                        clear_fn(wid)
                """
            )
            cp = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self.assertEqual(cp.returncode, 0, f"stage={label}: {cp.stderr}")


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

        for _ in range(16):
            self.assertEqual(octet(1, 2.5, True), (1, 2.5, True, 1, 2.5, True, 1, 2.5))
        assert_native_witness(self, v16.inspect(octet))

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

        def worker() -> None:
            for _ in range(10):
                results.append(hot_sum(100))

        t = threading.Thread(target=worker)
        t.start()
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
            self.assertGreater(info["guards_in_loop"], 0, f"{name} expected guards_in_loop > 0")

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


if __name__ == "__main__":
    unittest.main()
