# SPDX-License-Identifier: MIT
"""Contract-honesty tests ensuring live native witnesses, zero fake telemetry, and re-specialization."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import platform
import subprocess
import sys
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

    def test_prebound_intrinsics_follow_callable(self) -> None:
        """First compilation must not bless a replacement under a familiar name."""
        import subprocess
        import sys
        import textwrap

        # The canonical cache lives for the process, even across enable/disable.
        script = textwrap.dedent("""
            import builtins, importlib, math, sys
            v16 = importlib.import_module(sys.argv[1])
            original = dict(vars(math))
            real_abs = abs
            def absolute(x): return abs(x)
            def alias(x): return real_abs(x)
            def sine(x): return math.sin(x)
            def binary(x, y): return math.atan2(x, y)
            def replacement(*args): return -12345
            builtins.abs = replacement
            math.sin = math.cos
            math.atan2 = math.hypot
            math.sqrt = math.pow = replacement
            def root(x): return math.sqrt(x)
            def power(x, y): return math.pow(x, y)
            cases = [(absolute, (-7,)), (alias, (-7,)), (sine, (0.0,)),
                     (binary, (3., 4.)), (root, (4.,)), (power, (2., 3.))]
            expected = [f(*args) for f, args in cases]
            v16.enable(warmup=1)
            def check(values):
                for (fn, args), want in zip(cases, values, strict=True):
                    for _ in range(8):
                        got = fn(*args)
                        if type(got) is not type(want) or got != want:
                            raise AssertionError((fn.__name__, args, got, want, v16.inspect(fn)))
            try:
                check(expected)
            finally:
                builtins.abs = real_abs
                for name in ("sin", "atan2", "sqrt", "pow"):
                    setattr(math, name, original[name])
            check([7, 7, 0., math.atan2(3., 4.), 2., 8.])
            stats = v16.inspect(alias)
            if not stats["native_ok_returns"] or stats["stock_fallbacks"] or stats["deopt_exits"]:
                raise AssertionError(("real alias", stats))
        """)
        completed = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            check=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0)

    def test_frame_evaluator_owns_dispatch(self) -> None:
        """A PEP 523 client sees cold and cached frames, independent of PEP 669."""
        import ctypes
        import pathlib
        import subprocess
        import sys
        import sysconfig
        import tempfile

        # Standalone CPython wheels can omit _testinternalcapi. A Python callback
        # would itself enter the evaluator recursively, so record in C instead.
        source = r"""
        #include <Python.h>
        static _PyFrameEvalFunction previous;
        // Installation is interpreter-wide; count only the exercising thread.
        static _Thread_local PyObject *target;
        static _Thread_local int hits;
        static PyObject *record(PyThreadState *ts, struct _PyInterpreterFrame *f, int exc) {
            if (target != NULL) {
                PyObject *code = PyUnstable_InterpreterFrame_GetCode(f);
                hits += code == target;
                Py_XDECREF(code);
            }
            return previous(ts, f, exc);
        }
        void start(PyObject *code) {
            PyInterpreterState *interp = PyInterpreterState_Get();
            previous = _PyInterpreterState_GetEvalFrameFunc(interp);
            target = Py_NewRef(code);
            hits = 0;
            _PyInterpreterState_SetEvalFrameFunc(interp, record);
        }
        int stop(void) {
            _PyInterpreterState_SetEvalFrameFunc(PyInterpreterState_Get(), previous);
            Py_CLEAR(target);
            return hits;
        }
        """
        env_tmp = os.environ.get("TMPDIR", "").strip()
        real_tmp = os.path.realpath(env_tmp) if env_tmp else ""
        is_sys_tmp = any(real_tmp == r or real_tmp.startswith(r + os.sep) for r in ("/tmp", "/private/tmp"))
        tmp_root = pathlib.Path(real_tmp) if (real_tmp and not is_sys_tmp) else (pathlib.Path(__file__).resolve().parents[1] / "target" / "tmp")
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="v16_eval_probe_", dir=str(tmp_root)) as tmp:
            lib = pathlib.Path(tmp) / "recorder.so"
            link = ["-shared"]
            if sys.platform == "darwin":
                link = ["-bundle", "-undefined", "dynamic_lookup"]
            subprocess.run(
                ["cc", "-fPIC", *link, "-I", sysconfig.get_path("include"), "-x", "c", "-", "-o", str(lib)],
                input=source, text=True, check=True,
            )
            recorder = ctypes.PyDLL(str(lib))
            recorder.start.argtypes = [ctypes.py_object]
            recorder.start.restype = None
            recorder.stop.argtypes = []
            recorder.stop.restype = ctypes.c_int

        call = getattr(_V16, "call", None) or _V16._v16.call
        for arity in (1, 8, 9, 32, 33):
            ns = {}
            params = ", ".join(f"a{i}" for i in range(arity))
            exec(f"def leaf({params}): return 30 // a0", ns)
            fn = ns["leaf"]
            args = (3,) * arity
            recorder.start(fn.__code__)
            try:
                self.assertEqual(fn(*args), 10)
            finally:
                cold = recorder.stop()
            self.assertEqual(cold, 1, arity)
            for _ in range(3):
                self.assertEqual(fn(*args), 10)
            before = _V16.inspect(fn)
            assert_native_witness(self, before, min_calls=3, label=f"arity={arity}")
            recorder.start(fn.__code__)
            try:
                self.assertEqual(fn(*args), 10)
                self.assertEqual(call(fn, *args), 10)
                with self.assertRaises(ZeroDivisionError):
                    fn(*(0,) * arity)
            finally:
                warm = recorder.stop()
            self.assertEqual(warm, 3, arity)
            after = _V16.inspect(fn)
            assert_counter_deltas(self, before, after, native_ok_returns=0, stock_fallbacks=3, deopt_exits=0)
            self.assertEqual(fn(*args), 10)
            assert_counter_deltas(self, after, _V16.inspect(fn), native_ok_returns=1, stock_fallbacks=0, deopt_exits=0)

    def test_poly_int_float_both_native(self) -> None:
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

    def test_unrelated_global_keeps_native(self) -> None:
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

    def test_watched_global_respecializes(self) -> None:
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

    def test_toggle_rehooks_existing_fn(self) -> None:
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

    def test_explicit_call_watched_global(self) -> None:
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

    def test_math_floor_above_2p53_native(self) -> None:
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

    def test_loop_guard_reports_nonzero(self) -> None:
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

    def test_globals_subclass_lookup_honored(self) -> None:
        import builtins
        import types

        class GetGlobals(dict):
            def __getitem__(self, key: Any) -> Any:
                if key == "A":
                    return 100
                if key == "abs":
                    return lambda x: x + 50
                return dict.__getitem__(self, key)

        class MissingGlobals(dict):
            def __missing__(self, key: Any) -> Any:
                if key == "abs":
                    return lambda x: x + 50
                raise KeyError(key)

        class PlainSub(dict):
            pass

        def code(src: str, name: str) -> types.CodeType:
            return next(
                c
                for c in compile(src, "<mapping>", "exec").co_consts
                if isinstance(c, types.CodeType) and c.co_name == name
            )

        call_fn = getattr(_V16, "call", None) or getattr(
            getattr(_V16, "_v16", None), "call", None
        )
        v16_debug = importlib.import_module("v16.debug")
        cases = (
            (
                code("def f(x):\n    return x + A + abs(x)\n", "f"),
                lambda: GetGlobals({"A": 1, "__builtins__": builtins}),
                (3,),
                156,
            ),
            (
                code("def g(x):\n    return abs(x)\n", "g"),
                lambda: MissingGlobals({"__builtins__": builtins}),
                (3,),
                53,
            ),
            (
                code("def h(x):\n    return x + A\n", "h"),
                lambda: PlainSub({"A": 9, "__builtins__": builtins}),
                (3,),
                12,
            ),
        )
        for fn_code, make_globals, args, want in cases:
            for explicit in (False, True):
                fn = types.FunctionType(fn_code, make_globals())
                dr = v16_debug.dry_run(fn, args)
                self.assertIs(dr["ok"], False, dr)
                self.assertIn("globals mapping", dr["error"].lower(), dr)
                for _ in range(4):
                    got = call_fn(fn, *args) if explicit and call_fn else fn(*args)
                    self.assertEqual(got, want)
                # INTENTIONALLY_UNCOMPILABLE: custom globals lookup cannot be constant-folded
                self.assertFalse(_V16.inspect(fn)["compiled"])

    def test_builtins_mapping_lookup_honored(self) -> None:
        import builtins
        import types

        class SubGet(dict):
            def __getitem__(self, key: Any) -> Any:
                if key == "abs":
                    return lambda x: x + 20
                return dict.__getitem__(self, key)

        class SubMissing(dict):
            def __missing__(self, key: Any) -> Any:
                if key == "abs":
                    return lambda x: x + 30
                raise KeyError(key)

        class Mapping:
            def __getitem__(self, key: Any) -> Any:
                if key == "abs":
                    return lambda x: x + 40
                raise KeyError(key)

        fn_code = next(
            c
            for c in compile("def f(x):\n    return abs(x)\n", "<mapping>", "exec").co_consts
            if isinstance(c, types.CodeType) and c.co_name == "f"
        )
        call_fn = getattr(_V16, "call", None) or getattr(
            getattr(_V16, "_v16", None), "call", None
        )
        v16_debug = importlib.import_module("v16.debug")
        cases = (
            (lambda: SubGet(vars(builtins)), 23),
            (lambda: SubMissing(), 33),
            (lambda: Mapping(), 43),
        )
        for make_builtins, want in cases:
            for explicit in (False, True):
                fn = types.FunctionType(fn_code, {"__builtins__": make_builtins()})
                dr = v16_debug.dry_run(fn, (3,))
                self.assertIs(dr["ok"], False, dr)
                self.assertIn("builtins mapping", dr["error"].lower(), dr)
                for _ in range(4):
                    got = call_fn(fn, 3) if explicit and call_fn else fn(3)
                    self.assertEqual(got, want)
                # INTENTIONALLY_UNCOMPILABLE: custom builtins lookup cannot be constant-folded
                self.assertFalse(_V16.inspect(fn)["compiled"])

    def test_exact_dict_custom_key_no_snapshot(self) -> None:
        import builtins
        import types

        class Key:
            def __init__(self, target: str) -> None:
                self.target = target
                self.strict = False
                self.eq_calls = 0

            def __hash__(self) -> int:
                return hash(self.target)

            def __eq__(self, other: object) -> bool:
                self.eq_calls += 1
                if self.strict:
                    raise RuntimeError("key eq")
                return other == self.target

        class StrSub(str):
            eq_calls = 0
            strict = False

            def __hash__(self) -> int:
                return str.__hash__(self)

            def __eq__(self, other: object) -> bool:
                self.eq_calls += 1
                if self.strict:
                    raise RuntimeError("str sub eq")
                return str.__eq__(self, other)

        fn_code = next(
            c
            for c in compile("def f(x):\n    return x + A\n", "<key>", "exec").co_consts
            if isinstance(c, types.CodeType) and c.co_name == "f"
        )
        v16_debug = importlib.import_module("v16.debug")
        call_fn = getattr(_V16, "call", None) or getattr(
            getattr(_V16, "_v16", None), "call", None
        )
        for make_key in (lambda: Key("A"), lambda: StrSub("A")):
            for explicit in (False, True):
                key = make_key()
                fn = types.FunctionType(fn_code, {key: 5, "__builtins__": builtins})
                key.strict = True
                dr = v16_debug.dry_run(fn, (1,))
                self.assertIs(dr["ok"], False, dr)
                self.assertIn("globals mapping", dr["error"].lower(), dr)
                self.assertEqual(key.eq_calls, 0, "compile invoked custom key __eq__")
                key.strict = False
                got = call_fn(fn, 1) if explicit and call_fn else fn(1)
                self.assertEqual(got, 6)
                # INTENTIONALLY_UNCOMPILABLE: non-unicode dict table cannot be snapshotted
                self.assertFalse(_V16.inspect(fn)["compiled"])
                key.strict = True
                with self.assertRaises(RuntimeError):
                    if explicit and call_fn:
                        call_fn(fn, 1)
                    else:
                        fn(1)

    def test_math_dict_custom_key_rejected(self) -> None:
        """Non-unicode keys in math.__dict__ fail closed in an isolated process."""
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent("""
            import importlib, math, sys
            v16 = importlib.import_module(sys.argv[1])
            v16_debug = importlib.import_module("v16.debug")
            v16.enable(warmup=1)
            class Key:
                def __init__(self, target):
                    self.target = target
                    self.strict = False
                    self.eq_calls = 0
                def __hash__(self):
                    return hash(self.target)
                def __eq__(self, other):
                    self.eq_calls += 1
                    if self.strict:
                        raise RuntimeError("math key eq")
                    return other == self.target
            del math.__dict__["sin"]
            key = Key("sin")
            math.__dict__[key] = lambda x: 999.0
            key.strict = True
            key.eq_calls = 0
            def f_msin(x):
                return math.sin(x)
            dr = v16_debug.dry_run(f_msin, (0.0,))
            assert dr["ok"] is False, dr
            assert "math mapping" in dr["error"].lower(), dr
            assert key.eq_calls == 0, key.eq_calls
            try:
                f_msin(0.0)
            except RuntimeError:
                pass
            else:
                raise AssertionError("expected RuntimeError from custom math key")
            # INTENTIONALLY_UNCOMPILABLE: non-unicode math.__dict__ cannot be snapshotted
            assert v16.inspect(f_msin)["compiled"] is False
        """)
        completed = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            check=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0)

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

    def test_nested_while_counts_loop_guards(self) -> None:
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

    def test_explicit_call_deopt_telemetry(self) -> None:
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

    def test_math_domain_and_non_finite_deopts(self) -> None:
        extreme_inputs: tuple[float | int, ...] = (
            -float("inf"),
            -1e308,
            -1.0,
            -0.0,
            0.0,
            1.0,
            1e308,
            float("inf"),
            float("nan"),
            (1 << 53) + 1,
            -((1 << 53) + 1),
            1 << 63,
            -((1 << 63) + 1),
        )

        def eval_outcome(fn: Any, *args: Any) -> tuple[Any, ...]:
            try:
                val = fn(*args)
            except Exception as exc:  # noqa: BLE001 - compare exact exception type parity against stock CPython
                return ("err", type(exc).__name__)
            if isinstance(val, float):
                if math.isnan(val):
                    return ("ok", "float", "nan")
                return ("ok", "float", math.copysign(1.0, val), val)
            return ("ok", type(val).__name__, val)

        for name in ("sqrt", "sin", "cos", "fabs", "floor", "ceil"):
            ns: dict[str, Any] = {"math": math}
            exec(f"def f_{name}(x):\n    return math.{name}(x)\n", ns)
            fn = ns[f"f_{name}"]
            self.assertEqual(eval_outcome(fn, 0.5), eval_outcome(getattr(math, name), 0.5))
            if name == "sqrt":
                neg_zero = fn(-0.0)
                self.assertEqual(neg_zero, 0.0)
                self.assertEqual(math.copysign(1.0, neg_zero), -1.0)
            assert_native_witness(self, _V16.inspect(fn), label=f"math.{name}_warm")
            for x in extreme_inputs:
                with _V16.disabled():
                    expected = eval_outcome(fn, x)
                got = eval_outcome(fn, x)
                self.assertEqual(got, expected, f"math.{name}({x!r}): got={got} expected={expected}")

        ns_h: dict[str, Any] = {"math": math}
        exec("def f_hypot(x, y):\n    return math.hypot(x, y)\n", ns_h)
        f_hypot = ns_h["f_hypot"]
        self.assertEqual(f_hypot(3.0, 4.0), 5.0)
        assert_native_witness(self, _V16.inspect(f_hypot), label="math.hypot_warm")
        for x in extreme_inputs:
            for y in extreme_inputs:
                with _V16.disabled():
                    expected = eval_outcome(f_hypot, x, y)
                got = eval_outcome(f_hypot, x, y)
                self.assertEqual(
                    got, expected, f"math.hypot({x!r}, {y!r}): got={got} expected={expected}"
                )

    def test_arity_and_budget_keep_specs(self) -> None:
        set_fuel = getattr(_V16, "set_compile_fuel", None) or getattr(
            getattr(_V16, "_v16", None), "set_compile_fuel", None
        )
        self.assertIsNotNone(set_fuel, "expected set_compile_fuel")

        def add2(a: Any, b: Any) -> Any:
            return a + b

        self.assertEqual(add2(3, 4), 7)
        info0 = _V16.inspect(add2)
        assert_native_witness(self, info0, label="add2_initial")

        try:
            # Interleave wrong-arity calls, unsupported types, and compile_fuel=0.
            with self.assertRaises(TypeError):
                add2()  # type: ignore[call-arg]
            with self.assertRaises(TypeError):
                add2(1)  # type: ignore[call-arg]
            with self.assertRaises(TypeError):
                add2(1, 2, 3)  # type: ignore[call-arg]
            self.assertEqual(add2("a", "b"), "ab")
            with self.assertRaises(TypeError):
                add2(None, None)
            with self.assertRaises(TypeError):
                add2(object(), object())
            set_fuel(0)
            self.assertEqual(add2(1.5, 2.5), 4.0)

            info_pre = _V16.inspect(add2)
            self.assertIs(info_pre["compiled"], True, f"errors/fuel wiped specs: {info_pre}")
            self.assertEqual(add2(10, 20), 30)
            self.assertEqual(add2(11, 22), 33)
            info_post = _V16.inspect(add2)
            self.assertIs(info_post["compiled"], True, f"post-call lost specs: {info_post}")
            assert_counter_deltas(
                self,
                info_pre,
                info_post,
                native_ok_returns=2,
                deopt_exits=0,
                stock_fallbacks=0,
                label="post-error/fuel native survival",
            )
        finally:
            set_fuel(None)

    def test_compile_metrics_frame_spills(self) -> None:
        is_x86 = platform.machine().lower() in ("x86_64", "amd64")

        def assert_frame_abi_aligned(frame_bytes: int, label: str) -> None:
            self.assertGreater(frame_bytes, 0, f"{label}: frame_bytes must be > 0")
            if is_x86:
                self.assertEqual(
                    (frame_bytes + 8) % 16,
                    0,
                    f"{label}: x86_64 frame_bytes={frame_bytes} + 8B ret addr must be 16B-aligned",
                )
            else:
                self.assertEqual(
                    frame_bytes % 16,
                    0,
                    f"{label}: frame_bytes={frame_bytes} must be 16B-aligned",
                )

        def leaf_add(a: int, b: int) -> int:
            return a + b

        self.assertEqual(leaf_add(4, 9), 13)
        self.assertEqual(leaf_add(5, 6), 11)
        leaf_info = _V16.inspect(leaf_add)
        assert_native_witness(self, leaf_info, min_calls=2, label="leaf_add_metrics")
        cm = leaf_info["compile_metrics"]
        assert_frame_abi_aligned(cm["frame_bytes"], "leaf_add")
        self.assertGreater(cm["pc_loc_count"], 0, f"expected pc_loc_count > 0: {cm}")
        self.assertEqual(cm["spilled_vregs"], 0, f"leaf should not spill: {cm}")

        def spill_loop(n: int) -> int:
            a0 = 1
            a1 = 2
            a2 = 3
            a3 = 4
            a4 = 5
            a5 = 6
            a6 = 7
            a7 = 8
            a8 = 9
            a9 = 10
            a10 = 11
            a11 = 12
            a12 = 13
            a13 = 14
            a14 = 15
            a15 = 16
            a16 = 17
            a17 = 18
            a18 = 19
            a19 = 20
            a20 = 21
            a21 = 22
            a22 = 23
            a23 = 24
            a24 = 25
            a25 = 26
            a26 = 27
            a27 = 28
            a28 = 29
            a29 = 30
            a30 = 31
            a31 = 32
            for _ in range(n):
                a0 = a0 + a1
                a1 = a1 + a2
                a2 = a2 + a3
                a3 = a3 + a4
                a4 = a4 + a5
                a5 = a5 + a6
                a6 = a6 + a7
                a7 = a7 + a8
                a8 = a8 + a9
                a9 = a9 + a10
                a10 = a10 + a11
                a11 = a11 + a12
                a12 = a12 + a13
                a13 = a13 + a14
                a14 = a14 + a15
                a15 = a15 + a16
                a16 = a16 + a17
                a17 = a17 + a18
                a18 = a18 + a19
                a19 = a19 + a20
                a20 = a20 + a21
                a21 = a21 + a22
                a22 = a22 + a23
                a23 = a23 + a24
                a24 = a24 + a25
                a25 = a25 + a26
                a26 = a26 + a27
                a27 = a27 + a28
                a28 = a28 + a29
                a29 = a29 + a30
                a30 = a30 + a31
                a31 = a31 + a0
            return (
                a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
                + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15
                + a16 + a17 + a18 + a19 + a20 + a21 + a22 + a23
                + a24 + a25 + a26 + a27 + a28 + a29 + a30 + a31
            )

        with _V16.disabled():
            expected_spill = spill_loop(3)
        self.assertEqual(spill_loop(3), expected_spill)
        self.assertEqual(spill_loop(3), expected_spill)
        spill_info = _V16.inspect(spill_loop)
        assert_native_witness(self, spill_info, min_calls=2, label="spill_loop_metrics")
        scm = spill_info["compile_metrics"]
        assert_frame_abi_aligned(scm["frame_bytes"], "spill_loop")
        self.assertGreater(scm["frame_bytes"], cm["frame_bytes"], f"expected larger frame: {scm}")
        self.assertGreater(scm["pc_loc_count"], 0, f"expected pc_loc_count > 0: {scm}")
        self.assertGreater(scm["spilled_vregs"], 0, f"expected spilled_vregs > 0: {scm}")

    def test_unrelated_globals_no_exhaust(self) -> None:
        ns: dict[str, Any] = {"A": 1, "B": object()}
        exec("def wait_for_b(x):\n    return x + A + B\n", ns)
        fn = ns["wait_for_b"]
        with self.assertRaises(TypeError):
            fn(1)
        for idx in range(12):
            ns["A"] = idx + 2
            with self.assertRaises(TypeError):
                fn(1)
        ns["B"] = 10
        info_pre = _V16.inspect(fn)
        self.assertEqual(fn(5), 5 + 13 + 10)
        self.assertEqual(fn(6), 6 + 13 + 10)
        info_post = _V16.inspect(fn)
        self.assertIs(info_post["compiled"], True, f"unrelated global mutations locked out fn: {info_post}")
        self.assertGreaterEqual(info_post["native_ok_returns"], 2)
        self.assertEqual(info_post["deopt_exits"], 0)
        self.assertEqual(info_post["stock_fallbacks"], info_pre["stock_fallbacks"])
        assert_counter_deltas(
            self,
            info_pre,
            info_post,
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="wait_for_b after B initialized",
        )

    def test_non_scalar_method_unhooks(self) -> None:
        class Box:
            def bump(self, delta: int) -> int:
                return delta + 1

        box = Box()
        for i in range(64):
            self.assertEqual(box.bump(i), i + 1)
        info = _V16.inspect(Box.bump)
        self.assertIs(info["vectorcall_bound"], False, f"non-scalar method stayed hooked: {info}")
        # INTENTIONALLY_UNCOMPILABLE: non-scalar receiver method unhooks after bounded misses
        self.assertIs(info["compiled"], False, f"non-scalar method must not compile: {info}")
        self.assertEqual(info["stock_fallbacks"], 4, f"expected bounded unhook after 4 misses: {info}")

        def bit_only(x: Any) -> Any:
            return x & 1

        for _ in range(16):
            with self.assertRaises(TypeError):
                bit_only(1.5)
        binfo = _V16.inspect(bit_only)
        self.assertIs(binfo["vectorcall_bound"], False, f"unsupported arg fn stayed hooked: {binfo}")
        # INTENTIONALLY_UNCOMPILABLE: bitwise op on float fails with UnsupportedArgTypes
        self.assertIs(binfo["compiled"], False, f"unsupported arg fn must not compile: {binfo}")
        self.assertEqual(binfo["stock_fallbacks"], 4, f"expected bounded unhook after 4 misses: {binfo}")

    def test_exc_table_matches_cpython(self) -> None:
        def safe_div(x: int) -> int:
            try:
                return 10 // x
            except ZeroDivisionError:
                return -1

        v16_debug = importlib.import_module("v16.debug")
        dr = v16_debug.dry_run(safe_div, (2,))
        self.assertIs(dr["ok"], False, f"exception table function must be rejected: {dr}")
        self.assertIn("exception table", dr["error"].lower(), f"missing reason: {dr}")

        for x in (5, 2, 0, -3, 0, 1):
            with _V16.disabled():
                expected = safe_div(x)
            self.assertEqual(safe_div(x), expected)
        info = _V16.inspect(safe_div)
        self.assertIs(info["vectorcall_bound"], False, f"exception table fn stayed hooked: {info}")
        # INTENTIONALLY_UNCOMPILABLE: co_exceptiontable is unsupported
        self.assertFalse(info["compiled"], f"exception table fn compiled: {info}")

    def test_liveness_bitset_over_64_locals(self) -> None:
        assigns = "\n".join(f"        l{i} = i + {i}" for i in range(130))
        src = (
            "def live_130(n: int) -> int:\n"
            "    acc = 0\n"
            "    for i in range(n):\n"
            f"{assigns}\n"
            "        acc += l0 + l63 + l64 + l65 + l127 + l128 + l129\n"
            "    return acc\n"
        )
        ns: dict[str, Any] = {}
        exec(src, ns)
        fn = ns["live_130"]
        with _V16.disabled():
            expected = fn(6)
        self.assertEqual(fn(6), expected)
        self.assertEqual(fn(9), sum((i + 0) + (i + 63) + (i + 64) + (i + 65) + (i + 127) + (i + 128) + (i + 129) for i in range(9)))
        info = _V16.inspect(fn)
        assert_native_witness(self, info, min_calls=2, label="live_130")
        self.assertEqual(info["op_names"].count("SafepointPoll"), 1, info["op_names"])

        # Self-referencing store+load sequences inside a loop keep live_in exact.
        def store_load_loop(n: int, x: int) -> int:
            a = x
            b = x + 1
            for _ in range(n):
                a = a + 1
                a, b = b, a
                c = a + b
                a = c - b
            return a + b

        with _V16.disabled():
            exp_sl = store_load_loop(7, 3)
            exp_sl2 = store_load_loop(12, -4)
        self.assertEqual(store_load_loop(7, 3), exp_sl)
        self.assertEqual(store_load_loop(12, -4), exp_sl2)
        sl_info = _V16.inspect(store_load_loop)
        assert_native_witness(self, sl_info, min_calls=2, label="store_load_loop")
        self.assertEqual(sl_info["op_names"].count("SafepointPoll"), 1, sl_info["op_names"])

    def test_range_step_overflow_deopt(self) -> None:
        call_fn = getattr(_V16, "call", None) or getattr(getattr(_V16, "_v16", None), "call", None)
        self.assertIsNotNone(call_fn, "expected v16._v16.call")

        def sum_step_pos(a: int, b: int) -> int:
            s = 0
            for i in range(a, b, 5):
                s += i
            return s

        def sum_step_neg(a: int, b: int) -> int:
            s = 0
            for i in range(a, b, -3):
                s += i
            return s

        self.assertEqual(call_fn(sum_step_neg, 10, -5), sum(range(10, -5, -3)))
        self.assertEqual(call_fn(sum_step_neg, -5, 10), 0)
        n_info = _V16.inspect(sum_step_neg)
        assert_native_witness(self, n_info, min_calls=2, label="sum_step_neg")
        self.assertEqual(n_info["guards_in_loop"], 0)
        self.assertEqual(n_info["op_names"].count("Compare"), 1)

        i64_max = (1 << 63) - 1
        self.assertEqual(call_fn(sum_step_pos, 0, 12), sum(range(0, 12, 5)))
        info0 = _V16.inspect(sum_step_pos)
        assert_native_witness(self, info0, label="sum_step_pos_warm")
        res_ovf = call_fn(sum_step_pos, i64_max - 2, i64_max)
        self.assertEqual(res_ovf, i64_max - 2)
        info1 = _V16.inspect(sum_step_pos)
        assert_counter_deltas(
            self,
            info0,
            info1,
            native_ok_returns=0,
            deopt_exits=1,
            stock_fallbacks=0,
            label="sum_step_pos overflow deopt",
        )

    def test_maglev_outer_loop_propagation(self) -> None:
        # `v` is untouched by the inner loop, only read on outer next iteration (or killed).
        def outer_live_across_inner(n: int, m: int, seed: int) -> int:
            v = seed
            acc = 0
            i = 0
            while i < n:
                if i == 2:
                    v = seed + 99
                else:
                    acc += v
                j = 0
                while j < m:
                    acc += j
                    j += 1
                i += 1
            return acc

        def sibling_loops_outer_invariant(n: int, k: int) -> int:
            acc = 0
            i = 0
            while i < n:
                j = 0
                while j < 3:
                    acc += j + k
                    j += 1
                t = 0
                while t < 2:
                    acc ^= t + k + i
                    t += 1
                i += 1
            return acc

        for fn, args_list, exp_sp in (
            (outer_live_across_inner, [(5, 3, 7), (1, 4, -2), (0, 2, 11)], 2),
            (sibling_loops_outer_invariant, [(4, 5), (0, 9), (7, -1)], 3),
        ):
            for args in args_list:
                with _V16.disabled():
                    expected = fn(*args)  # type: ignore[operator]
                self.assertEqual(fn(*args), expected, f"{fn.__name__}{args}")  # type: ignore[operator]
            info = _V16.inspect(fn)
            assert_native_witness(self, info, min_calls=len(args_list), label=fn.__name__)
            self.assertEqual(info["op_names"].count("SafepointPoll"), exp_sp, info["op_names"])

    def test_leaf_profile_and_trace_observed(self) -> None:
        """Per-thread setprofile/settrace must observe compiled narrow and wide leaf functions."""
        import sys

        def leaf(a: int, b: int) -> int:
            return a + b * 2

        def leaf_wide(
            a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int
        ) -> int:
            return a + b + c + d + e + f + g + h + i

        cases = (
            (leaf, (3, 4), 11),
            (leaf_wide, (1, 2, 3, 4, 5, 6, 7, 8, 9), 45),
        )
        def make_hook(code: Any, events: list[str], ret_self: bool) -> Any:
            def hook(frame: Any, event: str, _arg: Any) -> Any:
                if frame.f_code is code:
                    events.append(event)
                return hook if ret_self else None

            return hook

        # Pre-allocate every callback before warming so releasing a prior hook cannot bump
        # g_hot_epoch and send the observed wide call down the slow path.
        probes: list[tuple[Any, str, Any, tuple[int, ...], int, list[str], Any]] = []
        for installer, setter_name in (
            (sys.setprofile, "setprofile"),
            (sys.settrace, "settrace"),
        ):
            for fn, args, want in cases:
                events: list[str] = []
                hook = make_hook(fn.__code__, events, setter_name == "settrace")
                probes.append((installer, setter_name, fn, args, want, events, hook))

        for fn, args, want in cases:
            for i in range(4):
                self.assertEqual(fn(*args), want, f"{fn.__name__}{args} warmup#{i}")
            assert_native_witness(self, _V16.inspect(fn), min_calls=4, label=fn.__name__)

        for installer, setter_name, fn, args, want, events, hook in probes:
            before = _V16.inspect(fn)
            installer(hook)
            try:
                self.assertEqual(fn(*args), want, f"{setter_name}/{fn.__name__}{args} obs")
            finally:
                installer(None)
            after_obs = _V16.inspect(fn)
            self.assertIn("call", events, f"{setter_name}/{fn.__name__}{args}: {events}")
            self.assertIn("return", events, f"{setter_name}/{fn.__name__}{args}: {events}")
            assert_counter_deltas(
                self,
                before,
                after_obs,
                native_ok_returns=0,
                stock_fallbacks=1,
                deopt_exits=0,
                label=f"{setter_name}/{fn.__name__}{args}/obs",
            )
            for i in range(4):
                self.assertEqual(fn(*args), want, f"{setter_name}/{fn.__name__}{args} post#{i}")
            assert_counter_deltas(
                self,
                after_obs,
                _V16.inspect(fn),
                native_ok_returns=4,
                stock_fallbacks=0,
                deopt_exits=0,
                label=f"{setter_name}/{fn.__name__}{args}/post",
            )

    def test_watched_py_call_inline_tuple(self) -> None:
        """Watched LOAD_GLOBAL -> PyFunction calls inline tuples, chains, branches, and loops."""
        import types

        ns: dict[str, Any] = {}
        exec(
            "def triple(x):\n"
            "    return x + 1, x * 2, x - 3\n"
            "def tuple_calls(seed):\n"
            "    acc = 0\n"
            "    for i in range(64):\n"
            "        a, b, c = triple(seed + i)\n"
            "        acc += a * 3 + b * 7 + c * 11\n"
            "    return acc\n"
            "def pair_fn(x): return x + 1, x * 3\n"
            "def quad_fn(x): return x + 1, x * 2, x - 3, x + 5\n"
            "def unpack_order(seed):\n"
            "    p0, p1 = pair_fn(seed)\n"
            "    q0, q1, q2, q3 = quad_fn(seed)\n"
            "    return p0 * 5 + p1 * 13 + q0 * 2 + q1 * 5 + q2 * 11 + q3 * 19\n"
            "def d0(x): return x * 3 + 1\n"
            "def d1(x): return d0(x + 1) + 2\n"
            "def d2(x): return d1(x + 2) + 3\n"
            "def d3(x): return d2(x + 3) + 4\n"
            "def d4(x): return d3(x + 4) + 5\n"
            "def d5(x): return d4(x + 5) + 6\n"
            "def run_chain(seed):\n"
            "    acc = 0\n"
            "    for i in range(16):\n"
            "        acc += d5(seed + i)\n"
            "    return acc\n"
            "def branch_h(x):\n"
            "    if x > 0:\n"
            "        return x + 10\n"
            "    return x - 10\n"
            "def loop_h(n):\n"
            "    s = 0\n"
            "    for i in range(n):\n"
            "        s += i\n"
            "    return s\n"
            "def call_cfg(x):\n"
            "    return branch_h(x) + loop_h(5)\n",
            ns,
        )
        for fn_name, arg in (
            ("tuple_calls", 7),
            ("unpack_order", 7),
            ("run_chain", 3),
            ("call_cfg", 4),
            ("call_cfg", -2),
        ):
            fn = ns[fn_name]
            with _V16.disabled():
                want = fn(arg)
            for _ in range(3):
                got = fn(arg)
                self.assertEqual(got, want, f"{fn_name}({arg}): got={got} want={want}")
            assert_native_witness(self, _V16.inspect(fn), min_calls=2, label=f"{fn_name}({arg})")
        self.assertGreaterEqual(
            _V16.inspect(ns["call_cfg"])["op_names"].count("SafepointPoll"),
            1,
            _V16.inspect(ns["call_cfg"]),
        )
        v16_debug = importlib.import_module("v16.debug")
        dr = v16_debug.dry_run(ns["tuple_calls"], (5,))
        self.assertIs(dr["ok"], True, dr)

        # Cross-module callee uses and watches its own globals dict, not the caller's.
        callee_mod = types.ModuleType("_v16_watched_callee_mod")
        callee_ns = callee_mod.__dict__
        callee_ns["OFFSET"] = 100
        exec("def add_off(x):\n    return x + OFFSET\n", callee_ns)
        caller_ns: dict[str, Any] = {"OFFSET": 1, "add_off": callee_ns["add_off"]}
        exec("def use_other(x):\n    return add_off(x) + OFFSET\n", caller_ns)
        use_other = caller_ns["use_other"]
        for _ in range(3):
            self.assertEqual(use_other(5), 106)
        assert_native_witness(self, _V16.inspect(use_other), min_calls=2, label="use_other_100")

        pre_off = _V16.inspect(use_other)
        callee_ns["OFFSET"] = 200
        self.assertEqual(use_other(5), 206)
        after_retire_off = _V16.inspect(use_other)
        assert_counter_deltas(
            self,
            pre_off,
            after_retire_off,
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=1,
            label="use_other_200_retire",
        )
        self.assertEqual(use_other(5), 206)
        self.assertEqual(use_other(5), 206)
        assert_counter_deltas(
            self,
            after_retire_off,
            _V16.inspect(use_other),
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="use_other_200",
        )

        # Global rebind, callee.__code__ swap, and callee.__defaults__ mutation all invalidate caller.
        tc = ns["tuple_calls"]
        exec("def alt_triple(x):\n    return x, x, x\n", ns)
        pre_reb = _V16.inspect(tc)
        ns["triple"] = ns["alt_triple"]
        with _V16.disabled():
            want_rebind = tc(7)
        self.assertEqual(tc(7), want_rebind)
        after_retire_reb = _V16.inspect(tc)
        assert_counter_deltas(
            self,
            pre_reb,
            after_retire_reb,
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=1,
            label="tuple_rebind_retire",
        )
        self.assertEqual(tc(7), want_rebind)
        self.assertEqual(tc(7), want_rebind)
        assert_counter_deltas(
            self,
            after_retire_reb,
            _V16.inspect(tc),
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="tuple_rebind",
        )

        code_ns: dict[str, Any] = {}
        exec("def new_body(x):\n    return x + 10, x + 20, x + 30\n", code_ns)
        pre_swap = _V16.inspect(tc)
        ns["alt_triple"].__code__ = code_ns["new_body"].__code__
        with _V16.disabled():
            want_code = tc(7)
        self.assertEqual(tc(7), want_code)
        after_retire_swap = _V16.inspect(tc)
        assert_counter_deltas(
            self,
            pre_swap,
            after_retire_swap,
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=1,
            label="tuple_code_swap_retire",
        )
        self.assertEqual(tc(7), want_code)
        self.assertEqual(tc(7), want_code)
        assert_counter_deltas(
            self,
            after_retire_swap,
            _V16.inspect(tc),
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="tuple_code_swap",
        )

        def mk_def(x: int, y: int = 1) -> tuple[int, int, int]:
            return x + y, x, x

        ns["triple"] = mk_def
        for _ in range(3):
            self.assertEqual(
                tc(7),
                sum((7 + i + 1) * 3 + (7 + i) * 7 + (7 + i) * 11 for i in range(64)),
            )
        tc_after = _V16.inspect(tc)
        self.assertIs(tc_after["active"], False, f"tc(7) with defaulted triple stayed active: {tc_after}")

        # Returning an unmodified float/non-interned int arg preserves identity and refcount.
        id_ns: dict[str, Any] = {}
        exec(
            "def h_id(x): return x + 1.0\n"
            "def ret_arg_f(x): return x, h_id(x)\n"
            "def ret_arg_pos(a, b): return h_id(a), b\n"
            "def ret_arg_i(x): return x, h_id(x)\n"
            "def comp_tup(x): return x + 1.0, x * 2.0\n",
            id_ns,
        )
        xf = float("1.25")
        xi = int("100001")
        for name, args in (("ret_arg_f", (xf,)), ("ret_arg_pos", (1.5, xf)), ("ret_arg_i", (xi,))):
            fn = id_ns[name]
            idx = 1 if name == "ret_arg_pos" else 0
            target = args[idx]
            for _ in range(2):
                rc0 = sys.getrefcount(target)
                got = fn(*args)
                self.assertIs(got[idx], target, f"{name}{args} slot {idx} lost identity")
                self.assertEqual(sys.getrefcount(target), rc0 + 1, f"{name}{args} rc mismatch")
                del got
            info_id = _V16.inspect(fn)
            self.assertIs(info_id["compiled"], False, f"{name} must preserve arg identity: {info_id}")
        for _ in range(3):
            self.assertEqual(id_ns["comp_tup"](2.0), (3.0, 4.0))
        assert_native_witness(self, _V16.inspect(id_ns["comp_tup"]), min_calls=2, label="comp_tup")

    def test_watched_py_call_guards(self) -> None:
        """Recursion, DAG blowup, and non-inlinable callees fail cleanly; global fix recovers."""
        ns: dict[str, Any] = {}
        exec(
            "def even(n): return 1 if n == 0 else odd(n - 1)\n"
            "def odd(n): return 0 if n == 0 else even(n - 1)\n"
            "def fact(n): return 1 if n <= 1 else n * fact(n - 1)\n",
            ns,
        )
        self.assertEqual(ns["even"](10), 1)
        self.assertEqual(ns["odd"](10), 0)
        self.assertEqual(ns["fact"](6), 720)
        for name in ("even", "odd", "fact"):
            info = _V16.inspect(ns[name])
            self.assertIs(info["compiled"], False, f"{name} must not compile: {info}")

        # Binary diamond DAG exceeds MAX_INLINE_NODES without hang or stack overflow.
        dag_ns: dict[str, Any] = {}
        dag_lines = ["def g0(x): return x + 1"]
        for k in range(1, 12):
            dag_lines.append(f"def g{k}(x): return g{k - 1}(x) + g{k - 1}(x + 1)")
        exec("\n".join(dag_lines), dag_ns)
        with _V16.disabled():
            want_dag = dag_ns["g11"](1)
        got_dag = dag_ns["g11"](1)
        self.assertEqual(got_dag, want_dag, f"g11(1): got={got_dag} want={want_dag}")
        dag_info = _V16.inspect(dag_ns["g11"])
        self.assertIs(dag_info["compiled"], False, f"g11(1) must not compile: {dag_info}")

        # Deep acyclic chain (1500 frames) must fail budget cleanly using the selected V16 module.
        mod_name = os.environ.get("V16_MODULE", "v16").strip() or "v16"
        chain_script = (
            "import importlib, os, sys\n"
            "mod = importlib.import_module(os.environ['V16_TEST_MOD'])\n"
            "sys.setrecursionlimit(4000)\n"
            "mod.enable(warmup=1)\n"
            "ns = {}\n"
            "lines = ['def c0(x): return x + 1']\n"
            "lines += [f'def c{k}(x): return c{k-1}(x)' for k in range(1, 1500)]\n"
            "exec('\\n'.join(lines), ns)\n"
            "fn = ns['c1499']\n"
            "got = fn(7)\n"
            "assert got == 8, f'c1499(7)={got}'\n"
            "info = mod.inspect(fn)\n"
            "assert info['compiled'] is False, f'c1499(7) compiled: {info}'\n"
        )
        chain_env = dict(os.environ)
        chain_env["V16_TEST_MOD"] = mod_name
        chain_proc = subprocess.run(
            [sys.executable, "-c", chain_script],
            check=False,
            capture_output=True,
            text=True,
            env=chain_env,
            timeout=30,
        )
        self.assertEqual(
            chain_proc.returncode,
            0,
            f"deep chain mod={mod_name} rc={chain_proc.returncode} stdout={chain_proc.stdout!r} stderr={chain_proc.stderr!r}",
        )

        # Inlined call chain must preserve RecursionError when headroom is tight.
        lim_ns: dict[str, Any] = {}
        exec(
            "def l0(x): return x + 1\n"
            "def l1(x): return l0(x) + 1\n"
            "def l2(x): return l1(x) + 1\n"
            "def l3(x): return l2(x) + 1\n",
            lim_ns,
        )
        for _ in range(3):
            self.assertEqual(lim_ns["l3"](1), 5)
        assert_native_witness(self, _V16.inspect(lim_ns["l3"]), min_calls=2, label="l3_headroom")
        def drive_lim(d: int, fn: Any) -> int:
            return fn(1) if d == 0 else drive_lim(d - 1, fn)
        old_lim = sys.getrecursionlimit()
        try:
            for d in range(32, 41):
                sys.setrecursionlimit(40)
                with _V16.disabled():
                    try:
                        want_exc = ("ok", drive_lim(d, lim_ns["l3"]))
                    except RecursionError:
                        want_exc = ("exc", "RecursionError")
                try:
                    got_exc = ("ok", drive_lim(d, lim_ns["l3"]))
                except RecursionError:
                    got_exc = ("exc", "RecursionError")
                self.assertEqual(got_exc, want_exc, f"l3 d={d}: got={got_exc} want={want_exc}")
        finally:
            sys.setrecursionlimit(old_lim)

        # Unrelated scalar writes must not exhaust retries while a helper is blocked.
        blk_ns: dict[str, Any] = {"A": 1}
        exec(
            "def h_blk(x, y=1): return x + y\n"
            "def f_blk(x): return A + h_blk(x)\n",
            blk_ns,
        )
        self.assertEqual(blk_ns["f_blk"](3), 5)
        for val in range(2, 12):
            blk_ns["A"] = val
            self.assertEqual(blk_ns["f_blk"](3), val + 4)
        pre_blk = _V16.inspect(blk_ns["f_blk"])
        self.assertIs(pre_blk["compiled"], False, f"f_blk must stay blocked: {pre_blk}")
        exec("def h_blk_ok(x): return x + 10\n", blk_ns)
        blk_ns["h_blk"] = blk_ns["h_blk_ok"]
        for _ in range(3):
            self.assertEqual(blk_ns["f_blk"](3), blk_ns["A"] + 13)
        assert_counter_deltas(
            self,
            pre_blk,
            _V16.inspect(blk_ns["f_blk"]),
            native_ok_returns=3,
            deopt_exits=0,
            stock_fallbacks=0,
            label="f_blk_recovered",
        )

        # Callee with defaults blocks caller until replaced with a pure scalar function.
        rec_ns: dict[str, Any] = {}
        exec(
            "def h(x, y=2): return x + y\n"
            "def caller(x): return h(x) * 3\n",
            rec_ns,
        )
        self.assertEqual(rec_ns["caller"](4), 18)
        pre_rec = _V16.inspect(rec_ns["caller"])
        self.assertIs(pre_rec["compiled"], False, f"caller(4) with defaulted h must not compile: {pre_rec}")
        exec("def h_pure(x): return x + 5\n", rec_ns)
        rec_ns["h"] = rec_ns["h_pure"]
        for _ in range(3):
            self.assertEqual(rec_ns["caller"](4), 27)
        assert_counter_deltas(
            self,
            pre_rec,
            _V16.inspect(rec_ns["caller"]),
            native_ok_returns=3,
            deopt_exits=0,
            stock_fallbacks=0,
            label="caller_recovered",
        )


if __name__ == "__main__":
    unittest.main()
