# SPDX-License-Identifier: MIT
"""Contract-honesty tests ensuring live native witnesses, zero fake telemetry, and re-specialization."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import platform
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
        import sys

        is_ft = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()

        def assert_retired(
            fn: Any,
            call_fn: Any,
            raw_call: Any,
            want_below: tuple[str, Any],
            label: str,
        ) -> dict[str, Any]:
            info = _V16.inspect(fn)
            # INTENTIONALLY_UNCOMPILABLE: rejected after bounded miss budget
            self.assertIs(info["compiled"], False, f"{label} must not compile: {info}")
            self.assertEqual(info["stock_fallbacks"], 4, f"{label} expected 4 misses: {info}")
            if not is_ft:
                self.assertIs(info["vectorcall_bound"], False, f"{label} stayed hooked: {info}")
            else:
                for i in range(20):
                    call_fn(i)

                # Call the retired target directly from the deepest frame (no assertRaises setup).
                def dive(d: int) -> tuple[str, Any]:
                    if d > 0:
                        return dive(d - 1)
                    try:
                        return ("ok", raw_call())
                    except BaseException as exc:
                        return ("exc", type(exc).__name__)

                old_limit = sys.getrecursionlimit()
                results: dict[int, tuple[str, Any]] = {}
                try:
                    sys.setrecursionlimit(60)
                    for d in range(5, 60):
                        try:
                            got = dive(d)
                        except RecursionError:
                            got = ("outer", "RecursionError")
                        results[d] = got
                        if got == ("exc", "RecursionError"):
                            break
                finally:
                    sys.setrecursionlimit(old_limit)
                rec_depths = [d for d, r in results.items() if r == ("exc", "RecursionError")]
                self.assertTrue(
                    rec_depths and results.get(rec_depths[0] - 1) == want_below,
                    f"{label} boundary mismatch: want_below={want_below!r} results={results!r}",
                )
                post = _V16.inspect(fn)
                for field in ("native_ok_returns", "stock_fallbacks", "deopt_exits", "native_calls", "bailout_calls"):
                    self.assertEqual(post[field], info[field], f"{label} post-retirement {field}: {info} -> {post}")
                self.assertEqual(
                    post["compile_metrics"]["recompile_epoch"],
                    info["compile_metrics"]["recompile_epoch"],
                    f"{label} recompiled after retirement: {info} -> {post}",
                )
                self.assertEqual(
                    post["compile_metrics"]["compile_ns"],
                    info["compile_metrics"]["compile_ns"],
                    f"{label} compiled work after retirement: {info} -> {post}",
                )
            return info

        class Box:
            def bump(self, delta: int) -> int:
                return delta + 1

        box = Box()
        for i in range(64):
            self.assertEqual(box.bump(i), i + 1)
        assert_retired(
            Box.bump,
            lambda i: self.assertEqual(box.bump(100 + i), 101 + i),
            lambda: box.bump(0),
            ("ok", 1),
            "non-scalar method",
        )

        def bit_only(x: Any) -> Any:
            return x & 1

        def call_bit(_i: int) -> None:
            with self.assertRaises(TypeError):
                bit_only(1.5)

        for i in range(16):
            call_bit(i)
        assert_retired(
            bit_only,
            call_bit,
            lambda: bit_only(1.5),
            ("exc", "TypeError"),
            "unsupported arg fn",
        )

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

    def test_math_subclass_and_direct_alias(self) -> None:
        """Reassigning math.__class__ bypasses shortcuts; direct import alias stays unaffected."""
        import gc
        import math
        import sys
        import threading
        import time
        import types

        is_ft = not getattr(sys, "_is_gil_enabled", lambda: True)()

        def _sub_sqrt(_v: float) -> float:
            return 123.0

        def _sub_hypot(_a: float, _b: float) -> float:
            return 124.0

        def _sub_sin(_v: float) -> float:
            return 125.0

        def _sub_fabs(_v: float) -> float:
            return 126.0

        def _stop_sin(_v: float) -> float:
            return -1.0

        _sub_map: dict[str, Any] = {
            "sqrt": _sub_sqrt,
            "hypot": _sub_hypot,
            "sin": _sub_sin,
            "fabs": _sub_fabs,
        }

        class MathSub(types.ModuleType):
            def __getattribute__(self, name: str) -> Any:
                fn = _sub_map.get(name)
                if fn is not None:
                    return fn
                return types.ModuleType.__getattribute__(self, name)

        class MathStop(types.ModuleType):
            def __getattribute__(self, name: str) -> Any:
                if name == "sin":
                    return _stop_sin
                return types.ModuleType.__getattribute__(self, name)

        m_ns: dict[str, Any] = {"math": math, "m_alias": math}
        exec(
            "def sub_probe(x):\n"
            "    return math.sqrt(x)\n"
            "def loop_probe(n):\n"
            "    acc = 0.0\n"
            "    for i in range(n):\n"
            "        acc += math.sqrt(i + 1.0) + math.hypot(i, 0.5)\n"
            "    return acc\n"
            "def loop_while(limit):\n"
            "    i = 0\n"
            "    while math.sin(1.0) > 0.0 and i < limit:\n"
            "        i += 1\n"
            "    return i\n"
            "def pre_sub_1(x):\n"
            "    return math.sqrt(x)\n"
            "def pre_sub_3(x):\n"
            "    return math.hypot(x, 4.0)\n"
            "def pre_sub_4(x):\n"
            "    return math.sin(x)\n"
            "def pre_sub_8(x):\n"
            "    return m_alias.sqrt(x)\n"
            "def pre_sub_200(x):\n"
            "    return math.fabs(x)\n",
            m_ns,
        )
        sub_probe, loop_probe, loop_while = (
            m_ns["sub_probe"],
            m_ns["loop_probe"],
            m_ns["loop_while"],
        )
        cold_cases = [
            ("pre_sub_1", m_ns["pre_sub_1"], (9.0,), 1, 123.0, 3.0),
            ("pre_sub_3", m_ns["pre_sub_3"], (3.0,), 3, 124.0, 5.0),
            ("pre_sub_4", m_ns["pre_sub_4"], (0.0,), 4, 125.0, 0.0),
            ("pre_sub_8", m_ns["pre_sub_8"], (16.0,), 8, 123.0, 4.0),
            ("pre_sub_200", m_ns["pre_sub_200"], (-7.0,), 200, 126.0, 7.0),
        ]

        _V16.enable(warmup=1)
        for _ in range(2):
            _sub_sqrt(1.0)
            _sub_hypot(1.0, 2.0)
            _sub_sin(1.0)
            _sub_fabs(1.0)
            _stop_sin(1.0)
        for _ in range(4):
            self.assertEqual(sub_probe(9.0), 3.0)
            self.assertAlmostEqual(
                loop_probe(8),
                sum(math.sqrt(i + 1.0) + math.hypot(i, 0.5) for i in range(8)),
            )
            self.assertEqual(loop_while(4), 4)
        assert_native_witness(self, _V16.inspect(sub_probe), min_calls=2, label="math_sub_probe")
        assert_native_witness(self, _V16.inspect(loop_probe), min_calls=2, label="math_loop_probe")
        assert_native_witness(self, _V16.inspect(loop_while), min_calls=2, label="math_loop_while")
        rc_before = sys.getrefcount(math)
        for _ in range(200):
            self.assertEqual(sub_probe(9.0), 3.0)
            loop_probe(4)
        self.assertEqual(
            sys.getrefcount(math), rc_before, "math module refcount drifted across native calls"
        )
        orig_cls = math.__class__
        cold_snaps: dict[str, dict[str, Any]] = {}
        try:
            math.__class__ = MathSub
            pre_sub_snap = _V16.inspect(sub_probe)
            pre_lp = _V16.inspect(loop_probe)
            self.assertEqual(
                sub_probe(9.0),
                123.0,
                f"sub_probe(9.0) bypassed MathSub.__getattribute__: {pre_sub_snap}",
            )
            self.assertAlmostEqual(
                loop_probe(4),
                sum(123.0 + 124.0 for _ in range(4)),
            )
            assert_counter_deltas(
                self,
                pre_sub_snap,
                _V16.inspect(sub_probe),
                native_ok_returns=0,
                stock_fallbacks=1,
                deopt_exits=0,
                label="math_sub_fallback",
            )
            assert_counter_deltas(
                self,
                pre_lp,
                _V16.inspect(loop_probe),
                native_ok_returns=0,
                stock_fallbacks=1,
                deopt_exits=0,
                label="math_loop_fallback",
            )
            # First-seen functions across durations crossing MAX_UNSUPPORTED_MISSES (4) must
            # stay retryable with bounded lift attempts while MathSub remains installed.
            for cname, fn, args, reps, sub_want, _ in cold_cases:
                pre_info = _V16.inspect(fn)
                lifts_before = _V16.stats()["lift_attempts"]
                for _ in range(reps):
                    self.assertEqual(fn(*args), sub_want, cname)
                lifts_delta = _V16.stats()["lift_attempts"] - lifts_before
                self.assertEqual(
                    lifts_delta,
                    1,
                    f"{cname} repeated lifts under persistent MathSub: {lifts_delta}",
                )
                cinfo = _V16.inspect(fn)
                assert_counter_deltas(
                    self,
                    pre_info,
                    cinfo,
                    native_ok_returns=0,
                    stock_fallbacks=reps,
                    deopt_exits=0,
                    label=f"{cname}_retry_batch",
                )
                self.assertIs(
                    cinfo["compiled"],
                    False,
                    f"{cname} compiled while math subclassed: {cinfo}",
                )
                cold_snaps[cname] = cinfo
        finally:
            math.__class__ = orig_cls

        # Both warmed and first-seen-under-subclass functions execute natively on first call
        # after class-only restoration (no dictionary write).
        pre_rec = _V16.inspect(sub_probe)
        self.assertEqual(sub_probe(9.0), 3.0)
        assert_counter_deltas(
            self,
            pre_rec,
            _V16.inspect(sub_probe),
            native_ok_returns=1,
            stock_fallbacks=0,
            deopt_exits=0,
            label="math_sub_recover",
        )
        for cname, fn, args, _, _, nat_want in cold_cases:
            self.assertEqual(fn(*args), nat_want, cname)
            cpost = _V16.inspect(fn)
            self.assertIs(cpost["compiled"], True, f"{cname} did not recover: {cpost}")
            assert_counter_deltas(
                self,
                cold_snaps[cname],
                cpost,
                native_ok_returns=1,
                stock_fallbacks=0,
                deopt_exits=0,
                label=f"{cname}_recover",
            )

        # Mid-call class flip on 3.15t exits via SafepointPoll (object_set_class raises
        # eval_breaker 0x20/0x40 in CPython 3.15t) + post-call is_exact_module check.
        if is_ft:
            lo = sum(math.sqrt(i + 1.0) + math.hypot(i, 0.5) for i in range(32))
            hi = sum(123.0 + 124.0 for _ in range(32))
            stop_flip = threading.Event()

            def flipper() -> None:
                while not stop_flip.is_set():
                    math.__class__ = MathSub
                    math.__class__ = orig_cls

            ft = threading.Thread(target=flipper)
            ft.start()
            try:
                for _ in range(16):
                    got = loop_probe(32)
                    self.assertTrue(
                        lo - 1e-9 <= got <= hi + 1e-9,
                        f"loop_probe(32) mid-call flip got={got} "
                        f"outside [{lo - 1e-9}, {hi + 1e-9}]",
                    )
            finally:
                stop_flip.set()
                ft.join(timeout=2.0)
                math.__class__ = orig_cls

            limit = 20_000_000
            Trial = tuple[dict[str, Any], int, dict[str, Any], int]

            def _is_clean_stop_window(pre: dict[str, Any], cp_at_flip: int) -> bool:
                return cp_at_flip == pre["compile_metrics"]["cutpoint_hits"]

            def _pick_stop_trial(
                run_trial: Any, attempts: int = 8
            ) -> Trial:
                obs: list[tuple[int, int, int, dict[str, int]]] = []
                for _ in range(attempts):
                    trial = run_trial()
                    pre, cp_at_flip, post, iters = trial
                    pre_cp = pre["compile_metrics"]["cutpoint_hits"]
                    deltas = {
                        "native_ok_returns": post["native_ok_returns"] - pre["native_ok_returns"],
                        "stock_fallbacks": post["stock_fallbacks"] - pre["stock_fallbacks"],
                        "deopt_exits": post["deopt_exits"] - pre["deopt_exits"],
                        "cutpoint_hits": post["compile_metrics"]["cutpoint_hits"] - pre_cp,
                    }
                    obs.append((pre_cp, cp_at_flip, iters, deltas))
                    assert_counter_deltas(
                        self,
                        pre,
                        post,
                        native_ok_returns=0,
                        stock_fallbacks=1,
                        deopt_exits=0,
                        label=f"loop_while({limit}) cp_at_flip={cp_at_flip} "
                        f"iters={iters} deltas={deltas}",
                    )
                    if _is_clean_stop_window(pre, cp_at_flip):
                        return trial
                self.fail(
                    f"loop_while({limit}) MathStop had no clean window after {attempts} attempts; "
                    f"obs(pre_cp, cp_at_flip, iters, deltas)={obs} "
                    f"(cp_at_flip==-1 means thread never sampled before return)"
                )

            def _run_stop_trial(inject_gc: bool) -> Trial:
                gc.collect()
                pre = _V16.inspect(loop_while)
                started = threading.Event()
                holder: list[int] = [-1]

                def stop_math() -> None:
                    started.wait(timeout=2.0)
                    time.sleep(0.0005)
                    if inject_gc:
                        gc.collect()
                        time.sleep(0.0005)
                    holder[0] = _V16.inspect(loop_while)["compile_metrics"]["cutpoint_hits"]
                    math.__class__ = MathStop

                st = threading.Thread(target=stop_math)
                st.start()
                try:
                    started.set()
                    got = loop_while(limit)
                finally:
                    st.join(timeout=2.0)
                    math.__class__ = orig_cls
                return pre, holder[0], _V16.inspect(loop_while), got

            # Negative control: an unrelated gc.collect() cutpoint before MathStop must be rejected.
            e_pre, e_cp, e_post, e_iters = _run_stop_trial(inject_gc=True)
            assert_counter_deltas(
                self,
                e_pre,
                e_post,
                native_ok_returns=0,
                stock_fallbacks=1,
                deopt_exits=0,
                label=f"injected_gc_control cp_at_flip={e_cp} iters={e_iters}",
            )
            self.assertGreater(
                e_cp,
                e_pre["compile_metrics"]["cutpoint_hits"],
                f"injected gc.collect() did not trigger cutpoint before MathStop: "
                f"pre={e_pre} cp_at_flip={e_cp} post={e_post} iters={e_iters}",
            )
            self.assertFalse(
                _is_clean_stop_window(e_pre, e_cp),
                f"unrelated cutpoint falsely accepted: pre={e_pre} cp_at_flip={e_cp} "
                f"post={e_post} iters={e_iters}",
            )

            # Control: valid early safepoint retries, while any counter mismatch (clean deopt,
            # early deopt, or miscredited early safepoint) aborts immediately without retrying.
            def _mk_snap(nat: int, fb: int, deopt: int, cp: int) -> dict[str, Any]:
                return {
                    "native_ok_returns": nat,
                    "stock_fallbacks": fb,
                    "deopt_exits": deopt,
                    "compile_metrics": {"cutpoint_hits": cp},
                }

            def _assert_rejected(
                trials: list[Trial], pattern: str, label: str
            ) -> None:
                it = iter(trials)
                try:
                    got_trial = _pick_stop_trial(lambda: next(it), attempts=len(trials))
                except AssertionError as exc:
                    self.assertRegex(str(exc), pattern, f"{label}: {exc}")
                else:
                    self.fail(
                        f"{label}: expected rejection on {trials[0 if len(trials) == 2 else 1]}, "
                        f"but _pick_stop_trial returned {got_trial}"
                    )
                self.assertEqual(next(it), clean_good, f"{label}: retry consumed trailing trial")

            early_sp = (_mk_snap(4, 0, 0, 0), 1, _mk_snap(4, 1, 0, 1), 123)
            early_sp_mis = (_mk_snap(4, 0, 0, 0), 1, _mk_snap(5, 0, 0, 1), 123)
            clean_deopt = (_mk_snap(4, 0, 0, 0), 0, _mk_snap(4, 0, 1, 1), 0)
            early_deopt = (_mk_snap(4, 0, 0, 0), 1, _mk_snap(4, 0, 1, 1), 0)
            clean_good = (_mk_snap(4, 0, 0, 0), 0, _mk_snap(4, 1, 0, 1), 0)

            seq_ok = iter([early_sp, clean_good])
            self.assertEqual(_pick_stop_trial(lambda: next(seq_ok), attempts=2), clean_good)
            _assert_rejected(
                [early_sp, clean_deopt, clean_good],
                r"cp_at_flip=0.*'stock_fallbacks': 0, 'deopt_exits': 1",
                "clean_deopt",
            )
            _assert_rejected(
                [early_deopt, clean_good],
                r"cp_at_flip=1.*'stock_fallbacks': 0, 'deopt_exits': 1",
                "early_deopt",
            )
            _assert_rejected(
                [early_sp_mis, clean_good],
                r"cp_at_flip=1.*'native_ok_returns': 1, 'stock_fallbacks': 0",
                "early_sp_miscredited",
            )

            lw_pre, cp_at_flip, lw_post, iters = _pick_stop_trial(
                lambda: _run_stop_trial(inject_gc=False)
            )
            self.assertEqual(
                iters,
                0,
                f"loop_while({limit}) MathStop got={iters} (cp_at_flip={cp_at_flip}): "
                f"pre={lw_pre} post={lw_post}",
            )
            assert_counter_deltas(
                self,
                lw_pre,
                lw_post,
                native_ok_returns=0,
                stock_fallbacks=1,
                deopt_exits=0,
                label="math_while_stw_fallback",
            )
            self.assertGreaterEqual(
                lw_post["compile_metrics"]["cutpoint_hits"]
                - lw_pre["compile_metrics"]["cutpoint_hits"],
                1,
                f"loop_while exited without SafepointPoll cutpoint: pre={lw_pre} post={lw_post}",
            )

        # Stock semantics control (5d07f63 does not lower direct `from math import sqrt` aliases;
        # NOT a native-alias dispatch witness).
        from math import sqrt as direct_sqrt

        d_ns: dict[str, Any] = {"direct_sqrt": direct_sqrt}
        exec("def direct_probe(x): return direct_sqrt(x)", d_ns)
        direct_probe = d_ns["direct_probe"]
        for _ in range(4):
            self.assertEqual(direct_probe(16.0), 4.0)
        di_pre = _V16.inspect(direct_probe)
        self.assertIs(
            di_pre["compiled"],
            False,
            f"stock_semantics_control direct_probe unexpectedly compiled: {di_pre}",
        )
        try:
            math.__class__ = MathSub
            self.assertEqual(direct_probe(16.0), 4.0)
        finally:
            math.__class__ = orig_cls

    def _build_c_probe(self, tmp: str, name: str, source: str) -> Any:
        import ctypes
        import pathlib
        import subprocess
        import sys
        import sysconfig

        lib = pathlib.Path(tmp) / f"{name}.so"
        link = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
        flags = ["-DPy_GIL_DISABLED"] if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled() else []
        subprocess.run(
            ["cc", "-fPIC", *link, *flags, "-I", sysconfig.get_path("include"), "-x", "c", "-", "-o", str(lib)],
            input=source,
            text=True,
            check=True,
        )
        return ctypes.PyDLL(str(lib))

    def test_watcher_exhaustion_fails_closed(self) -> None:
        """Exhausting either watcher table keeps V16 strictly stock until a slot is freed."""
        import ctypes
        import subprocess
        import sys
        import tempfile
        import textwrap

        source = r"""
        #include <Python.h>
        static int g_dids[16], g_nd = 0;
        static int g_fids[16], g_nf = 0;
        static int noop_dict(PyDict_WatchEvent e, PyObject *d, PyObject *k, PyObject *v) {
            (void)e; (void)d; (void)k; (void)v; return 0;
        }
        static int noop_func(PyFunction_WatchEvent e, PyFunctionObject *f, PyObject *v) {
            (void)e; (void)f; (void)v; return 0;
        }
        int exhaust_dict(void) {
            while (g_nd < 16) {
                int id = PyDict_AddWatcher(noop_dict);
                if (id < 0) { PyErr_Clear(); break; }
                g_dids[g_nd++] = id;
            }
            return g_nd;
        }
        int exhaust_func(void) {
            while (g_nf < 16) {
                int id = PyFunction_AddWatcher(noop_func);
                if (id < 0) { PyErr_Clear(); break; }
                g_fids[g_nf++] = id;
            }
            return g_nf;
        }
        void release_one_dict(void) { if (g_nd > 0) PyDict_ClearWatcher(g_dids[--g_nd]); }
        void release_one_func(void) { if (g_nf > 0) PyFunction_ClearWatcher(g_fids[--g_nf]); }
        void release_all(void) {
            while (g_nd > 0) PyDict_ClearWatcher(g_dids[--g_nd]);
            while (g_nf > 0) PyFunction_ClearWatcher(g_fids[--g_nf]);
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            self._build_c_probe(tmp, "watch_exhaust", source)
            script = textwrap.dedent("""
                import ctypes, importlib, sys
                def check(ok, msg=""):
                    if not ok:
                        raise AssertionError(msg)
                def expect_eq(actual, expected, op):
                    if actual != expected:
                        raise AssertionError(f"{op}: expected={expected!r} actual={actual!r}")
                mod_name, lib_path, mode = sys.argv[1], sys.argv[2], sys.argv[3]
                lib = ctypes.PyDLL(lib_path)
                lib.exhaust_dict.restype = ctypes.c_int
                lib.exhaust_func.restype = ctypes.c_int
                v16 = importlib.import_module(mod_name)
                try:
                    n = lib.exhaust_dict() if mode == "dict" else lib.exhaust_func()
                    check(n > 0, f"{mode}: exhausted count={n!r}")
                    for attempt in range(4):
                        v16.enable(warmup=1)
                        expect_eq(v16.is_enabled(), False, f"{mode} enable#{attempt} is_enabled")
                    def f(x): return x + 1
                    def alt(x): return x + 10
                    expect_eq(f(5), 6, f"{mode} f(5)")
                    compile_fn = getattr(v16, "compile", None) or v16._v16.compile
                    expect_eq(compile_fn(f), False, f"{mode} compile(f)")
                    call = getattr(v16, "call", None) or v16._v16.call
                    expect_eq(call(f, 5), 6, f"{mode} call(f, 5)")
                    expect_eq(v16._v16._begin_verify(f), 0, f"{mode} _begin_verify(f)")
                    info = v16.inspect(f)
                    expect_eq(info["vectorcall_bound"], False, f"{mode} inspect(f).vectorcall_bound info={info!r}")
                    expect_eq(info["compiled"], False, f"{mode} inspect(f).compiled info={info!r}")
                    expect_eq(info["native_ok_returns"], 0, f"{mode} inspect(f).native_ok_returns info={info!r}")
                    stats = v16.stats()
                    expect_eq(stats["tracked_functions"], 0, f"{mode} stats.tracked_functions stats={stats!r}")
                    f.__code__ = alt.__code__
                    expect_eq(f(5), 15, f"{mode} f(5) after __code__ swap")
                    if mode == "dict":
                        lib.release_one_dict()
                    else:
                        lib.release_one_func()
                    v16.enable(warmup=1)
                    expect_eq(v16.is_enabled(), True, f"{mode} recovery is_enabled")
                    def g(x): return x + 2
                    expect_eq(g(5), 7, f"{mode} g(5)")
                    expect_eq(g(6), 8, f"{mode} g(6)")
                    gi = v16.inspect(g)
                    check(gi["native_ok_returns"] > 0, f"{mode} g native_ok_returns expected > 0 got {gi!r}")
                    expect_eq(gi["stock_fallbacks"], 0, f"{mode} g.stock_fallbacks info={gi!r}")
                    expect_eq(gi["deopt_exits"], 0, f"{mode} g.deopt_exits info={gi!r}")
                finally:
                    v16.disable()
                    lib.release_all()
            """)
            lib_path = os.path.join(tmp, "watch_exhaust.so")
            for mode in ("dict", "func"):
                proc = subprocess.run(
                    [sys.executable, "-c", script, _V16.__name__, lib_path, mode],
                    env={**os.environ, "V16": "0"},
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"watcher exhaust mode={mode} stdout={proc.stdout!r} stderr={proc.stderr!r}",
                )

    def test_recursion_boundary_matches_stock(self) -> None:
        """Cold, hot, wide, loop, and explicit calls match stock RecursionError with 0 credit."""
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent("""
            import importlib, sys
            def check(ok, msg=""):
                if not ok:
                    raise AssertionError(msg)
            def expect_eq(actual, expected, op):
                if actual != expected:
                    raise AssertionError(f"{op}: expected={expected!r} actual={actual!r}")
            v16 = importlib.import_module(sys.argv[1])
            call = getattr(v16, "call", None) or v16._v16.call
            def leaf(x): return x + 1
            def loop_leaf(x):
                s = 0
                for i in range(x):
                    s += i
                return s
            def wide(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11):
                return a0 + a11
            def drive_direct(d, fn, kind):
                if d > 0:
                    return drive_direct(d - 1, fn, kind)
                if kind == "leaf":
                    return fn(3)
                if kind == "loop":
                    return fn(4)
                if kind == "wide":
                    return fn(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
                if kind == "explicit":
                    return call(fn, 3)
                return fn()
            def run_case(d, fn, kind):
                try:
                    return ("ok", drive_direct(d, fn, kind))
                except RecursionError:
                    return ("exc", "RecursionError")
            def shallow_ctrl(): return 1
            cases = [
                ("leaf", leaf, (3,)),
                ("loop", loop_leaf, (4,)),
                ("wide", wide, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)),
                ("explicit", leaf, (3,)),
            ]
            # Collect stock baseline BEFORE enabling V16 so enabled checks hit hot_cache directly.
            stock = {}
            old = sys.getrecursionlimit()
            try:
                sys.setrecursionlimit(40)
                for name, fn, _ in cases:
                    kind = "leaf" if name == "explicit" else name
                    stock[name] = {d: run_case(d, fn, kind) for d in range(25, 40)}
            finally:
                sys.setrecursionlimit(old)

            v16.enable(warmup=1)
            for name, fn, args in cases:
                pre_w = v16.inspect(fn)
                for _ in range(4):
                    if name == "explicit":
                        call(fn, *args)
                    else:
                        fn(*args)
                post_w = v16.inspect(fn)
                check(
                    post_w["native_ok_returns"] - pre_w["native_ok_returns"] >= 4,
                    f"{name} warmup native_ok delta: pre={pre_w!r} post={post_w!r}",
                )
                expect_eq(post_w["stock_fallbacks"] - pre_w["stock_fallbacks"], 0, f"{name} warmup fb delta post={post_w!r}")
                expect_eq(post_w["deopt_exits"] - pre_w["deopt_exits"], 0, f"{name} warmup deopt delta post={post_w!r}")
            is_ft = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()
            hot_before = v16.stats().get("direct_hot_hits", 0)
            old = sys.getrecursionlimit()
            try:
                sys.setrecursionlimit(40)
                for name, fn, _ in cases:
                    saw_ok = saw_exc = saw_boundary = False
                    for d in range(25, 40):
                        want = stock[name][d]
                        pre = v16.inspect(fn)
                        got = run_case(d, fn, name)
                        post = v16.inspect(fn)
                        expect_eq(got, want, f"{name}(d={d})")
                        if want[0] == "ok":
                            saw_ok = True
                            expect_eq(post["native_ok_returns"] - pre["native_ok_returns"], 1, f"{name}(d={d}) native_ok delta")
                        else:
                            saw_exc = True
                            expect_eq(post["native_ok_returns"], pre["native_ok_returns"], f"{name}(d={d}) exc native_ok")
                            if not saw_boundary:
                                ctrl = run_case(d - 1, shallow_ctrl, "ctrl")
                                expect_eq(ctrl[0], "ok", f"{name} ctrl(d={d - 1}) full={ctrl!r}")
                                saw_boundary = True
                    check(saw_ok and saw_exc, f"{name}: saw_ok={saw_ok} saw_exc={saw_exc}")
                if is_ft:
                    hot_after = v16.stats().get("direct_hot_hits", 0)
                    check(hot_after > hot_before, f"3.15t direct_hot_hits: before={hot_before} after={hot_after}")
                # Cold uncompiled function at exact failing depth must also get 0 native credit.
                def cold_leaf(x): return x + 7
                d_fail = -1
                for d in range(25, 40):
                    if run_case(d, shallow_ctrl, "ctrl")[0] == "exc":
                        d_fail = d
                        break
                check(d_fail >= 25, f"failed to find recursion boundary: d_fail={d_fail}")
                pre_c = v16.inspect(cold_leaf)
                got_cold = run_case(d_fail, cold_leaf, "leaf")
                post_c = v16.inspect(cold_leaf)
                expect_eq(got_cold, ("exc", "RecursionError"), f"cold_leaf(d={d_fail})")
                expect_eq(post_c["native_ok_returns"], pre_c["native_ok_returns"], f"cold_leaf(d={d_fail}) native_ok")
                expect_eq(post_c["native_ok_returns"], 0, f"cold_leaf(d={d_fail}) native_ok==0")
                # Under v16.disabled(), failing depth must leave all 3 counters untouched.
                with v16.disabled():
                    pre_dis = v16.inspect(leaf)
                    got_dis = run_case(d_fail, leaf, "leaf")
                    post_dis = v16.inspect(leaf)
                expect_eq(got_dis, ("exc", "RecursionError"), f"disabled leaf(d={d_fail})")
                for field in ("native_ok_returns", "stock_fallbacks", "deopt_exits"):
                    expect_eq(post_dis[field] - pre_dis[field], 0, f"disabled leaf(d={d_fail}) {field} delta")
                # After resuming, failing depth still raises with 0 native credit; d_fail-1 runs natively.
                pre_res = v16.inspect(leaf)
                got_res = run_case(d_fail, leaf, "leaf")
                post_res = v16.inspect(leaf)
                expect_eq(got_res, ("exc", "RecursionError"), f"resumed leaf(d={d_fail})")
                expect_eq(post_res["native_ok_returns"] - pre_res["native_ok_returns"], 0, f"resumed leaf(d={d_fail}) native_ok delta")
                pre_ok = v16.inspect(leaf)
                got_ok = run_case(d_fail - 1, leaf, "leaf")
                post_ok = v16.inspect(leaf)
                expect_eq(got_ok, stock["leaf"][d_fail - 1], f"resumed leaf(d={d_fail - 1})")
                expect_eq(post_ok["native_ok_returns"] - pre_ok["native_ok_returns"], 1, f"resumed leaf(d={d_fail - 1}) native_ok delta")
            finally:
                sys.setrecursionlimit(old)
                v16.disable()
        """)
        proc = subprocess.run(
            [sys.executable, "-c", script, _V16.__name__],
            env={**os.environ, "V16": "0"},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"recursion boundary stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )

    def test_foreign_vectorcall_refused_and_kept(self) -> None:
        """Foreign vectorcalls are refused, never clobbered across restore ops, and versioned safely."""
        import subprocess
        import sys
        import tempfile
        import textwrap

        source = r"""
        #include <Python.h>
        #include <stdint.h>
        static vectorcallfunc g_target_vc = NULL;
        static PyObject *g_target_fn = NULL;
        static int g_inv_saw_same = -1;
        static int g_install_on_inv = 0;
        static PyObject *foreign_add1000(PyObject *c, PyObject *const *a, size_t nf, PyObject *kw) {
            (void)c; (void)kw;
            if (PyVectorcall_NARGS(nf) != 1 || !PyLong_CheckExact(a[0])) return NULL;
            return PyLong_FromLongLong(PyLong_AsLongLong(a[0]) + 1000);
        }
        static PyObject *foreign_add2000(PyObject *c, PyObject *const *a, size_t nf, PyObject *kw) {
            (void)c; (void)kw;
            if (PyVectorcall_NARGS(nf) != 1 || !PyLong_CheckExact(a[0])) return NULL;
            return PyLong_FromLongLong(PyLong_AsLongLong(a[0]) + 2000);
        }
        void install_foreign(PyObject *fn, int kind) {
            PyFunction_SetVectorcall((PyFunctionObject *)fn, kind == 1 ? foreign_add1000 : foreign_add2000);
        }
        uint32_t get_func_version(PyObject *fn) {
            return ((PyFunctionObject *)fn)->func_version;
        }
        static int watch_inv(PyFunction_WatchEvent ev, PyFunctionObject *fn, PyObject *nv) {
            (void)nv;
            if (ev == PyFunction_EVENT_MODIFY_CODE && (PyObject *)fn == g_target_fn) {
                g_inv_saw_same = (fn->vectorcall == g_target_vc) ? 1 : 0;
                if (g_install_on_inv) {
                    PyFunction_SetVectorcall(fn, g_install_on_inv == 1 ? foreign_add1000 : foreign_add2000);
                }
            }
            return 0;
        }
        int arm_inv_watch(PyObject *fn, int install_kind) {
            g_target_fn = fn;
            g_target_vc = ((PyFunctionObject *)fn)->vectorcall;
            g_inv_saw_same = -1;
            g_install_on_inv = install_kind;
            return PyFunction_AddWatcher(watch_inv);
        }
        int inv_saw_same(void) { return g_inv_saw_same; }
        void clear_inv_watch(int id) {
            if (id >= 0) PyFunction_ClearWatcher(id);
            g_target_fn = NULL;
            g_install_on_inv = 0;
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            self._build_c_probe(tmp, "foreign_vc", source)
            script = textwrap.dedent("""
                import ctypes, importlib, sys, threading
                def check(ok, msg=""):
                    if not ok:
                        raise AssertionError(msg)
                def expect_eq(actual, expected, op):
                    if actual != expected:
                        raise AssertionError(f"{op}: expected={expected!r} actual={actual!r}")
                is_ft = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()
                lib = ctypes.PyDLL(sys.argv[2])
                lib.install_foreign.argtypes = [ctypes.py_object, ctypes.c_int]
                lib.get_func_version.argtypes = [ctypes.py_object]
                lib.get_func_version.restype = ctypes.c_uint32
                lib.arm_inv_watch.argtypes = [ctypes.py_object, ctypes.c_int]
                lib.arm_inv_watch.restype = ctypes.c_int
                lib.inv_saw_same.restype = ctypes.c_int
                lib.clear_inv_watch.argtypes = [ctypes.c_int]
                v16 = importlib.import_module(sys.argv[1])
                call = getattr(v16, "call", None) or v16._v16.call
                compile_fn = getattr(v16, "compile", None) or v16._v16.compile
                # 1. Pre-existing foreign owner refused across enable, compile, call, and verify.
                def f_pre(x): return x + 1
                lib.install_foreign(f_pre, 1)
                v16.enable(warmup=1)
                expect_eq(f_pre(5), 1005, "f_pre(5) initial")
                expect_eq(compile_fn(f_pre), False, "compile(f_pre)")
                expect_eq(call(f_pre, 5), 1005, "call(f_pre, 5)")
                expect_eq(v16._v16._begin_verify(f_pre), 0, "_begin_verify(f_pre)")
                fi = v16.inspect(f_pre)
                expect_eq(fi["compiled"], False, f"f_pre.compiled info={fi!r}")
                expect_eq(fi["native_ok_returns"], 0, f"f_pre.native_ok_returns info={fi!r}")
                expect_eq(fi["vectorcall_bound"], False, f"f_pre.vectorcall_bound info={fi!r}")
                v16.disable()
                expect_eq(f_pre(5), 1005, "f_pre(5) post disable")
                # 2. Pre-specialized call site + func_version transition on hook attachment.
                def v_fn(x): return x + 3
                def call_v(n):
                    s = 0
                    for i in range(n):
                        s += v_fn(i)
                    return s
                want_v = call_v(60)
                ver_before = lib.get_func_version(v_fn)
                check(ver_before > 1, f"expected versioned v_fn before enable, got {ver_before!r}")
                v16.enable(warmup=1)
                expect_eq(compile_fn(v_fn), True, "compile(v_fn)")
                ver_after = lib.get_func_version(v_fn)
                expect_eq(ver_after, 1, f"v_fn func_version after bind (before={ver_before})")
                got_v = call_v(60)
                expect_eq(got_v, want_v, "call_v(60)")
                vi = v16.inspect(v_fn)
                check(vi["native_ok_returns"] >= 60, f"v_fn native_ok_returns expected >= 60 got {vi!r}")
                expect_eq(vi["stock_fallbacks"], 0, f"v_fn.stock_fallbacks info={vi!r}")
                expect_eq(vi["deopt_exits"], 0, f"v_fn.deopt_exits info={vi!r}")
                # 3. Later foreign owner is never overwritten across disable, re-enable, or end_verify.
                def g_late(x): return x + 1
                g_pre = v16.inspect(g_late)
                expect_eq(g_late(5), 6, "g_late(5) warmup")
                expect_eq(g_late(6), 7, "g_late(6) warmup")
                gi = v16.inspect(g_late)
                check(gi["native_ok_returns"] - g_pre["native_ok_returns"] >= 2, f"g_late native_ok delta pre={g_pre!r} post={gi!r}")
                expect_eq(gi["stock_fallbacks"] - g_pre["stock_fallbacks"], 0, f"g_late fb delta post={gi!r}")
                expect_eq(gi["deopt_exits"] - g_pre["deopt_exits"], 0, f"g_late deopt delta post={gi!r}")
                lib.install_foreign(g_late, 2)
                expect_eq(g_late(5), 2005, "g_late(5) foreign")
                v16.disable()
                expect_eq(g_late(5), 2005, "g_late(5) post disable")
                v16.enable(warmup=1)
                expect_eq(g_late(5), 2005, "g_late(5) post re-enable")
                def g_ver(x): return x + 4
                expect_eq(g_ver(5), 9, "g_ver(5) warmup")
                tok = v16._v16._begin_verify(g_ver)
                check(tok != 0, f"_begin_verify(g_ver) returned {tok!r}")
                lib.install_foreign(g_ver, 2)
                v16._v16._end_verify(g_ver, tok)
                expect_eq(g_ver(5), 2005, "g_ver(5) after _end_verify")
                # 4. INVALIDATE defers unhook AND foreign install inside INVALIDATE survives restore.
                def h_inv(x): return x + 1
                def h_alt(x): return x + 50
                h0 = v16.inspect(h_inv)
                expect_eq(h_inv(5), 6, "h_inv(5) warmup")
                expect_eq(h_inv(6), 7, "h_inv(6) warmup")
                h_pre = v16.inspect(h_inv)
                check(h_pre["native_ok_returns"] - h0["native_ok_returns"] >= 2, f"h_inv native_ok delta pre={h0!r} post={h_pre!r}")
                expect_eq(h_pre["stock_fallbacks"] - h0["stock_fallbacks"], 0, f"h_inv fb delta post={h_pre!r}")
                expect_eq(h_pre["deopt_exits"] - h0["deopt_exits"], 0, f"h_inv deopt delta post={h_pre!r}")
                wid = lib.arm_inv_watch(h_inv, 0)
                check(wid >= 0, f"arm_inv_watch(h_inv, 0) returned {wid!r}")
                try:
                    h_inv.__code__ = h_alt.__code__
                    expect_eq(lib.inv_saw_same(), 1, "h_inv INVALIDATE mutated vectorcall")
                    expect_eq(h_inv(5), 55, "h_inv(5) new body")
                    hi = v16.inspect(h_inv)
                    expect_eq(hi["compiled"], False, f"h_inv.compiled info={hi!r}")
                    expect_eq(hi["native_ok_returns"], h_pre["native_ok_returns"], f"h_inv.native_ok_returns info={hi!r}")
                    if not is_ft:
                        expect_eq(hi["vectorcall_bound"], False, f"h_inv.vectorcall_bound info={hi!r}")
                        events = []
                        class Token:
                            def __del__(self):
                                events.append(1)
                        def tok_fn(x): return x + 1
                        def tok_repl(x):
                            del x
                            return len(events)
                        expect_eq(tok_fn(5), 6, "tok_fn(5) warmup")
                        expect_eq(tok_fn(6), 7, "tok_fn(6) warmup")
                        tok_fn.__code__ = tok_repl.__code__
                        # Call #1 runs through the deferred hook (funcobject.h:160 says callbacks
                        # should not modify func) and restores _PyFunction_Vectorcall.
                        events.clear()
                        _ = tok_fn(Token())
                        expect_eq(len(events), 1, "tok_fn(Token()) #1 events_after")
                        expect_eq(v16.inspect(tok_fn)["vectorcall_bound"], False, "tok_fn vectorcall_bound after #1")
                        # Call #2 executes unhooked CPython CALL directly so del x runs immediately.
                        events.clear()
                        expect_eq(tok_fn(Token()), 1, "tok_fn(Token()) #2 immediate __del__")
                        expect_eq(len(events), 1, "tok_fn(Token()) #2 events_after")
                finally:
                    lib.clear_inv_watch(wid)
                def h_race(x): return x + 1
                expect_eq(h_race(5), 6, "h_race(5) warmup")
                expect_eq(h_race(6), 7, "h_race(6) warmup")
                wid2 = lib.arm_inv_watch(h_race, 2)
                check(wid2 >= 0, f"arm_inv_watch(h_race, 2) returned {wid2!r}")
                try:
                    h_race.__code__ = h_alt.__code__
                    expect_eq(lib.inv_saw_same(), 1, "h_race INVALIDATE mutated vectorcall")
                    expect_eq(h_race(5), 2005, "h_race(5) foreign installed during INVALIDATE")
                finally:
                    lib.clear_inv_watch(wid2)
                # 5. On 3.15t, competing foreign setter survives concurrent restore/toggle churn.
                if is_ft:
                    def g_mt(x): return x + 1
                    def g_mt_alt(x): return x + 99
                    expect_eq(g_mt(5), 6, "g_mt(5) warmup")
                    expect_eq(g_mt(6), 7, "g_mt(6) warmup")
                    started = threading.Event()
                    installed = threading.Event()
                    done = threading.Event()
                    errs = []
                    post_iters = [0]
                    def churn():
                        try:
                            started.set()
                            for i in range(200):
                                if installed.is_set() and post_iters[0] >= 20:
                                    break
                                v16.disable()
                                v16.enable(warmup=1)
                                tok_mt = v16._v16._begin_verify(g_mt)
                                if tok_mt:
                                    v16._v16._end_verify(g_mt, tok_mt)
                                if i == 10:
                                    g_mt.__code__ = g_mt_alt.__code__
                                compile_fn(g_mt)
                                if installed.is_set():
                                    post_iters[0] += 1
                                    got_mt = g_mt(5)
                                    if got_mt != 2005:
                                        errs.append(("churn", i, got_mt))
                                        break
                        except BaseException as exc:
                            errs.append(("churn_exc", repr(exc)))
                        finally:
                            done.set()
                    t = threading.Thread(target=churn)
                    t.start()
                    check(started.wait(timeout=5), "3.15t churn thread failed to start")
                    lib.install_foreign(g_mt, 2)
                    installed.set()
                    while not done.is_set():
                        got_mt = g_mt(5)
                        if got_mt != 2005:
                            errs.append(("main", got_mt))
                            break
                    t.join(timeout=15)
                    check(not t.is_alive(), "3.15t churn thread hung")
                    check(post_iters[0] >= 20, f"3.15t churn post_iters={post_iters[0]} < 20")
                    expect_eq(errs, [], "3.15t concurrent foreign setter")
                    expect_eq(g_mt(5), 2005, "g_mt(5) after churn finished")
                # 6. verify() while disabled must allow later enable() to execute natively
                #    without another verify()/compile(), while preserving intervening foreign owners.
                v16.disable()
                tracked_pre = v16.stats()["tracked_functions"]
                def v_dis(x): return x + 7
                def v_for(x): return x + 8
                globals()["v_dis"] = v_dis
                globals()["v_for"] = v_for
                tok_d = v16._v16._begin_verify(v_dis)
                check(tok_d != 0, f"_begin_verify(v_dis) returned {tok_d!r}")
                expect_eq(v_dis(5), 12, "v_dis(5) during verify")
                v16._v16._end_verify(v_dis, tok_d)
                expect_eq(v16.stats()["tracked_functions"], tracked_pre, "v_dis leaked record after verify while disabled")
                if not is_ft:
                    expect_eq(v16.inspect(v_dis)["vectorcall_bound"], False, "v_dis vectorcall_bound after disabled verify")
                tok_f = v16._v16._begin_verify(v_for)
                check(tok_f != 0, f"_begin_verify(v_for) returned {tok_f!r}")
                v16._v16._end_verify(v_for, tok_f)
                lib.install_foreign(v_for, 2)
                v16.enable(warmup=1)
                expect_eq(v_dis(5), 12, "v_dis(5) post-enable #1")
                expect_eq(v_dis(6), 13, "v_dis(6) post-enable #2")
                vdi = v16.inspect(v_dis)
                check(vdi["native_ok_returns"] >= 2, f"v_dis native_ok_returns expected >= 2 got {vdi!r}")
                expect_eq(vdi["stock_fallbacks"], 0, f"v_dis.stock_fallbacks info={vdi!r}")
                expect_eq(vdi["deopt_exits"], 0, f"v_dis.deopt_exits info={vdi!r}")
                expect_eq(v_for(5), 2005, "v_for(5) foreign after disabled verify + enable")
                vfi = v16.inspect(v_for)
                expect_eq(vfi["compiled"], False, f"v_for.compiled info={vfi!r}")
                expect_eq(vfi["native_ok_returns"], 0, f"v_for.native_ok_returns info={vfi!r}")
                v16.disable()
            """)
            lib_path = os.path.join(tmp, "foreign_vc.so")
            proc = subprocess.run(
                [sys.executable, "-c", script, _V16.__name__, lib_path],
                env={**os.environ, "V16": "0"},
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"foreign vc stdout={proc.stdout!r} stderr={proc.stderr!r}",
            )

    def test_stock_probe_retry_and_reentry(self) -> None:
        """Transient stock-probe OOM retries cleanly and reentrant CREATE compile cannot deadlock."""
        import subprocess
        import sys
        import tempfile
        import textwrap

        source = r"""
        #include <Python.h>
        #include <stdatomic.h>
        #include <time.h>
        static PyMemAllocatorEx g_orig;
        static atomic_int g_armed = 0;
        static atomic_int g_seq = 0;
        static atomic_int g_fail_at = -1;
        static atomic_int g_fail_left = 0;
        static atomic_int g_saw_fail = 0;
        static atomic_int g_init_create = 0;
        static atomic_int g_reentry_armed = 0;
        static atomic_int g_reentry_fired = 0;
        static atomic_int g_reentry_res = -9;
        static atomic_int g_t2_go = 0;
        static atomic_int g_t2_done = 0;
        static atomic_int g_t2_res = -9;
        static atomic_int g_release_gil = 0;
        static PyObject *g_compile_fn = NULL;
        static PyObject *g_other_fn = NULL;
        static int g_wid = -1;
        static void sleep_ms(long ms) {
            struct timespec ts = {ms / 1000, (ms % 1000) * 1000000L};
            nanosleep(&ts, NULL);
        }
        static int is_stock_probe_fn(PyFunctionObject *fn) {
            int prev = atomic_exchange(&g_armed, 0);
            PyObject *code = PyFunction_GetCode((PyObject *)fn);
            int eq = 0;
            if (code != NULL) {
                PyObject *fname = PyObject_GetAttrString(code, "co_filename");
                PyObject *cname = PyObject_GetAttrString(code, "co_name");
                if (fname == NULL || cname == NULL) {
                    PyErr_Clear();
                } else {
                    eq = PyUnicode_Check(fname) && PyUnicode_CompareWithASCIIString(fname, "v16") == 0 &&
                         PyUnicode_Check(cname) && PyUnicode_CompareWithASCIIString(cname, "<stock>") == 0;
                }
                Py_XDECREF(fname);
                Py_XDECREF(cname);
            }
            atomic_store(&g_armed, prev);
            return eq;
        }
        static void *wrap_malloc(void *ctx, size_t size) {
            (void)ctx;
            if (atomic_load(&g_armed)) {
                int s = atomic_fetch_add(&g_seq, 1) + 1;
                if (s == atomic_load(&g_fail_at) && atomic_load(&g_fail_left) > 0) {
                    atomic_fetch_sub(&g_fail_left, 1);
                    atomic_store(&g_saw_fail, 1);
                    return NULL;
                }
            }
            return g_orig.malloc(g_orig.ctx, size);
        }
        static void *wrap_calloc(void *ctx, size_t n, size_t sz) {
            (void)ctx;
            if (atomic_load(&g_armed)) {
                int s = atomic_fetch_add(&g_seq, 1) + 1;
                if (s == atomic_load(&g_fail_at) && atomic_load(&g_fail_left) > 0) {
                    atomic_fetch_sub(&g_fail_left, 1);
                    atomic_store(&g_saw_fail, 1);
                    return NULL;
                }
            }
            return g_orig.calloc(g_orig.ctx, n, sz);
        }
        static void *wrap_realloc(void *ctx, void *p, size_t sz) {
            (void)ctx;
            return g_orig.realloc(g_orig.ctx, p, sz);
        }
        static void wrap_free(void *ctx, void *p) {
            (void)ctx;
            g_orig.free(g_orig.ctx, p);
        }
        void install_oom(void) {
            PyMem_GetAllocator(PYMEM_DOMAIN_OBJ, &g_orig);
            PyMemAllocatorEx w = {NULL, wrap_malloc, wrap_calloc, wrap_realloc, wrap_free};
            PyMem_SetAllocator(PYMEM_DOMAIN_OBJ, &w);
        }
        void uninstall_oom(void) {
            atomic_store(&g_armed, 0);
            PyMem_SetAllocator(PYMEM_DOMAIN_OBJ, &g_orig);
        }
        void arm_oom(int fail_at, int count) {
            atomic_store(&g_seq, 0);
            atomic_store(&g_fail_at, fail_at);
            atomic_store(&g_fail_left, count);
            atomic_store(&g_saw_fail, 0);
            atomic_store(&g_armed, 1);
        }
        int disarm_oom(void) {
            atomic_store(&g_armed, 0);
            return atomic_load(&g_seq);
        }
        int saw_fail(void) { return atomic_load(&g_saw_fail); }
        int saw_init_create(void) { return atomic_load(&g_init_create); }
        static int watch_create(PyFunction_WatchEvent ev, PyFunctionObject *fn, PyObject *nv) {
            (void)nv;
            if (ev != PyFunction_EVENT_CREATE || !is_stock_probe_fn(fn)) return 0;
            if (atomic_load(&g_armed)) {
                atomic_fetch_add(&g_init_create, 1);
                return 0;
            }
            if (!atomic_exchange(&g_reentry_armed, 0)) return 0;
            atomic_store(&g_reentry_fired, 1);
            PyObject *r = PyObject_CallOneArg(g_compile_fn, g_other_fn);
            if (r == NULL) {
                atomic_store(&g_reentry_res, -1);
                PyErr_Clear();
            } else {
                atomic_store(&g_reentry_res, r == Py_False ? 0 : 1);
                Py_DECREF(r);
            }
            if (atomic_load(&g_release_gil)) {
                PyThreadState *ts = PyEval_SaveThread();
                atomic_store(&g_t2_go, 1);
                for (int i = 0; i < 500 && !atomic_load(&g_t2_done); ++i) {
                    sleep_ms(10);
                }
                PyEval_RestoreThread(ts);
            }
            return 0;
        }
        int arm_init_watch(void) {
            atomic_store(&g_init_create, 0);
            if (g_wid < 0) g_wid = PyFunction_AddWatcher(watch_create);
            return g_wid;
        }
        int arm_reentry(PyObject *compile_fn, PyObject *other_fn, int release_gil) {
            Py_XDECREF(g_compile_fn);
            Py_XDECREF(g_other_fn);
            g_compile_fn = Py_NewRef(compile_fn);
            g_other_fn = Py_NewRef(other_fn);
            atomic_store(&g_reentry_fired, 0);
            atomic_store(&g_reentry_res, -9);
            atomic_store(&g_t2_go, 0);
            atomic_store(&g_t2_done, 0);
            atomic_store(&g_t2_res, -9);
            atomic_store(&g_release_gil, release_gil);
            if (g_wid < 0) g_wid = PyFunction_AddWatcher(watch_create);
            atomic_store(&g_reentry_armed, 1);
            return g_wid;
        }
        int wait_t2_go(void) {
            int ok = 0;
            PyThreadState *ts = PyEval_SaveThread();
            for (int i = 0; i < 500; ++i) {
                if (atomic_load(&g_t2_go)) { ok = 1; break; }
                sleep_ms(5);
            }
            PyEval_RestoreThread(ts);
            return ok;
        }
        void mark_t2_done(int res) {
            atomic_store(&g_t2_res, res);
            atomic_store(&g_t2_done, 1);
        }
        int t2_done(void) { return atomic_load(&g_t2_done); }
        int t2_res(void) { return atomic_load(&g_t2_res); }
        int reentry_fired(void) { return atomic_load(&g_reentry_fired); }
        int reentry_res(void) { return atomic_load(&g_reentry_res); }
        void clear_reentry(void) {
            atomic_store(&g_reentry_armed, 0);
            atomic_store(&g_release_gil, 0);
            if (g_wid >= 0) { PyFunction_ClearWatcher(g_wid); g_wid = -1; }
            Py_CLEAR(g_compile_fn);
            Py_CLEAR(g_other_fn);
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            self._build_c_probe(tmp, "probe_oom", source)
            child = textwrap.dedent("""
                import ctypes, importlib, importlib.machinery, sys, threading
                def expect_eq(actual, expected, op):
                    if actual != expected:
                        raise AssertionError(f"{op}: expected={expected!r} actual={actual!r}")
                mod_name, lib_path, fail_at = sys.argv[1], sys.argv[2], int(sys.argv[3])
                lib = ctypes.PyDLL(lib_path)
                lib.arm_oom.argtypes = [ctypes.c_int, ctypes.c_int]
                lib.disarm_oom.restype = ctypes.c_int
                lib.saw_fail.restype = ctypes.c_int
                lib.saw_init_create.restype = ctypes.c_int
                lib.arm_init_watch.restype = ctypes.c_int
                lib.arm_reentry.argtypes = [ctypes.py_object, ctypes.py_object, ctypes.c_int]
                lib.arm_reentry.restype = ctypes.c_int
                lib.wait_t2_go.restype = ctypes.c_int
                lib.mark_t2_done.argtypes = [ctypes.c_int]
                lib.t2_done.restype = ctypes.c_int
                lib.t2_res.restype = ctypes.c_int
                lib.reentry_fired.restype = ctypes.c_int
                lib.reentry_res.restype = ctypes.c_int
                target_ext = f"{mod_name}._v16"
                if lib.arm_init_watch() < 0:
                    raise AssertionError("arm_init_watch failed")
                lib.install_oom()
                class WrapFinder:
                    def find_spec(self, fullname, path, target=None):
                        if fullname != target_ext:
                            return None
                        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
                        if spec is None or spec.loader is None:
                            return spec
                        orig_exec = spec.loader.exec_module
                        def exec_wrapped(module):
                            lib.arm_oom(fail_at, 1)
                            try:
                                orig_exec(module)
                            finally:
                                seq = lib.disarm_oom()
                                if fail_at == 0:
                                    print(f"SEQ={seq}")
                        spec.loader.exec_module = exec_wrapped
                        return spec
                sys.meta_path.insert(0, WrapFinder())
                try:
                    try:
                        v16 = importlib.import_module(mod_name)
                    except BaseException as exc:
                        if lib.saw_init_create():
                            print("STOP_PAST_PROBE")
                            sys.exit(0)
                        if isinstance(exc, MemoryError):
                            print("IMPORT_OOM")
                            sys.exit(0)
                        raise
                    finally:
                        sys.meta_path.pop(0)
                    if fail_at == 0:
                        if lib.saw_init_create() != 1:
                            raise AssertionError(f"baseline init_create expected=1 actual={lib.saw_init_create()}")
                        sys.exit(0)
                    if lib.saw_init_create():
                        print("STOP_PAST_PROBE")
                        sys.exit(0)
                    if not lib.saw_fail():
                        print("NO_FAULT")
                        sys.exit(0)
                    expect_eq(v16.is_enabled(), False, f"fail_at={fail_at} is_enabled pre-retry")
                    def other(x): return x + 3
                    def other2(x): return x + 4
                    compile_fn = getattr(v16, "compile", None) or v16._v16.compile
                    wid = lib.arm_reentry(compile_fn, other, 1)
                    if wid < 0:
                        raise AssertionError(f"arm_reentry returned {wid!r}")
                    def contender():
                        if not lib.wait_t2_go():
                            lib.mark_t2_done(-2)
                            return
                        try:
                            lib.mark_t2_done(1 if compile_fn(other2) else 0)
                        except BaseException:
                            lib.mark_t2_done(-1)
                    t2 = threading.Thread(target=contender)
                    t2.start()
                    try:
                        v16.enable(warmup=1)
                        t2.join(timeout=10)
                        expect_eq(t2.is_alive(), False, f"fail_at={fail_at} contender hung")
                        expect_eq(lib.reentry_fired(), 1, f"fail_at={fail_at} stock-probe retry CREATE fired")
                        expect_eq(lib.reentry_res(), 0, f"fail_at={fail_at} reentrant compile(other)")
                        expect_eq(lib.t2_done(), 1, f"fail_at={fail_at} contender completed during GIL release")
                        expect_eq(lib.t2_res(), 0, f"fail_at={fail_at} contended compile(other2)")
                        expect_eq(v16.is_enabled(), True, f"fail_at={fail_at} is_enabled after retry")
                        expect_eq(other(5), 8, f"fail_at={fail_at} other(5)")
                        oi = v16.inspect(other)
                        expect_eq(oi["active"], True, f"fail_at={fail_at} other.active={oi!r}")
                        expect_eq(oi["stock_fallbacks"], 0, f"fail_at={fail_at} other.stock_fallbacks={oi!r}")
                        expect_eq(oi["deopt_exits"], 0, f"fail_at={fail_at} other.deopt_exits={oi!r}")
                        if oi["native_ok_returns"] <= 0:
                            raise AssertionError(f"fail_at={fail_at} other native_ok_returns={oi!r}")
                        expect_eq(other2(5), 9, f"fail_at={fail_at} other2(5)")
                        o2i = v16.inspect(other2)
                        expect_eq(o2i["stock_fallbacks"], 0, f"fail_at={fail_at} other2.stock_fallbacks={o2i!r}")
                        expect_eq(o2i["deopt_exits"], 0, f"fail_at={fail_at} other2.deopt_exits={o2i!r}")
                        if o2i["native_ok_returns"] <= 0:
                            raise AssertionError(f"fail_at={fail_at} other2 native_ok_returns={o2i!r}")
                        def g(x): return x + 2
                        expect_eq(g(5), 7, f"fail_at={fail_at} g(5)")
                        expect_eq(g(6), 8, f"fail_at={fail_at} g(6)")
                        gi = v16.inspect(g)
                        expect_eq(gi["active"], True, f"fail_at={fail_at} g.active={gi!r}")
                        expect_eq(bool(gi["entries"]) and all(e["active"] is True for e in gi["entries"]), True, f"fail_at={fail_at} g.entries={gi!r}")
                        expect_eq(gi["stock_fallbacks"], 0, f"fail_at={fail_at} g.stock_fallbacks={gi!r}")
                        expect_eq(gi["deopt_exits"], 0, f"fail_at={fail_at} g.deopt_exits={gi!r}")
                        if gi["native_ok_returns"] <= 0:
                            raise AssertionError(f"fail_at={fail_at} g native_ok_returns={gi!r}")
                        print("RECOVERED")
                    finally:
                        lib.clear_reentry()
                        v16.disable()
                finally:
                    lib.clear_reentry()
                    lib.uninstall_oom()
            """)
            lib_path = os.path.join(tmp, "probe_oom.so")
            env = {**os.environ, "V16": "0"}
            base = subprocess.run(
                [sys.executable, "-c", child, _V16.__name__, lib_path, "0"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(base.returncode, 0, f"probe_oom base stdout={base.stdout!r} stderr={base.stderr!r}")
            total_seq = 0
            for line in base.stdout.splitlines():
                if line.startswith("SEQ="):
                    total_seq = int(line.split("=", 1)[1])
            self.assertGreater(total_seq, 0, f"expected OBJ allocations during _v16 init, got {base.stdout!r}")
            recovered: list[int] = []
            for k in range(1, min(total_seq, 32) + 1):
                proc = subprocess.run(
                    [sys.executable, "-c", child, _V16.__name__, lib_path, str(k)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=15,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"probe_oom k={k} stdout={proc.stdout!r} stderr={proc.stderr!r}",
                )
                if "RECOVERED" in proc.stdout:
                    recovered.append(k)
                if "STOP_PAST_PROBE" in proc.stdout:
                    break
            self.assertGreaterEqual(
                len(recovered),
                3,
                f"expected >=3 distinct probe-allocation recovery offsets in 1..{total_seq}, got {recovered}",
            )

    def test_watcher_panic_closes_gate(self) -> None:
        """Real panic inside either watcher callback closes gate and invalidates cached code."""
        import subprocess
        import sys
        import tempfile
        import textwrap

        fwd_src = """
        #include <Python.h>
        static vectorcallfunc g_saved_vc = NULL;
        static long g_visits = 0;
        static PyObject *fwd_wrapper(
            PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames
        ) {
            g_visits += 1;
            if (g_visits > 4) {
                PyErr_SetString(PyExc_RuntimeError, "recursive foreign wrapper reentry");
                return NULL;
            }
            return g_saved_vc(callable, args, nargsf, kwnames);
        }
        void install_fwd(PyObject *fn) {
            g_saved_vc = ((PyFunctionObject *)fn)->vectorcall;
            g_visits = 0;
            PyFunction_SetVectorcall((PyFunctionObject *)fn, fwd_wrapper);
        }
        long fwd_visits(void) { return g_visits; }
        void reset_fwd_visits(void) { g_visits = 0; }
        int fwd_is_installed(PyObject *fn) {
            return ((PyFunctionObject *)fn)->vectorcall == fwd_wrapper ? 1 : 0;
        }
        """

        script = textwrap.dedent("""
            import ctypes, importlib, sys
            def check(ok, msg=""):
                if not ok:
                    raise AssertionError(msg)
            def expect_eq(actual, expected, op):
                if actual != expected:
                    raise AssertionError(f"{op}: expected={expected!r} actual={actual!r}")
            v16 = importlib.import_module(sys.argv[1])
            mode = sys.argv[2]
            wrapped = sys.argv[3] == "1"
            lib = None
            if wrapped:
                lib = ctypes.PyDLL(sys.argv[4])
                lib.install_fwd.argtypes = [ctypes.py_object]
                lib.fwd_visits.restype = ctypes.c_long
                lib.fwd_is_installed.argtypes = [ctypes.py_object]
                lib.fwd_is_installed.restype = ctypes.c_int
            v16.enable(warmup=1)
            if mode == "dict":
                ns = {"G": 10}
                exec("def g(x): return x + G\\n", ns)
                g = ns["g"]
                for _ in range(4):
                    expect_eq(g(5), 15, "dict g(5) warmup")
                pre = v16.inspect(g)
                expect_eq(pre["active"], True, f"dict warmup active pre={pre!r}")
                check(pre["entries"] and all(e["active"] is True for e in pre["entries"]), f"dict warmup entries pre={pre!r}")
                check(pre["native_ok_returns"] >= 4, f"dict warmup pre={pre!r}")
                expect_eq(pre["stock_fallbacks"], 0, f"dict warmup fb pre={pre!r}")
                expect_eq(pre["deopt_exits"], 0, f"dict warmup deopt pre={pre!r}")
                if wrapped:
                    lib.install_fwd(g)
                v16._v16._test_arm_watcher_panic(1)
                ns["G"] = 99
                want_post = 104
            else:
                def g(x): return x + 1
                def alt(x): return x + 50
                for _ in range(4):
                    expect_eq(g(5), 6, "func g(5) warmup")
                pre = v16.inspect(g)
                expect_eq(pre["active"], True, f"func warmup active pre={pre!r}")
                check(pre["entries"] and all(e["active"] is True for e in pre["entries"]), f"func warmup entries pre={pre!r}")
                check(pre["native_ok_returns"] >= 4, f"func warmup pre={pre!r}")
                expect_eq(pre["stock_fallbacks"], 0, f"func warmup fb pre={pre!r}")
                expect_eq(pre["deopt_exits"], 0, f"func warmup deopt pre={pre!r}")
                if wrapped:
                    lib.install_fwd(g)
                v16._v16._test_arm_watcher_panic(2)
                g.__code__ = alt.__code__
                want_post = 55
            expect_eq(v16.is_enabled(), False, f"{mode}/{wrapped} is_enabled after watcher panic")
            expect_eq(g(5), want_post, f"{mode}/{wrapped} g(5) after watcher panic")
            if wrapped:
                expect_eq(lib.fwd_visits(), 1, f"{mode}/wrapped fwd_visits #1")
                expect_eq(lib.fwd_is_installed(g), 1, f"{mode}/wrapped wrapper kept #1")
            post = v16.inspect(g)
            expect_eq(post["compiled"], True, f"{mode}/{wrapped} g compiled post={post!r}")
            expect_eq(post["active"], False, f"{mode}/{wrapped} g active post={post!r}")
            check(post["entries"] and all(e["active"] is False for e in post["entries"]), f"{mode}/{wrapped} g entries post={post!r}")
            expect_eq(post["native_ok_returns"], pre["native_ok_returns"], f"{mode}/{wrapped} g native_ok post={post!r}")
            expect_eq(post["stock_fallbacks"], pre["stock_fallbacks"], f"{mode}/{wrapped} g stock_fb post={post!r}")
            expect_eq(post["deopt_exits"], pre["deopt_exits"], f"{mode}/{wrapped} g deopt post={post!r}")
            v16.enable(warmup=1)
            expect_eq(v16.is_enabled(), False, f"{mode}/{wrapped} enable stayed closed after watcher panic")
            if wrapped:
                lib.reset_fwd_visits()
                expect_eq(g(5), want_post, f"{mode}/wrapped g(5) after failed re-enable")
                expect_eq(lib.fwd_visits(), 1, f"{mode}/wrapped fwd_visits #2")
                expect_eq(lib.fwd_is_installed(g), 1, f"{mode}/wrapped wrapper kept #2")
            after_re = v16.inspect(g)
            expect_eq(after_re["active"], False, f"{mode}/{wrapped} g active after re-enable={after_re!r}")
            check(after_re["entries"] and all(e["active"] is False for e in after_re["entries"]), f"{mode}/{wrapped} g entries after re-enable={after_re!r}")
            def h(x): return x + 2
            expect_eq(h(5), 7, f"{mode}/{wrapped} h(5) after failed re-enable")
            hi = v16.inspect(h)
            expect_eq(hi["compiled"], False, f"{mode}/{wrapped} h.compiled={hi!r}")
            expect_eq(hi["native_ok_returns"], 0, f"{mode}/{wrapped} h.native_ok_returns={hi!r}")
            expect_eq(hi["vectorcall_bound"], False, f"{mode}/{wrapped} h.vectorcall_bound={hi!r}")
        """)
        with tempfile.TemporaryDirectory() as tmp:
            lib_path = os.path.join(tmp, "fwd_vc.so")
            self._build_c_probe(tmp, "fwd_vc", fwd_src)
            for mode in ("dict", "func"):
                for wrapped in ("0", "1"):
                    proc = subprocess.run(
                        [sys.executable, "-c", script, _V16.__name__, mode, wrapped, lib_path],
                        env={**os.environ, "V16": "0"},
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=20,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"watcher panic mode={mode} wrapped={wrapped} stdout={proc.stdout!r} stderr={proc.stderr!r}",
                    )

    def test_blocked_global_recovers_post_toggle(self) -> None:
        """Blocked UnsupportedGlobal recovers after disable() -> enable() -> global mutate."""
        ns: dict[str, Any] = {"G": object()}
        exec("def add_g(x): return x + G\n", ns)
        fn = ns["add_g"]
        with self.assertRaises(TypeError):
            fn(5)
        pre_toggle = _V16.inspect(fn)
        self.assertIs(pre_toggle["compiled"], False, pre_toggle)
        _V16.disable()
        _V16.enable(warmup=1)
        with self.assertRaises(TypeError):
            fn(5)
        mid = _V16.inspect(fn)
        self.assertEqual(
            mid["compile_metrics"]["recompile_epoch"],
            pre_toggle["compile_metrics"]["recompile_epoch"],
            (pre_toggle, mid),
        )
        ns["G"] = 42
        for _ in range(3):
            self.assertEqual(fn(5), 47)
        post = _V16.inspect(fn)
        assert_counter_deltas(
            self,
            mid,
            post,
            native_ok_returns=3,
            deopt_exits=0,
            stock_fallbacks=0,
            label="add_g_post_toggle",
        )


if __name__ == "__main__":
    unittest.main()
