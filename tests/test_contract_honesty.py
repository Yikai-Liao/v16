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

    def test_closure_deref_live_mutations(self) -> None:
        """LOAD_DEREF reads live cells across nonlocal mutation, del, and type changes."""
        import sys

        def make_box(init: Any) -> tuple[Any, Any, Any]:
            cell = init

            def read(a: int) -> Any:
                b = a + 1
                return b + cell

            def set_val(v: Any) -> None:
                nonlocal cell
                cell = v

            def del_val() -> None:
                nonlocal cell
                del cell

            return read, set_val, del_val

        read, set_val, del_val = make_box(10)
        for _ in range(3):
            self.assertEqual(read(4), 15)
        i0 = _V16.inspect(read)
        assert_native_witness(self, i0, min_calls=2, label="closure_int_init")
        self.assertEqual(i0["entries"][0]["param_types"], ["i64", "i64"])

        # Same scalar type mutation must reuse compiled code (verify with fuel=0).
        set_fuel = getattr(_V16, "set_compile_fuel", None) or getattr(
            getattr(_V16, "_v16", None), "set_compile_fuel", None
        )
        self.assertIsNotNone(set_fuel, "expected set_compile_fuel")
        set_fuel(0)
        try:
            set_val(25)
            self.assertEqual(read(4), 30)
            set_val(-5)
            self.assertEqual(read(4), 0)
        finally:
            set_fuel(None)
        i1 = _V16.inspect(read)
        assert_counter_deltas(
            self, i0, i1, native_ok_returns=2, deopt_exits=0, stock_fallbacks=0, label="closure_nonlocal_int"
        )
        self.assertEqual(len(i1["entries"]), 1, i1["entries"])

        # Polymorphic cell type changes (int -> float -> bool) stay native without deopts.
        set_val(2.5)
        self.assertEqual(read(4), 7.5)
        self.assertEqual(read(4), 7.5)
        i2 = _V16.inspect(read)
        assert_counter_deltas(
            self, i1, i2, native_ok_returns=2, deopt_exits=0, stock_fallbacks=0, label="closure_float"
        )
        self.assertIn(["i64", "f64"], [e["param_types"] for e in i2["entries"]])

        set_val(True)
        self.assertEqual(read(4), 6)
        self.assertEqual(read(4), 6)
        i3 = _V16.inspect(read)
        assert_counter_deltas(
            self, i2, i3, native_ok_returns=2, deopt_exits=0, stock_fallbacks=0, label="closure_bool"
        )

        # Non-scalar, bigint, int-subclass, and deleted cells fall back cleanly, then recover.
        class SubInt(int):
            pass

        for bad_val, want_exc in (
            ("hi", TypeError),
            (1 << 100, None),
            (SubInt(7), None),
        ):
            before = _V16.inspect(read)
            set_val(bad_val)
            if want_exc is not None:
                with self.assertRaises(want_exc):
                    read(4)
            else:
                self.assertEqual(read(4), 5 + bad_val)
            after_bad = _V16.inspect(read)
            assert_counter_deltas(
                self,
                before,
                after_bad,
                native_ok_returns=0,
                deopt_exits=0,
                stock_fallbacks=1,
                label=f"closure_bad_{type(bad_val).__name__}",
            )

        before_del = _V16.inspect(read)
        del_val()
        with self.assertRaises(NameError):
            read(4)
        after_del = _V16.inspect(read)
        assert_counter_deltas(
            self,
            before_del,
            after_del,
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=1,
            label="closure_unbound_cell",
        )

        set_val(42)
        self.assertEqual(read(4), 47)
        after_rec = _V16.inspect(read)
        assert_counter_deltas(
            self,
            after_del,
            after_rec,
            native_ok_returns=1,
            deopt_exits=0,
            stock_fallbacks=0,
            label="closure_recover_int",
        )

        # Per-thread settrace must observe the closure via stock fallback.
        events: list[str] = []

        def hook(frame: Any, event: str, _arg: Any) -> Any:
            if frame.f_code is read.__code__:
                events.append(event)
            return hook

        pre_obs = _V16.inspect(read)
        sys.settrace(hook)
        try:
            self.assertEqual(read(4), 47)
        finally:
            sys.settrace(None)
        self.assertIn("call", events)
        self.assertIn("return", events)
        assert_counter_deltas(
            self,
            pre_obs,
            _V16.inspect(read),
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=1,
            label="closure_settrace",
        )

    def test_closure_deref_nested_and_arity(self) -> None:
        """Closures handle 0-arg, nested, shared-code, wide (>32), and dry_run paths."""
        # 0-arg closure reading two freevars.
        def make_zero(x: int, y: int) -> Any:
            return lambda: x + y

        z = make_zero(11, 31)
        for _ in range(3):
            self.assertEqual(z(), 42)
        assert_native_witness(self, _V16.inspect(z), min_calls=2, label="closure_zero_arg")

        # Shared __code__ instances must never bleed cell contents across closures.
        def make_adder(k: int) -> Any:
            def add(x: int) -> int:
                return x + k

            return add

        add10 = make_adder(10)
        add99 = make_adder(99)
        for _ in range(3):
            self.assertEqual(add10(5), 15)
            self.assertEqual(add99(5), 104)
        assert_native_witness(self, _V16.inspect(add10), min_calls=2, label="closure_add10")
        assert_native_witness(self, _V16.inspect(add99), min_calls=2, label="closure_add99")

        # Multi-level nested closure with local variables; mid-level owns cells so stays stock.
        def make_outer(p: int) -> Any:
            c = 1

            def mid(a: int) -> Any:
                d = 2

                def inner(b: int) -> int:
                    e = 3
                    return a + b + c + d + e + p

                return inner

            return mid

        mid_fn = make_outer(10)
        inner_fn = mid_fn(20)
        for _ in range(3):
            self.assertEqual(inner_fn(4), 40)
        assert_native_witness(self, _V16.inspect(inner_fn), min_calls=2, label="closure_nested")
        self.assertIs(_V16.inspect(mid_fn)["compiled"], False)

        # Wide closures around 32-slot buffer use distinct positional weights to catch swaps.
        for n_pos, n_free in ((30, 6), (28, 5), (32, 1)):
            params = ", ".join(f"a{i}" for i in range(n_pos))
            fparams = ", ".join(f"f{j}" for j in range(n_free))
            terms = [f"{i + 1} * a{i}" for i in range(n_pos)] + [
                f"{(31 + j) * (31 + j)} * f{j}" for j in range(n_free)
            ]
            expr = " + ".join(terms)
            ns: dict[str, Any] = {}
            exec(
                f"def mk_wide({fparams}):\n"
                f"    def wide({params}):\n"
                f"        return {expr}\n"
                f"    return wide\n",
                ns,
            )
            fvals = tuple(j + 3 for j in range(n_free))
            wide_fn = ns["mk_wide"](*fvals)
            pos_args = tuple(i + 1 for i in range(n_pos))
            with _V16.disabled():
                want_wide = wide_fn(*pos_args)
            for _ in range(3):
                self.assertEqual(wide_fn(*pos_args), want_wide)
            assert_native_witness(
                self, _V16.inspect(wide_fn), min_calls=2, label=f"closure_wide_{n_pos}_{n_free}"
            )

        # Escaping float/int captures (incl. NaN & tuple alias & local) preserve `is`.
        def make_esc(tok: Any) -> tuple[Any, Any, Any]:
            def ret_tok() -> Any:
                return tok

            def ret_local() -> Any:
                t = tok
                return t

            def ret_pair() -> Any:
                return (tok, tok)

            return ret_tok, ret_local, ret_pair

        nan_tok = float("nan")
        nan_map = {nan_tok: "found"}
        big_i = 10**12 + 7
        for tok in (nan_tok, big_i):
            rt, rl, rp = make_esc(tok)
            for _ in range(3):
                got_t, got_l, got_p = rt(), rl(), rp()
                self.assertIs(got_t, tok)
                self.assertIs(got_l, tok)
                self.assertIs(got_p[0], tok)
                self.assertIs(got_p[1], tok)
            if tok is nan_tok:
                self.assertEqual(nan_map[rt()], "found")
            self.assertIs(_V16.inspect(rt)["compiled"], False)

        # Closure calling a global Python helper stays uncompiled (honest attribution).
        def helper_fn(v: int) -> int:
            return v + 1

        def make_caller(k: int) -> Any:
            return lambda x: helper_fn(x + k)

        c_hlp = make_caller(3)
        for _ in range(3):
            self.assertEqual(c_hlp(4), 8)
        self.assertIs(_V16.inspect(c_hlp)["compiled"], False)

        # Explicit compile/call and debug.dry_run with live float cell (incl. 0-arg).
        def make_scale(factor: float) -> Any:
            def scale(x: int) -> float:
                return x * factor

            return scale

        scale = make_scale(1.5)
        v16_debug = importlib.import_module("v16.debug")
        dr = v16_debug.dry_run(scale, (4,))
        self.assertIs(dr["ok"], True, dr)
        self.assertIn("Cast", dr["prim_ir"], dr["prim_ir"])
        zx: Any = 1
        zy: Any = 2.5

        def z_add() -> Any:
            return zx + zy

        def set_zx(v: Any) -> None:
            nonlocal zx
            zx = v

        dr_z = v16_debug.dry_run(z_add, ())
        self.assertIs(dr_z["ok"], True, dr_z)
        self.assertIn("Cast", dr_z["prim_ir"], dr_z["prim_ir"])
        set_zx("bad")
        dr_z_bad = v16_debug.dry_run(z_add, ())
        self.assertIs(dr_z_bad["ok"], False, dr_z_bad)
        ext = importlib.import_module("v16._v16")
        a7 = make_adder(7)
        compiled_a7 = ext.compile(a7)
        self.assertTrue(
            compiled_a7,
            f"ext.compile(make_adder(7)): got={compiled_a7!r} want=True inspect={_V16.inspect(a7)}",
        )
        self.assertEqual(ext.call(a7, 5), 12)
        assert_native_witness(self, _V16.inspect(a7), min_calls=1, label="closure_explicit_call")

    def test_closure_cache_fuel_and_reentry(self) -> None:
        """Closure cache hits must obey fuel, keep qualnames, and unlock before dropping refs."""
        import gc
        import weakref

        ext = importlib.import_module("v16._v16")
        set_fuel = getattr(_V16, "set_compile_fuel", None) or getattr(ext, "set_compile_fuel")

        def make_sib(v: int, name: str):
            def fn(x: int) -> int:
                return x + v

            fn.__qualname__ = name
            return fn

        set_fuel(1)
        try:
            s1 = make_sib(1, "sib_alpha")
            s2 = make_sib(2, "sib_beta")
            for _ in range(3):
                self.assertEqual(s1(10), 11)
                self.assertEqual(s2(10), 12)
            assert_native_witness(self, _V16.inspect(s1), min_calls=2, label="sib_alpha")
            s2_info = _V16.inspect(s2)
            self.assertIs(
                s2_info["compiled"],
                False,
                f"sib_beta(10) under fuel=1: got={s2_info['compiled']!r} want=False inspect={s2_info}",
            )
            pre2 = _V16.inspect(s2)
            set_fuel(None)
            for _ in range(3):
                self.assertEqual(s2(10), 12)
            post2 = _V16.inspect(s2)
            assert_native_witness(
                self,
                {
                    "compiled": post2["compiled"],
                    "native_ok_returns": post2["native_ok_returns"] - pre2["native_ok_returns"],
                    "stock_fallbacks": post2["stock_fallbacks"] - pre2["stock_fallbacks"],
                    "deopt_exits": post2["deopt_exits"] - pre2["deopt_exits"],
                },
                min_calls=2,
                label="sib_beta",
            )
            names = [u.get("qualname", "") for u in ext.compiled_units()]
            self.assertIn("sib_alpha", names, names)
            self.assertIn("sib_beta", names, names)
        finally:
            set_fuel(None)

        reentered = []
        ns: dict[str, Any] = {}
        exec(
            "def mk(v):\n    def f(x):\n        return x + v\n    return f\n",
            ns,
        )
        dyn = ns["mk"](5)
        for _ in range(3):
            self.assertEqual(dyn(1), 6)
        assert_native_witness(self, _V16.inspect(dyn), min_calls=2, label="dyn_reentry")
        code_ref = weakref.ref(
            dyn.__code__, lambda _r: (reentered.append(1), _V16.disable())
        )
        del ns, dyn
        gc.collect()
        _V16.disable()
        gc.collect()
        _V16.enable(warmup=2)
        self.assertEqual(reentered, [1], f"expected weakref re-entry, got {reentered!r}")
        self.assertIsNone(code_ref())

    def test_closure_cache_evict_and_mem(self) -> None:
        """Test eviction pause, callback re-enable, and deduplicated memory reporting."""
        import contextlib
        import gc
        import sys
        import weakref

        # Memory report must count shared closure unit once while alive and until cache clear.
        ext = importlib.import_module("v16._v16")
        _V16.disable()
        gc.collect()
        _V16.enable(warmup=2)
        base_bytes = ext.memory_report()["code_bytes"]

        def make_shared(v: int):
            def fn(x: int) -> int:
                return x + v * 3

            return fn

        f1 = make_shared(1)
        for _ in range(3):
            self.assertEqual(f1(5), 8)
        assert_native_witness(self, _V16.inspect(f1), min_calls=1, label="mem_shared_f1")
        one_bytes = ext.memory_report()["code_bytes"]
        self.assertGreater(one_bytes, base_bytes)
        f2 = make_shared(2)
        for _ in range(3):
            self.assertEqual(f2(5), 11)
        f1_pre = _V16.inspect(f1)
        f2_pre = _V16.inspect(f2)
        assert_native_witness(self, f2_pre, min_calls=1, label="mem_shared_f2")
        for _ in range(5):
            self.assertEqual(f2(5), 11)
        f1_post = _V16.inspect(f1)
        f2_post = _V16.inspect(f2)
        self.assertEqual(
            f1_post["native_ok_returns"],
            f1_pre["native_ok_returns"],
            f"f2 hot calls charged f1: pre={f1_pre} post={f1_post}",
        )
        self.assertEqual(
            f2_post["native_ok_returns"] - f2_pre["native_ok_returns"],
            5,
            f"f2 hot calls missed f2 counter: pre={f2_pre} post={f2_post}",
        )
        two_bytes = ext.memory_report()["code_bytes"]
        self.assertEqual(
            two_bytes, one_bytes, f"shared unit double-counted: {one_bytes} -> {two_bytes}"
        )
        del f1, f2
        gc.collect()
        cached_bytes = ext.memory_report()["code_bytes"]
        self.assertEqual(
            cached_bytes, one_bytes, f"cache-only unit hidden: {one_bytes} -> {cached_bytes}"
        )
        _V16.disable()
        gc.collect()
        self.assertEqual(ext.memory_report()["code_bytes"], base_bytes)
        _V16.enable(warmup=2)

        # Eviction weakref callback entering disabled() must block native run until exit.
        stack = contextlib.ExitStack()
        paused = []

        def mk_dyn(tag: int):
            ns: dict[str, Any] = {}
            exec(
                f"def mk(v):\n    def f(x):\n        return x + v + {tag}\n    return f\n",
                ns,
            )
            return ns["mk"](1)

        first = mk_dyn(0)
        for _ in range(3):
            self.assertEqual(first(2), 3)
        w0 = weakref.ref(
            first.__code__, lambda _r: (paused.append(1), stack.enter_context(_V16.disabled()))
        )
        del first
        gc.collect()
        try:
            for tag in range(1, 36):
                cand = mk_dyn(tag)
                for _ in range(3):
                    self.assertEqual(cand(2), 3 + tag)
                if tag >= 32 and not getattr(sys, "_is_gil_enabled", lambda: True)():
                    # 3.15t QSBR defers PyCodeObject reclamation until a GC pass.
                    gc.collect()
                if paused:
                    pre_ev = _V16.inspect(cand)
                    self.assertEqual(cand(2), 3 + tag)
                    post_ev = _V16.inspect(cand)
                    self.assertFalse(_V16.is_enabled())
                    self.assertEqual(
                        post_ev["native_ok_returns"],
                        pre_ev["native_ok_returns"],
                        f"ran natively inside disabled() pause: pre={pre_ev} post={post_ev}",
                    )
                    break
            self.assertEqual(paused, [1], f"expected eviction pause callback, w0={w0()}")
        finally:
            stack.close()
        self.assertTrue(_V16.is_enabled())

        # Weakref callback calling enable() during disable() must leave warm fn hooked.
        def warm(x: int) -> int:
            return x * 5 + 1

        for _ in range(3):
            self.assertEqual(warm(4), 21)
        assert_native_witness(self, _V16.inspect(warm), min_calls=2, label="warm_reenable")
        reen = []
        d_fn = mk_dyn(99)
        for _ in range(3):
            self.assertEqual(d_fn(1), 101)
        _w_re = weakref.ref(d_fn.__code__, lambda _r: (reen.append(1), _V16.enable()))
        del d_fn
        gc.collect()
        _V16.disable()
        gc.collect()
        self.assertEqual(reen, [1])
        self.assertTrue(_V16.is_enabled())
        pre_w = _V16.inspect(warm)
        self.assertEqual(warm(5), 26)
        post_w = _V16.inspect(warm)
        self.assertGreater(post_w["native_ok_returns"], pre_w["native_ok_returns"], post_w)


if __name__ == "__main__":
    unittest.main()
