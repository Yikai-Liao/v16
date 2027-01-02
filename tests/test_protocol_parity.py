# SPDX-License-Identifier: MIT
"""Holdout protocol-parity and all-or-none closure suite (zero bench/ imports)."""

from __future__ import annotations

import array
import dataclasses
import importlib
import math
import os
import struct
import sys
import threading
import types
import unittest
from collections.abc import Callable
from typing import Any

from _witness import assert_counter_deltas, assert_native_witness


def _load_v16() -> Any:
    name = os.environ.get("V16_MODULE", "").strip()
    return importlib.import_module(name or "v16")


_V16 = _load_v16()

# Pre-M1 origin/main baseline; immutable at runtime and strictly monotonic across diffs.
# M1 shrinks this map to {}.
GRANDFATHERED_PARTIAL = types.MappingProxyType({})

MATH_F64_UNARY: tuple[str, ...] = (
    "sqrt",
    "cbrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    "fabs",
    "floor",
    "ceil",
    "trunc",
    "degrees",
    "radians",
)
MATH_F64_BINARY: tuple[str, ...] = ("hypot", "atan2", "copysign", "pow")
MATH_PRED_OPS: tuple[str, ...] = ("isnan", "isinf", "isfinite")
MATH_INT_UNARY: tuple[str, ...] = ("isqrt",)
MATH_INT_BINARY: tuple[str, ...] = ("gcd", "lcm")
TUPLE_RETURN_ARITIES: frozenset[int] = frozenset(
    {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
)
PEP3118_NUMERIC_FORMATS: tuple[str, ...] = (
    "b",
    "B",
    "h",
    "H",
    "i",
    "I",
    "l",
    "L",
    "q",
    "Q",
    "f",
    "d",
)
CALL_CHAIN_DEPTHS: tuple[int, ...] = (1, 2, 4, 7, 10)


def assert_family_closure(family_name: str, native_count: int, total: int) -> None:
    """Enforce all-or-none native lowering across a closed equivalence family."""
    if total <= 0:
        raise AssertionError(f"family {family_name}: total must be > 0, got {total}")
    if native_count < 0 or native_count > total:
        raise AssertionError(
            f"family {family_name}: native_count={native_count} out of range [0, {total}]"
        )
    if native_count in (0, total):
        return
    if family_name in GRANDFATHERED_PARTIAL and native_count == GRANDFATHERED_PARTIAL[family_name]:
        return
    allowed = [0, total]
    if family_name in GRANDFATHERED_PARTIAL:
        allowed.append(GRANDFATHERED_PARTIAL[family_name])
    raise AssertionError(
        f"partial family lowering in {family_name}: {native_count}/{total} native "
        f"(allowed: {sorted(set(allowed))})"
    )


def _is_truly_native(info: dict[str, Any]) -> bool:
    return (
        info.get("compiled") is True
        and int(info.get("native_ok_returns", 0)) > 0
        and int(info.get("stock_fallbacks", -1)) == 0
        and int(info.get("deopt_exits", -1)) == 0
    )


def _values_equal(exp: Any, got: Any) -> bool:
    if type(exp) is not type(got):
        return False
    if isinstance(exp, float):
        return (math.isnan(exp) and math.isnan(got)) or (
            struct.pack("!d", exp) == struct.pack("!d", got)
        )
    if isinstance(exp, tuple):
        return len(exp) == len(got) and all(_values_equal(a, b) for a, b in zip(exp, got))
    if isinstance(exp, list):
        return len(exp) == len(got) and all(_values_equal(a, b) for a, b in zip(exp, got))
    return bool(exp == got)


def _snapshot_obj(obj: Any) -> Any:
    if isinstance(obj, memoryview):
        try:
            mode = "ro" if obj.readonly else "rw"
            logical = obj.tobytes()
            if obj.c_contiguous:
                return ("mv", obj.format, mode, obj.shape, obj.strides, logical)
            backing: bytes | None = None
            if isinstance(obj.obj, (bytes, bytearray)):
                backing = bytes(obj.obj)
            elif isinstance(obj.obj, array.array):
                backing = obj.obj.tobytes()
            return ("mv", obj.format, mode, obj.shape, obj.strides, logical, backing)
        except ValueError:
            return ("mv", "<released>")
    if isinstance(obj, bytearray):
        return ("ba", bytes(obj))
    if isinstance(obj, array.array):
        return ("arr", obj.typecode, obj.tobytes())
    if isinstance(obj, list):
        return ("list", tuple(_snapshot_obj(x) for x in obj))
    if isinstance(obj, tuple):
        return ("tup", tuple(_snapshot_obj(x) for x in obj))
    if isinstance(obj, float):
        return ("flt", "nan" if math.isnan(obj) else struct.pack("!d", obj).hex())
    return (type(obj).__name__, obj)


def _call_outcome(fn: Any, args: tuple[Any, ...]) -> tuple[str, Any]:
    try:
        return ("val", fn(*args))
    except BaseException as exc:
        return ("exc", type(exc))


def _fmt_mismatch_detail(exp: Any, got: Any) -> str:
    if isinstance(exp, float) and isinstance(got, float):
        eb = struct.unpack("!Q", struct.pack("!d", exp))[0]
        gb = struct.unpack("!Q", struct.pack("!d", got))[0]
        ulp_note = ""
        if math.isfinite(exp) and math.isfinite(got) and ((eb >> 63) == (gb >> 63)):
            ulp_note = f", diff={abs(eb - gb)} ULP"
        return f"expected={exp!r} (0x{eb:016x}), got={got!r} (0x{gb:016x}){ulp_note}"
    return f"expected={exp!r} ({type(exp).__name__}), got={got!r} ({type(got).__name__})"


def _assert_outcome_equal(
    case: unittest.TestCase,
    exp: tuple[str, Any],
    got: tuple[str, Any],
    label: str,
    args: tuple[Any, ...] | None = None,
) -> None:
    where = f"{label} args={args!r}" if args is not None else label
    if exp[0] != got[0]:
        case.fail(f"{where}: outcome kind mismatch (expected={exp!r}, got={got!r})")
    if exp[0] == "val":
        if not _values_equal(exp[1], got[1]):
            case.fail(f"{where}: {_fmt_mismatch_detail(exp[1], got[1])}")
    elif exp[1] is not got[1]:
        case.fail(
            f"{where}: exception mismatch (expected={exp[1].__name__}, got={got[1].__name__})"
        )


def _diff_calls(
    case: unittest.TestCase,
    src: str,
    fn_name: str,
    make_calls: Callable[[], list[tuple[Any, ...]]],
    base_ns: dict[str, Any] | None = None,
    *,
    label: str = "",
) -> dict[str, Any]:
    """Run `fn_name` on fresh isolated arguments under CPython vs V16; check return & state."""
    ref_ns = dict(base_ns or {})
    jit_ns = dict(base_ns or {})
    code = compile(src, f"<protocol_parity:{fn_name}>", "exec")
    ref_calls = make_calls()
    exp_outcomes: list[tuple[str, Any]] = []
    exp_states: list[list[Any]] = []
    with _V16.disabled():
        exec(code, ref_ns)
        ref_fn = ref_ns[fn_name]
        for args in ref_calls:
            exp_outcomes.append(_call_outcome(ref_fn, args))
            exp_states.append([_snapshot_obj(a) for a in args])

    jit_calls = make_calls()
    pre_inputs: list[tuple[Any, ...]] = []
    got_outcomes: list[tuple[str, Any]] = []
    got_states: list[list[Any]] = []
    _V16.enable(warmup=1)
    exec(code, jit_ns)
    jit_fn = jit_ns[fn_name]
    for args in jit_calls:
        pre_inputs.append(tuple(_snapshot_obj(a) for a in args))
        got_outcomes.append(_call_outcome(jit_fn, args))
        got_states.append([_snapshot_obj(a) for a in args])

    tag = label or fn_name
    case.assertEqual(len(exp_outcomes), len(got_outcomes), f"{tag}: call count mismatch")
    for idx, (pre_args, exp, got, es, gs) in enumerate(
        zip(pre_inputs, exp_outcomes, got_outcomes, exp_states, got_states, strict=True)
    ):
        _assert_outcome_equal(case, exp, got, f"{tag}[call#{idx}]", pre_args)
        case.assertEqual(
            es, gs, f"{tag}[call#{idx}] args={pre_args!r}: post-call argument state mismatch"
        )
    return _V16.inspect(jit_fn)


class TestProtocolParity(unittest.TestCase):
    def setUp(self) -> None:
        _V16.enable(warmup=1)

    def tearDown(self) -> None:
        _V16.disable()

    def test_active_native_probe_self_test(self) -> None:
        def _probe(x: int) -> int:
            return x + 1

        self.assertEqual(_probe(10), 11)
        self.assertEqual(_probe(20), 21)
        info = _V16.inspect(_probe)
        assert_native_witness(self, info, label="_probe")
        self.assertTrue(_is_truly_native(info), f"_is_truly_native rejected live probe: {info}")
        for bad in (
            {"compiled": False, "native_ok_returns": 5, "stock_fallbacks": 0, "deopt_exits": 0},
            {"compiled": True, "native_ok_returns": 0, "stock_fallbacks": 0, "deopt_exits": 0},
            {"compiled": True, "native_ok_returns": 5, "stock_fallbacks": 1, "deopt_exits": 0},
            {"compiled": True, "native_ok_returns": 5, "stock_fallbacks": 0, "deopt_exits": 1},
        ):
            self.assertFalse(_is_truly_native(bad), f"_is_truly_native accepted bad info: {bad}")

    def test_grandfathered_partial_is_immutable(self) -> None:
        self.assertIsInstance(GRANDFATHERED_PARTIAL, types.MappingProxyType)
        with self.assertRaises(TypeError):
            GRANDFATHERED_PARTIAL["NEW_KEY"] = 1  # type: ignore[index]

    def test_assert_family_closure_self_test(self) -> None:
        assert_family_closure("UNSEEN_FAMILY", 0, 10)
        assert_family_closure("UNSEEN_FAMILY", 10, 10)
        for fam, gf in GRANDFATHERED_PARTIAL.items():
            assert_family_closure(fam, 0, gf + 5)
            assert_family_closure(fam, gf, gf + 5)
            assert_family_closure(fam, gf + 5, gf + 5)
        for fam, bad, tot in (
            ("MATH_F64", 2, 31),
            ("MATH_F64", 9, 31),
            ("PEP3118_NUMERIC_1D", 2, 14),
            ("TUPLE_RETURN", 3, 12),
            ("MATH_PRED", 1, 3),
            ("MATH_INT", 1, 3),
            ("CALL_DEPTH_PERTURB", 1, 5),
        ):
            with self.assertRaises(AssertionError):
                assert_family_closure(fam, bad, tot)

    def test_math_f64_family_closure(self) -> None:
        self.assertEqual(len(MATH_F64_UNARY), 27)
        self.assertEqual(len(MATH_F64_BINARY), 4)
        native_count = 0
        for name in MATH_F64_UNARY:
            valid = 0.5 if name in ("asin", "acos", "atanh") else 1.5
            valid2 = 0.25 if name in ("asin", "acos", "atanh") else 1.25
            info = _diff_calls(
                self,
                f"def f_math_{name}(x):\n    return math.{name}(x)\n",
                f"f_math_{name}",
                lambda v1=valid, v2=valid2: [(v1,), (v1,), (v2,), (v1,)],
                {"math": math},
                label=f"MATH_F64.{name}",
            )
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"MATH_F64.{name}")
            if _is_truly_native(info):
                native_count += 1
            ival = 0 if name in ("asin", "acos", "atanh") else (1 if name == "acosh" else (4 if name == "sqrt" else 7))
            _diff_calls(
                self,
                f"def f_mathi_{name}(x):\n    return math.{name}(x)\n",
                f"f_mathi_{name}",
                lambda iv=ival: [(iv,), (iv,), (iv,)],
                {"math": math},
                label=f"MATH_F64.int.{name}",
            )
        for name in MATH_F64_BINARY:
            info = _diff_calls(
                self,
                f"def f_math_{name}(x, y):\n    return math.{name}(x, y)\n",
                f"f_math_{name}",
                lambda: [(1.5, 2.5), (1.5, 2.5), (0.75, -1.25), (1.5, 2.5)],
                {"math": math},
                label=f"MATH_F64.{name}",
            )
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"MATH_F64.{name}")
            if _is_truly_native(info):
                native_count += 1
            _diff_calls(
                self,
                f"def f_mathi_{name}(x, y):\n    return math.{name}(x, y)\n",
                f"f_mathi_{name}",
                lambda: [(3, 4), (3, 4), (3, 4)],
                {"math": math},
                label=f"MATH_F64.int.{name}",
            )
        assert_family_closure("MATH_F64", native_count, len(MATH_F64_UNARY) + len(MATH_F64_BINARY))

        adv_unary: tuple[tuple[str, float, float], ...] = (
            ("log", 1.5, -1.0),
            ("sqrt", 4.0, -1.0),
            ("asin", 0.5, 2.0),
            ("acosh", 1.5, 0.5),
            ("atanh", 0.5, 1.0),
            ("exp", 1.0, 710.0),
            ("sqrt", 4.0, -0.0),
            ("sin", 1.0, float("nan")),
        )
        for name, warm, bad in adv_unary:
            _diff_calls(
                self,
                f"def f_adv_{name}(x):\n    return math.{name}(x)\n",
                f"f_adv_{name}",
                lambda w=warm, b=bad: [(w,), (w,), (w,), (b,), (w,)],
                {"math": math},
                label=f"MATH_F64.adv.{name}",
            )
        _diff_calls(
            self,
            "def f_adv_pow(x, y):\n    return math.pow(x, y)\n",
            "f_adv_pow",
            lambda: [(2.0, 3.0), (2.0, 3.0), (2.0, 3.0), (-2.0, 0.5), (2.0, 3.0)],
            {"math": math},
            label="MATH_F64.adv.pow",
        )

        class _FakeMath:
            @staticmethod
            def sin(x: float) -> float:
                return x + 123.0

        def _run_patch(under_jit: bool) -> list[tuple[str, Any]]:
            ns: dict[str, Any] = {"math": math}
            code = compile("def f_patch(x):\n    return math.sin(x)\n", "<math_patch>", "exec")
            if under_jit:
                _V16.enable(warmup=1)
                exec(code, ns)
            else:
                with _V16.disabled():
                    exec(code, ns)
            fn = ns["f_patch"]
            out = [_call_outcome(fn, (0.5,)) for _ in range(3)]
            ns["math"] = _FakeMath()
            out.append(_call_outcome(fn, (0.5,)))
            return out

        with _V16.disabled():
            exp_patch = _run_patch(False)
        got_patch = _run_patch(True)
        for i, (e, g) in enumerate(zip(exp_patch, got_patch, strict=True)):
            _assert_outcome_equal(self, e, g, f"MATH_F64.monkey_patch[{i}]", (0.5,))

    def test_math_pred_and_int_family_closures(self) -> None:
        pred_native = 0
        for name in MATH_PRED_OPS:
            info = _diff_calls(
                self,
                f"def f_mpred_{name}(x):\n    return math.{name}(x)\n",
                f"f_mpred_{name}",
                lambda: [
                    (1.5,),
                    (1.5,),
                    (-0.0,),
                    (float("inf"),),
                    (-float("inf"),),
                    (float("nan"),),
                    (42,),
                ],
                {"math": math},
                label=f"MATH_PRED.{name}",
            )
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"MATH_PRED.{name}")
            if _is_truly_native(info):
                pred_native += 1
        assert_family_closure("MATH_PRED", pred_native, len(MATH_PRED_OPS))

        int_native = 0
        for name in MATH_INT_UNARY:
            info = _diff_calls(
                self,
                f"def f_mint_{name}(x):\n    return math.{name}(x)\n",
                f"f_mint_{name}",
                lambda: [(16,), (16,), (0,), (1,), (10**18,), (-1,)],
                {"math": math},
                label=f"MATH_INT.{name}",
            )
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"MATH_INT.{name}")
            if _is_truly_native(info):
                int_native += 1
        for name in MATH_INT_BINARY:
            info = _diff_calls(
                self,
                f"def f_mint_{name}(x, y):\n    return math.{name}(x, y)\n",
                f"f_mint_{name}",
                lambda: [(12, 18), (12, 18), (-6, 15), (0, 0), (1.5, 2)],
                {"math": math},
                label=f"MATH_INT.{name}",
            )
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"MATH_INT.{name}")
            if _is_truly_native(info):
                int_native += 1
        assert_family_closure("MATH_INT", int_native, len(MATH_INT_UNARY) + len(MATH_INT_BINARY))

    def test_tuple_return_closure_refcounts(self) -> None:
        arities = sorted(TUPLE_RETURN_ARITIES)
        native_count = 0
        for arity in arities:
            params = ", ".join(f"a{i}" for i in range(arity))
            src = f"def f_tup_{arity}({params}):\n    return ({params})\n"
            args = tuple(1000003 + i for i in range(arity))
            ref_ns: dict[str, Any] = {}
            jit_ns: dict[str, Any] = {}
            code = compile(src, f"<tuple_{arity}>", "exec")
            with _V16.disabled():
                exec(code, ref_ns)
                exp = ref_ns[f"f_tup_{arity}"](*args)
            _V16.enable(warmup=1)
            exec(code, jit_ns)
            fn = jit_ns[f"f_tup_{arity}"]
            rc_before = [sys.getrefcount(x) for x in args]
            for _ in range(4):
                got = fn(*args)
                self.assertIs(type(got), tuple)
                self.assertEqual(got, exp)
                del got
            rc_after = [sys.getrefcount(x) for x in args]
            self.assertEqual(rc_after, rc_before, f"TUPLE_RETURN[{arity}] arg refcount drift")
            info = _V16.inspect(fn)
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"TUPLE_RETURN[{arity}]")
            if _is_truly_native(info):
                native_count += 1
        assert_family_closure("TUPLE_RETURN", native_count, len(arities))

    def test_pep3118_1d_family_closure(self) -> None:
        native_count = 0
        for fmt in PEP3118_NUMERIC_FORMATS:
            vals: list[int] | list[float] = (
                [1.5, 2.5, 3.5, 4.5, 5.5, 6.5] if fmt in ("f", "d") else [1, 2, 3, 4, 5, 6]
            )

            def _make_read_calls(f: str = fmt, v: list[int] | list[float] = vals) -> list[tuple[Any, ...]]:
                mv = memoryview(array.array(f, v))
                mv_rel = memoryview(array.array(f, v))
                mv_rel.release()
                return [(mv, 0), (mv, 1), (mv, 2), (mv, 5), (mv[::2], 2), (mv[:0], 0), (mv_rel, 0)]

            info = _diff_calls(
                self,
                f"def f_buf_{fmt}(buf, i):\n    return buf[i]\n",
                f"f_buf_{fmt}",
                _make_read_calls,
                label=f"PEP3118.{fmt}",
            )
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"PEP3118.{fmt}")
            if _is_truly_native(info):
                native_count += 1

            w_val: int | float = 7.5 if fmt in ("f", "d") else 7

            def _make_write_calls(
                f: str = fmt,
                v: list[int] | list[float] = vals,
                wv: int | float = w_val,
            ) -> list[tuple[Any, ...]]:
                rw_mv = memoryview(array.array(f, v))
                ro_mv = memoryview(array.array(f, v)).toreadonly()
                return [(rw_mv, 0, wv), (rw_mv, 1, wv), (rw_mv, 2, wv), (ro_mv, 0, wv)]

            _diff_calls(
                self,
                f"def f_bufw_{fmt}(buf, i, v):\n    buf[i] = v\n    return buf[i]\n",
                f"f_bufw_{fmt}",
                _make_write_calls,
                label=f"PEP3118.write.{fmt}",
            )

        for label in ("bytearray", "bytes"):

            def _make_byte_calls(kind: str = label) -> list[tuple[Any, ...]]:
                buf: bytearray | bytes = (
                    bytearray(b"\x01\x02\x03\x04\x05\x06")
                    if kind == "bytearray"
                    else bytes(b"\x01\x02\x03\x04\x05\x06")
                )
                mv = memoryview(buf)
                mv_rel = memoryview(bytearray(b"\x01\x02"))
                mv_rel.release()
                return [(buf, 0), (buf, 1), (buf, 5), (mv[::2], 2), (mv[:0], 0), (mv_rel, 0)]

            info = _diff_calls(
                self,
                f"def f_buf_{label}(b, i):\n    return b[i]\n",
                f"f_buf_{label}",
                _make_byte_calls,
                label=f"PEP3118.{label}",
            )
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"PEP3118.{label}")
            if _is_truly_native(info):
                native_count += 1
            if label == "bytearray":
                _diff_calls(
                    self,
                    "def f_bufw_ba(b, i, v):\n    b[i] = v\n    return b[i]\n",
                    "f_bufw_ba",
                    lambda: [
                        (bytearray(b"\x01\x02\x03"), 0, 9),
                        (bytearray(b"\x01\x02\x03"), 1, 8),
                        (bytes(b"\x01\x02\x03"), 0, 9),
                    ],
                    label="PEP3118.write.bytearray",
                )

        assert_family_closure("PEP3118_NUMERIC_1D", native_count, len(PEP3118_NUMERIC_FORMATS) + 2)

    def test_seq_tail_heterog_and_alias(self) -> None:
        native_count = 0
        info_get = _diff_calls(
            self,
            "def f_seq_get(xs, i):\n    return xs[i]\n",
            "f_seq_get",
            lambda: [
                ([1.0] * 16, 0),
                ([1.0] * 16, 1),
                ([1] * 16, 0),
                ([1] * 16, 1),
                ([], 0),
                ([1.0] * 15 + ["x"], 15),
                ([1.0] * 15 + ["x"], -1),
                ([1] * 16, -1),
            ],
            label="SEQ_TAIL_HETEROG.get",
        )
        if info_get.get("compiled") is True:
            assert_native_witness(self, info_get, label="SEQ_TAIL_HETEROG.get")
        if _is_truly_native(info_get):
            native_count += 1

        info_sum = _diff_calls(
            self,
            "def f_seq_tail_sum(xs):\n    acc = 0.0\n    for i in range(len(xs)):\n        acc += xs[i]\n    return acc\n",
            "f_seq_tail_sum",
            lambda: [
                ([1.0] * 16,),
                ([1.0] * 16,),
                ([1] * 16,),
                ([1] * 16,),
                ([],),
                ([1.0] * 15 + ["x"],),
                ([1.0] * 15 + [-2.5],),
            ],
            label="SEQ_TAIL_HETEROG.sum",
        )
        if info_sum.get("compiled") is True:
            assert_native_witness(self, info_sum, label="SEQ_TAIL_HETEROG.sum")
        if _is_truly_native(info_sum):
            native_count += 1

        def _alias_run(under_jit: bool) -> tuple[list[tuple[str, Any]], list[tuple[Any, ...]], int]:
            ns: dict[str, Any] = {}
            code = compile(
                "def f_alias(a, b):\n"
                "    x = a[0]\n"
                "    b[0] = 99\n"
                "    return x + a[0]\n",
                "<seq_alias>",
                "exec",
            )
            if under_jit:
                _V16.enable(warmup=1)
                exec(code, ns)
            else:
                with _V16.disabled():
                    exec(code, ns)
            fn = ns["f_alias"]
            out = []
            inputs: list[tuple[Any, ...]] = []
            for _ in range(3):
                pair = ([10, 20], [30, 40])
                inputs.append((_snapshot_obj(pair[0]), _snapshot_obj(pair[1])))
                out.append(_call_outcome(fn, pair))
            aliased = [10, 20]
            snap = _snapshot_obj(aliased)
            inputs.append(("aliased", snap, snap))
            out.append(_call_outcome(fn, (aliased, aliased)))
            info = _V16.inspect(fn) if under_jit else {}
            return out, inputs, int(_is_truly_native(info))

        with _V16.disabled():
            exp_al, _, _ = _alias_run(False)
        got_al, alias_inputs, nat_al = _alias_run(True)
        for idx, (e, g, inp) in enumerate(zip(exp_al, got_al, alias_inputs, strict=True)):
            _assert_outcome_equal(self, e, g, f"SEQ_TAIL_HETEROG.alias[{idx}]", inp)
        native_count += nat_al

        def _uaf_run(under_jit: bool) -> tuple[tuple[str, Any], int, int]:
            ns: dict[str, Any] = {}
            code = compile(
                "def f_swap_head(a, b):\n"
                "    x = a[0]\n"
                "    a[0] = b\n"
                "    return x\n",
                "<seq_uaf>",
                "exec",
            )
            if under_jit:
                _V16.enable(warmup=1)
                exec(code, ns)
            else:
                with _V16.disabled():
                    exec(code, ns)
            fn = ns["f_swap_head"]
            sentinel = object()
            replacement = object()
            for _ in range(3):
                holder = [object()]
                res = fn(holder, object())
                del res, holder
            holder = [sentinel]
            rc0 = sys.getrefcount(sentinel)
            out = _call_outcome(fn, (holder, replacement))
            same = 1 if (out[0] == "val" and out[1] is sentinel) else 0
            del out, holder
            rc_drift = sys.getrefcount(sentinel) - rc0
            info = _V16.inspect(fn) if under_jit else {}
            return ("val", same), rc_drift, int(_is_truly_native(info))

        with _V16.disabled():
            exp_uaf, exp_drift, _ = _uaf_run(False)
        got_uaf, got_drift, nat_uaf = _uaf_run(True)
        _assert_outcome_equal(
            self, exp_uaf, got_uaf, "SEQ_TAIL_HETEROG.swap_head", (["sentinel"], "replacement")
        )
        self.assertEqual(got_drift, exp_drift, "SEQ_TAIL_HETEROG.swap_head refcount drift")
        native_count += nat_uaf

        assert_family_closure("SEQ_TAIL_HETEROG", native_count, 4)

    def test_call_depth_perturb_family_closure(self) -> None:
        native_count = 0
        for depth in CALL_CHAIN_DEPTHS:
            lines = ["def leaf(x):", "    return x * 2 + 1"]
            prev = "leaf"
            for k in range(1, depth + 1):
                cur = f"wrap_{k}"
                lines.append(f"def {cur}(x):")
                lines.append(f"    return {prev}(x) + 1")
                prev = cur
            src = "\n".join(lines) + "\n"
            info = _diff_calls(
                self,
                src,
                prev,
                lambda: [(3,), (4,), (5,), (-7,)],
                label=f"CALL_DEPTH_PERTURB.d{depth}",
            )
            if info.get("compiled") is True:
                assert_native_witness(self, info, label=f"CALL_DEPTH_PERTURB.d{depth}")
            if _is_truly_native(info):
                native_count += 1
        assert_family_closure("CALL_DEPTH_PERTURB", native_count, len(CALL_CHAIN_DEPTHS))

    def test_math_f64_bitwise_and_cf_parity(self) -> None:
        non_dyadic_unit = tuple(-0.997 + i * (1.994 / 512.0) for i in range(513))
        non_dyadic_pos = tuple((i + 1) * 0.000137 + (i % 7) * 0.0113 for i in range(512))
        non_dyadic_signed = tuple(-12.345 + i * 0.0487 for i in range(512))
        non_dyadic_acosh = tuple(1.0 + i * 0.0193 for i in range(512))
        non_dyadic_log1p = tuple(-0.991 + i * 0.0237 for i in range(512))
        pow2_neighbors = (
            math.nextafter(1.0, 0.0),
            1.0,
            math.nextafter(1.0, 2.0),
            math.nextafter(0.5, 0.0),
            0.5,
            math.nextafter(0.5, 1.0),
        )

        def _unary_grid(op: str) -> tuple[list[float], list[float]]:
            if op in ("asin", "acos", "atanh"):
                hot = list(non_dyadic_unit) + [-0.0, 0.0, 2.0**-53, -(2.0**-53), 2.0**-1022]
                edge = [2.0**-1074, -(2.0**-1074), float("nan")]
                if op != "atanh":
                    hot += [-1.0, 1.0]
                return hot, edge
            if op == "acosh":
                hot = list(non_dyadic_acosh) + [1.0, math.nextafter(1.0, 2.0), 1e10, 1e150]
                return hot, [float("inf"), float("nan")]
            if op in ("sqrt", "log", "log2", "log10"):
                hot = list(non_dyadic_pos) + list(pow2_neighbors) + [
                    2.0**-1074,
                    2.0**-1022,
                    2.0**-450,
                    2.0**500,
                    1e300,
                ]
                if op == "sqrt":
                    hot += [0.0, -0.0]
                return hot, [float("inf"), float("nan")]
            if op == "log1p":
                hot = list(non_dyadic_log1p) + [-0.0, 0.0, 2.0**-53, -(2.0**-53), 2.0**-1074, 1e100]
                return hot, [float("inf"), float("nan")]
            if op in ("exp", "exp2", "expm1", "sinh", "cosh"):
                hot = list(-18.7 + i * 0.0731 for i in range(512)) + [
                    -0.0,
                    0.0,
                    2.0**-53,
                    -(2.0**-53),
                    2.0**-1074,
                    -700.0,
                ]
                return hot, [float("-inf"), float("nan")]
            if op in ("floor", "ceil", "trunc"):
                hot = list(non_dyadic_signed) + list(pow2_neighbors) + [
                    -0.0,
                    0.0,
                    2.0**-1074,
                    -(2.0**-1074),
                    float(1 << 52),
                    -float(1 << 52),
                ]
                return hot, [1e100, -1e100]
            hot = list(non_dyadic_signed) + list(pow2_neighbors) + [
                -0.0,
                0.0,
                2.0**-1074,
                -(2.0**-1074),
                2.0**-450,
                2.0**500,
            ]
            return hot, [float("inf"), float("-inf"), float("nan")]

        for name in MATH_F64_UNARY:
            hot_vals, edge_vals = _unary_grid(name)
            info = _diff_calls(
                self,
                f"def f_dense_{name}(x):\n    return math.{name}(x)\n",
                f"f_dense_{name}",
                lambda hv=hot_vals: [(x,) for x in hv],
                {"math": math},
                label=f"MATH_DENSE.{name}",
            )
            assert_native_witness(self, info, label=f"MATH_DENSE.{name}")
            if edge_vals:
                _diff_calls(
                    self,
                    f"def f_edge_{name}(x):\n    return math.{name}(x)\n",
                    f"f_edge_{name}",
                    lambda ev=edge_vals, w=hot_vals[0]: [(w,), (w,)] + [(x,) for x in ev],
                    {"math": math},
                    label=f"MATH_EDGE.{name}",
                )
            cval = hot_vals[7]
            cf_info = _diff_calls(
                self,
                f"def f_cf_{name}(x):\n    return math.{name}({cval!r})\n",
                f"f_cf_{name}",
                lambda: [(0.25,), (0.5,), (1.25,), (-0.75,)],
                {"math": math},
                label=f"MATH_CF.{name}",
            )
            assert_native_witness(self, cf_info, label=f"MATH_CF.{name}")

        bin_dense = [((i + 1) * 0.0001, 0.5) for i in range(512)] + [
            ((i + 1) * 0.000137, 0.371 + (i % 19) * 0.073) for i in range(256)
        ]
        bin_edges: dict[str, list[tuple[float, float]]] = {
            "hypot": [
                (0.0, -0.0),
                (-0.0, 0.0),
                (0.6, 0.8),
                (1.0, 2.0**-26),
                (1.0, 2.0**-27),
                (1.0, 2.0**-53),
                (2.0**-450, 2.0**-476),
                (2.0**-450, 2.0**-1074),
                (2.0**-1074, 2.0**-1074),
                (1e200, 1e200),
                (1e-200, 1e-200),
                (float("inf"), float("nan")),
                (float("nan"), float("inf")),
                (1.0, float("nan")),
                (float("nan"), 1.0),
                # Midpoint tie witnesses (y^2 == x * ulp(x)) across fast & slow scales.
                *[
                    (x * sc, y * sc)
                    for x, y in ((289.0 / 256.0, 17.0 * 2.0**-30), (25.0 / 16.0, 5.0 * 2.0**-28))
                    for sc in (1.0, 2.0**500, 2.0**-450, 2.0**-600, 2.0**-1022)
                ],
                *[
                    (
                        ((m * m) / float(1 << (2 * (m.bit_length() - 1)))),
                        m * (2.0 ** (-26 - (m.bit_length() - 1))),
                    )
                    for m in range(16, 144)
                ],
            ],
            "atan2": [
                (0.0, 0.0),
                (0.0, -0.0),
                (-0.0, 0.0),
                (-0.0, -0.0),
                (float("inf"), float("inf")),
                (float("-inf"), float("-inf")),
                (1.0, float("nan")),
            ],
            "copysign": [
                (0.0, -0.0),
                (-0.0, 0.0),
                (1.0, -0.0),
                (float("inf"), -1.0),
                (float("nan"), -1.0),
            ],
            "pow": [
                (2.0, 0.0),
                (0.0, 0.0),
                (-2.0, 3.0),
                (-2.0, -3.0),
                (1.0, float("nan")),
                (float("nan"), 0.0),
                (float("inf"), 0.0),
            ],
        }
        for name in MATH_F64_BINARY:
            pairs = list(bin_dense) + bin_edges[name]
            info = _diff_calls(
                self,
                f"def f_dense_{name}(x, y):\n    return math.{name}(x, y)\n",
                f"f_dense_{name}",
                lambda ps=pairs: ps,
                {"math": math},
                label=f"MATH_DENSE.{name}",
            )
            assert_native_witness(self, info, label=f"MATH_DENSE.{name}")
            cx, cy = bin_dense[11]
            cf_info = _diff_calls(
                self,
                f"def f_cf_{name}(z):\n    return math.{name}({cx!r}, {cy!r})\n",
                f"f_cf_{name}",
                lambda: [(0.25,), (0.5,), (1.25,), (-0.75,)],
                {"math": math},
                label=f"MATH_CF.{name}",
            )
            assert_native_witness(self, cf_info, label=f"MATH_CF.{name}")
        for idx, (hx, hy) in enumerate(
            (
                (289.0 / 256.0, 17.0 * 2.0**-30),
                (25.0 / 16.0, 5.0 * 2.0**-28),
                ((25.0 / 16.0) * 2.0**500, (5.0 * 2.0**-28) * 2.0**500),
            )
        ):
            hcf_info = _diff_calls(
                self,
                f"def f_cf_hypot_tie_{idx}(z):\n    return math.hypot({hx!r}, {hy!r})\n",
                f"f_cf_hypot_tie_{idx}",
                lambda: [(0.25,), (0.5,), (1.25,), (-0.75,)],
                {"math": math},
                label=f"MATH_CF.hypot_tie_{idx}",
            )
            assert_native_witness(self, hcf_info, label=f"MATH_CF.hypot_tie_{idx}")

        for op_name, expr in (("truediv", "x / y"), ("floordiv", "x // y"), ("mod", "x % y")):
            arith_pairs = [
                (0.1 + i * 0.037, (0.07 + (i % 13) * 0.11) * (1.0 if i % 2 == 0 else -1.0))
                for i in range(256)
            ]
            info = _diff_calls(
                self,
                f"def f_arith_{op_name}(x, y):\n    return {expr}\n",
                f"f_arith_{op_name}",
                lambda ps=arith_pairs: ps,
                label=f"F64_ARITH_DENSE.{op_name}",
            )
            assert_native_witness(self, info, label=f"F64_ARITH_DENSE.{op_name}")

    def test_parity_error_reports_pre_call_input(self) -> None:
        with self.assertRaises(AssertionError) as cm:
            _assert_outcome_equal(
                self,
                ("val", 0.500000999999),
                ("val", 0.5000009999989999),
                "MATH.hypot[call#0]",
                (0.001, 0.5),
            )
        msg = str(cm.exception)
        self.assertNotIn("False is not true", msg)
        self.assertIn("args=(0.001, 0.5)", msg)
        self.assertIn("diff=1 ULP", msg)

        # End-to-end _diff_calls check: mutating bytearray write succeeds (01 02 03 -> 09 02 03)
        # while return value differs under enabled vs disabled; failure must show pre-call bytes.
        mut_src = (
            "def f_mut_diag(buf, idx, val):\n"
            "    buf[idx] = val\n"
            "    return 1 if _probe_enabled() else 0\n"
        )
        with self.assertRaises(AssertionError) as cm_ba:
            _diff_calls(
                self,
                mut_src,
                "f_mut_diag",
                lambda: [(bytearray(b"\x01\x02\x03"), 0, 9)],
                {"_probe_enabled": _V16.is_enabled},
                label="MUT.ba",
            )
        ba_msg = str(cm_ba.exception)
        self.assertIn(repr(b"\x01\x02\x03"), ba_msg)
        self.assertNotIn(repr(b"\x09\x02\x03"), ba_msg)
        self.assertIn("expected=0 (int), got=1 (int)", ba_msg)

        # Shared memoryview buffer reused across writes: call#1 fails while call#0 matches;
        # failure must show the exact pre-call bytes of call#1 (01 0b 0c), not call#2 or post-call.
        mv_src = (
            "def f_mv_diag(mv, idx, val):\n"
            "    mv[idx] = val\n"
            "    return (1 if (idx == 1 and _probe_enabled()) else 0)\n"
        )

        def _make_mv_calls() -> list[tuple[Any, ...]]:
            backing = bytearray(b"\x0a\x0b\x0c")
            mv = memoryview(backing)
            return [(mv, 0, 1), (mv, 1, 2), (mv, 2, 3)]

        with self.assertRaises(AssertionError) as cm_mv:
            _diff_calls(
                self,
                mv_src,
                "f_mv_diag",
                _make_mv_calls,
                {"_probe_enabled": _V16.is_enabled},
                label="MUT.mv",
            )
        mv_msg = str(cm_mv.exception)
        self.assertIn("MUT.mv[call#1]", mv_msg)
        self.assertIn(repr(b"\x01\x0b\x0c"), mv_msg)
        self.assertIn("'rw'", mv_msg)
        self.assertNotIn(repr(b"\x01\x02\x0c"), mv_msg)
        self.assertNotIn(repr(b"\x01\x02\x03"), mv_msg)

        # Writable vs read-only and strided vs contiguous memoryviews over equal logical bytes
        # report distinct modes/layouts, and released memoryviews remain reportable without raising.
        rw_mv = memoryview(bytearray(b"\x01\x03\x05"))
        ro_mv = memoryview(b"\x01\x03\x05")
        strided_mv = memoryview(bytearray(b"\x01\x02\x03\x04\x05\x06"))[::2]
        with self.assertRaises(AssertionError) as cm_rw:
            _assert_outcome_equal(self, ("val", 0), ("val", 1), "MV.rw", (_snapshot_obj(rw_mv), 2))
        with self.assertRaises(AssertionError) as cm_ro:
            _assert_outcome_equal(self, ("val", 0), ("val", 1), "MV.ro", (_snapshot_obj(ro_mv), 2))
        with self.assertRaises(AssertionError) as cm_st:
            _assert_outcome_equal(
                self, ("val", 5), ("val", 3), "MV.strided", (_snapshot_obj(strided_mv), 2)
            )
        self.assertIn("'rw'", str(cm_rw.exception))
        self.assertIn("(1,)", str(cm_rw.exception))
        self.assertIn("'ro'", str(cm_ro.exception))
        self.assertIn("(2,)", str(cm_st.exception))
        self.assertIn(repr(b"\x01\x02\x03\x04\x05\x06"), str(cm_st.exception))
        self.assertNotEqual(_snapshot_obj(rw_mv), _snapshot_obj(ro_mv))
        self.assertNotEqual(_snapshot_obj(rw_mv), _snapshot_obj(strided_mv))
        strided_mv.release()
        rw_mv.release()
        self.assertEqual(_snapshot_obj(rw_mv), ("mv", "<released>"))


@dataclasses.dataclass(slots=True)
class _SlotVec2:
    x: float
    y: float


class _SlotBase:
    __slots__ = ("a",)

    def __init__(self, a: int) -> None:
        self.a = a


class _SlotEmptyMixin:
    __slots__ = ()


class _SlotMulti(_SlotBase, _SlotEmptyMixin):
    __slots__ = ("b",)

    def __init__(self, a: int, b: int) -> None:
        self.a = a
        self.b = b


class _SlotMaybe:
    __slots__ = ("x",)

    def __init__(self, flag: bool) -> None:
        if flag:
            self.x = 7


class _SlotUnset:
    __slots__ = ("x",)

    def __init__(self, _unused: int) -> None:
        pass


class _SlotBadRet:
    __slots__ = ("x",)

    def __init__(self, x: int):
        self.x = x
        return 1  # type: ignore[misc]


class _SlotWithDict:
    __slots__ = ("x", "__dict__")

    def __init__(self, x: int) -> None:
        self.x = x


class _SlotCustomGet:
    __slots__ = ("x",)

    def __init__(self, x: int) -> None:
        self.x = x

    def __getattribute__(self, name: str) -> Any:
        return object.__getattribute__(self, name)


class _SlotCustomNew:
    __slots__ = ("x",)

    def __new__(cls, x: int) -> _SlotCustomNew:
        inst = object.__new__(cls)
        inst.x = x + 10
        return inst


class _SlotWithDel:
    __slots__ = ("x",)

    def __init__(self, x: int) -> None:
        self.x = x

    def __del__(self) -> None:
        pass


class _SlotNode:
    __slots__ = ("x", "y")

    def __init__(self, x: int, y: Any) -> None:
        self.x = x
        self.y = y


class TestSlottedAttr(unittest.TestCase):
    def setUp(self) -> None:
        _V16.enable(warmup=1)

    def tearDown(self) -> None:
        _V16.disable()

    def test_slotted_loop_zero_guards(self) -> None:
        """Dataclass slots loop compiles natively with zero guards in loop."""

        def slotted_sum(seed: int) -> tuple[float, float]:
            point = _SlotVec2(seed * 0.125, 0.5)
            for i in range(64):
                point.x += point.y
                point.y = i * 0.125
            return point.x, point.y

        with _V16.disabled():
            want = slotted_sum(5)
        got = slotted_sum(5)
        self.assertEqual(got, want)
        info = _V16.inspect(slotted_sum)
        assert_native_witness(self, info)
        metrics = info.get("compile_metrics") or {}
        self.assertEqual(metrics.get("guards_in_loop", -1), 0, info)

    def test_slotted_alias_mutation(self) -> None:
        """Aliased references to the same virtual instance observe stores."""

        def aliased(a: int, b: int) -> int:
            p = _SlotNode(a, b)
            alias = p
            alias.x = p.x + 10
            p.y = alias.y * 2
            return p.x + alias.y

        with _V16.disabled():
            want = aliased(3, 4)
        self.assertEqual(aliased(3, 4), want)
        assert_native_witness(self, _V16.inspect(aliased))

    def test_slotted_multi_inheritance(self) -> None:
        """Inherited __slots__ descriptors resolve via MRO byte offsets."""

        def run_mi(seed: int) -> int:
            item = _SlotMulti(seed, 5)
            acc = 0
            for i in range(32):
                item.a += i
                item.b = (item.b + i) & 1023
                acc += item.a + item.b
            return acc

        with _V16.disabled():
            want = run_mi(9)
        self.assertEqual(run_mi(9), want)
        info = _V16.inspect(run_mi)
        assert_native_witness(self, info)
        self.assertEqual((info.get("compile_metrics") or {}).get("guards_in_loop", -1), 0, info)

    def test_slotted_nested_and_with_dict(self) -> None:
        """Nested virtual instances and slot data descriptors with __dict__ work."""

        def nested(seed: int) -> int:
            outer = _SlotNode(seed, _SlotNode(seed + 1, seed + 2))
            outer.y.x += 10
            return outer.x + outer.y.x + outer.y.y

        def hybrid(seed: int) -> int:
            h = _SlotWithDict(seed)
            h.x += 5
            return h.x

        with _V16.disabled():
            wn = nested(7)
            wh = hybrid(11)
        self.assertEqual(nested(7), wn)
        self.assertEqual(hybrid(11), wh)
        assert_native_witness(self, _V16.inspect(nested))
        assert_native_witness(self, _V16.inspect(hybrid))

    def test_slotted_unset_and_rejects(self) -> None:
        """Unset slots and custom object protocols keep exact stock semantics."""

        def read_unset(n: int) -> Any:
            return _SlotUnset(n).x

        def call_bad_ret(n: int) -> Any:
            return _SlotBadRet(n).x

        def call_custom_get(n: int) -> Any:
            return _SlotCustomGet(n).x

        def call_custom_new(n: int) -> Any:
            return _SlotCustomNew(n).x

        def call_with_del(n: int) -> Any:
            return _SlotWithDel(n).x

        def call_maybe(flag: bool) -> Any:
            return _SlotMaybe(flag).x

        with self.assertRaises(AttributeError):
            read_unset(1)
        with self.assertRaises(TypeError):
            call_bad_ret(1)
        self.assertEqual(call_custom_get(4), 4)
        self.assertEqual(call_custom_new(4), 14)
        self.assertEqual(call_with_del(4), 4)
        self.assertEqual(call_maybe(True), 7)
        with self.assertRaises(AttributeError):
            call_maybe(False)

    def test_slotted_type_mutation_invalid(self) -> None:
        """Mutating slot descriptor or __init__ invalidates immediately."""
        local_ns: dict[str, Any] = {}
        exec(
            "class Dyn:\n"
            "    __slots__ = ('x', 'y')\n"
            "    def __init__(self, x, y):\n"
            "        self.x = x\n"
            "        self.y = y\n"
            "def f(a, b):\n"
            "    p = Dyn(a, b)\n"
            "    return p.x + p.y\n",
            local_ns,
        )
        cls, fn = local_ns["Dyn"], local_ns["f"]
        self.assertEqual(fn(2, 3), 5)
        before = _V16.inspect(fn)
        assert_native_witness(self, before)

        orig_init = cls.__init__

        def new_init(self: Any, x: int, y: int) -> None:
            self.x = x * 10
            self.y = y

        cls.__init__ = new_init
        # First call after type mutation retires stale spec; second recompiles natively.
        self.assertEqual(fn(2, 3), 23)
        after_retire = _V16.inspect(fn)
        assert_counter_deltas(self, before, after_retire, native_ok_returns=0, stock_fallbacks=1)
        self.assertEqual(fn(2, 3), 23)
        after_recomp = _V16.inspect(fn)
        assert_counter_deltas(
            self, after_retire, after_recomp, native_ok_returns=1, stock_fallbacks=0
        )

        cls.__init__ = orig_init
        orig_x = cls.x
        cls.x = property(lambda self: 99, lambda self, v: None)
        self.assertEqual(fn(2, 3), 102)
        after_prop = _V16.inspect(fn)
        assert_counter_deltas(
            self, after_recomp, after_prop, native_ok_returns=0, stock_fallbacks=1
        )
        cls.x = orig_x

    def test_slotted_base_and_code_mut(self) -> None:
        """Mutating parent class descriptor or __init__.__code__ invalidates."""
        local_ns: dict[str, Any] = {}
        exec(
            "class Parent:\n"
            "    __slots__ = ('a',)\n"
            "class Child(Parent):\n"
            "    __slots__ = ('b',)\n"
            "    def __init__(self, a, b):\n"
            "        self.a = a\n"
            "        self.b = b\n"
            "def g(a, b):\n"
            "    c = Child(a, b)\n"
            "    return c.a + c.b\n",
            local_ns,
        )
        parent, child, fn = local_ns["Parent"], local_ns["Child"], local_ns["g"]
        self.assertEqual(fn(3, 4), 7)
        assert_native_witness(self, _V16.inspect(fn))

        orig_a = parent.a
        parent.a = property(lambda self: 100, lambda self, v: None)
        self.assertEqual(fn(3, 4), 104)
        parent.a = orig_a

        def alt_init(self: Any, a: int, b: int) -> None:
            self.a = a
            self.b = b * 100

        child.__init__.__code__ = alt_init.__code__
        self.assertEqual(fn(3, 4), 403)

    def test_slotted_gc_and_thread_race(self) -> None:
        """Concurrent threads calling slotted constructor + mutations stay exact."""

        def compute(seed: int) -> float:
            p = _SlotVec2(seed * 0.25, 1.0)
            for i in range(64):
                p.x += p.y
                p.y = i * 0.25
            return p.x

        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                for k in range(32):
                    s = tid * 100 + k
                    with _V16.disabled():
                        want = compute(s)
                    got = compute(s)
                    if got != want:
                        raise AssertionError((tid, k, got, want))
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            self.assertFalse(t.is_alive(), "slotted worker thread hung")
        self.assertEqual(errors, [])

    def test_slotted_dead_loop_alloc(self) -> None:
        """Per-iteration virtual allocation converges via VirtId GC."""

        def loop_alloc(seed: int) -> float:
            acc = 0.0
            for i in range(64):
                p = _SlotVec2(seed + i * 0.5, i * 0.25)
                acc += p.x + p.y
            return acc

        with _V16.disabled():
            want = loop_alloc(3)
        self.assertEqual(loop_alloc(3), want)
        assert_native_witness(self, _V16.inspect(loop_alloc))

    def test_slotted_readonly_rejected(self) -> None:
        """C member_descriptor with Py_READONLY rejects STORE_ATTR cleanly."""
        local_ns: dict[str, Any] = {}
        exec(
            "class ReadOnlySlot:\n"
            "    __slots__ = ('x',)\n"
            "    def __init__(self, x):\n"
            "        self.x = x\n"
            "ReadOnlySlot.ro = slice.start\n"
            "def write_ro(n):\n"
            "    s = ReadOnlySlot(n)\n"
            "    s.ro = 9\n"
            "    return s.x\n",
            local_ns,
        )
        fn = local_ns["write_ro"]
        with self.assertRaises(TypeError):
            fn(5)
        self.assertEqual(_V16.inspect(fn)["native_ok_returns"], 0)

    def test_slotted_new_setattr_del_mut(self) -> None:
        """Overriding __new__/__setattr__ or deleting a slot invalidates."""
        local_ns: dict[str, Any] = {}
        exec(
            "class Mut:\n"
            "    __slots__ = ('x',)\n"
            "    def __init__(self, x):\n"
            "        self.x = x\n"
            "def f(n):\n"
            "    return Mut(n).x\n",
            local_ns,
        )
        cls, fn = local_ns["Mut"], local_ns["f"]
        self.assertEqual(fn(3), 3)
        assert_native_witness(self, _V16.inspect(fn))

        cls.__setattr__ = lambda self, k, v: object.__setattr__(self, k, v + 50)
        self.assertEqual(fn(3), 53)
        del cls.__setattr__
        self.assertEqual(fn(3), 3)
        self.assertEqual(fn(4), 4)

        seen: list[int] = []

        def alt_new(sub_cls: Any, x: int) -> Any:
            seen.append(x)
            return object.__new__(sub_cls)

        cls.__new__ = staticmethod(alt_new)
        self.assertEqual(fn(3), 3)
        self.assertEqual(seen, [3])

        del cls.x
        with self.assertRaises(AttributeError):
            fn(3)

    def test_slotted_empty_init_and_unicode(self) -> None:
        """Zero-arg object.__init__ and non-ASCII slot names work and invalidate."""
        local_ns: dict[str, Any] = {}
        exec(
            "class Empty:\n"
            "    __slots__ = ('x',)\n"
            "def make_empty(n):\n"
            "    e = Empty()\n"
            "    e.x = n + 7\n"
            "    return e.x\n"
            "def bad_empty(n):\n"
            "    return Empty(n).x\n"
            "class Uni:\n"
            "    __slots__ = ('α',)\n"
            "    def __init__(self, v):\n"
            "        self.α = v\n"
            "def read_uni(n):\n"
            "    return Uni(n + 1).α\n",
            local_ns,
        )
        self.assertEqual(local_ns["make_empty"](5), 12)
        assert_native_witness(self, _V16.inspect(local_ns["make_empty"]))
        with self.assertRaises(TypeError):
            local_ns["bad_empty"](5)
        self.assertEqual(_V16.inspect(local_ns["bad_empty"])["native_ok_returns"], 0)
        self.assertEqual(local_ns["read_uni"](5), 6)
        assert_native_witness(self, _V16.inspect(local_ns["read_uni"]))
        local_ns["Uni"].α = property(lambda self: 999, lambda self, v: None)
        self.assertEqual(local_ns["read_uni"](5), 999)


class _PlainProp:
    def __init__(self, x: int) -> None:
        self._x = x

    @property
    def x(self) -> int:
        return self._x

    @x.setter
    def x(self, value: int) -> None:
        self._x = value

    def add_scaled(self, k: int) -> int:
        return self._x + k * 3


class _ReadOnlyProp:
    def __init__(self, x: int) -> None:
        self._x = x

    @property
    def x(self) -> int:
        return self._x


class _WriteOnlyProp:
    def __init__(self, x: int) -> None:
        self._x = x

    def _set_x(self, v: int) -> None:
        self._x = v

    x = property(None, _set_x)


class TestSplitDictAndProperty(unittest.TestCase):
    def setUp(self) -> None:
        _V16.enable(warmup=1)

    def tearDown(self) -> None:
        _V16.disable()

    def test_split_dict_property_loop(self) -> None:
        """Plain split-dict class with @property getter/setter hits 0 loop guards."""

        def prop_loop(seed: int) -> int:
            obj = _PlainProp(seed)
            for i in range(64):
                obj.x = obj.x + i
            return obj.x

        with _V16.disabled():
            want = prop_loop(5)
        self.assertEqual(prop_loop(5), want)
        info = _V16.inspect(prop_loop)
        assert_native_witness(self, info)
        self.assertEqual((info.get("compile_metrics") or {}).get("guards_in_loop", -1), 0, info)

    def test_split_dict_method_and_shadow(self) -> None:
        """Bound methods inline natively and instance dict shadows method lookup."""

        def call_method(seed: int) -> int:
            obj = _PlainProp(seed)
            acc = 0
            for i in range(32):
                acc += obj.add_scaled(i & 7)
                obj.x = obj.x + 1
            return acc

        def stored_bound(seed: int) -> int:
            obj = _PlainProp(seed)
            m = obj.add_scaled
            obj.x = seed + 10
            return m(4)

        def shadowed(seed: int) -> int:
            obj = _PlainProp(seed)
            obj.add_scaled = seed + 99
            return obj.add_scaled

        for fn, args in ((call_method, (7,)), (stored_bound, (3,)), (shadowed, (2,))):
            with _V16.disabled():
                want = fn(*args)
            self.assertEqual(fn(*args), want)
            assert_native_witness(self, _V16.inspect(fn))

    def test_split_dict_prop_mut_invalid(self) -> None:
        """Mutating property descriptor or fget/fset __code__ invalidates safely."""
        local_ns: dict[str, Any] = {}
        exec(
            "class Box:\n"
            "    def __init__(self, x):\n"
            "        self._x = x\n"
            "    @property\n"
            "    def x(self):\n"
            "        return self._x\n"
            "    @x.setter\n"
            "    def x(self, v):\n"
            "        self._x = v\n"
            "def f(n):\n"
            "    b = Box(n)\n"
            "    b.x = b.x + 1\n"
            "    return b.x\n",
            local_ns,
        )
        cls, fn = local_ns["Box"], local_ns["f"]
        self.assertEqual(fn(4), 5)
        before = _V16.inspect(fn)
        assert_native_witness(self, before)

        def alt_get(self: Any) -> int:
            return self._x * 10

        cls.x.fget.__code__ = alt_get.__code__
        # b.x reads 4 * 10 = 40, sets _x = 41, final b.x reads 41 * 10 = 410.
        self.assertEqual(fn(4), 410)
        after_retire = _V16.inspect(fn)
        assert_counter_deltas(self, before, after_retire, native_ok_returns=0, stock_fallbacks=1)
        self.assertEqual(fn(4), 410)
        after_recomp = _V16.inspect(fn)
        assert_counter_deltas(
            self, after_retire, after_recomp, native_ok_returns=1, stock_fallbacks=0
        )

        def ro_write(n: int) -> int:
            r = _ReadOnlyProp(n)
            r.x = 1  # type: ignore[misc]
            return r.x

        def wo_read(n: int) -> int:
            w = _WriteOnlyProp(n)
            return w.x  # type: ignore[no-any-return]

        with self.assertRaises(AttributeError):
            ro_write(2)
        with self.assertRaises(AttributeError):
            wo_read(2)

        local_ns2: dict[str, Any] = {}
        exec(
            "class RetSetter:\n"
            "    def __init__(self, v):\n"
            "        self._v = v\n"
            "    @property\n"
            "    def v(self):\n"
            "        return self._v\n"
            "    @v.setter\n"
            "    def v(self, val):\n"
            "        self._v = val + 3\n"
            "        return 999\n"
            "def call_ret_setter(n):\n"
            "    obj = RetSetter(n)\n"
            "    obj.v = n\n"
            "    return obj.v\n",
            local_ns2,
        )
        rs_fn = local_ns2["call_ret_setter"]
        self.assertEqual(rs_fn(4), 7)
        assert_native_witness(self, _V16.inspect(rs_fn))

        # Non-interned attribute name in co_names must fall back safely rather than miss shadowing.
        non_intern = ("add_" + "scaled").encode("ascii").decode("ascii")
        self.assertIsNot(non_intern, sys.intern("add_scaled"))

        def read_shadowed(seed: int) -> Any:
            obj = _PlainProp(seed)
            obj.add_scaled = seed + 42
            return obj.add_scaled

        ni_code = read_shadowed.__code__.replace(co_names=("_PlainProp", non_intern))
        # CPython 3.15 code.replace() re-interns co_names; py315.c still checks CHECK_INTERNED.
        self.assertIs(ni_code.co_names[1], sys.intern("add_scaled"))
        ni_fn = types.FunctionType(ni_code, read_shadowed.__globals__)
        self.assertEqual(ni_fn(3), 45)
        assert_native_witness(self, _V16.inspect(ni_fn))

    def test_split_dict_method_mut_and_race(self) -> None:
        """Replacing a method invalidates and concurrent 3.15t calls stay exact."""
        local_ns: dict[str, Any] = {}
        exec(
            "class Calc:\n"
            "    def __init__(self, v):\n"
            "        self.v = v\n"
            "    def step(self, k):\n"
            "        return self.v + k\n"
            "def run(v, k):\n"
            "    c = Calc(v)\n"
            "    return c.step(k)\n",
            local_ns,
        )
        cls, fn = local_ns["Calc"], local_ns["run"]
        self.assertEqual(fn(3, 4), 7)
        assert_native_witness(self, _V16.inspect(fn))
        cls.step = lambda self, k: self.v * k
        self.assertEqual(fn(3, 4), 12)

        def call_prop(s: int, k: int) -> int:
            obj = _PlainProp(s)
            return obj.add_scaled(k)

        self.assertEqual(call_prop(5, 2), 11)
        assert_native_witness(self, _V16.inspect(call_prop))
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                for k in range(32):
                    s = tid * 50 + k
                    got = call_prop(s, k)
                    if got != s + k * 3:
                        raise AssertionError((tid, k, got, s + k * 3))
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            self.assertFalse(t.is_alive(), "split-dict worker thread hung")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
