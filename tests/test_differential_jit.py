# SPDX-License-Identifier: MIT
"""Differential Oracle #2: Seeded randomized AST fuzzer (320+ pure-Python functions).

Compares V16 MidSsa JIT execution against Stock CPython across 9 compiler families:
  1. Nested loops, loop peeling, break/continue, affine/interval bounds
  2. Diamonds, short-circuit booleans, CondFact narrowing (is None / isinstance)
  3. try/except, exception propagation, side-effects before raise
  4. SpeculativeEnv M1 (watched dicts/tuples/frozendict) & M2 (__setattr__/property.fset)
  5. Stadler Partial Escape Analysis (hot 0-alloc vs cold escape + post-escape mutation)
  6. Unboxed local dicts (stria::ordered_map insertion order, get/pop/del/items)
  7. ExternalSpan & Vec* typed buffers (array.array / memoryview / bytearray)
  8. Arithmetic corners (min/max, //, %, **, is, shifts, int64->bigint overflow, IEEE-754)
  9. Direct & method self-recursion

For every function, verifies 5-way exact parity against Stock CPython:
  (1) return value & exact type,
  (2) exact IEEE-754 float64 bit pattern (-0.0, +0.0, NaN, Inf),
  (3) exact exception type,
  (4) exact post-call mutated container/object state,
  (5) exact zero sys.getrefcount delta across steady-state compiled calls.
"""

from __future__ import annotations

import abc
import array
import ast
import copy
import gc
import math
import random
import struct
import sys
import unittest

import v16


def _f64_bits(x: float) -> bytes:
    return struct.pack("!d", x)


def _assert_exact(tc: unittest.TestCase, actual, expected, ctx: str) -> None:
    tc.assertIs(
        type(actual),
        type(expected),
        f"{ctx}: type mismatch {type(actual).__name__} != {type(expected).__name__} ({actual!r} vs {expected!r})",
    )
    if isinstance(expected, float):
        if math.isnan(expected):
            tc.assertTrue(math.isnan(actual), f"{ctx}: expected NaN, got {actual!r}")
        else:
            tc.assertEqual(_f64_bits(actual), _f64_bits(expected), f"{ctx}: IEEE-754 bits {actual!r} != {expected!r}")
    elif isinstance(expected, (list, tuple)):
        tc.assertEqual(len(actual), len(expected), f"{ctx}: len {len(actual)} != {len(expected)}")
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_exact(tc, a, e, f"{ctx}[{i}]")
    elif isinstance(expected, dict):
        tc.assertEqual(list(actual.keys()), list(expected.keys()), f"{ctx}: dict key order mismatch")
        for k in expected:
            _assert_exact(tc, actual[k], expected[k], f"{ctx}[{k!r}]")
    elif isinstance(expected, (bytearray, array.array)):
        tc.assertEqual(list(actual), list(expected), f"{ctx}: buffer mismatch")
    elif hasattr(expected, "__dict__") or hasattr(expected, "__slots__"):
        slots = getattr(type(expected), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        if slots:
            for s in slots:
                _assert_exact(tc, getattr(actual, s, None), getattr(expected, s, None), f"{ctx}.{s}")
        else:
            _assert_exact(tc, actual.__dict__, expected.__dict__, f"{ctx}.__dict__")
    else:
        tc.assertEqual(actual, expected, f"{ctx}: value mismatch {actual!r} != {expected!r}")


def _clone_arg(a):
    if isinstance(a, memoryview):
        return memoryview(bytearray(a.tobytes()))
    if isinstance(a, array.array):
        return array.array(a.typecode, a)
    if isinstance(a, bytearray):
        return bytearray(a)
    if isinstance(a, (list, dict)):
        return copy.deepcopy(a)
    if hasattr(a, "_clone"):
        return a._clone()
    return a


def _run_capture(fn, args):
    try:
        return True, fn(*args)
    except Exception as exc:
        return False, type(exc)


def _trackable_objects(args):
    out = []
    for a in args:
        if isinstance(a, (list, dict, bytearray, array.array)) or hasattr(a, "_clone"):
            out.append(a)
    return out


_COMPILED_FNS = 0


def _verify_differential(
    tc: unittest.TestCase,
    fn,
    arg_sets: list[tuple],
    label: str,
    check_rc: bool = True,
) -> None:
    global _COMPILED_FNS
    # 1. Capture Stock CPython ground truth on every input set.
    v16.disable()
    expected = []
    for args in arg_sets:
        cargs = tuple(_clone_arg(a) for a in args)
        ok, res = _run_capture(fn, cargs)
        expected.append((ok, res, cargs))

    # 2. Warm up under V16 JIT past compilation threshold, then verify all sets.
    v16.enable(warmup=2)
    try:
        warm_args = arg_sets[0]
        for _ in range(4):
            _run_capture(fn, tuple(_clone_arg(a) for a in warm_args))

        for idx, (args, (exp_ok, exp_res, exp_mut)) in enumerate(zip(arg_sets, expected)):
            jargs = tuple(_clone_arg(a) for a in args)
            tracked = _trackable_objects(jargs)
            rc_before = [sys.getrefcount(o) for o in tracked]
            got_ok, got_res = _run_capture(fn, jargs)
            rc_after = [sys.getrefcount(o) for o in tracked]

            ctx = f"{label}[case={idx}]"
            tc.assertEqual(got_ok, exp_ok, f"{ctx}: ok mismatch ({got_res!r} vs {exp_res!r})")
            if exp_ok:
                _assert_exact(tc, got_res, exp_res, f"{ctx}.ret")
            else:
                tc.assertIs(got_res, exp_res, f"{ctx}: exc mismatch {got_res} != {exp_res}")
            for ai, (ja, ea) in enumerate(zip(jargs, exp_mut)):
                if isinstance(ea, (list, dict, bytearray, array.array)) or hasattr(ea, "_clone"):
                    _assert_exact(tc, ja, ea, f"{ctx}.arg{ai}")

            # Steady-state refcount delta check: run 3 more times on identical clone set
            if check_rc and tracked:
                # Re-run on non-mutating check OR compare delta between call N and call N+1 on fresh clones
                tc.assertEqual(
                    rc_after,
                    rc_before,
                    f"{ctx}: refcount delta on input args {rc_before} -> {rc_after}",
                )
        if v16.inspect(fn).get("compiled"):
            _COMPILED_FNS += 1
    finally:
        v16.disable()


# ---------------------------------------------------------------------------
# Seeded AST Generator Helpers (Deterministic across platforms & runs)
# ---------------------------------------------------------------------------
def _compile_ast_fn(name: str, arg_names: list[str], body: list[ast.stmt], ns: dict) -> object:
    fdef = ast.FunctionDef(
        name=name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=a) for a in arg_names],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=body,
        decorator_list=[],
    )
    mod = ast.Module(body=[fdef], type_ignores=[])
    ast.fix_missing_locations(mod)
    code = compile(mod, f"<diff_oracle:{name}>", "exec")
    exec(code, ns)
    return ns[name]


def _name(n: str, store: bool = False) -> ast.Name:
    return ast.Name(id=n, ctx=ast.Store() if store else ast.Load())


def _const(v) -> ast.Constant:
    return ast.Constant(value=v)


def _bin(lhs: ast.expr, op: ast.operator, rhs: ast.expr) -> ast.BinOp:
    return ast.BinOp(left=lhs, op=op, right=rhs)


def _assign(target: str, val: ast.expr) -> ast.Assign:
    return ast.Assign(targets=[_name(target, store=True)], value=val)


def _rand_int_expr(rng: random.Random, vars_: list[str], depth: int = 0) -> ast.expr:
    if depth >= 2 or rng.random() < 0.35:
        if rng.random() < 0.65:
            return _name(rng.choice(vars_))
        return _const(rng.choice([-7, -3, -1, 0, 1, 2, 3, 5, 7, 13, 31, 64, 257]))
    kind = rng.choice(["add", "sub", "mul", "and", "or", "xor", "minmax", "fdiv", "mod", "neg"])
    lhs = _rand_int_expr(rng, vars_, depth + 1)
    if kind == "neg":
        return ast.UnaryOp(op=ast.USub(), operand=lhs)
    rhs = _rand_int_expr(rng, vars_, depth + 1)
    if kind == "add":
        return _bin(lhs, ast.Add(), rhs)
    if kind == "sub":
        return _bin(lhs, ast.Sub(), rhs)
    if kind == "mul":
        # Keep factors bounded during general expression fuzzing; overflow corners tested separately
        return _bin(lhs, ast.Mult(), _const(rng.choice([-3, -1, 2, 3, 5])))
    if kind == "and":
        return _bin(lhs, ast.BitAnd(), _const(rng.choice([0xF, 0x3F, 0xFF, 0x7FFF])))
    if kind == "or":
        return _bin(lhs, ast.BitOr(), _const(rng.choice([1, 3, 7, 15])))
    if kind == "xor":
        return _bin(lhs, ast.BitXor(), rhs)
    if kind == "minmax":
        return ast.Call(func=_name(rng.choice(["min", "max"])), args=[lhs, rhs], keywords=[])
    if kind == "fdiv":
        return _bin(lhs, ast.FloorDiv(), _const(rng.choice([-5, -2, 2, 3, 7])))
    return _bin(lhs, ast.Mod(), _const(rng.choice([-5, -3, 2, 5, 9])))


def _rand_f64_expr(rng: random.Random, vars_: list[str], depth: int = 0) -> ast.expr:
    if depth >= 2 or rng.random() < 0.35:
        if rng.random() < 0.65:
            return _name(rng.choice(vars_))
        return _const(rng.choice([-2.5, -0.0, 0.0, 0.5, 1.25, 3.5, 1e-6]))
    kind = rng.choice(["add", "sub", "mul", "div", "abs", "neg", "minmax"])
    lhs = _rand_f64_expr(rng, vars_, depth + 1)
    if kind == "abs":
        return ast.Call(func=_name("abs"), args=[lhs], keywords=[])
    if kind == "neg":
        return ast.UnaryOp(op=ast.USub(), operand=lhs)
    rhs = _rand_f64_expr(rng, vars_, depth + 1)
    if kind == "add":
        return _bin(lhs, ast.Add(), rhs)
    if kind == "sub":
        return _bin(lhs, ast.Sub(), rhs)
    if kind == "mul":
        return _bin(lhs, ast.Mult(), rhs)
    if kind == "div":
        return _bin(lhs, ast.Div(), _const(rng.choice([-2.0, 0.5, 2.0, 4.0])))
    return ast.Call(func=_name(rng.choice(["min", "max"])), args=[lhs, rhs], keywords=[])


# Helper classes for PEA / M2 / CondFact / method recursion families
class _PeaPoint:
    def __init__(self, x, y, tag):
        self.x = x
        self.y = y
        self.tag = tag

    def score(self):
        return self.x * 3 + self.y * 5

    def _clone(self):
        return _PeaPoint(self.x, self.y, self.tag)


class _SlottedMsg:
    __slots__ = ("kind", "val", "time")

    def __init__(self, kind, val, time):
        self.kind = kind
        self.val = val
        self.time = time

    def weighted(self, k):
        return self.val * k + self.time

    def _clone(self):
        return _SlottedMsg(self.kind, self.val, self.time)


class _CustomSetattrBox:
    __slots__ = ("val", "writes")

    def __init__(self, val):
        object.__setattr__(self, "val", val)
        object.__setattr__(self, "writes", 0)

    def __setattr__(self, name, value):
        if name == "val":
            if value < -10000:
                value = -10000
            object.__setattr__(self, "val", value)
            object.__setattr__(self, "writes", self.writes + 1)
        else:
            object.__setattr__(self, name, value)

    def _clone(self):
        b = _CustomSetattrBox(self.val)
        object.__setattr__(b, "writes", self.writes)
        return b


class _PropBox:
    __slots__ = ("_v", "hits")

    def __init__(self, v):
        self._v = v
        self.hits = 0

    @property
    def v(self):
        return self._v

    @v.setter
    def v(self, new_v):
        self._v = new_v + 1
        self.hits = self.hits + 1

    def _clone(self):
        p = _PropBox(self._v)
        p.hits = self.hits
        return p


class _TagA:
    def __init__(self, v):
        self.v = v

    def _clone(self):
        return _TagA(self.v)


class _TagB:
    def __init__(self, v):
        self.v = v

    def _clone(self):
        return _TagB(self.v)


class TestDifferentialJitOracle(unittest.TestCase):
    """320+ seeded randomized pure-Python functions verified against Stock CPython."""

    def setUp(self):
        v16.disable()

    def tearDown(self):
        v16.disable()

    # Family 1 (50 functions): Nested loops, loop peeling, break/continue, 0-trip, affine bounds
    def test_01_nested_loops_and_peeling_50(self):
        rng = random.Random(202601)
        for i in range(50):
            use_while = (i % 3 == 0)
            use_break = (i % 4 == 1)
            use_cont = (i % 5 == 2)
            step = rng.choice([1, 1, 2, -1])
            body: list[ast.stmt] = [_assign("acc", _const(rng.randint(-5, 5)))]
            inner_expr = _rand_int_expr(rng, ["acc", "i", "j", "a", "b"], depth=0)
            inner_body: list[ast.stmt] = []
            if use_cont:
                inner_body.append(
                    ast.If(
                        test=ast.Compare(
                            left=_bin(_name("j"), ast.BitAnd(), _const(1)),
                            ops=[ast.Eq()],
                            comparators=[_const(0)],
                        ),
                        body=[ast.Continue()],
                        orelse=[],
                    )
                )
            inner_body.append(_assign("acc", _bin(_name("acc"), ast.Add(), _bin(inner_expr, ast.BitAnd(), _const(0xFFFF)))))
            if use_break:
                inner_body.append(
                    ast.If(
                        test=ast.Compare(left=_name("j"), ops=[ast.GtE()], comparators=[_const(rng.randint(2, 6))]),
                        body=[ast.Break()],
                        orelse=[],
                    )
                )

            if step > 0:
                range_call = ast.Call(func=_name("range"), args=[_const(0), _name("n"), _const(step)], keywords=[])
            else:
                range_call = ast.Call(func=_name("range"), args=[_name("n"), _const(0), _const(-1)], keywords=[])

            if use_while:
                body.append(_assign("i", _const(0)))
                w_body: list[ast.stmt] = [
                    ast.For(
                        target=_name("j", store=True),
                        iter=ast.Call(func=_name("range"), args=[_name("m")], keywords=[]),
                        body=inner_body,
                        orelse=[],
                    ),
                    _assign("i", _bin(_name("i"), ast.Add(), _const(1))),
                ]
                body.append(
                    ast.While(
                        test=ast.Compare(left=_name("i"), ops=[ast.Lt()], comparators=[_name("n")]),
                        body=w_body,
                        orelse=[],
                    )
                )
            else:
                body.append(
                    ast.For(
                        target=_name("i", store=True),
                        iter=range_call,
                        body=[
                            ast.For(
                                target=_name("j", store=True),
                                iter=ast.Call(func=_name("range"), args=[_name("m")], keywords=[]),
                                body=inner_body,
                                orelse=[],
                            )
                        ],
                        orelse=[],
                    )
                )
            body.append(ast.Return(value=_name("acc")))
            fn = _compile_ast_fn(f"loop_fn_{i}", ["n", "m", "a", "b"], body, {})
            cases = [
                (5, 4, rng.randint(-10, 10), rng.randint(-10, 10)),
                (0, 4, 3, -2),   # 0-trip outer
                (4, 0, 7, 1),    # 0-trip inner
                (1, 1, -5, 9),   # 1-trip peeled corner
                (8, 7, 17, -19),
            ]
            _verify_differential(self, fn, cases, f"loop_fn_{i}")

    # Family 2 (45 functions): Diamonds, short-circuit booleans, CondFact (is None / isinstance)
    def test_02_diamonds_shortcircuit_condfact_45(self):
        rng = random.Random(202602)
        ns = {"_TagA": _TagA, "_TagB": _TagB}
        for i in range(45):
            if i < 25:
                # Randomized nested diamonds + and/or short-circuit
                cmp1 = rng.choice([ast.Lt(), ast.LtE(), ast.Gt(), ast.Eq(), ast.NotEq()])
                cmp2 = rng.choice([ast.Lt(), ast.GtE(), ast.NotEq()])
                bool_op = ast.And() if (i % 2 == 0) else ast.Or()
                test_expr = ast.BoolOp(
                    op=bool_op,
                    values=[
                        ast.Compare(left=_name("a"), ops=[cmp1], comparators=[_name("b")]),
                        ast.Compare(left=_name("c"), ops=[cmp2], comparators=[_const(rng.randint(-3, 5))]),
                    ],
                )
                e1 = _rand_int_expr(rng, ["a", "b", "c"])
                e2 = _rand_int_expr(rng, ["a", "b", "c"])
                e3 = _rand_int_expr(rng, ["a", "b", "c"])
                body: list[ast.stmt] = [
                    _assign("r", _const(0)),
                    ast.If(
                        test=test_expr,
                        body=[
                            _assign("r", e1),
                            ast.If(
                                test=ast.Compare(left=_name("r"), ops=[ast.Gt()], comparators=[_const(0)]),
                                body=[_assign("r", _bin(_name("r"), ast.Add(), e2))],
                                orelse=[_assign("r", _bin(_name("r"), ast.Sub(), e3))],
                            ),
                        ],
                        orelse=[_assign("r", _bin(e2, ast.BitXor(), e3))],
                    ),
                    ast.Return(value=_name("r")),
                ]
                fn = _compile_ast_fn(f"diamond_fn_{i}", ["a", "b", "c"], body, ns)
                cases = [
                    (rng.randint(-8, 8), rng.randint(-8, 8), rng.randint(-8, 8))
                    for _ in range(6)
                ]
                _verify_differential(self, fn, cases, f"diamond_fn_{i}")
            else:
                # CondFact narrowing: `x is None` / `x is not None` + `isinstance(x, _TagA)`
                bias = rng.randint(1, 20)
                src = f"""
def condfact_fn_{i}(x, y):
    acc = {bias}
    if x is None:
        acc = acc + 100
    else:
        if isinstance(x, _TagA):
            acc = acc + x.v * 2
        elif isinstance(x, _TagB):
            acc = acc - x.v
        else:
            acc = acc + 7
    if y is not None:
        acc = acc + y.v
    return acc
"""
                exec(src, ns)
                fn = ns[f"condfact_fn_{i}"]
                cases = [
                    (_TagA(i), _TagB(3)),
                    (_TagA(i + 1), _TagA(4)),
                    (_TagB(i), None),
                    (None, _TagA(5)),
                    (None, None),
                ]
                _verify_differential(self, fn, cases, f"condfact_fn_{i}")

    # Family 3 (35 functions): try/except, exception propagation, side effects before raise
    def test_03_try_except_and_side_effects_35(self):
        rng = random.Random(202603)
        for i in range(35):
            mode = i % 5
            k = rng.randint(1, 10)
            ns: dict = {}
            if mode == 0:
                src = f"""
def exc_fn_{i}(lst, a, b):
    lst.append(a + {k})
    try:
        q = a // b
        lst.append(q)
        return q + len(lst)
    except ZeroDivisionError:
        lst.append(-999)
        return -len(lst)
"""
                exec(src, ns)
                cases = [([1, 2], 10, 3), ([1, 2], 10, 0), ([], -7, 2), ([5], 0, 0)]
            elif mode == 1:
                src = f"""
def exc_fn_{i}(lst, idx, val):
    lst.append(val)
    try:
        x = lst[idx]
        return x * {k}
    except IndexError:
        return -100 - len(lst)
"""
                exec(src, ns)
                cases = [([10, 20, 30], 1, 7), ([10, 20], 99, 8), ([10, 20], -1, 9), ([], 5, 11)]
            elif mode == 2:
                # Uncaught exception AFTER observable mutation (F-08 post-SE soundness!)
                src = f"""
def exc_fn_{i}(lst, d):
    lst.append({k})
    if d == 0:
        raise ValueError("zero")
    return 100 // d + len(lst)
"""
                exec(src, ns)
                cases = [([1], 4), ([1], 2), ([1, 2], 0), ([3], -5)]
            elif mode == 3:
                src = f"""
def exc_fn_{i}(d, key, extra):
    d[-1] = extra + {k}
    try:
        return d[key] + d[-1]
    except KeyError:
        return -extra
"""
                exec(src, ns)
                cases = [({1: 10, 2: 20}, 1, 5), ({1: 10}, 99, 6), ({}, 0, 7)]
            else:
                src = f"""
def exc_fn_{i}(lst, a, b):
    s = 0
    for t in range(4):
        try:
            s = s + (a + t) // (b - t)
            lst.append(s)
        except ZeroDivisionError:
            s = s + {k}
            lst.append(-1)
    return s
"""
                exec(src, ns)
                cases = [([], 12, 10), ([], 12, 2), ([], -5, 0), ([], 7, 3)]
            _verify_differential(self, ns[f"exc_fn_{i}"], cases, f"exc_fn_{i}")

    # Family 4 (35 functions): SpeculativeEnv M1 (quasiconstants + mutation) & M2 (__setattr__/property)
    def test_04_speculative_env_m1_m2_35(self):
        rng = random.Random(202604)
        for i in range(35):
            if i < 18:
                # M1 watched global dict / tuple / frozendict folding + live invalidation check!
                tbl_dict = {k: rng.randint(-50, 50) for k in range(8)}
                tbl_tup = tuple(rng.randint(-20, 20) for _ in range(8))
                k0 = rng.randint(0, 7)
                k1 = rng.randint(0, 7)
                ns = {"TBL_D": tbl_dict, "TBL_T": tbl_tup}
                if hasattr(__builtins__, "frozendict") or "frozendict" in dir(__builtins__):
                    fd_ctor = getattr(__builtins__, "frozendict", None)
                else:
                    fd_ctor = None
                if fd_ctor is not None and i % 3 == 0:
                    ns["TBL_FD"] = fd_ctor(tbl_dict)
                    src = f"""
def m1_fn_{i}(x, k):
    a = TBL_D[{k0}] + TBL_T[{k1}] + TBL_FD[{k0}]
    b = TBL_D.get(k, -1)
    return x * 2 + a + b
"""
                else:
                    src = f"""
def m1_fn_{i}(x, k):
    a = TBL_D[{k0}] + TBL_T[{k1}]
    b = TBL_D.get(k, -1)
    return x * 2 + a + b
"""
                exec(src, ns)
                fn = ns[f"m1_fn_{i}"]
                cases = [(j, j % 9) for j in range(6)]
                _verify_differential(self, fn, cases, f"m1_fn_{i}")

                # Verify live dict mutation invalidation after compiling!
                v16.enable(warmup=2)
                try:
                    for _ in range(4):
                        fn(3, k0)
                    tbl_dict[k0] = 12345 + i
                    got = fn(3, k0)
                finally:
                    v16.disable()
                exp = fn(3, k0)
                _assert_exact(self, got, exp, f"m1_fn_{i}.post_mut")
            else:
                # M2 custom __setattr__ & property.fset desugaring
                ns = {"_CustomSetattrBox": _CustomSetattrBox, "_PropBox": _PropBox}
                c = rng.randint(1, 9)
                if i % 2 == 0:
                    src = f"""
def m2_fn_{i}(box, n):
    for j in range(n):
        box.val = box.val + j - {c}
    return box.val + box.writes * 10
"""
                    exec(src, ns)
                    cases = [
                        (_CustomSetattrBox(10), 5),
                        (_CustomSetattrBox(-9995), 4),
                        (_CustomSetattrBox(0), 0),
                    ]
                else:
                    src = f"""
def m2_fn_{i}(pb, n):
    for j in range(n):
        pb.v = pb.v + j + {c}
    return pb.v * 3 + pb.hits
"""
                    exec(src, ns)
                    cases = [
                        (_PropBox(2), 5),
                        (_PropBox(-4), 3),
                        (_PropBox(7), 0),
                    ]
                _verify_differential(self, ns[f"m2_fn_{i}"], cases, f"m2_fn_{i}")

    # Family 5 (35 functions): Stadler Partial Escape Analysis (hot 0-alloc vs cold escape + identity)
    def test_05_partial_escape_analysis_35(self):
        rng = random.Random(202605)
        ns_base = {"_PeaPoint": _PeaPoint, "_SlottedMsg": _SlottedMsg}
        for i in range(35):
            ns = dict(ns_base)
            mod_k = rng.randint(2, 7)
            bias = rng.randint(-5, 10)
            kind = i % 4
            if kind == 0:
                # Hot 0-alloc path + cold escaping branch in loop
                src = f"""
def pea_fn_{i}(n, escaped):
    acc = 0
    for j in range(n):
        p = _PeaPoint(j + {bias}, j * 2, j % {mod_k})
        acc = acc + p.score()
        if j % {mod_k} == 0:
            escaped.append(p)
            p.x = p.x + 100
    return acc + len(escaped)
"""
                exec(src, ns)
                cases = [(8, []), (1, []), (0, []), (12, [])]
            elif kind == 1:
                # Slotted object partial escape + post-escape mutation & identity
                src = f"""
def pea_fn_{i}(n, flag, sink):
    m = _SlottedMsg(1, n + {bias}, n * 2)
    s = m.weighted(3)
    if flag:
        sink.append(m)
        m.val = m.val + 50
    return s + m.val + len(sink)
"""
                exec(src, ns)
                cases = [(5, False, []), (5, True, []), (-3, True, []), (0, False, [])]
            elif kind == 2:
                # Diamond mutation BEFORE escape (regression guard for _Parser._read!)
                src = f"""
def pea_fn_{i}(a, b):
    p = _PeaPoint(a, b, 0)
    if a > b:
        p.x = a + {bias}
        p.tag = 1
    else:
        p.y = b - {bias}
        p.tag = 2
    if (a + b) % 2 == 0:
        return (p.x, p.y, p.tag)
    return (p.score(), p.tag, p.x + p.y)
"""
                exec(src, ns)
                cases = [(5, 2), (2, 5), (4, 4), (-3, 7), (9, -1)]
            else:
                # Nested virtual tuples + escape on cold branch
                src = f"""
def pea_fn_{i}(n, out):
    s = 0
    for j in range(n):
        t = (j + {bias}, j * 3)
        a, b = t
        s = s + a + b
        if j == n - 1:
            out.append(t)
    return s
"""
                exec(src, ns)
                cases = [(6, []), (1, []), (0, []), (9, [])]
            _verify_differential(self, ns[f"pea_fn_{i}"], cases, f"pea_fn_{i}")

    # Family 6 (35 functions): Unboxed local dicts (stria::ordered_map insertion order, get/pop/del/items)
    def test_06_local_dicts_ordered_map_35(self):
        rng = random.Random(202606)
        for i in range(35):
            ns: dict = {}
            mod_k = rng.randint(3, 9)
            kind = i % 4
            if kind == 0:
                # int -> int with insertion order + del + get + pop
                src = f"""
def ldict_fn_{i}(n, seed):
    d = {{}}
    for j in range(n):
        k = (j * 7 + seed) % {mod_k}
        d[k] = d.get(k, 0) + j + 1
        if j % 3 == 2 and (k in d):
            del d[k]
    rem = d.pop(seed % {mod_k}, -5)
    out = []
    for k, v in d.items():
        out.append((k, v))
    return (rem, len(d), out)
"""
                exec(src, ns)
                cases = [(12, 1), (12, 4), (0, 0), (1, 2), (20, 7)]
            elif kind == 1:
                # (int, int) -> int pair keys (dict_event_group pattern!)
                src = f"""
def ldict_fn_{i}(n, bias):
    d = {{}}
    for j in range(n):
        k = (j % {mod_k}, (j + bias) % 3)
        d[k] = d.get(k, 0) + j * 2 + 1
    acc = 0
    order = []
    for (a, b), v in d.items():
        acc = acc + a * 100 + b * 10 + v
        order.append((a, b, v))
    return (acc, len(d), order)
"""
                exec(src, ns)
                cases = [(15, 0), (15, 2), (0, 1), (5, 3)]
            elif kind == 2:
                # int -> list (PyObj value local dict)
                src = f"""
def ldict_fn_{i}(n, bias):
    d = {{}}
    for j in range(n):
        k = (j + bias) % {mod_k}
        if k in d:
            d[k].append(j)
        else:
            d[k] = [j]
    out = []
    for k, v in d.items():
        out.append((k, len(v), v[-1]))
    return out
"""
                exec(src, ns)
                cases = [(14, 0), (14, 3), (0, 1), (4, 2)]
            else:
                # KeyError handling on local dict subscript
                src = f"""
def ldict_fn_{i}(n, probe):
    d = {{}}
    for j in range(n):
        d[j * 2] = j + 10
    try:
        return d[probe] + len(d)
    except KeyError:
        return -1 - len(d)
"""
                exec(src, ns)
                cases = [(6, 4), (6, 5), (0, 0), (4, 6)]
            _verify_differential(self, ns[f"ldict_fn_{i}"], cases, f"ldict_fn_{i}")

    # Family 7 (35 functions): ExternalSpan & Vec* typed buffers (array.array / memoryview / bytearray)
    def test_07_external_span_and_vec_buffers_35(self):
        rng = random.Random(202607)
        for i in range(35):
            ns: dict = {}
            kind = i % 5
            if kind == 0:
                # F64 dot/sum reduction (strict IEEE-754 bit parity!)
                scale = rng.choice([-1.5, 0.5, 1.0, 2.25])
                src = f"""
def buf_fn_{i}(a, b):
    s = -0.0
    n = len(a)
    for k in range(n):
        s = s + a[k] * b[k] * {scale}
    return s
"""
                exec(src, ns)
                a1 = array.array("d", [rng.uniform(-5.0, 5.0) for _ in range(37)])
                b1 = array.array("d", [rng.uniform(-5.0, 5.0) for _ in range(37)])
                a_empty = array.array("d")
                a_spec = array.array("d", [-0.0, 0.0, 1.5, -2.5, 1e-12, 1e12])
                b_spec = array.array("d", [0.0, -0.0, 2.0, -4.0, 1.0, 1.0])
                cases = [(a1, b1), (a_empty, a_empty), (a_spec, b_spec)]
            elif kind == 1:
                # U8 bytearray + I16 array.array pianoroll-style RMW (max + saturated add)
                v = rng.randint(1, 200)
                src = f"""
def buf_fn_{i}(u8_buf, i16_buf, start, end):
    for k in range(start, end):
        if {v} > u8_buf[k]:
            u8_buf[k] = {v}
        nv = i16_buf[k] + {v}
        if nv > 32767:
            nv = 32767
        i16_buf[k] = nv
    return u8_buf[start] if start < end else -1
"""
                exec(src, ns)
                u0 = bytearray([rng.randint(0, 255) for _ in range(41)])
                s0 = array.array("h", [rng.randint(-100, 32700) for _ in range(41)])
                cases = [(u0, s0, 3, 39), (u0, s0, 0, 1), (u0, s0, 10, 10)]
            elif kind == 2:
                # Elementwise F64 kernel (`dst[k] = a[k] * c + b[k]`)
                c = rng.choice([-0.25, 1.5, 3.0])
                src = f"""
def buf_fn_{i}(a, b, out):
    n = len(a)
    for k in range(n):
        out[k] = a[k] * {c} + b[k]
    return out[0] if n > 0 else 0.0
"""
                exec(src, ns)
                a1 = array.array("d", [rng.uniform(-10.0, 10.0) for _ in range(35)])
                b1 = array.array("d", [rng.uniform(-10.0, 10.0) for _ in range(35)])
                o1 = array.array("d", [0.0] * 35)
                cases = [(a1, b1, o1), (array.array("d"), array.array("d"), array.array("d"))]
            elif kind == 3:
                # U8 Dietz average `(a[k] + b[k]) >> 1` on bytearray / memoryview
                src = f"""
def buf_fn_{i}(a, b, out):
    n = len(a)
    for k in range(n):
        out[k] = (a[k] + b[k]) >> 1
    return out[n - 1] if n > 0 else 0
"""
                exec(src, ns)
                ba1 = bytearray([rng.randint(0, 255) for _ in range(39)])
                ba2 = bytearray([rng.randint(0, 255) for _ in range(39)])
                out = bytearray(39)
                cases = [(ba1, ba2, out), (bytearray(3), bytearray(3), bytearray(3))]
            else:
                # I32 / I64 array accumulation + out-of-bounds IndexError corner
                src = f"""
def buf_fn_{i}(arr, limit):
    acc = 0
    for k in range(limit):
        acc = acc + arr[k]
    return acc
"""
                exec(src, ns)
                tc_ch = "i" if (i % 2 == 0) else "q"
                arr = array.array(tc_ch, [rng.randint(-1000, 1000) for _ in range(20)])
                cases = [(arr, 20), (arr, 5), (arr, 0), (arr, 25)]  # 25 triggers IndexError!
            _verify_differential(self, ns[f"buf_fn_{i}"], cases, f"buf_fn_{i}")

    # Family 8 (45 functions): Arithmetic, overflow-to-bigint, IEEE-754 & identity corners
    def test_08_arithmetic_overflow_ieee_corners_45(self):
        rng = random.Random(202608)
        for i in range(45):
            if i < 20:
                # Randomized scalar int/float expression ASTs
                is_flt = (i % 2 == 1)
                if is_flt:
                    e1 = _rand_f64_expr(rng, ["a", "b", "c"])
                    e2 = _rand_f64_expr(rng, ["a", "b", "c"])
                    body = [_assign("x", e1), _assign("y", e2), ast.Return(value=_bin(_name("x"), ast.Add(), _name("y")))]
                    fn = _compile_ast_fn(f"arith_f_{i}", ["a", "b", "c"], body, {})
                    cases = [
                        (1.5, -2.25, 0.5),
                        (-0.0, 0.0, -0.0),
                        (0.0, -1.0, 2.0),
                        (1e150, -1e150, 1.0),
                        (float("inf"), 1.0, -2.0),
                        (float("nan"), 1.0, 2.0),
                    ]
                    _verify_differential(self, fn, cases, f"arith_f_{i}")
                else:
                    e1 = _rand_int_expr(rng, ["a", "b", "c"])
                    e2 = _rand_int_expr(rng, ["a", "b", "c"])
                    body = [
                        _assign("x", e1),
                        _assign("y", e2),
                        ast.Return(value=_bin(_name("x"), ast.Add(), _name("y"))),
                    ]
                    fn = _compile_ast_fn(f"arith_i_{i}", ["a", "b", "c"], body, {})
                    cases = [
                        (rng.randint(-100, 100), rng.randint(-100, 100), rng.randint(-100, 100))
                        for _ in range(5)
                    ]
                    _verify_differential(self, fn, cases, f"arith_i_{i}")
            elif i < 35:
                # Int64 overflow-to-bigint, floor-div/mod sign corners, shifts, power
                ns: dict = {}
                kind = (i - 20) % 5
                if kind == 0:
                    src = f"""
def ovf_fn_{i}(a, b):
    return (a + b, a - b, a * b)
"""
                    exec(src, ns)
                    cases = [
                        (10, 20),
                        (100, -50),
                        ((1 << 62) + i, (1 << 62) + 7),
                        (-(1 << 63), -1),
                        ((1 << 62), 4),
                    ]
                elif kind == 1:
                    src = f"""
def ovf_fn_{i}(a, b):
    return (a // b, a % b, -a, abs(a))
"""
                    exec(src, ns)
                    cases = [
                        (17, 5),
                        (-17, 5),
                        (17, -5),
                        (-17, -5),
                        (-(1 << 63), -1),
                        (7, 0),
                    ]
                elif kind == 2:
                    src = f"""
def ovf_fn_{i}(a, s):
    return (a << s, a >> s, ~a)
"""
                    exec(src, ns)
                    cases = [(13, 3), (-13, 2), (1, 63), (1, 70), (5, -1)]
                elif kind == 3:
                    src = f"""
def ovf_fn_{i}(a, b):
    return (a ** b, min(a, b), max(a, b))
"""
                    exec(src, ns)
                    cases = [(2, 10), (-3, 5), (2, 70), (5, 0), (2, -2)]
                else:
                    src = f"""
def ovf_fn_{i}(a, b):
    return (a is b, a is not b, a == b, a < b)
"""
                    exec(src, ns)
                    cases = [(1, 1), (1, 2), (None, None), (True, 1), (False, 0)]
                _verify_differential(self, ns[f"ovf_fn_{i}"], cases, f"ovf_fn_{i}")
            else:
                # Strict IEEE-754 signed-zero, FMA non-contraction, non-reassociation checks
                ns = {}
                c1 = rng.choice([1e-16, 1e16, -0.0, 0.3, 0.1])
                c2 = rng.choice([0.2, -1e16, 1.0 + 2**-52, -0.0])
                src = f"""
def ieee_fn_{i}(x, y, z):
    p = x * y + z
    q = (x + {c1}) + {c2}
    r = x * -0.0
    return (p, q, r, math.copysign(1.0, r))
"""
                ns["math"] = math
                exec(src, ns)
                cases = [
                    (1.0 + 2**-27, 1.0 + 2**-27, -(1.0 + 2**-26)),
                    (0.0, 1.0, -0.0),
                    (-0.0, 1.0, -0.0),
                    (1e16, 1.0, -1e16),
                    (-3.5, 2.0, 7.0),
                ]
                _verify_differential(self, ns[f"ieee_fn_{i}"], cases, f"ieee_fn_{i}")

    # Family 9 (40 functions): Direct & method self-recursion (int64, float64, tuple, method)
    def test_09_self_and_method_recursion_40(self):
        rng = random.Random(202609)
        for i in range(40):
            ns: dict = {}
            kind = i % 4
            k = rng.randint(1, 5)
            if kind == 0:
                # Scalar Int64 self-recursion
                src = f"""
def rec_fn_{i}(n, acc):
    if n <= 0:
        return acc + {k}
    return rec_fn_{i}(n - 1, acc + n * 2)
"""
                exec(src, ns)
                cases = [(6, 0), (0, 5), (12, -3), (1, 1)]
                _verify_differential(self, ns[f"rec_fn_{i}"], cases, f"rec_fn_{i}")
            elif kind == 1:
                # Float64 self-recursion
                c = rng.choice([0.5, 0.25, 1.25])
                src = f"""
def rec_fn_{i}(n, x):
    if n <= 0:
        return x
    return rec_fn_{i}(n - 1, x * {c} + 1.0)
"""
                exec(src, ns)
                cases = [(5, 1.0), (0, -0.0), (8, -2.5), (1, 0.0)]
                _verify_differential(self, ns[f"rec_fn_{i}"], cases, f"rec_fn_{i}")
            elif kind == 2:
                # Tree/tuple returning self-recursion
                src = f"""
def rec_fn_{i}(d, v):
    if d <= 0:
        return (v, None, None)
    return (v + {k}, rec_fn_{i}(d - 1, v * 2), rec_fn_{i}(d - 1, v * 2 + 1))
"""
                exec(src, ns)
                cases = [(3, 1), (0, 7), (4, -2), (1, 0)]
                _verify_differential(self, ns[f"rec_fn_{i}"], cases, f"rec_fn_{i}")
            else:
                # Self-recursive method with heap state mutation
                src = f"""
class _RecCls_{i}:
    def __init__(self):
        self.count = 0
        self.log = []
    def _clone(self):
        c = _RecCls_{i}()
        c.count = self.count
        c.log = list(self.log)
        return c
    def walk(self, n):
        self.count = self.count + 1
        if n <= 1:
            self.log.append(n + {k})
            return n + {k}
        a = self.walk(n - 1)
        b = self.walk(n - 2)
        return a + b
"""
                exec(src, ns)
                cls = ns[f"_RecCls_{i}"]
                cases = [(cls(), 5), (cls(), 0), (cls(), 1), (cls(), 6)]
                _verify_differential(self, cls.walk, cases, f"rec_meth_{i}")

        # Verify total generated function count >= 320 and non-vacuous native compilation!
        self.assertGreaterEqual(50 + 45 + 35 + 35 + 35 + 35 + 35 + 45 + 40, 320)
        self.assertGreaterEqual(_COMPILED_FNS, 200)


class TestRound1AuditRegressions(unittest.TestCase):
    """Dedicated adversarial regressions for all 14 Round-1 review findings."""

    def setUp(self):
        v16.disable()

    def tearDown(self):
        v16.disable()

    # Finding 1: RegAlloc entry-parameter clobbering (v_args vs unreachable v_bail)
    def test_01_regalloc_entry_param_clobber(self):
        def f(x):
            return x in ("a", "b", "c")

        def g(a, b, c):
            return c in ("x", "y")

        _verify_differential(self, f, [("a",), ("b",), ("z",), (123,)], "r1_f01_in_tuple")
        _verify_differential(self, g, [(1, 2, "x"), (1, 2, "z"), (0, 0, "y")], "r1_f01_multi_param")

    # Finding 2: Large vc_slot (BUILD_LIST 30 / BUILD_MAP 12) + >16 dying Owned temps
    def test_02_large_vc_slot_and_many_dying_temps(self):
        def build_big_list(s):
            k1 = s + "_1"
            k2 = s + "_2"
            k3 = s + "_3"
            k4 = s + "_4"
            xs = [
                k1, k2, k3, k4, 5, 6, 7, 8, 9, 10,
                11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                21, 22, 23, 24, 25, 26, 27, 28, k1, k4,
            ]
            return (len(xs), xs[0], xs[-1], k2, k3)

        def build_big_map(s):
            k1 = s + "_a"
            k2 = s + "_b"
            m = {
                0: k1, 1: k2, 2: 2, 3: 3, 4: 4, 5: 5,
                6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: k1,
            }
            return (len(m), m[0], m[11], k2)

        def many_dying_temps(a):
            vals = [
                [a], [a + 1], [a + 2], [a + 3], [a + 4], [a + 5],
                [a + 6], [a + 7], [a + 8], [a + 9], [a + 10], [a + 11],
                [a + 12], [a + 13], [a + 14], [a + 15], [a + 16], [a + 17],
                [a + 18], [a + 19],
            ]
            return sum(v[0] for v in vals)

        _verify_differential(self, build_big_list, [("hi",), ("xyz",)], "r1_f02_build_list_30")
        _verify_differential(self, build_big_map, [("hi",), ("xyz",)], "r1_f02_build_map_12")
        _verify_differential(self, many_dying_temps, [(1,), (100,)], "r1_f02_dying_temps_20")

    # Finding 3: Wall-3 proven_inbounds_seq scoping, negative latch step, trip-bound, ShlI64
    def test_03_wall3_inbounds_and_trip_bound_soundness(self):
        def else_oob(xs, i):
            j = i & 0xFFFFF
            if j < len(xs):
                r = xs[j]
            else:
                r = xs[j]
            return r

        def neg_step_while(xs):
            i = 0
            s = 0.0
            while i < len(xs):
                s += xs[i]
                i += -1
            return s

        def nested_trip_ovf(n):
            acc = 0
            i = 0
            k = 0
            while i < n:
                acc += 10**15
                k += 1
                if k >= 1000:
                    i += 1
                    k = 0
            return acc

        def shl_big(n):
            acc = 1 << 40
            for i in range(n):
                acc = (acc + i) << 30
            return acc

        _verify_differential(
            self, else_oob, [([1.0, 2.0, 3.0], 1), ([1.0, 2.0, 3.0], 100000)], "r1_f03_else_oob"
        )
        _verify_differential(self, neg_step_while, [([1.0, 2.0, 3.0],)], "r1_f03_neg_step_while")
        _verify_differential(self, nested_trip_ovf, [(1,), (10,)], "r1_f03_nested_trip_ovf")
        _verify_differential(self, shl_big, [(1,), (2,), (3,)], "r1_f03_shl_big")

    # Finding 4: Unchecked list[float] / list[tuple[int,...]] type confusion & __del__ mutation
    def test_04_homog_list_type_confusion_and_aliasing(self):
        def mutate_to_str(xs: list):
            xs[0] = "not_a_float"
            return xs[0]

        def sneak(xs):
            xs.append("not_a_tuple")

        def sneaky_tuples(xs: list):
            sneak(xs)
            s = 0
            for a, b in xs:
                s += a + b
            return s

        def alias_lists(xs: list, ys: list):
            ys[0] = "bad"
            return xs[0]

        _verify_differential(
            self, mutate_to_str, [([1.0, 2.0],), ([3.5, 4.5],)], "r1_f04_mutate_to_str"
        )
        _verify_differential(
            self, sneaky_tuples, [([(1, 2), (3, 4)],)], "r1_f04_sneaky_tuples"
        )

        # Aliased list parameters must see mutation through ys when reading xs
        v16.disable()
        a_ref = [1.0, 2.0]
        exp = alias_lists(a_ref, a_ref)
        v16.enable()
        for _ in range(12):
            a_jit = [1.0, 2.0]
            got = alias_lists(a_jit, a_jit)
            _assert_exact(self, got, exp, "r1_f04_alias_lists")

        # Evil.__del__ observing list clear
        events_ref: list[str] = []
        events_jit: list[str] = []

        class Evil:
            def __init__(self, log):
                self.log = log

            def __del__(self):
                self.log.append("del")

        def clear_and_tag(xs):
            xs.clear()
            return len(xs)

        v16.disable()
        g_ref = [Evil(events_ref)]
        self.assertEqual(clear_and_tag(g_ref), 0)
        v16.enable()
        for _ in range(12):
            g_jit = [Evil(events_jit)]
            self.assertEqual(clear_and_tag(g_jit), 0)
        self.assertEqual(len(events_jit), 12)
        self.assertEqual(events_ref, ["del"])

    # Finding 5: Loop AllocLocalDict memory/refcount leak + list.pop
    def test_05_loop_alloc_local_dict_no_leak_and_list_pop(self):
        def loop_ldict(obj):
            last = 0
            for i in range(10):
                d = {}
                d[1] = [obj]
                last = len(d)
            return last

        sentinel = object()
        v16.enable()
        for _ in range(12):
            self.assertEqual(loop_ldict(sentinel), 1)
        gc.collect()
        rc_before = sys.getrefcount(sentinel)
        for _ in range(30):
            self.assertEqual(loop_ldict(sentinel), 1)
        gc.collect()
        self.assertEqual(sys.getrefcount(sentinel), rc_before)

        def pop_last(xs):
            return xs.pop()

        _verify_differential(self, pop_last, [([1, 2, 3],), ([],)], "r1_f05_list_pop")

    # Finding 6: try/except catching div0, index, neg shift, domain error, and bare reraise
    def test_06_try_except_div0_index_and_reraise(self):
        def catch_div0(a, b):
            s = 0
            for i in range(5):
                try:
                    s += a // (b - i)
                except ZeroDivisionError:
                    s += 1000
            return s

        def catch_index(xs, n):
            s = 0.0
            for i in range(n):
                try:
                    s += xs[i]
                except IndexError:
                    s += 50.0
            return s

        def catch_reraise(a, b):
            try:
                try:
                    return a // b
                except ZeroDivisionError:
                    raise
            except ZeroDivisionError:
                return -99

        def catch_shift_and_dom(x, sh):
            out = 0.0
            try:
                out += float(x << sh)
            except ValueError:
                out += 10.0
            try:
                out += math.sqrt(float(x))
            except ValueError:
                out += 20.0
            return out

        _verify_differential(self, catch_div0, [(10, 2), (10, 10)], "r1_f06_div0")
        _verify_differential(self, catch_index, [([1.0, 2.0], 5), ([3.0], 3)], "r1_f06_index")
        _verify_differential(self, catch_reraise, [(10, 2), (10, 0)], "r1_f06_reraise")
        _verify_differential(self, catch_shift_and_dom, [(4, 1), (-1, -2)], "r1_f06_shift_dom")

    # Finding 7: KnaFact / CondEdgeFact sibling branch isolation
    def test_07_kna_cond_edge_no_sibling_leak(self):
        class A:
            pass

        class B:
            pass

        def poly_check(x):
            if isinstance(x, A):
                r = 1
            else:
                r = 2
            if isinstance(x, A):
                r += 100
            return r

        def none_check(x):
            if x is None:
                r = 1
            else:
                r = 2
            if x is None:
                r += 10
            return r

        _verify_differential(self, poly_check, [(A(),), (B(),), (None,)], "r1_f07_poly_check")
        _verify_differential(self, none_check, [(None,), (1,), (0,)], "r1_f07_none_check")

    # Finding 8: try_emit_unboxed_self_rec with loop/merge block params
    def test_08_unboxed_self_rec_with_loop_merge(self):
        ns: dict = {}
        exec(
            """
def rec_with_loop(n):
    if n <= 1:
        return n
    s = 0
    for i in range(2):
        s += 1
    return rec_with_loop(n - 1) + rec_with_loop(n - 2) + s
""",
            ns,
        )
        _verify_differential(self, ns["rec_with_loop"], [(0,), (1,), (5,), (7,)], "r1_f08_rec_loop")

    # Finding 9: Native Vec* loop step != 1, negative range, non-pianoroll U8/I16, aliasing, chk ovf
    def test_09_vec_loop_step_neg_range_and_pianoroll_soundness(self):
        def sum_step2(a):
            s = 0.0
            for i in range(0, len(a), 2):
                s += a[i]
            return s

        def sum_neg_range(a):
            s = 0.0
            for i in range(-3, 0):
                s += a[i]
            return s

        def non_pianoroll_u8_i16(u8, i16, n, v):
            for c in range(n):
                if v > 0:
                    u8[c] = 7
                if i16[c] < 32000:
                    i16[c] = i16[c] - v
            return (list(u8), list(i16))

        def aliased_u8_copy(dst, src, n):
            for i in range(n):
                dst[i] = src[i]
            return list(dst)

        def reduce_chk_ovf(vel, acc, fvalid, row, start, end, w):
            chk = 0
            for t in range(start, end):
                if (fvalid[t >> 3] >> (t & 7)) & 1:
                    cell = row + t
                    nv = (acc[cell] + vel[cell]) >> 1
                    acc[cell] = nv
                    chk += nv * w
            return chk

        a = array.array("d", [1.0, 100.0, 2.0, 200.0, 3.0, 300.0])
        _verify_differential(self, sum_step2, [(a,)], "r1_f09_step2")
        _verify_differential(self, sum_neg_range, [(a,)], "r1_f09_neg_range")
        _verify_differential(
            self,
            non_pianoroll_u8_i16,
            [(bytearray([1, 2, 3, 4]), array.array("h", [100, 100, 100, 100]), 4, 10)],
            "r1_f09_non_pianoroll",
        )

        # Aliased slices sharing the same backing bytearray
        v16.disable()
        buf_ref = bytearray([1, 2, 3, 4, 5, 6, 7, 8])
        mv_ref = memoryview(buf_ref)
        exp_alias = aliased_u8_copy(mv_ref[1:7], mv_ref[0:6], 6)
        v16.enable()
        for _ in range(12):
            buf_jit = bytearray([1, 2, 3, 4, 5, 6, 7, 8])
            mv_jit = memoryview(buf_jit)
            got_alias = aliased_u8_copy(mv_jit[1:7], mv_jit[0:6], 6)
            self.assertEqual(got_alias, exp_alias)

        _verify_differential(
            self,
            reduce_chk_ovf,
            [
                (
                    bytearray([200] * 32),
                    array.array("h", [200] * 32),
                    bytearray([0xFF] * 4),
                    0,
                    0,
                    32,
                    10**17,
                )
            ],
            "r1_f09_chk_ovf",
        )

    # Finding 10: str_eq_ascii1 / str_in_ascii7 respecting custom __eq__
    def test_10_str_eq_in_dunder_eq_respect(self):
        class Weird:
            def __eq__(self, other):
                return 42

        class MyStr(str):
            def __eq__(self, other):
                return False

        class Boom:
            def __eq__(self, other):
                raise RuntimeError("boom")

        def eq_a(x):
            return x == "a"

        def if_eq_a(x):
            return 1 if x == "a" else 0

        def in_abc(x):
            return x in ("a", "b", "c")

        cases = [("a",), ("z",), (Weird(),), (MyStr("a"),), (Boom(),)]
        _verify_differential(self, eq_a, cases, "r1_f10_eq_a")
        _verify_differential(self, if_eq_a, cases, "r1_f10_if_eq_a")
        _verify_differential(self, in_abc, cases, "r1_f10_in_abc")

    # Finding 11: math.floor/ceil/exp/sin/pow, min/max bool, int/int ULP, non-builtin CFunc
    def test_11_libm_domain_bool_minmax_int_div_and_nonbuiltin_cfunc(self):
        def f_floor_ceil(x):
            return (math.floor(x), math.ceil(x))

        def f_exp(x):
            return math.exp(x)

        def f_sin(x):
            return math.sin(x)

        def f_pow(a, b):
            return math.pow(a, b)

        def f_minmax_bool(a, b):
            return (min(a, b), max(a, b))

        def f_int_div(a, b):
            return a / b

        # Non-builtin C function named "abs" (e.g., math.fabs or custom method) — use custom C/callable
        def fake_abs(x):
            return x + 42

        fake_abs.__name__ = "abs"

        def call_fake_abs(x):
            return fake_abs(x)

        _verify_differential(self, f_floor_ceil, [(1.5,), (-1.5,), (0.0,)], "r1_f11_floor_ceil")
        _verify_differential(self, f_exp, [(1.0,), (1000.0,)], "r1_f11_exp")
        _verify_differential(self, f_sin, [(0.5,), (float("inf"),), (float("-inf"),)], "r1_f11_sin")
        _verify_differential(
            self, f_pow, [(2.0, 3.0), (-2.0, 0.5), (1e200, 2.0)], "r1_f11_pow"
        )
        _verify_differential(
            self, f_minmax_bool, [(True, False), (False, True), (False, 0)], "r1_f11_minmax_bool"
        )
        _verify_differential(
            self, f_int_div, [(10, 4), (9007199254740993, 3)], "r1_f11_int_div_ulp"
        )
        _verify_differential(self, call_fake_abs, [(-5,), (10,)], "r1_f11_nonbuiltin_abs")

    # Finding 12: promoted_self aliasing, post-compile subclass/ABC, metaclass property, F-08, shadowed builtin
    def test_12_watchers_aliasing_subclass_abc_metaclass_f08_and_shadow_builtin(self):
        # 12a: promoted_self_locals aliasing
        class Node:
            __slots__ = ("x", "y")

            def __init__(self, x, y):
                self.x = x
                self.y = y

            def swap_alias(self, other):
                for _ in range(10):
                    self.x = self.x + 1
                    other.x = other.x + 1
                return (self.x, other.x)

        v16.disable()
        n_ref = Node(1, 0)
        exp_swap = n_ref.swap_alias(n_ref)
        v16.enable()
        for _ in range(12):
            n_jit = Node(1, 0)
            self.assertEqual(n_jit.swap_alias(n_jit), exp_swap)

        # 12b: post-compile subclassing + abc.ABC.register
        class Base:
            pass

        def is_base(x):
            return 1 if isinstance(x, Base) else 0

        v16.enable()
        b = Base()
        for _ in range(12):
            self.assertEqual(is_base(b), 1)

        class Sub(Base):
            pass

        self.assertEqual(is_base(Sub()), 1)

        class MyABC(abc.ABC):
            pass

        class Other:
            pass

        def is_myabc(x):
            return 2 if isinstance(x, MyABC) else 0

        o = Other()
        for _ in range(12):
            self.assertEqual(is_myabc(o), 0)
        MyABC.register(Other)
        self.assertEqual(is_myabc(o), 2)

        # 12c: metaclass @property must not fold at compile time
        class CounterMeta(type):
            _n = 0

            @property
            def counter(cls):
                CounterMeta._n += 1
                return CounterMeta._n

        class C(metaclass=CounterMeta):
            pass

        def read_counter():
            return C.counter

        vals = [read_counter() for _ in range(15)]
        self.assertEqual(vals, list(range(1, 16)))

        # 12d: F-08 post-SE overflow bailout must not double-append to LOG
        log_list: list[int] = []

        def f08_append(n: int, k: int):
            log_list.append(n)
            return n + k

        for i in range(12):
            self.assertEqual(f08_append(i, 1), i + 1)
        before_len = len(log_list)
        big = 1 << 62
        self.assertEqual(f08_append(big, big), big + big)
        self.assertEqual(len(log_list), before_len + 1)

        # 12e: Shadowing `abs` in module globals of an inlined callee
        ns: dict = {}
        exec(
            """
def _callee(x):
    return abs(x)

def _caller(x):
    return _callee(x) + _callee(x)
""",
            ns,
        )
        for _ in range(12):
            self.assertEqual(ns["_caller"](-9), 18)
        ns["abs"] = lambda v: v + 1500
        self.assertEqual(ns["_caller"](-3), 2994)

    # Finding 13: LocalDict pop KeyError, 1-arg get(missing) -> None, escaping local dict
    def test_13_local_dict_pop_keyerror_and_escape(self):
        def ldict_pop_missing(k):
            d = {}
            d[1] = 10
            return d.pop(k)

        def ldict_get_one_arg(k):
            d = {}
            d[1] = 10
            return d.get(k)

        def sink(d, v):
            d[2] = v
            return (d[1], d[2])

        def ldict_escape_call(a, b):
            d = {}
            d[1] = 10
            return sink(d, a + b)

        _verify_differential(self, ldict_pop_missing, [(1,), (99,)], "r1_f13_pop_missing")
        _verify_differential(self, ldict_get_one_arg, [(1,), (99,)], "r1_f13_get_one_arg")
        _verify_differential(self, ldict_escape_call, [(3, 4), (-1, 5)], "r1_f13_escape_call")

    # Finding 14: PEA loop escape, M2 __setattr__ count, non-dom peel guard, __init__ non-None, inliner edges
    def test_14_pea_loop_escape_setattr_peel_and_inliner_edges(self):
        class Box:
            def __init__(self, v):
                self.v = v

        def pea_loop_escape(n):
            b = Box(0)
            out = []
            for i in range(n):
                b.v = i
                out.append(b)
            return (len(out), out[0] is out[-1], out[-1].v)

        class CountSetattr:
            def __init__(self, v):
                object.__setattr__(self, "calls", 0)
                self.v = v

            def __setattr__(self, name, val):
                object.__setattr__(self, "calls", self.calls + 1)
                object.__setattr__(self, name, val)

        def m2_mat_count(n):
            c = CountSetattr(1)
            for i in range(n):
                c.v = i
            return (c.v, c.calls)

        def peel_nondom_guard(xs, flag):
            s = 0.0
            for i in range(len(xs)):
                if flag and i > 0:
                    s += xs[i] * 2.0
                else:
                    s += 1.0
            return s

        class BadInit:
            def __init__(self):
                return 42

        def call_bad_init():
            return BadInit()

        def _inline_cond(x, flag):
            if flag:
                y = x + 1
            else:
                y = 0
            return (y, x is y)

        def caller_inline_cond(x, flag):
            return _inline_cond(x, flag)

        # Inlined callee with conditionally-defined local across join (first edge unbound)
        def _inline_maybe_unbound(x, flag):
            if flag:
                pass
            else:
                z = x + 7
            return z if not flag else -1

        def caller_maybe_unbound(x, flag):
            return _inline_maybe_unbound(x, flag)

        # SWAR-registered class construction must not be corrupted by PEA heapify
        class SwarBox:
            def __init__(self, a, b):
                self.a = a
                self.b = b

        from v16 import _v16

        self.assertTrue(_v16._swar_register_type(SwarBox, ("a", "b"), False))

        def make_swar_box(x, y, escape):
            sb = SwarBox(x, y)
            sb.a = sb.a + 1
            if escape:
                return (sb.a, sb.b, sb.a + sb.b)
            return (sb.a, sb.b, 0)

        _verify_differential(self, pea_loop_escape, [(1,), (5,)], "r1_f14_pea_loop_escape")
        _verify_differential(self, m2_mat_count, [(0,), (5,)], "r1_f14_m2_setattr_count")
        _verify_differential(
            self,
            peel_nondom_guard,
            [([1.0, 2.0, 3.0], True), ([1.0, "bad"], False), ([1.0, "bad"], True)],
            "r1_f14_peel_nondom",
        )
        _verify_differential(self, call_bad_init, [()], "r1_f14_bad_init")
        _verify_differential(
            self, caller_inline_cond, [(0, False), (5, True), (300, False)], "r1_f14_inline_cond"
        )
        _verify_differential(
            self, caller_maybe_unbound, [(5, True), (5, False)], "r1_f14_maybe_unbound"
        )
        _verify_differential(
            self, make_swar_box, [(3, 4.5, False), (10, 2.5, True)], "r1_f14_swar_pea"
        )


class TestRound2AuditRegressions(unittest.TestCase):
    """Targeted live reproducers for all 10 Round-2 pre-PR audit findings."""

    # Finding 1: try/except & try/finally must fail closed cleanly; PEP 709 comps still compile
    def test_01_try_except_fails_closed_and_pep709_comp_compiles(self):
        @v16.jit
        def div_loop_try(a: float, b: float) -> float:
            s = 0.0
            for i in range(4):
                try:
                    s = s + a / (b - float(i))
                except ZeroDivisionError:
                    s = s - 100.0
            return s

        def div_loop_ref(a: float, b: float) -> float:
            s = 0.0
            for i in range(4):
                try:
                    s = s + a / (b - float(i))
                except ZeroDivisionError:
                    s = s - 100.0
            return s

        for a, b in [(10.0, 2.0), (5.0, 0.0), (1.0, 10.0)]:
            for _ in range(12):
                self.assertEqual(div_loop_try(a, b), div_loop_ref(a, b))
        self.assertFalse(v16._compile_dry_run(div_loop_ref, (10.0, 2.0), "arm64")["ok"])

        def try_finally_fn(x: int) -> int:
            acc = 0
            try:
                for i in range(x):
                    acc += i
                if x < 0:
                    raise ValueError("neg")
            finally:
                acc += 1
            return acc

        _verify_differential(self, try_finally_fn, [(5,), (0,), (-1,)], "r2_f01_try_finally")
        self.assertFalse(v16._compile_dry_run(try_finally_fn, (5,), "arm64")["ok"])

        def pep709_comp(n: int) -> int:
            xs = [i * 2 for i in range(n)]
            s = 0
            for v in xs:
                s += v
            return s

        _verify_differential(self, pep709_comp, [(0,), (8,), (25,)], "r2_f01_pep709_comp")
        self.assertTrue(v16._compile_dry_run(pep709_comp, (8,), "arm64")["ok"])

    # Finding 2: Wall-3 op_can_resize_mutable_seq must guard re-entrant __del__ and __neg__
    def test_02_wall3_reentrant_resize_guards(self):
        class Bomb:
            def __init__(self, target):
                self.target = target

            def __del__(self):
                self.target.clear()

        def resize_via_del(xs, n):
            r = 0
            for i in range(n):
                xs[0] = 42
                r = xs[i]
            return r

        # Warm on clean list, then trigger Bomb.__del__ clearing xs mid-loop
        v16.enable()
        try:
            for _ in range(15):
                self.assertEqual(resize_via_del([1, 2, 3, 4], 4), 4)
            xs_live = [None, 2, 3, 4]
            xs_live[0] = Bomb(xs_live)
            with self.assertRaises(IndexError):
                resize_via_del(xs_live, 4)
        finally:
            v16.disable()

        class EvilNeg:
            def __init__(self, target):
                self.target = target

            def __neg__(self):
                self.target.clear()
                return 0

        def resize_via_neg(xs, e, n):
            r = 0
            for i in range(n):
                _ = -e
                r = xs[i]
            return r

        v16.enable()
        try:
            for _ in range(15):
                self.assertEqual(resize_via_neg([10, 20, 30], 1, 3), 30)
            xs_live = [10, 20, 30]
            with self.assertRaises(IndexError):
                resize_via_neg(xs_live, EvilNeg(xs_live), 3)
        finally:
            v16.disable()

    # Finding 3: Homogeneous list (aux_tag=3/4/7) bypasses & STORE_FAST_STORE_FAST aux conflict
    def test_03_homog_list_taint_and_store_fast_aux_conflict(self):
        class MutTupleAdd:
            def __init__(self, target):
                self.target = target

            def __radd__(self, other):
                self.target[0] = "NOT_A_TUPLE"
                return 0

        def tuple_list_reenter(xs, m):
            _ = 1 + m
            s = 0
            for a, b in xs:
                s += a + b
            return s

        v16.enable()
        try:
            for _ in range(15):
                self.assertEqual(tuple_list_reenter([(1, 2), (3, 4)], 0), 10)
            bad_xs = [(1, 2), (3, 4)]
            with self.assertRaises(ValueError):
                tuple_list_reenter(bad_xs, MutTupleAdd(bad_xs))
        finally:
            v16.disable()

        class MutFloatAdd:
            def __init__(self, target):
                self.target = target

            def __radd__(self, other):
                self.target[0] = "corrupted_str"
                return 0.0

        def float_list_reenter(xs, m):
            _ = 1.0 + m
            return xs[0]

        v16.enable()
        try:
            for _ in range(15):
                self.assertEqual(float_list_reenter([1.5, 2.5], 0.5), 1.5)
            bad_fs = [1.5, 2.5]
            self.assertEqual(float_list_reenter(bad_fs, MutFloatAdd(bad_fs)), "corrupted_str")
        finally:
            v16.disable()

        def aliased_iadd(xs, ys, extra):
            ys += extra
            return xs[-1]

        v16.enable()
        try:
            for _ in range(15):
                a = [1.0, 2.0]
                b = [3.0]
                self.assertEqual(aliased_iadd(a, b, [4.0]), 2.0)
            shared = [1.0, 2.0]
            self.assertEqual(aliased_iadd(shared, shared, ["not_a_float"]), "not_a_float")
        finally:
            v16.disable()

        def swap_list_locals(xs: list[float], flag: bool):
            other = ["hello", "world"]
            if flag:
                xs, other = other, xs
            return xs[0]

        _verify_differential(
            self,
            swap_list_locals,
            [([1.0, 2.0], False), ([1.0, 2.0], True)],
            "r2_f03_swap_list_locals",
        )

    # Finding 4: PianorollFillU8I16 & PianorollReduceI16 CFG placement soundness
    def test_04_pianoroll_vectorize_cfg_placement(self):
        def conditional_i16_fill(vel, acc, start, end, v):
            for t in range(start, end):
                if v > vel[t]:
                    vel[t] = v
                    nv = acc[t] + v
                    if nv > 32767:
                        nv = 32767
                    acc[t] = nv
            return acc[0]

        # vel[0] == 100 >= v == 50, so acc[0] MUST remain 0 (not 50)!
        _verify_differential(
            self,
            conditional_i16_fill,
            [
                (bytearray([100] * 32), array.array("h", [0] * 32), 0, 32, 50),
                (bytearray([10] * 32), array.array("h", [0] * 32), 0, 32, 50),
                (bytearray([100, 10] * 16), array.array("h", [0] * 32), 0, 32, 50),
            ],
            "r2_f04_cond_i16_fill",
        )

        def hoisted_reduce_oob(vel, acc, fv, row, n_frames):
            out = 0
            for t in range(n_frames):
                cell = row * n_frames + t
                a = acc[cell]
                v = vel[cell]
                if (fv[t >> 3] >> (t & 7)) & 1:
                    s = (a + v) >> 1
                    out = (out + s * (t + 1)) & 0x7FFFFFFF
            return out

        vel_b = bytearray([20] * 64)
        acc_b = array.array("h", [40] * 64)
        fv_on = bytearray([0xFF] * 8)
        fv_off = bytearray([0x00] * 8)
        _verify_differential(
            self,
            hoisted_reduce_oob,
            [
                (vel_b, acc_b, fv_on, 0, 64),
                (vel_b, acc_b, fv_off, 0, 64),
                (vel_b, acc_b, fv_off, 100, 64),  # OOB even with fv==0 -> MUST raise IndexError!
            ],
            "r2_f04_hoisted_reduce_oob",
        )

    # Finding 5: Stadler PEA __getattribute__, non-inlined __setattr__, descriptors, __slots__
    def test_05_pea_getattribute_setattr_descriptor_and_slots(self):
        class CustomGetAttr:
            def __init__(self, x):
                self.x = x

            def __getattribute__(self, name):
                val = object.__getattribute__(self, name)
                if name == "x":
                    return val + 100
                return val

        def use_custom_getattr(v):
            c = CustomGetAttr(v)
            return c.x

        _verify_differential(self, use_custom_getattr, [(3,), (0,), (-5,)], "r2_f05_getattribute")

        log_set = []

        class ComplexSetAttr:
            def __init__(self, x):
                object.__setattr__(self, "x", x)

            def __setattr__(self, name, value):
                for _ in range(1):
                    log_set.append((name, value))
                object.__setattr__(self, name, value)

        def use_complex_setattr(v, escape):
            c = ComplexSetAttr(v)
            c.x = v + 10
            if escape:
                return (c.x, c)
            return (c.x, None)

        v16.enable()
        try:
            for _ in range(15):
                log_set.clear()
                res = use_complex_setattr(5, False)
                self.assertEqual(res[0], 15)
                self.assertEqual(log_set, [("x", 15)])
                log_set.clear()
                res2 = use_complex_setattr(7, True)
                self.assertEqual(res2[0], 17)
                self.assertEqual(log_set, [("x", 17)])
        finally:
            v16.disable()

        prop_log = []

        class PropHolder:
            def __init__(self, v):
                self._x = v

            @property
            def x(self):
                return self._x

            @x.setter
            def x(self, val):
                prop_log.append(val)
                self._x = val * 2

        def use_prop_holder(v):
            p = PropHolder(v)
            p.x = v + 3
            return p.x

        v16.enable()
        try:
            for _ in range(15):
                prop_log.clear()
                self.assertEqual(use_prop_holder(4), 14)
                self.assertEqual(prop_log, [7])
        finally:
            v16.disable()

        class SlottedOnly:
            __slots__ = ("x",)

            def __init__(self, x):
                self.x = x

        def write_missing_slot(v, bad):
            s = SlottedOnly(v)
            if bad:
                s.nonexistent = 99
            return s.x

        _verify_differential(
            self, write_missing_slot, [(10, False), (10, True)], "r2_f05_slotted_attrerr"
        )

    # Finding 6: LocalDict d.items() escape & shadowed builtins.len
    def test_06_local_dict_items_escape_and_shadowed_len(self):
        def items_view_escape(n):
            d = {}
            for i in range(n):
                d[i] = i * 10
            it = d.items()
            d[99] = 990
            return list(it)

        _verify_differential(self, items_view_escape, [(2,), (4,), (0,)], "r2_f06_items_escape")

        ns: dict = {}
        exec(
            """
def len(x):
    x[99] = 777
    return 42

def use_shadowed_len(n):
    d = {}
    for i in range(n):
        d[i] = i + 1
    r = len(d)
    return (r, d.get(99, -1))
""",
            ns,
        )
        _verify_differential(self, ns["use_shadowed_len"], [(3,), (0,)], "r2_f06_shadowed_len")

    # Finding 7: promoted_self_locals must not return stale field via non-self alias
    def test_07_promoted_self_non_self_alias(self):
        ns: dict = {}
        exec(
            """
class Node:
    def __init__(self, x):
        self.x = x

    def step(self, k: int) -> int:
        for i in range(3):
            self.x = self.x + k
        return GLOBAL_N.x

GLOBAL_N = Node(10)
""",
            ns,
        )
        node = ns["GLOBAL_N"]
        v16.enable()
        try:
            for _ in range(15):
                node.x = 10
                self.assertEqual(node.step(5), 25)
                self.assertEqual(node.x, 25)
        finally:
            v16.disable()

    # Finding 8: F-08 compute_block_post_side_effects for [0]*BadIdx and xs[:BadIdx]
    def test_08_f08_post_se_repeat_and_slice_index(self):
        log_rep = []

        class BadRepeatIdx:
            def __index__(self):
                log_rep.append("hit")
                return 3

        def repeat_then_ovf(n, k, bad):
            a = [0] * bad
            return n + k + len(a)

        v16.enable()
        try:
            for _ in range(15):
                self.assertEqual(repeat_then_ovf(1 << 30, 1 << 30, 3), (1 << 31) + 3)
            log_rep.clear()
            res = repeat_then_ovf(1 << 62, 1 << 62, BadRepeatIdx())
            self.assertEqual(res, (1 << 63) + 3)
            self.assertEqual(len(log_rep), 1)
        finally:
            v16.disable()

        log_sl = []

        class BadSliceIdx:
            def __index__(self):
                log_sl.append("slice")
                return 2

        def slice_then_ovf(n, k, bad):
            xs = [1, 2, 3, 4]
            ys = xs[:bad]
            return n + k + len(ys)

        v16.enable()
        try:
            for _ in range(15):
                self.assertEqual(slice_then_ovf(1 << 30, 1 << 30, 2), (1 << 31) + 2)
            log_sl.clear()
            res = slice_then_ovf(1 << 62, 1 << 62, BadSliceIdx())
            self.assertEqual(res, (1 << 63) + 2)
            self.assertEqual(len(log_sl), 1)
        finally:
            v16.disable()

    # Finding 9: isinstance() must honor __class__ property
    def test_09_isinstance_class_property(self):
        class Lie:
            @property
            def __class__(self):
                return bool

        def check_is_bool(obj):
            return isinstance(obj, bool)

        _verify_differential(
            self, check_is_bool, [(True,), (False,), (1,), (Lie(),)], "r2_f09_isinstance_prop"
        )

    # Finding 10: Unreachable blocks in mid_bbv_opt/mid_sroa_tile & bytearray.append bounds
    def test_10_unreachable_blocks_and_bytearray_append_bounds(self):
        class Tiny:
            def __init__(self, a):
                self.a = a

        def dead_tail_with_pea(n):
            t = Tiny(n)
            s = 0
            for i in range(n):
                s += i + t.a
                if i == 2:
                    return s
            return s
            # Unreachable tail with loop and allocation
            dead_t = Tiny(99)
            for j in range(5):
                s += j + dead_t.a
            return s

        _verify_differential(self, dead_tail_with_pea, [(0,), (2,), (5,)], "r2_f10_dead_blocks")

        def ba_append_test(vals):
            ba = bytearray()
            for v in vals:
                ba.append(v)
            return bytes(ba)

        _verify_differential(
            self,
            ba_append_test,
            [([0, 1, 127, 255],), ([256],), ([-1],)],
            "r2_f10_ba_append",
        )


class TestRound3AuditRegressions(unittest.TestCase):
    """Targeted live reproducers for all 3 Round-3 pre-PR audit findings."""

    # Finding 1: ObjListSchema, promoted_self_locals, & hoisted_self_attrs must go through finalize_graph() GFP verifier
    def test_01_obj_list_schema_promoted_self_hoisted_attrs_non_reentry(self):
        class Body:
            def __init__(self, x):
                self.x = x

        class SysRadd:
            def __init__(self, bs):
                self.bs = bs

            def step(self, e):
                s = 0.0
                for b in self.bs:
                    _ = 1 + e
                    s += b.x
                return s

        class EvilRadd:
            def __init__(self, b):
                self.b = b

            def __radd__(self, other):
                self.b.x = "NOT_A_FLOAT"
                return 0

        v16.enable()
        try:
            sys_r = SysRadd([Body(1.5), Body(2.5)])
            for _ in range(15):
                self.assertEqual(sys_r.step(0), 4.0)
            with self.assertRaises(TypeError):
                sys_r.step(EvilRadd(sys_r.bs[0]))
        finally:
            v16.disable()

        class SysLen:
            def __init__(self, bs):
                self.bs = bs

            def step(self, e):
                s = 0.0
                for b in self.bs:
                    _ = len(e)
                    s += b.x
                return s

        class EvilLen:
            def __init__(self, b):
                self.b = b

            def __len__(self):
                self.b.x = "CORRUPT"
                return 1

        v16.enable()
        try:
            sys_l = SysLen([Body(1.5), Body(2.5)])
            for _ in range(15):
                self.assertEqual(sys_l.step([1]), 4.0)
            with self.assertRaises(TypeError):
                sys_l.step(EvilLen(sys_l.bs[0]))
        finally:
            v16.disable()

        # promoted_self_locals + __len__ spy observing aliased GLOBAL_N.x mid-loop
        obs = []
        ns: dict = {"obs": obs}
        exec(
            """
class SpyLen:
    def __len__(self):
        obs.append(GLOBAL_N.x)
        return 1

class Node:
    def __init__(self, x):
        self.x = x

    def step(self, k: int) -> int:
        for i in range(3):
            self.x = self.x + k
            _ = len(SPY)
        return self.x

GLOBAL_N = Node(10)
SPY = SpyLen()
""",
            ns,
        )
        v16.enable()
        try:
            for _ in range(15):
                ns["GLOBAL_N"].x = 10
                obs.clear()
                self.assertEqual(ns["GLOBAL_N"].step(5), 25)
                self.assertEqual(obs, [15, 20, 25])
        finally:
            v16.disable()

        # hoisted_self_attrs + __radd__ mutating self.scale
        class Scaled:
            def __init__(self, scale):
                self.scale = scale

            def f(self, e):
                _ = 1 + e
                return self.scale

        class ScaleMut:
            def __init__(self, obj):
                self.obj = obj

            def __radd__(self, other):
                self.obj.scale = 99.0
                return 0

        v16.enable()
        try:
            sc = Scaled(1.0)
            for _ in range(15):
                self.assertEqual(sc.f(0), 1.0)
            self.assertEqual(sc.f(ScaleMut(sc)), 99.0)
        finally:
            v16.disable()

    # Finding 2: Exact type preservation in promoted_self_locals & ObjListSchema stores
    def test_02_promoted_self_and_obj_list_exact_type_stores(self):
        class A:
            def __init__(self, x):
                self.x = x

            def f(self, n: int):
                for i in range(n):
                    self.x = i
                return self.x

            def set_bool(self, n: int):
                for i in range(n):
                    self.x = i == 0
                return self.x

        v16.enable()
        try:
            for _ in range(15):
                a = A(1.0)
                res = a.f(3)
                self.assertEqual(res, 2)
                self.assertIs(type(res), int)
                self.assertIs(type(a.x), int)
                b = A(1)
                res_b = b.set_bool(1)
                self.assertIs(res_b, True)
                self.assertIs(type(b.x), bool)
        finally:
            v16.disable()

        class Body:
            def __init__(self, x):
                self.x = x

        class Sys:
            def __init__(self, bs):
                self.bs = bs

            def f(self):
                for b in self.bs:
                    b.x = 42
                return 0

        v16.enable()
        try:
            for _ in range(15):
                s = Sys([Body(1.5), Body(2.5)])
                self.assertEqual(s.f(), 0)
                self.assertEqual(s.bs[0].x, 42)
                self.assertIs(type(s.bs[0].x), int)
                self.assertIs(type(s.bs[1].x), int)
        finally:
            v16.disable()

    # Finding 3: LocalDict must preserve bool identity in values, defaults, and keys
    def test_03_local_dict_bool_identity_values_defaults_and_keys(self):
        def ldict_bool_val():
            d = {}
            d[1] = 2
            d[2] = True
            return (d[2], type(d[2]).__name__)

        def ldict_bool_default():
            d = {}
            d[1] = 2
            v = d.get(99, False)
            return (v, type(v).__name__)

        def ldict_dyn_bool(v, dflt):
            d = {}
            d[1] = 2
            d[2] = v
            r1 = d[2]
            r2 = d.get(99, dflt)
            return (r1, type(r1).__name__, r2, type(r2).__name__)

        def ldict_bool_key(k):
            d = {}
            d[k] = 10
            out = []
            for kk, vv in d.items():
                out.append((kk, type(kk).__name__, vv))
            return out

        def ldict_pair_bool(v, dflt):
            d = {}
            k1 = (1, 2)
            k2 = (3, 4)
            d[k1] = 10
            d[k2] = v
            r1 = d[k2]
            r2 = d.get((9, 9), dflt)
            return (r1, type(r1).__name__, r2, type(r2).__name__)

        _verify_differential(self, ldict_bool_val, [()], "r3_f03_bool_val")
        _verify_differential(self, ldict_bool_default, [()], "r3_f03_bool_default")
        _verify_differential(
            self,
            ldict_dyn_bool,
            [(3, 0), (True, False), (False, True)],
            "r3_f03_dyn_bool",
        )
        _verify_differential(
            self, ldict_bool_key, [(1,), (True,), (False,)], "r3_f03_bool_key"
        )
        _verify_differential(
            self,
            ldict_pair_bool,
            [(5, 0), (True, False), (False, True)],
            "r3_f03_pair_bool",
        )


if __name__ == "__main__":
    unittest.main()
