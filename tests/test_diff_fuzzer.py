# SPDX-License-Identifier: MIT
"""Engine 1: Zero-dependency differential Python 3.15 AST fuzzer with delta-shrinking.

Compares `v16.enable(warmup=1)` bit-for-bit against Stock CPython (`v16.disabled()`)
on randomized terminating Python AST functions with boundary inputs and global shadowing.
Uses pure per-case `splitmix64` seed derivation and spawn-only multiprocessing for
deterministic, crash-isolated parallel campaigns.
"""

from __future__ import annotations

import argparse, ast, concurrent.futures, contextlib, copy, dis, functools, gc, hashlib, importlib, json, math, multiprocessing
import os, random, shlex, signal, sys, time, types, unittest, warnings
from typing import Any, Callable

from _fuzz_feedback import Case, Corpus, Edge, mutate, trace_edges
from _fuzz_profiles import generate_container_case, generate_dynamic_case
from v16._oracle import (
    _float_bits,
    capture_obs as _capture_obs,
    diff_obs as _diff_obs,
    fmt_obs as _fmt_obs,
    fmt_val as _fmt_val,
    refcounts as _refcounts,
    values_equal as _values_equal,
)


def _load_v16() -> Any:
    mod_name = os.environ.get("V16_MODULE", "").strip() or "v16"
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, "disabled"):
        @contextlib.contextmanager
        def _disabled() -> Any:
            was = bool(mod.is_enabled())
            if was:
                mod.disable()
            try:
                yield
            finally:
                if was:
                    mod.enable(warmup=1)
        return types.SimpleNamespace(
            enable=mod.enable,
            disable=mod.disable,
            is_enabled=mod.is_enabled,
            inspect=mod.inspect,
            stats=mod.stats,
            disabled=_disabled,
            call=getattr(mod, "call", None),
        )
    return mod


v16 = _load_v16()

DEFAULT_SEED = 0x516F022
DEFAULT_COUNT = int(os.environ.get("V16_FUZZ_COUNT", "100"))
DEFAULT_WORKERS = int(os.environ.get("V16_FUZZ_WORKERS", "0"))
DEFAULT_MAX_FAILURES = 5
DEFAULT_PROFILES = os.environ.get("V16_FUZZ_PROFILES", "scalar")
MAX_CRASH_RESTARTS = 20
MIN_COMPILED_PCT = 60.0
_VALID_PROFILES = ("scalar", "dynamic", "container", "stateful")
_BASE_OPCODES = frozenset(k for k in dis.opmap if not k.startswith(("INSTRUMENTED_", "RESERVED", "CACHE")))

_MASK64 = (1 << 64) - 1
_KEEP_NAMES = frozenset({"math", "abs", "int", "float", "range"})
_KEEP_INTS = frozenset({-1, 0, 1, 2})
_KEEP_FLOATS = frozenset({-1.0, 0.0, 1.0})

INT_BOUNDARY = (0, -1, 1, 2, -2, 7, 31, 63, (1 << 53) + 1, -((1 << 53) + 1), (1 << 62) - 1, -(1 << 63), 1 << 63)
FLOAT_BOUNDARY = (
    -0.0, 0.0, 1.0, -1.0, 0.5, -2.5, float(1 << 53), float("nan"), float("inf"), -float("inf"),
    0.1, 1.0 / 3.0, 0.0667, math.nextafter(1.0, 2.0), 2.0**-450, 2.0**500, 2.0**-1074, 1e200, 1e-200,
)
BOOL_BOUNDARY = (True, False)
MATH_UNARY = ("sqrt", "sqrt", "sqrt", "sin", "sin", "sin", "cos", "cos", "cos", "fabs", "fabs", "fabs", "floor", "ceil")
MATH_INT_UNARY = ("floor", "ceil", "fabs", "sqrt", "sin", "cos")
EXTRA_MATH_UNARY = ("tan", "cbrt", "log", "log2", "expm1", "log1p")
EXTRA_MATH_BINARY = ("atan2", "copysign")
ALL_MATH_F64_UNARY = (
    "sqrt", "cbrt", "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
    "fabs", "floor", "ceil", "trunc", "degrees", "radians",
)
ALL_MATH_F64_BINARY = ("hypot", "atan2", "copysign", "pow")
INT_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)
FLOAT_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
CMP_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)

_WORKER_SEED = DEFAULT_SEED
_WORKER_PROFILES: tuple[str, ...] = ("scalar",)
_LAST_RESULT: dict[str, Any] | None = None


def _parse_profiles(raw: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(raw, tuple):
        items = raw
    else:
        s = raw.strip().lower()
        items = _VALID_PROFILES if s == "all" else tuple(x.strip() for x in s.split(",") if x.strip())
    if not items or any(p not in _VALID_PROFILES for p in items):
        raise ValueError(f"Invalid profiles {raw!r}; expected subset of {_VALID_PROFILES} or 'all'")
    return items


def _collect_opcodes(code: types.CodeType, counts: dict[str, int]) -> None:
    stack = [code]
    while stack:
        co = stack.pop()
        for ins in dis.get_instructions(co):
            counts[ins.opname] = counts.get(ins.opname, 0) + 1
        for c in co.co_consts:
            if isinstance(c, types.CodeType):
                stack.append(c)


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def _case_seed(base_seed: int, case_idx: int) -> int:
    return _splitmix64(_splitmix64(base_seed & _MASK64) ^ _splitmix64((case_idx + 1) & _MASK64))


def _make_shadow(name: str) -> Any:
    if name == "range":
        return lambda *a: [i + 1 for i in range(min(len(range(*a)), 4))]
    if name == "abs":
        return lambda x: (x * 2) if isinstance(x, (int, float)) else 0
    shadow_map: dict[str, Any] = {name: (lambda x, _i=i: 0.25 + _i * 0.125) for i, name in enumerate(ALL_MATH_F64_UNARY)}
    shadow_map.update({name: (lambda x, y, _i=i: 4.0 + _i * 0.25) for i, name in enumerate(ALL_MATH_F64_BINARY)})
    shadow_map.update({"floor": lambda x: 1, "ceil": lambda x: 2, "trunc": lambda x: 3})
    return types.SimpleNamespace(**shadow_map)


def _inspect_hot(fn: Any, ns: dict[str, Any]) -> dict[str, Any]:
    target = ns.get("_hot", fn)
    target = getattr(target, "__wrapped__", target)
    return v16.inspect(target if isinstance(target, types.FunctionType) else fn)


def _run_seq(fn: Any, ns: dict[str, Any], calls: list[tuple[str, tuple[Any, ...]]], shadow: str | None) -> tuple[list[tuple[str, Any]], list[tuple[str, int, int]], dict[str, Any] | None]:
    outcomes, leaks, info, shadowed, mutated = [], [], None, False, False
    for call_idx, (phase, args) in enumerate(calls):
        if phase == "shadow" and not shadowed and shadow:
            ns[shadow], shadowed = _make_shadow(shadow), True
        if phase == "mutate" and not mutated and callable(ns.get("_mutate")):
            ns["_mutate"]()
            mutated = True
        arg_rc0, fn_rc0 = _refcounts(args), sys.getrefcount(fn)
        for i in range(4 if phase == "primary" else 2):
            obs = _capture_obs(fn, args)
            outcomes.append((phase, obs))
            del obs
            if i == 0 and phase == "primary":
                fn_rc0 = sys.getrefcount(fn)
        if phase == "primary" and info is None and v16.is_enabled():
            info = _inspect_hot(fn, ns)
        arg_rc1 = _refcounts(args)
        for idx in range(len(args)):
            if arg_rc0[idx] != arg_rc1[idx]:
                leaks.append((f"{phase}#{call_idx}.arg[{idx}]", arg_rc0[idx], arg_rc1[idx]))
        if (fn_rc1 := sys.getrefcount(fn)) != fn_rc0:
            leaks.append((f"{phase}#{call_idx}.fn", fn_rc0, fn_rc1))
    return outcomes, leaks, info


def _compare_runs(exp_out: list[tuple[str, Any]], got_out: list[tuple[str, Any]], got_leaks: list[tuple[str, int, int]], exp_leaks: list[tuple[str, int, int]]) -> tuple[str, str] | None:
    for idx, ((ep, e_obs), (gp, g_obs)) in enumerate(zip(exp_out, got_out)):
        if ep != gp:
            return ("phase", f"observation#{idx} expected={ep} got={gp}")
        if (diff := _diff_obs(f"obs#{idx}[{ep}]", e_obs, g_obs)) is not None:
            return diff
    if len(exp_out) != len(got_out):
        return ("len", f"outcome count mismatch: expected={len(exp_out)} got={len(got_out)}")
    exp_deltas = {name: r1 - r0 for name, r0, r1 in exp_leaks}
    bad_leaks = [
        (name, r0, r1)
        for name, r0, r1 in got_leaks
        if (r1 - r0) < 0 or (r1 - r0) > exp_deltas.get(name, 0)
    ]
    if bad_leaks:
        return ("rc", f"refcount drift under v16: {bad_leaks[0]}")
    return None


def _compile_fn(fn_node: ast.FunctionDef, under_jit: bool, setup_stmts: list[ast.stmt] | None = None) -> tuple[Any, dict[str, Any], types.CodeType]:
    body = (copy.deepcopy(setup_stmts) if setup_stmts else []) + [copy.deepcopy(fn_node)]
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        code = compile(mod, "<diff_fuzz>", "exec")
    ns: dict[str, Any] = {"__name__": "<diff_fuzz>", "math": math, "functools": functools, "contextlib": contextlib}
    if under_jit:
        exec(code, ns)
    else:
        with v16.disabled():
            exec(code, ns)
    return ns[fn_node.name], ns, code


def _eval_case(fn_node: ast.FunctionDef, calls: list[tuple[str, tuple[Any, ...]]], shadow: str | None, setup_stmts: list[ast.stmt] | None = None, opcode_counts: dict[str, int] | None = None, *, final_info: bool = False) -> tuple[tuple[str, str] | None, dict[str, Any] | None]:
    with v16.disabled():
        ref_fn, ref_ns, code = _compile_fn(fn_node, under_jit=False, setup_stmts=setup_stmts)
        if opcode_counts is not None:
            _collect_opcodes(code, opcode_counts)
        exp_out, exp_leaks, _ = _run_seq(ref_fn, ref_ns, calls, shadow)
    jit_fn, jit_ns, _ = _compile_fn(fn_node, under_jit=True, setup_stmts=setup_stmts)
    got_out, got_leaks, info = _run_seq(jit_fn, jit_ns, calls, shadow)
    if final_info:
        # Include late guards and fallbacks without changing the primary gate.
        info = _inspect_hot(jit_fn, jit_ns)
    return _compare_runs(exp_out, got_out, got_leaks, exp_leaks), info


class _AstGen:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self._math_rng = random.Random(seed ^ 0x9E3779B97F4A7C15)
        self._shape_rng = random.Random(seed ^ 0xA5A55A5A3C3CC3C3)
        self.seq = 0

    def _id(self, p: str) -> str:
        self.seq += 1
        return f"{p}_{''.join(self.rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(3))}{self.seq}"

    def _name(self, nid: str, load: bool = True) -> ast.Name:
        return ast.Name(id=nid, ctx=ast.Load() if load else ast.Store())

    def _call(self, fn: str | ast.expr, args: list[ast.expr]) -> ast.Call:
        return ast.Call(func=self._name(fn) if isinstance(fn, str) else fn, args=args, keywords=[])

    def _const(self, profile: str, small: bool = False) -> ast.expr:
        if profile == "float":
            if self.rng.random() < 0.45:
                return ast.Constant(value=round(self.rng.uniform(-4.0, 4.0), 7) if small else self.rng.uniform(-10.0, 10.0))
            pool = (0.5, 1.0, -1.0, 2.5, -3.25, 0.1, 0.0667) if small else FLOAT_BOUNDARY[:7] + (3.5, -0.25, 0.1, 1.0 / 3.0)
            return ast.Constant(value=self.rng.choice(pool))
        return ast.Constant(value=self.rng.choice((-7, -3, -2, -1, 1, 2, 3, 5, 7)) if small else (self.rng.randint(-7, 7) if self.rng.random() < 0.85 else self.rng.choice(INT_BOUNDARY[:9])))

    def _expr(self, pool: list[str], profile: str, depth: int, in_loop: bool) -> ast.expr:
        if depth <= 0 or self.rng.random() < 0.38:
            return self._name(self.rng.choice(pool)) if self.rng.random() < 0.72 else self._const(profile, in_loop)
        roll = self.rng.random()
        if roll < 0.14:
            op: ast.unaryop = ast.Invert() if (profile == "int" and self.rng.random() < 0.45) else (self.rng.choice((ast.Invert(), ast.Not())) if (profile == "mixed" and self.rng.random() < 0.35) else ast.USub())
            return ast.UnaryOp(op=op, operand=self._expr(pool, profile, depth - 1, in_loop))
        if roll < 0.30:
            arg = self._expr(pool, profile, depth - 1, in_loop)
            if profile == "int":
                call_name = self.rng.choice(("abs", "int"))
                if self._math_rng.random() < 0.25:
                    mfn = self._math_rng.choice(MATH_INT_UNARY)
                    m_arg = self._call("abs", [arg]) if (mfn == "sqrt" and self._math_rng.random() < 0.5) else arg
                    if self._math_rng.random() < 0.35:
                        m_arg = ast.Constant(value=self._math_rng.choice(((1 << 53) + 1, -((1 << 53) + 1), (1 << 62) - 1, -(1 << 63), True, False)))
                    return self._call(ast.Attribute(value=self._name("math"), attr=mfn, ctx=ast.Load()), [m_arg])
                return self._call(call_name, [arg])
            if self.rng.random() < 0.65:
                if self.rng.random() < 0.30:
                    bfn = self.rng.choice(ALL_MATH_F64_BINARY)
                    rhs = self._expr(pool, profile, depth - 1, in_loop)
                    if bfn == "pow" and profile == "float":
                        arg = ast.BinOp(left=self._call("abs", [arg]), op=ast.Add(), right=ast.Constant(value=0.1))
                    return self._call(ast.Attribute(value=self._name("math"), attr=bfn, ctx=ast.Load()), [arg, rhs])
                mfn = self.rng.choice(ALL_MATH_F64_UNARY if self.rng.random() < 0.55 else MATH_UNARY)
                if profile == "float":
                    if mfn in ("sqrt", "log", "log2", "log10"):
                        arg = ast.BinOp(left=self._call("abs", [arg]), op=ast.Add(), right=ast.Constant(value=0.125))
                    elif mfn == "acosh":
                        arg = ast.BinOp(left=self._call("abs", [arg]), op=ast.Add(), right=ast.Constant(value=1.125))
                    elif mfn in ("asin", "acos", "atanh"):
                        arg = ast.BinOp(left=arg, op=ast.Div(), right=ast.BinOp(left=self._call("abs", [arg]), op=ast.Add(), right=ast.Constant(value=1.5)))
                    elif mfn == "log1p":
                        arg = self._call("abs", [arg])
                return self._call(ast.Attribute(value=self._name("math"), attr=mfn, ctx=ast.Load()), [arg])
            return self._call(self.rng.choice(("abs", "float")) if profile == "float" else self.rng.choice(("abs", "int", "float")), [arg])
        if roll < 0.40:
            cmp_n = self._cmp(pool, profile, depth - 1, in_loop)
            return cmp_n if profile == "mixed" else ast.IfExp(test=cmp_n, body=self._const(profile, True), orelse=self._const(profile, True))
        ops = FLOAT_BINOPS if profile == "float" else (INT_BINOPS if profile == "int" else INT_BINOPS + FLOAT_BINOPS)
        op_cls = self.rng.choice(ops)
        lhs, rhs = self._expr(pool, profile, depth - 1, in_loop), self._expr(pool, profile, depth - 1, in_loop)
        if op_cls in (ast.LShift, ast.RShift):
            rhs = ast.BinOp(left=rhs, op=ast.BitAnd(), right=ast.Constant(value=self.rng.choice((7, 15, 31, 63))))
        elif op_cls is ast.Mult and in_loop and profile != "float":
            lhs = ast.BinOp(left=lhs, op=ast.BitAnd(), right=ast.Constant(value=0xFFFFFFFFFFFF))
            rhs = self._const("int", True) if self.rng.random() < 0.65 else ast.BinOp(left=rhs, op=ast.BitAnd(), right=ast.Constant(value=15))
        return ast.BinOp(left=lhs, op=op_cls(), right=rhs)

    def _cmp(self, pool: list[str], profile: str, depth: int, in_loop: bool, max_ops: int = 3) -> ast.Compare:
        n = 1 if max_ops == 1 else self.rng.choice((1, 1, 2, min(3, max_ops)))
        return ast.Compare(left=self._expr(pool, profile, depth, in_loop), ops=[self.rng.choice(CMP_OPS)() for _ in range(n)], comparators=[self._expr(pool, profile, depth, in_loop) for _ in range(n)])

    def _stmts(self, lvars: list[str], rvars: list[str], profile: str, depth: int, in_loop: bool, count: int) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for _ in range(count):
            roll = self.rng.random()
            if in_loop and depth == 0 and roll < 0.14:
                out.append(ast.Continue() if self.rng.random() < 0.55 else ast.Break())
                break
            if roll < 0.44 or (depth == 0 and roll >= 0.62):
                out.append(ast.Assign(targets=[self._name(self.rng.choice(lvars), False)], value=self._expr(rvars, profile, 1 if depth == 0 else 2, in_loop)))
            elif roll < 0.62 and len(lvars) >= 2:
                a, b = self.rng.sample(lvars, 2)
                rhs = [self._name(b), self._name(a)] if self.rng.random() < 0.5 else [self._expr(rvars, profile, 1, in_loop), self._expr(rvars, profile, 1, in_loop)]
                out.append(ast.Assign(targets=[ast.Tuple(elts=[self._name(a, False), self._name(b, False)], ctx=ast.Store())], value=ast.Tuple(elts=rhs, ctx=ast.Load())))
            elif roll < 0.80:
                body = self._stmts(lvars, rvars, profile, depth - 1, in_loop, self.rng.randint(1, 2))
                orelse = [ast.If(test=self._cmp(rvars, profile, 1, in_loop), body=self._stmts(lvars, rvars, profile, depth - 1, in_loop, 1), orelse=self._stmts(lvars, rvars, profile, depth - 1, in_loop, 1))] if self.rng.random() < 0.4 else (self._stmts(lvars, rvars, profile, depth - 1, in_loop, 1) if self.rng.random() < 0.65 else [])
                out.append(ast.If(test=self._cmp(rvars, profile, 1, in_loop), body=body, orelse=orelse))
            elif not in_loop and roll < 0.92:
                idx, lo = self._id("i"), self.rng.choice((-3, -1, 0, 1, 2))
                rargs = [ast.Constant(value=self.rng.choice((-2, 0, 2, 4, 5)))] if self.rng.random() < 0.5 else [ast.Constant(value=lo), ast.Constant(value=lo + self.rng.randint(-1, 5))]
                out.append(ast.For(target=self._name(idx, False), iter=self._call("range", rargs), body=self._stmts(lvars, rvars + [idx], profile, depth - 1, True, self.rng.randint(1, 2)), orelse=[]))
            elif not in_loop:
                ctr = self._id("c")
                out.append(ast.Assign(targets=[self._name(ctr, False)], value=ast.Constant(value=0)))
                wcmp = self._cmp(rvars, profile, 1, True, max_ops=1 if self.rng.random() < 0.8 else 2)
                cond = ast.BoolOp(op=ast.And(), values=[wcmp, ast.Compare(left=self._name(ctr), ops=[ast.Lt()], comparators=[ast.Constant(value=self.rng.randint(2, 5))])])
                body = [ast.AugAssign(target=self._name(ctr, False), op=ast.Add(), value=ast.Constant(value=1))] + self._stmts(lvars, rvars, profile, depth - 1, True, self.rng.randint(1, 2))
                out.append(ast.While(test=cond, body=body, orelse=[]))
            else:
                out.append(ast.Assign(targets=[self._name(self.rng.choice(lvars), False)], value=self._expr(rvars, profile, 1, in_loop)))
        return out or [ast.Pass()]

    def _make_args(self, n: int, profile: str, nasty: bool) -> tuple[Any, ...]:
        if profile == "int":
            return tuple(self.rng.choice(INT_BOUNDARY + BOOL_BOUNDARY) if nasty else self.rng.choice((-11, -7, -3, -2, -1, 1, 2, 3, 5, 7, 13, 31)) for _ in range(n))
        if profile == "float":
            if nasty:
                return tuple(self.rng.choice(FLOAT_BOUNDARY) for _ in range(n))
            return tuple(
                self.rng.uniform(-4.5, 4.5)
                if self.rng.random() < 0.55
                else self.rng.choice((-3.5, -1.25, -0.5, 0.5, 1.25, 2.5, 4.75, 0.0667, 1.0 / 3.0, float(1 << 53)))
                for _ in range(n)
            )
        return tuple(self.rng.choice(INT_BOUNDARY + FLOAT_BOUNDARY + BOOL_BOUNDARY) if nasty else self.rng.choice((-3, 2, 5, -1.5, 2.5, True, False)) for _ in range(n))

    def _is_none_guard(self, arg: str, profile: str, body_after: list[ast.stmt] | None = None) -> ast.If:
        fallback = ast.Constant(value=0.0 if profile == "float" else -1)
        if self._shape_rng.random() < 0.5:
            return ast.If(
                test=ast.Compare(left=self._name(arg), ops=[ast.Is()], comparators=[ast.Constant(value=None)]),
                body=[ast.Return(value=fallback)],
                orelse=[],
            )
        if body_after is not None:
            return ast.If(
                test=ast.Compare(left=self._name(arg), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]),
                body=body_after,
                orelse=[ast.Return(value=fallback)],
            )
        pass_val = ast.UnaryOp(op=ast.USub(), operand=self._name(arg)) if profile != "mixed" else self._name(arg)
        return ast.If(
            test=ast.Compare(left=self._name(arg), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]),
            body=[ast.Return(value=pass_val)],
            orelse=[ast.Return(value=fallback)],
        )

    def _early_ret_shape(self, arg: str, profile: str) -> ast.If:
        zero = ast.Constant(value=0.0 if profile == "float" else 0)
        # Alternate between my_abs (`return -x`) and relu (`return 0`).
        neg_body = ast.UnaryOp(op=ast.USub(), operand=self._name(arg)) if self._shape_rng.random() < 0.5 else zero
        return ast.If(
            test=ast.Compare(left=self._name(arg), ops=[ast.Lt()], comparators=[ast.Constant(value=0.0 if profile == "float" else 0)]),
            body=[ast.Return(value=neg_body)],
            orelse=[],
        )

    def _multiway_if_stmt(self, var: str, target: str, profile: str, early_ret: bool) -> ast.If:
        thresholds = (-2.5, 0.0, 1.0, 3.5, 7.0) if profile == "float" else (-3, 0, 2, 7, 15)
        arms: list[ast.stmt] = []
        for idx, val in enumerate(thresholds):
            expr = ast.BinOp(left=self._name(var), op=ast.Add(), right=ast.Constant(value=float(idx) if profile == "float" else idx))
            arms.append(ast.Return(value=expr) if early_ret else ast.Assign(targets=[self._name(target, False)], value=expr))
        tail_expr = ast.BinOp(left=self._name(var), op=ast.Sub(), right=ast.Constant(value=1.0 if profile == "float" else 1))
        orelse: list[ast.stmt] = [ast.Return(value=tail_expr) if early_ret else ast.Assign(targets=[self._name(target, False)], value=tail_expr)]
        for thresh, arm in reversed(list(zip(thresholds, arms))):
            op: ast.cmpop = ast.Eq() if thresh == 0 else ast.Lt()
            orelse = [
                ast.If(
                    test=ast.Compare(left=self._name(var), ops=[op], comparators=[ast.Constant(value=thresh)]),
                    body=[arm],
                    orelse=orelse,
                )
            ]
        node = orelse[0]
        assert isinstance(node, ast.If)
        return node

    def generate(self) -> tuple[ast.FunctionDef, list[tuple[str, tuple[Any, ...]]], str | None, str]:
        p = self.rng.random()
        profile = "int" if p < 0.45 else ("float" if p < 0.90 else "mixed")
        fn_name, arg_names, locals_pool = self._id("f"), [self._id("a") for _ in range(self.rng.randint(1, 6))], [self._id("v") for _ in range(self.rng.randint(1, 3))]
        body: list[ast.stmt] = [ast.Assign(targets=[self._name(v, False)], value=self._expr(arg_names, profile, 1, False)) for v in locals_pool]
        all_vars = arg_names + locals_pool
        body.extend(self._stmts(all_vars, all_vars, profile, depth=1 if self.rng.random() < 0.55 else 2, in_loop=False, count=self.rng.randint(1, 3)))
        ret: ast.expr = ast.Tuple(elts=[self._name(x) for x in self.rng.sample(all_vars, 2)], ctx=ast.Load()) if (self.rng.random() < 0.25 and len(all_vars) >= 2) else self._name(self.rng.choice(all_vars))
        body.append(ast.Return(value=ret))
        primary, nasty = self._make_args(len(arg_names), profile, False), self._make_args(len(arg_names), profile, True)
        calls = [("primary", primary), ("nasty", nasty)]
        shape_roll = self._shape_rng.random()
        if shape_roll < 0.10:
            body.insert(0, self._is_none_guard(arg_names[0], profile))
            none_args = (None,) + primary[1:]
            calls.append(("nasty", none_args))
            if profile == "mixed":
                calls.append(("primary", none_args))
        elif shape_roll < 0.20:
            early = self._early_ret_shape(arg_names[0], profile)
            if profile == "mixed":
                calls.append(("nasty", (None,) + primary[1:]))
                guard = self._is_none_guard(arg_names[0], profile, body_after=[early, *body])
                body = [guard] if any(isinstance(op, ast.IsNot) for op in guard.test.ops) else [guard, early, *body]
            else:
                body.insert(0, early)
        elif shape_roll < 0.30:
            early_ret = self._shape_rng.random() < 0.5
            chain = self._multiway_if_stmt(arg_names[0], locals_pool[0], profile, early_ret=early_ret)
            # Keep `is None` / `is not None` guard ahead of comparisons while keeping the chain reachable.
            if profile == "mixed":
                calls.append(("nasty", (None,) + primary[1:]))
                guard = self._is_none_guard(arg_names[0], profile, body_after=[chain, *body])
                body = [guard] if any(isinstance(op, ast.IsNot) for op in guard.test.ops) else [guard, chain, *body]
            else:
                body.insert(len(locals_pool), chain)
        fn = ast.FunctionDef(name=fn_name, args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=a) for a in arg_names], kwonlyargs=[], kw_defaults=[], defaults=[]), body=body, decorator_list=[], returns=None, type_comment=None)
        used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} & {"range", "math", "abs"}
        shadow = self.rng.choice(sorted(used)) if (used and self.rng.random() < 0.22) else None
        if shadow:
            calls.append(("shadow", primary))
        return fn, calls, shadow, profile


def _check_inspect_invariants(info: dict[str, Any], prev: dict[str, int] | None) -> str | None:
    if not isinstance(info.get("compiled"), bool):
        return f"compiled not bool: {info!r}"
    for key in ("native_ok_returns", "stock_fallbacks", "deopt_exits", "guards_in_loop"):
        val = info.get(key, 0)
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            return f"invalid {key}={val!r}: {info!r}"
        if prev is not None and val < prev.get(key, 0):
            return f"counter {key} regressed {prev[key]}->{val}"
    return None


def _run_stateful_sequence(case_seed: int, opcode_counts: dict[str, int] | None = None) -> tuple[tuple[str, str] | None, dict[str, Any] | None]:
    rng = random.Random(case_seed)
    g0 = rng.choice((-3, 2, 5, 7))
    g1 = rng.choice((1, 4, 11, -5))
    use_loop = rng.random() < 0.55
    mfn = rng.choice(("floor", "ceil", "fabs"))
    loop_src = "    for i in range(3):\n        acc += i\n" if use_loop else ""
    src = (
        f"G_WATCH = {g0}\n"
        f"G_UNREL = 0\n"
        f"def f_state(a, b):\n"
        f"    acc = a + b + G_WATCH\n"
        f"{loop_src}"
        f"    return acc + math.{mfn}(a)\n"
    )
    code = compile(src, "<stateful_fuzz>", "exec")
    if opcode_counts is not None:
        _collect_opcodes(code, opcode_counts)
    arg_pool = (
        (3, 4), (7, -2), (1.5, 2.25), (True, 2),
        ((1 << 53) + 1, 1), (-((1 << 53) + 1), -1), ((1 << 62) - 1, 0), (-(1 << 63), 0),
    )
    ops = [
        (rng.choice(("direct", "direct", "call", "mut_watch", "mut_unrel", "toggle", "reload_math")), rng.choice(arg_pool))
        for _ in range(rng.randint(8, 12))
    ]
    ops.insert(0, ("direct", (3, 4)))
    ops.append(("direct", (5, 6)))
    explicit_call = getattr(v16, "call", None)

    def _exec_seq(under_jit: bool) -> tuple[list[tuple[str, Any]], dict[str, Any] | None, str | None]:
        ns: dict[str, Any] = {"math": math}
        if under_jit:
            exec(code, ns)
        else:
            with v16.disabled():
                exec(code, ns)
        fn = ns["f_state"]
        out: list[tuple[str, Any]] = []
        last_info: dict[str, Any] | None = None
        prev_cnt: dict[str, int] | None = None
        saved_math = sys.modules.get("math")
        try:
            for idx, (op, args) in enumerate(ops):
                if op == "mut_watch":
                    ns["G_WATCH"] = g1 if (idx % 2 == 0) else g0
                elif op == "mut_unrel":
                    ns["G_UNREL"] = idx + 100
                elif op == "toggle" and under_jit:
                    v16.disable()
                    try:
                        out.append(_capture_obs(fn, args))
                    finally:
                        v16.enable(warmup=1)
                    continue
                elif op == "reload_math":
                    sys.modules.pop("math", None)
                    gc.collect()
                    ns["math"] = importlib.import_module("math")
                use_call = under_jit and op == "call" and callable(explicit_call)
                out.append(_capture_obs(explicit_call, (fn, *args)) if use_call else _capture_obs(fn, args))
                if under_jit and v16.is_enabled():
                    last_info = v16.inspect(fn)
                    err = _check_inspect_invariants(last_info, prev_cnt)
                    if err is not None:
                        return out, last_info, err
                    prev_cnt = {k: int(last_info.get(k, 0)) for k in ("native_ok_returns", "stock_fallbacks", "deopt_exits", "guards_in_loop")}
        finally:
            if saved_math is not None:
                sys.modules["math"] = saved_math
            elif "math" not in sys.modules:
                importlib.import_module("math")
        return out, last_info, None

    with v16.disabled():
        exp_out, _, _ = _exec_seq(False)
    got_out, info, inv_err = _exec_seq(True)
    if inv_err is not None:
        return ("inspect", inv_err), info
    for i, (e_obs, g_obs) in enumerate(zip(exp_out, got_out)):
        if (diff := _diff_obs(f"stateful step#{i}", e_obs, g_obs)) is not None:
            return diff, info
    if len(exp_out) != len(got_out):
        return ("len", f"stateful step count mismatch: expected={len(exp_out)} got={len(got_out)}"), info
    return None, info


def _build_case(base_seed: int, case_idx: int, profiles: tuple[str, ...] = ("scalar",)) -> tuple[ast.FunctionDef, list[tuple[str, tuple[Any, ...]]], str | None, str, list[ast.stmt]]:
    cs = _case_seed(base_seed, case_idx)
    mode = profiles[case_idx % len(profiles)]
    if mode == "dynamic":
        return generate_dynamic_case(cs)
    if mode == "container":
        return generate_container_case(cs)
    if mode == "stateful":
        stub = ast.parse("def f_state(a, b): return a + b").body[0]
        assert isinstance(stub, ast.FunctionDef)
        return stub, [("primary", (3, 4))], None, "stateful", []
    fn_node, calls, shadow, profile = _AstGen(cs).generate()
    return fn_node, calls, shadow, profile, []


def _generate_case(base_seed: int, case_idx: int) -> tuple[ast.FunctionDef, list[tuple[str, tuple[Any, ...]]], str | None, str]:
    return _build_case(base_seed, case_idx, ("scalar",))[:4]


class _AstNormalizer(ast.NodeTransformer):
    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def _ren(self, name: str) -> str:
        return name if name in _KEEP_NAMES else self.names.setdefault(name, f"x{len(self.names)}")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "f"
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._ren(node.arg)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._ren(node.id)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        v = node.value
        if isinstance(v, bool):
            return node
        if isinstance(v, int) and v not in _KEEP_INTS:
            return ast.Constant(value="INT")
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                return ast.Constant(value="NAN" if math.isnan(v) else ("INF" if v > 0 else "-INF"))
            if v == 0.0:
                return ast.Constant(value="-0.0" if math.copysign(1.0, v) < 0 else "0.0")
            return node if v in _KEEP_FLOATS else ast.Constant(value="FLOAT")
        return node


def _failure_signature(kind: str, detail: str, shadow: str | None, shrunk: ast.FunctionDef) -> str:
    norm = _AstNormalizer().visit(copy.deepcopy(shrunk))
    phase = detail.split("[", 1)[1].split("]", 1)[0] if ("[" in detail and "]" in detail) else ""
    return hashlib.sha256(f"{kind}|{phase}|{shadow or ''}|{ast.dump(norm, include_attributes=False)}".encode()).hexdigest()[:12]


def _shrink_ast(fn_node: ast.FunctionDef, calls: list[tuple[str, tuple[Any, ...]]], shadow: str | None, eval_fn: Callable[..., Any], orig_kind: str) -> tuple[ast.FunctionDef, list[tuple[str, tuple[Any, ...]]], str | None, str]:
    best, best_calls, best_shadow, best_msg = copy.deepcopy(fn_node), list(calls), shadow, ""

    def _matches(cand: ast.FunctionDef, c_calls: list[tuple[str, tuple[Any, ...]]], c_sh: str | None) -> str | None:
        try:
            res, _ = eval_fn(cand, c_calls, c_sh)
        except Exception:
            return None
        if res is None or res[0] != orig_kind or (orig_kind != "exc" and ("UnboundLocalError" in res[1] or "NameError" in res[1])):
            return None
        return res[1]

    if best_shadow is not None and (m := _matches(best, [c for c in best_calls if c[0] != "shadow"], None)) is not None:
        best_shadow, best_calls, best_msg = None, [c for c in best_calls if c[0] != "shadow"], m

    def _targets_cond(target: ast.AST, cond_names: set[str]) -> bool:
        if isinstance(target, ast.Name):
            return target.id in cond_names
        if isinstance(target, (ast.Tuple, ast.List)):
            return any(_targets_cond(elt, cond_names) for elt in target.elts)
        if isinstance(target, ast.Starred):
            return _targets_cond(target.value, cond_names)
        return False

    def _updates_loop_cond(stmt: ast.stmt, cond_names: set[str]) -> bool:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.AugAssign) and _targets_cond(sub.target, cond_names):
                return True
            if isinstance(sub, ast.Assign) and any(_targets_cond(t, cond_names) for t in sub.targets):
                return True
            if isinstance(sub, ast.AnnAssign) and sub.value is not None and _targets_cond(sub.target, cond_names):
                return True
            if isinstance(sub, ast.NamedExpr) and _targets_cond(sub.target, cond_names):
                return True
        return False

    def _drop_step(node: ast.AST) -> bool:
        nonlocal best_msg
        for attr in ("body", "orelse"):
            stmts = getattr(node, attr, None)
            if not isinstance(stmts, list):
                continue
            cond_names = (
                {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
                if isinstance(node, ast.While) and attr == "body"
                else set()
            )
            for i in range(len(stmts) - 1, -1, -1):
                orig = stmts[i]
                # A reduced while must still advance its condition variable.
                if cond_names and _updates_loop_cond(orig, cond_names):
                    continue
                if (isinstance(orig, ast.Return) and node is best and i == len(stmts) - 1) or (len(stmts) == 1 and attr == "body"):
                    continue
                stmts.pop(i)
                if (m := _matches(best, best_calls, best_shadow)) is not None:
                    best_msg = m
                    return True
                stmts.insert(i, orig)
                if isinstance(orig, ast.If):
                    for br in (orig.body, orig.orelse):
                        if not br:
                            continue
                        saved = list(stmts)
                        stmts[i : i + 1] = br
                        if (m := _matches(best, best_calls, best_shadow)) is not None:
                            best_msg = m
                            return True
                        stmts[:] = saved
            if any(_drop_step(st) for st in list(stmts)):
                return True
        return False

    for _ in range(8):
        if not _drop_step(best):
            break
    return best, best_calls, best_shadow, best_msg or (_matches(best, best_calls, best_shadow) or "")


def _repro_cmd(seed: int, case_idx: int, profiles: tuple[str, ...]) -> str:
    return f"--seed {seed} --case {case_idx} --profiles {','.join(profiles)}"


def _build_failure(seed: int, idx: int, profile: str, kind: str, detail: str, shadow: str | None, calls: list[tuple[str, tuple[Any, ...]]], info: dict[str, Any] | None, shrunk: ast.FunctionDef, profiles: tuple[str, ...] = ("scalar",)) -> dict[str, Any]:
    snap = {k: info.get(k) for k in ("compiled", "native_ok_returns", "deopt_exits", "stock_fallbacks")} if info else None
    return {
        "case_idx": idx, "seed": seed, "profile": profile, "kind": kind,
        "signature": _failure_signature(kind, detail, shadow, shrunk), "detail": detail,
        "shadow": shadow, "calls": [(p, [_fmt_val(x) for x in a]) for p, a in calls],
        "inspect": snap, "shrunk": ast.unparse(ast.fix_missing_locations(shrunk)),
        "occurrences": 1, "samples": [idx], "repro": _repro_cmd(seed, idx, profiles),
    }


def _format_failure(f: dict[str, Any]) -> str:
    extra = f", occurrences={f['occurrences']}, samples={f['samples']}" if f.get("occurrences", 1) > 1 else ""
    if f["kind"] == "crash":
        location = "FEEDBACK PREFIX" if f["case_idx"] is None else f"CASE #{f['case_idx']}"
        return f"{location} (seed={f['seed']}, kind=crash, sig={f['signature']}, chunk=[{f['chunk_start']}, {f['chunk_end']}){extra}, repro='{f['repro']}')\n  detail:  {f['detail']}"
    return f"CASE #{f['case_idx']} (seed={f['seed']}, profile={f['profile']}, kind={f['kind']}, sig={f['signature']}, shadow={f['shadow']}{extra}, repro='{f['repro']}')\n  detail:  {f['detail']}\n  calls:   {f['calls']}\n  inspect: {f['inspect']}\n  shrunk:\n{f['shrunk']}"


def _exitcode_label(exitcode: int | None) -> str:
    if exitcode is None:
        return "unknown"
    if exitcode < 0:
        try:
            return f"signal {signal.Signals(-exitcode).name} ({exitcode})"
        except ValueError:
            return f"signal {-exitcode} ({exitcode})"
    return f"exitcode {exitcode}"


def _probe_range_worker(seed: int, start: int, end: int, profiles: tuple[str, ...] = ("scalar",)) -> None:
    v16.enable(warmup=1)
    for idx in range(start, end):
        if profiles[idx % len(profiles)] == "stateful":
            _run_stateful_sequence(_case_seed(seed, idx))
            continue
        fn_node, calls, shadow, _, setup_stmts = _build_case(seed, idx, profiles)
        _eval_case(fn_node, calls, shadow, setup_stmts=setup_stmts)


def _probe_exits_nonzero(ctx: Any, target: Callable[..., Any], args: tuple[Any, ...]) -> int | None:
    proc = ctx.Process(target=target, args=args)
    proc.start()
    proc.join()
    return None if proc.exitcode == 0 else proc.exitcode


def _isolate_crash(seed: int, candidate_chunks: list[tuple[int, int]], ctx: Any, probe_target: Callable[..., Any] = _probe_range_worker, profiles: tuple[str, ...] = ("scalar",)) -> list[dict[str, Any]]:
    crashes: list[dict[str, Any]] = []
    extra = (profiles,) if probe_target is _probe_range_worker else ()
    for start, end in candidate_chunks:
        if start >= end or (rc := _probe_exits_nonzero(ctx, probe_target, (seed, start, end) + extra)) is None:
            continue
        lo, hi = start, end
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if (left_rc := _probe_exits_nonzero(ctx, probe_target, (seed, lo, mid) + extra)) is not None:
                hi, rc = mid, left_rc
            else:
                lo = mid
        crashes.append({
            "case_idx": lo, "seed": seed, "profile": "unknown", "kind": "crash",
            "signature": f"crash-{rc}", "detail": f"worker crashed with {_exitcode_label(rc)} inside chunk [{start}, {end})",
            "chunk_start": start, "chunk_end": end, "exitcode": rc,
            "occurrences": 1, "samples": [lo], "repro": _repro_cmd(seed, lo, profiles),
        })
    return crashes


def _worker_init(seed: int, profiles: tuple[str, ...]) -> None:
    global _WORKER_SEED, _WORKER_PROFILES
    _WORKER_SEED, _WORKER_PROFILES = seed, profiles
    v16.enable(warmup=1)


def _run_chunk(start: int, end: int, seed: int, max_failures: int, dedup: bool, profiles: tuple[str, ...] = ("scalar",)) -> dict[str, Any]:
    compiled, executed, total_failures = 0, 0, 0
    failures: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    opcodes: dict[str, int] = {}
    for idx in range(start, end):
        mode = profiles[idx % len(profiles)]
        if mode == "stateful":
            mismatch, info = _run_stateful_sequence(_case_seed(seed, idx), opcode_counts=opcodes)
            fn_node, calls, shadow, profile, setup_stmts = _build_case(seed, idx, profiles)
        else:
            fn_node, calls, shadow, profile, setup_stmts = _build_case(seed, idx, profiles)
            mismatch, info = _eval_case(fn_node, calls, shadow, setup_stmts=setup_stmts, opcode_counts=opcodes)
        executed += 1
        if info and info.get("compiled") is True and info.get("native_ok_returns", 0) > 0:
            compiled += 1
        if mismatch is not None:
            total_failures += 1
            if mode == "stateful":
                shrunk, s_calls, s_sh, s_msg = fn_node, calls, None, mismatch[1]
            else:
                ev = (lambda cand, c_calls, c_sh, _s=setup_stmts: _eval_case(cand, c_calls, c_sh, setup_stmts=_s)) if setup_stmts else _eval_case
                shrunk, s_calls, s_sh, s_msg = _shrink_ast(fn_node, calls, shadow, ev, mismatch[0])
            rec = _build_failure(seed, idx, profile, mismatch[0], s_msg or mismatch[1], s_sh, s_calls, info, shrunk, profiles)
            if dedup:
                if (pos := seen.get(rec["signature"])) is not None:
                    failures[pos]["occurrences"] += 1
                    if len(failures[pos]["samples"]) < 5:
                        failures[pos]["samples"].append(idx)
                    continue
                seen[rec["signature"]] = len(failures)
            failures.append(rec)
            if max_failures > 0 and len(failures) >= max_failures:
                break
    return {"start": start, "end": end, "executed": executed, "compiled": compiled, "total_failures": total_failures, "failures": failures, "opcodes": opcodes}


def _probe_edges(case: Case) -> set[Edge]:
    fn, calls, shadow, _, setup = case
    with v16.disabled():
        probe, ns, code = _compile_fn(fn, False, setup)
        with trace_edges(code) as edges:
            _run_seq(probe, ns, copy.deepcopy(calls), shadow)
    return edges


_FEEDBACK_LIMIT = 256


def _feedback_repro(seed: int, steps: int, profiles: tuple[str, ...]) -> str:
    cadence = shlex.quote(os.environ.get("V16_DEOPT_EVERY_N", "0"))
    module = shlex.quote(os.environ.get("V16_MODULE", "v16"))
    fuel = shlex.quote(os.environ.get("V16_MAX_COMPILES", ""))
    return (
        f"V16_MODULE={module} V16_DEOPT_EVERY_N={cadence} V16_MAX_COMPILES={fuel} "
        f"{shlex.quote(sys.executable)} tests/test_diff_fuzzer.py "
        f"--seed {seed} --profiles {','.join(profiles)} --feedback-steps {steps}"
    )


def _feedback(seed: int, steps: int, profiles: tuple[str, ...], deadline: float | None = None) -> dict[str, Any]:
    """Replayable prefix, independent of the baseline's worker count and RNG."""
    if not 1 <= steps <= _FEEDBACK_LIMIT:
        raise ValueError(f"feedback steps must be in 1..{_FEEDBACK_LIMIT}")
    # Stateful is a separate action interpreter, not its _build_case display stub.
    modes = tuple(p for p in profiles if p != "stateful")
    if not modes:
        raise ValueError("feedback requires an AST profile")
    v16.enable(warmup=1)
    corpus = Corpus()
    parents: list[int | None] = []
    records = []
    for step in range(steps):
        if deadline is not None and time.monotonic() >= deadline:
            break
        if step % 4 == 0:
            case = _build_case(seed, step // 4, modes)
            parents.append(None)
        else:
            parent, base = corpus.select()
            parents.append(parent)
            case = mutate(base, _case_seed(seed, step), step % 2 == 1, INT_BOUNDARY, FLOAT_BOUNDARY)
        fn, calls, shadow, profile, setup = case
        mismatch, info = _eval_case(fn, calls, shadow, setup, final_info=True)
        if mismatch:
            record = _build_failure(seed, step, profile, mismatch[0], mismatch[1], shadow, calls, info, fn)
            record["original"] = {k: record[k] for k in ("shrunk", "calls", "shadow", "detail", "signature", "inspect")}
            record["repro"] = _feedback_repro(seed, step + 1, modes)
            records.append(record)
            break
        corpus.observe(step, case, _probe_edges(case), info or {})
    return {
        "seed": seed, "profiles": modes, "deopt_every_n": os.getenv("V16_DEOPT_EVERY_N"),
        "budget": steps, "executed": len(parents), "parents": parents, "retained": len(corpus.parents),
        "edges": len(corpus.edges), "jit_states": dict(corpus.states), "failure_records": records,
        "_counterexample": case if records else None,
    }


def _reduce_feedback(case: Case, kind: str) -> dict[str, Any]:
    fn, calls, shadow, _, setup = case
    evaluate = functools.partial(_eval_case, setup_stmts=setup, final_info=True)
    shrunk, args, sh, detail = _shrink_ast(fn, calls, shadow, evaluate, kind)
    return {
        "shrunk": ast.unparse(ast.fix_missing_locations(shrunk)),
        "calls": [(p, [_fmt_val(x) for x in a]) for p, a in args],
        "shadow": sh, "detail": detail, "signature": _failure_signature(kind, detail, sh, shrunk),
    }


def _isolated_feedback(seed: int, steps: int, profiles: tuple[str, ...], deadline: float | None) -> dict[str, Any]:
    """Keep the first failing input even if reduction hangs or crashes."""
    # A stuck mutant or reducer must not consume the whole CI job and lose
    # the report when the baseline campaign has no explicit time budget.
    if deadline is None:
        deadline = time.monotonic() + 60
    repro = _feedback_repro(seed, steps, profiles)
    result: dict[str, Any] = {
        "seed": seed, "profiles": profiles, "budget": steps, "executed": 0,
        "retained": 0, "edges": 0, "failure_records": [],
    }
    crashed = timed_out = False
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        def run(fn: Callable[..., Any], *args: Any) -> Any:
            future = pool.submit(fn, *args)
            return future.result(timeout=max(0, deadline - time.monotonic()))

        try:
            result = run(_feedback, seed, steps, profiles, deadline)
            if case := result.pop("_counterexample", None):
                failure, = result["failure_records"]
                repro = failure["repro"]
                reduced = run(_reduce_feedback, case, failure["kind"])
                if reduced["detail"]:
                    failure.update(reduced, inspect=None)
        except TimeoutError:
            pool.kill_workers()
            timed_out = True
        except concurrent.futures.process.BrokenProcessPool:
            crashed = True
            result["failure_records"].append({
                "case_idx": result["executed"] - 1 if result["executed"] else None,
                "seed": seed, "profile": "feedback", "kind": "crash", "signature": "crash-feedback",
                "detail": "reducer crashed" if result["executed"] else "worker crashed in feedback prefix",
                "chunk_start": 0, "chunk_end": steps, "exitcode": None, "occurrences": 1,
                "samples": [], "repro": repro,
            })
    result["crashed"] = crashed
    result["timed_out"] = timed_out or time.monotonic() >= deadline
    result["repro"] = repro
    return result


def _run_chunk_entry(args: tuple[int, int, int, bool]) -> dict[str, Any]:
    return _run_chunk(args[0], args[1], _WORKER_SEED, args[2], args[3], _WORKER_PROFILES)


def _resolve_workers(requested: int, count: int) -> int:
    if requested < 0:
        raise ValueError("workers must be >= 0")
    if requested > 0:
        return max(1, min(requested, max(1, count)))
    return 1 if count < 250 else max(1, min(os.cpu_count() or 1, 16))


def _resolve_chunk_size(requested: int, count: int, workers: int) -> int:
    if requested > 0:
        return requested
    if workers <= 1:
        return max(1, count)
    auto = max(50, min(500, count // max(1, workers * 4)))
    return max(1, min(auto, (count + workers - 1) // workers))


def _merge_failures(acc: list[dict[str, Any]], seen: dict[str, int], incoming: list[dict[str, Any]], dedup: bool, max_failures: int) -> bool:
    for rec in incoming:
        if dedup and (pos := seen.get(rec["signature"])) is not None:
            acc[pos]["occurrences"] += rec.get("occurrences", 1)
            for s_idx in rec.get("samples", [rec["case_idx"]]):
                if len(acc[pos]["samples"]) < 5 and s_idx not in acc[pos]["samples"]:
                    acc[pos]["samples"].append(s_idx)
            continue
        if max_failures > 0 and len(acc) >= max_failures:
            return True
        if dedup:
            seen[rec["signature"]] = len(acc)
        acc.append(rec)
    return max_failures > 0 and len(acc) >= max_failures


def _build_summary(seed: int, count: int, executed: int, workers: int, chunk_size: int, compiled: int, elapsed: float, dedup: bool, timed_out: bool, crashed: bool, total_failures: int, records: list[dict[str, Any]], profiles: tuple[str, ...] = ("scalar",), opcodes: dict[str, int] | None = None) -> dict[str, Any]:
    op_map = opcodes or {}
    covered = sorted(op_map)
    missing = sorted(_BASE_OPCODES - set(covered))
    top = sorted(op_map.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    return {
        "seed": seed, "count": count, "executed": executed, "workers": workers, "chunk_size": chunk_size,
        "profiles": list(profiles), "compiled": compiled, "compiled_pct": (100.0 * compiled / executed) if executed else 0.0,
        "elapsed_s": elapsed, "cases_per_s": (executed / elapsed) if elapsed > 0 else 0.0,
        "opcodes_covered": len(covered), "opcodes_total": len(_BASE_OPCODES),
        "opcodes_top": top, "opcodes_missing": missing[:30],
        "dedup": dedup, "timed_out": timed_out, "crashed": crashed, "total_failures": total_failures,
        "failure_records": records, "failures": [_format_failure(f) for f in records],
    }


def _merge_opcodes(acc: dict[str, int], incoming: dict[str, int]) -> None:
    for op, n in incoming.items():
        acc[op] = acc.get(op, 0) + n


def run_single_case(seed: int, case_idx: int, profiles: str | tuple[str, ...] = ("scalar",)) -> dict[str, Any]:
    t0 = time.monotonic()
    prof_t = _parse_profiles(profiles)
    v16.enable(warmup=1)
    mode = prof_t[case_idx % len(prof_t)]
    opcodes: dict[str, int] = {}
    if mode == "stateful":
        mismatch, info = _run_stateful_sequence(_case_seed(seed, case_idx), opcode_counts=opcodes)
        fn_node, calls, shadow, profile, setup_stmts = _build_case(seed, case_idx, prof_t)
    else:
        fn_node, calls, shadow, profile, setup_stmts = _build_case(seed, case_idx, prof_t)
        mismatch, info = _eval_case(fn_node, calls, shadow, setup_stmts=setup_stmts, opcode_counts=opcodes)
    compiled = int(bool(info and info.get("compiled") is True and info.get("native_ok_returns", 0) > 0))
    records: list[dict[str, Any]] = []
    if mismatch is not None:
        if mode == "stateful":
            shrunk, s_calls, s_sh, s_msg = fn_node, calls, None, mismatch[1]
        else:
            ev = (lambda cand, c_calls, c_sh, _s=setup_stmts: _eval_case(cand, c_calls, c_sh, setup_stmts=_s)) if setup_stmts else _eval_case
            shrunk, s_calls, s_sh, s_msg = _shrink_ast(fn_node, calls, shadow, ev, mismatch[0])
        records.append(_build_failure(seed, case_idx, profile, mismatch[0], s_msg or mismatch[1], s_sh, s_calls, info, shrunk, prof_t))
    return _build_summary(seed, 1, 1, 1, 1, compiled, time.monotonic() - t0, False, False, False, len(records), records, prof_t, opcodes)


def run_fuzz_campaign(
    seed: int = DEFAULT_SEED,
    count: int = DEFAULT_COUNT,
    workers: int = DEFAULT_WORKERS,
    chunk_size: int = 0,
    max_failures: int = DEFAULT_MAX_FAILURES,
    time_budget: float | None = None,
    dedup: bool = False,
    profiles: str | tuple[str, ...] = ("scalar",),
) -> dict[str, Any]:
    t0 = time.monotonic()
    prof_t = _parse_profiles(profiles)
    deadline = (t0 + time_budget) if (time_budget is not None and time_budget > 0) else None
    eff_workers = _resolve_workers(workers, count)
    eff_chunk = _resolve_chunk_size(chunk_size, count, eff_workers)
    remaining = [(s, min(s + eff_chunk, count)) for s in range(0, count, eff_chunk)]

    executed, compiled, total_failures, restarts = 0, 0, 0, 0
    records: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    opcodes: dict[str, int] = {}
    timed_out, crashed = False, False

    if eff_workers <= 1:
        v16.enable(warmup=1)
        for start, end in remaining:
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            r = _run_chunk(start, end, seed, max_failures, dedup, prof_t)
            executed += r["executed"]
            compiled += r["compiled"]
            total_failures += r["total_failures"]
            _merge_opcodes(opcodes, r["opcodes"])
            if _merge_failures(records, seen, r["failures"], dedup, max_failures):
                break
    else:
        ctx = multiprocessing.get_context("spawn")
        stop = False
        while not stop and remaining:
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            chunks = remaining
            remaining = []
            next_submit, next_commit = 0, 0
            pending: dict[concurrent.futures.Future[dict[str, Any]], tuple[int, int, int]] = {}
            ready: dict[int, dict[str, Any]] = {}
            pool: concurrent.futures.ProcessPoolExecutor | None = concurrent.futures.ProcessPoolExecutor(
                max_workers=eff_workers, mp_context=ctx, initializer=_worker_init, initargs=(seed, prof_t)
            )
            try:
                while not stop and (next_submit < len(chunks) or pending):
                    while not stop and next_submit < len(chunks) and len(pending) < eff_workers * 2:
                        if deadline is not None and time.monotonic() >= deadline:
                            timed_out, stop = True, True
                            break
                        s, e = chunks[next_submit]
                        pending[pool.submit(_run_chunk_entry, (s, e, max_failures, dedup))] = (next_submit, s, e)
                        next_submit += 1
                    if not pending:
                        break
                    wait_to = max(0.0, deadline - time.monotonic()) if deadline is not None else None
                    done, _ = concurrent.futures.wait(pending, timeout=wait_to, return_when=concurrent.futures.FIRST_COMPLETED)
                    if not done:
                        timed_out, stop = True, True
                        break
                    for fut in done:
                        cidx, _, _ = pending[fut]
                        res_fut = fut.result()
                        pending.pop(fut)
                        ready[cidx] = res_fut
                    while next_commit in ready:
                        r = ready.pop(next_commit)
                        executed += r["executed"]
                        compiled += r["compiled"]
                        total_failures += r["total_failures"]
                        _merge_opcodes(opcodes, r["opcodes"])
                        next_commit += 1
                        if _merge_failures(records, seen, r["failures"], dedup, max_failures):
                            stop = True
                            break
            except concurrent.futures.process.BrokenProcessPool:
                crashed = True
                restarts += 1
                # Drain any already-finished chunks before isolating the crashing range(s).
                for fut in list(pending):
                    if fut.done() and not fut.cancelled() and fut.exception() is None:
                        cidx, _, _ = pending.pop(fut)
                        ready[cidx] = fut.result()
                for cidx in sorted(ready):
                    r = ready.pop(cidx)
                    executed += r["executed"]
                    compiled += r["compiled"]
                    total_failures += r["total_failures"]
                    _merge_opcodes(opcodes, r["opcodes"])
                    if _merge_failures(records, seen, r["failures"], dedup, max_failures):
                        stop = True
                        break
                suspects = [(s, e) for _, s, e in sorted(pending.values())]
                pool.shutdown(wait=False, cancel_futures=True)
                pool = None
                isolated = _isolate_crash(seed, suspects, ctx, profiles=prof_t)
                crash_map = {(c["chunk_start"], c["chunk_end"]): c["case_idx"] for c in isolated}
                if not isolated:
                    s0, e0 = suspects[0] if suspects else (0, count)
                    isolated = [{
                        "case_idx": s0, "seed": seed, "profile": "unknown", "kind": "crash",
                        "signature": "crash-pool", "detail": f"BrokenProcessPool with suspect chunks {suspects}",
                        "chunk_start": s0, "chunk_end": e0, "exitcode": None, "occurrences": 1,
                        "samples": [s0], "repro": _repro_cmd(seed, s0, prof_t),
                    }]
                    stop = True
                total_failures += len(isolated)
                if _merge_failures(records, seen, isolated, dedup, max_failures) or restarts >= MAX_CRASH_RESTARTS:
                    stop = True
                if not stop:
                    # Skip isolated crashing case(s) and resume unexecuted subranges + unsubmitted chunks.
                    for s, e in suspects:
                        if (ci := crash_map.get((s, e))) is not None:
                            executed += 1
                            if s < ci:
                                remaining.append((s, ci))
                            if ci + 1 < e:
                                remaining.append((ci + 1, e))
                        else:
                            remaining.append((s, e))
                    remaining.extend(chunks[next_submit:])
                    remaining.sort()
            finally:
                if pool is not None:
                    pool.shutdown(wait=not timed_out, cancel_futures=timed_out)

    feedback = None
    if count > 0 and not (records or timed_out or crashed) and any(p != "stateful" for p in prof_t):
        # A fresh interpreter isolates monitoring and the process-wide forced-deopt
        # clock. Do not add these cases to the original compile-rate denominator.
        steps = min(_FEEDBACK_LIMIT, max(8, count // 4))
        feedback = _isolated_feedback(seed, steps, prof_t, deadline)
        total_failures += len(feedback["failure_records"])
        _merge_failures(records, seen, feedback["failure_records"], dedup, max_failures)
        timed_out = feedback["timed_out"]
        crashed = feedback["crashed"]

    result = _build_summary(seed, count, executed, eff_workers, eff_chunk, compiled, time.monotonic() - t0, dedup, timed_out, crashed, total_failures, records, prof_t, opcodes)
    if feedback is not None:
        result["feedback"] = feedback
        result["total_executed"] = executed + feedback["executed"]
        result["cases_per_s"] = result["total_executed"] / result["elapsed_s"]
    return result


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else None


def _write_json(path: str, res: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)


def _print_summary(res: dict[str, Any]) -> None:
    extra = f" total_failures={res['total_failures']}" if res["dedup"] else ""
    flags = (" [TIMED_OUT]" if res["timed_out"] else "") + (" [CRASHED]" if res["crashed"] else "")
    profs = ",".join(res.get("profiles", ("scalar",)))
    op_cov = f" opcodes_covered={res.get('opcodes_covered', 0)}/{res.get('opcodes_total', len(_BASE_OPCODES))}"
    if fb := res.get("feedback"):
        extra += f" feedback={fb['executed']}/{fb['budget']} edges={fb['edges']} retained={fb['retained']}"
    print(f"[diff_fuzzer] seed={res['seed']} profiles={profs} executed={res['executed']}/{res['count']} workers={res['workers']} compiled={res['compiled']} ({res['compiled_pct']:.1f}%) elapsed={res['elapsed_s']:.2f}s rate={res['cases_per_s']:.0f} cases/s{op_cov} failures={len(res['failures'])}{extra}{flags}")


def _crash_probe_selftest(seed: int, start: int, end: int) -> None:
    if start <= seed < end:
        os._exit(139)


def _late_feedback_exit(seed: int, steps: int, profiles: tuple[str, ...], deadline: float) -> None:
    result = _feedback(seed, steps - 1, profiles, deadline)
    if result["executed"] != steps - 1 or result["failure_records"]:
        raise AssertionError(result)
    os._exit(139)


class DiffFuzzerTests(unittest.TestCase):
    def test_feedback_late_crash(self) -> None:
        from unittest.mock import patch

        with patch.object(sys.modules[__name__], "_feedback", _late_feedback_exit):
            result = _isolated_feedback(DEFAULT_SEED, 5, ("scalar",), None)
        self.assertEqual(result["crashed"], True, f"worker exit after step 4: {result}")
        record, = json.loads(json.dumps(result))["failure_records"]
        self.assertIsNone(record["case_idx"], record)
        self.assertIn("FEEDBACK PREFIX", _format_failure(record))
        self.assertIn("--feedback-steps 5", record["repro"])
        with patch.object(sys.modules[__name__], "_isolated_feedback", return_value=result):
            result["failure_records"] *= 2
            summary = run_fuzz_campaign(count=1, workers=1, max_failures=1)
        self.assertEqual(summary["total_failures"], 2, summary)
        self.assertEqual(len(summary["failure_records"]), 1, summary)

    def test_shrinker_keeps_loop_progress(self) -> None:
        for name, condition, step in (
            ("i", "i < 3", "i += 1"),
            ("remaining", "0 < remaining <= 6", "remaining += 1"),
            ("remaining", "0 < remaining <= 6", "remaining = remaining + 1"),
            ("index", "index != 7", "index += 1"),
            ("index", "index != 7", "index: int = index + 1"),
            ("pos", "pos < 4", "pos, unused = (pos + 1, unused)"),
            ("cur", "cur < 5", "if (cur := (cur + 1)):\n   pass"),
        ):
            with self.subTest(condition=condition, step=step):
                indented = "\n  ".join(step.splitlines())
                fn = ast.parse(
                    f"def loop({name}, unused):\n while {condition}:\n"
                    f"  unused += 1\n  {indented}\n  continue\n return {name}"
                ).body[0]
                unsafe = []

                def inspect_candidate(candidate: ast.FunctionDef, *_: Any) -> Any:
                    # Never execute a potentially non-terminating reduction.
                    loop = next((n for n in candidate.body if isinstance(n, ast.While)), None)
                    if loop is None or not isinstance(loop.body[-1], ast.Continue):
                        return None, None
                    if not any(
                        (isinstance(s, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr)) and isinstance(s.target, ast.Name) and s.target.id == name)
                        or (isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in s.targets))
                        or (isinstance(s, ast.Assign) and any(isinstance(t, ast.Tuple) and any(isinstance(e, ast.Name) and e.id == name for e in t.elts) for t in s.targets))
                        or (isinstance(s, ast.If) and any(isinstance(n, ast.NamedExpr) and n.target.id == name for n in ast.walk(s.test)))
                        for s in loop.body[:-1]
                    ):
                        unsafe.append(ast.unparse(candidate))
                    return ("val", "planted mismatch"), None

                shrunk, *_ = _shrink_ast(fn, [], None, inspect_candidate, "val")
                self.assertEqual(unsafe, [], condition)
                self.assertIn(step.splitlines()[0], ast.unparse(shrunk))
                self.assertNotIn("unused += 1", ast.unparse(shrunk))

    def test_feedback_worker_failures(self) -> None:
        from concurrent.futures.process import BrokenProcessPool
        from unittest.mock import patch

        with patch.dict(os.environ, V16_DEOPT_EVERY_N="7"), patch("concurrent.futures.ProcessPoolExecutor") as factory:
            pool = factory.return_value.__enter__.return_value
            result = pool.submit.return_value.result
            result.side_effect = BrokenProcessPool()
            summary = run_fuzz_campaign(count=1, workers=1)
            self.assertEqual(summary["crashed"], True, f"feedback BrokenProcessPool: {summary}")
            self.assertEqual(summary["total_failures"], 1)
            record, = summary["failure_records"]
            self.assertEqual(record["kind"], "crash")
            self.assertIsNone(record["case_idx"])
            self.assertLessEqual(result.call_args.kwargs["timeout"], 60)
            self.assertIn("V16_DEOPT_EVERY_N=7", record["repro"])
            self.assertIn("--feedback-steps", summary["failures"][0])
            result.side_effect = TimeoutError()
            summary = run_fuzz_campaign(count=1, workers=1, time_budget=30)
            self.assertEqual(summary["timed_out"], True, f"feedback TimeoutError: {summary}")
            pool.kill_workers.assert_called_once()
            self.assertLessEqual(result.call_args.kwargs["timeout"], 30)

    def test_feedback_replays_forced_deopt(self) -> None:
        import subprocess
        from unittest.mock import patch

        # Only the short prefix is free of natural guard failures. Compare
        # identical inputs before the feedback histories can diverge.
        with patch.dict(os.environ, V16_DEOPT_EVERY_N="0", V16_MAX_COMPILES="128"):
            control = _isolated_feedback(DEFAULT_SEED, 2, ("scalar",), None)
            os.environ["V16_DEOPT_EVERY_N"] = "7"
            forced = _isolated_feedback(DEFAULT_SEED, 2, ("scalar",), None)
            first = _isolated_feedback(DEFAULT_SEED, 32, ("scalar",), None)
        self.assertFalse(control["timed_out"], control)
        self.assertFalse(forced["timed_out"], forced)
        self.assertFalse(first["timed_out"], first)
        self.assertEqual(control["parents"], [None, 0], control)
        self.assertEqual(forced["parents"], control["parents"], forced)
        self.assertEqual(control["jit_states"], {"compiled+native_ok_returns": 2}, control)
        self.assertTrue(any("deopt_exits" in k for k in forced["jit_states"]), forced)
        module, cadence, fuel, python, script, *args = shlex.split(first["repro"])
        env = dict(os.environ, **dict(pair.split("=", 1) for pair in (module, cadence, fuel)))
        self.assertEqual(env["V16_MAX_COMPILES"], "128")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        replay = subprocess.check_output([python, script, *args], cwd=root, env=env, timeout=60)
        second = json.loads(replay)
        self.assertFalse(second["failure_records"])
        self.assertEqual(first["parents"], second["parents"])
        self.assertEqual(first["jit_states"], second["jit_states"])
        self.assertTrue(any("deopt_exits" in state for state in second["jit_states"]), second["jit_states"])

    def test_feedback_uses_executed_edges(self) -> None:
        fn = ast.parse("def branch(x): return 1 if x else 2").body[0]
        assert isinstance(fn, ast.FunctionDef)
        a: Case = fn, [("primary", (0,))], None, "int", []
        b: Case = fn, [("primary", (1,))], None, "int", []
        before = [sys.monitoring.get_tool(i) for i in range(6)]
        left, right = _probe_edges(a), _probe_edges(b)
        self.assertTrue(left - right and right - left, (left, right))
        self.assertEqual(left, _probe_edges(a))
        self.assertEqual(before, [sys.monitoring.get_tool(i) for i in range(6)])
        corpus = Corpus()
        corpus.observe(0, a, left, {})
        corpus.observe(1, a, _probe_edges(a), {})
        self.assertEqual(len(corpus.parents), 1)
        self.assertEqual(corpus.select(), (0, a))
        corpus.observe(2, b, right, {})
        self.assertEqual(corpus.select(), (2, b))
        c: Case = fn, [("primary", (2,))], None, "int", []
        corpus.observe(3, c, _probe_edges(c), {"deopt_exits": 1})
        self.assertEqual(corpus.select(), (3, c))
        renamed = ast.parse("def renamed_branch(x): return 1 if x else 2").body[0]
        assert isinstance(renamed, ast.FunctionDef)
        self.assertEqual(left, _probe_edges((renamed, [("primary", (0,))], None, "int", [])))

    def test_feedback_detects_mutant_drift(self) -> None:
        from unittest.mock import patch

        compile_fn = _compile_fn

        def planted(fn: ast.FunctionDef, under_jit: bool, setup_stmts: list[ast.stmt] | None = None) -> Any:
            if under_jit and any(isinstance(n, ast.If) for n in fn.body):
                fn = copy.deepcopy(fn)
                fn.body[-1] = ast.Return(value=ast.Constant(value="wrong"))
            return compile_fn(fn, under_jit, setup_stmts)

        fn = ast.parse("def original(x):\n unused = x + 2\n return x").body[0]
        case = fn, [("primary", (1,))], None, "int", []
        module = sys.modules[__name__]
        with patch.object(module, "_compile_fn", planted), patch.object(module, "_build_case", return_value=case):
            result = _feedback(DEFAULT_SEED, 4, ("scalar",))
            from concurrent.futures.process import BrokenProcessPool

            for fault, budget in ((TimeoutError, None), (TimeoutError, 5), (BrokenProcessPool, None)):
                with self.subTest(reducer=fault.__name__, budget=budget), patch("concurrent.futures.ProcessPoolExecutor") as factory:
                    pool = factory.return_value.__enter__.return_value
                    wait = pool.submit.return_value.result
                    with patch.object(module, "time") as clock:
                        clock.monotonic.return_value = 100.0

                        def finish_prefix(*, timeout: float) -> dict[str, Any]:
                            clock.monotonic.return_value += 2.0
                            wait.side_effect = fault()
                            return copy.deepcopy(result)

                        wait.side_effect = finish_prefix
                        deadline = clock.monotonic() + budget if budget else None
                        saved = _isolated_feedback(DEFAULT_SEED, 4, ("scalar",), deadline)
                    waits = [call.kwargs.get("timeout") for call in wait.call_args_list]
                    self.assertEqual(waits, [budget or 60, (budget or 60) - 2], fault.__name__)
                    self.assertEqual(saved["timed_out"], fault is TimeoutError, saved)
                    self.assertEqual(saved["crashed"], fault is BrokenProcessPool, saved)
                    self.assertEqual(saved["failure_records"][0], result["failure_records"][0])
                    if saved["crashed"]:
                        crash = saved["failure_records"][1]
                        self.assertEqual(crash["case_idx"], 1)
                        self.assertIn("reducer crashed", _format_failure(crash))
                    else:
                        pool.kill_workers.assert_called_once()
            reduced = _reduce_feedback(result.pop("_counterexample"), "val")
        self.assertEqual(result["parents"], [None, 0])
        failure, = result["failure_records"]
        self.assertEqual(failure["kind"], "val")
        self.assertIn("wrong", failure["detail"])
        self.assertIn("--feedback-steps 2", failure["repro"])
        self.assertIn("unused", failure["original"]["shrunk"])
        self.assertIn("if ", reduced["shrunk"])
        self.assertNotIn("unused", reduced["shrunk"])

    def test_oracle_and_shrinker_self_test(self) -> None:
        self.assertFalse(_values_equal(True, 1))
        self.assertFalse(_values_equal(-0.0, 0.0))
        self.assertTrue(_values_equal(float("nan"), float("nan")))
        self.assertFalse(_values_equal(float("nan"), 0.0))
        self.assertIsNotNone(_compare_runs([("primary", ("exc", ZeroDivisionError))], [("primary", ("exc", ValueError))], [], []))
        self.assertIsNotNone(_compare_runs([("primary", ("val", 1))], [("primary", ("val", 1))], [("primary.arg[0]", 3, 4)], []))
        fn_node = ast.parse("def f_bad(x):\n a=x+1\n b=a+2\n c=b+3\n d=x*2\n e=d-4\n f=e+5\n g=x+99\n return g\n").body[0]
        assert isinstance(fn_node, ast.FunctionDef)
        def _fake(cand: ast.FunctionDef, c_calls: list[tuple[str, tuple[Any, ...]]], _sh: str | None) -> tuple[tuple[str, str] | None, None]:
            exp = _compile_fn(cand, under_jit=False)[0](*c_calls[0][1])
            return _compare_runs([("primary", ("val", exp))], [("primary", ("val", exp + 1 if exp == 106 else exp))], [], []), None
        shrunk, _, _, msg = _shrink_ast(fn_node, [("primary", (7,))], None, _fake, "val")
        self.assertLessEqual(len(shrunk.body), 2, ast.unparse(ast.fix_missing_locations(shrunk)))
        self.assertIn("106", msg)
        a = [(ast.dump(f), c, s, p) for i in (0, 7, 42, 999) for f, c, s, p in [_generate_case(DEFAULT_SEED, i)]]
        b = [(ast.dump(f), c, s, p) for i in (999, 7, 42, 0) for f, c, s, p in [_generate_case(DEFAULT_SEED, i)]]
        self.assertEqual(dict(zip((0, 7, 42, 999), a)), dict(zip((999, 7, 42, 0), b)))
        r1 = run_fuzz_campaign(seed=DEFAULT_SEED, count=60, workers=1, chunk_size=20, max_failures=5)
        r2 = run_fuzz_campaign(seed=DEFAULT_SEED, count=60, workers=2, chunk_size=20, max_failures=5)
        self.assertEqual((r1["executed"], r1["compiled"], r1["failures"]), (r2["executed"], r2["compiled"], r2["failures"]))
        self.assertFalse(r1["failures"])
        for run in (r1, r2):
            self.assertFalse(run["timed_out"], f"feedback replay timed out: {run}")
        self.assertEqual(r1["total_executed"], 75)
        self.assertGreater(r1["feedback"]["edges"], 0)
        self.assertEqual(r1["feedback"]["parents"], r2["feedback"]["parents"])
        s1 = _failure_signature("val", "call#0[primary] a", None, ast.parse("def f_a(p): return p + 7").body[0])  # type: ignore[arg-type]
        s2 = _failure_signature("val", "call#0[primary] b", None, ast.parse("def f_b(q): return q + 9").body[0])  # type: ignore[arg-type]
        self.assertEqual(s1, s2)
        found = _isolate_crash(13, [(0, 10), (10, 20)], multiprocessing.get_context("spawn"), probe_target=_crash_probe_selftest)
        self.assertEqual((len(found), found[0]["case_idx"]), (1, 13))
        self.assertIn("--seed 13 --case 13", found[0]["repro"])

    def test_oracle_observable_diffs(self) -> None:
        from unittest import mock

        def assert_mismatch(tag: str, exp: list[tuple[str, Any]], got: list[tuple[str, Any]]) -> tuple[str, str]:
            res = _compare_runs(exp, got, [], [])
            self.assertIsNotNone(res, f"expected {tag} mismatch for exp={exp!r} got={got!r}, got None")
            assert res is not None
            self.assertEqual(res[0], tag, f"expected tag={tag!r} for exp={exp!r} got={got!r}, got {res!r}")
            return res

        for a, b in (({"a": 1, "b": 2}, {"b": 2, "a": 1}), ({True: 1}, {1: 1})):
            eq = _values_equal(a, b)
            self.assertFalse(eq, f"expected {_fmt_val(a)} != {_fmt_val(b)}, got equal={eq}")
        assert_mismatch("phase", [("primary", ("val", 1))], [("mutate", ("val", 1))])

        # Top-level generated ValueError via _compile_fn must isolate __module__ from builtins.ValueError.
        mod_exc = ast.parse("class ValueError(Exception):\n    pass\ndef raise_mod(x):\n    raise ValueError('boom')\n")
        setup_exc = [mod_exc.body[0]]
        fn_exc = mod_exc.body[1]
        assert isinstance(fn_exc, ast.FunctionDef)
        ref_fn, ref_ns, _ = _compile_fn(fn_exc, under_jit=False, setup_stmts=setup_exc)
        jit_fn, jit_ns, _ = _compile_fn(fn_exc, under_jit=True, setup_stmts=setup_exc)
        gen_exc_cls = ref_ns["ValueError"]
        self.assertEqual(
            (gen_exc_cls.__module__, gen_exc_cls.__qualname__),
            ("<diff_fuzz>", "ValueError"),
            f"unexpected generated exception identity: {gen_exc_cls!r}",
        )
        ref_out, _, _ = _run_seq(ref_fn, ref_ns, [("primary", (0,))], None)
        jit_out, _, _ = _run_seq(jit_fn, jit_ns, [("primary", (0,))], None)
        self.assertIsNone(_compare_runs(ref_out, jit_out, [], []), f"two copies diverged: {ref_out!r} vs {jit_out!r}")
        builtin_ve = __builtins__["ValueError"] if isinstance(__builtins__, dict) else __builtins__.ValueError
        _, exc_msg = assert_mismatch("exc", ref_out, [("primary", ("exc", builtin_ve, ("boom",)))] * len(ref_out))
        self.assertIn("expected=EXC(<diff_fuzz>.ValueError", exc_msg)
        self.assertIn("got=EXC(builtins.ValueError", exc_msg)

        # Drive same-type different-args exceptions and value-vs-exception through _run_seq + _compare_runs.
        fn_pay_a = ast.parse("def f_pay(x):\n    raise ValueError('exp-payload')\n").body[0]
        fn_pay_b = ast.parse("def f_pay(x):\n    raise ValueError('got-payload')\n").body[0]
        assert isinstance(fn_pay_a, ast.FunctionDef) and isinstance(fn_pay_b, ast.FunctionDef)
        pa_fn, pa_ns, _ = _compile_fn(fn_pay_a, under_jit=False)
        pb_fn, pb_ns, _ = _compile_fn(fn_pay_b, under_jit=False)
        out_pa, _, _ = _run_seq(pa_fn, pa_ns, [("primary", (1,))], None)
        out_pb, _, _ = _run_seq(pb_fn, pb_ns, [("primary", (1,))], None)
        _, args_msg = assert_mismatch("args", out_pa, out_pb)
        self.assertIn("exp-payload", args_msg)
        self.assertIn("got-payload", args_msg)
        self.assertIsNone(_compare_runs(out_pa, out_pa, [], []))

        fn_ve_exp = ast.parse("def f_div(x):\n    if x == 0:\n        raise ZeroDivisionError('div-zero')\n    return x\n").body[0]
        fn_ve_got = ast.parse("def f_div(x):\n    return x\n").body[0]
        assert isinstance(fn_ve_exp, ast.FunctionDef) and isinstance(fn_ve_got, ast.FunctionDef)
        de_fn, de_ns, _ = _compile_fn(fn_ve_exp, under_jit=False)
        dg_fn, dg_ns, _ = _compile_fn(fn_ve_got, under_jit=False)
        out_de, _, _ = _run_seq(de_fn, de_ns, [("primary", (1,)), ("mutate", (0,))], None)
        out_dg, _, _ = _run_seq(dg_fn, dg_ns, [("primary", (1,)), ("mutate", (0,))], None)
        _, kind_msg = assert_mismatch("kind", out_de, out_dg)
        self.assertIn("mutate", kind_msg)
        self.assertIn("ZeroDivisionError", kind_msg)
        self.assertIn("0", kind_msg)
        self.assertIn("obs#4", kind_msg)

        # Drive the same two checks through the real _run_stateful_sequence recorder & comparator.
        orig_compile = compile
        args_code = orig_compile(
            "import v16\n"
            "MODE = None\n"
            "CALLS = 0\n"
            "def f_state(a, b):\n"
            "    global MODE, CALLS\n"
            "    CALLS += 1\n"
            "    if CALLS == 1:\n"
            "        MODE = v16.is_enabled()\n"
            "        return 42\n"
            "    raise ValueError('state-got' if MODE else 'state-exp')\n",
            "<stateful_args_test>",
            "exec",
        )
        kind_code = orig_compile(
            "import v16\n"
            "MODE = None\n"
            "CALLS = 0\n"
            "def f_state(a, b):\n"
            "    global MODE, CALLS\n"
            "    CALLS += 1\n"
            "    if CALLS == 1:\n"
            "        MODE = v16.is_enabled()\n"
            "        return 42\n"
            "    if MODE:\n"
            "        return 0\n"
            "    raise ZeroDivisionError('state-div-zero')\n",
            "<stateful_kind_test>",
            "exec",
        )
        v16.enable(warmup=1)
        with mock.patch("builtins.compile", return_value=args_code):
            st_args, _ = _run_stateful_sequence(123)
        self.assertIsNotNone(st_args, "stateful recorder missed same-type different-args exception")
        assert st_args is not None
        self.assertEqual(st_args[0], "args", st_args)
        self.assertIn("state-exp", st_args[1])
        self.assertIn("state-got", st_args[1])
        with mock.patch("builtins.compile", return_value=kind_code):
            st_kind, _ = _run_stateful_sequence(123)
        self.assertIsNotNone(st_kind, "stateful recorder missed value-vs-exception mismatch")
        assert st_kind is not None
        self.assertEqual(st_kind[0], "kind", st_kind)
        self.assertIn("step#1", st_kind[1])
        self.assertIn("ZeroDivisionError", st_kind[1])
        self.assertIn("0", st_kind[1])

        # Stateful toggle branch must preserve traceback line comparison.
        line_code = orig_compile(
            "import v16\n"
            "MODE = None\n"
            "CALLS = 0\n"
            "def f_state(a, b):\n"
            "    global MODE, CALLS\n"
            "    CALLS += 1\n"
            "    if CALLS == 1:\n"
            "        MODE = v16.is_enabled()\n"
            "        return 1\n"
            "    if MODE:\n"
            "        raise ValueError('same')\n"
            "    raise ValueError('same')\n",
            "<stateful_toggle_line_test>",
            "exec",
        )
        same_line_code = orig_compile(
            "CALLS = 0\n"
            "def f_state(a, b):\n"
            "    global CALLS\n"
            "    CALLS += 1\n"
            "    if CALLS == 1:\n"
            "        return 1\n"
            "    raise ValueError('same')\n",
            "<stateful_toggle_same_line>",
            "exec",
        )

        class _ToggleRng(random.Random):
            def choice(self, seq: Any) -> Any:
                return "toggle" if "toggle" in seq else seq[0]

        with mock.patch("builtins.compile", return_value=line_code), mock.patch.object(random, "Random", _ToggleRng):
            st_line, _ = _run_stateful_sequence(123)
        self.assertIsNotNone(st_line, "stateful toggle missed traceback line mismatch")
        assert st_line is not None
        self.assertEqual(st_line[0], "line", st_line)
        self.assertIn("step#1", st_line[1])
        with mock.patch("builtins.compile", return_value=same_line_code), mock.patch.object(random, "Random", _ToggleRng):
            st_same, _ = _run_stateful_sequence(123)
        self.assertIsNone(st_same, f"matching stateful toggle lines diverged: {st_same}")

        # Repeated phase names must not pool refcount leak allowances across call groups.
        retained: list[Any] = []
        leaked_grp2: list[Any] = []
        grp_fn = ast.parse(
            "def f_grp(x, y):\n"
            "    if x is None:\n"
            "        if _LEAK[0]:\n"
            "            _LEAK_BOX.append(y)\n"
            "        return -1\n"
            "    _RETAIN.append(y)\n"
            "    return y\n"
        ).body[0]
        assert isinstance(grp_fn, ast.FunctionDef)
        y_clean = float("3.14159")
        y_grp2 = float("2.71828")
        grp_calls = [("primary", (0, y_clean)), ("nasty", (1, y_clean)), ("nasty", (None, y_grp2))]
        ref_fn, ref_ns, _ = _compile_fn(grp_fn, under_jit=False)
        jit_fn, jit_ns, _ = _compile_fn(grp_fn, under_jit=True)
        ref_ns.update({"_LEAK": [False], "_LEAK_BOX": leaked_grp2, "_RETAIN": retained})
        jit_ns.update({"_LEAK": [True], "_LEAK_BOX": leaked_grp2, "_RETAIN": retained})
        exp_o, exp_l, _ = _run_seq(ref_fn, ref_ns, grp_calls, None)
        got_o, got_l, _ = _run_seq(jit_fn, jit_ns, grp_calls, None)
        grp_diff = _compare_runs(exp_o, got_o, got_l, exp_l)
        self.assertIsNotNone(grp_diff, f"second nasty group leak hid behind first group: {exp_l} vs {got_l}")
        assert grp_diff is not None
        self.assertEqual(grp_diff[0], "rc", grp_diff)
        self.assertIn("nasty#2.arg[1]", grp_diff[1])
        jit_ns["_LEAK"][0] = False
        exp_o2, exp_l2, _ = _run_seq(ref_fn, ref_ns, grp_calls, None)
        got_o2, got_l2, _ = _run_seq(jit_fn, jit_ns, grp_calls, None)
        self.assertIsNone(_compare_runs(exp_o2, got_o2, got_l2, exp_l2))
        retained.clear()
        leaked_grp2.clear()

    def test_repro_preserves_profiles(self) -> None:
        import shlex
        from unittest import mock

        stub = ast.parse("def f(x): return x").body[0]
        assert isinstance(stub, ast.FunctionDef)
        rec = _build_failure(7, 3, "dynamic", "val", "call#0[primary] x", None, [("primary", (1,))], None, stub, ("dynamic", "container"))
        self.assertEqual(rec["repro"], "--seed 7 --case 3 --profiles dynamic,container")
        found = _isolate_crash(13, [(0, 10), (10, 20)], multiprocessing.get_context("spawn"), probe_target=_crash_probe_selftest, profiles=("dynamic", "container"))
        self.assertEqual(found[0]["repro"], "--seed 13 --case 13 --profiles dynamic,container")

        # Ordinary mixed-profile campaign failure must replay the same profile/case via run_single_case.
        real_eval = _eval_case
        mixed_profiles = ("dynamic", "container")
        target_node, _, _, expected_profile, _ = _build_case(17, 1, mixed_profiles)
        target_dump = ast.dump(target_node)
        scalar_profile = _build_case(17, 1, ("scalar",))[3]
        self.assertNotEqual(scalar_profile, expected_profile)

        def fail_target(fn_node, calls, shadow, setup_stmts=None, opcode_counts=None, **kw):
            if ast.dump(fn_node) == target_dump:
                return ("val", "planted container mismatch"), {"compiled": True, "native_ok_returns": 1}
            return real_eval(fn_node, calls, shadow, setup_stmts=setup_stmts, opcode_counts=opcode_counts, **kw)

        with mock.patch.object(sys.modules[__name__], "_eval_case", side_effect=fail_target):
            camp = run_fuzz_campaign(seed=17, count=2, workers=1, max_failures=5, profiles=mixed_profiles)
        self.assertEqual(len(camp["failure_records"]), 1, camp)
        f_rec = camp["failure_records"][0]
        self.assertEqual((f_rec["case_idx"], f_rec["repro"]), (1, "--seed 17 --case 1 --profiles dynamic,container"))
        self.assertEqual(f_rec["profile"], expected_profile)
        toks = shlex.split(f_rec["repro"])
        r_seed = int(toks[toks.index("--seed") + 1])
        r_case = int(toks[toks.index("--case") + 1])
        r_prof = toks[toks.index("--profiles") + 1]
        with mock.patch.object(sys.modules[__name__], "_eval_case", side_effect=fail_target):
            replayed = run_single_case(r_seed, r_case, profiles=r_prof)
            wrong = run_single_case(r_seed, r_case)
        self.assertEqual(len(replayed["failure_records"]), 1, replayed)
        self.assertEqual(replayed["failure_records"][0]["profile"], expected_profile)
        self.assertEqual(replayed["failure_records"][0]["repro"], "--seed 17 --case 1 --profiles dynamic,container")
        self.assertEqual(wrong["failure_records"], [], wrong)

    def test_mutate_preserves_types_and_empty(self) -> None:
        fn_zero = ast.parse("def f(): return 1").body[0]
        assert isinstance(fn_zero, ast.FunctionDef)
        zero_case: Case = fn_zero, [("primary", ())], None, "int", []
        self.assertEqual(mutate(zero_case, 1, True, INT_BOUNDARY, FLOAT_BOUNDARY)[1], [("primary", ())])
        self.assertEqual(mutate(zero_case, 1, False, INT_BOUNDARY, FLOAT_BOUNDARY)[1], [("primary", ())])
        fn_bool = ast.parse("def f(b): return b").body[0]
        assert isinstance(fn_bool, ast.FunctionDef)
        bool_case: Case = fn_bool, [("primary", (True,))], None, "int", []
        mutated = mutate(bool_case, 1, False, INT_BOUNDARY, FLOAT_BOUNDARY)[1][0][1][0]
        self.assertIs(mutated, False)
        self.assertIs(type(mutated), bool)

    def test_dynamic_and_container_profiles(self) -> None:
        res = run_fuzz_campaign(
            seed=DEFAULT_SEED,
            count=60,
            workers=1,
            max_failures=5,
            dedup=True,
            profiles=("dynamic", "container"),
        )
        _print_summary(res)
        self.assertFalse(res["failures"], "Dynamic/container fuzzer caught mismatch(es):\n\n" + "\n\n".join(res["failures"]))
        self.assertFalse(res["timed_out"], f"dynamic/container feedback timed out: {res}")
        self.assertEqual(res["feedback"]["executed"], res["feedback"]["budget"], res)
        self.assertGreater(res["opcodes_covered"], 40, f"Low opcode coverage: {res['opcodes_covered']}")

    def test_math_int_boundary_profile(self) -> None:
        boundary_vals = ((1 << 53) + 1, -((1 << 53) + 1), (1 << 62) - 1, -(1 << 63), True, False)
        for mfn in MATH_INT_UNARY:
            ns_ref: dict[str, Any] = {"math": math}
            ns_jit: dict[str, Any] = {"math": math}
            src = f"def f_math_int(x):\n    return math.{mfn}(x)\n"
            with v16.disabled():
                exec(src, ns_ref)
            v16.enable(warmup=1)
            exec(src, ns_jit)
            f_ref, f_jit = ns_ref["f_math_int"], ns_jit["f_math_int"]
            for val in boundary_vals:
                for _ in range(2):
                    try:
                        exp: tuple[str, Any] = ("val", f_ref(val))
                    except BaseException as exc:
                        exp = ("exc", type(exc))
                    try:
                        got: tuple[str, Any] = ("val", f_jit(val))
                    except BaseException as exc:
                        got = ("exc", type(exc))
                    self.assertEqual(exp[0], got[0], f"math.{mfn}({val!r}) kind mismatch: {exp} vs {got}")
                    if exp[0] == "val":
                        self.assertTrue(_values_equal(exp[1], got[1]), f"math.{mfn}({val!r}) value mismatch: {_fmt_val(exp[1])} vs {_fmt_val(got[1])}")
                    else:
                        self.assertIs(exp[1], got[1], f"math.{mfn}({val!r}) exc mismatch: {exp[1]} vs {got[1]}")

    def test_stateful_profile(self) -> None:
        res = run_fuzz_campaign(
            seed=DEFAULT_SEED,
            count=24,
            workers=1,
            max_failures=5,
            dedup=True,
            profiles=("stateful",),
        )
        _print_summary(res)
        self.assertFalse(res["failures"], "Stateful fuzzer caught mismatch(es):\n\n" + "\n\n".join(res["failures"]))
        self.assertGreater(res["compiled"], 0, f"Expected native compilations in stateful profile: {res}")

    def test_extended_math_and_tail_heterog_profile(self) -> None:
        u_vals = (
            -1.0,
            -0.0,
            0.0,
            0.5,
            1.0,
            1.5,
            1e-12,
            1e300,
            float("nan"),
            float("inf"),
            -float("inf"),
            (1 << 53) + 1,
            True,
            False,
        )
        b_pairs = (
            (0.0, 0.0),
            (0.0, -0.0),
            (-0.0, 1.0),
            (1.5, -2.5),
            (-3.0, -4.0),
            (float("nan"), 1.0),
            (1.0, float("inf")),
            (-float("inf"), -0.0),
        )
        for mfn in EXTRA_MATH_UNARY:
            node = ast.parse(f"def f_xm_{mfn}(x):\n    return math.{mfn}(x)\n").body[0]
            assert isinstance(node, ast.FunctionDef)
            calls = [("primary", (1.5,))] + [("nasty", (v,)) for v in u_vals]
            calls.append(("shadow", (1.5,)))
            mismatch, _ = _eval_case(node, calls, "math")
            self.assertIsNone(mismatch, f"math.{mfn} mismatch: {mismatch}")
        for mfn in EXTRA_MATH_BINARY:
            node = ast.parse(f"def f_xb_{mfn}(x, y):\n    return math.{mfn}(x, y)\n").body[0]
            assert isinstance(node, ast.FunctionDef)
            calls = [("primary", (1.5, 2.5))] + [("nasty", pair) for pair in b_pairs]
            calls.append(("shadow", (1.5, 2.5)))
            mismatch, _ = _eval_case(node, calls, "math")
            self.assertIsNone(mismatch, f"math.{mfn} mismatch: {mismatch}")

        seq_node = ast.parse(
            "def f_tail_het(xs, i):\n"
            "    return xs[i]\n"
        ).body[0]
        assert isinstance(seq_node, ast.FunctionDef)
        seq_calls = [
            ("primary", ([1.0] * 16, 0)),
            ("primary", ([1] * 16, 1)),
            ("nasty", ([], 0)),
            ("nasty", ([1.0] * 15 + ["x"], 15)),
            ("nasty", ([1.0] * 15 + ["x"], -1)),
            ("nasty", ([1] * 15 + [None], -1)),
        ]
        mismatch, _ = _eval_case(seq_node, seq_calls, None)
        self.assertIsNone(mismatch, f"tail-heterogeneous list mismatch: {mismatch}")

        sum_node = ast.parse(
            "def f_tail_sum(xs):\n"
            "    acc = 0.0\n"
            "    for i in range(len(xs)):\n"
            "        acc += xs[i]\n"
            "    return acc\n"
        ).body[0]
        assert isinstance(sum_node, ast.FunctionDef)
        sum_calls = [
            ("primary", ([1.0] * 16,)),
            ("primary", ([1] * 16,)),
            ("nasty", ([],)),
            ("nasty", ([1.0] * 15 + ["x"],)),
            ("nasty", ([1.0] * 15 + [-2.5],)),
        ]
        mismatch, _ = _eval_case(sum_node, sum_calls, None)
        self.assertIsNone(mismatch, f"tail-heterogeneous sum mismatch: {mismatch}")

        alias_node = ast.parse(
            "def f_alias_mut(alias):\n"
            "    a = [3, 4]\n"
            "    b = a if alias else [5, 6]\n"
            "    x = a[0]\n"
            "    b[0] = 99\n"
            "    return x + a[0]\n"
        ).body[0]
        assert isinstance(alias_node, ast.FunctionDef)
        alias_calls = [
            ("primary", (False,)),
            ("nasty", (True,)),
        ]
        mismatch, _ = _eval_case(alias_node, alias_calls, None)
        self.assertIsNone(mismatch, f"aliased list mutation mismatch: {mismatch}")

    def test_hostile_subclass_fuzz(self) -> None:
        """Seeded hostile subclasses and boundary scalars match stock CPython exactly."""
        class _SubDict(dict):
            def __eq__(self, other: object) -> bool:
                return True

            def items(self):
                return []

        class _SubBytes(bytes):
            def __eq__(self, other: object) -> bool:
                return True

        class _SubByteArray(bytearray):
            def __eq__(self, other: object) -> bool:
                return True

        class _SubStr(str):
            def __eq__(self, other: object) -> bool:
                return True

        class _SubInt(int):
            def __eq__(self, other: object) -> bool:
                return True

        class _SubFloat(float):
            def __eq__(self, other: object) -> bool:
                return True

        class _SubComplex(complex):
            @property
            def real(self) -> float:
                return 0.0

            @property
            def imag(self) -> float:
                return 0.0

        for a, b in (
            (_SubInt(1), _SubInt(2)),
            (_SubFloat(0.0), _SubFloat(-0.0)),
            (_SubComplex(1.0, 2.0), _SubComplex(3.0, 2.0)),
            (_SubComplex(0.0, 0.0), _SubComplex(-0.0, 0.0)),
            (_SubStr("a"), _SubStr("b")),
            (_SubBytes(b"a"), _SubBytes(b"b")),
            (_SubByteArray(b"a"), _SubByteArray(b"b")),
            (_SubDict({"a": 1}), _SubDict({"b": 2})),
            (_SubInt(1), 1),
        ):
            eq = _values_equal(a, b)
            self.assertFalse(eq, f"expected {_fmt_val(a)} != {_fmt_val(b)}, got equal={eq}")
        c_nan_eq = _values_equal(_SubComplex(float("nan"), 1.0), _SubComplex(float("nan"), 1.0))
        self.assertTrue(c_nan_eq, "expected matching NaN _SubComplex values to compare equal")

        # Hostile metaclass __eq__ must not admit subclasses onto the exact-hashable set fast path.
        class _MetaEq(type):
            def __eq__(cls, other: object) -> bool:
                return True

            def __hash__(cls) -> int:
                return type.__hash__(cls)

        class _MetaInt(int, metaclass=_MetaEq):
            pass

        for sa, sb in (
            ({1}, {_MetaInt(1)}),
            ({_MetaInt(1)}, {1}),
            (frozenset({1}), frozenset({_MetaInt(1)})),
            (frozenset({_MetaInt(1)}), frozenset({1})),
        ):
            eq = _values_equal(sa, sb)
            self.assertFalse(eq, f"expected {_fmt_val(sa)} != {_fmt_val(sb)} despite metaclass __eq__, got {eq}")
        self.assertTrue(_values_equal({1, 2}, {2, 1}), "exact int sets should still compare equal")
        self.assertTrue(_values_equal(frozenset({1, 2}), frozenset({2, 1})), "exact int frozensets should compare equal")

        # Spoofed `__class__ = float` on an int subclass must NOT hit the float branch.
        class _SpoofFloatInt(int):
            __class__ = float  # type: ignore[assignment]

            def __float__(self) -> float:
                return 0.0

        self.assertFalse(
            _values_equal(_SpoofFloatInt(1), _SpoofFloatInt(2)),
            f"expected {_fmt_val(_SpoofFloatInt(1))} != {_fmt_val(_SpoofFloatInt(2))}",
        )
        self.assertFalse(
            _values_equal({_SpoofFloatInt(1)}, {_SpoofFloatInt(2)}),
            f"expected {_fmt_val({_SpoofFloatInt(1)})} != {_fmt_val({_SpoofFloatInt(2)})}",
        )
        eq_s_same = _values_equal(_SpoofFloatInt(1), _SpoofFloatInt(1))
        self.assertTrue(
            eq_s_same,
            f"expected {_fmt_val(_SpoofFloatInt(1))} == {_fmt_val(_SpoofFloatInt(1))}, got {eq_s_same!r}",
        )
        eq_set_same = _values_equal({_SpoofFloatInt(1)}, {_SpoofFloatInt(1)})
        self.assertTrue(
            eq_set_same,
            f"expected {_fmt_val({_SpoofFloatInt(1)})} == {_fmt_val({_SpoofFloatInt(1)})}, got {eq_set_same!r}",
        )

        def make_hostile_pool(rng: random.Random) -> list[Any]:
            return [
                None,
                True,
                False,
                0,
                -0.0,
                0.0,
                float("nan"),
                float("inf"),
                -float("inf"),
                1 << 63,
                -(1 << 63),
                (1 << 53) + 1,
                _SubInt(rng.choice((-3, 0, 7, 1 << 63))),
                _SubFloat(rng.choice((-0.0, 0.0, 1.5, float("nan")))),
                _SubStr(rng.choice(("", "alpha", "z"))),
                _SubBytes(rng.choice((b"", b"ab", b"\x00\xff"))),
                _SubByteArray(rng.choice((b"", b"xy", b"\x01\x02"))),
                _SubDict({rng.choice(("k", 1)): rng.choice((1, 2.5, None))}),
            ]

        probes = (
            "def f_h(x, y):\n    if x is None:\n        return -1\n    return x\n",
            "def f_h(x, y):\n    if x is not None:\n        return (x, y)\n    return None\n",
            "def f_h(x, y):\n    if x == y:\n        return 1\n    return 0\n",
            "def f_h(x, y):\n    return x + y\n",
            "def f_h(x, y):\n    return len(x)\n",
            "def f_h(x, y):\n    return x[0]\n",
            "def f_h(x, y):\n    if type(x) is int:\n        return x + 1\n    return (bool(x), x is None)\n",
            "def f_h(x, y):\n    if x is None:\n        return 0\n    if x == 0:\n        return 1\n    if x == 1:\n        return 2\n    if x == 2:\n        return 3\n    if x == 3:\n        return 4\n    return x\n",
        )
        v16.enable(warmup=1)
        rng = random.Random(DEFAULT_SEED ^ 0xBEEFCAFE)
        for idx in range(64):
            fn_node = ast.parse(probes[idx % len(probes)]).body[0]
            assert isinstance(fn_node, ast.FunctionDef)
            pool = make_hostile_pool(rng)
            calls = [
                ("primary", (rng.choice((1, 2, 1.5, "ab", b"ab", None)), rng.choice((1, 0, -0.0, 2.5)))),
                ("nasty", (rng.choice(pool), rng.choice(pool))),
                ("nasty", (rng.choice(pool), rng.choice(pool))),
            ]
            mismatch, _ = _eval_case(fn_node, calls, None)
            self.assertIsNone(mismatch, f"hostile case #{idx} diverged: {mismatch}")

    def test_gen_is_none_and_multiway_if(self) -> None:
        """_AstGen emits reachable is/is not None guards, early branch returns, and >=5-way if/elif."""
        def run_traced(fn_node: ast.FunctionDef, args: tuple[Any, ...]) -> tuple[Any, set[int]]:
            src = ast.unparse(fn_node)
            ns: dict[str, Any] = {"math": math}
            exec(compile(src, "<shape_probe>", "exec"), ns)
            fn = ns[fn_node.name]
            hit_lines: set[int] = set()
            prev = sys.gettrace()

            def tracer(frame: Any, event: str, _arg: Any) -> Any:
                if event == "line" and frame.f_code is fn.__code__:
                    hit_lines.add(frame.f_lineno)
                return tracer

            sys.settrace(tracer)
            try:
                res = fn(*args)
            finally:
                sys.settrace(prev)
            return res, hit_lines

        saw_is = saw_is_not = saw_none_arg = saw_early_ret_hit = saw_5way_hit = False
        for idx in range(128):
            fn, calls, _, profile = _generate_case(DEFAULT_SEED, idx)
            ast.fix_missing_locations(fn)
            fn = ast.parse(ast.unparse(fn)).body[0]
            assert isinstance(fn, ast.FunctionDef)
            early_lines: set[int] = set()
            chain_lines: set[int] = set()
            has_is_not = False
            for node in ast.walk(fn):
                if isinstance(node, ast.Compare) and any(isinstance(c, ast.Constant) and c.value is None for c in node.comparators):
                    saw_is |= any(isinstance(op, ast.Is) for op in node.ops)
                    if any(isinstance(op, ast.IsNot) for op in node.ops):
                        saw_is_not = True
                        has_is_not = True
                if isinstance(node, ast.If):
                    if any(isinstance(st, ast.Return) for st in node.body):
                        for st in node.body:
                            if isinstance(st, ast.Return):
                                early_lines.add(st.lineno)
                    arms, cur = 1, node
                    while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                        arms += 1
                        cur = cur.orelse[0]
                    if arms >= 5:
                        chain_lines.add(node.lineno)
            if any(any(a is None for a in args) for _, args in calls):
                saw_none_arg = True
            for _, args in calls:
                if any(a is None for a in args):
                    continue
                if early_lines or chain_lines:
                    try:
                        _, hit = run_traced(fn, args)
                    except Exception:
                        continue
                    if hit & early_lines:
                        saw_early_ret_hit = True
                    if hit & chain_lines:
                        saw_5way_hit = True
            if profile == "mixed" and has_is_not and (early_lines or chain_lines):
                none_args = (None,) + calls[0][1][1:]
                fb_val, _ = run_traced(fn, none_args)
                self.assertEqual(fb_val, -1, f"case #{idx} None call missed fallback: {fb_val!r}")
        self.assertTrue(
            all((saw_is, saw_is_not, saw_none_arg, saw_early_ret_hit, saw_5way_hit)),
            (saw_is, saw_is_not, saw_none_arg, saw_early_ret_hit, saw_5way_hit),
        )
        # Deterministically force a mixed `is not None` multiway chain and early return.
        gen = _AstGen(1)
        gen._shape_rng.random = lambda: 0.9  # type: ignore[method-assign]
        chain = gen._multiway_if_stmt("a0", "v0", "mixed", early_ret=True)
        guarded = gen._is_none_guard("a0", "mixed", body_after=[chain])
        probe_fn = ast.FunctionDef(
            name="probe_mixed",
            args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="a0")], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=[guarded],
            decorator_list=[],
            returns=None,
            type_comment=None,
        )
        ast.fix_missing_locations(probe_fn)
        probe_parsed = ast.parse(ast.unparse(probe_fn)).body[0]
        assert isinstance(probe_parsed, ast.FunctionDef)
        probe_chain_line = probe_parsed.body[0].body[0].lineno  # type: ignore[attr-defined]
        fb_val, _ = run_traced(probe_parsed, (None,))
        ok_val, ok_hits = run_traced(probe_parsed, (5,))
        self.assertEqual(fb_val, -1, f"None call missed fallback: {fb_val!r}")
        self.assertEqual(ok_val, 8, f"non-None call missed multiway chain: {ok_val!r}")
        self.assertIn(probe_chain_line, ok_hits, f"multiway chain unreachable: hits={ok_hits!r} line={probe_chain_line}")
        early = gen._early_ret_shape("a0", "mixed")
        early_guard = gen._is_none_guard("a0", "mixed", body_after=[early, ast.Return(value=ast.Name(id="a0", ctx=ast.Load()))])
        early_fn = ast.FunctionDef(
            name="probe_early",
            args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="a0")], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=[early_guard],
            decorator_list=[],
            returns=None,
            type_comment=None,
        )
        ast.fix_missing_locations(early_fn)
        early_parsed = ast.parse(ast.unparse(early_fn)).body[0]
        assert isinstance(early_parsed, ast.FunctionDef)
        early_ret_line = early_parsed.body[0].body[0].body[0].lineno  # type: ignore[attr-defined]
        fb_e, _ = run_traced(early_parsed, (None,))
        hit_e, hit_e_lines = run_traced(early_parsed, (-3,))
        self.assertEqual(fb_e, -1, f"None call missed early fallback: {fb_e!r}")
        self.assertEqual(hit_e, 0, f"negative call missed early return: {hit_e!r}")
        self.assertIn(early_ret_line, hit_e_lines, f"early return unreachable: hits={hit_e_lines!r} line={early_ret_line}")

    def test_differential_fuzz_campaign(self) -> None:
        global _LAST_RESULT
        prof_t = _parse_profiles(os.environ.get("V16_FUZZ_PROFILES", DEFAULT_PROFILES))
        res = run_fuzz_campaign(
            seed=int(os.environ.get("V16_FUZZ_SEED", str(DEFAULT_SEED))),
            count=int(os.environ.get("V16_FUZZ_COUNT", str(DEFAULT_COUNT))),
            workers=int(os.environ.get("V16_FUZZ_WORKERS", str(DEFAULT_WORKERS))),
            chunk_size=int(os.environ.get("V16_FUZZ_CHUNK_SIZE", "0")),
            max_failures=int(os.environ.get("V16_FUZZ_MAX_FAILURES", str(DEFAULT_MAX_FAILURES))),
            time_budget=_env_float("V16_FUZZ_TIME_BUDGET"),
            dedup=os.environ.get("V16_FUZZ_DEDUP", "0") == "1",
            profiles=prof_t,
        )
        _LAST_RESULT = res
        _print_summary(res)
        self.assertFalse(res["failures"], "Differential fuzzer caught mismatch(es):\n\n" + "\n\n".join(res["failures"]))
        self.assertFalse(res.get("timed_out"), f"Differential fuzzer timed out: {res['executed']}/{res['count']}")
        self.assertFalse(res.get("crashed"), f"Differential fuzzer crashed: {res['executed']}/{res['count']}")
        if _env_float("V16_FUZZ_TIME_BUDGET") is None:
            self.assertEqual(res["executed"], res["count"], f"Incomplete fuzz run: {res['executed']}/{res['count']}")
        if prof_t == ("scalar",):
            self.assertGreaterEqual(res["compiled_pct"], MIN_COMPILED_PCT, f"Native compile rate {res['compiled_pct']:.1f}% < {MIN_COMPILED_PCT}%")
        elif "scalar" in prof_t:
            self.assertGreater(res["compiled"], 0, f"Expected native compilations under profiles={prof_t}, got 0")

    def test_verify_oracle_and_tmpdir(self) -> None:
        """Scheduled CI guard for v16.verify cycles, set scaling, lazy import, rc delta, and tmpdir."""
        import subprocess
        from unittest import mock
        import subprocess
        import v16 as pkg_v16
        import v16._oracle as oracle_mod
        import v16.debug as v16_debug

        def make_toggle_fn(seq: list[Any]) -> Any:
            idx = [0]

            def fn(_x: int) -> Any:
                val = seq[min(idx[0], len(seq) - 1)]
                idx[0] += 1
                return val

            return fn

        # 1. Freshly allocated cyclic lists/dicts (back-ref before scalar) + self-containing set subclass.
        def make_cyc_list(val: int) -> list[object]:
            xs: list[object] = []
            xs.append(xs)
            xs.append(val)
            return xs

        def make_cyc_dict(val: int) -> dict[str, object]:
            d: dict[str, object] = {}
            d["self"] = d
            d["k"] = val
            return d

        rep_cl = pkg_v16.verify(lambda: make_cyc_list(1), (), runs=3)
        self.assertTrue(rep_cl["ok"], f"cyclic list verify failed: {rep_cl!r}")
        rep_cd = pkg_v16.verify(lambda: make_cyc_dict(1), (), runs=3)
        self.assertTrue(rep_cd["ok"], f"cyclic dict verify failed: {rep_cd!r}")
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_toggle_fn([make_cyc_list(1), make_cyc_list(2)]), (0,), runs=3)
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_toggle_fn([make_cyc_dict(1), make_cyc_dict(2)]), (0,), runs=3)

        class _SelfSet(set):
            def __hash__(self) -> int:
                return 0

        ss_a, ss_b, ss_c = _SelfSet(), _SelfSet(), _SelfSet()
        ss_a.add(ss_a)
        ss_b.add(ss_b)
        ss_b.add(1)
        ss_c.add(ss_c)
        ss_c.add(2)
        rep_ss = pkg_v16.verify(lambda: ss_a, (), runs=3)
        self.assertTrue(rep_ss["ok"], f"self-set verify failed: {rep_ss!r}")
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_toggle_fn([ss_b, ss_c]), (0,), runs=3)
        self.assertIn("<_SelfSet>", _fmt_val(ss_a))

        # 2. Rejected set candidate must roll back `_seen` before comparing later tuple fields.
        ta, tb = (-1,), (-2,)
        sx, sy = {ta, tb}, {tb, ta}
        self.assertNotEqual(next(iter(sx)), next(iter(sy)))
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_toggle_fn([(sx, next(iter(sx))), (sy, next(iter(sy)))]), (0,), runs=3)
        rep_rb = pkg_v16.verify(make_toggle_fn([(sx, ta), (sy, ta)]), (0,), runs=3)
        self.assertTrue(rep_rb["ok"], f"equal colliding-set second field failed: {rep_rb!r}")

        # 3. Exact-int set matching must beat O(n^2) list.remove on both same and reversed order.
        def list_remove_eq(s0: set[int], s1: set[int]) -> bool:
            remaining = list(s1)
            try:
                for item in s0:
                    remaining.remove(item)
            except ValueError:
                return False
            return True

        n_set = 4000
        for label, s_a, s_b in (
            ("same", set(range(n_set)), set(range(n_set))),
            ("rev", set(range(n_set)), set(reversed(range(n_set)))),
        ):
            with mock.patch.object(oracle_mod, "values_equal", wraps=oracle_mod.values_equal) as spy_eq:
                rep = pkg_v16.verify(make_toggle_fn([s_a, s_b]), (0,), runs=3)
            self.assertTrue(rep["ok"], f"{label}: {rep!r}")
            self.assertLessEqual(spy_eq.call_count, 3, f"{label}: calls={spy_eq.call_count}")
        # Self-calibrating check at n=20000 catches non-recursive O(n^2) list.remove scans.
        s_big_a, s_big_b = set(range(20000)), set(range(20000))
        t_fast_samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            fast_ok = oracle_mod.values_equal(s_big_a, s_big_b)
            self.assertTrue(fast_ok, f"values_equal rejected equal int sets (len={len(s_big_a)}): {fast_ok!r}")
            t_fast_samples.append(time.perf_counter() - t0)
        t_fast = sorted(t_fast_samples)[1]
        t0 = time.perf_counter()
        quad_ok = list_remove_eq(s_big_a, s_big_b)
        self.assertTrue(quad_ok, f"list_remove_eq rejected equal int sets (len={len(s_big_a)}): {quad_ok!r}")
        t_quad = time.perf_counter() - t0
        self.assertLess(
            t_fast * 5.0,
            t_quad,
            f"non-linear exact-int set (n=20000): fast={t_fast:.5f}s quad={t_quad:.5f}s",
        )

        # 4. Self-referential clear/add, custom subclasses, memoryview, and single-slot remember pass cleanly.
        cyc_arg: list[object] = []
        cyc_arg.append(cyc_arg)
        cyc_dict: dict[str, object] = {}
        cyc_dict["self"] = cyc_dict
        rep_cl_a = pkg_v16.verify(lambda a: a.clear(), (cyc_arg,), runs=3, thorough=True)
        self.assertTrue(rep_cl_a["ok"], f"cyclic list clear failed: {rep_cl_a!r}")
        rep_cl_d = pkg_v16.verify(lambda d: d.clear(), (cyc_dict,), runs=3, thorough=True)
        self.assertTrue(rep_cl_d["ok"], f"cyclic dict clear failed: {rep_cl_d!r}")
        rep_app = pkg_v16.verify(lambda a: a.append(a), ([],), runs=3, thorough=True)
        self.assertTrue(rep_app["ok"], f"self append failed: {rep_app!r}")
        last_slot: list[object] = [None]

        def remember_list(a: list[object]) -> None:
            last_slot[0] = a

        rep_rl = pkg_v16.verify(remember_list, ([],), runs=3, thorough=True)
        self.assertTrue(rep_rl["ok"], f"remember_list failed: {rep_rl!r}")
        last_slot[0] = None

        # Temporary memoryview(bytearray), attribute-hash tuple key dict, and transforming bytearray subclass.
        rep_mv = pkg_v16.verify(lambda a: memoryview(a), (bytearray(b"x"),), runs=3, thorough=True)
        self.assertTrue(rep_mv["ok"], f"memoryview verify failed: {rep_mv!r}")

        class _AttrKey(tuple):
            def __hash__(self) -> int:
                return self.h  # type: ignore[attr-defined]

        ak = _AttrKey((1,))
        ak.h = 1  # type: ignore[attr-defined]
        ak_dict = {ak: 2}
        rep_ak = pkg_v16.verify(lambda a: ak_dict, ([],), runs=3, thorough=True)
        self.assertTrue(rep_ak["ok"], f"attr-hash dict verify failed: {rep_ak!r}")

        class _BangBytes(bytearray):
            def __init__(self, data: bytes) -> None:
                super().__init__(data + b"!")

        bb_in = iter([b"x", b"x!", b"x!", b"x!"])
        with self.assertRaisesRegex(AssertionError, r"Differential mismatch \(val\)"):
            pkg_v16.verify(lambda a: _BangBytes(next(bb_in)), ([],), runs=3)

        # Shared list AND dict rows repeated N times stay linear (no repeated dict.items() enumeration).
        for row_name, row_obj in (
            ("list", [0] * 4000),
            ("dict", dict.fromkeys(range(4000), 0)),
        ):
            t_row0 = time.perf_counter()
            rep_row = pkg_v16.verify(lambda a, _r=row_obj: [_r] * len(a), ([0] * 4000,), runs=3, thorough=False)
            row_elapsed = time.perf_counter() - t_row0
            self.assertTrue(rep_row["ok"], f"shared {row_name} row verify failed: {rep_row!r}")
            self.assertLess(row_elapsed, 2.0, f"shared {row_name} row regressed to quadratic: {row_elapsed:.3f}s")

        # Exponentially shared DAG mismatch formatting stays bounded without exhausting memory.
        dag: list[object] = [0]
        for _ in range(28):
            dag = [dag, dag]
        dag_msg = oracle_mod.fmt_val(dag)
        self.assertLess(len(dag_msg), 4096, f"fmt_val expanded DAG: len={len(dag_msg)}")

        # Observe `pkg_v16.is_enabled()` inside target so removing `with disabled():` fails (`LUowE`).
        for mode in ("ret", "exc"):
            states: list[bool] = []
            pkg_v16.enable(warmup=1)

            def probe_enabled(_mode: str = mode, _st: list[bool] = states) -> int:
                _st.append(pkg_v16.is_enabled())
                if _mode == "exc":
                    raise ValueError("same")
                return 1

            with self.subTest(enabled_probe=mode):
                rep_en = pkg_v16.verify(probe_enabled, (), runs=3, thorough=True)
                self.assertTrue(rep_en["ok"], f"enabled probe ({mode}) failed: {rep_en!r}")
                self.assertEqual(states, [False, True, True, True, False, True], (mode, states))
                self.assertTrue(pkg_v16.is_enabled(), f"verify did not restore enabled state ({mode})")

        # Wrong mutation on any regular/disabled/resume call must fail even when exceptions match.
        for bad_call, expected_label in ((2, "run 0"), (3, "run 1"), (4, "run 2"), (5, "disabled"), (6, "resume")):
            for mode in ("ret", "exc"):
                m_calls = [0]

                def mut_at_step(a: list[float], _target: int = bad_call, _mode: str = mode) -> int:
                    m_calls[0] += 1
                    a[0] = -0.0 if m_calls[0] == _target else 0.0
                    if _mode == "exc":
                        raise ValueError("same")
                    return 1

                with self.subTest(bad_mut=bad_call, mode=mode):
                    with self.assertRaisesRegex(AssertionError, rf"Mutated arg\[0\].*{expected_label}"):
                        pkg_v16.verify(mut_at_step, ([1.0],), runs=3, thorough=True)

        # Nested subclass mutation diagnostics preserve exact element types in list & dict.
        class _SubI(int):
            pass

        lc = [0]

        def mut_list_sub(a: list[object]) -> None:
            lc[0] += 1
            a[0] = _SubI(1) if lc[0] == 2 else 1

        dc = [0]

        def mut_dict_sub(d: dict[str, object]) -> None:
            dc[0] += 1
            d["k"] = _SubI(1) if dc[0] == 2 else 1

        with self.assertRaisesRegex(AssertionError, r"Mutated arg\[0\].*run 0.*1<_SubI>.*1<int>"):
            pkg_v16.verify(mut_list_sub, ([0],), runs=3, thorough=True)
        with self.assertRaisesRegex(AssertionError, r"Mutated arg\[0\].*run 0.*1<_SubI>.*1<int>"):
            pkg_v16.verify(mut_dict_sub, ({"k": 0},), runs=3, thorough=True)

        # Scalar leak confined to resume (call 6) fails for both return and exception paths.
        for mode in ("ret", "exc"):
            sc_saved: list[object] = []

            def scalar_leak_resume(x: float, _mode: str = mode) -> float:
                sc_saved.append(x if len(sc_saved) == 5 else None)
                if _mode == "exc":
                    raise ValueError("same")
                return 0.0

            probe_f = float("1.234567")
            self.assertLess(sys.getrefcount(probe_f), 1 << 30, repr(probe_f))
            with self.subTest(scalar_resume_mode=mode):
                with self.assertRaisesRegex(AssertionError, "Refcount leak/underflow on arg\\[0\\]"):
                    pkg_v16.verify(scalar_leak_resume, (probe_f,), runs=3, thorough=True)
                sc_saved.clear()

        # Scalar-only and no-arg verify() keep full gc.collect() count independent of `runs` (incl. thorough).
        for s_args in ((), (1, 2)):
            for is_th in (False, True):
                counts_by_runs = []
                for n_runs in (3, 10):
                    with mock.patch.object(pkg_v16.gc, "collect", wraps=pkg_v16.gc.collect) as spy_gc:
                        rep_sc = pkg_v16.verify(lambda *xs: sum(xs), s_args, runs=n_runs, thorough=is_th)
                    self.assertTrue(rep_sc["ok"], f"scalar verify {s_args} runs={n_runs}: {rep_sc!r}")
                    counts_by_runs.append(spy_gc.call_count)
                self.assertEqual(
                    counts_by_runs,
                    [2, 2],
                    f"gc.collect scaled with runs for {s_args} thorough={is_th}: {counts_by_runs}",
                )

        # 5. `import v16` stays free of eager `v16._oracle` import.
        lazy_chk = subprocess.run(
            [sys.executable, "-c", "import sys, v16; assert 'v16._oracle' not in sys.modules, list(sys.modules)"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(lazy_chk.returncode, 0, f"v16 imported _oracle eagerly: {lazy_chk.stderr}")

        # 6. Package verifier checks must still pass when campaign selects `v16._v16` (no `.verify`).
        if os.environ.get("V16_MODULE") != "v16._v16":
            mod_chk = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import os, sys, unittest; "
                        "sys.path.insert(0, os.path.dirname(sys.argv[1])); "
                        "import test_diff_fuzzer as tdf; "
                        "assert not hasattr(tdf.v16, 'verify'), dir(tdf.v16); "
                        "res = unittest.TextTestRunner(verbosity=0).run("
                        "unittest.TestSuite(["
                        "tdf.DiffFuzzerTests('test_verify_oracle_and_tmpdir'), "
                        "tdf.DiffFuzzerTests('test_oracle_sharing_and_interrupt'), "
                        "tdf.DiffFuzzerTests('test_oracle_diff_sets_and_rollback')])); "
                        "raise SystemExit(0 if res.wasSuccessful() else 1)"
                    ),
                    __file__,
                ],
                env=dict(os.environ, V16_MODULE="v16._v16"),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                mod_chk.returncode,
                0,
                f"V16_MODULE=v16._v16 verifier check failed:\n{mod_chk.stdout}\n{mod_chk.stderr}",
            )

        # 6. `bisect_command()` rejects omitted/None/empty dir, /tmp, /private/tmp, and symlinks to them.
        sys_roots = ("/tmp", "/private/tmp")
        is_sys_tmp = lambda p: any(
            os.path.realpath(p) == r or os.path.realpath(p).startswith(r + os.sep) for r in sys_roots
        )
        orig_tmp = v16_debug.tempfile.TemporaryDirectory
        with v16_debug._scratch_tmpdir(prefix="v16_sched_tmp_") as base:
            link_tmp = os.path.join(base, "link_tmp")
            cache_dir = os.path.join(base, "cache")
            os.makedirs(cache_dir)
            os.symlink("/tmp", link_tmp)
            seen_dirs: list[tuple[object, str]] = []

            def spy_tmp(*args: Any, **kwargs: Any) -> Any:
                raw_dir = kwargs["dir"] if "dir" in kwargs else (args[2] if len(args) > 2 else None)
                td = orig_tmp(*args, **kwargs)
                seen_dirs.append((raw_dir, td.name))
                return td

            with (
                mock.patch.dict(os.environ, {"TMPDIR": link_tmp, "XDG_CACHE_HOME": cache_dir}, clear=False),
                mock.patch.object(v16_debug.tempfile, "TemporaryDirectory", side_effect=spy_tmp),
            ):
                res = v16_debug.bisect_command([sys.executable, "-c", "print('ok')"], warmup=2, timeout_sec=15.0)
            self.assertEqual(res["status"], "clean", res)
            self.assertTrue(
                seen_dirs
                and all(
                    isinstance(raw, str) and raw and not is_sys_tmp(raw) and not is_sys_tmp(actual)
                    for raw, actual in seen_dirs
                ),
                seen_dirs,
            )

    def test_oracle_sharing_and_interrupt(self) -> None:
        """Preserve wrapper sharing parity (return/exc) and propagate KeyboardInterrupt immediately."""
        import v16 as pkg_v16

        def make_seq(seq: list[Any]) -> Callable[..., Any]:
            idx = [0]

            def f(a: Any) -> Any:
                val = seq[min(idx[0], len(seq) - 1)]
                idx[0] += 1
                if isinstance(val, BaseException):
                    raise val
                return val

            return f

        # 1. Split/merge of ownership-bearing wrappers fails on return & exc.
        for kind in ("list", "bytearray", "tuple", "frozenset"):
            for mode in ("ret", "exc"):
                for case in ("split", "merge"):
                    calls = [0]

                    def wrapper_fn(
                        a: Any, _kind: str = kind, _mode: str = mode, _case: str = case
                    ) -> Any:
                        calls[0] += 1
                        if _kind == "list":
                            box: Any = [a]
                            other: Any = [a]
                        elif _kind == "bytearray":
                            box = bytearray(b"xy")
                            other = box.copy()
                        elif _kind == "frozenset":
                            box = frozenset([a])
                            other = frozenset([a])
                        else:
                            box = (a,)
                            other = (a,)
                        if _case == "split":
                            pair = (box, box) if calls[0] == 1 else (box, other)
                        else:
                            pair = (box, other) if calls[0] == 1 else (box, box)
                        if _mode == "exc":
                            raise ValueError(*pair)
                        return pair

                    with self.subTest(wrapper_kind=kind, wrapper_mode=mode, case=case):
                        arg = int("10" * 30) + 7 if kind == "frozenset" else [1]
                        with self.assertRaisesRegex(AssertionError, r"Differential mismatch"):
                            pkg_v16.verify(wrapper_fn, (arg,), runs=3)

        # Matching shared, separate, and cyclic wrappers pass.
        def shared_ret(a: Any) -> Any:
            box = [a]
            return (box, box)

        def separate_ret(a: Any) -> Any:
            return ([a], [a])

        def cyclic_ret(a: Any) -> Any:
            box: list[Any] = [a]
            box.append(box)
            return (box, box)

        def shared_ba(_a: Any) -> Any:
            b = bytearray(b"xy")
            return (b, b)

        def separate_ba(_a: Any) -> Any:
            return (bytearray(b"xy"), bytearray(b"xy"))

        def shared_fs(a: Any) -> Any:
            fs = frozenset([a])
            return (fs, fs)

        def separate_fs(a: Any) -> Any:
            return (frozenset([a]), frozenset([a]))

        for ok_fn in (shared_ret, separate_ret, cyclic_ret, shared_ba, separate_ba):
            rep = pkg_v16.verify(ok_fn, ([1],), runs=3)
            self.assertTrue(rep["ok"], f"{ok_fn.__name__} failed: {rep!r}")
        heap_int = int("10" * 30) + 7
        for ok_fs in (shared_fs, separate_fs):
            rep = pkg_v16.verify(ok_fs, (heap_int,), runs=3)
            self.assertTrue(rep["ok"], f"{ok_fs.__name__} failed: {rep!r}")

        # 2. KeyboardInterrupt propagates immediately from stock (call 1) or checked (call 2) call.
        for raise_at in (1, 2):
            for initial_enabled in (True, False):
                if initial_enabled:
                    pkg_v16.enable(warmup=1)
                else:
                    pkg_v16.disable()
                seen_calls = [0]

                def kb_fn(x: int, _at: int = raise_at) -> int:
                    seen_calls[0] += 1
                    if seen_calls[0] == _at:
                        raise KeyboardInterrupt("stop")
                    return x

                with self.subTest(kb_at=raise_at, enabled=initial_enabled):
                    with self.assertRaises(KeyboardInterrupt):
                        pkg_v16.verify(kb_fn, (1,), runs=3)
                    self.assertEqual(seen_calls[0], raise_at, f"target restarted after Ctrl-C: {seen_calls[0]}")
                    self.assertIs(pkg_v16.is_enabled(), initial_enabled, "verify failed to restore enabled state")
        pkg_v16.enable(warmup=1)
        rep_exc = pkg_v16.verify(make_seq([ValueError("ok"), ValueError("ok")]), (0,), runs=3)
        self.assertTrue(rep_exc["ok"], f"matching ValueError failed: {rep_exc!r}")

    def test_oracle_diff_sets_and_rollback(self) -> None:
        """Scheduled coverage for late diff paths, set/float-set scaling, rollback, cycles, and lazy import."""
        import subprocess
        import v16 as pkg_v16
        import v16._oracle as oracle_mod

        def make_seq(seq: list[Any]) -> Callable[..., Any]:
            idx = [0]

            def f(x: Any) -> Any:
                val = seq[min(idx[0], len(seq) - 1)]
                idx[0] += 1
                if isinstance(val, BaseException):
                    raise val
                return val

            return f

        # 1. Late diff at index 63 identifies $[63] and exact 0 vs 1 leaves (return & mutation).
        with self.assertRaisesRegex(AssertionError, r"\$\[63\].*0<int>.*1<int>"):
            pkg_v16.verify(make_seq([[0] * 64, [0] * 63 + [1]]), (0,), runs=3)
        mc = [0]

        def late_mut(xs: list[int]) -> int:
            mc[0] += 1
            if mc[0] == 2:
                xs[63] = 1
            return 1

        with self.assertRaisesRegex(AssertionError, r"arg\[0\]\[63\].*1<int>.*0<int>"):
            pkg_v16.verify(late_mut, ([0] * 64,), runs=3, thorough=True)

        # 2. Repeated set/frozenset rows stay linear; late diff after repeated list/dict rows stays linear.
        for s_name, row_obj, bad_obj in (
            ("set", set(range(4000)), set(range(3999)) | {99999}),
            ("frozenset", frozenset(range(4000)), frozenset(range(3999)) | {99999}),
        ):
            t0 = time.perf_counter()
            rep_s = pkg_v16.verify(lambda a, _r=row_obj: [_r] * len(a), ([0] * 4000,), runs=3, thorough=False)
            elapsed = time.perf_counter() - t0
            self.assertTrue(rep_s["ok"], f"repeated {s_name} row failed: {rep_s!r}")
            self.assertLess(elapsed, 2.0, f"repeated {s_name} row regressed to quadratic: {elapsed:.3f}s")
            with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
                pkg_v16.verify(make_seq([[row_obj], [bad_obj]]), (0,), runs=3)

        late_row = [0] * 4000
        t_late = time.perf_counter()
        with self.assertRaisesRegex(AssertionError, r"\$\[4000\].*0\.0<float:0000000000000000>.*-0\.0<float:8000000000000000>"):
            pkg_v16.verify(make_seq([[late_row] * 4000 + [0.0], [late_row] * 4000 + [-0.0]]), (0,), runs=3)
        self.assertLess(time.perf_counter() - t_late, 2.0, "late diff after shared rows regressed to quadratic")

        # 2b. Set diff past formatting budget identifies exact missing and extra typed members.
        for cls in (set, frozenset):
            s64_a = cls(range(64))
            s64_b = cls(range(63)) | cls([64])
            with self.assertRaisesRegex(AssertionError, r"missing=\[63<int>\].*extra=\[64<int>\]"):
                pkg_v16.verify(make_seq([s64_a, s64_b]), (0,), runs=3)

        # 3. Exact float/None/complex set/frozenset equality (including mixed w/ tuple) is linear.
        for cls in (set, frozenset):
            f_a = cls(float(i) for i in range(20000)) | cls([None, complex(1.0, 2.0)])
            f_b = cls(float(i) for i in range(20000)) | cls([None, complex(1.0, 2.0)])
            self.assertIn(complex(1.0, 2.0), f_a, f"{cls.__name__} dropped complex member")
            self.assertTrue(
                any(type(x) is complex for x in f_a),
                f"{cls.__name__} deduplicated complex into float",
            )
            t0 = time.perf_counter()
            self.assertTrue(oracle_mod.values_equal(f_a, f_b), f"equal {cls.__name__} mixed scalar set rejected")
            self.assertLess(time.perf_counter() - t0, 1.0, f"mixed scalar {cls.__name__} regressed to quadratic")
            c_a = cls(complex(float(i), 1.0) for i in range(10000))
            c_b = cls(complex(float(i), 1.0) for i in range(10000))
            t_c = time.perf_counter()
            self.assertTrue(oracle_mod.values_equal(c_a, c_b), f"equal {cls.__name__} complex set rejected")
            self.assertLess(time.perf_counter() - t_c, 1.0, f"complex {cls.__name__} regressed to quadratic")
            mixed_a = cls(float(i) for i in range(20000)) | cls([(1,)])
            mixed_b = cls(float(i) for i in range(20000)) | cls([(1,)])
            mixed_bad_tup = cls(float(i) for i in range(20000)) | cls([(2,)])
            mixed_bad_zero = cls(float(i) for i in range(1, 20000)) | cls([-0.0, (1,)])
            t_m = time.perf_counter()
            self.assertTrue(oracle_mod.values_equal(mixed_a, mixed_b), f"mixed {cls.__name__} w/ tuple rejected")
            self.assertLess(time.perf_counter() - t_m, 1.0, f"mixed {cls.__name__} w/ tuple regressed to quadratic")
            self.assertFalse(oracle_mod.values_equal(mixed_a, mixed_bad_tup), f"mixed {cls.__name__} ignored tuple change")
            self.assertFalse(oracle_mod.values_equal(mixed_a, mixed_bad_zero), f"mixed {cls.__name__} ignored -0.0")
            self.assertFalse(oracle_mod.values_equal(cls([0.0]), cls([-0.0])), f"{cls.__name__} conflated -0.0/0.0")
            self.assertFalse(
                oracle_mod.values_equal(cls([complex(1.0, 0.0)]), cls([complex(1.0, -0.0)])),
                f"{cls.__name__} conflated complex -0.0/+0.0",
            )
            self.assertFalse(
                oracle_mod.values_equal(cls([None, 1]), cls([0, 1])),
                f"{cls.__name__} conflated None/0",
            )
            self.assertFalse(
                oracle_mod.values_equal(cls([None]), cls([0])),
                f"{cls.__name__} conflated singleton None/0",
            )
            n1, n2, n3, n4 = float("nan"), float("nan"), float("nan"), float("nan")
            self.assertTrue(oracle_mod.values_equal(cls([n1, n2]), cls([n3, n4])), f"{cls.__name__} matching NaNs failed")
            self.assertFalse(oracle_mod.values_equal(cls([n1]), cls([n3, n4])), f"{cls.__name__} NaN multiplicity ignored")

        # 3b. Formatting a set mismatch must not invoke unrelated cross-key __eq__.
        cross_eq_calls: list[tuple[str, str]] = []

        class _StrictKey:
            def __init__(self, name: str, h: int) -> None:
                self.name = name
                self._h = h

            def __hash__(self) -> int:
                return self._h

            def __eq__(self, other: object) -> bool:
                if self is other:
                    return True
                if isinstance(other, _StrictKey):
                    cross_eq_calls.append((self.name, other.name))
                    raise ValueError(f"unexpected cross-key eq: {self.name} vs {other.name}")
                return False

            def __repr__(self) -> str:
                return f"Key({self.name})"

        ka, kb = _StrictKey("a", 1), _StrictKey("b", 0)
        for cls in (set, frozenset):
            cross_eq_calls.clear()
            with self.assertRaisesRegex(AssertionError, r"missing=\[2<int>\].*extra=\[Key\(b\)<_StrictKey>\]"):
                pkg_v16.verify(make_seq([cls([ka, 2]), cls([kb, ka])]), (0,), runs=3)
            self.assertEqual(cross_eq_calls, [], f"{cls.__name__} invoked cross-key __eq__: {cross_eq_calls!r}")

        # 4. Colliding set candidate rollback (immutable & mutable) and same-object reversed order.
        ta, tb = (-1,), (-2,)
        sx, sy = {ta, tb}, {tb, ta}
        self.assertNotEqual(next(iter(sx)), next(iter(sy)), "collision setup failed to invert set order")
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_seq([(sx, next(iter(sx))), (sy, next(iter(sy)))]), (0,), runs=3)
        rep_sx = pkg_v16.verify(make_seq([(sx, ta), (sy, ta)]), (0,), runs=3)
        self.assertTrue(rep_sx["ok"], f"matching tuple after colliding set failed: {rep_sx!r}")

        class _ColList(list):
            def __hash__(self) -> int:
                return 1

            def __eq__(self, other: object) -> bool:
                return self is other

        mx1, mx2 = _ColList([1]), _ColList([2])
        my1, my2 = _ColList([2]), _ColList([1])
        self.assertTrue(
            oracle_mod.values_equal(({mx1, mx2}, mx1), ({my1, my2}, my2)),
            "colliding mutable set rollback failed to recover matching correspondence",
        )
        for sy_m in ({my1, my2}, {my2, my1}):
            self.assertFalse(
                oracle_mod.values_equal(({mx1, mx2}, mx1), (sy_m, my1)),
                "colliding mutable set accepted previously rejected pair",
            )
        self.assertFalse(
            oracle_mod.values_equal({mx1, mx2}, {_ColList([1]), _ColList([3])}),
            "colliding mutable set accepted changed member",
        )
        bx, by, bz = _ColList([1]), _ColList([1]), _ColList([1])
        a1, a2, b1, b2 = _ColList([1]), _ColList([1]), _ColList([1]), _ColList([1])
        for cls in (set, frozenset):
            self.assertTrue(
                oracle_mod.values_equal((cls([bx, by]), bx), (cls([by, bx]), bx)),
                f"reversed identical {cls.__name__} rejected same shared reference",
            )
            self.assertTrue(
                oracle_mod.values_equal((cls([bx, by]), bx), (cls([by, bx]), by)),
                f"reversed identical {cls.__name__} rejected isomorphic swapped reference",
            )
            self.assertTrue(
                oracle_mod.values_equal((cls([a1, a2]), a1), (cls([b2, b1]), b1)),
                f"ambiguous fresh {cls.__name__} failed whole-observation consistency",
            )
            self.assertFalse(
                oracle_mod.values_equal((cls([bx, by]), bx), (cls([by, bx]), bz)),
                f"reversed {cls.__name__} accepted unrelated third box",
            )

        # 5. Distinct cyclic containers (list, dict, self-set) and lazy `import v16` without `_oracle`.
        def make_cyc(val: int) -> list[object]:
            xs: list[object] = []
            xs.append(xs)
            xs.append(val)
            return xs

        def make_cyc_dict(val: int) -> dict[str, object]:
            d: dict[str, object] = {}
            d["self"] = d
            d["k"] = val
            return d

        class _SelfSet(set):
            def __hash__(self) -> int:
                return 0

        ss_a = _SelfSet()
        ss_a.add(ss_a)
        ss_b = _SelfSet()
        ss_b.add(ss_b)
        ss_b.add(1)
        ss_c = _SelfSet()
        ss_c.add(ss_c)
        ss_c.add(2)

        self.assertTrue(pkg_v16.verify(lambda: make_cyc(1), (), runs=3)["ok"])
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_seq([make_cyc(1), make_cyc(2)]), (0,), runs=3)
        self.assertTrue(pkg_v16.verify(lambda: make_cyc_dict(1), (), runs=3)["ok"])
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_seq([make_cyc_dict(1), make_cyc_dict(2)]), (0,), runs=3)
        self.assertTrue(pkg_v16.verify(lambda: ss_a, (), runs=3)["ok"])
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_seq([ss_b, ss_c]), (0,), runs=3)

        # 6. Flat 1000-element list of distinct int sets stays non-recursive; trailing diff caught.
        rep_1k = pkg_v16.verify(lambda: [{i} for i in range(1000)], (), runs=3)
        self.assertTrue(rep_1k["ok"], f"1000 singleton sets failed: {rep_1k!r}")
        with self.assertRaisesRegex(AssertionError, r"\$\[999\]"):
            pkg_v16.verify(
                make_seq([[{i} for i in range(1000)], [{i} for i in range(999)] + [{9999}]]),
                (0,),
                runs=3,
            )

        # 7. Trailing scalar mismatch after 12 equivalent frozenset({NaN}) members avoids 12! search.
        def make_nan_fs_set() -> set[frozenset[float]]:
            return {frozenset([float("nan")]) for _ in range(12)}

        t_nan = time.perf_counter()
        self.assertFalse(
            oracle_mod.values_equal((make_nan_fs_set(), 0), (make_nan_fs_set(), 1)),
            "trailing scalar diff after 12 NaN frozensets accepted",
        )
        self.assertLess(time.perf_counter() - t_nan, 1.0, "12 NaN frozensets hit factorial search")
        # Alternate pairing remains accepted when trailing field references a member.
        ns_a = [frozenset([float("nan")]) for _ in range(4)]
        ns_b = [frozenset([float("nan")]) for _ in range(4)]
        self.assertTrue(
            oracle_mod.values_equal((set(ns_a), ns_a[0]), (set(ns_b), ns_b[-1])),
            "valid alternate pairing for NaN frozenset member rejected",
        )

        # 8. Identical opaque Decimal('NaN') inside fresh lists passes; distinct NaNs fail.
        import decimal

        d_nan = decimal.Decimal("NaN")
        self.assertTrue(pkg_v16.verify(lambda: [d_nan], (), runs=3)["ok"])
        with self.assertRaisesRegex(AssertionError, "Differential mismatch"):
            pkg_v16.verify(make_seq([[decimal.Decimal("NaN")], [decimal.Decimal("NaN")]]), (0,), runs=3)

        # 9. Single-slot latest-arg retention of a heap float matches stock (no false leak).
        heap_slot: list[object] = [None]

        def save_latest_float(x: float) -> int:
            heap_slot[0] = x
            return 0

        heap_f = float("9.87654321")
        self.assertTrue(pkg_v16.verify(save_latest_float, (heap_f,), runs=3, thorough=True)["ok"])
        heap_slot.clear()
        lazy_chk = subprocess.run(
            [sys.executable, "-c", "import sys, v16; assert 'v16._oracle' not in sys.modules, list(sys.modules)"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(lazy_chk.returncode, 0, f"v16 imported _oracle eagerly: {lazy_chk.stderr}")


def main() -> int:
    parser = argparse.ArgumentParser(description="V16 Differential Python 3.15 AST Fuzzer")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("V16_FUZZ_SEED", str(DEFAULT_SEED))))
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--chunk-size", type=int, default=0)
    parser.add_argument("--max-failures", type=int, default=DEFAULT_MAX_FAILURES)
    parser.add_argument("--time-budget", type=float, default=_env_float("V16_FUZZ_TIME_BUDGET"))
    parser.add_argument("--profiles", type=str, default=DEFAULT_PROFILES, help="scalar, dynamic, container, stateful, all, or comma-separated")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--case", type=int, default=None, help="Run and shrink a single case index")
    replay.add_argument("--feedback-steps", type=int, help="Replay an isolated feedback prefix and shrink a mismatch")
    parser.add_argument("--dedup", action="store_true", help="Deduplicate failures by normalized shrunk AST signature")
    parser.add_argument("--json-out", type=str, default=None, help="Write JSON campaign summary to path")
    parser.add_argument("--verbose", action="store_true")
    args, _ = parser.parse_known_args()
    prof_t = _parse_profiles(args.profiles)
    if args.feedback_steps is not None:
        deadline = time.monotonic() + args.time_budget if args.time_budget and args.time_budget > 0 else None
        feedback = _isolated_feedback(args.seed, args.feedback_steps, prof_t, deadline)
        if args.json_out:
            _write_json(args.json_out, feedback)
        print(json.dumps(feedback, indent=2))
        return int(feedback["timed_out"] or bool(feedback["failure_records"]))
    if args.case is not None:
        res = run_single_case(args.seed, args.case, prof_t)
        _print_summary(res)
        if res["failures"]:
            print("\n\n".join(res["failures"]))
        if args.json_out:
            _write_json(args.json_out, res)
        return 0 if not res["failures"] else 1
    os.environ["V16_FUZZ_SEED"], os.environ["V16_FUZZ_COUNT"] = str(args.seed), str(args.count)
    os.environ["V16_FUZZ_WORKERS"], os.environ["V16_FUZZ_CHUNK_SIZE"] = str(args.workers), str(args.chunk_size)
    os.environ["V16_FUZZ_MAX_FAILURES"], os.environ["V16_FUZZ_DEDUP"] = str(args.max_failures), ("1" if args.dedup else "0")
    os.environ["V16_FUZZ_PROFILES"] = ",".join(prof_t)
    if args.time_budget is not None:
        os.environ["V16_FUZZ_TIME_BUDGET"] = str(args.time_budget)
    else:
        os.environ.pop("V16_FUZZ_TIME_BUDGET", None)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DiffFuzzerTests)
    ok = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite).wasSuccessful()
    if args.json_out and _LAST_RESULT is not None:
        _write_json(args.json_out, _LAST_RESULT)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
