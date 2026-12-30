# SPDX-License-Identifier: MIT
"""Engine 1: Zero-dependency differential Python 3.15 AST fuzzer with delta-shrinking.

Compares `v16.enable(warmup=1)` bit-for-bit against Stock CPython (`v16.disabled()`)
on randomized terminating Python AST functions with boundary inputs and global shadowing.
"""

from __future__ import annotations

import argparse, ast, copy, math, os, random, struct, sys, time, types, unittest
from typing import Any

import v16

DEFAULT_SEED = 0x516F022
DEFAULT_COUNT = int(os.environ.get("V16_FUZZ_COUNT", "100"))
MIN_COMPILED_PCT = 60.0

INT_BOUNDARY = (0, -1, 1, 2, -2, 7, 31, 63, (1 << 53) + 1, (1 << 62) - 1, -(1 << 63), 1 << 63)
FLOAT_BOUNDARY = (-0.0, 0.0, 1.0, -1.0, 0.5, -2.5, float(1 << 53), float("nan"), float("inf"), -float("inf"))
BOOL_BOUNDARY = (True, False)
MATH_UNARY = ("sqrt", "sqrt", "sqrt", "sin", "sin", "sin", "cos", "cos", "cos", "fabs", "fabs", "fabs", "floor", "ceil")
INT_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)
FLOAT_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
CMP_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def _float_bits(x: float) -> str:
    return "nan" if math.isnan(x) else struct.pack("!d", x).hex()


def _values_equal(exp: Any, got: Any) -> bool:
    if type(exp) is not type(got):
        return False
    if isinstance(exp, float):
        return (math.isnan(exp) and math.isnan(got)) or struct.pack("!d", exp) == struct.pack("!d", got)
    if isinstance(exp, (tuple, list)):
        return len(exp) == len(got) and all(_values_equal(a, b) for a, b in zip(exp, got))
    return exp == got


def _fmt_val(v: Any) -> str:
    if isinstance(v, float):
        return f"{v!r}<float:{_float_bits(v)}>"
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt_val(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    return f"{v!r}<{type(v).__name__}>"


def _make_shadow(name: str) -> Any:
    if name == "range":
        return lambda *a: [i + 1 for i in range(min(len(range(*a)), 4))]
    if name == "abs":
        return lambda x: (x * 2) if isinstance(x, (int, float)) else 0
    return types.SimpleNamespace(
        sqrt=lambda x: 0.25, sin=lambda x: 0.5, cos=lambda x: -0.5,
        floor=lambda x: 1, ceil=lambda x: 2, fabs=lambda x: 3.0, hypot=lambda x, y: 4.0,
    )


def _refcounts(objs: tuple[Any, ...]) -> list[int]:
    return [sys.getrefcount(o) for o in objs]


def _run_seq(fn: Any, ns: dict[str, Any], calls: list[tuple[str, tuple[Any, ...]]], shadow: str | None) -> tuple[list[tuple[str, Any]], list[tuple[str, int, int]], dict[str, Any] | None]:
    outcomes, leaks, info, shadowed = [], [], None, False
    for phase, args in calls:
        if phase == "shadow" and not shadowed and shadow:
            ns[shadow], shadowed = _make_shadow(shadow), True
        arg_rc0, fn_rc0 = _refcounts(args), sys.getrefcount(fn)
        for i in range(4 if phase == "primary" else 2):
            try:
                res = fn(*args)
                outcomes.append((phase, ("val", res)))
                del res
            except BaseException as exc:
                outcomes.append((phase, ("exc", type(exc))))
            if i == 0 and phase == "primary":
                fn_rc0 = sys.getrefcount(fn)
        if phase == "primary" and info is None and v16.is_enabled():
            info = v16.inspect(fn)
        for idx, (r0, r1) in enumerate(zip(arg_rc0, _refcounts(args))):
            if r0 != r1:
                leaks.append((f"{phase}.arg[{idx}]", r0, r1))
        if (fn_rc1 := sys.getrefcount(fn)) != fn_rc0:
            leaks.append((f"{phase}.fn", fn_rc0, fn_rc1))
    return outcomes, leaks, info


def _compare_runs(exp_out: list[tuple[str, Any]], got_out: list[tuple[str, Any]], got_leaks: list[tuple[str, int, int]], exp_leaks: list[tuple[str, int, int]]) -> tuple[str, str] | None:
    for idx, ((ep, (ek, ev)), (_, (gk, gv))) in enumerate(zip(exp_out, got_out)):
        if ek != gk:
            es = _fmt_val(ev) if ek == "val" else f"EXC({ev.__name__})"
            gs = _fmt_val(gv) if gk == "val" else f"EXC({gv.__name__})"
            return ("kind", f"call#{idx}[{ep}] expected={es} got={gs}")
        if ek == "val" and not _values_equal(ev, gv):
            return ("val", f"call#{idx}[{ep}] expected={_fmt_val(ev)} got={_fmt_val(gv)}")
        if ek == "exc" and ev is not gv:
            return ("exc", f"call#{idx}[{ep}] expected=EXC({ev.__name__}) got=EXC({gv.__name__})")
    if got_leaks and not exp_leaks:
        return ("rc", f"refcount drift under v16: {got_leaks[0]}")
    return None


def _compile_fn(fn_node: ast.FunctionDef, under_jit: bool) -> tuple[Any, dict[str, Any]]:
    mod = ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(fn_node)], type_ignores=[]))
    code, ns = compile(mod, "<diff_fuzz>", "exec"), {"math": math}
    if under_jit:
        exec(code, ns)
    else:
        with v16.disabled():
            exec(code, ns)
    return ns[fn_node.name], ns


def _eval_case(fn_node: ast.FunctionDef, calls: list[tuple[str, tuple[Any, ...]]], shadow: str | None) -> tuple[tuple[str, str] | None, dict[str, Any] | None]:
    with v16.disabled():
        ref_fn, ref_ns = _compile_fn(fn_node, under_jit=False)
        exp_out, exp_leaks, _ = _run_seq(ref_fn, ref_ns, calls, shadow)
    jit_fn, jit_ns = _compile_fn(fn_node, under_jit=True)
    got_out, got_leaks, info = _run_seq(jit_fn, jit_ns, calls, shadow)
    return _compare_runs(exp_out, got_out, got_leaks, exp_leaks), info


class _AstGen:
    def __init__(self, seed: int) -> None:
        self.rng, self.seq = random.Random(seed), 0

    def _id(self, p: str) -> str:
        self.seq += 1
        return f"{p}_{''.join(self.rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(3))}{self.seq}"

    def _name(self, nid: str, load: bool = True) -> ast.Name:
        return ast.Name(id=nid, ctx=ast.Load() if load else ast.Store())

    def _call(self, fn: str | ast.expr, args: list[ast.expr]) -> ast.Call:
        return ast.Call(func=self._name(fn) if isinstance(fn, str) else fn, args=args, keywords=[])

    def _const(self, profile: str, small: bool = False) -> ast.expr:
        if profile == "float":
            pool = (0.5, 1.0, -1.0, 2.5, -3.25) if small else FLOAT_BOUNDARY[:7] + (3.5, -0.25)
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
                return self._call(self.rng.choice(("abs", "int")), [arg])
            if self.rng.random() < 0.65:
                if self.rng.random() < 0.25:
                    return self._call(ast.Attribute(value=self._name("math"), attr="hypot", ctx=ast.Load()), [arg, self._expr(pool, profile, depth - 1, in_loop)])
                mfn = self.rng.choice(MATH_UNARY)
                arg = self._call("abs", [arg]) if (mfn == "sqrt" and profile == "float") else arg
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
            return tuple(self.rng.choice(FLOAT_BOUNDARY) if nasty else self.rng.choice((-3.5, -1.25, -0.5, 0.5, 1.25, 2.5, 4.75, float(1 << 53))) for _ in range(n))
        return tuple(self.rng.choice(INT_BOUNDARY + FLOAT_BOUNDARY + BOOL_BOUNDARY) if nasty else self.rng.choice((-3, 2, 5, -1.5, 2.5, True, False)) for _ in range(n))

    def generate(self) -> tuple[ast.FunctionDef, list[tuple[str, tuple[Any, ...]]], str | None, str]:
        p = self.rng.random()
        profile = "int" if p < 0.45 else ("float" if p < 0.90 else "mixed")
        fn_name, arg_names, locals_pool = self._id("f"), [self._id("a") for _ in range(self.rng.randint(1, 6))], [self._id("v") for _ in range(self.rng.randint(1, 3))]
        body: list[ast.stmt] = [ast.Assign(targets=[self._name(v, False)], value=self._expr(arg_names, profile, 1, False)) for v in locals_pool]
        all_vars = arg_names + locals_pool
        depth = 1 if self.rng.random() < 0.55 else 2
        body.extend(self._stmts(all_vars, all_vars, profile, depth=depth, in_loop=False, count=self.rng.randint(1, 3)))
        ret: ast.expr = ast.Tuple(elts=[self._name(x) for x in self.rng.sample(all_vars, 2)], ctx=ast.Load()) if (self.rng.random() < 0.25 and len(all_vars) >= 2) else self._name(self.rng.choice(all_vars))
        body.append(ast.Return(value=ret))
        fn = ast.FunctionDef(name=fn_name, args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=a) for a in arg_names], kwonlyargs=[], kw_defaults=[], defaults=[]), body=body, decorator_list=[], returns=None, type_comment=None)
        primary, nasty = self._make_args(len(arg_names), profile, False), self._make_args(len(arg_names), profile, True)
        calls = [("primary", primary), ("nasty", nasty)]
        used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} & {"range", "math", "abs"}
        shadow = self.rng.choice(sorted(used)) if (used and self.rng.random() < 0.22) else None
        if shadow:
            calls.append(("shadow", primary))
        return fn, calls, shadow, profile


def _shrink_ast(fn_node: ast.FunctionDef, calls: list[tuple[str, tuple[Any, ...]]], shadow: str | None, eval_fn: Any, orig_kind: str) -> tuple[ast.FunctionDef, list[tuple[str, tuple[Any, ...]]], str | None, str]:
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

    def _drop_step(node: ast.AST) -> bool:
        nonlocal best_msg
        for attr in ("body", "orelse"):
            stmts = getattr(node, attr, None)
            if not isinstance(stmts, list):
                continue
            for i in range(len(stmts) - 1, -1, -1):
                orig = stmts[i]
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


def run_fuzz_campaign(seed: int = DEFAULT_SEED, count: int = DEFAULT_COUNT) -> dict[str, Any]:
    v16.enable(warmup=1)
    gen, compiled, failures, t0 = _AstGen(seed), 0, [], time.monotonic()
    for idx in range(count):
        fn_node, calls, shadow, profile = gen.generate()
        mismatch, info = _eval_case(fn_node, calls, shadow)
        if info and info.get("compiled") is True and info.get("native_ok_returns", 0) > 0:
            compiled += 1
        if mismatch is not None:
            shrunk, s_calls, s_sh, s_msg = _shrink_ast(fn_node, calls, shadow, _eval_case, mismatch[0])
            snap = {k: info.get(k) for k in ("compiled", "native_ok_returns", "deopt_exits", "stock_fallbacks")} if info else None
            failures.append(f"CASE #{idx} (seed={seed}, profile={profile}, kind={mismatch[0]}, shadow={s_sh})\n  detail:  {s_msg or mismatch[1]}\n  calls:   {[(p, [_fmt_val(x) for x in a]) for p, a in s_calls]}\n  inspect: {snap}\n  shrunk:\n{ast.unparse(ast.fix_missing_locations(shrunk))}")
            if len(failures) >= 5:
                break
    return {"seed": seed, "count": count, "compiled": compiled, "compiled_pct": (100.0 * compiled / count) if count else 0.0, "elapsed_s": time.monotonic() - t0, "failures": failures}


class DiffFuzzerTests(unittest.TestCase):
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

    def test_differential_fuzz_campaign(self) -> None:
        res = run_fuzz_campaign(int(os.environ.get("V16_FUZZ_SEED", str(DEFAULT_SEED))), int(os.environ.get("V16_FUZZ_COUNT", str(DEFAULT_COUNT))))
        print(f"[diff_fuzzer] seed={res['seed']} count={res['count']} compiled={res['compiled']} ({res['compiled_pct']:.1f}%) elapsed={res['elapsed_s']:.2f}s failures={len(res['failures'])}")
        self.assertFalse(res["failures"], "Differential fuzzer caught mismatch(es):\n\n" + "\n\n".join(res["failures"]))
        self.assertGreaterEqual(res["compiled_pct"], MIN_COMPILED_PCT, f"Native compile rate {res['compiled_pct']:.1f}% < {MIN_COMPILED_PCT}%")


def main() -> int:
    parser = argparse.ArgumentParser(description="V16 Differential Python 3.15 AST Fuzzer")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--verbose", action="store_true")
    args, _ = parser.parse_known_args()
    os.environ["V16_FUZZ_SEED"], os.environ["V16_FUZZ_COUNT"] = str(args.seed), str(args.count)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DiffFuzzerTests)
    return 0 if unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
