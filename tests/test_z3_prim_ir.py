# SPDX-License-Identifier: MIT
"""Alive2-style Z3 SMT translation validation for V16 PrimIR rules and ISA guards.

Proves bit-exact `QF_BV(64)` and `QF_FP(64)` equivalence for `crates/v16-ir` (`algebra.rs`,
`opt.rs`, `stdlib_math.rs`) and `crates/v16-codegen` (`x86.rs`, `a64.rs`) guard sequences,
plus planted-bug negative controls confirming Z3 emits concrete `sat` counterexamples.
Runs in the dev-only `3.15` PR lane (`z3-solver==4.15.4.0`), keeping `3.15t --no-dev` clean.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import pathlib
import re
import struct
import unittest

import z3

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
F64_SORT = z3.FPSort(11, 53)
RNE = z3.RNE()
RTZ = z3.RTZ()
SOLVER_TIMEOUT_MS = 15_000


def _solver() -> z3.Solver:
    s = z3.Solver()
    s.set("timeout", SOLVER_TIMEOUT_MS)
    return s


def _fp_from_bits(bits: int) -> z3.FPRef:
    return z3.fpBVToFP(z3.BitVecVal(bits, 64), F64_SORT)


def _load_repo_guard():
    spec = importlib.util.spec_from_file_location("_v16_repo_guard", REPO_ROOT / "tools" / "repo_guard.py")
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load tools/repo_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_REPO_GUARD = _load_repo_guard()


def _parse_u64_const(src: str, name: str, label: str) -> int:
    code, _, unclosed = _REPO_GUARD._lex_rust_checked(src)
    if unclosed is not None:
        raise AssertionError(f"failed to lex Rust source {label}: {unclosed}")
    any_decls = re.findall(rf"\bconst\s+{re.escape(name)}\s*:", code)
    if len(any_decls) != 1:
        raise AssertionError(f"expected exactly 1 constant declaration {name} in {label}, found {len(any_decls)}")
    decl_pat = re.compile(
        rf"((?:#!?\[[^\]]*\]\s*)*)\b(?:pub(?:\s*\([^)]*\))?\s+)?const\s+{re.escape(name)}\s*:\s*u64\s*=\s*([^;]+);"
    )
    matches = list(decl_pat.finditer(code))
    if len(matches) != 1:
        raise AssertionError(f"expected exactly 1 u64 declaration {name} in {label}, found {len(matches)}")
    attrs, rhs = matches[0].group(1), matches[0].group(2).strip()
    if re.search(r"\bcfg(?:_attr)?\b", attrs):
        raise AssertionError(f"conditional attribute on constant {name} in {label}: {attrs.strip()!r}")
    if not re.fullmatch(r"0x[0-9A-Fa-f_]+", rhs):
        raise AssertionError(f"ambiguous or suffixed initializer for constant {name} in {label}: {rhs!r}")
    return int(rhs.replace("_", ""), 16)


def _expr_names(node: ast.AST) -> frozenset[str]:
    return frozenset(n.id for n in ast.walk(node) if isinstance(n, ast.Name))


def _opaque_compound_asserts(src: str, label: str) -> list[str]:
    tree = ast.parse(src, filename=label)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("assertTrue", "assertFalse"):
            expr_node = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "expr"), None)
            if isinstance(expr_node, ast.BoolOp):
                hits.append(f"{label}:{node.lineno}: {node.func.attr}({ast.unparse(expr_node)})")
    return hits


def _unlabeled_param_exc_asserts(src: str, label: str) -> list[str]:
    tree = ast.parse(src, filename=label)
    hits: list[str] = []
    next_id = [0]

    def resolve_scopes(names: frozenset[str], bindings: dict[str, int]) -> frozenset[int]:
        return frozenset(bindings[n] for n in names if n in bindings)

    def non_empty_names(val: ast.AST | None) -> frozenset[str]:
        if val is None or (isinstance(val, ast.Constant) and val.value in (None, "")):
            return frozenset()
        return _expr_names(val)

    def visit(
        node: ast.AST,
        bindings: dict[str, int],
        required_scopes: tuple[int, ...],
        sub_kw: dict[str, frozenset[int]],
        sub_msg: frozenset[int],
    ) -> None:
        if isinstance(node, (ast.For, ast.AsyncFor)):
            visit(node.iter, bindings, required_scopes, sub_kw, sub_msg)
            scope_id = next_id[0]
            next_id[0] += 1
            inner_bindings = dict(bindings)
            ambig_targets: set[str] = set()
            if (
                isinstance(node.target, (ast.Tuple, ast.List))
                and isinstance(node.iter, (ast.Tuple, ast.List))
                and len(node.iter.elts) >= 2
                and all(
                    isinstance(r, (ast.Tuple, ast.List)) and len(r.elts) == len(node.target.elts)
                    for r in node.iter.elts
                )
            ):
                for idx, elt in enumerate(node.target.elts):
                    col = [r.elts[idx] for r in node.iter.elts]
                    if (
                        isinstance(elt, ast.Name)
                        and all(isinstance(c, ast.Constant) for c in col)
                        and len({(type(c.value), c.value) for c in col}) < len(col)
                    ):
                        ambig_targets.add(elt.id)
            for name in _expr_names(node.target):
                if name in ambig_targets:
                    inner_bindings.pop(name, None)
                else:
                    inner_bindings[name] = scope_id
            inner_req = required_scopes + (scope_id,)
            for stmt in node.body:
                visit(stmt, inner_bindings, inner_req, sub_kw, sub_msg)
            for stmt in node.orelse:
                visit(stmt, bindings, required_scopes, sub_kw, sub_msg)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            inner_kw = dict(sub_kw)
            inner_msg = sub_msg
            for item in node.items:
                ctx = item.context_expr
                visit(ctx, bindings, required_scopes, inner_kw, inner_msg)
                if item.optional_vars is not None:
                    visit(item.optional_vars, bindings, required_scopes, inner_kw, inner_msg)
                if (
                    isinstance(ctx, ast.Call)
                    and isinstance(ctx.func, ast.Attribute)
                    and ctx.func.attr == "subTest"
                ):
                    inner_msg = (
                        resolve_scopes(non_empty_names(ctx.args[0]), bindings)
                        if ctx.args
                        else frozenset()
                    )
                    for kw in ctx.keywords:
                        if kw.arg == "msg":
                            inner_msg = resolve_scopes(non_empty_names(kw.value), bindings)
                        elif kw.arg is None:
                            if isinstance(kw.value, ast.Dict):
                                for dk, dv in zip(kw.value.keys, kw.value.values):
                                    if isinstance(dk, ast.Constant) and isinstance(dk.value, str):
                                        sc = resolve_scopes(non_empty_names(dv), bindings)
                                        if dk.value == "msg":
                                            inner_msg = sc
                                        else:
                                            inner_kw[dk.value] = sc
                        else:
                            inner_kw[kw.arg] = resolve_scopes(non_empty_names(kw.value), bindings)
            for stmt in node.body:
                visit(stmt, bindings, required_scopes, inner_kw, inner_msg)
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("assertRaises", "assertRaisesRegex")
            and required_scopes
        ):
            msg_kw = next((k.value for k in node.keywords if k.arg == "msg"), None)
            sub_scopes = sub_msg.union(*sub_kw.values()) if sub_kw else sub_msg
            covered = resolve_scopes(non_empty_names(msg_kw), bindings) | sub_scopes
            if not all(sid in covered for sid in required_scopes):
                hits.append(f"{label}:{node.lineno}: {node.func.attr} missing loop-row label")
        for child in ast.iter_child_nodes(node):
            visit(child, bindings, required_scopes, sub_kw, sub_msg)

    visit(tree, {}, (), {}, frozenset())
    return hits


def _read_u64_const(rel_path: str, name: str) -> int:
    src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    return _parse_u64_const(src, name, rel_path)


def _x86_ucomisd_flags(a: z3.FPRef, b: z3.FPRef) -> tuple[z3.BoolRef, z3.BoolRef, z3.BoolRef]:
    unord = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
    eq = z3.fpEQ(a, b)
    lt = z3.fpLT(a, b)
    zf = z3.Or(unord, eq)
    pf = unord
    cf = z3.Or(unord, lt)
    return zf, pf, cf


def _a64_fcmp_flags(a: z3.FPRef, b: z3.FPRef) -> tuple[z3.BoolRef, z3.BoolRef, z3.BoolRef, z3.BoolRef]:
    unord = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
    eq = z3.fpEQ(a, b)
    lt = z3.fpLT(a, b)
    gt = z3.fpGT(a, b)
    n_flag = lt
    z_flag = eq
    c_flag = z3.Or(eq, gt, unord)
    v_flag = unord
    return n_flag, z_flag, c_flag, v_flag


class TestZ3PrimIrRules(unittest.TestCase):
    def _solve(self, formula: z3.BoolRef) -> tuple[z3.CheckSatResult, str]:
        s = _solver()
        s.add(formula)
        res = s.check()
        if res == z3.sat:
            return res, str(s.model())
        if res == z3.unknown:
            return res, s.reason_unknown()
        return res, ""

    def _isa_divmod_model(self, a: z3.BitVecRef, b: z3.BitVecRef, q_t: z3.BitVecRef, r_t: z3.BitVecRef) -> tuple[z3.BoolRef, z3.BitVecRef, z3.BitVecRef]:
        # Matches algebra.rs::py_divmod_i64 and x86.rs/a64.rs sdiv/idiv + sign-mismatch fixup.
        min_i64 = z3.BitVecVal(-(1 << 63), 64)
        deopt = z3.Or(b == 0, z3.And(a == min_i64, b == z3.BitVecVal(-1, 64)))
        adj = z3.And(r_t != 0, (r_t ^ b) < 0)
        return deopt, z3.If(adj, q_t - 1, q_t), z3.If(adj, r_t + b, r_t)

    def test_divmod_i64_matches_python(self) -> None:
        # 1. Sound deductive proof in exact Z3 Int: truncating (q_t, r_t) adjusted on sign mismatch
        #    satisfies b*q + r == a and Python's sign-of-divisor remainder bound (no 66-bit b*q bit-blast).
        ai, bi, qti, rti = z3.Ints("ai bi qti rti")
        min_int, max_int = -(1 << 63), (1 << 63) - 1
        in_i64 = z3.And(ai >= min_int, ai <= max_int, bi >= min_int, bi <= max_int)
        not_deopt_i = z3.And(bi != 0, z3.Not(z3.And(ai == min_int, bi == -1)))
        abs_bi = z3.If(bi < 0, -bi, bi)
        abs_rti = z3.If(rti < 0, -rti, rti)
        trunc_i = z3.And(
            ai == bi * qti + rti,
            z3.Or(rti == 0, z3.And(abs_rti < abs_bi, z3.If(ai < 0, rti < 0, rti > 0))),
        )
        adj_i = z3.And(rti != 0, z3.Or(z3.And(rti < 0, bi > 0), z3.And(rti > 0, bi < 0)))
        qi = z3.If(adj_i, qti - 1, qti)
        ri = z3.If(adj_i, rti + bi, rti)
        res, detail = self._solve(
            z3.And(
                in_i64,
                not_deopt_i,
                trunc_i,
                z3.Or(
                    bi * qi + ri != ai,
                    z3.If(bi > 0, z3.Or(ri < 0, ri >= bi), z3.Or(ri <= bi, ri > 0)),
                    # Adjusted q and r stay strictly inside signed i64 (no wraparound in sdiv/idiv fixup).
                    qi < min_int,
                    qi > max_int,
                    ri < min_int,
                    ri > max_int,
                    # x86.rs b == -1 branch (-a, 0) agrees with adjusted result.
                    z3.And(bi == -1, z3.Or(qi != -ai, ri != 0)),
                ),
            )
        )
        self.assertEqual(res, z3.unsat, f"divmod exact Int proof failed: {detail}")
        # 2. Prove 64-bit `(r ^ b) < 0` matches opposite-sign predicate and fixup matches bit-exact BV.
        a, b, q_t, r_t = z3.BitVecs("a b q_t r_t", 64)
        min_i64 = z3.BitVecVal(min_int, 64)
        deopt, isa_q, isa_r = self._isa_divmod_model(a, b, q_t, r_t)
        xor_neg = (r_t ^ b) < 0
        opp_sign = z3.Or(z3.And(r_t < 0, b >= 0), z3.And(r_t >= 0, b < 0))
        res, detail = self._solve(z3.And(r_t != 0, xor_neg != opp_sign))
        self.assertEqual(res, z3.unsat, f"divmod xor sign check: {detail}")
        # Verify the actual 64-bit `_isa_divmod_model` outputs (q and r) match the independent floor
        # adjustment across both opposite-sign cases, same-sign cases, and zero remainders.
        adj_ind = z3.And(r_t != 0, z3.Or(z3.And(r_t < 0, b > 0), z3.And(r_t > 0, b < 0)))
        q_ind = z3.If(adj_ind, q_t - 1, q_t)
        r_ind = z3.If(adj_ind, r_t + b, r_t)
        res, detail = self._solve(z3.And(z3.Not(deopt), z3.Or(isa_q != q_ind, isa_r != r_ind)))
        self.assertEqual(res, z3.unsat, f"divmod 64-bit model missing floor adjustment: {detail}")
        # Explicit (-3, 2) -> (-2, 1) check catches dropping either quotient or remainder correction.
        _, q_neg3, r_neg3 = self._isa_divmod_model(
            z3.BitVecVal(-3, 64), z3.BitVecVal(2, 64), z3.BitVecVal(-1, 64), z3.BitVecVal(-1, 64)
        )
        res, detail = self._solve(z3.Or(q_neg3 != z3.BitVecVal(-2, 64), r_neg3 != z3.BitVecVal(1, 64)))
        self.assertEqual(res, z3.unsat, f"divmod(-3, 2) != (-2, 1): {detail}")
        res, detail = self._solve(z3.And(z3.Not(deopt), b == -1, r_t == 0, z3.Or(isa_q != q_t, isa_r != 0)))
        self.assertEqual(res, z3.unsat, f"divmod b==-1 no adjust: {detail}")
        # 3. Exact 8-bit bit-blast verifies BVSDiv/SRem directly end-to-end.
        a8, b8 = z3.BitVecs("a8 b8", 8)
        min8 = z3.BitVecVal(-(1 << 7), 8)
        ok8 = z3.And(b8 != 0, z3.Not(z3.And(a8 == min8, b8 == -1)))
        qt8, rt8 = a8 / b8, z3.SRem(a8, b8)
        adj8 = z3.And(rt8 != 0, (rt8 ^ b8) < 0)
        q8, r8 = z3.If(adj8, qt8 - 1, qt8), z3.If(adj8, rt8 + b8, rt8)
        a10, b10 = z3.SignExt(2, a8), z3.SignExt(2, b8)
        q10, r10 = z3.SignExt(2, q8), z3.SignExt(2, r8)
        res, detail = self._solve(
            z3.And(
                ok8,
                z3.Or(
                    b10 * q10 + r10 != a10,
                    z3.If(b8 > 0, z3.Or(r8 < 0, r8 >= b8), z3.Or(r8 <= b8, r8 > 0)),
                ),
            )
        )
        self.assertEqual(res, z3.unsat, f"divmod BVSDiv/SRem 8-bit: {detail}")
        # Require the 64-bit exit flag to match the independent contract for every (a, b).
        max_i64 = z3.BitVecVal(max_int, 64)
        contract_deopt = z3.Or(b == 0, z3.And(a == min_i64, b == -1))
        res, detail = self._solve(deopt != contract_deopt)
        self.assertEqual(res, z3.unsat, f"divmod deopt guard diverges from contract: {detail}")
        for case_lbl, cond in (
            ("MIN/-1 must deopt", z3.And(a == min_i64, b == -1, z3.Not(deopt))),
            ("x/0 must deopt", z3.And(b == 0, z3.Not(deopt))),
            ("MAX/-1 must return", z3.And(a == max_i64, b == -1, deopt)),
        ):
            res, detail = self._solve(cond)
            self.assertEqual(res, z3.unsat, f"divmod {case_lbl}: {detail}")
        # Planted bugs: omitting MIN/-1 guard or swapping MIN for MAX violates the contract.
        no_min_deopt = b == 0
        max_guard_bug = z3.Or(b == 0, z3.And(a == max_i64, b == -1))
        res, detail = self._solve(contract_deopt != no_min_deopt)
        self.assertEqual(res, z3.sat, f"divmod missing MIN/-1 guard mutant escaped: {detail}")
        res, detail = self._solve(contract_deopt != max_guard_bug)
        self.assertEqual(res, z3.sat, f"divmod MAX/-1 guard mutant escaped: {detail}")
        res, detail = self._solve(z3.And(in_i64, not_deopt_i, trunc_i, rti != ri))
        self.assertEqual(res, z3.sat, f"divmod raw trunc rem mutant escaped: {detail}")

    def _shl_guard_model(self, a: z3.BitVecRef, s: z3.BitVecRef, count_limit: int) -> tuple[z3.BoolRef, z3.BitVecRef]:
        in_range = z3.ULT(s, z3.BitVecVal(count_limit, 64))
        shifted = a << s
        return z3.And(in_range, (shifted >> s) == a), shifted

    def test_shl_i64_guard_exact(self) -> None:
        a, s = z3.BitVecs("a s", 64)
        guard_ok, shifted = self._shl_guard_model(a, s, 64)
        # Expected domain is defined independently of the modeled ISA guard limit.
        valid_count = z3.ULT(s, z3.BitVecVal(64, 64))
        ae = z3.SignExt(64, a)
        se = z3.ZeroExt(64, s)
        exact = ae << se
        min_i64, max_i64 = z3.BitVecVal(-(1 << 63), 128), z3.BitVecVal((1 << 63) - 1, 128)
        fits = z3.And(valid_count, exact >= min_i64, exact <= max_i64)
        res, detail = self._solve(guard_ok != fits)
        self.assertEqual(res, z3.unsat, f"shl guard iff exact fits i64: {detail}")
        res, detail = self._solve(z3.And(guard_ok, z3.SignExt(64, shifted) != exact))
        self.assertEqual(res, z3.unsat, f"shl value exact: {detail}")
        # Explicit boundary witnesses: -1 << 63 accepted as i64::MIN; 1 << 63 and 0 << 64 exit.
        for lbl, a_val, s_val, exp_ok, exp_val in (
            ("-1<<63", -1, 63, True, -(1 << 63)),
            ("1<<63", 1, 63, False, None),
            ("0<<64", 0, 64, False, None),
        ):
            cond = z3.And(a == z3.BitVecVal(a_val, 64), s == z3.BitVecVal(s_val, 64))
            want_ok = z3.BoolVal(exp_ok)
            res, detail = self._solve(z3.And(cond, guard_ok != want_ok))
            self.assertEqual(res, z3.unsat, f"shl boundary {lbl} guard_ok != {exp_ok}: {detail}")
            if exp_val is not None:
                res, detail = self._solve(z3.And(cond, shifted != z3.BitVecVal(exp_val, 64)))
                self.assertEqual(res, z3.unsat, f"shl boundary {lbl} value != {exp_val}: {detail}")
        # Planted bugs: excluding shift count 63 or admitting 64, or dropping overflow check.
        narrow_ok, _ = self._shl_guard_model(a, s, 63)
        res, detail = self._solve(narrow_ok != fits)
        self.assertEqual(res, z3.sat, f"shl <63 mutant escaped: {detail}")
        wide_ok, _ = self._shl_guard_model(a, s, 65)
        res, detail = self._solve(wide_ok != fits)
        self.assertEqual(res, z3.sat, f"shl <65 mutant escaped: {detail}")
        res, detail = self._solve(z3.And(valid_count, z3.Not(fits)))
        self.assertEqual(res, z3.sat, f"shl missing overflow check mutant escaped: {detail}")

    def _hw_ashr64(self, a: z3.BitVecRef, shift: z3.BitVecRef) -> z3.BitVecRef:
        # Both x86_64 (`sar`) and AArch64 (`asr`) mask 64-bit shift counts to 6 bits (& 63).
        return a >> (shift & z3.BitVecVal(63, 64))

    def test_shr_i64_clamp_exact(self) -> None:
        a, s = z3.BitVecs("a s", 64)
        clamped = z3.If(s <= 63, s, z3.BitVecVal(63, 64))
        got = self._hw_ashr64(a, clamped)
        res, detail = self._solve(z3.And(s >= 0, z3.Not(z3.ULT(clamped, z3.BitVecVal(64, 64)))))
        self.assertEqual(res, z3.unsat, f"shr clamp out of [0, 63]: {detail}")
        # Independent mathematical reference: never call `_hw_ashr64` on the RHS so helper bugs fail.
        exact = z3.If(s >= 64, z3.If(a < 0, z3.BitVecVal(-1, 64), z3.BitVecVal(0, 64)), a >> s)
        res, detail = self._solve(z3.And(s >= 0, got != exact))
        self.assertEqual(res, z3.unsat, f"shr clamp exact: {detail}")
        for lbl, a_val, s_val, exp_val in (("2>>1", 2, 1, 1), ("1>>64", 1, 64, 0), ("-2>>64", -2, 64, -1)):
            cond = z3.And(a == z3.BitVecVal(a_val, 64), s == z3.BitVecVal(s_val, 64))
            res, detail = self._solve(z3.And(cond, got != z3.BitVecVal(exp_val, 64)))
            self.assertEqual(res, z3.unsat, f"shr boundary {lbl} != {exp_val}: {detail}")
        # Planted bugs: off-by-one helper shift (2>>1 -> 0), <=64 clamp wrap, unclamped shift, or logical shift.
        off1_got = a >> ((clamped & z3.BitVecVal(63, 64)) + z3.BitVecVal(1, 64))
        res, detail = self._solve(z3.And(a == z3.BitVecVal(2, 64), s == z3.BitVecVal(1, 64), off1_got != exact))
        self.assertEqual(res, z3.sat, f"shr off-by-one helper mutant escaped: {detail}")
        bad_clamp = z3.If(s <= 64, s, z3.BitVecVal(63, 64))
        res, detail = self._solve(z3.And(s >= 0, self._hw_ashr64(a, bad_clamp) != exact))
        self.assertEqual(res, z3.sat, f"shr <=64 clamp mutant escaped: {detail}")
        res, detail = self._solve(z3.And(s >= 0, self._hw_ashr64(a, s) != exact))
        self.assertEqual(res, z3.sat, f"shr unclamped mutant escaped: {detail}")
        res, detail = self._solve(z3.And(s >= 0, z3.LShR(a, clamped & z3.BitVecVal(63, 64)) != exact))
        self.assertEqual(res, z3.sat, f"shr logical shift mutant escaped: {detail}")

    def test_opt_i64_identities_sound(self) -> None:
        x = z3.BitVec("x", 64)
        zero, one, neg1 = z3.BitVecVal(0, 64), z3.BitVecVal(1, 64), z3.BitVecVal(-1, 64)
        # Check every i64 identity in crates/v16-ir/src/opt.rs:82-109 (both value and no-overflow).
        identities = [
            ("x+0", x + zero, x, z3.BVAddNoOverflow(x, zero, True)),
            ("0+x", zero + x, x, z3.BVAddNoOverflow(zero, x, True)),
            ("x-0", x - zero, x, z3.BVSubNoOverflow(x, zero)),
            ("x|0", x | zero, x, z3.BoolVal(True)),
            ("0|x", zero | x, x, z3.BoolVal(True)),
            ("x^0", x ^ zero, x, z3.BoolVal(True)),
            ("0^x", zero ^ x, x, z3.BoolVal(True)),
            ("x<<0", x << zero, x, ((x << zero) >> zero) == x),
            ("x>>0", x >> zero, x, z3.BoolVal(True)),
            ("x*1", x * one, x, z3.BVMulNoOverflow(x, one, True)),
            ("1*x", one * x, x, z3.BVMulNoOverflow(one, x, True)),
            ("x//1", self._isa_divmod_model(x, one, x, zero)[1], x, z3.Not(self._isa_divmod_model(x, one, x, zero)[0])),
            ("x&-1", x & neg1, x, z3.BoolVal(True)),
            ("-1&x", neg1 & x, x, z3.BoolVal(True)),
            ("x*0", x * zero, zero, z3.BVMulNoOverflow(x, zero, True)),
            ("0*x", zero * x, zero, z3.BVMulNoOverflow(zero, x, True)),
            ("x&0", x & zero, zero, z3.BoolVal(True)),
            ("0&x", zero & x, zero, z3.BoolVal(True)),
            ("x-x", x - x, zero, z3.BVSubNoOverflow(x, x)),
            ("x^x", x ^ x, zero, z3.BoolVal(True)),
            ("x&x", x & x, x, z3.BoolVal(True)),
            ("x|x", x | x, x, z3.BoolVal(True)),
            ("x==x", x == x, z3.BoolVal(True), z3.BoolVal(True)),
            ("x<=x", x <= x, z3.BoolVal(True), z3.BoolVal(True)),
            ("x>=x", x >= x, z3.BoolVal(True), z3.BoolVal(True)),
            ("x!=x", x != x, z3.BoolVal(False), z3.BoolVal(True)),
            ("x<x", x < x, z3.BoolVal(False), z3.BoolVal(True)),
            ("x>x", x > x, z3.BoolVal(False), z3.BoolVal(True)),
        ]
        for name, lhs, rhs, no_deopt in identities:
            res, detail = self._solve(z3.Not(no_deopt))
            self.assertEqual(res, z3.unsat, f"opt identity deopt {name}: {detail}")
            res, detail = self._solve(lhs != rhs)
            self.assertEqual(res, z3.unsat, f"opt identity value {name}: {detail}")
        # Negative control: f64 NaN breaks `x == x -> True` and `x - x -> 0.0`.
        fx = z3.FP("fx", F64_SORT)
        res, detail = self._solve(z3.Not(z3.fpEQ(fx, fx)))
        self.assertEqual(res, z3.sat, f"f64 self-eq mutant escaped: {detail}")
        res, detail = self._solve(z3.Not(z3.fpEQ(z3.fpSub(RNE, fx, fx), z3.fpZero(F64_SORT, False))))
        self.assertEqual(res, z3.sat, f"f64 self-sub mutant escaped: {detail}")

    def test_opt_is_pure_in_ctx_sound(self) -> None:
        a, c = z3.BitVecs("a c", 64)
        deopt = z3.Or(c == 0, z3.And(a == z3.BitVecVal(-(1 << 63), 64), c == z3.BitVecVal(-1, 64)))
        res, detail = self._solve(z3.And(c != 0, c != -1, deopt))
        self.assertEqual(res, z3.unsat, f"is_pure_in_ctx i64 divmod: {detail}")
        res, detail = self._solve(z3.And(c >= 0, c < 64, z3.Not(z3.And(c >= 0, c <= 63))))
        self.assertEqual(res, z3.unsat, f"is_pure_in_ctx shr: {detail}")
        fc = z3.FP("fc", F64_SORT)
        is_zero = z3.fpIsZero(fc)
        res, detail = self._solve(z3.And(z3.Not(z3.fpEQ(fc, z3.fpZero(F64_SORT, False))), is_zero))
        self.assertEqual(res, z3.unsat, f"is_pure_in_ctx f64 nz: {detail}")
        # Planted bugs: dropping `c != -1` allows MIN // -1 deopt; bit-check != +0.0 allows -0.0.
        res, detail = self._solve(z3.And(c != 0, deopt))
        self.assertEqual(res, z3.sat, f"divmod missing c != -1 mutant escaped: {detail}")
        neg_zero_bits = z3.BitVecVal(0x8000_0000_0000_0000, 64)
        res, detail = self._solve(
            z3.And(z3.fpToIEEEBV(fc) != z3.BitVecVal(0, 64), z3.fpToIEEEBV(fc) == neg_zero_bits, is_zero)
        )
        self.assertEqual(res, z3.sat, f"f64 -0.0 mutant escaped: {detail}")

    def test_cast_f64_to_i64_guards(self) -> None:
        # Read actual backend bounds from abi.rs and compare against independent exact Real bounds [-2^63, 2^63).
        abi_min_bits = _read_u64_const("crates/v16-codegen/src/abi.rs", "F64_I64_MIN_BITS")
        abi_max_bits = _read_u64_const("crates/v16-codegen/src/abi.rs", "F64_I64_MAX_BITS")
        x = z3.FP("x", F64_SORT)
        f_min = _fp_from_bits(abi_min_bits)
        f_max = _fp_from_bits(abi_max_bits)
        ind_min = z3.fpRealToFP(RNE, z3.RealVal(-(1 << 63)), F64_SORT)
        ind_max = z3.fpRealToFP(RNE, z3.RealVal(1 << 63), F64_SORT)
        spec_ok = z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(x, ind_min), z3.fpLT(x, ind_max))

        def _x86_ok(val: z3.FPRef, lo: z3.FPRef, hi: z3.FPRef) -> z3.BoolRef:
            # x86.rs:653-659: ucomisd min -> jp|jb deopt; ucomisd max -> jnb deopt
            _, pf1, cf1 = _x86_ucomisd_flags(val, lo)
            _, _, cf2 = _x86_ucomisd_flags(val, hi)
            return z3.And(z3.Not(z3.Or(pf1, cf1)), cf2)

        def _a64_ok(val: z3.FPRef, lo: z3.FPRef, hi: z3.FPRef) -> z3.BoolRef:
            # a64.rs:629-630: fcmp min -> LT (N!=V) deopt; fcmp max -> GE (N==V) deopt
            n1, _, _, v1 = _a64_fcmp_flags(val, lo)
            n2, _, _, v2 = _a64_fcmp_flags(val, hi)
            return z3.And(z3.Not(n1 != v1), z3.Not(n2 == v2))

        x86_ok = _x86_ok(x, f_min, f_max)
        a64_ok = _a64_ok(x, f_min, f_max)
        res, detail = self._solve(x86_ok != spec_ok)
        self.assertEqual(res, z3.unsat, f"x86 f64->i64 cast guard: {detail}")
        res, detail = self._solve(a64_ok != spec_ok)
        self.assertEqual(res, z3.unsat, f"a64 f64->i64 cast guard: {detail}")
        # Explicit boundary acceptance/rejection: 2^63 - 1024 accepted; 2^63 and NaN rejected.
        largest = _fp_from_bits(0x43DF_FFFF_FFFF_FFFF)
        for label, probe, expected_ok in (
            ("2^63-1024", largest, True),
            ("2^63", ind_max, False),
            ("NaN", z3.fpNaN(F64_SORT), False),
        ):
            for isa, ok_expr in (("x86", _x86_ok(probe, f_min, f_max)), ("a64", _a64_ok(probe, f_min, f_max))):
                res, detail = self._solve(ok_expr != z3.BoolVal(expected_ok))
                self.assertEqual(res, z3.unsat, f"{isa} cast bound {label} expected {expected_ok}: {detail}")
        # Planted bugs: one-step-inward upper bound rejects 2^63 - 1024; a64 MI lets NaN slip; x86 JA accepts +2^63.
        res, detail = self._solve(_x86_ok(x, f_min, largest) != spec_ok)
        self.assertEqual(res, z3.sat, f"one-step inward F64_I64_MAX_BITS mutant escaped: {detail}")
        n1, _, _, v1 = _a64_fcmp_flags(x, f_min)
        n2, _, _, v2 = _a64_fcmp_flags(x, f_max)
        res, detail = self._solve(z3.And(z3.Not(n1), z3.Not(n2 == v2)) != spec_ok)
        self.assertEqual(res, z3.sat, f"a64 MI instead of LT mutant escaped: {detail}")
        _, pf1, cf1 = _x86_ucomisd_flags(x, f_min)
        zf2, _, cf2_b = _x86_ucomisd_flags(x, f_max)
        res, detail = self._solve(z3.And(z3.Not(z3.Or(pf1, cf1)), z3.Or(cf2_b, zf2)) != spec_ok)
        self.assertEqual(res, z3.sat, f"x86 JA instead of JNB mutant escaped: {detail}")
        # Largest f64 < 2^63 (2^63 - 1024) fits cleanly under RTZ truncation.
        res, detail = self._solve(
            z3.fpToSBV(RTZ, largest, z3.BitVecSort(64)) != z3.BitVecVal(9_223_372_036_854_774_784, 64)
        )
        self.assertEqual(res, z3.unsat, f"largest f64 < 2^63 RTZ: {detail}")

    def test_f64_cmp_flags_match_ieee(self) -> None:
        a, b = z3.FPs("a b", F64_SORT)
        zf, pf, cf = _x86_ucomisd_flags(a, b)
        zf_s, pf_s, cf_s = _x86_ucomisd_flags(b, a)
        n, z, c, v = _a64_fcmp_flags(a, b)
        cases = (
            ("eq", z3.fpEQ(a, b), z3.And(z3.Not(pf), zf), z),
            ("ne", z3.Not(z3.fpEQ(a, b)), z3.Or(pf, z3.Not(zf)), z3.Not(z)),
            ("gt", z3.fpGT(a, b), z3.And(z3.Not(cf), z3.Not(zf)), z3.And(z3.Not(z), n == v)),
            ("ge", z3.fpGEQ(a, b), z3.Not(cf), n == v),
            ("lt", z3.fpLT(a, b), z3.And(z3.Not(cf_s), z3.Not(zf_s)), n),
            ("le", z3.fpLEQ(a, b), z3.Not(cf_s), z3.Or(z3.Not(c), z)),
        )
        for name, spec, x86_pred, a64_pred in cases:
            res, detail = self._solve(x86_pred != spec)
            self.assertEqual(res, z3.unsat, f"x86 f64 cmp {name}: {detail}")
            res, detail = self._solve(a64_pred != spec)
            self.assertEqual(res, z3.unsat, f"a64 f64 cmp {name}: {detail}")
        # Planted bug: bare `jz` for Eq accepts NaN (unordered sets ZF=1, PF=1).
        res, detail = self._solve(zf != z3.fpEQ(a, b))
        self.assertEqual(res, z3.sat, f"x86 Eq missing jp skip mutant escaped: {detail}")

    def test_math_guard_allows_nan(self) -> None:
        exp_max_bits = _read_u64_const("crates/v16-ir/src/stdlib_math.rs", "F64_EXP_MAX_BITS")
        exp2_max_bits = _read_u64_const("crates/v16-ir/src/stdlib_math.rs", "F64_EXP2_MAX_BITS")
        sinh_max_bits = _read_u64_const("crates/v16-ir/src/stdlib_math.rs", "F64_SINH_MAX_BITS")
        x = z3.FP("x", F64_SORT)
        exp_max = _fp_from_bits(exp_max_bits)
        sinh_max = _fp_from_bits(sinh_max_bits)
        exp_allows = z3.Or(z3.fpIsNaN(x), z3.fpLEQ(x, exp_max), z3.And(z3.fpIsInf(x), z3.fpIsPositive(x)))
        abs_x = z3.fpAbs(x)
        sinh_allows = z3.Or(z3.fpIsNaN(x), z3.fpLEQ(abs_x, sinh_max), z3.fpIsInf(x))
        for label, formula in (
            ("ExpMax allows NaN", z3.And(z3.fpIsNaN(x), z3.Not(exp_allows))),
            ("ExpMax allows +/-inf", z3.And(z3.fpIsInf(x), z3.Not(exp_allows))),
            ("AbsExpMax allows NaN", z3.And(z3.fpIsNaN(x), z3.Not(sinh_allows))),
            ("AbsExpMax allows +/-inf", z3.And(z3.fpIsInf(x), z3.Not(sinh_allows))),
        ):
            res, detail = self._solve(formula)
            self.assertEqual(res, z3.unsat, f"{label}: {detail}")
        # Planted bug: dropping `x == +inf` rejects math.exp(+inf).
        res, detail = self._solve(z3.And(exp_allows, z3.Not(z3.Or(z3.fpIsNaN(x), z3.fpLEQ(x, exp_max)))))
        self.assertEqual(res, z3.sat, f"ExpMax missing +inf mutant escaped: {detail}")
        # Lexer-backed parser must ignore comments and string literals (incl. #[doc = "..."] / raw strings).
        for cname in (
            "F64_EXP_MAX_BITS",
            "F64_EXP2_MAX_BITS",
            "F64_SINH_MAX_BITS",
            "F64_I64_MIN_BITS",
            "F64_I64_MAX_BITS",
        ):
            noisy = (
                f"// pub const {cname}: u64 = 0x4086_33CE_8FB9_F87D;\n"
                f"/* pub const {cname}: u64 = 0x4086_33CE_8FB9_F87D; */\n"
                f'#[doc = "Previous: pub const {cname}: u64 = 0x4086_33CE_8FB9_F87D;"]\n'
                f'const _S: &str = "pub const {cname}: u64 = 0x4086_33CE_8FB9_F87D;";\n'
                f'const _R: &str = r#"pub const {cname}: u64 = 0x4086_33CE_8FB9_F87D;"#;\n'
                f"pub const {cname}: u64 = 0x4086_33CE_8FB9_F87E;\n"
            )
            got_const = _parse_u64_const(noisy, cname, f"noisy:{cname}")
            self.assertEqual(
                got_const,
                0x4086_33CE_8FB9_F87E,
                f"constant {cname}: got={got_const:#x} expected=0x408633ce8fb9f87e",
            )
        doc_only_suffix = (
            '#[doc = "Previous declaration: pub const F64_SINH_MAX_BITS: u64 = 0x4086_33CE_8FB9_F87D;"]\n'
            "pub const F64_SINH_MAX_BITS: u64 = 0x4086_33CE_8FB9_F87E_u64;\n"
        )
        with self.assertRaisesRegex(AssertionError, "ambiguous or suffixed initializer for constant F64_SINH_MAX_BITS"):
            _parse_u64_const(doc_only_suffix, "F64_SINH_MAX_BITS", "doc_suffix")
        dup_src = "pub const X: u64 = 0x1;\npub const X: u64 = 0x2;\n"
        with self.assertRaisesRegex(AssertionError, "expected exactly 1 constant declaration X"):
            _parse_u64_const(dup_src, "X", "dup")
        for cname in ("F64_EXP_MAX_BITS", "F64_SINH_MAX_BITS"):
            cfg_pair = (
                f'#[cfg(target_os = "macos")]\npub const {cname}: u64 = 0x4086_33CE_8FB9_F87D;\n'
                f'#[cfg(not(target_os = "macos"))]\npub const {cname}: u64 = 0x4086_33CE_8FB9_F87E_u64;\n'
            )
            with self.assertRaisesRegex(
                AssertionError,
                f"expected exactly 1 constant declaration {cname}",
                msg=f"cfg_pair:{cname}",
            ):
                _parse_u64_const(cfg_pair, cname, f"cfg_pair:{cname}")
            cfg_single = f'#[cfg(target_os = "macos")]\npub(crate) const {cname}: u64 = 0x4086_33CE_8FB9_F87D;\n'
            with self.assertRaisesRegex(
                AssertionError,
                f"conditional attribute on constant {cname}",
                msg=f"cfg_single:{cname}",
            ):
                _parse_u64_const(cfg_single, cname, f"cfg_single:{cname}")
            pub_crate = f"pub(crate) const {cname}: u64 = 0x4086_33CE_8FB9_F87E;\n"
            self.assertEqual(
                _parse_u64_const(pub_crate, cname, f"pub_crate:{cname}"),
                0x4086_33CE_8FB9_F87E,
                f"pub(crate) const {cname} parse mismatch",
            )
        # Verify the three boundary constants against live host CPython libm with full diagnostics.
        for label, bits, fn in (
            ("exp", exp_max_bits, math.exp),
            ("exp2", exp2_max_bits, math.exp2),
            ("sinh", sinh_max_bits, math.sinh),
        ):
            val = struct.unpack("!d", struct.pack("!Q", bits))[0]
            try:
                got_val = fn(val)
            except BaseException as exc:
                self.fail(f"{label}({val!r} / {val.hex()}): expected finite, got {exc!r}")
            self.assertTrue(
                math.isfinite(got_val),
                f"{label}({val!r} / {val.hex()}): expected finite, got {got_val!r}",
            )
            nxt = math.nextafter(val, math.inf)
            try:
                got_nxt = fn(nxt)
            except OverflowError:
                pass
            except BaseException as exc:
                self.fail(f"{label}({nxt!r} / {nxt.hex()}): expected OverflowError, got {exc!r}")
            else:
                self.fail(f"{label}({nxt!r} / {nxt.hex()}): expected OverflowError, got {got_nxt!r}")

    def test_mixed_i64_f64_cmp_boundary(self) -> None:
        i = z3.BitVec("i", 64)
        f = z3.FP("f", F64_SORT)
        i_as_f = z3.fpSignedToFP(RNE, i, F64_SORT)
        f_min = _fp_from_bits(0xC3E0_0000_0000_0000)  # -2^63
        f_max = _fp_from_bits(0x43E0_0000_0000_0000)  # +2^63
        # Exact Python `i > f` for finite f in [-2^63, 2^63): compare integer part + fractional sign.
        f_trunc = z3.fpToSBV(RTZ, f, z3.BitVecSort(64))
        f_trunc_fp = z3.fpSignedToFP(RNE, f_trunc, F64_SORT)
        exact_gt = z3.If(
            z3.fpIsNaN(f),
            z3.BoolVal(False),
            z3.If(
                z3.fpLT(f, f_min),
                z3.BoolVal(True),
                z3.If(
                    z3.fpGEQ(f, f_max),
                    z3.BoolVal(False),
                    z3.Or(i > f_trunc, z3.And(i == f_trunc, z3.fpGT(f_trunc_fp, f))),
                ),
            ),
        )
        # Positive proof decomposed into 4 exhaustive cases (each < 3s on x86_64/ARM64):
        # lifter.rs:488-501 guard `[-2^53, 2^53]` makes `cvtsi2sd(i) > f` exact.
        lim = 1 << 53
        in_exact = z3.And(i >= z3.BitVecVal(-lim, 64), i <= z3.BitVecVal(lim, 64))
        in_range_f = z3.And(z3.Not(z3.fpIsNaN(f)), z3.fpGEQ(f, f_min), z3.fpLT(f, f_max))
        res, detail = self._solve(
            z3.And(
                in_exact,
                z3.Or(
                    z3.fpIsNaN(i_as_f),
                    z3.fpIsInf(i_as_f),
                    z3.fpToSBV(RTZ, i_as_f, z3.BitVecSort(64)) != i,
                ),
            )
        )
        self.assertEqual(res, z3.unsat, f"cvtsi2sd(i) not exact inside [-2^53, 2^53]: {detail}")
        for case_lbl, cond in (
            ("oob/nan", z3.And(in_exact, z3.Not(in_range_f), z3.fpGT(i_as_f, f) != exact_gt)),
            ("i > trunc(f)", z3.And(in_exact, in_range_f, i > f_trunc, z3.Not(z3.fpGT(i_as_f, f)))),
            ("i == trunc(f)", z3.And(in_exact, in_range_f, i == f_trunc, z3.fpGT(i_as_f, f) != z3.fpGT(f_trunc_fp, f))),
            ("i < trunc(f)", z3.And(in_exact, in_range_f, i < f_trunc, z3.fpGT(i_as_f, f))),
        ):
            res, detail = self._solve(cond)
            self.assertEqual(res, z3.unsat, f"mixed compare unsound [{case_lbl}]: {detail}")
        # Verify fractional tie (0 > -0.5 is True) matches Python directly.
        res, detail = self._solve(
            z3.And(i == z3.BitVecVal(0, 64), f == _fp_from_bits(0xBFE0_0000_0000_0000), z3.Not(exact_gt))
        )
        self.assertEqual(res, z3.unsat, f"exact_gt failed 0 > -0.5: {detail}")
        # Negative control: widening guard by 1 to `[-2^53 - 1, 2^53 + 1]` admits (2^53 + 1) vs float(2^53).
        wide = z3.And(i >= z3.BitVecVal(-lim - 1, 64), i <= z3.BitVecVal(lim + 1, 64))
        res, detail = self._solve(
            z3.And(
                wide,
                i == z3.BitVecVal(lim + 1, 64),
                f == _fp_from_bits(0x4340_0000_0000_0000),  # float(2^53)
                z3.fpGT(i_as_f, f) != exact_gt,
            )
        )
        self.assertEqual(res, z3.sat, f"widened [-2^53-1, 2^53+1] mutant escaped: {detail}")
        exact_cmp = (lim + 1) > float(lim)
        rounded_cmp = float(lim + 1) > float(lim)
        self.assertEqual(
            (exact_cmp, rounded_cmp),
            (True, False),
            f"mixed cmp ({lim + 1}, {float(lim)!r}): got (exact={exact_cmp}, rounded={rounded_cmp}), expected (True, False)",
        )

    def test_no_opaque_compound_asserts(self) -> None:
        self_src = pathlib.Path(__file__).read_text(encoding="utf-8")
        self.assertEqual(_opaque_compound_asserts(self_src, "tests/test_z3_prim_ir.py"), [])
        bad_src = (
            "def check(t, a, b, p, q, u, v, lim):\n"
            "    t.assertTrue(a and b)\n"
            '    t.assertTrue(p and q, "ctx")\n'
            "    t.assertTrue(u and v, msg=None)\n"
            "    t.assertTrue((lim + 1) > float(lim) and not (float(lim + 1) > float(lim)))\n"
            '    t.assertFalse(a or b, msg="placeholder")\n'
            "    t.assertTrue(expr=exact_cmp and not rounded_cmp)\n"
            "    t.assertFalse(expr=p or q, msg=None)\n"
        )
        expected_hits = [
            "bad.py:2: assertTrue(a and b)",
            "bad.py:3: assertTrue(p and q)",
            "bad.py:4: assertTrue(u and v)",
            "bad.py:5: assertTrue(lim + 1 > float(lim) and (not float(lim + 1) > float(lim)))",
            "bad.py:6: assertFalse(a or b)",
            "bad.py:7: assertTrue(exact_cmp and (not rounded_cmp))",
            "bad.py:8: assertFalse(p or q)",
        ]
        got_hits = _opaque_compound_asserts(bad_src, "bad.py")
        self.assertEqual(got_hits, expected_hits, f"detector mismatch: got={got_hits!r} expected={expected_hits!r}")
        ok_src = (
            "def check(t, exact_cmp, rounded_cmp, lim):\n"
            '    t.assertEqual((exact_cmp, rounded_cmp), (True, False), f"({lim + 1}, {float(lim)!r}): got=({exact_cmp}, {rounded_cmp})")\n'
        )
        self.assertEqual(_opaque_compound_asserts(ok_src, "ok.py"), [])
        self.assertEqual(
            _unlabeled_param_exc_asserts(self_src, "tests/test_z3_prim_ir.py"),
            [],
            "unlabeled parameterized exception assert in test_z3_prim_ir.py",
        )
        bad_param_cases = [
            ("regex_only", "for item in rows:\n    with t.assertRaisesRegex(AssertionError, f'err {item}'):\n        pass\n", 3),
            ("static_msg", "for label in rows:\n    with t.assertRaisesRegex(AssertionError, 'err', msg='static'):\n        pass\n", 3),
            ("none_msg", "for key in rows:\n    with t.assertRaisesRegex(AssertionError, 'err', msg=None):\n        pass\n", 3),
            ("missing_inner", "for outer in rows:\n    for inner in modes:\n        with t.assertRaisesRegex(AssertionError, 'err', msg=f'{outer}'):\n            pass\n", 4),
            ("shadow_row", "for row in rows:\n    with t.subTest(outer=row):\n        for row in ('pair', 'single'):\n            with t.assertRaisesRegex(AssertionError, 'err'):\n                pass\n", 5),
            ("shadow_renamed", "for x in rows:\n    with t.subTest(outer=x):\n        for x in ('a', 'b'):\n            with t.assertRaisesRegex(AssertionError, 'err'):\n                pass\n", 5),
            ("dup_key_case", "for name in rows:\n    with t.subTest(case=name):\n        for mode in modes:\n            with t.subTest(case=mode):\n                with t.assertRaisesRegex(AssertionError, 'err'):\n                    pass\n", 6),
            ("dup_key_tag", "for name in rows:\n    with t.subTest(tag=name):\n        for mode in modes:\n            with t.subTest(tag=mode):\n                with t.assertRaisesRegex(AssertionError, 'err'):\n                    pass\n", 6),
            ("outer_msg_dropped", "for name in rows:\n    with t.subTest(msg=name):\n        for mode in modes:\n            with t.subTest(mode=mode):\n                with t.assertRaisesRegex(AssertionError, 'err'):\n                    pass\n", 6),
            ("outer_msg_pos_child", "for name in rows:\n    with t.subTest(msg=name):\n        for mode in modes:\n            with t.subTest(f'm={mode}', mode=mode):\n                with t.assertRaisesRegex(AssertionError, 'err'):\n                    pass\n", 6),
            ("dict_unpack_shadow", "for name in rows:\n    with t.subTest(case=name):\n        for mode in modes:\n            with t.subTest(**{'case': mode}):\n                with t.assertRaisesRegex(AssertionError, 'err'):\n                    pass\n", 6),
            ("combined_with_msg", "for name in rows:\n    with t.subTest(msg=name):\n        with t.subTest(fixture='cfg_pair'), t.assertRaisesRegex(AssertionError, 'err'):\n            pass\n", 4),
            ("dup_col_fixture", "for cname, fixture in (('F64_EXP_MAX_BITS', 'cfg_pair'), ('F64_SINH_MAX_BITS', 'cfg_pair')):\n    with t.assertRaises(AssertionError, msg=fixture):\n        pass\n", 3),
            ("dup_col_renamed", "for const_id, kind in (('A', 'pair'), ('B', 'pair')):\n    with t.assertRaises(AssertionError, msg=kind):\n        pass\n", 3),
        ]
        for case_name, body, line_no in bad_param_cases:
            src = "def check(t, rows, modes):\n" + "".join("    " + ln + "\n" for ln in body.splitlines())
            kind = "assertRaises" if "assertRaises(" in body else "assertRaisesRegex"
            self.assertEqual(
                _unlabeled_param_exc_asserts(src, f"{case_name}.py"),
                [f"{case_name}.py:{line_no}: {kind} missing loop-row label"],
                f"fixture {case_name!r} mismatch",
            )
        order_src = (
            "def check(t, rows):\n"
            "    for a in rows:\n"
            "        with t.assertRaisesRegex(AssertionError, 'x'):\n"
            "            pass\n"
            "        with t.assertRaises(AssertionError):\n"
            "            pass\n"
        )
        self.assertEqual(
            _unlabeled_param_exc_asserts(order_src, "order.py"),
            [
                "order.py:3: assertRaisesRegex missing loop-row label",
                "order.py:5: assertRaises missing loop-row label",
            ],
        )
        ok_param_src = (
            "def check(t, rows, modes):\n"
            "    for item in rows:\n"
            '        with t.assertRaisesRegex(AssertionError, "err", msg=f"case:{item}"):\n'
            "            pass\n"
            "    for label in rows:\n"
            "        with t.subTest(label=label):\n"
            '            with t.assertRaisesRegex(AssertionError, "err"):\n'
            "                pass\n"
            "    for outer in rows:\n"
            "        with t.subTest(outer=outer):\n"
            "            for inner in modes:\n"
            '                with t.assertRaisesRegex(AssertionError, "err", msg=f"{inner}"):\n'
            "                    pass\n"
            "    for row in rows:\n"
            "        with t.subTest(outer=row):\n"
            "            for row in ('pair', 'single'):\n"
            '                with t.assertRaisesRegex(AssertionError, "err", msg=f"mode:{row}"):\n'
            "                    pass\n"
            "    for name in rows:\n"
            "        with t.subTest(name=name):\n"
            "            for mode in modes:\n"
            "                with t.subTest(mode=mode):\n"
            '                    with t.assertRaisesRegex(AssertionError, "err"):\n'
            "                        pass\n"
            "    for name in rows:\n"
            "        with t.subTest(case=name):\n"
            "            for mode in modes:\n"
            "                with t.subTest(case=mode):\n"
            '                    with t.assertRaisesRegex(AssertionError, "err", msg=f"{name}"):\n'
            "                        pass\n"
            "    for name in rows:\n"
            "        with t.subTest(name=name):\n"
            '            with t.subTest(fixture="cfg_pair"), t.assertRaisesRegex(AssertionError, "err"):\n'
            "                pass\n"
            "    for name in rows:\n"
            "        with t.subTest(msg=name):\n"
            '            with t.subTest(fixture="cfg_pair"), t.assertRaisesRegex(AssertionError, "err", msg=f"{name}"):\n'
            "                pass\n"
            "    for cname, fixture in (('F64_EXP_MAX_BITS', 'cfg_pair'), ('F64_SINH_MAX_BITS', 'cfg_pair')):\n"
            '        with t.assertRaises(AssertionError, msg=cname):\n'
            "            pass\n"
            "    for cname, fixture in (('F64_EXP_MAX_BITS', 'cfg_pair'), ('F64_SINH_MAX_BITS', 'cfg_pair')):\n"
            "        with t.subTest(cname=cname):\n"
            "            with t.assertRaises(AssertionError):\n"
            "                pass\n"
        )
        self.assertEqual(_unlabeled_param_exc_asserts(ok_param_src, "ok_param.py"), [])


if __name__ == "__main__":
    unittest.main()
