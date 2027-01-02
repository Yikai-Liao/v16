# SPDX-License-Identifier: MIT
"""Alive2-style Z3 SMT translation validation for V16 PrimIR rules and ISA guards.

Proves bit-exact `QF_BV(64)` and `QF_FP(64)` equivalence for `crates/v16-ir` (`algebra.rs`,
`opt.rs`, `stdlib_math.rs`) and `crates/v16-codegen` (`x86.rs`, `a64.rs`) guard sequences,
plus planted-bug negative controls confirming Z3 emits concrete `sat` counterexamples.
Runs in the dev-only `3.15` PR lane (`z3-solver==4.15.4.0`), keeping `3.15t --no-dev` clean.
"""

from __future__ import annotations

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


def _read_u64_const(rel_path: str, name: str) -> int:
    src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    m = re.search(rf"pub const {re.escape(name)}: u64 = (0x[0-9A-Fa-f_]+);", src)
    if m is None:
        raise AssertionError(f"missing constant {name} in {rel_path}")
    return int(m.group(1).replace("_", ""), 16)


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
        # Planted bugs: omitting MIN/-1 guard lets MIN/-1 skip deopt; raw trunc rem fails floor mod.
        no_min_deopt = b == 0
        res, detail = self._solve(deopt != no_min_deopt)
        self.assertEqual(res, z3.sat, f"divmod missing MIN/-1 guard mutant escaped: {detail}")
        res, detail = self._solve(z3.And(in_i64, not_deopt_i, trunc_i, rti != ri))
        self.assertEqual(res, z3.sat, f"divmod raw trunc rem mutant escaped: {detail}")

    def test_shl_i64_guard_exact(self) -> None:
        a, s = z3.BitVecs("a s", 64)
        in_range = z3.ULT(s, z3.BitVecVal(64, 64))
        shifted = a << s
        guard_ok = z3.And(in_range, (shifted >> s) == a)
        # Exact mathematical check in 128-bit signed arithmetic: a * 2^s fits in signed i64.
        ae = z3.SignExt(64, a)
        se = z3.ZeroExt(64, s)
        exact = ae << se
        min_i64, max_i64 = z3.BitVecVal(-(1 << 63), 128), z3.BitVecVal((1 << 63) - 1, 128)
        fits = z3.And(in_range, exact >= min_i64, exact <= max_i64)
        res, detail = self._solve(guard_ok != fits)
        self.assertEqual(res, z3.unsat, f"shl guard iff exact fits i64: {detail}")
        res, detail = self._solve(z3.And(guard_ok, z3.SignExt(64, shifted) != exact))
        self.assertEqual(res, z3.unsat, f"shl value exact: {detail}")
        # Planted bug: missing round-trip overflow check accepts 1 << 63 wrapping to INT64_MIN.
        res, detail = self._solve(z3.And(in_range, z3.Not(fits)))
        self.assertEqual(res, z3.sat, f"shl missing overflow check mutant escaped: {detail}")

    def test_shr_i64_clamp_exact(self) -> None:
        a, s = z3.BitVecs("a s", 64)
        clamped = z3.If(s <= 63, s, z3.BitVecVal(63, 64))
        got = a >> clamped
        # For any s >= 64, exact floor(a / 2^s) is 0 for a >= 0 and -1 for a < 0.
        exact = z3.If(s >= 64, z3.If(a < 0, z3.BitVecVal(-1, 64), z3.BitVecVal(0, 64)), a >> s)
        res, detail = self._solve(z3.And(s >= 0, got != exact))
        self.assertEqual(res, z3.unsat, f"shr clamp exact: {detail}")
        # Planted bug: logical right shift disagrees on negative operands.
        res, detail = self._solve(z3.And(s >= 0, z3.LShR(a, clamped) != exact))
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
        x = z3.FP("x", F64_SORT)
        f_min = _fp_from_bits(0xC3E0_0000_0000_0000)  # -2^63
        f_max = _fp_from_bits(0x43E0_0000_0000_0000)  # +2^63
        spec_ok = z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(x, f_min), z3.fpLT(x, f_max))

        # x86.rs:653-659: ucomisd min -> jp|jb deopt; ucomisd max -> jnb deopt
        _, pf1, cf1 = _x86_ucomisd_flags(x, f_min)
        _, _, cf2 = _x86_ucomisd_flags(x, f_max)
        x86_ok = z3.And(z3.Not(z3.Or(pf1, cf1)), cf2)

        # a64.rs:629-630: fcmp min -> LT (N!=V) deopt; fcmp max -> GE (N==V) deopt
        n1, _, _, v1 = _a64_fcmp_flags(x, f_min)
        n2, _, _, v2 = _a64_fcmp_flags(x, f_max)
        a64_ok = z3.And(z3.Not(n1 != v1), z3.Not(n2 == v2))

        res, detail = self._solve(x86_ok != spec_ok)
        self.assertEqual(res, z3.unsat, f"x86 f64->i64 cast guard: {detail}")
        res, detail = self._solve(a64_ok != spec_ok)
        self.assertEqual(res, z3.unsat, f"a64 f64->i64 cast guard: {detail}")
        # Planted bugs: a64 MI (N) lets NaN slip past min; x86 JA (!CF && !ZF) accepts +2^63.
        a64_mi_bug = z3.And(z3.Not(n1), z3.Not(n2 == v2))
        res, detail = self._solve(a64_mi_bug != spec_ok)
        self.assertEqual(res, z3.sat, f"a64 MI instead of LT mutant escaped: {detail}")
        zf2, _, cf2_b = _x86_ucomisd_flags(x, f_max)
        x86_ja_bug = z3.And(z3.Not(z3.Or(pf1, cf1)), z3.Or(cf2_b, zf2))
        res, detail = self._solve(x86_ja_bug != spec_ok)
        self.assertEqual(res, z3.sat, f"x86 JA instead of JNB mutant escaped: {detail}")
        # Largest f64 < 2^63 (2^63 - 1024) fits cleanly under RTZ truncation.
        largest = _fp_from_bits(0x43DF_FFFF_FFFF_FFFF)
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
        # Verify the three boundary constants against live host CPython libm.
        for label, bits, fn in (
            ("exp", exp_max_bits, math.exp),
            ("exp2", exp2_max_bits, math.exp2),
            ("sinh", sinh_max_bits, math.sinh),
        ):
            val = struct.unpack("!d", struct.pack("!Q", bits))[0]
            self.assertTrue(math.isfinite(fn(val)), f"{label}({val!r}) not finite")
            nxt = math.nextafter(val, math.inf)
            with self.assertRaises(OverflowError, msg=f"{label}({nxt!r}) did not overflow"):
                fn(nxt)

    def test_mixed_i64_f64_cmp_boundary(self) -> None:
        i = z3.BitVec("i", 64)
        f = z3.FP("f", F64_SORT)
        # Lossy `cvtsi2sd(i) > f` disagrees with exact Python integer-vs-float ordering.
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
        res, detail = self._solve(z3.fpGT(i_as_f, f) != exact_gt)
        self.assertEqual(res, z3.sat, f"lossy i64-to-f64 compare mutant escaped: {detail}")


if __name__ == "__main__":
    unittest.main()
