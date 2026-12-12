# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.12"
# dependencies = ["z3-solver==4.15.4.0"]
# ///
"""Check two i64/binary64 comparison rules and reject two unsound variants."""

import z3 as z


def check(name, *conditions, expected=z.unsat):
    solver = z.SolverFor("QF_FPBV")
    solver.set(timeout=60_000, random_seed=0)
    solver.add(*conditions)
    result = solver.check()
    print(name, result)
    if result == z.unknown:
        raise RuntimeError(solver.reason_unknown())
    if result != expected:
        raise AssertionError(solver.model() if result == z.sat else "missing witness")
    if result == z.sat:
        return solver.model()


def main():
    x = z.BitVec("x", 64)
    f = z.FP("f", z.Float64())
    # Same exponent range as binary64, enough precision for every signed i64.
    wide = z.FPSort(11, 64)
    wx = z.fpSignedToFP(z.RNE(), x, wide)
    wf = z.fpToFP(z.RNE(), f, wide)
    rounded = z.fpSignedToFP(z.RNE(), x, z.Float64())
    exact_gt = z.fpGT(wx, wf)

    # Fix only the threshold. Recover the offending integer and replay in Python.
    limit = float(2**53)
    witness = check("drop range guard", f == z.FPVal(limit, z.Float64()),
                    z.fpGT(rounded, f) != exact_gt, expected=z.sat)
    value = witness[x].as_signed_long()
    if (value > limit) == (float(value) > limit):
        raise AssertionError("counterexample disagrees with CPython")
    print("CPython witness", value, ">", limit.hex())

    guard = z.And(x >= -(2**53), x <= 2**53)
    check("inclusive boundary reachable", guard, x == 2**53, expected=z.sat)
    check("guarded conversion loses precision", guard,
          z.Not(z.fpEQ(wx, z.fpToFP(z.RNE(), rounded, wide))))

    lo = z.FPVal(-(2.0**63), z.Float64())
    hi = z.FPVal(2.0**63, z.Float64())
    inside = z.And(z.fpGEQ(f, lo), z.fpLT(f, hi))

    def greater(cut):
        # Out-of-range conversions have unspecified results. Never observe them.
        return z.Or(z.fpLT(f, lo), z.And(inside, x > cut))

    truncated = z.fpToSBV(z.RTZ(), f, x.sort())
    check("truncate negative fraction", f == z.FPVal(-0.5, z.Float64()),
          greater(truncated) != exact_gt, expected=z.sat)
    cut = z.fpToSBV(z.RTN(), f, x.sort())
    integral = z.fpEQ(f, z.fpRoundToIntegral(z.RTN(), f))
    equal = z.And(inside, integral, x == cut)
    check("projected greater differs", greater(cut) != exact_gt)
    check("projected equality differs", equal != z.fpEQ(wx, wf))


if __name__ == "__main__":
    main()
